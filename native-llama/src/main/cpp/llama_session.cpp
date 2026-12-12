#include "llama_session.h"

#include "common.h"
#include "context_window.h"
#include "gguf.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <limits>
#include <mutex>

namespace llumo {
namespace {

using File = std::unique_ptr<FILE, decltype(&std::fclose)>;
using Gguf = std::unique_ptr<gguf_context, decltype(&gguf_free)>;

std::string metadata_string(const gguf_context * gguf, const char * key) {
    const auto index = gguf_find_key(gguf, key);
    if (index < 0 || gguf_get_kv_type(gguf, index) != GGUF_TYPE_STRING) {
        return {};
    }
    return gguf_get_val_str(gguf, index);
}

void check_model_file(const gguf_context * gguf, std::uintmax_t size) {
    const auto start = gguf_get_data_offset(gguf);
    const auto count = gguf_get_n_tensors(gguf);
    if (count < 1 || start > size) {
        throw Error(ErrorCode::invalid_gguf, "GGUF contains no tensor data");
    }
    const auto available = size - start;
    for (int64_t i = 0; i < count; ++i) {
        const auto offset = gguf_get_tensor_offset(gguf, i);
        if (offset > available || gguf_get_tensor_size(gguf, i) > available - offset) {
            throw Error(ErrorCode::invalid_gguf, "GGUF tensor data extends past the end of the file");
        }
    }

    const auto kind = metadata_string(gguf, "general.type");
    if (!kind.empty() && kind != "model") {
        throw Error(ErrorCode::unsupported_model, "This GGUF is not a standalone model");
    }
    const auto split = gguf_find_key(gguf, "split.count");
    if (split >= 0) {
        if (gguf_get_kv_type(gguf, split) != GGUF_TYPE_UINT16) {
            throw Error(ErrorCode::invalid_gguf, "GGUF has an invalid split count");
        }
        if (gguf_get_val_u16(gguf, split) > 1) {
            throw Error(ErrorCode::unsupported_model, "Split GGUF models are not supported");
        }
    }
}

ggml_log_callback previous_log = nullptr;
void * previous_log_data = nullptr;
thread_local bool * unsupported_architecture = nullptr;

void initialize_backend() {
    static std::once_flag initialized;
    std::call_once(initialized, [] {
        llama_backend_init();
        llama_log_get(&previous_log, &previous_log_data);
        // The pinned loader exposes unsupported architectures via its error log.
        // Keep forwarding its log and inspect only the load on this thread.
        llama_log_set([](ggml_log_level level, const char * text, void *) {
            if (unsupported_architecture && level == GGML_LOG_LEVEL_ERROR && text &&
                (std::strstr(text, "unknown model architecture:") ||
                 std::strstr(text, "unsupported model architecture:"))) {
                *unsupported_architecture = true;
            }
            if (previous_log) previous_log(level, text, previous_log_data);
        }, nullptr);
    });
}

struct LoadProgress {
    Cancellation & cancellation;
    const ProgressCallback & callback;
    std::exception_ptr error;
};

struct ArchitectureCheck {
    bool unsupported = false;
    ArchitectureCheck() { unsupported_architecture = &unsupported; }
    ~ArchitectureCheck() { unsupported_architecture = nullptr; }
};

bool was_cancelled(void * data) {
    return static_cast<Cancellation *>(data)->load(std::memory_order_relaxed);
}

class Decoder {
public:
    Decoder(llama_context * context, Cancellation & cancellation)
        : context(context), cancellation(cancellation), batch(llama_batch_ext_init(context)) {
        llama_set_abort_callback(context, was_cancelled, &cancellation);
    }

    ~Decoder() {
        llama_synchronize(context);
        llama_set_abort_callback(context, nullptr, nullptr);
    }

    bool decode(const llama_token * tokens, int32_t count, bool need_logits) {
        if (cancellation.load(std::memory_order_relaxed)) return false;
        llama_batch_ext_clear(batch.get());
        for (int32_t i = 0; i < count; ++i) {
            const auto idx = llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
            const llama_pos pos = next_position + i;
            if (idx < 0 || !llama_batch_ext_set_pos(batch.get(), idx, &pos)) {
                throw Error(ErrorCode::decode_failed, "Could not add a token to the batch");
            }
        }
        if (need_logits && !llama_batch_ext_set_output_logits(batch.get(), count - 1, true)) {
            throw Error(ErrorCode::decode_failed, "Could not request logits for the last token");
        }
        const auto result = llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (result == 2 || cancellation.load(std::memory_order_relaxed)) return false;
        if (result != 0) {
            throw Error(ErrorCode::decode_failed, "llama.cpp could not evaluate the token batch");
        }
        next_position += count;
        return true;
    }

private:
    llama_context * context;
    Cancellation & cancellation;
    llama_batch_ext_ptr batch;
    llama_pos next_position = 0;
};

llama_sampler_ptr make_sampler(const llama_vocab * vocab, const GenerationOptions & options, int context) {
    llama_sampler_ptr chain(llama_sampler_chain_init(llama_sampler_chain_default_params()));
    const auto repeat_window = options.repeat_last_n < 0 ? context : std::min(options.repeat_last_n, context);
    if (repeat_window > 0) {
        llama_sampler_chain_add(chain.get(), llama_sampler_init_penalties(
            llama_vocab_n_tokens(vocab), repeat_window, options.repeat_penalty,
            options.frequency_penalty, options.presence_penalty));
    }
    llama_sampler_chain_add(chain.get(), llama_sampler_init_top_k(options.top_k));
    llama_sampler_chain_add(chain.get(), llama_sampler_init_typical(options.typical_p, 1));
    llama_sampler_chain_add(chain.get(), llama_sampler_init_top_p(options.top_p, 1));
    llama_sampler_chain_add(chain.get(), llama_sampler_init_min_p(options.min_p, 1));
    if (options.temperature == 0) {
        llama_sampler_chain_add(chain.get(), llama_sampler_init_greedy());
    } else {
        const auto seed = options.seed < 0 ? LLAMA_DEFAULT_SEED : static_cast<uint32_t>(options.seed);
        llama_sampler_chain_add(chain.get(), llama_sampler_init_temp(options.temperature));
        llama_sampler_chain_add(chain.get(), llama_sampler_init_dist(seed));
    }
    return chain;
}

void append_message(common_chat_templates_inputs & input, const char * role, const std::string & text) {
    auto & message = input.messages.emplace_back();
    message.role = role;
    message.content = text;
}

std::vector<llama_token> tokenize_prompt(const llama_vocab * vocab, const common_chat_prompt & prompt) {
    // The template renderer strips automatic BOS/EOS. Restore them once for the whole prompt.
    std::vector<llama_token> tokens;
    if (llama_vocab_get_add_bos(vocab)) tokens.push_back(llama_vocab_bos(vocab));
    for (const auto & part : prompt.parts) {
        if (part.text.empty()) continue;
        const auto piece = common_tokenize(vocab, part.text, false, !part.is_input);
        tokens.insert(tokens.end(), piece.begin(), piece.end());
    }
    if (llama_vocab_get_add_eos(vocab)) tokens.push_back(llama_vocab_eos(vocab));
    return tokens;
}

} // namespace

ModelMetadata inspect_model(const std::string & path) {
    if (path.empty() || path.find('\0') != std::string::npos) {
        throw Error(ErrorCode::file_unreadable, "Expected a local GGUF file path");
    }
    const auto file_path = std::filesystem::u8path(path);
#ifdef _WIN32
    const File file(_wfopen(file_path.c_str(), L"rb"), std::fclose);
#else
    const File file(std::fopen(file_path.c_str(), "rb"), std::fclose);
#endif
    std::error_code file_error;
    const auto size = std::filesystem::file_size(file_path, file_error);
    if (!file || file_error || size > std::numeric_limits<int64_t>::max()) {
        throw Error(ErrorCode::file_unreadable, "Could not read the local GGUF file");
    }
    const Gguf gguf(gguf_init_from_file_ptr(file.get(), {true, nullptr}), gguf_free);
    if (!gguf) {
        if (std::ferror(file.get())) {
            throw Error(ErrorCode::file_unreadable, "Could not read GGUF metadata");
        }
        throw Error(ErrorCode::invalid_gguf, "Invalid GGUF header or metadata");
    }
    check_model_file(gguf.get(), size);

    auto architecture = metadata_string(gguf.get(), "general.architecture");
    if (architecture.empty()) {
        throw Error(ErrorCode::invalid_gguf, "GGUF does not declare a model architecture");
    }
    std::string quantization;
    const auto type = gguf_find_key(gguf.get(), "general.file_type");
    if (type >= 0 && gguf_get_kv_type(gguf.get(), type) == GGUF_TYPE_UINT32) {
        const auto file_type = gguf_get_val_u32(gguf.get(), type);
        if (file_type < LLAMA_FTYPE_GUESSED) {
            quantization = llama_ftype_name(static_cast<llama_ftype>(file_type));
        }
    }
    return {
        metadata_string(gguf.get(), "general.name"), std::move(architecture),
        static_cast<int64_t>(size), std::move(quantization),
    };
}

LlamaSession::LlamaSession(const std::string & path, Cancellation & cancellation, const ProgressCallback & progress) {
    initialize_backend();
    const auto info = inspect_model(path);
    if (cancellation.load(std::memory_order_relaxed)) {
        throw Error(ErrorCode::cancelled, "Model loading cancelled");
    }
    LoadProgress reporter{cancellation, progress, nullptr};
    auto params = llama_model_default_params();
    static ggml_backend_dev_t cpu_only[] = {nullptr};
    params.devices = cpu_only;
    params.n_gpu_layers = 0;
    params.progress_callback_user_data = &reporter;
    params.progress_callback = [](float fraction, void * data) {
        auto & state = *static_cast<LoadProgress *>(data);
        if (state.cancellation.load(std::memory_order_relaxed)) return false;
        try {
            state.callback(fraction);
        } catch (...) {
            state.error = std::current_exception();
            return false;
        }
        return !state.cancellation.load(std::memory_order_relaxed);
    };
    ArchitectureCheck architecture_check;
    model.reset(llama_model_load_from_file(path.c_str(), params));
    if (reporter.error) std::rethrow_exception(reporter.error);
    if (cancellation.load(std::memory_order_relaxed)) {
        throw Error(ErrorCode::cancelled, "Model loading cancelled");
    }
    if (architecture_check.unsupported) {
        throw Error(ErrorCode::unsupported_model, "The model architecture is unsupported by this build");
    }
    if (!model) {
        throw Error(ErrorCode::load_failed, "llama.cpp could not load model weights");
    }
    if (!llama_model_has_decoder(model.get()) || llama_model_has_encoder(model.get())) {
        throw Error(ErrorCode::unsupported_model, "Expected a decoder-only text model");
    }
    const auto * model_template = llama_model_chat_template(model.get(), nullptr);
    if ((!model_template || !*model_template) && info.architecture != "qwen3") {
        throw Error(ErrorCode::unsupported_model, "The model does not provide a chat template");
    }
    try {
        chat_templates = common_chat_templates_init(model.get(), "");
    } catch (const std::bad_alloc &) {
        throw;
    } catch (const std::exception &) {
        throw Error(ErrorCode::template_failed, "Could not initialize the model's chat template");
    }
}

ContextOptions LlamaSession::configure(const ContextOptions & options) {
    if (options.n_ctx < 0 || options.n_threads <= 0 ||
        options.n_ubatch < 1 || options.n_batch < options.n_ubatch) {
        throw Error(ErrorCode::invalid_configuration, "Invalid CPU context parameters");
    }
    context.reset();
    auto params = llama_context_default_params();
    params.n_ctx = options.n_ctx;
    params.n_threads = options.n_threads;
    params.n_threads_batch = options.n_threads;
    params.n_batch = options.n_batch;
    params.n_ubatch = options.n_ubatch;
    params.offload_kqv = false;
    params.op_offload = false;
    context.reset(llama_init_from_model(model.get(), params));
    if (!context || !llama_get_memory(context.get()) || llama_n_ctx_seq(context.get()) > INT32_MAX) {
        context.reset();
        throw Error(ErrorCode::context_failed, "Could not initialize a CPU chat context");
    }
    return {
        static_cast<int>(llama_n_ctx_seq(context.get())), llama_n_threads(context.get()),
        static_cast<int>(llama_n_batch(context.get())), static_cast<int>(llama_n_ubatch(context.get())),
    };
}

FinishReason LlamaSession::generate(const ChatRequest & request, Cancellation & cancellation,
                                    const PromptCallback & on_prompt, const TokenCallback & on_token) {
    if (!context || request.history.size() % 2 != 0) {
        throw Error(ErrorCode::invalid_configuration, "A configured model and complete chat turns are required");
    }
    auto * ctx = context.get();
    const auto * vocab = llama_model_get_vocab(model.get());
    const auto capacity = llama_n_ctx_seq(ctx);
    const auto options = request.options;
    auto fitted = fit_prompt(request.history.size() / 2, capacity, options.n_predict, [&](std::size_t dropped) {
        if (cancellation.load(std::memory_order_relaxed)) {
            throw Error(ErrorCode::cancelled, "Prompt processing cancelled");
        }
        common_chat_templates_inputs input;
        input.add_generation_prompt = true;
        input.enable_thinking = false;
        input.force_pure_content = true;
        if (!request.system_prompt.empty()) {
            append_message(input, "system", request.system_prompt);
        }
        for (auto index = dropped * 2; index < request.history.size(); index += 2) {
            append_message(input, "user", request.history[index]);
            append_message(input, "assistant", request.history[index + 1]);
        }
        append_message(input, "user", request.prompt);
        try {
            const auto rendered = common_chat_templates_apply(chat_templates.get(), input);
            return tokenize_prompt(vocab, rendered.prompt);
        } catch (const std::bad_alloc &) {
            throw;
        } catch (const std::exception &) {
            throw Error(ErrorCode::template_failed, "Could not render the chat with the model's template");
        }
    });
    auto & tokens = fitted.tokens;
    if (tokens.empty() || tokens.size() >= capacity) {
        throw Error(ErrorCode::prompt_too_long, "The system prompt and question leave no room for an answer");
    }
    llama_memory_clear(llama_get_memory(ctx), true);
    Decoder decoder(ctx, cancellation);
    const auto batch_size = llama_n_batch(ctx);
    for (std::size_t offset = 0; offset < tokens.size(); offset += batch_size) {
        const auto count = static_cast<int>(std::min<std::size_t>(batch_size, tokens.size() - offset));
        if (!decoder.decode(tokens.data() + offset, count, offset + count == tokens.size())) {
            return FinishReason::cancelled;
        }
    }
    llama_synchronize(ctx);
    if (cancellation.load(std::memory_order_relaxed)) return FinishReason::cancelled;
    on_prompt(static_cast<int>(tokens.size()), static_cast<int>(fitted.dropped_turns));
    auto sampler = make_sampler(vocab, options, static_cast<int>(capacity));
    const auto window = options.repeat_last_n < 0 ? tokens.size() :
        std::min<std::size_t>(options.repeat_last_n, tokens.size());
    for (auto token = tokens.end() - window; token < tokens.end(); ++token) {
        llama_sampler_accept(sampler.get(), *token);
    }

    const auto remaining = capacity - tokens.size();
    const bool user_limit = options.n_predict > 0 && static_cast<std::size_t>(options.n_predict) <= remaining;
    const auto budget = user_limit ? static_cast<std::size_t>(options.n_predict) : remaining;
    for (std::size_t i = 0; i < budget; ++i) {
        if (cancellation.load(std::memory_order_relaxed)) return FinishReason::cancelled;
        auto token = llama_sampler_sample(sampler.get(), ctx, -1);
        if (llama_vocab_is_eog(vocab, token)) return FinishReason::end_of_generation;
        if (!on_token(common_token_to_piece(vocab, token, false))) {
            return cancellation.load(std::memory_order_relaxed) ? FinishReason::cancelled : FinishReason::stop_sequence;
        }
        if (i + 1 < budget && !decoder.decode(&token, 1, true)) {
            return FinishReason::cancelled;
        }
    }
    return user_limit ? FinishReason::token_limit : FinishReason::context_limit;
}

} // namespace llumo
