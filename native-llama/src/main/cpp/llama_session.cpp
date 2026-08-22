#include "llama_session.h"
#include "llama.h"
#include <vector>

bool LlamaSession::loadModel(const std::string& modelPath) {
    static bool backendsLoaded = false;
    if (!backendsLoaded) {
        ggml_backend_load_all();
        backendsLoaded = true;
    }
    llama_model_params params = llama_model_default_params();
    model = llama_model_load_from_file(modelPath.c_str(), params);
    return model != nullptr;
}

std::string LlamaSession::generate(const std::string& userPrompt, int nPredict) {
    if (!model) return "";
    std::string prompt =
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\n" + userPrompt + "<|im_end|>\n"
                                                "<|im_start|>assistant\n";

    const llama_vocab* vocab = llama_model_get_vocab(model);
    int n_prompt = -llama_tokenize(vocab, prompt.c_str(), (int)prompt.size(), nullptr, 0, true, true);
    std::vector<llama_token> tokens(n_prompt);
    llama_tokenize(vocab, prompt.c_str(), (int)prompt.size(), tokens.data(), (int)tokens.size(), true, true);

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = n_prompt + nPredict - 1;
    ctx_params.n_batch = n_prompt;
    llama_context* ctx = llama_init_from_model(model, ctx_params);

    auto sparams = llama_sampler_chain_default_params();
    llama_sampler* smpl = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(smpl, llama_sampler_init_penalties(
            llama_vocab_n_tokens(vocab), 64, 1.3f, 0.0f, 0.0f));
    llama_sampler_chain_add(smpl, llama_sampler_init_top_k(40));
    llama_sampler_chain_add(smpl, llama_sampler_init_top_p(0.9f, 1));
    llama_sampler_chain_add(smpl, llama_sampler_init_temp(0.7f));
    llama_sampler_chain_add(smpl, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));

    llama_batch batch = llama_batch_get_one(tokens.data(), (int)tokens.size());
    std::string result;

    for (int n_pos = 0; n_pos + batch.n_tokens < n_prompt + nPredict; ) {
        if (llama_decode(ctx, batch)) break;
        n_pos += batch.n_tokens;

        llama_token id = llama_sampler_sample(smpl, ctx, -1);
        if (llama_vocab_is_eog(vocab, id)) break;

        char buf[128];
        int n = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, true);
        result.append(buf, n);
        batch = llama_batch_get_one(&id, 1);
    }

    llama_sampler_free(smpl);
    llama_free(ctx);
    return result;
}

static bool isUtf8Complete(const std::string& s) {
    if (s.empty()) return true;
    int i = (int)s.size() - 1;
    int contBytes = 0;
    while (i >= 0 && (((unsigned char)s[i]) & 0xC0) == 0x80) { // байт-продолжение: 10xxxxxx
        contBytes++;
        i--;
    }
    if (i < 0) return false;
    unsigned char lead = (unsigned char)s[i];
    int expected;
    if ((lead & 0x80) == 0x00) expected = 1;       // ASCII
    else if ((lead & 0xE0) == 0xC0) expected = 2;
    else if ((lead & 0xF0) == 0xE0) expected = 3;
    else if ((lead & 0xF8) == 0xF0) expected = 4;
    else return false;
    return (contBytes + 1) == expected;
}

void LlamaSession::generateStreaming(const std::string& userPrompt, int nPredict, const TokenCallback& onToken) {
    if (!model) return;
    std::string prompt =
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\n" + userPrompt + "<|im_end|>\n"
                                                "<|im_start|>assistant\n";

    const llama_vocab* vocab = llama_model_get_vocab(model);
    int n_prompt = -llama_tokenize(vocab, prompt.c_str(), (int)prompt.size(), nullptr, 0, true, true);
    std::vector<llama_token> tokens(n_prompt);
    llama_tokenize(vocab, prompt.c_str(), (int)prompt.size(), tokens.data(), (int)tokens.size(), true, true);

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = n_prompt + nPredict - 1;
    ctx_params.n_batch = n_prompt;
    ///

    ctx_params.n_threads = 4;
    ctx_params.n_threads_batch = 4;

    ///
    llama_context* ctx = llama_init_from_model(model, ctx_params);

    auto sparams = llama_sampler_chain_default_params();
    llama_sampler* smpl = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(smpl, llama_sampler_init_penalties(
            llama_vocab_n_tokens(vocab), 64, 1.3f, 0.0f, 0.0f));
    llama_sampler_chain_add(smpl, llama_sampler_init_top_k(40));
    llama_sampler_chain_add(smpl, llama_sampler_init_top_p(0.9f, 1));
    llama_sampler_chain_add(smpl, llama_sampler_init_temp(0.7f));
    llama_sampler_chain_add(smpl, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));

    llama_batch batch = llama_batch_get_one(tokens.data(), (int)tokens.size());
//    std::string result;

    std::string pending;   // буфер незавершённых байт

    for (int n_pos = 0; n_pos + batch.n_tokens < n_prompt + nPredict; ) {
        if (llama_decode(ctx, batch)) break;
        n_pos += batch.n_tokens;

        llama_token id = llama_sampler_sample(smpl, ctx, -1);
        if (llama_vocab_is_eog(vocab, id)) break;

        char buf[128];
        int n = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, true);
        pending.append(buf, n);

        if (isUtf8Complete(pending)) {
            onToken(pending);
            pending.clear();
        }
        // если не завершён — просто копим дальше, к следующему токену

        batch = llama_batch_get_one(&id, 1);
    }

    if (!pending.empty()) onToken(pending); // остаток на выходе из цикла

    llama_sampler_free(smpl);
    llama_free(ctx);
}

LlamaSession::~LlamaSession() {
    if (model) llama_model_free(model);
}