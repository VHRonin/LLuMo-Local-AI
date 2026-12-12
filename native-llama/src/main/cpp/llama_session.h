#pragma once

#include "llama.h"
#include "chat.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace llumo {

// These values are shared with NativeError and FinishReason in Kotlin.
enum class ErrorCode {
    invalid_configuration, file_unreadable, invalid_gguf, unsupported_model,
    load_failed, context_failed, configuration_changed, unloading, template_failed,
    prompt_too_long, decode_failed, out_of_memory, closed, cancelled, native_failure,
};

class Error : public std::runtime_error {
public:
    ErrorCode code;
    Error(ErrorCode code, const char * message) : std::runtime_error(message), code(code) {}
};

enum class FinishReason { end_of_generation, stop_sequence, token_limit, context_limit, cancelled };

struct ModelMetadata {
    std::string name;
    std::string architecture;
    int64_t file_size;
    std::string quantization;
};

struct ContextOptions {
    int n_ctx;
    int n_threads;
    int n_batch;
    int n_ubatch;
};

struct GenerationOptions {
    int n_predict;
    float temperature;
    float top_p;
    int top_k;
    float min_p;
    float typical_p;
    int64_t seed;
    float repeat_penalty;
    int repeat_last_n;
    float frequency_penalty;
    float presence_penalty;
};

struct ChatRequest {
    std::string system_prompt;
    std::vector<std::string> history;
    std::string prompt;
    GenerationOptions options;
};

using Cancellation = std::atomic_bool;
using ProgressCallback = std::function<void(float)>;
using PromptCallback = std::function<void(int, int)>;
using TokenCallback = std::function<bool(std::string_view)>;

ModelMetadata inspect_model(const std::string & path);

class LlamaSession {
public:
    LlamaSession(const std::string & path, Cancellation & cancellation, const ProgressCallback & progress);
    ContextOptions configure(const ContextOptions & options);
    FinishReason generate(const ChatRequest & request, Cancellation & cancellation,
                          const PromptCallback & on_prompt, const TokenCallback & on_token);

private:
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model{nullptr, llama_model_free};
    std::unique_ptr<llama_context, decltype(&llama_free)> context{nullptr, llama_free};
    common_chat_templates_ptr chat_templates;
};

} // namespace llumo
