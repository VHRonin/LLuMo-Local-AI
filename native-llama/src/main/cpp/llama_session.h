#pragma once
#include <string>
#include <functional>

struct llama_model;
struct llama_context;
struct llama_sampler;
struct llama_vocab;

using TokenCallback = std::function<void(const std::string&)>;

class LlamaSession {
public:
    ~LlamaSession();
    bool loadModel(const std::string& modelPath);
    bool startChat(const std::string& systemPrompt, int nCtx = 4096);
    void resetChat();
    void generateStreaming(const std::string& userMessage, int nPredict, const TokenCallback& onToken);

private:
    bool decodeText(const std::string& text, bool addSpecial);
    bool ensureSpace(int nNewTokens);

    llama_model* model = nullptr;
    llama_context* ctx = nullptr;
    llama_sampler* smpl = nullptr;
    const llama_vocab* vocab = nullptr;

    int n_ctx = 4096;
    int n_past = 0;
    bool chatStarted = false;
    std::string systemPromptCache;
};