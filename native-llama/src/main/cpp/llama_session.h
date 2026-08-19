#pragma once
#include <string>
#include <functional>

using TokenCallback = std::function<void(const std::string&)>;


class LlamaSession {
public:
    ~LlamaSession();
    bool loadModel(const std::string& modelPath);
    std::string generate(const std::string& userPrompt, int nPredict);
    void generateStreaming(const std::string& prompt, int nPredict, const TokenCallback& onToken);

private:
    struct llama_model* model = nullptr;
};