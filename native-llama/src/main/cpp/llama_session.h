#pragma once
#include <string>

class LlamaSession {
public:
    ~LlamaSession();
    bool loadModel(const std::string& modelPath);
    std::string generate(const std::string& userPrompt, int nPredict);

private:
    struct llama_model* model = nullptr;
};