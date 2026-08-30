#include "llama_session.h"
#include "llama.h"
#include <vector>
#include <algorithm>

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

bool LlamaSession::startChat(const std::string& systemPrompt, int nCtx) {
    if (!model) return false;

    if (ctx) { llama_free(ctx); ctx = nullptr; }
    if (smpl) { llama_sampler_free(smpl); smpl = nullptr; }

    vocab = llama_model_get_vocab(model);
    n_ctx = nCtx;
    n_past = 0;
    systemPromptCache = systemPrompt;
    chatStarted = false; // на время инициализации, чтобы decodeText не пытался вызвать ensureSpace рекурсивно

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = n_ctx;
    ctx_params.n_batch = 512;
    ctx_params.n_threads = 4;
    ctx_params.n_threads_batch = 4;

    ctx = llama_init_from_model(model, ctx_params);
    if (!ctx) return false;

    auto sparams = llama_sampler_chain_default_params();
    smpl = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(smpl, llama_sampler_init_penalties(
            llama_vocab_n_tokens(vocab), 64, 1.3f, 0.0f, 0.0f));
    llama_sampler_chain_add(smpl, llama_sampler_init_top_k(40));
    llama_sampler_chain_add(smpl, llama_sampler_init_top_p(0.9f, 1));
    llama_sampler_chain_add(smpl, llama_sampler_init_temp(0.7f));
    llama_sampler_chain_add(smpl, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));

    std::string sys = "<|im_start|>system\n" + systemPrompt + "<|im_end|>\n";
    if (!decodeText(sys, /*addSpecial=*/true)) return false;

    chatStarted = true;
    return true;
}

void LlamaSession::resetChat() {
    if (systemPromptCache.empty() && !chatStarted) return;
    startChat(systemPromptCache, n_ctx);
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

bool LlamaSession::decodeText(const std::string& text, bool addSpecial) {
    int n_tokens = -llama_tokenize(vocab, text.c_str(), (int)text.size(), nullptr, 0, addSpecial, true);
    std::vector<llama_token> tokens(n_tokens);
    llama_tokenize(vocab, text.c_str(), (int)text.size(), tokens.data(), (int)tokens.size(), addSpecial, true);

    const int n_batch = 512;
    for (size_t i = 0; i < tokens.size(); i += n_batch) {
        int chunkLen = (int)std::min<size_t>(n_batch, tokens.size() - i);
        llama_batch batch = llama_batch_get_one(tokens.data() + i, chunkLen);
        if (llama_decode(ctx, batch)) return false;
        n_past += chunkLen;
    }
    return true;
}

bool LlamaSession::ensureSpace(int nNewTokens) {
    if (!chatStarted) return true; // системный промпт при инициализации не проверяем
    if (n_past + nNewTokens < n_ctx) return true;

    // Контекст переполнен. Наивная стратегия: начинаем чат заново,
    // сохранив системный промпт — старая история диалога теряется.
    // TODO: для сохранения давних сообщений при переполнении нужен
    // sliding-window (сдвиг/обрезка KV-cache), это отдельная доработка.
    resetChat();
    return n_past + nNewTokens < n_ctx;
}

void LlamaSession::generateStreaming(const std::string& userMessage, int nPredict, const TokenCallback& onToken) {
    if (!ctx || !chatStarted) return;

    std::string turn = "<|im_start|>user\n" + userMessage + "<|im_end|>\n<|im_start|>assistant\n";

    int n_needed = -llama_tokenize(vocab, turn.c_str(), (int)turn.size(), nullptr, 0, false, true);
    if (!ensureSpace(n_needed + nPredict)) return; // даже после сброса не влезает

    if (!decodeText(turn, /*addSpecial=*/false)) return;

    std::string pending;
    int generated = 0;

    while (generated < nPredict) {
        llama_token id = llama_sampler_sample(smpl, ctx, -1);
        if (llama_vocab_is_eog(vocab, id)) break;

        char buf[128];
        int n = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, true);
        pending.append(buf, n);

        if (isUtf8Complete(pending)) {
            onToken(pending);
            pending.clear();
        }

        llama_batch batch = llama_batch_get_one(&id, 1);
        if (llama_decode(ctx, batch)) break;
        n_past += 1;
        generated++;
    }

    if (!pending.empty()) onToken(pending);

    // Закрываем ход ассистента в контексте, чтобы следующее сообщение
    // пользователя продолжило диалог, а не "влезло" в незакрытый ход.
    decodeText("<|im_end|>\n", /*addSpecial=*/false);
}

LlamaSession::~LlamaSession() {
    if (smpl) llama_sampler_free(smpl);
    if (ctx) llama_free(ctx);
    if (model) llama_model_free(model);
}