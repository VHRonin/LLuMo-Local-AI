#include <jni.h>
#include <string>
#include "llama_session.h"

extern "C" JNIEXPORT jlong JNICALL
Java_com_example_native_1llama_NativeLib_loadModel(JNIEnv* env, jobject, jstring modelPath) {
    const char* path = env->GetStringUTFChars(modelPath, nullptr);
    auto* session = new LlamaSession();
    bool ok = session->loadModel(path);
    env->ReleaseStringUTFChars(modelPath, path);
    if (!ok) { delete session; return 0; }
    return reinterpret_cast<jlong>(session);
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_native_1llama_NativeLib_startChat(
        JNIEnv* env, jobject, jlong handle, jstring systemPrompt, jint nCtx) {
    const char* sp = env->GetStringUTFChars(systemPrompt, nullptr);
    bool ok = reinterpret_cast<LlamaSession*>(handle)->startChat(sp, nCtx);
    env->ReleaseStringUTFChars(systemPrompt, sp);
    return ok;
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_native_1llama_NativeLib_resetChat(JNIEnv*, jobject, jlong handle) {
    reinterpret_cast<LlamaSession*>(handle)->resetChat();
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_native_1llama_NativeLib_generateStreaming(
        JNIEnv* env, jobject, jlong handle, jstring message, jint nPredict, jobject callback) {
    const char* p = env->GetStringUTFChars(message, nullptr);

    jclass callbackClass = env->GetObjectClass(callback);
    jmethodID onTokenMethod = env->GetMethodID(callbackClass, "onToken", "(Ljava/lang/String;)V");

    auto onToken = [&](const std::string& piece) {
        jstring jPiece = env->NewStringUTF(piece.c_str());
        env->CallVoidMethod(callback, onTokenMethod, jPiece);
        env->DeleteLocalRef(jPiece);
    };

    reinterpret_cast<LlamaSession*>(handle)->generateStreaming(p, nPredict, onToken);
    env->ReleaseStringUTFChars(message, p);
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_native_1llama_NativeLib_freeModel(JNIEnv*, jobject, jlong handle) {
    delete reinterpret_cast<LlamaSession*>(handle);
}