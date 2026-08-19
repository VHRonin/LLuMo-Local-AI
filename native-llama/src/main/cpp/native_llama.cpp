#include <jni.h>
#include <string>
#include "llama_session.h"

extern "C" JNIEXPORT jstring JNICALL
Java_com_example_native_1llama_NativeLib_stringFromJNI(
        JNIEnv* env,
        jobject /* this */) {
    std::string hello = "Hello from C++";
    return env->NewStringUTF(hello.c_str());
}

extern "C" JNIEXPORT jlong JNICALL
Java_com_example_native_1llama_NativeLib_loadModel(JNIEnv* env, jobject, jstring modelPath) {
    const char* path = env->GetStringUTFChars(modelPath, nullptr);
    auto* session = new LlamaSession();
    bool ok = session->loadModel(path);
    env->ReleaseStringUTFChars(modelPath, path);
    if (!ok) { delete session; return 0; }
    return reinterpret_cast<jlong>(session);
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_example_native_1llama_NativeLib_generate(JNIEnv* env, jobject, jlong handle, jstring prompt) {
    const char* p = env->GetStringUTFChars(prompt, nullptr);
    std::string result = reinterpret_cast<LlamaSession*>(handle)->generate(p, 128);
    env->ReleaseStringUTFChars(prompt, p);
    return env->NewStringUTF(result.c_str());
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_native_1llama_NativeLib_freeModel(JNIEnv*, jobject, jlong handle) {
    delete reinterpret_cast<LlamaSession*>(handle);
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_native_1llama_NativeLib_generateStreaming(
        JNIEnv* env, jobject, jlong handle, jstring prompt, jint nPredict, jobject callback) {
const char* p = env->GetStringUTFChars(prompt, nullptr);

jclass callbackClass = env->GetObjectClass(callback);
jmethodID onTokenMethod = env->GetMethodID(callbackClass, "onToken", "(Ljava/lang/String;)V");

auto onToken = [&](const std::string& piece) {
    jstring jPiece = env->NewStringUTF(piece.c_str());
    env->CallVoidMethod(callback, onTokenMethod, jPiece);
    env->DeleteLocalRef(jPiece);
};

reinterpret_cast<LlamaSession*>(handle)->generateStreaming(p, nPredict, onToken);
env->ReleaseStringUTFChars(prompt, p);
}