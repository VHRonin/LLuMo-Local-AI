#include "llama_session.h"

#include <jni.h>

#include <limits>
#include <new>

namespace {

struct JavaException {};

void check_java(JNIEnv * env) {
    if (env->ExceptionCheck()) throw JavaException{};
}

template<typename T>
struct LocalRef {
    JNIEnv * env;
    T value;
    ~LocalRef() { if (value) env->DeleteLocalRef(value); }
};

std::string read_bytes(JNIEnv * env, jbyteArray bytes) {
    if (!bytes) return {};
    std::string result(env->GetArrayLength(bytes), '\0');
    if (!result.empty()) {
        env->GetByteArrayRegion(bytes, 0, static_cast<jsize>(result.size()), reinterpret_cast<jbyte *>(result.data()));
        check_java(env);
    }
    return result;
}

jbyteArray write_bytes(JNIEnv * env, std::string_view text) {
    if (text.size() > std::numeric_limits<jsize>::max()) {
        throw llumo::Error(llumo::ErrorCode::native_failure, "The native response is too large");
    }
    auto result = env->NewByteArray(static_cast<jsize>(text.size()));
    check_java(env);
    if (!text.empty()) {
        env->SetByteArrayRegion(result, 0, static_cast<jsize>(text.size()), reinterpret_cast<const jbyte *>(text.data()));
        check_java(env);
    }
    return result;
}

void throw_java(JNIEnv * env, llumo::ErrorCode code, const char * description) noexcept {
    if (env->ExceptionCheck()) return;
    const LocalRef<jclass> type{env, env->FindClass("com/example/native_llama/NativeBridgeException")};
    if (!type.value) return;
    const auto constructor = env->GetMethodID(type.value, "<init>", "(I[B)V");
    if (!constructor) return;
    try {
        const LocalRef<jbyteArray> message{env, write_bytes(env, description)};
        const LocalRef<jthrowable> error{
            env, static_cast<jthrowable>(env->NewObject(type.value, constructor, static_cast<jint>(code), message.value)),
        };
        if (error.value) env->Throw(error.value);
    } catch (const JavaException &) {
        // The JVM already reports the failure.
    } catch (...) {
        const LocalRef<jclass> fallback{env, env->FindClass("java/lang/RuntimeException")};
        if (fallback.value) env->ThrowNew(fallback.value, "Native operation failed");
    }
}

template<typename Result, typename Function>
Result jni_call(JNIEnv * env, Result failure, Function function) noexcept {
    try {
        return function();
    } catch (const JavaException &) {
        // Preserve the original Java exception.
    } catch (const llumo::Error & error) {
        throw_java(env, error.code, error.what());
    } catch (const std::bad_alloc &) {
        throw_java(env, llumo::ErrorCode::out_of_memory, "Insufficient memory");
    } catch (const std::exception & error) {
        throw_java(env, llumo::ErrorCode::native_failure, error.what());
    } catch (...) {
        throw_java(env, llumo::ErrorCode::native_failure, "Native operation failed");
    }
    return failure;
}

template<typename T>
T * from_handle(jlong handle) {
    auto * pointer = reinterpret_cast<T *>(static_cast<std::intptr_t>(handle));
    if (!pointer) {
        throw llumo::Error(llumo::ErrorCode::invalid_configuration, "The native handle is invalid");
    }
    return pointer;
}

template<typename T>
jlong to_handle(T * pointer) {
    return static_cast<jlong>(reinterpret_cast<std::intptr_t>(pointer));
}

} // namespace

extern "C" JNIEXPORT jobject JNICALL
Java_com_example_native_1llama_NativeBindings_inspectModel(JNIEnv * env, jobject, jbyteArray path) {
    return jni_call<jobject>(env, nullptr, [&] {
        const auto info = llumo::inspect_model(read_bytes(env, path));
        const LocalRef<jclass> type{env, env->FindClass("com/example/native_llama/NativeMetadata")};
        check_java(env);
        const auto constructor = env->GetMethodID(type.value, "<init>", "([B[BJ[B)V");
        check_java(env);
        const LocalRef<jbyteArray> name{env, write_bytes(env, info.name)};
        const LocalRef<jbyteArray> architecture{env, write_bytes(env, info.architecture)};
        const LocalRef<jbyteArray> quantization{env, info.quantization.empty() ? nullptr : write_bytes(env, info.quantization)};
        auto result = env->NewObject(
            type.value, constructor, name.value, architecture.value, static_cast<jlong>(info.file_size), quantization.value);
        check_java(env);
        return result;
    });
}

extern "C" JNIEXPORT jlong JNICALL
Java_com_example_native_1llama_NativeBindings_loadModel(
        JNIEnv * env, jobject, jbyteArray path, jlong cancellation, jobject callback) {
    return jni_call<jlong>(env, 0, [&] {
        const LocalRef<jclass> type{env, env->GetObjectClass(callback)};
        check_java(env);
        const auto on_progress = env->GetMethodID(type.value, "onProgress", "(F)V");
        check_java(env);
        auto session = std::make_unique<llumo::LlamaSession>(
            read_bytes(env, path), *from_handle<llumo::Cancellation>(cancellation), [&](float progress) {
                env->CallVoidMethod(callback, on_progress, static_cast<jfloat>(progress));
                check_java(env);
            });
        return to_handle(session.release());
    });
}

extern "C" JNIEXPORT jintArray JNICALL
Java_com_example_native_1llama_NativeBindings_configure(
        JNIEnv * env, jobject, jlong model, jint n_ctx, jint n_threads, jint n_batch, jint n_ubatch) {
    return jni_call<jintArray>(env, nullptr, [&] {
        const auto options = from_handle<llumo::LlamaSession>(model)->configure({n_ctx, n_threads, n_batch, n_ubatch});
        const jint values[] = {options.n_ctx, options.n_threads, options.n_batch, options.n_ubatch};
        const auto result = env->NewIntArray(4);
        check_java(env);
        env->SetIntArrayRegion(result, 0, 4, values);
        check_java(env);
        return result;
    });
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_native_1llama_NativeBindings_releaseModel(JNIEnv *, jobject, jlong model) {
    delete reinterpret_cast<llumo::LlamaSession *>(static_cast<std::intptr_t>(model));
}

extern "C" JNIEXPORT jint JNICALL
Java_com_example_native_1llama_NativeBindings_generate(
        JNIEnv * env, jobject, jlong model, jbyteArray system, jobjectArray history, jbyteArray prompt,
        jint n_predict, jfloat temperature, jfloat top_p, jint top_k, jfloat min_p, jfloat typical_p, jlong seed,
        jfloat repeat_penalty, jint repeat_last_n, jfloat frequency_penalty, jfloat presence_penalty,
        jlong cancellation, jobject callback) {
    return jni_call<jint>(env, -1, [&] {
        llumo::ChatRequest request{
            read_bytes(env, system), {}, read_bytes(env, prompt),
            {n_predict, temperature, top_p, top_k, min_p, typical_p, seed,
             repeat_penalty, repeat_last_n, frequency_penalty, presence_penalty},
        };
        const auto size = env->GetArrayLength(history);
        request.history.reserve(size);
        for (jsize i = 0; i < size; ++i) {
            const LocalRef<jbyteArray> part{env, static_cast<jbyteArray>(env->GetObjectArrayElement(history, i))};
            check_java(env);
            request.history.emplace_back(read_bytes(env, part.value));
        }
        const LocalRef<jclass> type{env, env->GetObjectClass(callback)};
        check_java(env);
        const auto on_prompt = env->GetMethodID(type.value, "onPromptReady", "(II)V");
        check_java(env);
        const auto on_token = env->GetMethodID(type.value, "onToken", "([B)Z");
        check_java(env);
        const auto reason = from_handle<llumo::LlamaSession>(model)->generate(
            request, *from_handle<llumo::Cancellation>(cancellation),
            [&](int tokens, int dropped) {
                env->CallVoidMethod(callback, on_prompt, static_cast<jint>(tokens), static_cast<jint>(dropped));
                check_java(env);
            },
            [&](std::string_view piece) {
                const LocalRef<jbyteArray> bytes{env, write_bytes(env, piece)};
                const auto keep_going = env->CallBooleanMethod(callback, on_token, bytes.value);
                check_java(env);
                return keep_going == JNI_TRUE;
            });
        return static_cast<jint>(reason);
    });
}

extern "C" JNIEXPORT jlong JNICALL
Java_com_example_native_1llama_NativeBindings_createCancellation(JNIEnv * env, jobject) {
    return jni_call<jlong>(env, 0, [] { return to_handle(new llumo::Cancellation(false)); });
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_native_1llama_NativeBindings_cancel(JNIEnv * env, jobject, jlong handle) {
    jni_call<int>(env, 0, [&] {
        from_handle<llumo::Cancellation>(handle)->store(true, std::memory_order_relaxed);
        return 0;
    });
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_native_1llama_NativeBindings_releaseCancellation(JNIEnv *, jobject, jlong handle) {
    delete reinterpret_cast<llumo::Cancellation *>(static_cast<std::intptr_t>(handle));
}
