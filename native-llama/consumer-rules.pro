-keep class com.example.native_llama.NativeBindings {
    native <methods>;
}
-keep class com.example.native_llama.NativeBridgeException {
    <init>(int, byte[]);
}
-keep class com.example.native_llama.NativeMetadata {
    <init>(byte[], byte[], long, byte[]);
}
-keepclassmembers class * implements com.example.native_llama.NativeProgressCallback {
    void onProgress(float);
}
-keepclassmembers class * implements com.example.native_llama.NativeGenerationCallback {
    void onPromptReady(int, int);
    boolean onToken(byte[]);
}
