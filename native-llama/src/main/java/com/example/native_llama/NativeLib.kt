package com.example.native_llama

class NativeLib {

    /**
     * A native method that is implemented by the 'native_llama' native library,
     * which is packaged with this application.
     */
    external fun stringFromJNI(): String
    external fun loadModel(path: String): Long
    external fun generate(handle: Long, prompt: String): String
    external fun freeModel(handle: Long)
    external fun generateStreaming(handle: Long, prompt: String, nPredict: Int, callback: TokenCallback)

    companion object {
        // Used to load the 'native_llama' library on application startup.
        init {
            System.loadLibrary("native_llama")
        }
    }
}