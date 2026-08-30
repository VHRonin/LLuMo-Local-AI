package com.example.native_llama

class NativeLib {
    external fun loadModel(path: String): Long
    external fun startChat(handle: Long, systemPrompt: String, nCtx: Int): Boolean
    external fun resetChat(handle: Long)
    external fun generateStreaming(handle: Long, message: String, nPredict: Int, callback: TokenCallback)
    external fun freeModel(handle: Long)

    companion object {
        init {
            System.loadLibrary("native_llama")
        }
    }
}