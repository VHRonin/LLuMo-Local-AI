package com.example.native_llama

class NativeLib {

    /**
     * A native method that is implemented by the 'native_llama' native library,
     * which is packaged with this application.
     */
    external fun stringFromJNI(): String

    companion object {
        // Used to load the 'native_llama' library on application startup.
        init {
            System.loadLibrary("native_llama")
        }
    }
}