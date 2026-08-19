package com.example.native_llama

interface TokenCallback {
    fun onToken(token: String)
}