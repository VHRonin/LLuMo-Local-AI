cmake_minimum_required(VERSION 3.22.1)
project(native_llama LANGUAGES C CXX)

set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_MTMD OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
set(LLAMA_LLGUIDANCE OFF CACHE BOOL "" FORCE)

set(GGML_CPU ON CACHE BOOL "" FORCE)
foreach(backend IN ITEMS BACKEND_DL BLAS CUDA HIP MUSA METAL VULKAN WEBGPU ZDNN SYCL
        OPENCL OPENVINO HEXAGON RPC VIRTGPU VIRTGPU_BACKEND CANN ZENDNN ET)
    set(GGML_${backend} OFF CACHE BOOL "" FORCE)
endforeach()

add_subdirectory(llama.cpp)

add_library(native_llama SHARED native_llama.cpp llama_session.cpp)
target_compile_features(native_llama PRIVATE cxx_std_17)
target_link_libraries(native_llama PRIVATE llama-common)

if(ANDROID)
    target_link_libraries(native_llama PRIVATE log)
else()
    find_package(JNI REQUIRED)
    target_include_directories(native_llama PRIVATE ${JNI_INCLUDE_DIRS})
endif()

option(NATIVE_LLAMA_BUILD_TESTS "Build host-side tests for the native bridge" OFF)
if(NATIVE_LLAMA_BUILD_TESTS)
    enable_testing()
    add_executable(context_window_test ../../test/cpp/context_window_test.cpp)
    target_compile_features(context_window_test PRIVATE cxx_std_17)
    target_include_directories(context_window_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    add_test(NAME context_window_test COMMAND context_window_test)
endif()
