cmake_minimum_required(VERSION 3.18)

project(Half2LmHeadPlugin LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 87)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(CUDAToolkit REQUIRED)

find_path(TRT_INCLUDE_DIR
    NAMES NvInfer.h
    PATHS /usr/include/aarch64-linux-gnu
)

find_library(TRT_LIBRARY
    NAMES nvinfer
    PATHS /usr/lib/aarch64-linux-gnu
)

if(NOT TRT_INCLUDE_DIR OR NOT TRT_LIBRARY)
    message(FATAL_ERROR "TensorRT not found")
endif()

add_library(half2_lm_head_plugin SHARED
    src/half2LmHeadPlugin.cu
)

target_include_directories(
    half2_lm_head_plugin PRIVATE
    ${TRT_INCLUDE_DIR}
)

target_link_libraries(
    half2_lm_head_plugin PRIVATE
    ${TRT_LIBRARY}
    CUDA::cudart
)

target_compile_options(
    half2_lm_head_plugin PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v>
)
