cmake_minimum_required(VERSION 3.16)
project(cb_kernels CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
find_package(Threads REQUIRED)

# Scalar baseline: vectorization explicitly OFF so "scalar" is honest.
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  set(NOVEC -fno-vectorize -fno-slp-vectorize)
else()
  set(NOVEC -fno-tree-vectorize -fno-tree-slp-vectorize)
endif()

add_library(cb_scalar OBJECT scalar_reference.cpp)
target_compile_options(cb_scalar PRIVATE -O2 ${NOVEC})
add_library(cb_fast OBJECT autovec.cpp neon_optimized.cpp)
# -ffp-contract=fast allows FMA; no -ffast-math, so float reductions keep IEEE order unless written otherwise.
target_compile_options(cb_fast PRIVATE -O3 -ffp-contract=fast)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
  target_compile_options(cb_fast PRIVATE -mcpu=native)
endif()

add_library(cb_kernels STATIC $<TARGET_OBJECTS:cb_scalar> $<TARGET_OBJECTS:cb_fast>)
target_link_libraries(cb_kernels PUBLIC Threads::Threads)

add_executable(cb_kernel_test correctness_test.cpp)
target_link_libraries(cb_kernel_test cb_kernels)
add_executable(cb_kernel_bench benchmark.cpp)
target_compile_options(cb_kernel_bench PRIVATE -O2)
target_link_libraries(cb_kernel_bench cb_kernels)

add_executable(cb_bandwidth_peak bandwidth_peak.cpp)
target_compile_options(cb_bandwidth_peak PRIVATE -O2)
target_link_libraries(cb_bandwidth_peak cb_kernels)

enable_testing()
add_test(NAME kernel_correctness COMMAND cb_kernel_test)
