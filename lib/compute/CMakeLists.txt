cmake_minimum_required(VERSION 3.22)

# Standalone reusable pluggable compute-backend HAL and C++23 CPU reference backend.
# Separates portable generic/ kernels from hardware/model-specific x86_64/generic/ optimizations.
# Governed by Herald REQ-007, REQ-008, REQ-009, REQ-010, and REQ-011 (library reqs COMP-001..COMP-005).
project(compute VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(compute STATIC
    src/CpuBackend.cpp
    kernels/generic/CoreKernels.cpp
    kernels/generic/QuantKernels.cpp
    kernels/generic/qwen/qwen35/Qwen35Kernels.cpp
    kernels/x86_64/generic/ThreadPool.cpp
    kernels/x86_64/generic/X8664Kernels.cpp
    kernels/x86_64/generic/qwen/qwen35/X8664Qwen35Kernels.cpp
)

target_include_directories(compute
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels"
)

target_link_libraries(compute PUBLIC gguf)
target_compile_features(compute PUBLIC cxx_std_23)
target_compile_options(compute PRIVATE -Wall -Wextra -Wpedantic -Werror -Werror=switch)

include(CTest)
if(BUILD_TESTING)
    add_executable(compute_tests
        tests/ComputeTest.cpp
    )
    target_link_libraries(compute_tests PRIVATE compute)
    target_compile_options(compute_tests PRIVATE -Wall -Wextra -Wpedantic -Werror -Werror=switch)
    add_test(NAME compute_tests COMMAND compute_tests)
endif()
