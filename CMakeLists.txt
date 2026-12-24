cmake_minimum_required(VERSION 3.22)

# Herald — Formally-verified OpenAI-compatible GGUF inference server.
# Exclusively C++23 (ISO/IEC 14882:2024) + standard library (REQ-007).
project(Herald VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Default single-config builds to Release (-O3 -DNDEBUG) while honoring explicit Debug/sanitizer flags.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
endif()

include(CTest)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/Doxyfile.in"
    "${CMAKE_CURRENT_BINARY_DIR}/Doxyfile"
    @ONLY
)

set(VICTORIOS_LIBS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../victorios/userspace/libs" CACHE PATH "Path to VictoriOS external userspace libraries")
if(NOT EXISTS "${VICTORIOS_LIBS_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "VictoriOS libraries not found at VICTORIOS_LIBS_DIR='${VICTORIOS_LIBS_DIR}'")
endif()
set(VICTORIOS_LIBS_BUILD_TESTS OFF CACHE BOOL "" FORCE)
add_subdirectory("${VICTORIOS_LIBS_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/victorios_libs")

add_library(herald_core STATIC
    src/herald/types/Types.cpp
    src/herald/types/Schemas.cpp
    src/herald/types/ToolCalling.cpp
    src/herald/protocol/RequestHandler.cpp
    src/herald/protocol/ResponseSerializer.cpp
    src/herald/runner/ModelRunner.cpp
    src/herald/runner/DFlash2Drafter.cpp
    src/herald/runner/Qwen35Runner.cpp
    src/herald/runner/Qwen4ExpRunner.cpp
    src/herald/runner/Qwen4ExpState.cpp
    src/herald/runner/Qwen4ExpForward.cpp
    src/herald/runner/Qwen4ExpBatch.cpp
    src/herald/runner/Qwen4ExpTp.cpp
    src/herald/runner/Qwen4ExpSpec.cpp
    src/herald/runner/Qwen4ExpDecode.cpp
    src/herald/server/InferenceServer.cpp
    src/herald/server/TcpServer.cpp
)

target_include_directories(herald_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

target_link_libraries(herald_core
    PUBLIC
        sse
        json
        http
        gguf
        tokenizer
        speculative
        compute
        opencl
)

target_compile_features(herald_core PUBLIC cxx_std_23)
target_compile_options(herald_core PRIVATE -Wall -Wextra -Wpedantic -Werror -Werror=switch)

add_executable(herald
    src/herald/app/main.cpp
)
target_link_libraries(herald PRIVATE herald_core)
target_compile_options(herald PRIVATE -Wall -Wextra -Wpedantic -Werror -Werror=switch)

add_executable(herald_bench
    src/herald/bench/HeraldBench.cpp
)
target_link_libraries(herald_bench PRIVATE compute opencl gguf)
target_compile_features(herald_bench PRIVATE cxx_std_23)
target_compile_options(herald_bench PRIVATE -Wall -Wextra -Wpedantic -Werror -Werror=switch)

if(BUILD_TESTING)
    add_executable(herald_tests
        src/tests/HeraldServerTest.cpp
    )
    target_link_libraries(herald_tests PRIVATE herald_core)
    target_compile_options(herald_tests PRIVATE -Wall -Wextra -Wpedantic -Werror -Werror=switch)
    add_test(NAME herald_tests COMMAND herald_tests)
    set_tests_properties(herald_tests PROPERTIES LABELS "unit;system;performance")
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/vanguard/cmake/VanguardGates.cmake")
        include("${CMAKE_CURRENT_SOURCE_DIR}/tools/vanguard/cmake/VanguardGates.cmake")
        vanguard_register_gates(
            VANGUARD_DIR "${CMAKE_CURRENT_SOURCE_DIR}/tools/vanguard"
            CONFIG "${CMAKE_CURRENT_SOURCE_DIR}/vanguard.toml"
            ENABLE_DAG
            ENABLE_TEST_MATRIX
            ENABLE_CODE_STANDARDS
            ENABLE_COMMIT_REPORT
        )
    endif()
endif()
