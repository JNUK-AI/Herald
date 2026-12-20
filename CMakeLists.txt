cmake_minimum_required(VERSION 3.22)

# Herald — Formally-verified OpenAI-compatible GGUF inference server.
# Exclusively C++23 (ISO/IEC 14882:2024) + standard library (REQ-007).
project(Herald VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(CTest)

add_subdirectory(lib/sse)
add_subdirectory(lib/json)
add_subdirectory(lib/http)
add_subdirectory(lib/gguf)
