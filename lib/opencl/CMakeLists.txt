cmake_minimum_required(VERSION 3.22)

# Standalone reusable dlopen OpenCL 1.2/3.0 Compute::Backend library.
# Zero link-time OpenCL SDK dependency; loads libOpenCL.so via POSIX.1-2024 dlopen.
# Governed by Herald REQ-007, REQ-008, REQ-009, REQ-010, and REQ-011 (library reqs OCL-001..OCL-004).
project(opencl VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(opencl STATIC
    src/Loader.cpp
    src/Kernels.cpp
    src/OpenCLBackend.cpp
)

target_include_directories(opencl
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

target_link_libraries(opencl
    PUBLIC
        compute
    PRIVATE
        ${CMAKE_DL_LIBS}
)

target_compile_features(opencl PUBLIC cxx_std_23)
target_compile_options(opencl PRIVATE -Wall -Wextra -Wpedantic -Werror -Werror=switch)

include(CTest)
if(BUILD_TESTING)
    add_executable(opencl_tests
        tests/OpenCLTest.cpp
    )
    target_link_libraries(opencl_tests PRIVATE opencl)
    target_compile_options(opencl_tests PRIVATE -Wall -Wextra -Wpedantic -Werror -Werror=switch)
    add_test(NAME opencl_tests COMMAND opencl_tests)
endif()
