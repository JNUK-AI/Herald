# REQ-007, REQ-008, REQ-009, REQ-010, REQ-011 / OCL-002.
# Embeds a standalone OpenCL C 1.2 source file into a generated C++23 header.

if(NOT DEFINED INPUT_FILE OR NOT DEFINED OUTPUT_FILE)
    message(FATAL_ERROR "EmbedKernels.cmake requires -DINPUT_FILE=... and -DOUTPUT_FILE=...")
endif()

file(READ "${INPUT_FILE}" CL_SOURCE)

# Reject accidental termination of the C++ raw string literal delimiter.
string(FIND "${CL_SOURCE}" ")HERALD_CL_EMBED\"" DELIM_POS)
if(NOT DELIM_POS EQUAL -1)
    message(FATAL_ERROR "OpenCL source ${INPUT_FILE} contains reserved delimiter ')HERALD_CL_EMBED\"'")
endif()

get_filename_component(OUTPUT_DIR "${OUTPUT_FILE}" DIRECTORY)
file(MAKE_DIRECTORY "${OUTPUT_DIR}")

file(WRITE "${OUTPUT_FILE}"
"#pragma once

// REQ-007, REQ-008, REQ-009, REQ-010, REQ-011 / OCL-002.
// Auto-generated from ${INPUT_FILE} by lib/opencl/cmake/EmbedKernels.cmake.

namespace OpenCL::Detail {

/// @brief Embedded OpenCL C 1.2 kernel program source literal (`REQ-008`, `REQ-009`, `OCL-002`).
inline constexpr char embeddedKernelSourceLiteral[] = R\"HERALD_CL_EMBED(
${CL_SOURCE}
)HERALD_CL_EMBED\";

} // namespace OpenCL::Detail
")
