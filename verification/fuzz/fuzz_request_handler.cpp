// REQ-001-01, REQ-004-02, REQ-013-01, REQ-016-01.
/// @file
/// @brief Bounded libFuzzer harness for Herald HTTP, JSON, tool-call, and thinking parsers.
/// @details Self-contained single-TU harness exercising untrusted byte buffers against
///          `RequestHandler`, `StreamingToolCallParser`, `StreamingThinkingParser`, and
///          `ResponseSerializer::serializeError` under ASan+UBSan from any working directory.

#include "herald/protocol/RequestHandler.hpp"
#include "herald/protocol/ResponseSerializer.hpp"
#include "herald/types/ToolCalling.hpp"

// Include required implementation units relative to this file so Vanguard's single-source
// libFuzzer invocation links cleanly regardless of the caller's working directory.
#include "../../../victorios/userspace/libs/http/src/Parser.cpp"
#include "../../../victorios/userspace/libs/http/src/Types.cpp"
#include "../../../victorios/userspace/libs/json/src/Constraint.cpp"
#include "../../../victorios/userspace/libs/json/src/ConstraintMask.cpp"
#include "../../../victorios/userspace/libs/json/src/ConstraintSchema.cpp"
#include "../../../victorios/userspace/libs/json/src/Parser.cpp"
#include "../../../victorios/userspace/libs/json/src/Schema.cpp"
#include "../../../victorios/userspace/libs/json/src/Serializer.cpp"
#include "../../../victorios/userspace/libs/json/src/Value.cpp"
#include "../../src/herald/protocol/RequestHandler.cpp"
#include "../../src/herald/protocol/ResponseSerializer.cpp"
#include "../../src/herald/types/Schemas.cpp"
#include "../../src/herald/types/ToolCalling.cpp"
#include "../../src/herald/types/Types.cpp"

#include <cstddef>
#include <cstdint>
#include <string_view>

/// @brief libFuzzer entry point validating parser robustness against arbitrary bytes (`REQ-004-02`).
/// @details Splits input bytes across HTTP parsing, JSON/schema/param validation, streaming XML
///          tool-call parsing, thinking-tag parsing, and error envelope serialisation.
/// @param[in] data Pointer to the fuzz input byte buffer (may be null when `size == 0`).
/// @param[in] size Number of bytes in `data`.
/// @return Always `0` per libFuzzer contract.
/// @throws None (bounded input; fatal allocation errors abort under libFuzzer).
extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size)
{
    if (data == nullptr || size == 0U || size > 16384U) {
        return 0;
    }

    const std::string_view input(reinterpret_cast<const char*>(data), size);
    const herald::protocol::RequestHandler handler;
    const herald::protocol::ResponseSerializer serializer;

    if (const auto routed = handler.parseAndRouteHttp(input, (data[0] & 1U) != 0U)) {
        if (const auto bodyJson = handler.parseJson(routed->request.body)) {
            if (handler.validateSchema(*bodyJson)) {
                (void)handler.validateParams(*bodyJson);
            }
            if (handler.validateEmbeddingSchema(*bodyJson)) {
                (void)handler.validateEmbeddingParams(*bodyJson);
            }
        } else {
            (void)serializer.serializeError(bodyJson.error());
        }
    } else {
        (void)serializer.serializeError(routed.error());
    }

    if (const auto directJson = handler.parseJson(input)) {
        if (handler.validateSchema(*directJson)) {
            (void)handler.validateParams(*directJson);
        }
        if (handler.validateEmbeddingSchema(*directJson)) {
            (void)handler.validateEmbeddingParams(*directJson);
        }
    }

    herald::types::StreamingToolCallParser toolParser({ }, "fuzz");
    (void)toolParser.feed(input);
    (void)toolParser.flush();

    herald::types::StreamingThinkingParser thinkParser((data[0] & 2U) != 0U);
    (void)thinkParser.feed(input);
    (void)thinkParser.flush();

    return 0;
}
