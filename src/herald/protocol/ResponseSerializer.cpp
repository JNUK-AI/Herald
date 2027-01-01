// REQ-002-02, REQ-003-01, REQ-004-01, REQ-005-02, REQ-006-01, REQ-007-01, REQ-012-03, REQ-013-03, REQ-016-02.
#include "herald/protocol/ResponseSerializer.hpp"

#include "herald/types/Schemas.hpp"
#include "json/Schema.hpp"
#include "json/Serializer.hpp"
#include "json/Value.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <string>

namespace herald::protocol {

namespace {

    /// @brief Validates `TokenUsage` arithmetic invariants before emission (`REQ-005-02`).
    /// @param[in] usage Token usage record to verify.
    /// @return `true` when addition cannot overflow, total matches sum, and cached <= prompt.
    /// @throws None (noexcept).
    bool isValidUsage(const herald::types::TokenUsage& usage) noexcept
    {
        return (usage.promptTokens <= std::numeric_limits<std::uint64_t>::max() - usage.completionTokens)
            && (usage.totalTokens == usage.promptTokens + usage.completionTokens)
            && (usage.cachedTokens <= usage.promptTokens);
    }

    /// @brief Builds the `usage` JSON object matching Draft-07 contracts (`REQ-005-02`).
    /// @param[in] usage Validated token usage counters.
    /// @return JSON object containing prompt, completion, total, and cached token fields.
    /// @throws std::bad_alloc if JSON allocation fails.
    json::Value::Object buildUsageObject(const herald::types::TokenUsage& usage)
    {
        json::Value::Object promptDetailsObj;
        promptDetailsObj.emplace_back("cached_tokens", json::Value(static_cast<std::int64_t>(usage.cachedTokens)));

        json::Value::Object usageObj;
        usageObj.emplace_back("prompt_tokens", json::Value(static_cast<std::int64_t>(usage.promptTokens)));
        usageObj.emplace_back("completion_tokens", json::Value(static_cast<std::int64_t>(usage.completionTokens)));
        usageObj.emplace_back("total_tokens", json::Value(static_cast<std::int64_t>(usage.totalTokens)));
        usageObj.emplace_back("prompt_tokens_details", json::Value(std::move(promptDetailsObj)));
        return usageObj;
    }

    /// @brief Builds a JSON array of structured `ToolCall` records (`REQ-013-03`).
    /// @param[in] toolCalls Completed tool call entries for one assistant message.
    /// @return JSON array ready for insertion under `message.tool_calls`.
    /// @throws std::bad_alloc if JSON allocation fails.
    json::Value::Array buildToolCallsArray(const std::vector<herald::types::ToolCall>& toolCalls)
    {
        json::Value::Array tcArr;
        tcArr.reserve(toolCalls.size());
        for (const herald::types::ToolCall& tc : toolCalls) {
            json::Value::Object fnObj;
            fnObj.emplace_back("name", json::Value(tc.function.name));
            fnObj.emplace_back("arguments", json::Value(tc.function.arguments));
            json::Value::Object tcObj;
            tcObj.emplace_back("id", json::Value(tc.id));
            tcObj.emplace_back("type", json::Value(tc.type));
            tcObj.emplace_back("function", json::Value(std::move(fnObj)));
            tcArr.emplace_back(std::move(tcObj));
        }
        return tcArr;
    }

    /// @brief Builds one non-streaming `choices[]` JSON object (`REQ-002-02`, `REQ-016-02`).
    /// @param[in] choice Typed completion choice record.
    /// @return JSON object with `index`, `message`, and `finish_reason`.
    /// @throws std::bad_alloc if JSON allocation fails.
    json::Value::Object buildChoiceObject(const herald::types::Choice& choice)
    {
        json::Value::Object msgObj;
        msgObj.emplace_back("role", json::Value(herald::types::roleToString(choice.message.role)));
        if (choice.message.contentIsNull) {
            msgObj.emplace_back("content", json::Value(nullptr));
        } else {
            msgObj.emplace_back("content", json::Value(choice.message.content));
        }
        if (choice.message.reasoningContent.has_value() && !choice.message.reasoningContent->empty()) {
            msgObj.emplace_back("reasoning_content", json::Value(*choice.message.reasoningContent));
        }
        if (!choice.message.toolCalls.empty()) {
            msgObj.emplace_back("tool_calls", json::Value(buildToolCallsArray(choice.message.toolCalls)));
        }

        json::Value::Object choiceObj;
        choiceObj.emplace_back("index", json::Value(static_cast<std::int64_t>(choice.index)));
        choiceObj.emplace_back("message", json::Value(std::move(msgObj)));
        choiceObj.emplace_back("finish_reason", json::Value(herald::types::finishReasonToString(choice.finishReason)));
        return choiceObj;
    }

    /// @brief Builds a JSON array of streaming `ToolCallDelta` records (`REQ-013-03`).
    /// @param[in] toolCalls Incremental tool call deltas for one chunk choice.
    /// @return JSON array ready for insertion under `delta.tool_calls`.
    /// @throws std::bad_alloc if JSON allocation fails.
    json::Value::Array buildToolCallDeltasArray(const std::vector<herald::types::ToolCallDelta>& toolCalls)
    {
        json::Value::Array tcArr;
        tcArr.reserve(toolCalls.size());
        for (const herald::types::ToolCallDelta& tcd : toolCalls) {
            json::Value::Object fnObj;
            if (tcd.functionName) {
                fnObj.emplace_back("name", json::Value(*tcd.functionName));
            }
            if (tcd.functionArguments) {
                fnObj.emplace_back("arguments", json::Value(*tcd.functionArguments));
            }
            json::Value::Object tcObj;
            tcObj.emplace_back("index", json::Value(static_cast<std::int64_t>(tcd.index)));
            if (tcd.id) {
                tcObj.emplace_back("id", json::Value(*tcd.id));
            }
            if (tcd.type) {
                tcObj.emplace_back("type", json::Value(*tcd.type));
            }
            tcObj.emplace_back("function", json::Value(std::move(fnObj)));
            tcArr.emplace_back(std::move(tcObj));
        }
        return tcArr;
    }

    /// @brief Builds one streaming `choices[]` delta JSON object (`REQ-003-01`, `REQ-016-02`).
    /// @param[in] choice Typed chunk choice record.
    /// @return JSON object with `index`, `delta`, and `finish_reason`.
    /// @throws std::bad_alloc if JSON allocation fails.
    json::Value::Object buildChoiceDeltaObject(const herald::types::ChoiceDelta& choice)
    {
        json::Value::Object deltaObj;
        if (choice.role) {
            deltaObj.emplace_back("role", json::Value(herald::types::roleToString(*choice.role)));
        }
        if (choice.content) {
            deltaObj.emplace_back("content", json::Value(*choice.content));
        }
        if (choice.reasoningContent.has_value() && !choice.reasoningContent->empty()) {
            deltaObj.emplace_back("reasoning_content", json::Value(*choice.reasoningContent));
        }
        if (!choice.toolCalls.empty()) {
            deltaObj.emplace_back("tool_calls", json::Value(buildToolCallDeltasArray(choice.toolCalls)));
        }

        json::Value::Object choiceObj;
        choiceObj.emplace_back("index", json::Value(static_cast<std::int64_t>(choice.index)));
        choiceObj.emplace_back("delta", json::Value(std::move(deltaObj)));
        if (choice.finishReason) {
            choiceObj.emplace_back("finish_reason", json::Value(herald::types::finishReasonToString(*choice.finishReason)));
        } else {
            choiceObj.emplace_back("finish_reason", json::Value(nullptr));
        }
        return choiceObj;
    }

    /// @brief Validates a JSON value against `schema` and serialises it compactly (`REQ-002-02`).
    /// @param[in] root Constructed JSON document to validate and serialise.
    /// @param[in] schema Draft-07 schema governing `root`.
    /// @param[in] errorCode Stable error code reported on schema failure.
    /// @param[in] errorPrefix Human-readable prefix prepended to validation failure details.
    /// @return Compact JSON string on success, or `APIError` (`500`).
    /// @throws std::bad_alloc if serialisation or error string formatting fails.
    std::expected<std::string, herald::types::APIError> validateAndSerialize(
        const json::Value& root,
        const json::Value& schema,
        std::string_view errorCode,
        std::string_view errorPrefix)
    {
        const std::expected<void, json::ValidationError> valid = json::validate(root, schema);
        if (!valid) {
            return std::unexpected(herald::types::makeApiError(
                http::StatusCode::InternalServerError,
                std::string(errorPrefix) + valid.error().detail,
                "server_error",
                std::string(errorCode)));
        }

        std::expected<std::string, json::SerializeErrorCode> serialized = json::serialize(root);
        if (!serialized) {
            return std::unexpected(herald::types::makeApiError(
                http::StatusCode::InternalServerError,
                std::string(json::describeSerializeError(serialized.error())),
                "server_error",
                "serialization_error"));
        }
        return std::move(*serialized);
    }

    /// @brief Constructs the canonical `500` usage invariant violation error (`REQ-005-02`).
    /// @return `APIError` describing the violated usage accounting invariant.
    /// @throws std::bad_alloc if string construction fails.
    herald::types::APIError makeUsageInvariantError()
    {
        return herald::types::makeApiError(
            http::StatusCode::InternalServerError,
            "Token usage accounting invariant violated",
            "server_error",
            "usage_invariant_violation");
    }

    /// @brief Encodes raw bytes using standard RFC 4648 base64 (`REQ-025-03`).
    /// @param[in] values Finite float values converted to little-endian IEEE-754 binary32 bytes.
    /// @return Base64-encoded ASCII string.
    /// @throws std::bad_alloc if output allocation fails.
    [[nodiscard]] std::string encodeFloatsBase64(const std::vector<float>& values)
    {
        static constexpr std::string_view alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::vector<std::uint8_t> raw;
        raw.reserve(values.size() * 4U);
        for (const float v : values) {
            const std::uint32_t bits = std::bit_cast<std::uint32_t>(v);
            raw.push_back(static_cast<std::uint8_t>(bits & 0xFFU));
            raw.push_back(static_cast<std::uint8_t>((bits >> 8U) & 0xFFU));
            raw.push_back(static_cast<std::uint8_t>((bits >> 16U) & 0xFFU));
            raw.push_back(static_cast<std::uint8_t>((bits >> 24U) & 0xFFU));
        }
        std::string out;
        out.reserve(((raw.size() + 2U) / 3U) * 4U);
        for (std::size_t i = 0; i < raw.size(); i += 3U) {
            const std::uint32_t b0 = raw[i];
            const std::uint32_t b1 = (i + 1U < raw.size()) ? raw[i + 1U] : 0U;
            const std::uint32_t b2 = (i + 2U < raw.size()) ? raw[i + 2U] : 0U;
            const std::uint32_t t  = (b0 << 16U) | (b1 << 8U) | b2;
            out.push_back(alphabet[(t >> 18U) & 0x3FU]);
            out.push_back(alphabet[(t >> 12U) & 0x3FU]);
            out.push_back((i + 1U < raw.size()) ? alphabet[(t >> 6U) & 0x3FU] : '=');
            out.push_back((i + 2U < raw.size()) ? alphabet[t & 0x3FU] : '=');
        }
        return out;
    }

    /// @brief Builds one `data[]` object inside an embedding list response (`REQ-025-03`).
    /// @param[in] datum Indexed embedding vector entry.
    /// @param[in] format Wire encoding format (`Float` or `Base64`).
    /// @return JSON object or `500` `APIError` on empty/non-finite vector elements.
    /// @throws std::bad_alloc if JSON allocation fails.
    [[nodiscard]] std::expected<json::Value::Object, herald::types::APIError> buildEmbeddingDatumObject(
        const herald::types::EmbeddingDatum& datum,
        herald::types::EmbeddingEncodingFormat format)
    {
        if (datum.values.empty()) {
            return std::unexpected(herald::types::makeApiError(
                http::StatusCode::InternalServerError,
                "Embedding vector must not be empty",
                "server_error",
                "invalid_embedding"));
        }
        for (const float v : datum.values) {
            if (!std::isfinite(v)) {
                return std::unexpected(herald::types::makeApiError(
                    http::StatusCode::InternalServerError,
                    "Embedding vector contains non-finite value",
                    "server_error",
                    "non_finite_embedding"));
            }
        }
        json::Value::Object item;
        item.emplace_back("object", json::Value("embedding"));
        item.emplace_back("index", json::Value(static_cast<std::int64_t>(datum.index)));
        if (format == herald::types::EmbeddingEncodingFormat::Base64) {
            item.emplace_back("embedding", json::Value(encodeFloatsBase64(datum.values)));
        } else {
            json::Value::Array arr;
            arr.reserve(datum.values.size());
            for (const float v : datum.values) {
                arr.emplace_back(static_cast<double>(v));
            }
            item.emplace_back("embedding", json::Value(std::move(arr)));
        }
        return item;
    }

} // namespace

std::expected<std::string, herald::types::APIError> ResponseSerializer::serializeResponse(
    const herald::types::ChatCompletionResponse& response) const
{
    // REQ-005-02 / REQ005_UsageAccountingInv: reject overflow, mismatched total, or cached > prompt before emitting HTTP 200.
    if (!isValidUsage(response.usage)) {
        return std::unexpected(makeUsageInvariantError());
    }

    json::Value::Array choices;
    choices.reserve(response.choices.size());
    for (const herald::types::Choice& choice : response.choices) {
        choices.emplace_back(buildChoiceObject(choice));
    }

    json::Value::Object rootObj;
    rootObj.emplace_back("id", json::Value(response.id));
    rootObj.emplace_back("object", json::Value(response.object));
    rootObj.emplace_back("created", json::Value(static_cast<std::int64_t>(response.created)));
    rootObj.emplace_back("model", json::Value(response.model));
    rootObj.emplace_back("choices", json::Value(std::move(choices)));
    rootObj.emplace_back("usage", json::Value(buildUsageObject(response.usage)));

    const json::Value root(std::move(rootObj));
    return validateAndSerialize(
        root,
        herald::types::chatCompletionResponseSchema(),
        "response_schema_violation",
        "Response failed Draft-07 schema validation: ");
}

std::expected<std::string, herald::types::APIError> ResponseSerializer::serializeChunk(
    const herald::types::ChatCompletionChunk& chunk) const
{
    json::Value::Array choices;
    choices.reserve(chunk.choices.size());
    for (const herald::types::ChoiceDelta& choice : chunk.choices) {
        choices.emplace_back(buildChoiceDeltaObject(choice));
    }

    json::Value::Object rootObj;
    rootObj.emplace_back("id", json::Value(chunk.id));
    rootObj.emplace_back("object", json::Value(chunk.object));
    rootObj.emplace_back("created", json::Value(static_cast<std::int64_t>(chunk.created)));
    rootObj.emplace_back("model", json::Value(chunk.model));
    rootObj.emplace_back("choices", json::Value(std::move(choices)));
    if (chunk.usage) {
        // REQ-005-02 / REQ005_UsageAccountingInv: validate trailing stream usage chunk before emitting.
        if (!isValidUsage(*chunk.usage)) {
            return std::unexpected(makeUsageInvariantError());
        }
        rootObj.emplace_back("usage", json::Value(buildUsageObject(*chunk.usage)));
    }

    const json::Value root(std::move(rootObj));
    return validateAndSerialize(
        root,
        herald::types::chatCompletionChunkSchema(),
        "chunk_schema_violation",
        "SSE chunk failed Draft-07 schema validation: ");
}

std::string ResponseSerializer::serializeError(const herald::types::APIError& error) const
{
    json::Value::Object errObj;
    errObj.emplace_back("message", json::Value(error.message.empty() ? "Internal error" : error.message));
    errObj.emplace_back("type", json::Value(error.type.empty() ? "server_error" : error.type));
    errObj.emplace_back("code", error.code ? json::Value(*error.code) : json::Value(nullptr));
    errObj.emplace_back("param", error.param ? json::Value(*error.param) : json::Value(nullptr));

    json::Value::Object rootObj;
    rootObj.emplace_back("error", json::Value(std::move(errObj)));

    const json::Value root(std::move(rootObj));
    const std::expected<std::string, json::SerializeErrorCode> serialized = json::serialize(root);
    if (serialized) {
        return *serialized;
    }
    return R"({"error":{"message":"Internal serialization error","type":"server_error","code":null,"param":null}})";
}

std::expected<std::string, herald::types::APIError> ResponseSerializer::serializeModelsList(
    const herald::types::ModelsListResponse& response) const
{
    json::Value::Array data;
    data.reserve(response.data.size());
    for (const herald::types::ModelInfo& model : response.data) {
        json::Value::Object modelObj;
        modelObj.emplace_back("id", json::Value(model.id));
        modelObj.emplace_back("object", json::Value(model.object));
        modelObj.emplace_back("created", json::Value(static_cast<std::int64_t>(model.created)));
        modelObj.emplace_back("owned_by", json::Value(model.ownedBy));
        data.emplace_back(std::move(modelObj));
    }

    json::Value::Object rootObj;
    rootObj.emplace_back("object", json::Value(response.object));
    rootObj.emplace_back("data", json::Value(std::move(data)));

    const json::Value root(std::move(rootObj));
    return validateAndSerialize(
        root,
        herald::types::modelsListResponseSchema(),
        "models_schema_violation",
        "Models list response failed Draft-07 schema validation: ");
}

std::expected<std::string, herald::types::APIError> ResponseSerializer::serializeHealth(
    const herald::types::HealthResponse& response) const
{
    json::Value::Object rootObj;
    rootObj.emplace_back("status", json::Value(response.status));

    const json::Value root(std::move(rootObj));
    return validateAndSerialize(
        root,
        herald::types::healthResponseSchema(),
        "health_schema_violation",
        "Health response failed Draft-07 schema validation: ");
}

std::expected<std::string, herald::types::APIError> ResponseSerializer::serializeEmbeddingResponse(
    const herald::types::EmbeddingResponse& response) const
{
    // REQ-025-03 / REQ025_EmbedUsageInv: reject inconsistent token accounting or empty results.
    if ((response.usage.totalTokens != response.usage.promptTokens) || response.data.empty()) {
        return std::unexpected(makeUsageInvariantError());
    }
    json::Value::Array data;
    data.reserve(response.data.size());
    for (const herald::types::EmbeddingDatum& datum : response.data) {
        std::expected<json::Value::Object, herald::types::APIError> item = buildEmbeddingDatumObject(datum, response.encodingFormat);
        if (!item) {
            return std::unexpected(item.error());
        }
        data.emplace_back(std::move(*item));
    }
    json::Value::Object usageObj;
    usageObj.emplace_back("prompt_tokens", json::Value(static_cast<std::int64_t>(response.usage.promptTokens)));
    usageObj.emplace_back("total_tokens", json::Value(static_cast<std::int64_t>(response.usage.totalTokens)));

    json::Value::Object rootObj;
    rootObj.emplace_back("object", json::Value(response.object));
    rootObj.emplace_back("data", json::Value(std::move(data)));
    rootObj.emplace_back("model", json::Value(response.model));
    rootObj.emplace_back("usage", json::Value(std::move(usageObj)));

    const json::Value root(std::move(rootObj));
    return validateAndSerialize(
        root,
        herald::types::embeddingResponseSchema(),
        "embedding_schema_violation",
        "Embedding response failed Draft-07 schema validation: ");
}

} // namespace herald::protocol
