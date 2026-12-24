// REQ-002-02, REQ-003-01, REQ-004-01, REQ-005-02, REQ-006-01, REQ-007-01, REQ-012-03, REQ-013-03, REQ-016-02.
#include "herald/protocol/ResponseSerializer.hpp"

#include "herald/types/Schemas.hpp"
#include "json/Schema.hpp"
#include "json/Serializer.hpp"
#include "json/Value.hpp"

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
        return usage.promptTokens <= std::numeric_limits<std::uint64_t>::max() - usage.completionTokens
            && usage.totalTokens == usage.promptTokens + usage.completionTokens
            && usage.cachedTokens <= usage.promptTokens;
    }

    /// @brief Builds the `usage` JSON object matching Draft-07 contracts (`REQ-005-02`).
    /// @param[in] usage Validated token usage counters.
    /// @return JSON object containing prompt, completion, total, and cached token fields.
    /// @throws std::bad_alloc if JSON allocation fails.
    Json::Value::Object buildUsageObject(const herald::types::TokenUsage& usage)
    {
        Json::Value::Object promptDetailsObj;
        promptDetailsObj.emplace_back("cached_tokens", Json::Value(static_cast<std::int64_t>(usage.cachedTokens)));

        Json::Value::Object usageObj;
        usageObj.emplace_back("prompt_tokens", Json::Value(static_cast<std::int64_t>(usage.promptTokens)));
        usageObj.emplace_back("completion_tokens", Json::Value(static_cast<std::int64_t>(usage.completionTokens)));
        usageObj.emplace_back("total_tokens", Json::Value(static_cast<std::int64_t>(usage.totalTokens)));
        usageObj.emplace_back("prompt_tokens_details", Json::Value(std::move(promptDetailsObj)));
        return usageObj;
    }

    /// @brief Builds a JSON array of structured `ToolCall` records (`REQ-013-03`).
    /// @param[in] toolCalls Completed tool call entries for one assistant message.
    /// @return JSON array ready for insertion under `message.tool_calls`.
    /// @throws std::bad_alloc if JSON allocation fails.
    Json::Value::Array buildToolCallsArray(const std::vector<herald::types::ToolCall>& toolCalls)
    {
        Json::Value::Array tcArr;
        tcArr.reserve(toolCalls.size());
        for (const herald::types::ToolCall& tc : toolCalls) {
            Json::Value::Object fnObj;
            fnObj.emplace_back("name", Json::Value(tc.function.name));
            fnObj.emplace_back("arguments", Json::Value(tc.function.arguments));
            Json::Value::Object tcObj;
            tcObj.emplace_back("id", Json::Value(tc.id));
            tcObj.emplace_back("type", Json::Value(tc.type));
            tcObj.emplace_back("function", Json::Value(std::move(fnObj)));
            tcArr.emplace_back(std::move(tcObj));
        }
        return tcArr;
    }

    /// @brief Builds one non-streaming `choices[]` JSON object (`REQ-002-02`, `REQ-016-02`).
    /// @param[in] choice Typed completion choice record.
    /// @return JSON object with `index`, `message`, and `finish_reason`.
    /// @throws std::bad_alloc if JSON allocation fails.
    Json::Value::Object buildChoiceObject(const herald::types::Choice& choice)
    {
        Json::Value::Object msgObj;
        msgObj.emplace_back("role", Json::Value(herald::types::roleToString(choice.message.role)));
        if (choice.message.contentIsNull) {
            msgObj.emplace_back("content", Json::Value(nullptr));
        } else {
            msgObj.emplace_back("content", Json::Value(choice.message.content));
        }
        if (choice.message.reasoningContent && !choice.message.reasoningContent->empty()) {
            msgObj.emplace_back("reasoning_content", Json::Value(*choice.message.reasoningContent));
        }
        if (!choice.message.toolCalls.empty()) {
            msgObj.emplace_back("tool_calls", Json::Value(buildToolCallsArray(choice.message.toolCalls)));
        }

        Json::Value::Object choiceObj;
        choiceObj.emplace_back("index", Json::Value(static_cast<std::int64_t>(choice.index)));
        choiceObj.emplace_back("message", Json::Value(std::move(msgObj)));
        choiceObj.emplace_back("finish_reason", Json::Value(herald::types::finishReasonToString(choice.finishReason)));
        return choiceObj;
    }

    /// @brief Builds a JSON array of streaming `ToolCallDelta` records (`REQ-013-03`).
    /// @param[in] toolCalls Incremental tool call deltas for one chunk choice.
    /// @return JSON array ready for insertion under `delta.tool_calls`.
    /// @throws std::bad_alloc if JSON allocation fails.
    Json::Value::Array buildToolCallDeltasArray(const std::vector<herald::types::ToolCallDelta>& toolCalls)
    {
        Json::Value::Array tcArr;
        tcArr.reserve(toolCalls.size());
        for (const herald::types::ToolCallDelta& tcd : toolCalls) {
            Json::Value::Object fnObj;
            if (tcd.functionName) {
                fnObj.emplace_back("name", Json::Value(*tcd.functionName));
            }
            if (tcd.functionArguments) {
                fnObj.emplace_back("arguments", Json::Value(*tcd.functionArguments));
            }
            Json::Value::Object tcObj;
            tcObj.emplace_back("index", Json::Value(static_cast<std::int64_t>(tcd.index)));
            if (tcd.id) {
                tcObj.emplace_back("id", Json::Value(*tcd.id));
            }
            if (tcd.type) {
                tcObj.emplace_back("type", Json::Value(*tcd.type));
            }
            tcObj.emplace_back("function", Json::Value(std::move(fnObj)));
            tcArr.emplace_back(std::move(tcObj));
        }
        return tcArr;
    }

    /// @brief Builds one streaming `choices[]` delta JSON object (`REQ-003-01`, `REQ-016-02`).
    /// @param[in] choice Typed chunk choice record.
    /// @return JSON object with `index`, `delta`, and `finish_reason`.
    /// @throws std::bad_alloc if JSON allocation fails.
    Json::Value::Object buildChoiceDeltaObject(const herald::types::ChoiceDelta& choice)
    {
        Json::Value::Object deltaObj;
        if (choice.role) {
            deltaObj.emplace_back("role", Json::Value(herald::types::roleToString(*choice.role)));
        }
        if (choice.content) {
            deltaObj.emplace_back("content", Json::Value(*choice.content));
        }
        if (choice.reasoningContent && !choice.reasoningContent->empty()) {
            deltaObj.emplace_back("reasoning_content", Json::Value(*choice.reasoningContent));
        }
        if (!choice.toolCalls.empty()) {
            deltaObj.emplace_back("tool_calls", Json::Value(buildToolCallDeltasArray(choice.toolCalls)));
        }

        Json::Value::Object choiceObj;
        choiceObj.emplace_back("index", Json::Value(static_cast<std::int64_t>(choice.index)));
        choiceObj.emplace_back("delta", Json::Value(std::move(deltaObj)));
        if (choice.finishReason) {
            choiceObj.emplace_back("finish_reason", Json::Value(herald::types::finishReasonToString(*choice.finishReason)));
        } else {
            choiceObj.emplace_back("finish_reason", Json::Value(nullptr));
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
        const Json::Value& root,
        const Json::Value& schema,
        std::string_view errorCode,
        std::string_view errorPrefix)
    {
        const std::expected<void, Json::ValidationError> valid = Json::validate(root, schema);
        if (!valid) {
            return std::unexpected(herald::types::makeApiError(
                Http::StatusCode::InternalServerError,
                std::string(errorPrefix) + valid.error().detail,
                "server_error",
                std::string(errorCode)));
        }

        std::expected<std::string, Json::SerializeErrorCode> serialized = Json::serialize(root);
        if (!serialized) {
            return std::unexpected(herald::types::makeApiError(
                Http::StatusCode::InternalServerError,
                std::string(Json::describeSerializeError(serialized.error())),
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
            Http::StatusCode::InternalServerError,
            "Token usage accounting invariant violated",
            "server_error",
            "usage_invariant_violation");
    }

} // namespace

std::expected<std::string, herald::types::APIError> ResponseSerializer::serializeResponse(
    const herald::types::ChatCompletionResponse& response) const
{
    // REQ-005-02 / REQ005_UsageAccountingInv: reject overflow, mismatched total, or cached > prompt before emitting HTTP 200.
    if (!isValidUsage(response.usage)) {
        return std::unexpected(makeUsageInvariantError());
    }

    Json::Value::Array choices;
    choices.reserve(response.choices.size());
    for (const herald::types::Choice& choice : response.choices) {
        choices.emplace_back(buildChoiceObject(choice));
    }

    Json::Value::Object rootObj;
    rootObj.emplace_back("id", Json::Value(response.id));
    rootObj.emplace_back("object", Json::Value(response.object));
    rootObj.emplace_back("created", Json::Value(static_cast<std::int64_t>(response.created)));
    rootObj.emplace_back("model", Json::Value(response.model));
    rootObj.emplace_back("choices", Json::Value(std::move(choices)));
    rootObj.emplace_back("usage", Json::Value(buildUsageObject(response.usage)));

    const Json::Value root(std::move(rootObj));
    return validateAndSerialize(
        root,
        herald::types::chatCompletionResponseSchema(),
        "response_schema_violation",
        "Response failed Draft-07 schema validation: ");
}

std::expected<std::string, herald::types::APIError> ResponseSerializer::serializeChunk(
    const herald::types::ChatCompletionChunk& chunk) const
{
    Json::Value::Array choices;
    choices.reserve(chunk.choices.size());
    for (const herald::types::ChoiceDelta& choice : chunk.choices) {
        choices.emplace_back(buildChoiceDeltaObject(choice));
    }

    Json::Value::Object rootObj;
    rootObj.emplace_back("id", Json::Value(chunk.id));
    rootObj.emplace_back("object", Json::Value(chunk.object));
    rootObj.emplace_back("created", Json::Value(static_cast<std::int64_t>(chunk.created)));
    rootObj.emplace_back("model", Json::Value(chunk.model));
    rootObj.emplace_back("choices", Json::Value(std::move(choices)));
    if (chunk.usage) {
        // REQ-005-02 / REQ005_UsageAccountingInv: validate trailing stream usage chunk before emitting.
        if (!isValidUsage(*chunk.usage)) {
            return std::unexpected(makeUsageInvariantError());
        }
        rootObj.emplace_back("usage", Json::Value(buildUsageObject(*chunk.usage)));
    }

    const Json::Value root(std::move(rootObj));
    return validateAndSerialize(
        root,
        herald::types::chatCompletionChunkSchema(),
        "chunk_schema_violation",
        "SSE chunk failed Draft-07 schema validation: ");
}

std::string ResponseSerializer::serializeError(const herald::types::APIError& error) const
{
    Json::Value::Object errObj;
    errObj.emplace_back("message", Json::Value(error.message.empty() ? "Internal error" : error.message));
    errObj.emplace_back("type", Json::Value(error.type.empty() ? "server_error" : error.type));
    errObj.emplace_back("code", error.code ? Json::Value(*error.code) : Json::Value(nullptr));
    errObj.emplace_back("param", error.param ? Json::Value(*error.param) : Json::Value(nullptr));

    Json::Value::Object rootObj;
    rootObj.emplace_back("error", Json::Value(std::move(errObj)));

    const Json::Value root(std::move(rootObj));
    const std::expected<std::string, Json::SerializeErrorCode> serialized = Json::serialize(root);
    if (serialized) {
        return *serialized;
    }
    return R"({"error":{"message":"Internal serialization error","type":"server_error","code":null,"param":null}})";
}

std::expected<std::string, herald::types::APIError> ResponseSerializer::serializeModelsList(
    const herald::types::ModelsListResponse& response) const
{
    Json::Value::Array data;
    data.reserve(response.data.size());
    for (const herald::types::ModelInfo& model : response.data) {
        Json::Value::Object modelObj;
        modelObj.emplace_back("id", Json::Value(model.id));
        modelObj.emplace_back("object", Json::Value(model.object));
        modelObj.emplace_back("created", Json::Value(static_cast<std::int64_t>(model.created)));
        modelObj.emplace_back("owned_by", Json::Value(model.ownedBy));
        data.emplace_back(std::move(modelObj));
    }

    Json::Value::Object rootObj;
    rootObj.emplace_back("object", Json::Value(response.object));
    rootObj.emplace_back("data", Json::Value(std::move(data)));

    const Json::Value root(std::move(rootObj));
    return validateAndSerialize(
        root,
        herald::types::modelsListResponseSchema(),
        "models_schema_violation",
        "Models list response failed Draft-07 schema validation: ");
}

std::expected<std::string, herald::types::APIError> ResponseSerializer::serializeHealth(
    const herald::types::HealthResponse& response) const
{
    Json::Value::Object rootObj;
    rootObj.emplace_back("status", Json::Value(response.status));

    const Json::Value root(std::move(rootObj));
    return validateAndSerialize(
        root,
        herald::types::healthResponseSchema(),
        "health_schema_violation",
        "Health response failed Draft-07 schema validation: ");
}

} // namespace herald::protocol
