// REQ-002, REQ-003, REQ-004, REQ-005, REQ-006, REQ-007.
#include "herald/ResponseSerializer.hpp"

#include "herald/Schemas.hpp"
#include "json/Schema.hpp"
#include "json/Serializer.hpp"
#include "json/Value.hpp"

#include <limits>
#include <string>

namespace Herald {

std::expected<std::string, APIError> ResponseSerializer::serializeResponse(
    const ChatCompletionResponse& response) const
{
    // REQ-005 / REQ005_UsageAccountingInv: reject overflow, mismatched total, or cached > prompt before emitting HTTP 200.
    if (response.usage.promptTokens > std::numeric_limits<std::uint64_t>::max() - response.usage.completionTokens
        || response.usage.totalTokens != response.usage.promptTokens + response.usage.completionTokens
        || response.usage.cachedTokens > response.usage.promptTokens) {
        return std::unexpected(makeApiError(
            Http::StatusCode::InternalServerError,
            "Token usage accounting invariant violated",
            "server_error",
            "usage_invariant_violation"));
    }

    Json::Value::Array choices;
    choices.reserve(response.choices.size());
    for (const auto& choice : response.choices) {
        Json::Value::Object msgObj;
        msgObj.emplace_back("role", Json::Value(roleToString(choice.message.role)));
        if (choice.message.contentIsNull)
            msgObj.emplace_back("content", Json::Value(nullptr));
        else
            msgObj.emplace_back("content", Json::Value(choice.message.content));
        if (choice.message.reasoningContent && !choice.message.reasoningContent->empty())
            msgObj.emplace_back("reasoning_content", Json::Value(*choice.message.reasoningContent));
        if (!choice.message.toolCalls.empty()) {
            Json::Value::Array tcArr;
            tcArr.reserve(choice.message.toolCalls.size());
            for (const auto& tc : choice.message.toolCalls) {
                Json::Value::Object fnObj;
                fnObj.emplace_back("name", Json::Value(tc.function.name));
                fnObj.emplace_back("arguments", Json::Value(tc.function.arguments));
                Json::Value::Object tcObj;
                tcObj.emplace_back("id", Json::Value(tc.id));
                tcObj.emplace_back("type", Json::Value(tc.type));
                tcObj.emplace_back("function", Json::Value(std::move(fnObj)));
                tcArr.emplace_back(std::move(tcObj));
            }
            msgObj.emplace_back("tool_calls", Json::Value(std::move(tcArr)));
        }

        Json::Value::Object choiceObj;
        choiceObj.emplace_back("index", Json::Value(static_cast<std::int64_t>(choice.index)));
        choiceObj.emplace_back("message", Json::Value(std::move(msgObj)));
        choiceObj.emplace_back("finish_reason", Json::Value(finishReasonToString(choice.finishReason)));
        choices.emplace_back(std::move(choiceObj));
    }

    Json::Value::Object promptDetailsObj;
    promptDetailsObj.emplace_back("cached_tokens", Json::Value(static_cast<std::int64_t>(response.usage.cachedTokens)));

    Json::Value::Object usageObj;
    usageObj.emplace_back("prompt_tokens", Json::Value(static_cast<std::int64_t>(response.usage.promptTokens)));
    usageObj.emplace_back("completion_tokens", Json::Value(static_cast<std::int64_t>(response.usage.completionTokens)));
    usageObj.emplace_back("total_tokens", Json::Value(static_cast<std::int64_t>(response.usage.totalTokens)));
    usageObj.emplace_back("prompt_tokens_details", Json::Value(std::move(promptDetailsObj)));

    Json::Value::Object rootObj;
    rootObj.emplace_back("id", Json::Value(response.id));
    rootObj.emplace_back("object", Json::Value(response.object));
    rootObj.emplace_back("created", Json::Value(static_cast<std::int64_t>(response.created)));
    rootObj.emplace_back("model", Json::Value(response.model));
    rootObj.emplace_back("choices", Json::Value(std::move(choices)));
    rootObj.emplace_back("usage", Json::Value(std::move(usageObj)));

    const Json::Value root(std::move(rootObj));
    if (const auto valid = Json::validate(root, chatCompletionResponseSchema()); !valid) {
        return std::unexpected(makeApiError(
            Http::StatusCode::InternalServerError,
            "Response failed Draft-07 schema validation: " + valid.error().detail,
            "server_error",
            "response_schema_violation"));
    }

    auto serialized = Json::serialize(root);
    if (!serialized) {
        return std::unexpected(makeApiError(
            Http::StatusCode::InternalServerError,
            std::string(Json::describeSerializeError(serialized.error())),
            "server_error",
            "serialization_error"));
    }
    return std::move(*serialized);
}

std::expected<std::string, APIError> ResponseSerializer::serializeChunk(
    const ChatCompletionChunk& chunk) const
{
    Json::Value::Array choices;
    choices.reserve(chunk.choices.size());
    for (const auto& choice : chunk.choices) {
        Json::Value::Object deltaObj;
        if (choice.role)
            deltaObj.emplace_back("role", Json::Value(roleToString(*choice.role)));
        if (choice.content)
            deltaObj.emplace_back("content", Json::Value(*choice.content));
        if (choice.reasoningContent && !choice.reasoningContent->empty())
            deltaObj.emplace_back("reasoning_content", Json::Value(*choice.reasoningContent));
        if (!choice.toolCalls.empty()) {
            Json::Value::Array tcArr;
            tcArr.reserve(choice.toolCalls.size());
            for (const auto& tcd : choice.toolCalls) {
                Json::Value::Object fnObj;
                if (tcd.functionName)
                    fnObj.emplace_back("name", Json::Value(*tcd.functionName));
                if (tcd.functionArguments)
                    fnObj.emplace_back("arguments", Json::Value(*tcd.functionArguments));
                Json::Value::Object tcObj;
                tcObj.emplace_back("index", Json::Value(static_cast<std::int64_t>(tcd.index)));
                if (tcd.id)
                    tcObj.emplace_back("id", Json::Value(*tcd.id));
                if (tcd.type)
                    tcObj.emplace_back("type", Json::Value(*tcd.type));
                tcObj.emplace_back("function", Json::Value(std::move(fnObj)));
                tcArr.emplace_back(std::move(tcObj));
            }
            deltaObj.emplace_back("tool_calls", Json::Value(std::move(tcArr)));
        }

        Json::Value::Object choiceObj;
        choiceObj.emplace_back("index", Json::Value(static_cast<std::int64_t>(choice.index)));
        choiceObj.emplace_back("delta", Json::Value(std::move(deltaObj)));
        if (choice.finishReason)
            choiceObj.emplace_back("finish_reason", Json::Value(finishReasonToString(*choice.finishReason)));
        else
            choiceObj.emplace_back("finish_reason", Json::Value(nullptr));
        choices.emplace_back(std::move(choiceObj));
    }

    Json::Value::Object rootObj;
    rootObj.emplace_back("id", Json::Value(chunk.id));
    rootObj.emplace_back("object", Json::Value(chunk.object));
    rootObj.emplace_back("created", Json::Value(static_cast<std::int64_t>(chunk.created)));
    rootObj.emplace_back("model", Json::Value(chunk.model));
    rootObj.emplace_back("choices", Json::Value(std::move(choices)));
    if (chunk.usage) {
        // REQ-005 / REQ005_UsageAccountingInv: validate trailing stream usage chunk before emitting.
        if (chunk.usage->promptTokens > std::numeric_limits<std::uint64_t>::max() - chunk.usage->completionTokens
            || chunk.usage->totalTokens != chunk.usage->promptTokens + chunk.usage->completionTokens
            || chunk.usage->cachedTokens > chunk.usage->promptTokens) {
            return std::unexpected(makeApiError(
                Http::StatusCode::InternalServerError,
                "Token usage accounting invariant violated",
                "server_error",
                "usage_invariant_violation"));
        }
        Json::Value::Object promptDetailsObj;
        promptDetailsObj.emplace_back("cached_tokens", Json::Value(static_cast<std::int64_t>(chunk.usage->cachedTokens)));
        Json::Value::Object usageObj;
        usageObj.emplace_back("prompt_tokens", Json::Value(static_cast<std::int64_t>(chunk.usage->promptTokens)));
        usageObj.emplace_back("completion_tokens", Json::Value(static_cast<std::int64_t>(chunk.usage->completionTokens)));
        usageObj.emplace_back("total_tokens", Json::Value(static_cast<std::int64_t>(chunk.usage->totalTokens)));
        usageObj.emplace_back("prompt_tokens_details", Json::Value(std::move(promptDetailsObj)));
        rootObj.emplace_back("usage", Json::Value(std::move(usageObj)));
    }

    const Json::Value root(std::move(rootObj));
    if (const auto valid = Json::validate(root, chatCompletionChunkSchema()); !valid) {
        return std::unexpected(makeApiError(
            Http::StatusCode::InternalServerError,
            "SSE chunk failed Draft-07 schema validation: " + valid.error().detail,
            "server_error",
            "chunk_schema_violation"));
    }

    auto serialized = Json::serialize(root);
    if (!serialized) {
        return std::unexpected(makeApiError(
            Http::StatusCode::InternalServerError,
            std::string(Json::describeSerializeError(serialized.error())),
            "server_error",
            "serialization_error"));
    }
    return std::move(*serialized);
}

std::string ResponseSerializer::serializeError(const APIError& error) const
{
    Json::Value::Object errObj;
    errObj.emplace_back("message", Json::Value(error.message.empty() ? "Internal error" : error.message));
    errObj.emplace_back("type", Json::Value(error.type.empty() ? "server_error" : error.type));
    if (error.code)
        errObj.emplace_back("code", Json::Value(*error.code));
    else
        errObj.emplace_back("code", Json::Value(nullptr));
    if (error.param)
        errObj.emplace_back("param", Json::Value(*error.param));
    else
        errObj.emplace_back("param", Json::Value(nullptr));

    Json::Value::Object rootObj;
    rootObj.emplace_back("error", Json::Value(std::move(errObj)));

    const Json::Value root(std::move(rootObj));
    if (auto serialized = Json::serialize(root))
        return std::move(*serialized);
    return R"({"error":{"message":"Internal serialization error","type":"server_error","code":null,"param":null}})";
}

std::expected<std::string, APIError> ResponseSerializer::serializeModelsList(
    const ModelsListResponse& response) const
{
    Json::Value::Array data;
    data.reserve(response.data.size());
    for (const auto& model : response.data) {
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
    if (const auto valid = Json::validate(root, modelsListResponseSchema()); !valid) {
        return std::unexpected(makeApiError(
            Http::StatusCode::InternalServerError,
            "Models list response failed Draft-07 schema validation: " + valid.error().detail,
            "server_error",
            "models_schema_violation"));
    }

    auto serialized = Json::serialize(root);
    if (!serialized) {
        return std::unexpected(makeApiError(
            Http::StatusCode::InternalServerError,
            std::string(Json::describeSerializeError(serialized.error())),
            "server_error",
            "serialization_error"));
    }
    return std::move(*serialized);
}

std::expected<std::string, APIError> ResponseSerializer::serializeHealth(
    const HealthResponse& response) const
{
    Json::Value::Object rootObj;
    rootObj.emplace_back("status", Json::Value(response.status));

    const Json::Value root(std::move(rootObj));
    if (const auto valid = Json::validate(root, healthResponseSchema()); !valid) {
        return std::unexpected(makeApiError(
            Http::StatusCode::InternalServerError,
            "Health response failed Draft-07 schema validation: " + valid.error().detail,
            "server_error",
            "health_schema_violation"));
    }

    auto serialized = Json::serialize(root);
    if (!serialized) {
        return std::unexpected(makeApiError(
            Http::StatusCode::InternalServerError,
            std::string(Json::describeSerializeError(serialized.error())),
            "server_error",
            "serialization_error"));
    }
    return std::move(*serialized);
}

} // namespace Herald
