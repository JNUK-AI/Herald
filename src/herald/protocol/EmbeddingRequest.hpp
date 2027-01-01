#pragma once

// REQ-025-02.
#include "RequestRouting.hpp"

namespace herald::protocol {

/// @brief Parses a non-negative integer JSON element within `[0, UINT32_MAX]` (`REQ-025-02`).
/// @param[in] item JSON value candidate.
/// @return Parsed token ID, or `std::nullopt` when invalid or out of range.
/// @throws None (noexcept).
/// @satisfies REQ-025-02
[[nodiscard]] inline std::optional<std::uint32_t> parseTokenIdValue(const json::Value& item) noexcept
{
    if (!item.isInteger()) {
        return std::nullopt;
    }
    const double num = item.asNumber();
    if (!std::isfinite(num) || (num < 0.0) || (num > static_cast<double>(std::numeric_limits<std::uint32_t>::max()))) {
        return std::nullopt;
    }
    return static_cast<std::uint32_t>(num);
}

/// @brief Parses a JSON array of non-negative token IDs (`REQ-025-02`).
/// @param[in] arr Non-empty JSON array of integers.
/// @return Vector of token IDs, or `400` `APIError`.
/// @throws std::bad_alloc if vector growth fails.
/// @satisfies REQ-025-02
[[nodiscard]] inline std::expected<std::vector<std::uint32_t>, herald::types::APIError> parseTokenIdList(const json::Value::Array& arr)
{
    if (arr.empty()) {
        return std::unexpected(makeParamError("Token ID array must not be empty", "invalid_value", "input"));
    }
    std::vector<std::uint32_t> ids;
    ids.reserve(arr.size());
    for (const json::Value& elem : arr) {
        const std::optional<std::uint32_t> id = parseTokenIdValue(elem);
        if (!id.has_value()) {
            return std::unexpected(makeParamError("Token IDs must be unsigned 32-bit integers", "invalid_value", "input"));
        }
        ids.push_back(*id);
    }
    return ids;
}

/// @brief Parses an array-valued `input` field into text or token sequences (`REQ-025-02`).
/// @param[in] arr Non-empty JSON array from `input`.
/// @param[in,out] req Destination typed embedding request.
/// @return Empty expected on success, or `400` `APIError`.
/// @throws std::bad_alloc if vector or string growth fails.
/// @satisfies REQ-025-02
[[nodiscard]] inline std::expected<void, herald::types::APIError> parseEmbeddingInputArray(
    const json::Value::Array& arr,
    herald::types::EmbeddingRequest& req)
{
    if (arr.empty()) {
        return std::unexpected(makeParamError("Parameter 'input' array must not be empty", "invalid_value", "input"));
    }
    if (arr.front().isString()) {
        req.textInputs.reserve(arr.size());
        for (const json::Value& item : arr) {
            if (!item.isString()) {
                return std::unexpected(makeParamError("Parameter 'input' array must contain homogeneous elements", "invalid_type", "input"));
            }
            req.textInputs.push_back(item.asString());
        }
        return { };
    }
    if (arr.front().isInteger()) {
        std::expected<std::vector<std::uint32_t>, herald::types::APIError> ids = parseTokenIdList(arr);
        if (!ids) {
            return std::unexpected(ids.error());
        }
        req.tokenInputs.push_back(std::move(*ids));
        return { };
    }
    if (!arr.front().isArray()) {
        return std::unexpected(makeParamError("Unsupported element type in parameter 'input'", "invalid_type", "input"));
    }
    req.tokenInputs.reserve(arr.size());
    for (const json::Value& row : arr) {
        if (!row.isArray()) {
            return std::unexpected(makeParamError("Parameter 'input' array must contain homogeneous token arrays", "invalid_type", "input"));
        }
        std::expected<std::vector<std::uint32_t>, herald::types::APIError> ids = parseTokenIdList(row.asArray());
        if (!ids) {
            return std::unexpected(ids.error());
        }
        req.tokenInputs.push_back(std::move(*ids));
    }
    return { };
}

/// @brief Parses optional `encoding_format` field for embeddings (`REQ-025-02`).
/// @param[in] fmtNode Optional JSON node for `encoding_format`.
/// @param[in,out] req Destination typed embedding request.
/// @return Empty expected on success, or `400` `APIError`.
/// @throws std::bad_alloc if constructing an error message fails.
/// @satisfies REQ-025-02
[[nodiscard]] inline std::expected<void, herald::types::APIError> parseEncodingFormat(
    const json::Value* fmtNode,
    herald::types::EmbeddingRequest& req)
{
    if ((fmtNode == nullptr) || fmtNode->isNull()) {
        return { };
    }
    if (!fmtNode->isString()) {
        return std::unexpected(makeParamError("Parameter 'encoding_format' must be a string", "invalid_type", "encoding_format"));
    }
    const std::string_view fmt = fmtNode->asString();
    if (fmt == "float") {
        req.encodingFormat = herald::types::EmbeddingEncodingFormat::Float;
        return { };
    }
    if (fmt == "base64") {
        req.encodingFormat = herald::types::EmbeddingEncodingFormat::Base64;
        return { };
    }
    return std::unexpected(makeParamError("Unsupported 'encoding_format'; expected 'float' or 'base64'", "invalid_value", "encoding_format"));
}

/// @brief Parses optional `encoding_format`, `dimensions`, and `user` fields for embeddings (`REQ-025-02`).
/// @param[in] root Schema-validated JSON object.
/// @param[in,out] req Destination typed embedding request.
/// @return Empty expected on success, or `400` `APIError`.
/// @throws std::bad_alloc if copying strings fails.
/// @satisfies REQ-025-02
[[nodiscard]] inline std::expected<void, herald::types::APIError> parseEmbeddingOptions(
    const json::Value& root,
    herald::types::EmbeddingRequest& req)
{
    const std::expected<void, herald::types::APIError> fmtOk = parseEncodingFormat(root.find("encoding_format"), req);
    if (!fmtOk) {
        return fmtOk;
    }
    const json::Value* const dimNode = root.find("dimensions");
    if ((dimNode != nullptr) && !dimNode->isNull()) {
        const double dimNum = dimNode->asNumber();
        if (!dimNode->isInteger() || !std::isfinite(dimNum) || (dimNum < 1.0)
            || (dimNum > static_cast<double>(std::numeric_limits<std::uint32_t>::max()))) {
            return std::unexpected(makeParamError("Parameter 'dimensions' must be an integer in [1, 4294967295]", "invalid_value", "dimensions"));
        }
        req.dimensions = static_cast<std::size_t>(dimNum);
    }
    const json::Value* const userNode = root.find("user");
    if ((userNode != nullptr) && !userNode->isNull()) {
        if (!userNode->isString()) {
            return std::unexpected(makeParamError("Parameter 'user' must be a string", "invalid_type", "user"));
        }
        req.user = userNode->asString();
    }
    return { };
}

/// @brief Populates a typed `EmbeddingRequest` from a schema-validated JSON object (`REQ-025-02`).
/// @param[in] root Schema-validated JSON object.
/// @return Populated `EmbeddingRequest`, or `400` `APIError`.
/// @throws std::bad_alloc if copying strings or vectors fails.
/// @satisfies REQ-025-02
[[nodiscard]] inline std::expected<herald::types::EmbeddingRequest, herald::types::APIError> parseEmbeddingRequestBody(const json::Value& root)
{
    herald::types::EmbeddingRequest req;
    const json::Value* const modelNode = root.find("model");
    if ((modelNode == nullptr) || !modelNode->isString() || modelNode->asString().empty()) {
        return std::unexpected(makeParamError("Parameter 'model' must be a non-empty string", "invalid_value", "model"));
    }
    req.model                          = modelNode->asString();
    const json::Value* const inputNode = root.find("input");
    if (inputNode == nullptr) {
        return std::unexpected(makeParamError("Parameter 'input' is required", "missing_parameter", "input"));
    }
    if (inputNode->isString()) {
        req.textInputs.push_back(inputNode->asString());
    } else if (inputNode->isArray()) {
        const std::expected<void, herald::types::APIError> ok = parseEmbeddingInputArray(inputNode->asArray(), req);
        if (!ok) {
            return std::unexpected(ok.error());
        }
    } else {
        return std::unexpected(makeParamError("Parameter 'input' must be a string or array", "invalid_type", "input"));
    }
    const std::expected<void, herald::types::APIError> optOk = parseEmbeddingOptions(root, req);
    if (!optOk) {
        return std::unexpected(optOk.error());
    }
    return req;
}

} // namespace herald::protocol
