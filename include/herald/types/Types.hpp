#pragma once

#include "http/Types.hpp"
#include "json/Constraint.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

/// @brief Herald OpenAI-compatible GGUF inference server (`REQ-001-01`..`REQ-011`).
/// @details Derived directly from the OMG SysML v2.0 model (`model/sysml/`), JSON Schema
///          Draft-07 contracts (`model/schemas/`), and TLA+ specification (`model/tla/`).
///          Implemented exclusively in C++23 + standard library (`REQ-007-01`) over isolated,
///          individually formally verified sub-libraries under `lib/` (`REQ-010`, `REQ-011`).
namespace herald::types {

/// @brief Canonical route path accepted for chat completions (`REQ-001-01`, `HeraldRequirements.sysml`).
inline constexpr std::string_view chatCompletionsPath { "/v1/chat/completions" };

/// @brief Canonical route path accepted for embeddings (`REQ-025-01`, `OpenAI Embeddings API`).
inline constexpr std::string_view embeddingsPath { "/v1/embeddings" };

/// @brief Canonical route path listing available models (`REQ-012-01`, `OpenAI Chat Completions API`).
inline constexpr std::string_view modelsPath { "/v1/models" };

/// @brief Canonical unauthenticated liveness probe path (`REQ-012-01`).
inline constexpr std::string_view healthPath { "/health" };

/// @brief Canonical unauthenticated Prometheus text exposition endpoint (`REQ-018-01`).
inline constexpr std::string_view metricsPath { "/metrics" };

/// @brief Recognized HTTP endpoint routes served by Herald (`REQ-001-01`, `REQ-012-01`, `REQ-017-01`, `REQ-018-01`).
/// @satisfies REQ-001-02
enum class EndpointRoute : std::uint8_t {
    ChatCompletions, ///< `POST /v1/chat/completions` (authenticated when configured).
    Embeddings, ///< `POST /v1/embeddings` (authenticated when configured, `REQ-025-01`).
    Models, ///< `GET /v1/models` (authenticated when configured).
    Health, ///< `GET /health` (unauthenticated liveness probe).
    Metrics, ///< `GET /metrics` (unauthenticated Prometheus text exposition, `REQ-018-01`).
    OptionsPreflight ///< `OPTIONS` CORS preflight on a known route (`REQ-017-01`).
};

/// @brief Minimum permitted sampling temperature (`REQ-004-01`, `chat_completion_request.schema.json`).
inline constexpr double minTemperature { 0.0 };

/// @brief Maximum permitted sampling temperature (`REQ-004-01`, `chat_completion_request.schema.json`).
inline constexpr double maxTemperature { 2.0 };

/// @brief Minimum permitted nucleus sampling `top_p` (`REQ-004-01`, `chat_completion_request.schema.json`).
inline constexpr double minTopP { 0.0 };

/// @brief Maximum permitted nucleus sampling `top_p` (`REQ-004-01`, `chat_completion_request.schema.json`).
inline constexpr double maxTopP { 1.0 };

/// @brief Minimum permitted `min_p` relative probability threshold (`REQ-004-01`, `REQ-009`, `REQ-019-01`).
inline constexpr double minMinP { 0.0 };

/// @brief Maximum permitted `min_p` relative probability threshold (`REQ-004-01`, `REQ-009`, `REQ-019-01`).
inline constexpr double maxMinP { 1.0 };

/// @brief Minimum permitted `repetition_penalty` multiplier (`REQ-004-01`, `REQ-009`, `REQ-019-01`).
inline constexpr double minRepetitionPenalty { 0.01 };

/// @brief Maximum permitted `repetition_penalty` multiplier (`REQ-004-01`, `REQ-009`, `REQ-019-01`).
inline constexpr double maxRepetitionPenalty { 10.0 };

/// @brief Minimum permitted `top_k` sampling bound (`REQ-004-01`, `REQ-009`, `chat_completion_request.schema.json`).
inline constexpr std::uint64_t minTopK { 1 };

/// @brief Minimum permitted `presence_penalty` (`REQ-004-01`, `REQ-009`, `chat_completion_request.schema.json`).
inline constexpr double minPresencePenalty { -2.0 };

/// @brief Maximum permitted `presence_penalty` (`REQ-004-01`, `REQ-009`, `chat_completion_request.schema.json`).
inline constexpr double maxPresencePenalty { 2.0 };

/// @brief Minimum permitted `max_tokens` bound (`REQ-004-01`, `chat_completion_request.schema.json`).
inline constexpr std::uint64_t minMaxTokens { 1 };

/// @brief Maximum permitted number of stop sequences (`REQ-004-01`, `chat_completion_request.schema.json`).
inline constexpr std::size_t maxStopSequences { 4 };

/// @brief Host storage precision for cached hybrid prefix snapshots (`REQ-009`, `REQ-019-01`, `GGUF-003`).
/// @details Trades host RAM footprint against numerical reconstruction fidelity across
///          shared system prompts and multi-turn conversation prefixes.
/// @satisfies REQ-019-03
enum class PrefixCachePrecision : std::uint8_t {
    F32, ///< Uncompressed IEEE-754 binary32 (bit-exact parity, 4.0 bytes/elem).
    F16, ///< IEEE-754 binary16 (default, 2.0 bytes/elem, 2.0x compression).
    Q8_0, ///< 32-element `Q8_0` blocks (~1.06 bytes/elem, 3.76x compression).
    Q4_0 ///< 32-element `Q4_0` blocks (~0.56 bytes/elem, 7.11x compression).
};

/// @brief Role assigned to a chat message (`HeraldTypes::MessageRole`).
/// @satisfies REQ-004-02
enum class MessageRole : std::uint8_t {
    System, ///< System instruction message.
    User, ///< End-user prompt message.
    Assistant, ///< Model assistant message.
    Tool ///< Tool invocation output message.
};

/// @brief Terminal generation reason aligned across SysML v2, TLA+, and JSON Schemas (`REQ-006-01`).
/// @satisfies REQ-006-01
enum class FinishReason : std::uint8_t {
    Stop, ///< Model hit EOS or a configured stop sequence.
    Length, ///< Generation reached `max_tokens`.
    ContentFilter, ///< Output terminated by content filter.
    ToolCalls, ///< Model emitted tool call(s).
    FunctionCall ///< Model emitted a legacy function call.
};

/// @brief All 13 lifecycle states of `HandleChatCompletion` (`HeraldBehavior.sysml`, `HeraldServer.tla`).
/// @satisfies REQ-001-02
enum class RequestState : std::uint8_t {
    Init, ///< Initial state before parsing begins.
    ParseHTTP, ///< HTTP/1.1 request line, path, method, and header parsing (`400`/`404`/`405`).
    ValidateAuth, ///< Bearer token verification (`RFC 6750`, `401`).
    ParseJSON, ///< RFC 8259 JSON syntax parsing (`400`).
    ValidateSchema, ///< JSON Schema Draft-07 validation (`400`).
    ValidateParams, ///< Sampling parameter bounds validation (`400`).
    Dispatch, ///< Concurrency/capacity admission check (`RFC 6585 §4`, `429`).
    Generate, ///< Model inference execution (`500` allowed only before header commit).
    Serialize, ///< Non-streaming response assembly and schema verification (`REQ-002-01`, `REQ-005-01`).
    EncodeSSE, ///< Streaming SSE chunk and terminal `[DONE]` encoding (`REQ-003-01`).
    SendResponse, ///< Emitting HTTP `200` response or closing committed SSE stream.
    SendError, ///< Emitting HTTP `400/401/404/405/429/500` OpenAI error envelope (`REQ-004-01`).
    Done ///< Terminal state; response closed (`TerminalCleanInv`).
};

/// @brief Token accounting summary attached to non-streaming and streaming responses (`REQ-005-01`, `REQ-018-01`).
/// @details Satisfies `totalTokens == promptTokens + completionTokens` and
///          `cachedTokens <= promptTokens` (`REQ005_UsageAccountingInv`). Optional
///          `prefillUs` and `decodeUs` are internal telemetry fields excluded from JSON wire output.
/// @satisfies REQ-005-01
struct TokenUsage {
    std::uint64_t promptTokens { 0 }; ///< Number of tokens in the formatted prompt.
    std::uint64_t completionTokens { 0 }; ///< Number of tokens generated by the model.
    std::uint64_t totalTokens { 0 }; ///< Checked sum of `promptTokens` and `completionTokens`.
    std::uint64_t cachedTokens { 0 }; ///< Prompt tokens reused from the prefix state cache (`prompt_tokens_details.cached_tokens`).
    std::optional<std::uint64_t> prefillUs { }; ///< Optional runner-measured prefill phase duration in microseconds (`REQ-018-01`).
    std::optional<std::uint64_t> decodeUs { }; ///< Optional runner-measured decode phase duration in microseconds (`REQ-018-01`).
};

/// @brief Policy controlling whether the model may or must emit tool calls (`REQ-013-01`).
/// @satisfies REQ-013-02
enum class ToolChoiceMode : std::uint8_t {
    Auto, ///< Model decides whether to invoke a tool (`"auto"`).
    None, ///< Suppress tool injection and tool call parsing (`"none"`).
    Required, ///< Encourage calling at least one declared tool (`"required"`).
    Function ///< Encourage calling a specific named tool (`forcedToolName`).
};

/// @brief Function specification declared inside an OpenAI tool definition (`REQ-013-01`).
/// @satisfies REQ-013-02
struct ToolFunctionSpec {
    std::string name; ///< Function identifier (`minLength: 1`).
    std::optional<std::string> description { }; ///< Optional human-readable description.
    std::optional<std::string> parametersJson { }; ///< Optional compact JSON Schema string.
    std::unordered_map<std::string, std::string> parameterTypes; ///< Top-level `parameters.properties[k].type` hints.
};

/// @brief OpenAI tool definition passed on `POST /v1/chat/completions` (`REQ-013-01`).
/// @satisfies REQ-013-02
struct ToolDefinition {
    std::string type { "function" }; ///< Constant tool kind (`"function"`).
    ToolFunctionSpec function; ///< Declared function specification.
    std::string rawJson; ///< Compact RFC 8259 JSON injected into Qwen3.5 `<tools>`.
};

/// @brief Function name and JSON-encoded arguments inside a `ToolCall` (`REQ-013-01`).
/// @satisfies REQ-013-03
struct ToolCallFunction {
    std::string name; ///< Target function name.
    std::string arguments; ///< Compact RFC 8259 JSON object string.
};

/// @brief Structured tool invocation emitted by the assistant or replayed in history (`REQ-013-01`).
/// @satisfies REQ-013-03
struct ToolCall {
    std::string id; ///< Unique tool call identifier (`minLength: 1`).
    std::string type { "function" }; ///< Constant tool kind (`"function"`).
    ToolCallFunction function; ///< Function name and serialized arguments.
};

/// @brief Incremental tool call delta carried in an SSE streaming chunk (`REQ-003-01`, `REQ-013-01`).
/// @satisfies REQ-013-03
struct ToolCallDelta {
    std::uint64_t index { 0 }; ///< Zero-based tool call index within the completion.
    std::optional<std::string> id { }; ///< Tool call ID (emitted on first delta for this call).
    std::optional<std::string> type { }; ///< Optional tool kind (`"function"`).
    std::optional<std::string> functionName { }; ///< Function name fragment.
    std::optional<std::string> functionArguments { }; ///< JSON arguments fragment.
};

/// @brief Single role-attributed message (`HeraldTypes::ChatMessage`).
/// @satisfies REQ-004-02
struct ChatMessage {
    MessageRole role { MessageRole::User }; ///< Author role of the message.
    std::string content; ///< UTF-8 text content (empty when `contentIsNull` is `true`).
    bool contentIsNull { false }; ///< Emits JSON `"content": null` when `true` (`REQ-013-01`).
    std::optional<std::string> reasoningContent { }; ///< Extracted Qwen3.5 `<think>...</think>` reasoning (`REQ-016-01`).
    std::optional<std::string> name { }; ///< Optional participant name.
    std::optional<std::string> toolCallId { }; ///< Matching `ToolCall::id` for `role: "tool"` messages (`REQ-013-01`).
    std::vector<ToolCall> toolCalls { }; ///< Assistant-issued tool calls (`REQ-013-01`).
};

/// @brief Single completion choice in a non-streaming response (`HeraldTypes::Choice`, `REQ-006-01`).
/// @satisfies REQ-002-02
struct Choice {
    std::uint64_t index { 0 }; ///< Zero-based choice index.
    ChatMessage message; ///< Assistant message payload.
    FinishReason finishReason { FinishReason::Stop }; ///< Terminal reason for stopping.
};

/// @brief Incremental choice delta in an SSE streaming chunk (`HeraldTypes::ChoiceDelta`, `REQ-003-01`).
/// @satisfies REQ-003-01
struct ChoiceDelta {
    std::uint64_t index { 0 }; ///< Zero-based choice index.
    std::optional<MessageRole> role { }; ///< Optional role (`assistant` on first delta).
    std::optional<std::string> content { }; ///< Optional incremental text delta.
    std::optional<std::string> reasoningContent { }; ///< Optional incremental reasoning delta (`REQ-016-01`).
    std::vector<ToolCallDelta> toolCalls { }; ///< Optional incremental tool call deltas (`REQ-013-01`).
    std::optional<FinishReason> finishReason { }; ///< Terminal reason on the final chunk only.
};

/// @brief OpenAI `response_format.type` output mode (`REQ-015-01`).
/// @satisfies REQ-015-01
enum class ResponseFormatType : std::uint8_t {
    Text, ///< Unconstrained plain text response (default).
    JsonObject, ///< Constrained to any valid RFC 8259 JSON object (`{ ... }`).
    JsonSchema ///< Constrained to the supplied JSON Schema Draft-07 specification.
};

/// @brief Validated OpenAI `response_format` directive (`REQ-015-01`).
/// @satisfies REQ-015-01
struct ResponseFormat {
    ResponseFormatType type { ResponseFormatType::Text }; ///< Selected output format mode.
    std::optional<std::string> schemaName { }; ///< Required schema identifier when `type == JsonSchema`.
    std::optional<std::string> schemaDescription { }; ///< Optional human-readable schema description.
    std::optional<std::string> schemaJson { }; ///< Optional compact JSON Schema Draft-07 string.
    std::optional<json::JsonConstraint> grammar; ///< Initial strict grammar copied into each decode session (REQ-015-02).
    bool strict { false }; ///< Enforces strict schema adherence when `true`.
};

/// @brief Validated OpenAI chat completion request (`HeraldTypes::ChatCompletionRequest`, `REQ-001-01`).
/// @satisfies REQ-001-01
struct ChatCompletionRequest {
    std::string model; ///< Target model identifier.
    std::vector<ChatMessage> messages; ///< Non-empty conversation history.
    bool stream { false }; ///< Enables SSE streaming when `true` (`REQ-003-01`).
    std::optional<std::uint64_t> maxTokens { }; ///< Optional upper bound (`>= 1`, accepts `max_tokens` or `max_completion_tokens`).
    std::optional<std::int64_t> seed { }; ///< Optional per-request PRNG seed for reproducible sampling (`REQ-012-01`).
    std::optional<std::uint64_t> n { }; ///< Optional completion count (only `1` supported, `REQ-012-01`).
    std::optional<std::string> user { }; ///< Optional opaque end-user identifier (`REQ-012-01`).
    bool streamIncludeUsage { true }; ///< Emits a trailing `choices: []` usage chunk when `stream=true` unless `stream_options.include_usage` is explicitly `false` (`REQ-005-01`, `REQ-012-01`).
    std::optional<double> temperature { }; ///< Optional sampling temperature in `[0.0, 2.0]`.
    std::optional<double> topP { }; ///< Optional nucleus probability in `[0.0, 1.0]`.
    std::optional<double> minP { }; ///< Optional minimum relative probability threshold in `[0.0, 1.0]` (`REQ-009`, `REQ-019-01`).
    std::optional<std::uint64_t> topK { }; ///< Optional top-K candidate cap (`>= 1`, `REQ-009`).
    std::optional<double> presencePenalty { }; ///< Optional presence penalty in `[-2.0, 2.0]` (`REQ-009`).
    std::optional<double> repetitionPenalty { }; ///< Optional multiplicative repetition penalty in `[0.01, 10.0]` (`REQ-009`, `REQ-019-01`).
    std::optional<std::string> reasoningEffort { }; ///< Optional reasoning effort (`"off"|"none"|"minimal"|"low"|"medium"|"high"|"xhigh"`, `REQ-016-01`).
    std::optional<bool> enableThinking { }; ///< Optional per-request Qwen3.5 thinking toggle (`REQ-009`).
    std::vector<ToolDefinition> tools { }; ///< Optional OpenAI function tool definitions (`REQ-013-01`).
    ToolChoiceMode toolChoiceMode { ToolChoiceMode::Auto }; ///< Tool selection policy (`REQ-013-01`).
    std::optional<std::string> forcedToolName { }; ///< Function name when `toolChoiceMode == Function` (`REQ-013-01`).
    ResponseFormat responseFormat { }; ///< Optional structured output format directive (`REQ-015-01`).
    std::vector<std::string> stop; ///< Up to `maxStopSequences` (`4`) stop strings.
};

/// @brief Non-streaming HTTP 200 response payload (`HeraldTypes::ChatCompletionResponse`, `REQ-002-01`).
/// @satisfies REQ-002-02
struct ChatCompletionResponse {
    std::string id; ///< Unique completion identifier.
    std::string object { "chat.completion" }; ///< Constant OpenAI object type tag.
    std::uint64_t created { 0 }; ///< Unix epoch timestamp in seconds.
    std::string model; ///< Model identifier used for generation.
    std::vector<Choice> choices; ///< Non-empty list of completion choices.
    TokenUsage usage; ///< Validated token accounting (`REQ-005-01`).
};

/// @brief Streaming SSE chunk payload (`HeraldTypes::ChatCompletionChunk`, `REQ-003-01`).
/// @satisfies REQ-003-01
struct ChatCompletionChunk {
    std::string id; ///< Unique completion identifier shared across chunks.
    std::string object { "chat.completion.chunk" }; ///< Constant OpenAI chunk object type tag.
    std::uint64_t created { 0 }; ///< Unix epoch timestamp in seconds.
    std::string model; ///< Model identifier used for generation.
    std::vector<ChoiceDelta> choices; ///< List of choice deltas (empty on trailing usage chunk, `REQ-012-01`).
    std::optional<TokenUsage> usage { }; ///< Optional token usage summary on trailing stream chunk (`REQ-005-01`, `REQ-012-01`).
};

/// @brief Single model descriptor entry returned by `GET /v1/models` (`REQ-012-01`, `models_list_response.schema.json`).
/// @satisfies REQ-012-03
struct ModelInfo {
    std::string id; ///< Model identifier echoed in completions.
    std::string object { "model" }; ///< Constant OpenAI object type tag.
    std::uint64_t created { 0 }; ///< Unix epoch timestamp in seconds.
    std::string ownedBy { "herald" }; ///< Owning organization identifier.
};

/// @brief Response payload for `GET /v1/models` (`REQ-012-01`, `models_list_response.schema.json`).
/// @satisfies REQ-012-03
struct ModelsListResponse {
    std::string object { "list" }; ///< Constant OpenAI list type tag.
    std::vector<ModelInfo> data; ///< Non-empty list of available models.
};

/// @brief Unauthenticated liveness response payload for `GET /health` (`REQ-012-01`, `health_response.schema.json`).
/// @satisfies REQ-012-03
struct HealthResponse {
    std::string status { "ok" }; ///< Constant healthy status string.
};

/// @brief Internal token event emitted by `ModelRunner` (`HeraldTypes::TokenEvent`).
/// @satisfies REQ-003-02
struct TokenEvent {
    std::string text; ///< Generated text fragment.
    std::optional<ToolCall> toolCall { }; ///< Parsed tool call emitted when a `<tool_call>` completes (`REQ-013-01`).
    bool isReasoning { false }; ///< `true` when `text` originated inside `<think>...</think>` (`REQ-016-01`).
    bool isFinal { false }; ///< `true` on the final event carrying `finishReason`.
    std::optional<FinishReason> finishReason { }; ///< Present when `isFinal` is `true` (`REQ-006-01`).
};

/// @brief OpenAI-compatible error envelope with HTTP status (`HeraldTypes::APIError`, `REQ-004-01`).
/// @satisfies REQ-004-01
struct APIError {
    std::string message; ///< Human-readable error message.
    std::string type; ///< OpenAI error type category.
    std::optional<std::string> code { }; ///< Optional machine-readable error code.
    std::optional<std::string> param { }; ///< Optional offending request parameter name.
    http::StatusCode httpStatus { http::StatusCode::BadRequest }; ///< HTTP status (`400/401/404/405/429/500`).
};

/// @brief Output encoding format requested on `POST /v1/embeddings` (`REQ-025-01`).
/// @satisfies REQ-025-01
enum class EmbeddingEncodingFormat : std::uint8_t {
    Float, ///< JSON array of IEEE-754 floating-point numbers.
    Base64 ///< RFC 4648 base64 string of little-endian IEEE-754 binary32 values.
};

/// @brief Token accounting summary returned by `POST /v1/embeddings` (`REQ-025-01`).
/// @details Satisfies `totalTokens == promptTokens` (`REQ025_EmbedUsageInv`).
/// @satisfies REQ-025-01
struct EmbeddingUsage {
    std::uint64_t promptTokens { 0 }; ///< Total input tokens processed across all entries.
    std::uint64_t totalTokens { 0 }; ///< Equal to `promptTokens` for embedding requests.
};

/// @brief Validated request payload accepted on `POST /v1/embeddings` (`REQ-025-01`).
/// @details Exactly one of `textInputs` or `tokenInputs` is non-empty after validation.
/// @satisfies REQ-025-01
struct EmbeddingRequest {
    std::string model; ///< Target embedding model identifier.
    std::vector<std::string> textInputs; ///< Text strings to tokenise and embed.
    std::vector<std::vector<std::uint32_t>> tokenInputs; ///< Pre-tokenised ID sequences to embed verbatim.
    EmbeddingEncodingFormat encodingFormat { EmbeddingEncodingFormat::Float }; ///< Requested output encoding.
    std::optional<std::size_t> dimensions { }; ///< Optional Matryoshka truncation width before L2 normalisation.
    std::optional<std::string> user { }; ///< Optional opaque caller identifier.
};

/// @brief Single indexed embedding vector entry inside an `EmbeddingResponse` (`REQ-025-01`).
/// @satisfies REQ-025-01
struct EmbeddingDatum {
    std::uint64_t index { 0 }; ///< Zero-based position matching the input list order.
    std::vector<float> values; ///< L2-normalised embedding components.
};

/// @brief OpenAI-compatible HTTP `200` response payload for `POST /v1/embeddings` (`REQ-025-01`).
/// @satisfies REQ-025-01
struct EmbeddingResponse {
    std::string object { "list" }; ///< Constant OpenAI list object tag.
    std::vector<EmbeddingDatum> data; ///< Non-empty list of indexed embedding entries.
    std::string model; ///< Embedding model identifier used to compute vectors.
    EmbeddingUsage usage; ///< Token accounting summary (`totalTokens == promptTokens`).
    EmbeddingEncodingFormat encodingFormat { EmbeddingEncodingFormat::Float }; ///< Wire encoding format.
};

/// @brief Constructs a validated `TokenUsage` satisfying `REQ-005-01` (`REQ005_UsageAccountingInv`).
/// @details Guards against unsigned 64-bit wraparound and `cached > prompt` so callers cannot
///          produce an inconsistent usage record. Optional `prefillUs` and `decodeUs` carry
///          internal runner-measured phase timings for `REQ-018-01` access logging.
/// @param[in] prompt Input prompt token count.
/// @param[in] completion Generated completion token count.
/// @param[in] cached Prompt tokens reused from the prefix state cache (`<= prompt`).
/// @param[in] prefillUs Optional runner-measured prefill phase duration in microseconds (`REQ-018-01`).
/// @param[in] decodeUs Optional runner-measured decode phase duration in microseconds (`REQ-018-01`).
/// @return Validated `TokenUsage` on success, or `http::StatusCode::InternalServerError` on invalid bounds/overflow.
/// @throws None (noexcept).
[[nodiscard]] std::expected<TokenUsage, http::StatusCode> makeTokenUsage(
    std::uint64_t prompt,
    std::uint64_t completion,
    std::uint64_t cached                   = 0,
    std::optional<std::uint64_t> prefillUs = std::nullopt,
    std::optional<std::uint64_t> decodeUs  = std::nullopt) noexcept;

/// @brief Converts a `MessageRole` enumerator to its wire string.
/// @param[in] role Role enumerator.
/// @return Canonical lowercase OpenAI role string.
/// @throws None (noexcept).
[[nodiscard]] std::string_view roleToString(MessageRole role) noexcept;

/// @brief Parses a wire role string into `MessageRole`.
/// @param[in] text Candidate role string (`"system"`, `"user"`, `"assistant"`, `"tool"`).
/// @return Matching `MessageRole`, or `std::nullopt` if unrecognized.
/// @throws None (noexcept).
[[nodiscard]] std::optional<MessageRole> parseRole(std::string_view text) noexcept;

/// @brief Converts a `FinishReason` enumerator to its canonical wire string (`REQ-006-01`).
/// @param[in] reason Finish reason enumerator.
/// @return Canonical lowercase string matching `model/schemas/` and `HeraldServer.tla`.
/// @throws None (noexcept).
[[nodiscard]] std::string_view finishReasonToString(FinishReason reason) noexcept;

/// @brief Converts a `RequestState` enumerator to its exact SysML/TLA+ state name.
/// @param[in] state Request lifecycle state.
/// @return Canonical state name string view.
/// @throws None (noexcept).
[[nodiscard]] std::string_view stateToString(RequestState state) noexcept;

/// @brief Convenience factory constructing an `APIError` envelope (`REQ-004-01`).
/// @param[in] status HTTP error status code.
/// @param[in] message Human-readable diagnostic message.
/// @param[in] type OpenAI error category string.
/// @param[in] code Optional machine-readable error code.
/// @param[in] param Optional offending parameter name.
/// @return Populated `APIError`.
/// @throws std::bad_alloc if copying strings fails.
[[nodiscard]] APIError makeApiError(
    http::StatusCode status,
    std::string message,
    std::string type,
    std::optional<std::string> code  = std::nullopt,
    std::optional<std::string> param = std::nullopt);

} // namespace herald::types
