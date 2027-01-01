// REQ-001-01, REQ-002-01, REQ-003-01, REQ-004-01, REQ-005-01, REQ-006-01, REQ-007-02, REQ-009, REQ-010, REQ-011, REQ-021-01.
#include "../herald/runner/BatchOps.hpp"
#include "../herald/runner/DecodeOps.hpp"
#include "../herald/runner/ForwardOps.hpp"
#include "../herald/runner/Qwen4ExpBatchUtils.hpp"
#include "../herald/runner/RunnerInitOps.hpp"
#include "compute/CpuBackend.hpp"
#include "gguf/Quant.hpp"
#include "gguf/Types.hpp"
#include "herald/runner/EmbeddingRunner.hpp"
#include "herald/runner/ModelRunner.hpp"
#include "herald/runner/Qwen35Runner.hpp"
#include "herald/runner/Qwen3EmbeddingRunner.hpp"
#include "herald/runner/Qwen4ExpRunner.hpp"
#include "herald/server/InferenceServer.hpp"
#include "herald/server/TcpServer.hpp"
#include "herald/types/Schemas.hpp"
#include "herald/types/ToolCalling.hpp"
#include "herald/types/Types.hpp"
#if !defined(HERALD_DISABLE_OPENCL_TEST)
#include "opencl/OpenCLBackend.hpp"
#endif
#include "json/Parser.hpp"
#include "json/Schema.hpp"

#include <arpa/inet.h>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <memory>
#include <netinet/in.h>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

/// @brief Standalone end-to-end contract tests for Herald's 13-state `InferenceServer` (`REQ-001-01`..`REQ-007-02`).
namespace {

/// @brief Verifies a boolean condition and aborts with diagnostics on failure.
/// @param[in] condition Predicate expected to be `true`.
/// @param[in] label Descriptive assertion label.
/// @throws None (terminates process on failure).
void expect(bool condition, std::string_view label)
{
    if (!condition) {
        std::cerr << "FAIL: " << label << '\n';
        std::exit(EXIT_FAILURE);
    }
}

/// @brief Builds a raw HTTP/1.1 `POST /v1/chat/completions` request string.
/// @param[in] body JSON request payload.
/// @param[in] authHeader Optional `Authorization` header value.
/// @return Complete HTTP/1.1 wire bytes.
/// @throws std::bad_alloc if string construction fails.
std::string makePostRequest(std::string_view body, std::string_view authHeader = "")
{
    std::string req;
    req.append("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n");
    if (!authHeader.empty()) {
        req.append("Authorization: ");
        req.append(authHeader);
        req.append("\r\n");
    }
    req.append("Content-Length: ");
    req.append(std::to_string(body.size()));
    req.append("\r\n\r\n");
    req.append(body);
    return req;
}

/// @brief Extracts the HTTP response body following `\r\n\r\n`.
/// @param[in] wireBytes Complete HTTP/1.1 response bytes.
/// @return Body slice after the header terminator.
/// @throws None (noexcept).
std::string_view extractBody(std::string_view wireBytes) noexcept
{
    const std::size_t pos = wireBytes.find("\r\n\r\n");
    return (pos == std::string_view::npos) ? std::string_view { } : wireBytes.substr(pos + 4);
}

/// @brief Verifies that an error response matches `apiErrorSchema()` and terminates cleanly (`REQ-004-01`).
/// @param[in] resp Handled server response.
/// @param[in] expectedStatus Expected HTTP error status.
/// @param[in] label Assertion label.
/// @throws None (aborts via `expect` on failure).
void expectApiError(const herald::server::HandledResponse& resp, http::StatusCode expectedStatus, std::string_view label)
{
    expect(resp.status == expectedStatus, label);
    expect(resp.finalState == herald::types::RequestState::Done, "TerminalCleanInv: finalState is Done");
    expect(resp.headersCommitted, "headersCommitted on error response");
    expect(!resp.doneEmitted, "doneEmitted false on error response");

    const auto parsed = json::parse(extractBody(resp.wireBytes));
    expect(parsed.has_value(), "error body parses as JSON");
    expect(json::validate(*parsed, herald::types::apiErrorSchema()).has_value(), "error body matches api_error.schema.json");
}

/// @brief Tests non-streaming `200`, `REQ-002-01`, `REQ-005-01` usage accounting, and `REQ-006-01` finish reasons.
/// @throws None (aborts via `expect` on failure).
void testNonStreamingSuccess()
{
    herald::runner::DeterministicModelRunner runner(2, "one two three");
    herald::server::InferenceServer server(runner);

    const std::string body = R"({"model":"qwen3.5-4b","messages":[{"role":"user","content":"hello world"}]})";
    const auto resp        = server.handleRawRequest(makePostRequest(body));
    expect(resp.status == http::StatusCode::Ok, "non-streaming HTTP 200");
    expect(resp.finalState == herald::types::RequestState::Done, "non-streaming reaches Done");
    expect(resp.headersCommitted && !resp.doneEmitted, "non-streaming flags");

    const auto parsed = json::parse(extractBody(resp.wireBytes));
    expect(parsed.has_value(), "response body is valid JSON");
    expect(json::validate(*parsed, herald::types::chatCompletionResponseSchema()).has_value(),
        "response matches chat_completion_response.schema.json");

    const auto* usage     = parsed->find("usage");
    const auto prompt     = static_cast<std::uint64_t>(usage->find("prompt_tokens")->asNumber());
    const auto completion = static_cast<std::uint64_t>(usage->find("completion_tokens")->asNumber());
    const auto total      = static_cast<std::uint64_t>(usage->find("total_tokens")->asNumber());
    expect(total == prompt + completion, "REQ-005-01 total_tokens == prompt + completion");

    const auto* choices = parsed->find("choices");
    expect(choices->asArray()[0].find("finish_reason")->asString() == "stop", "default finish_reason is stop");

    // max_tokens = 2 forces finish_reason == "length".
    const std::string lenBody = R"({"model":"qwen3.5-4b","messages":[{"role":"user","content":"hi"}],"max_tokens":2})";
    const auto lenResp        = server.handleRawRequest(makePostRequest(lenBody));
    expect(lenResp.status == http::StatusCode::Ok, "max_tokens HTTP 200");
    const auto lenJson = json::parse(extractBody(lenResp.wireBytes));
    expect(lenJson->find("choices")->asArray()[0].find("finish_reason")->asString() == "length",
        "max_tokens produces finish_reason=length");

    // Overflow and cached > prompt guards in makeTokenUsage (REQ-005-01).
    expect(!herald::types::makeTokenUsage(std::numeric_limits<std::uint64_t>::max(), 1).has_value(),
        "makeTokenUsage rejects uint64 overflow");
    const auto validCachedUsage = herald::types::makeTokenUsage(10, 5, 4);
    expect(validCachedUsage.has_value() && validCachedUsage->totalTokens == 15 && validCachedUsage->cachedTokens == 4,
        "makeTokenUsage accepts cached <= prompt");
    expect(!herald::types::makeTokenUsage(10, 5, 11).has_value(),
        "makeTokenUsage rejects cached > prompt");
}

/// @brief Tests streaming SSE wire framing, chunk schemas, and `[DONE]` termination (`REQ-003-01`, `REQ-006-01`).
/// @throws None (aborts via `expect` on failure).
void testStreamingSSE()
{
    herald::runner::DeterministicModelRunner runner(2, "alpha beta");
    herald::server::InferenceServer server(runner);

    const std::string body = R"({"model":"qwen3.5-4b","messages":[{"role":"user","content":"go"}],"stream":true})";
    const auto resp        = server.handleRawRequest(makePostRequest(body));
    expect(resp.status == http::StatusCode::Ok, "SSE HTTP 200");
    expect(resp.finalState == herald::types::RequestState::Done, "SSE reaches Done");
    expect(resp.headersCommitted && resp.doneEmitted, "SSE headersCommitted and doneEmitted true");
    expect(resp.wireBytes.find("Content-Type: text/event-stream\r\n") != std::string::npos,
        "SSE Content-Type header");

    std::string_view remaining = extractBody(resp.wireBytes);
    expect(!remaining.empty(), "SSE body non-empty");

    bool sawDone           = false;
    bool sawUsage          = false;
    std::size_t chunkCount = 0;
    while (!remaining.empty()) {
        const std::size_t sep = remaining.find("\n\n");
        expect(sep != std::string_view::npos, "each SSE frame terminated by double LF");
        const std::string_view frame = remaining.substr(0, sep);
        remaining.remove_prefix(sep + 2);

        expect(frame.starts_with("data: "), "SSE frame starts with 'data: '");
        const std::string_view payload = frame.substr(6);
        if (payload == "[DONE]") {
            sawDone = true;
            expect(remaining.empty(), "[DONE] is strictly the final frame");
        } else {
            const auto chunkJson = json::parse(payload);
            expect(chunkJson.has_value(), "SSE chunk is valid JSON");
            expect(json::validate(*chunkJson, herald::types::chatCompletionChunkSchema()).has_value(),
                "SSE chunk matches chat_completion_chunk.schema.json");
            if (const auto* u = chunkJson->find("usage"); u && u->isObject()) {
                expect(chunkJson->find("choices")->asArray().empty(), "default SSE usage chunk has empty choices");
                const auto p = static_cast<std::uint64_t>(u->find("prompt_tokens")->asNumber());
                const auto c = static_cast<std::uint64_t>(u->find("completion_tokens")->asNumber());
                const auto t = static_cast<std::uint64_t>(u->find("total_tokens")->asNumber());
                expect(t == p + c, "default SSE usage chunk satisfies REQ-005-01");
                const auto* details = u->find("prompt_tokens_details");
                expect(details != nullptr && details->isObject(), "default SSE usage includes prompt_tokens_details");
                const auto* cachedNode = details->find("cached_tokens");
                expect(cachedNode != nullptr && cachedNode->isInteger()
                        && static_cast<std::uint64_t>(cachedNode->asNumber()) <= p,
                    "default SSE usage cached_tokens <= prompt_tokens");
                sawUsage = true;
            }
            ++chunkCount;
        }
    }
    expect(sawDone && sawUsage && chunkCount >= 2, "SSE emitted chunks, default usage chunk, and terminal [DONE]");
}

/// @brief Tests all error status codes `400`, `401`, `404`, `405`, `429`, and `500` (`REQ-004-01`).
/// @throws None (aborts via `expect` on failure).
void testAllErrorStatuses()
{
    herald::runner::DeterministicModelRunner runner(1, "ok");
    herald::server::ServerConfig cfg;
    cfg.bearerToken = "secret-token";
    herald::server::InferenceServer server(runner, cfg);

    expectApiError(server.handleRawRequest("BADREQUEST\r\n\r\n"), http::StatusCode::BadRequest, "400 malformed HTTP");
    expectApiError(server.handleRawRequest("POST /wrong HTTP/1.1\r\n\r\n"), http::StatusCode::NotFound, "404 wrong path");
    expectApiError(server.handleRawRequest("GET /v1/chat/completions HTTP/1.1\r\n\r\n"),
        http::StatusCode::MethodNotAllowed, "405 GET method");
    expectApiError(server.handleRawRequest(makePostRequest("{}")), http::StatusCode::Unauthorized, "401 missing bearer");
    expectApiError(server.handleRawRequest(makePostRequest("{}", "Bearer wrong")),
        http::StatusCode::Unauthorized, "401 wrong bearer");
    expectApiError(server.handleRawRequest(makePostRequest("{bad-json", "Bearer secret-token")),
        http::StatusCode::BadRequest, "400 invalid JSON");
    expectApiError(server.handleRawRequest(makePostRequest(R"({"model":"x"})", "Bearer secret-token")),
        http::StatusCode::BadRequest, "400 schema missing messages");
    expectApiError(server.handleRawRequest(
                       makePostRequest(R"({"model":"x","messages":[{"role":"user","content":"hi"}],"temperature":3.0})",
                           "Bearer secret-token")),
        http::StatusCode::BadRequest, "400 temperature out of range");
    expectApiError(server.handleRawRequest(
                       makePostRequest(R"({"model":"x","messages":[{"role":"user","content":"hi"}],"top_k":0})",
                           "Bearer secret-token")),
        http::StatusCode::BadRequest, "400 top_k below 1");
    expectApiError(server.handleRawRequest(
                       makePostRequest(R"({"model":"x","messages":[{"role":"user","content":"hi"}],"top_k":1.5})",
                           "Bearer secret-token")),
        http::StatusCode::BadRequest, "400 top_k non-integer");
    expectApiError(server.handleRawRequest(
                       makePostRequest(R"({"model":"x","messages":[{"role":"user","content":"hi"}],"presence_penalty":2.1})",
                           "Bearer secret-token")),
        http::StatusCode::BadRequest, "400 presence_penalty above 2.0");
    expectApiError(server.handleRawRequest(
                       makePostRequest(R"({"model":"x","messages":[{"role":"user","content":"hi"}],"presence_penalty":-2.1})",
                           "Bearer secret-token")),
        http::StatusCode::BadRequest, "400 presence_penalty below -2.0");
    expectApiError(server.handleRawRequest(
                       makePostRequest(R"({"model":"x","messages":[{"role":"user","content":"hi"}],"enable_thinking":"yes"})",
                           "Bearer secret-token")),
        http::StatusCode::BadRequest, "400 enable_thinking non-boolean");

    // Exhaust concurrency slot to trigger 429 Too Many Requests.
    expect(runner.tryAcquireSlot(), "acquire sole slot");
    expectApiError(server.handleRawRequest(
                       makePostRequest(R"({"model":"x","messages":[{"role":"user","content":"hi"}]})",
                           "Bearer secret-token")),
        http::StatusCode::TooManyRequests, "429 capacity exhausted");
    runner.releaseSlot();

    // Simulate pre-commit model failure to trigger 500 Internal Server Error.
    runner.setSimulateFailure(true);
    expectApiError(server.handleRawRequest(
                       makePostRequest(R"({"model":"x","messages":[{"role":"user","content":"hi"}]})",
                           "Bearer secret-token")),
        http::StatusCode::InternalServerError, "500 pre-commit failure");
}

/// @brief Appends a little-endian scalar value to a synthetic GGUF byte vector.
/// @tparam T Trivially copyable scalar type.
/// @param[in,out] buf Destination buffer.
/// @param[in] value Value to encode.
/// @throws std::bad_alloc if vector growth fails.
template <typename T>
void appendLe(std::vector<std::byte>& buf, T value)
{
    const std::size_t old = buf.size();
    buf.resize(old + sizeof(T));
    std::memcpy(buf.data() + old, &value, sizeof(T));
}

/// @brief Appends a length-prefixed GGUF string to `buf`.
/// @param[in,out] buf Destination buffer.
/// @param[in] s String bytes.
/// @throws std::bad_alloc if vector growth fails.
void appendGgufStr(std::vector<std::byte>& buf, std::string_view s)
{
    appendLe<std::uint64_t>(buf, s.size());
    const std::size_t old = buf.size();
    buf.resize(old + s.size());
    std::memcpy(buf.data() + old, s.data(), s.size());
}

/// @brief Builds a tiny synthetic 4-layer Qwen3.5 GGUF v3 model (3 DeltaNet + 1 GQA, optional MTP) for offline testing (`REQ-009`).
/// @param[in] strictTokens Provide a three-token structured response for REQ-015-02.
/// @param[in] includeMtp When `true`, appends a `blk.4` NextN/MTP layer with `Q8_0` `eh_proj` weights.
/// @return Complete GGUF v3 binary image.
/// @throws std::bad_alloc if buffer allocation fails.
std::vector<std::byte> buildSyntheticQwen35Gguf(bool includeMtp = false, bool strictTokens = false)
{
    constexpr std::uint32_t layers    = 4;
    constexpr std::uint32_t hidden    = 16;
    constexpr std::uint32_t ffn       = 32;
    constexpr std::uint32_t qHeads    = 2;
    constexpr std::uint32_t kvHeads   = 1;
    constexpr std::uint32_t headDim   = 8;
    constexpr std::uint32_t ropeDim   = 4;
    constexpr std::uint32_t ssmConv   = 4;
    constexpr std::uint32_t ssmState  = 4;
    constexpr std::uint32_t ssmGroups = 2;
    constexpr std::uint32_t ssmRank   = 4;
    constexpr std::uint32_t ssmInner  = 16;
    constexpr std::uint32_t convDim   = 2 * ssmGroups * ssmState + ssmRank * ssmState; // 32
    constexpr std::uint32_t vocab     = 12;

    struct TensorSpec {
        std::string name;
        std::vector<std::uint64_t> dims;
        gguf::TensorType type;
        std::uint64_t offset;
        std::vector<std::byte> bytes;
    };

    std::vector<TensorSpec> specs;
    std::uint64_t curOff = 0;
    auto addTensor       = [&](std::string name, std::vector<std::uint64_t> dims, float fillVal) {
        std::uint64_t count = 1;
        for (const auto d : dims)
            count *= d;
        while ((curOff % 32) != 0)
            ++curOff;
        std::vector<float> vals(count, fillVal);
        std::vector<std::byte> raw(count * sizeof(float));
        std::memcpy(raw.data(), vals.data(), raw.size());
        specs.push_back(TensorSpec {
            .name   = std::move(name),
            .dims   = std::move(dims),
            .type   = gguf::TensorType::F32,
            .offset = curOff,
            .bytes  = std::move(raw) });
        curOff += count * sizeof(float);
    };
    auto addQ80Tensor = [&](std::string name, std::vector<std::uint64_t> dims) {
        std::uint64_t count = 1;
        for (const auto d : dims)
            count *= d;
        while ((curOff % 32) != 0)
            ++curOff;
        const std::size_t nBlocks = count / 32;
        std::vector<gguf::BlockQ80> blocks(nBlocks);
        for (std::size_t b = 0; b < nBlocks; ++b) {
            blocks[b].d = 0x2400U; // ~0.0078125
            for (std::size_t j = 0; j < 32; ++j)
                blocks[b].qs[j] = static_cast<std::int8_t>((b + j) % 5 - 2);
        }
        std::vector<std::byte> raw(blocks.size() * sizeof(gguf::BlockQ80));
        std::memcpy(raw.data(), blocks.data(), raw.size());
        specs.push_back(TensorSpec {
            .name   = std::move(name),
            .dims   = std::move(dims),
            .type   = gguf::TensorType::Q8_0,
            .offset = curOff,
            .bytes  = std::move(raw) });
        curOff += raw.size();
    };

    addTensor("token_embd.weight", { hidden, vocab }, 0.05F);
    addTensor("output_norm.weight", { hidden }, 1.0F);
    for (std::uint32_t l = 0; l < layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        addTensor(p + "attn_norm.weight", { hidden }, 1.0F);
        addTensor(p + "post_attention_norm.weight", { hidden }, 1.0F);
        addTensor(p + "ffn_gate.weight", { hidden, ffn }, 0.01F);
        addTensor(p + "ffn_up.weight", { hidden, ffn }, 0.01F);
        addTensor(p + "ffn_down.weight", { ffn, hidden }, 0.01F);
        if ((l + 1) % 4 != 0) {
            addTensor(p + "attn_qkv.weight", { hidden, convDim }, 0.02F);
            addTensor(p + "attn_gate.weight", { hidden, ssmInner }, 0.02F);
            addTensor(p + "ssm_alpha.weight", { hidden, ssmRank }, 0.01F);
            addTensor(p + "ssm_beta.weight", { hidden, ssmRank }, 0.01F);
            addTensor(p + "ssm_conv1d.weight", { ssmConv, convDim }, 0.1F);
            addTensor(p + "ssm_dt.bias", { ssmRank }, 0.0F);
            addTensor(p + "ssm_a", { ssmRank }, -0.1F);
            addTensor(p + "ssm_norm.weight", { ssmState }, 1.0F);
            addTensor(p + "ssm_out.weight", { ssmInner, hidden }, 0.02F);
        } else {
            addTensor(p + "attn_q.weight", { hidden, qHeads * headDim * 2 }, 0.02F);
            addTensor(p + "attn_k.weight", { hidden, kvHeads * headDim }, 0.02F);
            addTensor(p + "attn_v.weight", { hidden, kvHeads * headDim }, 0.02F);
            addTensor(p + "attn_q_norm.weight", { headDim }, 1.0F);
            addTensor(p + "attn_k_norm.weight", { headDim }, 1.0F);
            addTensor(p + "attn_output.weight", { qHeads * headDim, hidden }, 0.02F);
        }
    }

    if (includeMtp) {
        const std::string p = "blk." + std::to_string(layers) + ".";
        addTensor(p + "nextn.enorm.weight", { hidden }, 1.0F);
        addTensor(p + "nextn.hnorm.weight", { hidden }, 1.0F);
        addQ80Tensor(p + "nextn.eh_proj.weight", { hidden * 2, hidden });
        addTensor(p + "nextn.shared_head_norm.weight", { hidden }, 1.0F);
        addTensor(p + "attn_norm.weight", { hidden }, 1.0F);
        addTensor(p + "post_attention_norm.weight", { hidden }, 1.0F);
        addTensor(p + "ffn_gate.weight", { hidden, ffn }, 0.01F);
        addTensor(p + "ffn_up.weight", { hidden, ffn }, 0.01F);
        addTensor(p + "ffn_down.weight", { ffn, hidden }, 0.01F);
        addTensor(p + "attn_q.weight", { hidden, qHeads * headDim * 2 }, 0.02F);
        addTensor(p + "attn_k.weight", { hidden, kvHeads * headDim }, 0.02F);
        addTensor(p + "attn_v.weight", { hidden, kvHeads * headDim }, 0.02F);
        addTensor(p + "attn_q_norm.weight", { headDim }, 1.0F);
        addTensor(p + "attn_k_norm.weight", { headDim }, 1.0F);
        addTensor(p + "attn_output.weight", { qHeads * headDim, hidden }, 0.02F);
    }

    std::vector<std::string> vocabTokens {
        "h", "i", "o", "k", " ", "\xC4\xA0", "\xC4\x8A",
        "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"
    };
    if (strictTokens) {
        vocabTokens = { "h", "i", R"({"items":[{"ok":)", "true", "}]}", "x", "y", "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>" };
    }
    const std::vector<std::int32_t> vocabTypes { 1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 4, 4 };

    std::vector<std::byte> buf;
    for (const char c : gguf::magicBytes)
        buf.push_back(static_cast<std::byte>(c));
    appendLe<std::uint32_t>(buf, 3);
    appendLe<std::uint64_t>(buf, specs.size());
    appendLe<std::uint64_t>(buf, 17); // KV metadata count

    auto kvStr = [&](std::string_view k, std::string_view v) {
        appendGgufStr(buf, k);
        appendLe<std::uint32_t>(buf, static_cast<std::uint32_t>(gguf::MetadataType::String));
        appendGgufStr(buf, v);
    };
    auto kvU32 = [&](std::string_view k, std::uint32_t v) {
        appendGgufStr(buf, k);
        appendLe<std::uint32_t>(buf, static_cast<std::uint32_t>(gguf::MetadataType::UInt32));
        appendLe<std::uint32_t>(buf, v);
    };
    auto kvF32 = [&](std::string_view k, float v) {
        appendGgufStr(buf, k);
        appendLe<std::uint32_t>(buf, static_cast<std::uint32_t>(gguf::MetadataType::Float32));
        appendLe<float>(buf, v);
    };

    kvStr("general.architecture", "qwen35");
    kvU32("qwen35.block_count", layers + (includeMtp ? 1U : 0U));
    kvU32("qwen35.embedding_length", hidden);
    kvU32("qwen35.feed_forward_length", ffn);
    kvU32("qwen35.attention.head_count", qHeads);
    kvU32("qwen35.attention.head_count_kv", kvHeads);
    kvU32("qwen35.attention.key_length", headDim);
    kvU32("qwen35.rope.dimension_count", ropeDim);
    kvF32("qwen35.rope.freq_base", 10000000.0F);
    kvF32("qwen35.attention.layer_norm_rms_epsilon", 1e-6F);
    kvU32("qwen35.full_attention_interval", 4);
    kvU32("qwen35.ssm.conv_kernel", ssmConv);
    kvU32("qwen35.ssm.state_size", ssmState);
    kvU32("qwen35.ssm.group_count", ssmGroups);
    kvU32("qwen35.ssm.time_step_rank", ssmRank);
    kvU32("qwen35.ssm.inner_size", ssmInner);

    appendGgufStr(buf, "tokenizer.ggml.tokens");
    appendLe<std::uint32_t>(buf, static_cast<std::uint32_t>(gguf::MetadataType::Array));
    appendLe<std::uint32_t>(buf, static_cast<std::uint32_t>(gguf::MetadataType::String));
    appendLe<std::uint64_t>(buf, vocabTokens.size());
    for (const auto& t : vocabTokens)
        appendGgufStr(buf, t);

    // Replace KV count from placeholder to real count before writing remaining keys.
    const std::uint64_t realKvCount = includeMtp ? 20 : 19;
    std::memcpy(buf.data() + 16, &realKvCount, sizeof(realKvCount));

    if (includeMtp)
        kvU32("qwen35.nextn_predict_layers", 1);

    appendGgufStr(buf, "tokenizer.ggml.token_type");
    appendLe<std::uint32_t>(buf, static_cast<std::uint32_t>(gguf::MetadataType::Array));
    appendLe<std::uint32_t>(buf, static_cast<std::uint32_t>(gguf::MetadataType::Int32));
    appendLe<std::uint64_t>(buf, vocabTypes.size());
    for (const auto tt : vocabTypes)
        appendLe<std::int32_t>(buf, tt);

    kvU32("tokenizer.ggml.eos_token_id", 9);

    for (const auto& s : specs) {
        appendGgufStr(buf, s.name);
        appendLe<std::uint32_t>(buf, static_cast<std::uint32_t>(s.dims.size()));
        for (const auto d : s.dims)
            appendLe<std::uint64_t>(buf, d);
        appendLe<std::uint32_t>(buf, static_cast<std::uint32_t>(s.type));
        appendLe<std::uint64_t>(buf, s.offset);
    }

    while ((buf.size() % 32) != 0)
        buf.push_back(std::byte { 0 });
    const std::size_t dataStart = buf.size();
    buf.resize(dataStart + curOff, std::byte { 0 });
    for (const auto& s : specs)
        std::memcpy(buf.data() + dataStart + s.offset, s.bytes.data(), s.bytes.size());

    return buf;
}

/// @brief Exercises the full hybrid Qwen3.5 forward pass through `InferenceServer` offline on `CpuBackend` (`REQ-009`).
/// @throws None (aborts via `expect` on failure).
void testSyntheticQwen35EndToEnd()
{
    const auto ggufBytes = buildSyntheticQwen35Gguf();
    auto cpu             = std::make_shared<compute::CpuBackend>();
    auto runner          = herald::runner::Qwen35ModelRunner::loadFromBuffer(
        ggufBytes,
        cpu,
        herald::runner::Qwen35RunnerOptions { .maxConcurrent = 1, .maxContextTokens = 64, .enableThinking = false });
    expect(runner.has_value(), "load synthetic Qwen3.5-4L GGUF");
    expect((*runner)->config().numLayers == 4U, "synthetic model has 4 layers");

    herald::server::InferenceServer server(**runner);
    const std::string body = R"({"model":"qwen3.5-tiny","messages":[{"role":"user","content":"hi"}],"temperature":0.0,"max_tokens":4})";
    const auto resp        = server.handleRawRequest(makePostRequest(body));
    expect(resp.status == http::StatusCode::Ok, "synthetic Qwen3.5 HTTP 200");
    const auto parsed = json::parse(extractBody(resp.wireBytes));
    expect(parsed.has_value(), "synthetic Qwen3.5 valid JSON");
    expect(json::validate(*parsed, herald::types::chatCompletionResponseSchema()).has_value(),
        "synthetic Qwen3.5 matches response schema");
    runner->reset();
    expect(cpu->liveBufferCount() == 0, "synthetic Qwen3.5 frees all backend buffers");
}

/// @brief Verifies synthetic MTP speculative decoding matches non-MTP greedy output verbatim (`REQ-009`).
/// @throws None (aborts via `expect` on failure).
void testSyntheticQwen35MtpEquivalence()
{
    const auto ggufBytes = buildSyntheticQwen35Gguf(true);
    auto cpu             = std::make_shared<compute::CpuBackend>();

    auto refRunner = herald::runner::Qwen35ModelRunner::loadFromBuffer(
        ggufBytes,
        cpu,
        herald::runner::Qwen35RunnerOptions { .maxConcurrent = 1, .maxContextTokens = 64, .enableThinking = false, .enableMtp = false });
    expect(refRunner.has_value() && !(*refRunner)->mtpActive(), "load synthetic model with MTP disabled");

    const herald::types::ChatCompletionRequest req {
        .model       = "qwen3.5-tiny",
        .messages    = { herald::types::ChatMessage { .role = herald::types::MessageRole::User, .content = "hi", .toolCalls = { } } },
        .stream      = false,
        .maxTokens   = 6,
        .temperature = 0.0,
        .topP        = 1.0,
        .stop        = { }
    };
    const auto refOut = (*refRunner)->generate(req);
    expect(refOut.has_value(), "baseline greedy generation succeeds");
    expect(refOut->usage.prefillUs.has_value() && refOut->usage.decodeUs.has_value(),
        "Qwen35ModelRunner reports prefillUs and decodeUs");
    {
        herald::types::ChatCompletionRequest singleTokReq = req;
        singleTokReq.maxTokens                            = 1;
        const auto singleOut                              = (*refRunner)->generate(singleTokReq);
        expect(singleOut.has_value() && singleOut->usage.prefillUs.has_value()
                && singleOut->usage.decodeUs.has_value() && *singleOut->usage.decodeUs == 0,
            "Qwen35ModelRunner reports zero decodeUs for max_tokens=1");
    }
    std::string refText;
    for (const auto& ev : refOut->events)
        refText.append(ev.text);

    for (std::size_t drafts : { std::size_t { 1 }, std::size_t { 2 } }) {
        auto mtpRunner = herald::runner::Qwen35ModelRunner::loadFromBuffer(
            ggufBytes,
            cpu,
            herald::runner::Qwen35RunnerOptions {
                .maxConcurrent    = 1,
                .maxContextTokens = 64,
                .enableThinking   = false,
                .enableMtp        = true,
                .mtpDraftTokens   = drafts });
        expect(mtpRunner.has_value() && (*mtpRunner)->mtpActive(), "load synthetic model with MTP enabled");
        expect((*mtpRunner)->config().numMtpLayers == 1U, "synthetic model reports 1 MTP layer");

        const auto mtpOut = (*mtpRunner)->generate(req);
        expect(mtpOut.has_value(), "MTP greedy generation succeeds");
        std::string mtpText;
        for (const auto& ev : mtpOut->events)
            mtpText.append(ev.text);

        expect(mtpText == refText, "MTP greedy text matches non-MTP verbatim");
        expect(mtpOut->usage.promptTokens == refOut->usage.promptTokens
                && mtpOut->usage.completionTokens == refOut->usage.completionTokens
                && mtpOut->usage.totalTokens == mtpOut->usage.promptTokens + mtpOut->usage.completionTokens,
            "MTP usage accounting matches REQ-005-01");
        expect((*mtpRunner)->lastMtpStats().draftsProposed > 0, "MTP proposed drafts");
    }

    refRunner->reset();
    expect(cpu->liveBufferCount() == 0, "synthetic Qwen3.5 MTP frees all backend buffers");
}

/// @brief Verifies draftless SAM/PLD and n-gram speculative decoding match greedy baseline verbatim on Qwen3.5 (`REQ-020-01`).
/// @throws None (aborts via `expect` on assertion failure).
void testDraftlessSpeculativeQwen35()
{
    const auto ggufBytes = buildSyntheticQwen35Gguf(false);
    auto cpu             = std::make_shared<compute::CpuBackend>();

    auto refRunner = herald::runner::Qwen35ModelRunner::loadFromBuffer(
        ggufBytes,
        cpu,
        herald::runner::Qwen35RunnerOptions {
            .maxConcurrent    = 1,
            .maxContextTokens = 64,
            .enableThinking   = false,
            .enableMtp        = false });
    expect(refRunner.has_value(), "load Qwen3.5 draftless baseline");

    const herald::types::ChatCompletionRequest req {
        .model       = "qwen3.5-tiny",
        .messages    = { herald::types::ChatMessage { .role = herald::types::MessageRole::User, .content = "hi hi hi hi hi", .toolCalls = { } } },
        .stream      = false,
        .maxTokens   = 8,
        .temperature = 0.0,
        .topP        = 1.0,
        .stop        = { }
    };
    const auto refOut = (*refRunner)->generate(req);
    expect(refOut.has_value(), "Qwen3.5 draftless baseline succeeds");
    std::string refText;
    for (const auto& ev : refOut->events)
        refText.append(ev.text);

    for (const speculative::NgramKind kind : { speculative::NgramKind::Sam, speculative::NgramKind::MapK, speculative::NgramKind::Simple }) {
        auto specRunner = herald::runner::Qwen35ModelRunner::loadFromBuffer(
            ggufBytes,
            cpu,
            herald::runner::Qwen35RunnerOptions {
                .maxConcurrent    = 1,
                .maxContextTokens = 64,
                .enableThinking   = false,
                .enableMtp        = false,
                .specConfig       = speculative::NgramConfig { .kind = kind, .n = 2, .m = 8, .minHits = 1, .specK = 4 } });
        expect(specRunner.has_value(), "load Qwen3.5 draftless speculative runner");
        const auto specOut = (*specRunner)->generate(req);
        expect(specOut.has_value(), "Qwen3.5 draftless generation succeeds");
        std::string specText;
        for (const auto& ev : specOut->events)
            specText.append(ev.text);
        expect(specText == refText, "Qwen3.5 draftless greedy output matches baseline verbatim");
        expect(specOut->usage.promptTokens == refOut->usage.promptTokens
                && specOut->usage.completionTokens == refOut->usage.completionTokens,
            "Qwen3.5 draftless usage matches baseline");
        expect((*specRunner)->telemetrySnapshot().specDraftsProposedTotal == (*specRunner)->lastSpecStats().proposed,
            "Qwen3.5 telemetry matches lastSpecStats");
        specRunner->reset();
    }

    refRunner->reset();
    expect(cpu->liveBufferCount() == 0, "Qwen3.5 draftless frees all backend buffers");
}

/// @brief Runs live end-to-end `POST /v1/chat/completions` against Qwen3.5-4B on AMD `gfx1200` when available (`REQ-009`).
/// @throws None (aborts via `expect` only when both model and OpenCL device are available).
void testLiveQwen35PioneerIfAvailable()
{
#if defined(HERALD_DISABLE_OPENCL_TEST)
    return;
#else
    constexpr std::string_view pioneerPath { "/models/unsloth/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-Q4_K_M.gguf" };
    if (::access(std::string(pioneerPath).c_str(), R_OK) != 0)
        return;

    auto ocl = opencl::OpenCLBackend::create();
    if (!ocl)
        return;

    std::shared_ptr<compute::Backend> backend(std::move(*ocl));
    std::cout << "Loading live Qwen3.5-4B on OpenCL device: " << backend->info().deviceName << '\n';
    const auto t0 = std::chrono::steady_clock::now();
    auto runner   = herald::runner::Qwen35ModelRunner::loadFromFile(
        pioneerPath,
        backend,
        herald::runner::Qwen35RunnerOptions { .maxConcurrent = 1, .maxContextTokens = 256, .enableThinking = false });
    expect(runner.has_value(), "load live Qwen3.5-4B-Q4_K_M.gguf");
    const auto t1 = std::chrono::steady_clock::now();
    std::cout << "Model loaded in "
              << std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count() << " ms\n";

    herald::server::InferenceServer server(**runner);
    const std::string body = R"({"model":"qwen3.5-4b","messages":[{"role":"user","content":"What is the capital of France? Reply in one word."}],"temperature":0.0,"max_tokens":16})";
    const auto g0          = std::chrono::steady_clock::now();
    const auto resp        = server.handleRawRequest(makePostRequest(body));
    const auto g1          = std::chrono::steady_clock::now();
    expect(resp.status == http::StatusCode::Ok, "live Qwen3.5-4B HTTP 200");

    const auto parsed = json::parse(extractBody(resp.wireBytes));
    expect(parsed.has_value(), "live Qwen3.5-4B valid JSON");
    expect(json::validate(*parsed, herald::types::chatCompletionResponseSchema()).has_value(),
        "live Qwen3.5-4B matches response schema");
    const auto* usage    = parsed->find("usage");
    const auto promptTok = static_cast<std::uint64_t>(usage->find("prompt_tokens")->asNumber());
    const auto compTok   = static_cast<std::uint64_t>(usage->find("completion_tokens")->asNumber());
    const auto totalTok  = static_cast<std::uint64_t>(usage->find("total_tokens")->asNumber());
    expect(totalTok == promptTok + compTok, "live REQ-005-01 usage accounting");

    const auto& content = parsed->find("choices")->asArray()[0].find("message")->find("content")->asString();
    expect(!content.empty(), "live Qwen3.5-4B produced non-empty reply");
    std::cout << "Live reply (" << compTok << " tok, "
              << std::chrono::duration_cast<std::chrono::milliseconds>(g1 - g0).count() << " ms): \""
              << content << "\"\n";

    // Measure live MTP acceptance rate on a longer greedy completion (REQ-009).
    const std::string longBody = R"({"model":"qwen3.5-4b","messages":[{"role":"user","content":"Explain in one concise paragraph why formal verification helps protocol servers avoid subtle bugs."}],"temperature":0.0,"max_tokens":64})";
    const auto lg0             = std::chrono::steady_clock::now();
    const auto lresp           = server.handleRawRequest(makePostRequest(longBody));
    const auto lg1             = std::chrono::steady_clock::now();
    expect(lresp.status == http::StatusCode::Ok, "live Qwen3.5-4B long HTTP 200");
    const auto lparsed = json::parse(extractBody(lresp.wireBytes));
    expect(lparsed.has_value(), "live Qwen3.5-4B long valid JSON");
    const auto lcomp  = static_cast<std::uint64_t>(lparsed->find("usage")->find("completion_tokens")->asNumber());
    const auto lms    = std::chrono::duration_cast<std::chrono::milliseconds>(lg1 - lg0).count();
    const auto stats  = (*runner)->lastMtpStats();
    const double rate = stats.draftsProposed > 0
        ? (100.0 * static_cast<double>(stats.draftsAccepted) / static_cast<double>(stats.draftsProposed))
        : 0.0;
    std::cout << "Live MTP stats: " << lcomp << " tok in " << lms << " ms, drafts="
              << stats.draftsAccepted << "/" << stats.draftsProposed << " (" << rate << "%)\n";
#endif
}

} // namespace

/// @brief Verifies incremental `WireSink` SSE emission ordering (`REQ-003-01`).
/// @throws None (aborts via `expect` on failure).
/// @satisfies REQ-003-02
void testIncrementalSSESink()
{
    herald::runner::DeterministicModelRunner runner(2, "Hi there");
    herald::server::InferenceServer server(runner);
    const std::string body = R"({"model":"qwen3.5","messages":[{"role":"user","content":"hello"}],"stream":true})";

    std::vector<std::string> chunks;
    const auto resp = server.handleRawRequest(makePostRequest(body), [&](std::string_view chunk) {
        chunks.emplace_back(chunk);
    });
    expect(resp.status == http::StatusCode::Ok, "incremental SSE HTTP 200");
    expect(resp.headersCommitted, "incremental SSE headers committed");
    expect(resp.doneEmitted, "incremental SSE DONE emitted");
    expect(resp.finalState == herald::types::RequestState::Done, "incremental SSE final state Done");
    expect(chunks.size() >= 3U, "incremental SSE emitted headers + delta(s) + final frame separately");
    expect(chunks.front().find("text/event-stream") != std::string::npos, "first sink chunk is SSE headers");
    expect(chunks.back().find("data: [DONE]\n\n") != std::string::npos, "last sink chunk ends with [DONE]");
}

/// @brief Connects a blocking IPv4 TCP socket to `127.0.0.1:port` (`REQ-001-01`, `REQ-008`).
/// @param[in] port Host-byte-order TCP port.
/// @return Connected socket descriptor.
/// @throws None (aborts via `expect` on failure).
/// @satisfies REQ-001-03
int connectLoopback(std::uint16_t port)
{
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    expect(fd >= 0, "create loopback socket");
    sockaddr_in addr { };
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(port);
    expect(::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1, "inet_pton loopback");
    expect(::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0, "connect loopback");
    return fd;
}

/// @brief Sends all bytes over a connected socket in tests.
/// @param[in] fd Connected socket descriptor.
/// @param[in] data Bytes to send.
/// @throws None (aborts via `expect` on failure).
/// @satisfies REQ-001-03
void sendAllLoopback(int fd, std::string_view data)
{
    std::size_t sent = 0;
    while (sent < data.size()) {
        const ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, 0);
        expect(n > 0, "loopback send succeeds");
        sent += static_cast<std::size_t>(n);
    }
}

/// @brief Reads an entire HTTP response until EOF on a loopback test socket.
/// @param[in] fd Connected socket descriptor.
/// @return Raw HTTP response wire bytes.
/// @throws std::bad_alloc if buffer growth fails.
/// @satisfies REQ-001-03
std::string readAllLoopback(int fd)
{
    std::string out;
    char buf[4096];
    for (;;) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0)
            break;
        out.append(buf, static_cast<std::size_t>(n));
    }
    return out;
}

/// @brief Controlled `ModelRunner` for deterministic concurrency and SSE disconnect tests (`REQ-003-01`, `REQ-004-01`).
/// @satisfies REQ-014-02
class BlockingTestRunner final : public herald::runner::ModelRunner {
public:
    /// @brief Attempts to acquire the sole active request slot.
    /// @return `true` if acquired, `false` when already occupied (`429`).
    /// @throws None (noexcept).
    [[nodiscard]] bool tryAcquireSlot() noexcept override
    {
        bool expected = false;
        return m_busy.compare_exchange_strong(expected, true, std::memory_order_acq_rel);
    }

    /// @brief Releases the active request slot.
    /// @throws None (noexcept).
    void releaseSlot() noexcept override
    {
        m_busy.store(false, std::memory_order_release);
    }

    /// @brief Blocks until `unblock()` is called after signaling `waitUntilEntered()`.
    /// @param[in] request Validated chat completion request.
    /// @return Deterministic `GenerationOutput`.
    /// @throws std::bad_alloc if allocating token events fails.
    [[nodiscard]] std::expected<GenerationOutput, herald::types::APIError> generate(
        const herald::types::ChatCompletionRequest& request) override
    {
        (void)request;
        if (m_blockOnce.exchange(false, std::memory_order_acq_rel)) {
            m_entered.set_value();
            m_gate.wait();
        }
        GenerationOutput out;
        out.events.push_back(herald::types::TokenEvent { .text = "ok", .isFinal = false, .finishReason = std::nullopt });
        out.events.push_back(herald::types::TokenEvent { .text = "", .isFinal = true, .finishReason = herald::types::FinishReason::Stop });
        out.usage = herald::types::TokenUsage { .promptTokens = 1, .completionTokens = 1, .totalTokens = 2 };
        return out;
    }

    /// @brief Streams up to 200 tokens with a short pause so disconnect tests can close mid-stream (`REQ-003-01`).
    /// @param[in] request Validated chat completion request.
    /// @param[in] onToken Token callback returning `false` on peer disconnect.
    /// @return Validated `TokenUsage`.
    /// @throws std::bad_alloc if token text allocation fails.
    [[nodiscard]] std::expected<herald::types::TokenUsage, herald::types::APIError> generateStreaming(
        const herald::types::ChatCompletionRequest& request,
        const TokenCallback& onToken) override
    {
        (void)request;
        std::uint64_t emitted = 0;
        for (int i = 0; i < 200; ++i) {
            if (!onToken(herald::types::TokenEvent { .text = "tok ", .isFinal = false, .finishReason = std::nullopt }))
                break;
            ++emitted;
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        m_lastStreamTokens.store(emitted, std::memory_order_release);
        (void)onToken(herald::types::TokenEvent { .text = "", .isFinal = true, .finishReason = herald::types::FinishReason::Stop });
        return herald::types::TokenUsage { .promptTokens = 1, .completionTokens = emitted, .totalTokens = 1 + emitted };
    }

    /// @brief Arms the next `generate()` call to block until `unblock()` is called.
    /// @throws None (noexcept).
    void armBlockOnce() noexcept { m_blockOnce.store(true, std::memory_order_release); }

    /// @brief Waits until the blocked `generate()` call has acquired its slot and entered.
    /// @throws std::future_error on promise/future failure.
    void waitUntilEntered() { m_entered.get_future().wait(); }

    /// @brief Releases the blocked `generate()` call.
    /// @throws None.
    void unblock() { m_gatePromise.set_value(); }

    /// @brief Returns the number of tokens emitted before the last streaming call stopped.
    /// @return Token count emitted.
    /// @throws None (noexcept).
    [[nodiscard]] std::uint64_t lastStreamTokens() const noexcept
    {
        return m_lastStreamTokens.load(std::memory_order_acquire);
    }

private:
    std::atomic<bool> m_busy { false }; ///< Sole execution slot flag.
    std::atomic<bool> m_blockOnce { false }; ///< Controls blocking of the first `generate()` call.
    std::atomic<std::uint64_t> m_lastStreamTokens { 0 }; ///< Tokens emitted during last streaming call.
    std::promise<void> m_entered { }; ///< Signals entry into blocked `generate()`.
    std::promise<void> m_gatePromise { }; ///< Unblocks `generate()`.
    std::shared_future<void> m_gate { m_gatePromise.get_future().share() }; ///< Shared unblock future.
};

/// @brief Integration tests for hardened `herald::server::TcpServer` over loopback TCP (`REQ-001-01`, `REQ-003-01`, `REQ-004-01`, `REQ-008`).
/// @throws None (aborts via `expect` on failure).
/// @satisfies REQ-017-01
void testTcpServerHardening()
{
    BlockingTestRunner runner;
    herald::server::InferenceServer server(runner);
    herald::server::TcpServerConfig cfg;
    cfg.host                 = "127.0.0.1";
    cfg.port                 = 0; // Ephemeral port avoids collisions.
    cfg.maxConnections       = 4;
    cfg.maxBodyBytes         = 256 * 1024;
    cfg.readTimeoutMs        = 300;
    cfg.maxKeepAliveRequests = 1;

    auto bound = herald::server::TcpServer::bind(server, cfg);
    expect(bound.has_value(), "TcpServer::bind ephemeral loopback port");
    herald::server::TcpServer* tcp = bound->get();
    const std::uint16_t port       = tcp->boundPort();
    std::thread serverThread([tcp]() { tcp->serve(); });

    // 1. Split-packet TCP delivery (headers, then body in two delayed fragments).
    {
        const std::string body      = R"({"model":"qwen3.5","messages":[{"role":"user","content":"split packet test"}]})";
        const std::string req       = makePostRequest(body);
        const std::size_t headerEnd = req.find("\r\n\r\n") + 4;
        const std::size_t bodyMid   = headerEnd + (req.size() - headerEnd) / 2;
        const int fd                = connectLoopback(port);
        sendAllLoopback(fd, std::string_view(req).substr(0, headerEnd));
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        sendAllLoopback(fd, std::string_view(req).substr(headerEnd, bodyMid - headerEnd));
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        sendAllLoopback(fd, std::string_view(req).substr(bodyMid));
        const std::string resp = readAllLoopback(fd);
        ::close(fd);
        expect(resp.starts_with("HTTP/1.1 200 OK\r\n"), "split-packet request returns 200 OK");
    }

    // 2. Large body (> 64 KiB, ~100 KiB prompt).
    {
        const std::string bigPrompt(100 * 1024, 'a');
        const std::string body = R"({"model":"qwen3.5","messages":[{"role":"user","content":")" + bigPrompt + R"("}]})";
        const int fd           = connectLoopback(port);
        sendAllLoopback(fd, makePostRequest(body));
        const std::string resp = readAllLoopback(fd);
        ::close(fd);
        expect(resp.starts_with("HTTP/1.1 200 OK\r\n"), "large >64 KiB body returns 200 OK");
    }

    // 3. Early oversized Content-Length rejection (400 matching api_error.schema.json) without sending body.
    {
        const std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                                "Content-Type: application/json\r\nContent-Length: 5242880\r\n\r\n";
        const int fd          = connectLoopback(port);
        sendAllLoopback(fd, req);
        const std::string resp = readAllLoopback(fd);
        ::close(fd);
        expect(resp.starts_with("HTTP/1.1 400 Bad Request\r\n"), "oversized Content-Length rejected with 400");
        const auto parsed = json::parse(extractBody(resp));
        expect(parsed.has_value() && json::validate(*parsed, herald::types::apiErrorSchema()).has_value(),
            "oversized Content-Length 400 matches api_error.schema.json");
    }

    // 4. Real concurrent overload returns HTTP 429 while first request is blocked in generate().
    {
        runner.armBlockOnce();
        const std::string body = R"({"model":"qwen3.5","messages":[{"role":"user","content":"concurrent"}]})";
        const std::string req  = makePostRequest(body);

        std::string resp1;
        std::thread t1([&]() {
            const int fd = connectLoopback(port);
            sendAllLoopback(fd, req);
            resp1 = readAllLoopback(fd);
            ::close(fd);
        });

        runner.waitUntilEntered();
        const int fd2 = connectLoopback(port);
        sendAllLoopback(fd2, req);
        const std::string resp2 = readAllLoopback(fd2);
        ::close(fd2);

        runner.unblock();
        t1.join();

        expect(resp2.starts_with("HTTP/1.1 429 Too Many Requests\r\n"), "concurrent overload returns 429");
        const auto parsed2 = json::parse(extractBody(resp2));
        expect(parsed2.has_value() && json::validate(*parsed2, herald::types::apiErrorSchema()).has_value(),
            "concurrent 429 matches api_error.schema.json");
        expect(resp1.starts_with("HTTP/1.1 200 OK\r\n"), "first concurrent request completes with 200 OK");
    }

    // 5. Mid-stream SSE disconnect stops generation early and leaves server healthy.
    {
        const std::string streamBody = R"({"model":"qwen3.5","messages":[{"role":"user","content":"stream"}],"stream":true})";
        const int fd                 = connectLoopback(port);
        sendAllLoopback(fd, makePostRequest(streamBody));
        char buf[1024];
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        expect(n > 0 && std::string_view(buf, static_cast<std::size_t>(n)).find("text/event-stream") != std::string_view::npos,
            "SSE disconnect test received headers");
        ::close(fd);

        // Give worker thread a moment to notice broken pipe and release slot.
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        expect(runner.lastStreamTokens() < 200, "SSE disconnect stops generation early");

        const int fdAfter = connectLoopback(port);
        sendAllLoopback(fdAfter, makePostRequest(R"({"model":"qwen3.5","messages":[{"role":"user","content":"after"}]})"));
        const std::string respAfter = readAllLoopback(fdAfter);
        ::close(fdAfter);
        expect(respAfter.starts_with("HTTP/1.1 200 OK\r\n"), "server stays healthy after SSE disconnect");
    }

    // 6. Slowloris read timeout returns 400 promptly without blocking subsequent requests.
    {
        const auto t0 = std::chrono::steady_clock::now();
        const int fd  = connectLoopback(port);
        sendAllLoopback(fd, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n");
        const std::string resp = readAllLoopback(fd);
        ::close(fd);
        const auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0)
                                   .count();
        expect(resp.starts_with("HTTP/1.1 400 Bad Request\r\n"), "slowloris partial headers return 400");
        expect(elapsedMs < 2000, "slowloris request times out promptly");
    }

    // 7. Graceful shutdown via requestStop().
    tcp->requestStop();
    serverThread.join();
}

/// @brief Verifies `top_k`, `presence_penalty`, per-request `enable_thinking`, and custom `maxContextTokens` (`REQ-004-01`, `REQ-009`).
/// @throws None (aborts via `expect` on failure).
/// @satisfies REQ-004-02
void testModelCardSamplingAndThinking()
{
    const auto gguf = buildSyntheticQwen35Gguf(true);

    // 1. Per-request enable_thinking toggle and top_k=1 greedy equivalence.
    {
        auto cpu = std::make_shared<compute::CpuBackend>();
        herald::runner::Qwen35RunnerOptions opts;
        opts.maxContextTokens = 64;
        opts.enableThinking   = false;
        opts.enableMtp        = false;
        auto runner           = herald::runner::Qwen35ModelRunner::loadFromBuffer(gguf, cpu, opts);
        expect(runner.has_value(), "load synthetic runner for sampling tests");
        herald::server::InferenceServer server(**runner);

        const auto noThink = server.handleRawRequest(makePostRequest(
            R"({"model":"qwen3.5","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"temperature":0.0,"enable_thinking":false})"));
        const auto think   = server.handleRawRequest(makePostRequest(
            R"({"model":"qwen3.5","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"temperature":0.0,"enable_thinking":true})"));
        expect(noThink.status == http::StatusCode::Ok && think.status == http::StatusCode::Ok,
            "enable_thinking true/false return 200 OK");
        const auto ntJson = json::parse(extractBody(noThink.wireBytes));
        const auto thJson = json::parse(extractBody(think.wireBytes));
        expect(ntJson.has_value() && thJson.has_value(), "enable_thinking JSON valid");
        const auto ntPrompt = static_cast<std::uint64_t>(ntJson->find("usage")->find("prompt_tokens")->asNumber());
        const auto thPrompt = static_cast<std::uint64_t>(thJson->find("usage")->find("prompt_tokens")->asNumber());
        expect(ntPrompt != thPrompt, "enable_thinking toggles ChatML prompt token count");

        const auto topK1 = server.handleRawRequest(makePostRequest(
            R"({"model":"qwen3.5","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"temperature":1.0,"top_k":1,"top_p":0.95})"));
        expect(topK1.status == http::StatusCode::Ok, "top_k=1 request returns 200 OK");
        const auto tkJson = json::parse(extractBody(topK1.wireBytes));
        expect(tkJson.has_value(), "top_k=1 JSON valid");
        const auto& greedyText = ntJson->find("choices")->asArray()[0].find("message")->find("content")->asString();
        const auto& topK1Text  = tkJson->find("choices")->asArray()[0].find("message")->find("content")->asString();
        expect(topK1Text == greedyText, "top_k=1 with temperature=1.0 matches greedy output");

        // Verify harness-compatible request with min_p, repetition_penalty, and reasoning_effort.
        const auto harnessReq = server.handleRawRequest(makePostRequest(
            R"({"model":"qwen3.5","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"min_p":0.05,"repetition_penalty":1.1,"reasoning_effort":"none","stream":false,"tool_choice":"auto","tools":[],"top_k":20,"top_p":0.95})"));
        expect(harnessReq.status == http::StatusCode::Ok, "harness request with min_p/repetition_penalty/reasoning_effort returns 200 OK");
        const auto badMinP = server.handleRawRequest(makePostRequest(
            R"({"model":"qwen3.5","messages":[{"role":"user","content":"hi"}],"min_p":1.5})"));
        expect(badMinP.status == http::StatusCode::BadRequest, "out-of-range min_p returns 400");
    }

    // 2. Exact MTP vs non-MTP equivalence under presence_penalty and top_k.
    {
        auto cpuRef = std::make_shared<compute::CpuBackend>();
        auto cpuMtp = std::make_shared<compute::CpuBackend>();
        herald::runner::Qwen35RunnerOptions refOpts;
        refOpts.maxContextTokens                    = 64;
        refOpts.enableMtp                           = false;
        herald::runner::Qwen35RunnerOptions mtpOpts = refOpts;
        mtpOpts.enableMtp                           = true;
        mtpOpts.mtpDraftTokens                      = 2;

        auto refRunner = herald::runner::Qwen35ModelRunner::loadFromBuffer(gguf, cpuRef, refOpts);
        auto mtpRunner = herald::runner::Qwen35ModelRunner::loadFromBuffer(gguf, cpuMtp, mtpOpts);
        expect(refRunner.has_value() && mtpRunner.has_value(), "load ref and MTP runners for penalty equivalence");
        herald::server::InferenceServer refServer(**refRunner);
        herald::server::InferenceServer mtpServer(**mtpRunner);

        for (const std::string_view penalty : { "1.5", "-2.0" }) {
            const std::string body = R"({"model":"qwen3.5","messages":[{"role":"user","content":"hi"}],"max_tokens":6,"temperature":0.0,"top_k":4,"presence_penalty":)"
                + std::string(penalty) + "}";
            const auto rRef = refServer.handleRawRequest(makePostRequest(body));
            const auto rMtp = mtpServer.handleRawRequest(makePostRequest(body));
            expect(rRef.status == http::StatusCode::Ok && rMtp.status == http::StatusCode::Ok,
                "presence_penalty MTP equivalence HTTP 200");
            const auto jRef = json::parse(extractBody(rRef.wireBytes));
            const auto jMtp = json::parse(extractBody(rMtp.wireBytes));
            expect(jRef.has_value() && jMtp.has_value(), "presence_penalty JSON valid");
            const auto& textRef = jRef->find("choices")->asArray()[0].find("message")->find("content")->asString();
            const auto& textMtp = jMtp->find("choices")->asArray()[0].find("message")->find("content")->asString();
            const auto compRef  = static_cast<std::uint64_t>(jRef->find("usage")->find("completion_tokens")->asNumber());
            const auto compMtp  = static_cast<std::uint64_t>(jMtp->find("usage")->find("completion_tokens")->asNumber());
            expect(textRef == textMtp && compRef == compMtp, "MTP matches non-MTP exactly with presence_penalty");
        }
    }

    // 3. Custom maxContextTokens enforcement.
    {
        auto cpu = std::make_shared<compute::CpuBackend>();
        herald::runner::Qwen35RunnerOptions opts;
        opts.maxContextTokens = 20;
        opts.enableMtp        = false;
        auto runner           = herald::runner::Qwen35ModelRunner::loadFromBuffer(gguf, cpu, opts);
        expect(runner.has_value(), "load runner with small maxContextTokens=20");
        herald::server::InferenceServer server(**runner);

        const auto okResp = server.handleRawRequest(makePostRequest(
            R"({"model":"qwen3.5","messages":[{"role":"user","content":"hi"}],"max_tokens":1,"temperature":0.0})"));
        expect(okResp.status == http::StatusCode::Ok, "short prompt fits within maxContextTokens=20");

        const auto tooLong = server.handleRawRequest(makePostRequest(
            R"({"model":"qwen3.5","messages":[{"role":"user","content":"hello world hello world hello world hello world"}],"max_tokens":1,"temperature":0.0})"));
        expectApiError(tooLong, http::StatusCode::BadRequest, "prompt exceeding maxContextTokens returns 400");
    }
}

/// @brief Verifies hybrid prefix state caching (`F32`, `F16`, `Q8_0`, `Q4_0`), exact `F32` parity, and LRU eviction (`REQ-009`).
/// @throws None (aborts via `expect` on failure).
/// @satisfies REQ-018-04
void testPrefixStateCaching()
{
    const auto gguf = buildSyntheticQwen35Gguf(true);

    const std::string turn1   = R"({"model":"qwen3.5","messages":[{"role":"system","content":"be brief"},{"role":"user","content":"hi"}],"max_tokens":5,"temperature":0.0})";
    const std::string turn2   = R"({"model":"qwen3.5","messages":[{"role":"system","content":"be brief"},{"role":"user","content":"hi"},{"role":"assistant","content":"ok"},{"role":"user","content":"bye"}],"max_tokens":5,"temperature":0.0})";
    const std::string altUser = R"({"model":"qwen3.5","messages":[{"role":"system","content":"be brief"},{"role":"user","content":"next"}],"max_tokens":5,"temperature":0.0})";

    auto extractReply = [](const herald::server::HandledResponse& r) -> std::tuple<std::string, std::uint64_t, std::uint64_t> {
        expect(r.status == http::StatusCode::Ok, "prefix cache request returns 200 OK");
        const auto j = json::parse(extractBody(r.wireBytes));
        expect(j.has_value(), "prefix cache JSON valid");
        return {
            j->find("choices")->asArray()[0].find("message")->find("content")->asString(),
            static_cast<std::uint64_t>(j->find("usage")->find("prompt_tokens")->asNumber()),
            static_cast<std::uint64_t>(j->find("usage")->find("completion_tokens")->asNumber())
        };
    };

    // 1. Bit-exact F32 parity with both MTP disabled and MTP enabled.
    for (const bool withMtp : { false, true }) {
        auto cpuRef    = std::make_shared<compute::CpuBackend>();
        auto cpuCached = std::make_shared<compute::CpuBackend>();
        herald::runner::Qwen35RunnerOptions refOpts;
        refOpts.maxContextTokens = 64;
        refOpts.enableMtp        = withMtp;
        refOpts.mtpDraftTokens   = 2;
        refOpts.prefixCacheSlots = 0;
        refOpts.kvCacheType      = compute::KvCacheType::F32;

        herald::runner::Qwen35RunnerOptions cacheOpts = refOpts;
        cacheOpts.prefixCacheSlots                    = 8;
        cacheOpts.prefixCachePrecision                = herald::types::PrefixCachePrecision::F32;

        auto refRunner   = herald::runner::Qwen35ModelRunner::loadFromBuffer(gguf, cpuRef, refOpts);
        auto cacheRunner = herald::runner::Qwen35ModelRunner::loadFromBuffer(gguf, cpuCached, cacheOpts);
        expect(refRunner.has_value() && cacheRunner.has_value(), "load ref and F32 prefix-cached runners");

        herald::server::InferenceServer refServer(**refRunner);
        herald::server::InferenceServer cacheServer(**cacheRunner);

        for (const std::string& reqBody : { turn1, turn2, altUser, turn1 }) {
            const auto rRef   = extractReply(refServer.handleRawRequest(makePostRequest(reqBody)));
            const auto rCache = extractReply(cacheServer.handleRawRequest(makePostRequest(reqBody)));
            expect(rRef == rCache, "F32 prefix cache matches cold prefill verbatim");
        }
        const auto stats = (*cacheRunner)->prefixCacheStats();
        expect(stats.hits >= 3U && stats.tokensReused > 0U, "F32 prefix cache recorded hits and reused tokens");
        (*cacheRunner)->clearPrefixCache();
        expect((*cacheRunner)->prefixCacheStats().cachedEntries == 0U
                && (*cacheRunner)->prefixCacheStats().cachedBytes == 0U,
            "clearPrefixCache resets entry and byte counts");
    }

    // 2. Quantized precision sweep: F32 > F16 > Q8_0 > Q4_0 footprint with cache hits.
    std::array<std::size_t, 4> footprints { };
    const std::array<herald::types::PrefixCachePrecision, 4> modes {
        herald::types::PrefixCachePrecision::F32,
        herald::types::PrefixCachePrecision::F16,
        herald::types::PrefixCachePrecision::Q8_0,
        herald::types::PrefixCachePrecision::Q4_0
    };
    for (std::size_t i = 0; i < modes.size(); ++i) {
        auto cpu = std::make_shared<compute::CpuBackend>();
        herald::runner::Qwen35RunnerOptions opts;
        opts.maxContextTokens     = 64;
        opts.enableMtp            = true;
        opts.mtpDraftTokens       = 2;
        opts.prefixCacheSlots     = 8;
        opts.prefixCachePrecision = modes[i];
        auto runner               = herald::runner::Qwen35ModelRunner::loadFromBuffer(gguf, cpu, opts);
        expect(runner.has_value(), "load prefix cache precision runner");
        herald::server::InferenceServer server(**runner);

        const auto coldResp = server.handleRawRequest(makePostRequest(turn1));
        expect(coldResp.status == http::StatusCode::Ok, "cold prefix cache request succeeds");
        const auto coldJson = json::parse(extractBody(coldResp.wireBytes));
        expect(coldJson.has_value(), "cold prefix cache response JSON parses");
        const auto* coldUsage = coldJson->find("usage");
        const auto coldCached = static_cast<std::uint64_t>(
            coldUsage->find("prompt_tokens_details")->find("cached_tokens")->asNumber());
        expect(coldCached == 0U, "cold request reports cached_tokens == 0");

        const auto warmResp = server.handleRawRequest(makePostRequest(turn1));
        expect(warmResp.status == http::StatusCode::Ok, "warm prefix cache request succeeds");
        const auto warmJson = json::parse(extractBody(warmResp.wireBytes));
        expect(warmJson.has_value(), "warm prefix cache response JSON parses");
        const auto* warmUsage = warmJson->find("usage");
        const auto warmPrompt = static_cast<std::uint64_t>(warmUsage->find("prompt_tokens")->asNumber());
        const auto warmCached = static_cast<std::uint64_t>(
            warmUsage->find("prompt_tokens_details")->find("cached_tokens")->asNumber());
        expect(warmCached > 0U && warmCached < warmPrompt, "warm request reports 0 < cached_tokens < prompt_tokens");
        const auto stats = (*runner)->prefixCacheStats();
        expect(stats.hits >= 1U && stats.tokensReused == warmCached && stats.cachedBytes > 0U,
            "quantized prefix cache records hit, matching cached_tokens, and positive footprint");
        footprints[i] = stats.cachedBytes;
    }
    expect(footprints[0] > footprints[1] && footprints[1] > footprints[2] && footprints[2] > footprints[3],
        "prefix cache footprint strictly decreases F32 > F16 > Q8_0 > Q4_0");

    // 3. LRU capacity cap (prefixCacheSlots = 1).
    {
        auto cpu = std::make_shared<compute::CpuBackend>();
        herald::runner::Qwen35RunnerOptions opts;
        opts.maxContextTokens     = 64;
        opts.enableMtp            = false;
        opts.prefixCacheSlots     = 1;
        opts.prefixCachePrecision = herald::types::PrefixCachePrecision::F16;
        auto runner               = herald::runner::Qwen35ModelRunner::loadFromBuffer(gguf, cpu, opts);
        expect(runner.has_value(), "load LRU=1 prefix cache runner");
        herald::server::InferenceServer server(**runner);
        (void)extractReply(server.handleRawRequest(makePostRequest(turn1)));
        (void)extractReply(server.handleRawRequest(makePostRequest(turn2)));
        expect((*runner)->prefixCacheStats().cachedEntries == 1U, "LRU eviction enforces prefixCacheSlots=1");
    }

    // 4. Active KV cache alignment validation on synthetic headDim=8 model.
    {
        auto cpu = std::make_shared<compute::CpuBackend>();
        for (const auto badType : { compute::KvCacheType::Q8_0, compute::KvCacheType::Q4_0 }) {
            herald::runner::Qwen35RunnerOptions opts;
            opts.maxContextTokens = 64;
            opts.kvCacheType      = badType;
            const auto res        = herald::runner::Qwen35ModelRunner::loadFromBuffer(gguf, cpu, opts);
            expect(!res.has_value() && res.error().code == "invalid_kv_cache_type",
                "quantized active KV cache rejects non-32-aligned headDim=8");
        }
        for (const auto goodType : { compute::KvCacheType::F16, compute::KvCacheType::F32 }) {
            herald::runner::Qwen35RunnerOptions opts;
            opts.maxContextTokens = 64;
            opts.kvCacheType      = goodType;
            const auto res        = herald::runner::Qwen35ModelRunner::loadFromBuffer(gguf, cpu, opts);
            expect(res.has_value(), "F16/F32 active KV cache accepts headDim=8");
        }
    }
}

/// @brief Verifies OpenAI drop-in client compatibility endpoints and request fields (`REQ-012-01`).
/// @details Covers unauthenticated `GET /health` (`200`/`405`), authenticated `GET /v1/models`
///          (`200`/`401`/`405`), SSE `stream_options.include_usage` trailing `choices: []` usage chunk,
///          standard request fields (`max_completion_tokens`, `seed`, `n=1`, `user`), validation
///          rejections (`400`), and per-request reproducible `seed` on `Qwen35ModelRunner`.
/// @throws None (aborts via `expect` on failure).
/// @satisfies REQ-012-01
void testClientCompatibilityEndpoints()
{
    auto makeRaw = [](std::string_view method, std::string_view path, std::string_view authHeader = "") {
        std::string req;
        req.append(method).append(" ").append(path).append(" HTTP/1.1\r\nHost: localhost\r\n");
        if (!authHeader.empty())
            req.append("Authorization: ").append(authHeader).append("\r\n");
        req.append("Content-Length: 0\r\n\r\n");
        return req;
    };

    // 1. GET /health (unauthenticated) & GET /v1/models (authenticated when bearerToken is set).
    {
        herald::runner::DeterministicModelRunner runner;
        herald::server::ServerConfig cfg;
        cfg.bearerToken = "secret-key";
        cfg.modelId     = "herald-test-model";
        herald::server::InferenceServer server(runner, cfg);

        const auto healthOk = server.handleRawRequest(makeRaw("GET", "/health"));
        expect(healthOk.status == http::StatusCode::Ok && healthOk.finalState == herald::types::RequestState::Done,
            "GET /health returns 200 without auth");
        const auto healthJson = json::parse(extractBody(healthOk.wireBytes));
        expect(healthJson.has_value() && healthJson->find("status") != nullptr
                && healthJson->find("status")->asString() == "ok",
            "GET /health body is {\"status\":\"ok\"}");

        const auto healthPost = server.handleRawRequest(makeRaw("POST", "/health"));
        expectApiError(healthPost, http::StatusCode::MethodNotAllowed, "POST /health returns 405");

        const auto modelsUnauth = server.handleRawRequest(makeRaw("GET", "/v1/models"));
        expectApiError(modelsUnauth, http::StatusCode::Unauthorized, "GET /v1/models without auth returns 401");

        const auto modelsOk = server.handleRawRequest(makeRaw("GET", "/v1/models", "Bearer secret-key"));
        expect(modelsOk.status == http::StatusCode::Ok && modelsOk.finalState == herald::types::RequestState::Done,
            "GET /v1/models with valid Bearer returns 200");
        const auto modelsJson = json::parse(extractBody(modelsOk.wireBytes));
        expect(modelsJson.has_value()
                && modelsJson->find("object")->asString() == "list"
                && modelsJson->find("data")->asArray().size() == 1
                && modelsJson->find("data")->asArray()[0].find("id")->asString() == "herald-test-model",
            "GET /v1/models returns configured model id");

        const auto modelsPost = server.handleRawRequest(makeRaw("POST", "/v1/models", "Bearer secret-key"));
        expectApiError(modelsPost, http::StatusCode::MethodNotAllowed, "POST /v1/models returns 405");

        // 2. Streaming with stream_options.include_usage=true emits trailing choices: [] usage chunk + [DONE].
        const auto sseResp = server.handleRawRequest(makePostRequest(
            R"({"model":"herald-test-model","messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"include_usage":true},"max_completion_tokens":8,"seed":42,"n":1,"user":"u1"})",
            "Bearer secret-key"));
        expect(sseResp.status == http::StatusCode::Ok && sseResp.doneEmitted,
            "stream_options.include_usage SSE completes with [DONE]");
        const std::string body = std::string(extractBody(sseResp.wireBytes));
        expect(body.ends_with("data: [DONE]\n\n"), "SSE usage stream ends with data: [DONE]\\n\\n");
        const auto lastDataPos = body.rfind("data: {", body.size() - 15);
        expect(lastDataPos != std::string::npos, "trailing usage chunk frame present");
        const auto frameEnd       = body.find("\n\n", lastDataPos);
        const auto usageChunkJson = json::parse(std::string_view(body).substr(lastDataPos + 6, frameEnd - (lastDataPos + 6)));
        expect(usageChunkJson.has_value()
                && usageChunkJson->find("choices")->asArray().empty()
                && usageChunkJson->find("usage") != nullptr,
            "trailing stream chunk has empty choices and usage object");
        const auto* u = usageChunkJson->find("usage");
        const auto p  = static_cast<std::uint64_t>(u->find("prompt_tokens")->asNumber());
        const auto c  = static_cast<std::uint64_t>(u->find("completion_tokens")->asNumber());
        const auto t  = static_cast<std::uint64_t>(u->find("total_tokens")->asNumber());
        expect(t == p + c, "trailing stream usage satisfies REQ-005-01");

        // 2b. Explicit stream_options.include_usage=false omits the trailing usage chunk while preserving [DONE].
        const auto noUsageResp = server.handleRawRequest(makePostRequest(
            R"({"model":"herald-test-model","messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"include_usage":false},"max_completion_tokens":8})",
            "Bearer secret-key"));
        expect(noUsageResp.status == http::StatusCode::Ok && noUsageResp.doneEmitted,
            "stream_options.include_usage=false SSE completes with [DONE]");
        const std::string noUsageBody = std::string(extractBody(noUsageResp.wireBytes));
        expect(noUsageBody.ends_with("data: [DONE]\n\n"), "include_usage=false SSE ends with data: [DONE]\\n\\n");
        expect(noUsageBody.find("\"usage\"") == std::string::npos, "include_usage=false SSE omits usage chunk");

        // 3. Invalid standard fields return 400.
        expectApiError(
            server.handleRawRequest(makePostRequest(
                R"({"model":"m","messages":[{"role":"user","content":"x"}],"n":2})",
                "Bearer secret-key")),
            http::StatusCode::BadRequest,
            "n=2 returns 400");
        expectApiError(
            server.handleRawRequest(makePostRequest(
                R"({"model":"m","messages":[{"role":"user","content":"x"}],"seed":1.5})",
                "Bearer secret-key")),
            http::StatusCode::BadRequest,
            "fractional seed returns 400");
        expectApiError(
            server.handleRawRequest(makePostRequest(
                R"({"model":"m","messages":[{"role":"user","content":"x"}],"stream_options":{"extra":true}})",
                "Bearer secret-key")),
            http::StatusCode::BadRequest,
            "unknown stream_options field returns 400");
    }

    // 4. Per-request reproducible seed on synthetic Qwen35ModelRunner.
    {
        const auto gguf = buildSyntheticQwen35Gguf(false);
        auto cpu        = std::make_shared<compute::CpuBackend>();
        herald::runner::Qwen35RunnerOptions opts;
        opts.maxContextTokens = 64;
        opts.enableMtp        = false;
        auto runner           = herald::runner::Qwen35ModelRunner::loadFromBuffer(gguf, cpu, opts);
        expect(runner.has_value(), "load synthetic runner for seed test");
        herald::server::InferenceServer server(**runner);

        const std::string req = R"({"model":"qwen3.5","messages":[{"role":"user","content":"hi"}],"max_completion_tokens":6,"temperature":0.9,"seed":12345})";
        const auto r1         = server.handleRawRequest(makePostRequest(req));
        const auto r2         = server.handleRawRequest(makePostRequest(req));
        expect(r1.status == http::StatusCode::Ok && r2.status == http::StatusCode::Ok,
            "seeded requests return 200 OK");
        const auto j1 = json::parse(extractBody(r1.wireBytes));
        const auto j2 = json::parse(extractBody(r2.wireBytes));
        expect(j1.has_value() && j2.has_value()
                && j1->find("choices")->asArray()[0].find("message")->find("content")->asString()
                    == j2->find("choices")->asArray()[0].find("message")->find("content")->asString(),
            "identical per-request seed produces identical output");
    }
}

/// @brief Verifies native OpenAI tool calling (`tools`, `tool_choice`, `tool_calls`, `role: "tool"`) (`REQ-013-01`).
/// @details Covers Qwen3.5 XML ChatML prompt formatting, split-token streaming tool-call parsing,
///          typed argument coercion, JSON fallback, non-streaming and SSE streaming `tool_calls`
///          responses with `finish_reason == "tool_calls"`, `tool_choice == "none"`, and `400` errors.
/// @throws None (aborts via `expect` on failure).
/// @satisfies REQ-013-01
void testToolCallingEndToEnd()
{
    // 1. Prompt formatting: <tools>, assistant <tool_call>, grouped <tool_response>, tool_choice hints.
    {
        herald::types::ToolDefinition def;
        def.type          = "function";
        def.function.name = "get_weather";
        def.function.parameterTypes.emplace("location", "string");
        def.function.parameterTypes.emplace("days", "integer");
        def.function.parameterTypes.emplace("metric", "boolean");
        def.rawJson = R"({"type":"function","function":{"name":"get_weather"}})";

        herald::types::ChatCompletionRequest req;
        req.model = "qwen3.5";
        req.tools.push_back(def);
        req.toolChoiceMode = herald::types::ToolChoiceMode::Required;
        req.messages.push_back(herald::types::ChatMessage { .role = herald::types::MessageRole::System, .content = "Be concise." });
        req.messages.push_back(herald::types::ChatMessage { .role = herald::types::MessageRole::User, .content = "Weather?" });
        herald::types::ChatMessage assistantTc;
        assistantTc.role          = herald::types::MessageRole::Assistant;
        assistantTc.contentIsNull = true;
        assistantTc.toolCalls.push_back(herald::types::ToolCall {
            .id       = "call_0",
            .type     = "function",
            .function = herald::types::ToolCallFunction {
                .name      = "get_weather",
                .arguments = R"({"location":"Tokyo","days":2,"metric":true})" } });
        req.messages.push_back(assistantTc);
        req.messages.push_back(herald::types::ChatMessage {
            .role       = herald::types::MessageRole::Tool,
            .content    = R"({"temp_c":18})",
            .toolCallId = "call_0" });

        const auto formatted = herald::types::formatQwen35ChatPrompt(req, false);
        expect(formatted.fullPrompt.find("<tools>") != std::string::npos
                && formatted.fullPrompt.find("MUST call one of the provided functions") != std::string::npos
                && formatted.fullPrompt.find("<function=get_weather>") != std::string::npos
                && formatted.fullPrompt.find("<tool_response>\n{\"temp_c\":18}\n</tool_response>") != std::string::npos
                && formatted.systemPrefixChars > 0
                && formatted.historyPrefixChars > formatted.systemPrefixChars,
            "formatQwen35ChatPrompt renders tools, tool_calls, and tool_response");

        // 2. Split-token streaming parser + typed coercion (string, int, bool) + JSON fallback.
        herald::types::StreamingToolCallParser parser(req.tools, "req1");
        std::vector<herald::types::TokenEvent> all;
        for (const std::string_view chunk : {
                 "Thinking... <",
                 "tool_call>\n<function=get_weather>\n<parameter=location>\nTokyo\n</parameter>\n",
                 "<parameter=days>\n3\n</parameter>\n<parameter=metric>\ntrue\n</parameter>\n</function>\n</tool_call>",
                 "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"location\":\"Paris\"}}</tool_call>" }) {
            for (auto& ev : parser.feed(chunk))
                all.push_back(std::move(ev));
        }
        for (auto& ev : parser.flush())
            all.push_back(std::move(ev));

        expect(parser.emittedToolCalls() == 2, "StreamingToolCallParser parses XML and JSON fallback tool calls");
        std::vector<herald::types::ToolCall> parsedCalls;
        for (const auto& ev : all) {
            if (ev.toolCall)
                parsedCalls.push_back(*ev.toolCall);
        }
        expect(parsedCalls.size() == 2, "two ToolCall events emitted");
        const auto args0 = json::parse(parsedCalls[0].function.arguments);
        expect(args0.has_value()
                && args0->find("location")->asString() == "Tokyo"
                && args0->find("days")->isInteger() && static_cast<int>(args0->find("days")->asNumber()) == 3
                && args0->find("metric")->isBool() && args0->find("metric")->asBool(),
            "XML parameter values coerced using schema parameterTypes");
        const auto args1 = json::parse(parsedCalls[1].function.arguments);
        expect(args1.has_value() && args1->find("location")->asString() == "Paris",
            "JSON fallback tool call parsed");

        // 2b. Truncated parameter XML must not parse as empty-arg tool call, and must not leak into content (REQ-013-01).
        herald::types::ToolDefinition shellDef;
        shellDef.type          = "function";
        shellDef.function.name = "shell";
        shellDef.function.parameterTypes.emplace("command", "string");
        const std::vector<herald::types::ToolDefinition> shellTools { shellDef };

        expect(!herald::types::parseToolCallBlock("<function=shell><parameter=command>unclosed", shellTools, "t0").has_value(),
            "truncated <parameter=...> returns nullopt");

        {
            // Case 1: Truncated unclosed <tool_call> with restarted header at EOF -> 0 calls, 0 leaked markup.
            herald::types::StreamingToolCallParser truncParser(shellTools, "trunc");
            std::string leaked;
            std::size_t calls = 0;
            for (const auto& ev : truncParser.feed(
                     "<tool_call>\n<function=shell>\n<parameter=command>\ncd /home/agent/Harness && echo \"===<tool_call>\n<function=shell>")) {
                if (ev.toolCall)
                    ++calls;
                else
                    leaked.append(ev.text);
            }
            for (const auto& ev : truncParser.flush()) {
                if (ev.toolCall)
                    ++calls;
                else
                    leaked.append(ev.text);
            }
            expect(calls == 0 && leaked.empty(),
                "truncated unclosed <tool_call> emits no bogus calls and leaks no XML into content");
        }
        {
            // Case 2: Complete <function=...>...</function> missing </tool_call> at EOF -> recovered cleanly.
            herald::types::StreamingToolCallParser eofRecover(shellTools, "eof");
            std::vector<herald::types::ToolCall> recovered;
            std::string leaked;
            for (const auto& ev : eofRecover.feed("<tool_call>\n<function=shell>\n<parameter=command>\nls -la\n</parameter>\n</function>")) {
                if (ev.toolCall)
                    recovered.push_back(*ev.toolCall);
                else
                    leaked.append(ev.text);
            }
            for (const auto& ev : eofRecover.flush()) {
                if (ev.toolCall)
                    recovered.push_back(*ev.toolCall);
                else
                    leaked.append(ev.text);
            }
            expect(recovered.size() == 1 && leaked.empty()
                    && recovered[0].function.name == "shell"
                    && json::parse(recovered[0].function.arguments)->find("command")->asString() == "ls -la",
                "complete <function=...> missing </tool_call> recovered on flush");
        }
        {
            // Case 3: Abandoned/restarted <tool_call><function= prefix inside a block -> recovers restarted call.
            herald::types::StreamingToolCallParser restartParser(shellTools, "rst");
            std::vector<herald::types::ToolCall> recovered;
            std::string leaked;
            for (const auto& ev : restartParser.feed(
                     "<tool_call>\n<function=shell>\n<parameter=command>\ncd ... && echo \"===<tool_call>\n<function=shell>\n<parameter=command>\npwd\n</parameter>\n</function>\n</tool_call>")) {
                if (ev.toolCall)
                    recovered.push_back(*ev.toolCall);
                else
                    leaked.append(ev.text);
            }
            for (const auto& ev : restartParser.flush()) {
                if (ev.toolCall)
                    recovered.push_back(*ev.toolCall);
                else
                    leaked.append(ev.text);
            }
            expect(recovered.size() == 1 && leaked.empty()
                    && json::parse(recovered[0].function.arguments)->find("command")->asString() == "pwd",
                "abandoned/restarted <tool_call> recovers final call without leaking");
        }
        {
            // Case 4: Two consecutive tool calls where the first omits </tool_call> -> emits both calls.
            herald::types::StreamingToolCallParser consecParser(shellTools, "consec");
            std::vector<herald::types::ToolCall> recovered;
            std::string leaked;
            for (const auto& ev : consecParser.feed(
                     "<tool_call><function=shell><parameter=command>a</parameter></function>\n"
                     "<tool_call><function=shell><parameter=command>b</parameter></function></tool_call>")) {
                if (ev.toolCall)
                    recovered.push_back(*ev.toolCall);
                else
                    leaked.append(ev.text);
            }
            for (const auto& ev : consecParser.flush()) {
                if (ev.toolCall)
                    recovered.push_back(*ev.toolCall);
                else
                    leaked.append(ev.text);
            }
            expect(recovered.size() == 2 && leaked.empty()
                    && json::parse(recovered[0].function.arguments)->find("command")->asString() == "a"
                    && json::parse(recovered[1].function.arguments)->find("command")->asString() == "b",
                "consecutive tool calls missing first </tool_call> both emitted");
        }
        {
            // Case 5: Literal "<tool_call>" inside a quoted parameter value is preserved intact.
            herald::types::StreamingToolCallParser literalParser(shellTools, "lit");
            std::vector<herald::types::ToolCall> recovered;
            std::string leaked;
            for (const auto& ev : literalParser.feed(
                     "<tool_call><function=shell><parameter=command>grep \"<tool_call>\" src</parameter></function></tool_call>")) {
                if (ev.toolCall)
                    recovered.push_back(*ev.toolCall);
                else
                    leaked.append(ev.text);
            }
            for (const auto& ev : literalParser.flush()) {
                if (ev.toolCall)
                    recovered.push_back(*ev.toolCall);
                else
                    leaked.append(ev.text);
            }
            expect(recovered.size() == 1 && leaked.empty()
                    && json::parse(recovered[0].function.arguments)->find("command")->asString() == "grep \"<tool_call>\" src",
                "literal <tool_call> inside parameter value preserved");
        }
        {
            // 2c. formatQwen4ChatPrompt synchronizes startsInThinking with resolved reasoning_effort (REQ-016-01).
            herald::types::ChatCompletionRequest effortReq;
            effortReq.model = "qwen4";
            effortReq.messages.push_back(herald::types::ChatMessage { .role = herald::types::MessageRole::User, .content = "hi" });
            effortReq.reasoningEffort = "off";
            expect(!herald::types::formatQwen4ChatPrompt(effortReq, true).startsInThinking,
                "formatQwen4ChatPrompt sets startsInThinking=false when reasoning_effort=off");
            effortReq.reasoningEffort = "high";
            expect(herald::types::formatQwen4ChatPrompt(effortReq, false).startsInThinking,
                "formatQwen4ChatPrompt sets startsInThinking=true when reasoning_effort=high");

            // 2d. formatQwen4ChatPrompt preserves whitespace verbatim on system/user/tool and trims only assistant (REQ-013-01, REQ-019-01).
            herald::types::ChatCompletionRequest wsReq;
            wsReq.model = "qwen4";
            wsReq.messages.push_back(herald::types::ChatMessage { .role = herald::types::MessageRole::System, .content = "  sys indent\n" });
            wsReq.messages.push_back(herald::types::ChatMessage { .role = herald::types::MessageRole::User, .content = "  user indent\n" });
            wsReq.messages.push_back(herald::types::ChatMessage {
                .role             = herald::types::MessageRole::Assistant,
                .content          = "  trimmed reply  \n",
                .reasoningContent = "  trimmed thought  \n" });
            wsReq.messages.push_back(herald::types::ChatMessage { .role = herald::types::MessageRole::Tool, .content = "    line1\n    line2\n" });
            const std::string wsPrompt = herald::types::formatQwen4ChatPrompt(wsReq, false).fullPrompt;
            expect(wsPrompt.find("<|im_start|>system\n  sys indent\n<|im_end|>\n") != std::string::npos
                    && wsPrompt.find("<|im_start|>user\n  user indent\n<|im_end|>\n") != std::string::npos
                    && wsPrompt.find("<|im_start|>assistant\n<think>trimmed thought</think>trimmed reply<|im_end|>\n") != std::string::npos
                    && wsPrompt.find("<|im_start|>tool\n    line1\n    line2\n\n<|im_end|>\n") != std::string::npos,
                "formatQwen4ChatPrompt preserves system/user/tool whitespace and trims assistant content/reasoning");
        }
    }

    // 3. Full HTTP non-streaming & streaming tool_calls + tool_choice validation.
    {
        const std::string tcReply = "<tool_call>\n<function=get_weather>\n<parameter=location>\nLondon\n</parameter>\n</function>\n</tool_call>";
        herald::runner::DeterministicModelRunner runner(4, tcReply);
        herald::server::InferenceServer server(runner);

        const std::string toolJson = R"([{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"location":{"type":"string"}},"required":["location"]}}}])";

        // Non-streaming tool call.
        const std::string nonStreamReq = R"({"model":"qwen3.5","messages":[{"role":"user","content":"weather"}],"tools":)"
            + toolJson + R"(,"tool_choice":"auto"})";
        const auto nsResp = server.handleRawRequest(makePostRequest(nonStreamReq));
        expect(nsResp.status == http::StatusCode::Ok, "non-streaming tool_calls returns 200 OK");
        const auto nsJson = json::parse(extractBody(nsResp.wireBytes));
        expect(nsJson.has_value(), "non-streaming tool_calls JSON valid");
        const auto& c0 = nsJson->find("choices")->asArray()[0];
        expect(c0.find("finish_reason")->asString() == "tool_calls"
                && c0.find("message")->find("content")->isNull()
                && c0.find("message")->find("tool_calls")->asArray().size() == 1
                && c0.find("message")->find("tool_calls")->asArray()[0].find("function")->find("name")->asString() == "get_weather",
            "non-streaming response carries null content, tool_calls, and finish_reason=tool_calls");

        // Streaming tool call with include_usage.
        const std::string streamReq = R"({"model":"qwen3.5","messages":[{"role":"user","content":"weather"}],"tools":)"
            + toolJson + R"(,"stream":true,"stream_options":{"include_usage":true}})";
        const auto sResp = server.handleRawRequest(makePostRequest(streamReq));
        expect(sResp.status == http::StatusCode::Ok && sResp.doneEmitted, "streaming tool_calls completes with [DONE]");
        const std::string sBody(extractBody(sResp.wireBytes));
        expect(sBody.find(R"("tool_calls":[)") != std::string::npos
                && sBody.find(R"("finish_reason":"tool_calls")") != std::string::npos
                && sBody.find(R"("usage":{)") != std::string::npos,
            "streaming tool_calls emits delta.tool_calls, finish_reason=tool_calls, and trailing usage");

        // tool_choice: "none" suppresses tool call parsing.
        const std::string noneReq = R"({"model":"qwen3.5","messages":[{"role":"user","content":"weather"}],"tools":)"
            + toolJson + R"(,"tool_choice":"none"})";
        const auto noneResp = server.handleRawRequest(makePostRequest(noneReq));
        expect(noneResp.status == http::StatusCode::Ok, "tool_choice=none returns 200 OK");
        const auto noneJson = json::parse(extractBody(noneResp.wireBytes));
        expect(noneJson.has_value()
                && noneJson->find("choices")->asArray()[0].find("finish_reason")->asString() == "stop"
                && noneJson->find("choices")->asArray()[0].find("message")->find("tool_calls") == nullptr,
            "tool_choice=none suppresses tool_calls");

        // Invalid tool_choice returns 400.
        expectApiError(
            server.handleRawRequest(makePostRequest(
                R"({"model":"qwen3.5","messages":[{"role":"user","content":"hi"}],"tool_choice":"required"})")),
            http::StatusCode::BadRequest,
            "tool_choice=required without tools returns 400");
        expectApiError(
            server.handleRawRequest(makePostRequest(
                R"({"model":"qwen3.5","messages":[{"role":"user","content":"hi"}],"tools":)" + toolJson
                + R"(,"tool_choice":{"type":"function","function":{"name":"missing_fn"}}})")),
            http::StatusCode::BadRequest,
            "tool_choice naming undeclared function returns 400");
    }
}

/// @brief Verifies bounded FIFO request admission queue (`REQ-014-01`).
/// @details Covers strict FIFO wakeup order, immediate `429` on queue overflow, timeout `429`,
///          and prompt wakeup of queued loopback HTTP requests during `TcpServer::requestStop()`.
/// @throws None (aborts via `expect` on failure).
/// @satisfies REQ-014-01
void testBoundedAdmissionQueue()
{
    // 1. Strict FIFO wakeup ordering.
    {
        herald::runner::AdmissionQueue queue(1, 4, 2000);
        expect(queue.acquire(), "main acquires initial slot");

        std::mutex orderMu;
        std::vector<int> order;
        std::atomic<int> started { 0 };

        std::thread w1([&] {
            started.store(1, std::memory_order_release);
            expect(queue.acquire(), "worker 1 acquires queued slot");
            {
                std::lock_guard<std::mutex> lock(orderMu);
                order.push_back(1);
            }
            queue.release();
        });
        while (started.load(std::memory_order_acquire) < 1)
            std::this_thread::yield();
        while (queue.stats().queued < 1)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));

        std::thread w2([&] {
            started.store(2, std::memory_order_release);
            expect(queue.acquire(), "worker 2 acquires queued slot");
            {
                std::lock_guard<std::mutex> lock(orderMu);
                order.push_back(2);
            }
            queue.release();
        });
        while (started.load(std::memory_order_acquire) < 2)
            std::this_thread::yield();
        while (queue.stats().queued < 2)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));

        queue.release();
        w1.join();
        w2.join();

        expect(order.size() == 2 && order[0] == 1 && order[1] == 2, "admission queue wakes waiters in strict FIFO order");
        const auto s = queue.stats();
        expect(s.admittedImmediate == 1 && s.admittedQueued == 2 && s.inFlight == 0 && s.queued == 0,
            "admission queue stats track immediate and queued grants");
    }

    // 2. Queue-full immediate 429 rejection.
    {
        herald::runner::AdmissionQueue queue(1, 1, 2000);
        expect(queue.acquire(), "acquire active slot for overflow test");
        std::thread waiter([&] {
            expect(queue.acquire(), "queued waiter eventually acquires slot");
            queue.release();
        });
        while (queue.stats().queued < 1)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));

        expect(!queue.acquire(), "third caller immediately rejected when queue is full");
        expect(queue.stats().rejectedQueueFull == 1, "rejectedQueueFull incremented");
        queue.release();
        waiter.join();
    }

    // 3. Queue timeout rejection (429).
    {
        herald::runner::DeterministicModelRunner runner(1, "ok", 2, 40);
        herald::server::InferenceServer server(runner);
        expect(runner.tryAcquireSlot(), "hold sole slot for timeout test");
        const auto resp = server.handleRawRequest(makePostRequest(
            R"({"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":2})"));
        expectApiError(resp, http::StatusCode::TooManyRequests, "queued request times out with 429");
        expect(runner.admissionStats().rejectedTimeout == 1, "rejectedTimeout incremented");
        runner.releaseSlot();
    }

    // 4. Graceful TcpServer::requestStop() wakes queued HTTP waiter promptly.
    {
        herald::runner::DeterministicModelRunner runner(1, "ok", 4, 30000);
        herald::server::InferenceServer server(runner);
        expect(runner.tryAcquireSlot(), "hold sole slot before loopback queued request");

        herald::server::TcpServerConfig cfg;
        cfg.host                 = "127.0.0.1";
        cfg.port                 = 0;
        cfg.maxConnections       = 4;
        cfg.readTimeoutMs        = 5000;
        cfg.maxKeepAliveRequests = 1;
        auto tcp                 = herald::server::TcpServer::bind(server, cfg);
        expect(tcp.has_value(), "bind TcpServer for shutdown-wakeup test");
        const std::uint16_t port = (*tcp)->boundPort();

        std::thread serverThread([&] { (*tcp)->serve(); });
        std::string clientResp;
        std::thread clientThread([&] {
            const int fd = connectLoopback(port);
            sendAllLoopback(fd, makePostRequest(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":2})"));
            clientResp = readAllLoopback(fd);
            ::close(fd);
        });

        while (runner.admissionStats().queued < 1)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));

        const auto stopStart = std::chrono::steady_clock::now();
        (*tcp)->requestStop();
        clientThread.join();
        serverThread.join();
        const auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - stopStart)
                                   .count();

        runner.releaseSlot();
        expect(elapsedMs < 1000, "TcpServer::requestStop wakes queued waiter well before timeout");
        expect(clientResp.starts_with("HTTP/1.1 429 Too Many Requests\r\n"),
            "shutdown-woken waiter receives HTTP 429");
        expect(runner.admissionStats().rejectedShutdown >= 1, "rejectedShutdown incremented");
    }
}

/// @brief Verifies `response_format` validation, prompt injection, and structured output responses (`REQ-015-01`).
/// @throws None (aborts via `expect` on assertion failure).
/// @satisfies REQ-015-02
void testStructuredOutputs()
{
    herald::runner::DeterministicModelRunner runner(4, "plain text reply");
    herald::server::InferenceServer server(runner);

    // 1. Reject invalid response_format shapes with 400 Bad Request.
    for (const std::string_view badBody : {
             R"({"model":"qwen3.5","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"missing","strict":true}}})",
             R"({"model":"qwen3.5","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"bad name"}}})",
             R"({"model":"qwen3.5","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"xml"}})",
             R"({"model":"qwen3.5","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema"}})",
             R"({"model":"qwen3.5","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":""}}})",
             R"({"model":"qwen3.5","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"bad","schema":{"type":"integer","minimum":10,"maximum":2}}}})",
             R"({"model":"qwen3.5","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"bad_ref","schema":{"$ref":"#/$defs/missing"}}}})" }) {
        const auto resp = server.handleRawRequest(makePostRequest(badBody));
        expect(resp.status == http::StatusCode::BadRequest, "invalid response_format returns 400");
    }

    // 2. Accept text, json_object, and json_schema (non-streaming and streaming).
    const auto textResp = server.handleRawRequest(makePostRequest(
        R"({"model":"qwen3.5","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"text"}})"));
    expect(textResp.status == http::StatusCode::Ok, "response_format=text returns 200 OK");

    const auto objResp = server.handleRawRequest(makePostRequest(
        R"({"model":"qwen3.5","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_object"}})"));
    expect(objResp.status == http::StatusCode::Ok, "response_format=json_object returns 200 OK");
    const auto objJson = json::parse(extractBody(objResp.wireBytes));
    expect(objJson.has_value(), "json_object envelope parses");
    const std::string objContent = objJson->find("choices")->asArray()[0].find("message")->find("content")->asString();
    const auto parsedObjContent  = json::parse(objContent);
    expect(parsedObjContent.has_value() && parsedObjContent->isObject(), "json_object content is valid JSON object");

    const std::string schemaStr = R"({"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false})";
    const auto schemaResp       = server.handleRawRequest(makePostRequest(
        R"({"model":"qwen3.5","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"status","schema":)"
        + schemaStr + R"(,"strict":true}}})"));
    expect(schemaResp.status == http::StatusCode::Ok, "response_format=json_schema returns 200 OK");
    const auto schemaEnv = json::parse(extractBody(schemaResp.wireBytes));
    expect(schemaEnv.has_value(), "json_schema envelope parses");
    const std::string schemaContent = schemaEnv->find("choices")->asArray()[0].find("message")->find("content")->asString();
    const auto parsedSchemaContent  = json::parse(schemaContent);
    const auto parsedSchemaDoc      = json::parse(schemaStr);
    expect(parsedSchemaContent.has_value() && parsedSchemaDoc.has_value(), "json_schema content and schema parse");
    expect(json::validate(*parsedSchemaContent, *parsedSchemaDoc).has_value(), "json_schema output validates against schema");

    // 3. Prompt formatter injects schema instruction when json_schema is requested without tools.
    herald::types::ChatCompletionRequest promptReq;
    promptReq.model = "qwen3.5";
    promptReq.messages.push_back(herald::types::ChatMessage { .role = herald::types::MessageRole::User, .content = "Return status" });
    promptReq.responseFormat.type       = herald::types::ResponseFormatType::JsonSchema;
    promptReq.responseFormat.schemaName = "status";
    promptReq.responseFormat.schemaJson = schemaStr;
    const auto formatted                = herald::types::formatQwen35ChatPrompt(promptReq, false);
    expect(formatted.fullPrompt.find("Respond ONLY with valid JSON conforming to the following JSON Schema:") != std::string::npos
            && formatted.fullPrompt.find(schemaStr) != std::string::npos,
        "formatQwen35ChatPrompt injects JSON schema instruction");
}

/// @brief Verifies implicit `<tool_call>` think exit, stray `</think>` suppression, and request `reasoning_content` (`REQ-016-06`).
/// @throws None (aborts via `expect` on assertion failure).
/// @satisfies REQ-016-06
void testToolCallReasoningBoundary()
{
    herald::types::ToolDefinition weatherDef;
    weatherDef.type          = "function";
    weatherDef.function.name = "get_weather";
    weatherDef.function.parameterTypes.emplace("city", "string");
    const std::vector<herald::types::ToolDefinition> weatherTools { weatherDef };

    // 1. Implicit XML <tool_call> exit across split tokens when </think> is omitted.
    {
        herald::types::StreamingThinkingParser think(true, true);
        herald::types::StreamingToolCallParser tool(weatherTools, "imp");
        std::string reasoning;
        std::string content;
        std::vector<herald::types::ToolCall> calls;
        auto drain = [&](const std::vector<herald::types::TokenEvent>& evs) {
            for (const auto& ev : evs) {
                if (ev.isReasoning) {
                    reasoning.append(ev.text);
                } else {
                    for (const auto& te : tool.feed(ev.text)) {
                        if (te.toolCall) {
                            calls.push_back(*te.toolCall);
                        } else {
                            content.append(te.text);
                        }
                    }
                }
            }
        };
        for (const std::string_view piece : {
                 "Step 1: inspect file.\n<tool",
                 "_call>\n<func",
                 "tion=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>" }) {
            drain(think.feed(piece));
        }
        drain(think.flush());
        for (const auto& te : tool.flush()) {
            if (te.toolCall) {
                calls.push_back(*te.toolCall);
            } else {
                content.append(te.text);
            }
        }
        expect(reasoning == "Step 1: inspect file.\n", "implicit <tool_call> stops reasoning cleanly");
        expect(calls.size() == 1 && calls[0].function.name == "get_weather", "implicit XML tool call recovered");
        expect(json::parse(calls[0].function.arguments)->find("city")->asString() == "Paris", "implicit tool arg city == Paris");
        expect(content.empty() && reasoning.find("<tool_call>") == std::string::npos, "no <tool_call> leaked into reasoning or content");
    }

    // 2. Immediate <tool_call> inside <think> plus trailing stray </think> absorbed.
    {
        herald::types::StreamingThinkingParser think(true, true);
        herald::types::StreamingToolCallParser tool(weatherTools, "imm");
        std::string reasoning;
        std::string content;
        std::vector<herald::types::ToolCall> calls;
        auto drain = [&](const std::vector<herald::types::TokenEvent>& evs) {
            for (const auto& ev : evs) {
                if (ev.isReasoning) {
                    reasoning.append(ev.text);
                } else {
                    for (const auto& te : tool.feed(ev.text)) {
                        if (te.toolCall) {
                            calls.push_back(*te.toolCall);
                        } else {
                            content.append(te.text);
                        }
                    }
                }
            }
        };
        drain(think.feed("<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>\n</th"));
        drain(think.feed("ink>\n"));
        drain(think.flush());
        for (const auto& te : tool.flush()) {
            if (te.toolCall) {
                calls.push_back(*te.toolCall);
            } else {
                content.append(te.text);
            }
        }
        expect(reasoning.empty(), "immediate <tool_call> emits empty reasoning");
        expect(calls.size() == 1, "immediate <tool_call> parsed");
        expect(content.find("</think>") == std::string::npos, "stray </think> after implicit tool call absorbed");
    }

    // 3. Literal "<tool_call>" prose inside <think> stays in reasoning.
    {
        herald::types::StreamingThinkingParser think(true, true);
        herald::types::StreamingToolCallParser tool(weatherTools, "prose");
        std::string reasoning;
        std::vector<herald::types::ToolCall> calls;
        auto drain = [&](const std::vector<herald::types::TokenEvent>& evs) {
            for (const auto& ev : evs) {
                if (ev.isReasoning) {
                    reasoning.append(ev.text);
                } else {
                    for (const auto& te : tool.feed(ev.text)) {
                        if (te.toolCall) {
                            calls.push_back(*te.toolCall);
                        }
                    }
                }
            }
        };
        drain(think.feed("The prompt mentions <tool_call> tags for tools.\n</think>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n</function>\n</tool_call>"));
        drain(think.flush());
        for (const auto& te : tool.flush()) {
            if (te.toolCall) {
                calls.push_back(*te.toolCall);
            }
        }
        expect(reasoning == "The prompt mentions <tool_call> tags for tools.\n", "prose <tool_call> stays in reasoning");
        expect(calls.size() == 1 && json::parse(calls[0].function.arguments)->find("city")->asString() == "Rome", "subsequent real tool call parsed");
    }

    // 4. Truncated "<tool_call>\n<func" at EOF inside unclosed <think> is suppressed, never leaked.
    {
        herald::types::StreamingThinkingParser think(true, true);
        herald::types::StreamingToolCallParser tool(weatherTools, "trunc_think");
        std::string reasoning;
        std::string content;
        std::size_t calls = 0;
        auto drain        = [&](const std::vector<herald::types::TokenEvent>& evs) {
            for (const auto& ev : evs) {
                if (ev.isReasoning) {
                    reasoning.append(ev.text);
                } else {
                    for (const auto& te : tool.feed(ev.text)) {
                        if (te.toolCall) {
                            ++calls;
                        } else {
                            content.append(te.text);
                        }
                    }
                }
            }
        };
        drain(think.feed("Checking.\n<tool_call>\n<func"));
        drain(think.flush());
        for (const auto& te : tool.flush()) {
            if (te.toolCall) {
                ++calls;
            } else {
                content.append(te.text);
            }
        }
        expect(calls == 0 && reasoning == "Checking.\n" && content.empty(), "truncated <tool_call> inside <think> never leaks");
    }

    // 5. End-to-end HTTP non-streaming & streaming with omitted </think> before <tool_call>.
    {
        const std::string reply = "<think>Need Paris weather.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
        herald::runner::DeterministicModelRunner runner(4, reply);
        herald::server::InferenceServer server(runner);

        const std::string toolsJson = R"([{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}])";
        const auto ns               = server.handleRawRequest(makePostRequest(
            R"({"model":"qwen3.8","messages":[{"role":"user","content":"weather?"}],"tools":)" + toolsJson + R"(,"tool_choice":"auto"})"));
        expect(ns.status == http::StatusCode::Ok, "implicit HTTP non-stream returns 200 OK");
        const auto nsJson = json::parse(extractBody(ns.wireBytes));
        const auto& c0    = nsJson->find("choices")->asArray()[0];
        const auto* msg   = c0.find("message");
        expect(c0.find("finish_reason")->asString() == "tool_calls", "implicit HTTP non-stream finish_reason=tool_calls");
        // DeterministicModelRunner splits on whitespace via std::istringstream, replacing '\n' with ' '.
        expect(msg->find("reasoning_content")->asString() == "Need Paris weather. ", "implicit HTTP non-stream reasoning clean");
        expect(msg->find("content")->isNull(), "implicit HTTP non-stream content is null");
        expect(msg->find("tool_calls")->asArray().size() == 1, "implicit HTTP non-stream tool_calls emitted");

        const auto st = server.handleRawRequest(makePostRequest(
            R"({"model":"qwen3.8","messages":[{"role":"user","content":"weather?"}],"tools":)" + toolsJson + R"(,"tool_choice":"auto","stream":true})"));
        expect(st.status == http::StatusCode::Ok && st.doneEmitted, "implicit HTTP stream returns 200 + [DONE]");
        std::string stReasoning;
        std::string stContent;
        bool sawToolCall = false;
        std::string finishReason;
        const std::string_view body = extractBody(st.wireBytes);
        std::size_t pos             = 0;
        while (pos < body.size()) {
            const std::size_t nl        = body.find('\n', pos);
            const std::string_view line = (nl == std::string::npos) ? body.substr(pos) : body.substr(pos, nl - pos);
            pos                         = (nl == std::string::npos) ? body.size() : nl + 1;
            if (line.starts_with("data: ") && line != "data: [DONE]") {
                const auto ev   = json::parse(line.substr(6));
                const auto* chs = ev->find("choices");
                if (chs == nullptr || chs->asArray().empty()) {
                    continue;
                }
                const auto& ch = chs->asArray()[0];
                if (const auto* fr = ch.find("finish_reason"); fr != nullptr && fr->isString()) {
                    finishReason = fr->asString();
                }
                if (const auto* d = ch.find("delta")) {
                    if (const auto* rc = d->find("reasoning_content")) {
                        stReasoning.append(rc->asString());
                    }
                    if (const auto* c = d->find("content")) {
                        stContent.append(c->asString());
                    }
                    if (const auto* tc = d->find("tool_calls"); tc != nullptr && !tc->asArray().empty()) {
                        sawToolCall = true;
                    }
                }
            }
        }
        expect(stReasoning == "Need Paris weather. ", "implicit HTTP stream reasoning clean");
        expect(sawToolCall && finishReason == "tool_calls" && stContent.find("<tool_call>") == std::string::npos,
            "implicit HTTP stream emits tool_calls without leaking XML");
    }

    // 6. RequestHandler parses incoming messages[].reasoning_content.
    {
        herald::protocol::RequestHandler handler;
        const auto parsed = handler.parseJson(
            R"({"model":"qwen3.8","messages":[{"role":"user","content":"weather?"},{"role":"assistant","content":"hi","reasoning_content":"greeting"}]})");
        expect(parsed.has_value(), "reasoning_content request JSON valid");
        const auto req = handler.validateParams(*parsed);
        expect(req.has_value()
                && req->messages[1].reasoningContent.has_value()
                && *req->messages[1].reasoningContent == "greeting",
            "RequestHandler preserves incoming messages[].reasoning_content");
    }

    // 7. formatQwen38ChatPrompt matches Qwen3.8's embedded Jinja template (REQ-019-42).
    {
        herald::types::ChatCompletionRequest q38;
        q38.model = "qwen3.8";
        q38.tools.push_back(herald::types::ToolDefinition {
            .type     = "function",
            .function = herald::types::ToolFunctionSpec { .name = "get_weather", .parameterTypes = { } },
            .rawJson  = R"({"type":"function","function":{"name":"get_weather"}})" });
        q38.messages.push_back(herald::types::ChatMessage { .role = herald::types::MessageRole::System, .content = "Sys 1." });
        q38.messages.push_back(herald::types::ChatMessage { .role = herald::types::MessageRole::System, .content = "Sys 2." });
        q38.messages.push_back(herald::types::ChatMessage { .role = herald::types::MessageRole::User, .content = "Weather?" });
        herald::types::ChatMessage asst;
        asst.role             = herald::types::MessageRole::Assistant;
        asst.reasoningContent = "checking";
        asst.content          = "";
        asst.toolCalls.push_back(herald::types::ToolCall {
            .id       = "c0",
            .type     = "function",
            .function = herald::types::ToolCallFunction { .name = "get_weather", .arguments = R"({"city":"Paris"})" } });
        q38.messages.push_back(std::move(asst));
        q38.messages.push_back(herald::types::ChatMessage { .role = herald::types::MessageRole::Tool, .content = "18C", .toolCallId = "c0" });

        const auto pDefault = herald::types::formatQwen38ChatPrompt(q38, true);
        expect(pDefault.startsInThinking
                && pDefault.fullPrompt.find("<|im_start|>system\nReasoning effort is set to xhigh.") != std::string::npos
                && pDefault.fullPrompt.find("Sys 1.\nSys 2.<|im_end|>\n") != std::string::npos
                && pDefault.fullPrompt.find("<|im_start|>assistant\n<think>\nchecking\n</think>\n\n<tool_call>") != std::string::npos
                && pDefault.fullPrompt.find("<|im_start|>user\n<tool_response>\n18C\n</tool_response><|im_end|>\n") != std::string::npos
                && pDefault.fullPrompt.ends_with("<|im_start|>assistant\n<think>\n"),
            "formatQwen38ChatPrompt matches Qwen3.8 default xhigh + <tool_response> + merged system");
        q38.reasoningEffort = "high";
        expect(herald::types::formatQwen38ChatPrompt(q38, false).fullPrompt.find("Reasoning effort is set to xhigh.") != std::string::npos,
            "formatQwen38ChatPrompt maps high to xhigh");
        q38.reasoningEffort = "low";
        expect(herald::types::formatQwen38ChatPrompt(q38, true).fullPrompt.find("Keep your thinking brief") != std::string::npos,
            "formatQwen38ChatPrompt emits low reasoning instruction");
        q38.reasoningEffort = "medium";
        const auto pMed     = herald::types::formatQwen38ChatPrompt(q38, true);
        expect(pMed.startsInThinking && pMed.fullPrompt.find("Reasoning effort is set to") == std::string::npos,
            "formatQwen38ChatPrompt omits effort sentence for medium");
        q38.reasoningEffort = "off";
        const auto pOff     = herald::types::formatQwen38ChatPrompt(q38, true);
        expect(!pOff.startsInThinking && pOff.fullPrompt.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"),
            "formatQwen38ChatPrompt closes think block when reasoning_effort=off");
    }
}

/// @brief Verifies `StreamingThinkingParser`, `reasoning_content` serialization, and combined tool/multi-turn behavior (`REQ-016-01`).
/// @throws None (aborts via `expect` on assertion failure).
/// @satisfies REQ-016-01
void testReasoningContentExtraction()
{
    // 1. startInThinking=true with split </think> across token chunks.
    {
        herald::types::StreamingThinkingParser parser(true);
        std::string reasoning;
        std::string content;
        for (const std::string_view piece : { "Step 1: ", "think</th", "ink>\n\n", "Final answer" }) {
            for (const auto& ev : parser.feed(piece)) {
                if (ev.isReasoning)
                    reasoning.append(ev.text);
                else
                    content.append(ev.text);
            }
        }
        for (const auto& ev : parser.flush()) {
            if (ev.isReasoning)
                reasoning.append(ev.text);
            else
                content.append(ev.text);
        }
        expect(parser.thinkingEnded(), "thinkingEnded() true after </think>");
        expect(reasoning == "Step 1: think", "split </think> extracted exact reasoning");
        expect(content == "Final answer", "post-</think> content stripped leading newlines");
    }

    // 2. startInThinking=false plain passthrough and truncated flush.
    {
        herald::types::StreamingThinkingParser plain(false);
        std::string out;
        for (const std::string_view piece : { "<not", "_think> hello" }) {
            for (const auto& ev : plain.feed(piece)) {
                expect(!ev.isReasoning, "plain text is not marked reasoning");
                out.append(ev.text);
            }
        }
        expect(out == "<not_think> hello", "non-thinking prefix passed through intact");

        herald::types::StreamingThinkingParser trunc(true);
        std::string r;
        for (const auto& ev : trunc.feed("partial</th"))
            r.append(ev.text);
        for (const auto& ev : trunc.flush()) {
            expect(ev.isReasoning, "truncated reasoning flush retains isReasoning=true");
            r.append(ev.text);
        }
        expect(r == "partial</th", "truncated reasoning preserved on flush");
    }

    // 3. HTTP non-streaming and streaming <think>...</think> extraction.
    {
        herald::runner::DeterministicModelRunner runner(4, "<think>plan</think>\n\nanswer");
        herald::server::InferenceServer server(runner);

        const auto ns = server.handleRawRequest(makePostRequest(
            R"({"model":"qwen3.5","messages":[{"role":"user","content":"hi"}]})"));
        expect(ns.status == http::StatusCode::Ok, "non-streaming reasoning returns 200 OK");
        const auto nsJson = json::parse(extractBody(ns.wireBytes));
        expect(nsJson.has_value(), "non-streaming reasoning JSON valid");
        const auto* msg = nsJson->find("choices")->asArray()[0].find("message");
        expect(msg->find("reasoning_content")->asString() == "plan", "non-streaming reasoning_content extracted");
        expect(msg->find("content")->asString() == " answer", "non-streaming content clean");

        const auto st = server.handleRawRequest(makePostRequest(
            R"({"model":"qwen3.5","messages":[{"role":"user","content":"hi"}],"stream":true})"));
        expect(st.status == http::StatusCode::Ok && st.doneEmitted, "streaming reasoning returns 200 + [DONE]");
        std::string stReasoning;
        std::string stContent;
        const std::string_view body = extractBody(st.wireBytes);
        std::size_t pos             = 0;
        while (pos < body.size()) {
            const std::size_t nl        = body.find('\n', pos);
            const std::string_view line = (nl == std::string::npos) ? std::string_view(body).substr(pos) : std::string_view(body).substr(pos, nl - pos);
            pos                         = (nl == std::string::npos) ? body.size() : nl + 1;
            if (line.starts_with("data: ") && line != "data: [DONE]") {
                const auto ev = json::parse(line.substr(6));
                expect(ev.has_value(), "reasoning SSE chunk valid JSON");
                const auto& ch = ev->find("choices")->asArray();
                if (!ch.empty()) {
                    const auto* d = ch[0].find("delta");
                    if (const auto* rc = d->find("reasoning_content"))
                        stReasoning.append(rc->asString());
                    if (const auto* c = d->find("content"))
                        stContent.append(c->asString());
                }
            }
        }
        expect(stReasoning == "plan", "streaming reasoning_content extracted");
        expect(stContent == " answer", "streaming content clean");
    }

    // 4. Combined thinking + tool calling and multi-turn assistant reasoning_content replay.
    {
        const std::string combined = "<think>need tool</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
        herald::runner::DeterministicModelRunner runner(4, combined);
        herald::server::InferenceServer server(runner);

        const auto resp = server.handleRawRequest(makePostRequest(
            R"({"model":"qwen3.5","messages":[{"role":"user","content":"weather?"},{"role":"assistant","content":"hi","reasoning_content":"greeting"},{"role":"user","content":"Paris"}],"tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}],"tool_choice":"auto"})"));
        expect(resp.status == http::StatusCode::Ok, "thinking + tool_calls + replay returns 200 OK");
        const auto json = json::parse(extractBody(resp.wireBytes));
        expect(json.has_value(), "thinking + tool_calls JSON valid");
        const auto& c0 = json->find("choices")->asArray()[0];
        expect(c0.find("finish_reason")->asString() == "tool_calls", "finish_reason is tool_calls");
        const auto* msg = c0.find("message");
        expect(msg->find("reasoning_content")->asString() == "need tool", "tool call reasoning_content preserved");
        expect(msg->find("content")->isNull(), "tool call content stays null when only reasoning preceded tool");
        expect(msg->find("tool_calls")->asArray().size() == 1, "tool_calls parsed after </think>");
    }

    testToolCallReasoningBoundary();
}

/// @brief Verifies CORS `OPTIONS` preflight, `Access-Control-Allow-*` headers, chunked requests, and HTTP/1.1 keep-alive (`REQ-017-01`).
/// @throws None (aborts via `expect` on assertion failure).
/// @satisfies REQ-017-01
void testHttpTransportErgonomics()
{
    // 1. CORS disabled: OPTIONS returns 405 and no Access-Control-Allow-Origin.
    {
        herald::runner::DeterministicModelRunner runner(2, "hi");
        herald::server::InferenceServer server(runner);
        const auto optResp = server.handleRawRequest(
            "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n");
        expect(optResp.status == http::StatusCode::MethodNotAllowed, "OPTIONS returns 405 when CORS disabled");
        expect(optResp.wireBytes.find("Access-Control-Allow-Origin:") == std::string::npos,
            "no CORS header when CORS disabled");
    }

    // 2. CORS enabled: unauthenticated OPTIONS 204, CORS headers on health/200/401/SSE.
    {
        herald::runner::DeterministicModelRunner runner(2, "hello");
        herald::server::ServerConfig scfg;
        scfg.bearerToken = "secret";
        scfg.corsOrigin  = "https://ui.example.com";
        herald::server::InferenceServer server(runner, scfg);

        const auto optResp = server.handleRawRequest(
            "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n");
        expect(optResp.status == http::StatusCode::NoContent
                && optResp.wireBytes.starts_with("HTTP/1.1 204 No Content\r\n")
                && optResp.wireBytes.find("Access-Control-Allow-Origin: https://ui.example.com\r\n") != std::string::npos
                && optResp.wireBytes.find("Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n") != std::string::npos
                && optResp.wireBytes.find("Access-Control-Allow-Headers: Authorization, Content-Type\r\n") != std::string::npos
                && optResp.wireBytes.find("Access-Control-Max-Age: 86400\r\n") != std::string::npos,
            "OPTIONS preflight returns 204 with all CORS headers");

        const auto unauth = server.handleRawRequest(makePostRequest(
            R"({"model":"m","messages":[{"role":"user","content":"hi"}]})"));
        expect(unauth.status == http::StatusCode::Unauthorized
                && unauth.wireBytes.find("Access-Control-Allow-Origin: https://ui.example.com\r\n") != std::string::npos,
            "401 error response includes CORS header");

        const auto sse = server.handleRawRequest(makePostRequest(
            R"({"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true})",
            "Bearer secret"));
        expect(sse.status == http::StatusCode::Ok
                && sse.doneEmitted
                && sse.wireBytes.find("Access-Control-Allow-Origin: https://ui.example.com\r\n") != std::string::npos,
            "SSE stream headers include CORS header");
    }

    // 3. Single persistent HTTP/1.1 TCP socket: OPTIONS -> GET /health -> chunked POST -> Connection: close.
    {
        herald::runner::DeterministicModelRunner runner(2, "chunked ok");
        herald::server::ServerConfig scfg;
        scfg.corsOrigin = "*";
        herald::server::InferenceServer server(runner, scfg);

        herald::server::TcpServerConfig cfg;
        cfg.host                 = "127.0.0.1";
        cfg.port                 = 0;
        cfg.maxConnections       = 2;
        cfg.readTimeoutMs        = 2000;
        cfg.keepAliveTimeoutMs   = 2000;
        cfg.maxKeepAliveRequests = 8;

        auto bound = herald::server::TcpServer::bind(server, cfg);
        expect(bound.has_value(), "bind TcpServer for keep-alive + chunked test");
        herald::server::TcpServer* tcp = bound->get();
        const std::uint16_t port       = tcp->boundPort();
        std::thread serverThread([tcp]() { tcp->serve(); });

        const int fd             = connectLoopback(port);
        auto readOneHttpResponse = [fd]() -> std::string {
            std::string buf;
            char tmp[4096];
            for (;;) {
                const std::size_t hdrEnd = buf.find("\r\n\r\n");
                if (hdrEnd != std::string::npos) {
                    const std::string_view hdr(buf.data(), hdrEnd + 4);
                    if (hdr.starts_with("HTTP/1.1 204 "))
                        return buf;
                    const std::size_t clPos = hdr.find("Content-Length: ");
                    if (clPos != std::string_view::npos) {
                        const std::size_t lineEnd = hdr.find("\r\n", clPos);
                        const std::size_t bodyLen = static_cast<std::size_t>(
                            std::stoull(std::string(hdr.substr(clPos + 16, lineEnd - (clPos + 16)))));
                        if (buf.size() >= hdrEnd + 4 + bodyLen)
                            return buf;
                    }
                }
                const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                expect(n > 0, "keep-alive socket remained open for response");
                buf.append(tmp, static_cast<std::size_t>(n));
            }
        };

        // Request 1: OPTIONS preflight (keep-alive).
        sendAllLoopback(fd, "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n");
        const std::string r1 = readOneHttpResponse();
        expect(r1.starts_with("HTTP/1.1 204 No Content\r\n")
                && r1.find("Connection: keep-alive\r\n") != std::string::npos,
            "keep-alive request 1: OPTIONS 204");

        // Request 2: GET /health (keep-alive).
        sendAllLoopback(fd, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        const std::string r2 = readOneHttpResponse();
        expect(r2.starts_with("HTTP/1.1 200 OK\r\n")
                && r2.find("Connection: keep-alive\r\n") != std::string::npos
                && r2.find("Access-Control-Allow-Origin: *\r\n") != std::string::npos,
            "keep-alive request 2: GET /health 200");

        // Request 3: chunked POST with Connection: close.
        const std::string jsonBody = R"({"model":"qwen3.5","messages":[{"role":"user","content":"hi"}]})";
        const std::size_t mid      = jsonBody.size() / 2;
        std::ostringstream hex1;
        hex1 << std::hex << mid;
        std::ostringstream hex2;
        hex2 << std::hex << (jsonBody.size() - mid);
        const std::string chunkedReq = "POST /v1/chat/completions HTTP/1.1\r\n"
                                       "Host: localhost\r\n"
                                       "Content-Type: application/json\r\n"
                                       "Transfer-Encoding: chunked\r\n"
                                       "Connection: close\r\n\r\n"
            + hex1.str() + "\r\n" + jsonBody.substr(0, mid) + "\r\n"
            + hex2.str() + "\r\n" + jsonBody.substr(mid) + "\r\n"
            + "0\r\n\r\n";
        sendAllLoopback(fd, chunkedReq);
        const std::string r3 = readOneHttpResponse();
        expect(r3.starts_with("HTTP/1.1 200 OK\r\n")
                && r3.find("Connection: close\r\n") != std::string::npos
                && r3.find("chunked ok") != std::string::npos,
            "keep-alive request 3: chunked POST 200 + Connection: close");

        ::close(fd);
        tcp->requestStop();
        serverThread.join();
    }
}

/// @brief Test `ModelRunner` returning scripted `TokenUsage` timings and optional streaming delay (`REQ-018-01`).
/// @satisfies REQ-018-02
class TimedTelemetryTestRunner final : public herald::runner::ModelRunner {
public:
    /// @brief Constructs a `TimedTelemetryTestRunner` with fixed `usage` and optional pre-token delay.
    /// @param[in] usage Scripted `TokenUsage` returned by `generate` and `generateStreaming`.
    /// @param[in] firstTokenDelayMs Delay in milliseconds before invoking `onToken` (simulates `<tool_call>` buffering).
    /// @throws None (noexcept).
    TimedTelemetryTestRunner(herald::types::TokenUsage usage, std::uint64_t firstTokenDelayMs = 0) noexcept
        : m_usage(usage)
        , m_firstTokenDelayMs(firstTokenDelayMs)
    {
    }

    /// @copydoc herald::runner::ModelRunner::tryAcquireSlot
    [[nodiscard]] bool tryAcquireSlot() noexcept override { return true; }

    /// @copydoc herald::runner::ModelRunner::releaseSlot
    void releaseSlot() noexcept override { }

    /// @copydoc herald::runner::ModelRunner::generate
    [[nodiscard]] std::expected<GenerationOutput, herald::types::APIError> generate(
        const herald::types::ChatCompletionRequest& request) override
    {
        (void)request;
        GenerationOutput out;
        out.events.push_back(herald::types::TokenEvent { .text = "ok", .isFinal = false });
        out.events.push_back(herald::types::TokenEvent { .text = "", .isFinal = true, .finishReason = herald::types::FinishReason::Stop });
        out.usage = m_usage;
        return out;
    }

    /// @copydoc herald::runner::ModelRunner::generateStreaming
    [[nodiscard]] std::expected<herald::types::TokenUsage, herald::types::APIError> generateStreaming(
        const herald::types::ChatCompletionRequest& request,
        const TokenCallback& onToken) override
    {
        (void)request;
        if (m_firstTokenDelayMs > 0)
            std::this_thread::sleep_for(std::chrono::milliseconds(m_firstTokenDelayMs));
        if (onToken) {
            (void)onToken(herald::types::TokenEvent { .text = "ok", .isFinal = false });
            (void)onToken(herald::types::TokenEvent { .text = "", .isFinal = true, .finishReason = herald::types::FinishReason::Stop });
        }
        return m_usage;
    }

private:
    herald::types::TokenUsage m_usage; ///< Scripted token counts and phase timings.
    std::uint64_t m_firstTokenDelayMs { 0 }; ///< Simulated buffering delay before first event.
};

/// @brief Verifies unauthenticated `GET /metrics` Prometheus exposition and structured JSON access logging (`REQ-018-01`).
/// @throws None (aborts via `expect` on assertion failure).
/// @satisfies REQ-018-03
void testOperationalTelemetry()
{
    std::vector<std::string> logs;
    herald::runner::DeterministicModelRunner runner(2, "hello world");
    herald::server::ServerConfig cfg;
    cfg.bearerToken   = "secret";
    cfg.accessLogSink = [&logs](std::string_view line) { logs.emplace_back(line); };
    herald::server::InferenceServer server(runner, cfg);

    // 1. POST /metrics returns 405 Method Not Allowed.
    const auto badVerb = server.handleRawRequest("POST /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
    expect(badVerb.status == http::StatusCode::MethodNotAllowed, "POST /metrics returns 405");

    // 2. Execute unauth 401, health 200, non-streaming 200, and streaming 200.
    const auto unauth = server.handleRawRequest(makePostRequest(
        R"({"model":"m","messages":[{"role":"user","content":"hi"}]})"));
    expect(unauth.status == http::StatusCode::Unauthorized, "unauth chat returns 401");

    const auto health = server.handleRawRequest("GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    expect(health.status == http::StatusCode::Ok, "GET /health returns 200");

    const auto ns = server.handleRawRequest(makePostRequest(
        R"({"model":"m","messages":[{"role":"user","content":"one two"}]})",
        "Bearer secret"));
    expect(ns.status == http::StatusCode::Ok, "non-streaming completion returns 200");

    const auto st = server.handleRawRequest(makePostRequest(
        R"({"model":"m","messages":[{"role":"user","content":"three"}],"stream":true})",
        "Bearer secret"));
    expect(st.status == http::StatusCode::Ok && st.doneEmitted, "streaming completion returns 200 + [DONE]");

    // 2b. Verify structured 400 diagnostic log captures stage, schema detail, body size, and keys.
    const auto badSchema = server.handleRawRequest(makePostRequest(
        R"({"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}],"stream_options":{"include_usage":true}})",
        "Bearer secret"));
    expect(badSchema.status == http::StatusCode::BadRequest, "non-string content returns 400");

    // 3. Scrape unauthenticated GET /metrics and verify exact Prometheus exposition and counters.
    const auto metricsResp = server.handleRawRequest("GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
    expect(metricsResp.status == http::StatusCode::Ok, "GET /metrics succeeds unauthenticated");
    expect(metricsResp.wireBytes.find("Content-Type: text/plain; version=0.0.4; charset=utf-8\r\n") != std::string::npos,
        "GET /metrics advertises Prometheus 0.0.4 content type");
    const std::string_view mBody = extractBody(metricsResp.wireBytes);
    expect(mBody.find("# HELP herald_up ") != std::string_view::npos
            && mBody.find("# TYPE herald_up gauge\nherald_up 1\n") != std::string_view::npos
            && mBody.find("herald_http_requests_in_flight 1\n") != std::string_view::npos
            && mBody.find("herald_http_requests_total{status=\"200\"} 3\n") != std::string_view::npos
            && mBody.find("herald_http_requests_total{status=\"400\"} 1\n") != std::string_view::npos
            && mBody.find("herald_http_requests_total{status=\"401\"} 1\n") != std::string_view::npos
            && mBody.find("herald_http_requests_total{status=\"405\"} 1\n") != std::string_view::npos
            && mBody.find("herald_prompt_tokens_total 3\n") != std::string_view::npos
            && mBody.find("herald_completion_tokens_total 4\n") != std::string_view::npos
            && mBody.find("herald_admission_admitted_total{path=\"immediate\"} 2\n") != std::string_view::npos,
        "Prometheus counters match exact request/token/admission totals");

    // 4. Verify structured compact JSON access log records.
    expect(logs.size() == 7, "one access log record emitted per request");
    for (const auto& line : logs) {
        expect(line.find('\n') == std::string::npos, "access log is single-line compact JSON");
        const auto parsed = json::parse(line);
        expect(parsed.has_value() && parsed->isObject(), "access log parses as RFC 8259 JSON object");
        expect(parsed->find("method") && parsed->find("path") && parsed->find("status")
                && parsed->find("duration_ms") && parsed->find("ttft_ms")
                && parsed->find("prefill_ms") && parsed->find("decode_ms")
                && parsed->find("prefill_tokens_per_sec")
                && parsed->find("decode_tokens_per_sec") && parsed->find("tokens_per_sec"),
            "access log contains required telemetry fields");
    }
    const auto nsLog = json::parse(logs[3]);
    expect(nsLog.has_value()
            && nsLog->find("method")->asString() == "POST"
            && nsLog->find("path")->asString() == "/v1/chat/completions"
            && static_cast<int>(nsLog->find("status")->asNumber()) == 200
            && static_cast<int>(nsLog->find("prompt_tokens")->asNumber()) == 2
            && static_cast<int>(nsLog->find("completion_tokens")->asNumber()) == 2,
        "access log matches non-streaming completion telemetry");
    const auto badLog = json::parse(logs[5]);
    expect(badLog.has_value()
            && static_cast<int>(badLog->find("status")->asNumber()) == 400
            && badLog->find("error_stage")->asString() == "ValidateSchema"
            && badLog->find("error_code")->asString() == "invalid_schema"
            && badLog->find("error_message")->asString().find("got 'array'") != std::string::npos
            && badLog->find("body_bytes")->asNumber() > 0.0
            && badLog->find("request_keys") && badLog->find("request_keys")->isArray(),
        "400 access log includes stage, code, schema detail, body size, and request keys");

    // 5. Verify split prefill/decode throughput excludes cached tokens and parser buffering (REQ-018-01).
    auto near = [](double actual, double expected) noexcept {
        return std::abs(actual - expected) < 1e-4;
    };

    auto runTimedCase = [&](herald::types::TokenUsage usage, bool stream, std::uint64_t delayMs) -> json::Value {
        std::vector<std::string> caseLogs;
        TimedTelemetryTestRunner timedRunner(usage, delayMs);
        herald::server::ServerConfig caseCfg;
        caseCfg.accessLogSink = [&caseLogs](std::string_view line) { caseLogs.emplace_back(line); };
        herald::server::InferenceServer caseServer(timedRunner, caseCfg);
        const std::string body = stream
            ? R"({"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true})"
            : R"({"model":"m","messages":[{"role":"user","content":"hi"}],"stream":false})";
        const auto resp        = caseServer.handleRawRequest(makePostRequest(body));
        expect(resp.status == http::StatusCode::Ok, "timed telemetry request returns 200");
        if (!stream) {
            const auto wireJson = json::parse(extractBody(resp.wireBytes));
            expect(wireJson.has_value() && !wireJson->find("usage")->find("prefill_us")
                    && !wireJson->find("usage")->find("decode_us"),
                "internal prefillUs/decodeUs fields never leak onto OpenAI JSON wire");
        }
        expect(caseLogs.size() == 1, "timed telemetry emits one access log");
        const auto parsed = json::parse(caseLogs[0]);
        expect(parsed.has_value() && parsed->isObject(), "timed telemetry log parses as JSON");
        return *parsed;
    };

    // 5a. Prefix-cache hit exclusion (streaming): 1000 uncached / 5s = 200 tok/s, 80 decode / 4s = 20 tok/s.
    {
        const auto log = runTimedCase(
            herald::types::TokenUsage {
                .promptTokens     = 10000,
                .completionTokens = 81,
                .totalTokens      = 10081,
                .cachedTokens     = 9000,
                .prefillUs        = 5000000ULL,
                .decodeUs         = 4000000ULL },
            true,
            0);
        expect(near(log.find("prefill_ms")->asNumber(), 5000.0)
                && near(log.find("decode_ms")->asNumber(), 4000.0)
                && near(log.find("prefill_tokens_per_sec")->asNumber(), 200.0)
                && near(log.find("decode_tokens_per_sec")->asNumber(), 20.0)
                && near(log.find("tokens_per_sec")->asNumber(), 20.0),
            "streaming prefill TPS excludes cached_tokens and uses runner phase timings");
    }

    // 5b. Buffered <tool_call> immunity (streaming): 30ms delay before first event must not inflate decode TPS.
    {
        const auto log = runTimedCase(
            herald::types::TokenUsage {
                .promptTokens     = 18105,
                .completionTokens = 143,
                .totalTokens      = 18248,
                .cachedTokens     = 17712,
                .prefillUs        = 2000000ULL,
                .decodeUs         = 6000000ULL },
            true,
            30);
        expect(near(log.find("prefill_tokens_per_sec")->asNumber(), 393.0 / 2.0)
                && near(log.find("decode_tokens_per_sec")->asNumber(), 142.0 / 6.0)
                && near(log.find("tokens_per_sec")->asNumber(), 142.0 / 6.0),
            "streaming decode TPS is immune to tool_call buffering before first onToken event");
    }

    // 5c. Non-streaming split throughput using runner timings.
    {
        const auto log = runTimedCase(
            herald::types::TokenUsage {
                .promptTokens     = 10000,
                .completionTokens = 81,
                .totalTokens      = 10081,
                .cachedTokens     = 9000,
                .prefillUs        = 5000000ULL,
                .decodeUs         = 4000000ULL },
            false,
            0);
        expect(near(log.find("prefill_ms")->asNumber(), 5000.0)
                && near(log.find("decode_ms")->asNumber(), 4000.0)
                && near(log.find("prefill_tokens_per_sec")->asNumber(), 200.0)
                && near(log.find("decode_tokens_per_sec")->asNumber(), 20.0),
            "non-streaming access log reports accurate split prefill/decode TPS");
    }

    // 5d. Zero decode steps (max_tokens == 1, decodeUs == 0).
    {
        const auto log = runTimedCase(
            herald::types::TokenUsage {
                .promptTokens     = 100,
                .completionTokens = 1,
                .totalTokens      = 101,
                .cachedTokens     = 0,
                .prefillUs        = 500000ULL,
                .decodeUs         = 0ULL },
            true,
            0);
        expect(near(log.find("decode_ms")->asNumber(), 0.0)
                && near(log.find("decode_tokens_per_sec")->asNumber(), 0.0),
            "zero decodeUs reports 0.0 decode_tokens_per_sec");
    }

    // 5e. Full prefix cache hit (cached == prompt).
    {
        const auto log = runTimedCase(
            herald::types::TokenUsage {
                .promptTokens     = 500,
                .completionTokens = 11,
                .totalTokens      = 511,
                .cachedTokens     = 500,
                .prefillUs        = 100000ULL,
                .decodeUs         = 500000ULL },
            true,
            0);
        expect(near(log.find("prefill_tokens_per_sec")->asNumber(), 0.0)
                && near(log.find("decode_tokens_per_sec")->asNumber(), 20.0),
            "full cache hit reports 0.0 prefill_tokens_per_sec");
    }

    // 5f. Fallback path without runner phase timings still excludes cachedTokens from prefill TPS.
    {
        const auto log = runTimedCase(
            herald::types::TokenUsage {
                .promptTokens     = 500,
                .completionTokens = 10,
                .totalTokens      = 510,
                .cachedTokens     = 500 },
            true,
            0);
        expect(log.find("prefill_ms")->isNull()
                && log.find("decode_ms")->isNull()
                && near(log.find("prefill_tokens_per_sec")->asNumber(), 0.0),
            "fallback prefill TPS without runner timings excludes cachedTokens");
    }
}

/// @brief Builds a minimal valid synthetic `qwen4exp` GGUF v3 image for unit testing (`REQ-019-01`).
/// @details Uses 2 trunk layers (layer 0 recurrent Gated DeltaNet, layer 1 full GQA attention),
///          `hcCount = 2`, `hcLowRank = 4`, and Sparse MoE (`2` experts, top-`1`, plus shared expert).
/// @return Complete GGUF v3 binary image.
/// @throws std::bad_alloc if buffer allocation fails.
/// @brief Options for constructing synthetic `qwen4exp` GGUF v3 unit test fixtures (`REQ-019-01`, `REQ-019-06`).
/// @satisfies REQ-019-01
struct SyntheticQwen4Opts {
    bool strictTokens { false }; ///< Supply structured response tokens (REQ-015-02).
    std::uint32_t qHeads { 2 }; ///< Query head count for full-attention layers.
    std::uint32_t kvHeads { 1 }; ///< Key/value head count for full-attention layers.
    std::uint32_t ssmRank { 2 }; ///< DeltaNet recurrent time-step rank.
    bool withMtp { false }; ///< Include synthetic multi-token prediction (`blk.2`) layer.
    bool withQsa { false }; ///< Include synthetic QSA sparse attention indexer tensors.
    bool bf16Projections { false }; ///< Encode 2D projection tensors as BF16 to match GSQ-RCO models.
    bool unfusedProjections { false }; ///< Emit split `hc_*_down`/`hc_*_inject`, `attn_qkv`/`attn_gate`, and `ssm_beta`/`ssm_alpha`.
    std::uint32_t expFf { 8 }; ///< Expert intermediate dimension (e.g. `128` for `Q2_0` TP=2 alignment).
    gguf::TensorType downExpsType { gguf::TensorType::F32 }; ///< Optional small-block type (`Q2_0` or `IQ4_NL`) for `ffn_down_exps.weight`.
    std::string chatTemplate { }; ///< Optional `tokenizer.chat_template` metadata string (`REQ-019-42`).
    std::string tokenizerPre { }; ///< Optional `tokenizer.ggml.pre` metadata string (`REQ-019-42`).
    bool qwen38NewlineTokens { false }; ///< Emit `<think>`, `</think>`, `\n`, and merged `\n\n` BPE rule (`REQ-019-43`).
};

/// @brief Builds a minimal valid synthetic `qwen4exp` GGUF v3 image for unit testing (`REQ-019-01`, `REQ-019-06`).
/// @details Uses 2 trunk layers (layer 0 recurrent Gated DeltaNet, layer 1 full GQA attention),
///          `hcCount = 2`, `hcLowRank = 4`, and Sparse MoE (`2` experts, top-`1`, plus shared expert).
/// @param[in] opts Fixture geometry and optional BF16 projection encoding.
/// @return Complete GGUF v3 binary image.
/// @throws std::bad_alloc if buffer allocation fails.
/// @satisfies REQ-019-01
std::vector<std::byte> buildSyntheticQwen4ExpGguf(const SyntheticQwen4Opts& opts)
{
    const std::uint32_t qHeads          = opts.qHeads;
    const std::uint32_t kvHeads         = opts.kvHeads;
    const std::uint32_t ssmRank         = opts.ssmRank;
    const bool withMtp                  = opts.withMtp;
    const bool withQsa                  = opts.withQsa;
    constexpr std::uint32_t layers      = 2;
    constexpr std::uint32_t hidden      = 8;
    constexpr std::uint32_t hc          = 2;
    constexpr std::uint32_t hcDim       = hc * hidden; // 16
    constexpr std::uint32_t hcLo        = 4;
    constexpr std::uint32_t headDim     = 4;
    constexpr std::uint32_t ropeDim     = 4;
    constexpr std::uint32_t ssmConv     = 4;
    constexpr std::uint32_t ssmState    = 4;
    constexpr std::uint32_t ssmGroups   = 2;
    const std::uint32_t ssmInner        = ssmRank * ssmState;
    constexpr std::uint32_t keyDim      = ssmGroups * ssmState;
    const std::uint32_t valDim          = ssmRank * ssmState;
    const std::uint32_t convDim         = 2 * keyDim + valDim;
    constexpr std::uint32_t experts     = 2;
    constexpr std::uint32_t expertsUsed = 1;
    const std::uint32_t expFf           = opts.expFf;
    constexpr std::uint32_t vocab       = 8;

    struct TensorSpec {
        std::string name;
        std::vector<std::uint64_t> dims;
        gguf::TensorType type;
        std::uint64_t offset;
        std::vector<std::byte> bytes;
    };

    std::vector<TensorSpec> specs;
    std::uint64_t curOff = 0;
    auto addTensor       = [&](std::string name, std::vector<std::uint64_t> dims, float fillVal, gguf::TensorType type = gguf::TensorType::F32) {
        std::uint64_t count = 1;
        for (const auto d : dims)
            count *= d;
        while ((curOff % 32) != 0)
            ++curOff;
        std::vector<std::byte> raw;
        if (type == gguf::TensorType::BF16) {
            std::uint32_t fBits = 0U;
            std::memcpy(&fBits, &fillVal, sizeof(fBits));
            const std::uint16_t bf16 = static_cast<std::uint16_t>(fBits >> 16U);
            raw.resize(count * sizeof(std::uint16_t));
            for (std::uint64_t k = 0; k < count; ++k) {
                std::memcpy(raw.data() + k * sizeof(std::uint16_t), &bf16, sizeof(bf16));
            }
        } else if ((type == gguf::TensorType::Q2_0) || (type == gguf::TensorType::IQ4_NL)) {
            const std::uint64_t blkElems = (type == gguf::TensorType::Q2_0) ? gguf::q20BlockElements : gguf::iq4NlBlockElements;
            const std::uint64_t blkBytes = (type == gguf::TensorType::Q2_0) ? gguf::q20BlockBytes : gguf::iq4NlBlockBytes;
            const std::uint64_t nBlocks  = count / blkElems;
            const std::uint16_t dF16     = gguf::float32ToFp16(fillVal);
            raw.resize(nBlocks * blkBytes, std::byte { 0x99 });
            for (std::uint64_t b = 0; b < nBlocks; ++b) {
                std::memcpy(raw.data() + b * blkBytes, &dF16, sizeof(dF16));
            }
        } else {
            std::vector<float> vals(count, fillVal);
            raw.resize(count * sizeof(float));
            std::memcpy(raw.data(), vals.data(), raw.size());
        }
        const std::uint64_t byteLen = raw.size();
        specs.push_back(TensorSpec {
            .name   = std::move(name),
            .dims   = std::move(dims),
            .type   = type,
            .offset = curOff,
            .bytes  = std::move(raw) });
        curOff += byteLen;
    };

    const gguf::TensorType projType = opts.bf16Projections ? gguf::TensorType::BF16 : gguf::TensorType::F32;

    addTensor("token_embd.weight", { hidden, vocab }, 0.05F, projType);
    addTensor("output_hc_norm.weight", { hidden }, 1.0F);
    addTensor("output_hc_down.weight", { hcDim, hcLo }, 0.02F, projType);
    addTensor("output_hc_up.weight", { hcLo, hcDim }, 0.02F, projType);
    addTensor("output.weight", { hidden, vocab }, 0.03F);

    for (std::uint32_t i = 0; i < layers; ++i) {
        const std::string pfx = "blk." + std::to_string(i) + ".";
        addTensor(pfx + "hc_attn_norm.weight", { hidden }, 1.0F);
        if (opts.unfusedProjections) {
            addTensor(pfx + "hc_attn_down.weight", { hcDim, hcLo }, 0.02F, gguf::TensorType::BF16);
            addTensor(pfx + "hc_attn_inject.weight", { hcDim, hc }, 0.02F, gguf::TensorType::BF16);
        } else {
            addTensor(pfx + "hc_attn_down_inject.weight", { hcDim, hcLo + hc }, 0.02F);
        }
        addTensor(pfx + "hc_attn_up.weight", { hcLo, hcDim }, 0.02F);
        addTensor(pfx + "hc_ffn_norm.weight", { hidden }, 1.0F);
        if (opts.unfusedProjections) {
            addTensor(pfx + "hc_ffn_down.weight", { hcDim, hcLo }, 0.02F, gguf::TensorType::BF16);
            addTensor(pfx + "hc_ffn_inject.weight", { hcDim, hc }, 0.02F, gguf::TensorType::BF16);
        } else {
            addTensor(pfx + "hc_ffn_down_inject.weight", { hcDim, hcLo + hc }, 0.02F);
        }
        addTensor(pfx + "hc_ffn_up.weight", { hcLo, hcDim }, 0.02F);

        if (i == 0) {
            if (opts.unfusedProjections) {
                addTensor(pfx + "attn_qkv.weight", { hidden, convDim }, 0.01F, projType);
                addTensor(pfx + "attn_gate.weight", { hidden, valDim }, 0.01F, projType);
                addTensor(pfx + "ssm_beta.weight", { hidden, ssmRank }, 0.01F, gguf::TensorType::BF16);
                addTensor(pfx + "ssm_alpha.weight", { hidden, ssmRank }, 0.01F, gguf::TensorType::BF16);
            } else {
                addTensor(pfx + "attn_qkv_gate.weight", { hidden, convDim + valDim }, 0.01F, projType);
                addTensor(pfx + "ssm_beta_alpha.weight", { hidden, ssmRank * 2 }, 0.01F, projType);
            }
            addTensor(pfx + "ssm_conv1d.weight", { ssmConv, convDim }, 0.05F);
            addTensor(pfx + "ssm_dt.bias", { ssmRank }, 0.0F);
            addTensor(pfx + "ssm_a", { ssmRank }, -0.5F);
            addTensor(pfx + "ssm_norm.weight", { ssmState }, 1.0F);
            addTensor(pfx + "ssm_out.weight", { valDim, hidden }, 0.01F, projType);
        } else {
            addTensor(pfx + "attn_q.weight", { hidden, qHeads * headDim * 2 }, 0.01F);
            addTensor(pfx + "attn_k.weight", { hidden, kvHeads * headDim }, 0.01F, projType);
            addTensor(pfx + "attn_v.weight", { hidden, kvHeads * headDim }, 0.01F, projType);
            addTensor(pfx + "attn_output.weight", { qHeads * headDim, hidden }, 0.01F);
            addTensor(pfx + "attn_q_norm.weight", { headDim }, 1.0F);
            addTensor(pfx + "attn_k_norm.weight", { headDim }, 1.0F);
            // PLE n-gram table projection & conv weights on layer 1 (REQ-019-01).
            addTensor("per_layer_token_embd.weight", { 4, 8 }, 0.03F);
            addTensor(pfx + "ple_key.weight", { 16, hcDim }, 0.02F);
            addTensor(pfx + "ple_value.weight", { 16, hidden }, 0.02F);
            addTensor(pfx + "ple_norm_key.weight", { hcDim }, 1.0F);
            addTensor(pfx + "ple_norm_query.weight", { hcDim }, 1.0F);
            addTensor(pfx + "ple_norm_conv.weight", { hcDim }, 1.0F);
            addTensor(pfx + "ple_conv1d.weight", { 2, hcDim }, 0.05F);
            if (withQsa) {
                addTensor(pfx + "indexer.k_proj.weight", { hidden, 4 }, 0.03F);
                addTensor(pfx + "indexer.q_proj.weight", { hidden, 8 }, 0.03F);
                addTensor(pfx + "indexer.k_norm.weight", { 4 }, 1.0F);
                addTensor(pfx + "indexer.q_norm.weight", { 4 }, 1.0F);
            }
        }

        addTensor(pfx + "ffn_gate_inp.weight", { hidden, experts }, 0.05F);
        addTensor(pfx + "ffn_gate_inp_shexp.weight", { hidden }, 0.05F);
        addTensor(pfx + "ffn_gate_exps.weight", { hidden, expFf, experts }, 0.02F);
        addTensor(pfx + "ffn_up_exps.weight", { hidden, expFf, experts }, 0.02F);
        addTensor(pfx + "ffn_down_exps.weight", { expFf, hidden, experts }, 0.02F, opts.downExpsType);
        addTensor(pfx + "ffn_gate_shexp.weight", { hidden, expFf }, 0.02F);
        addTensor(pfx + "ffn_up_shexp.weight", { hidden, expFf }, 0.02F);
        addTensor(pfx + "ffn_down_shexp.weight", { expFf, hidden }, 0.02F);
    }

    if (withMtp) {
        const std::string mp = "blk." + std::to_string(layers) + ".";
        addTensor(mp + "nextn.enorm.weight", { hidden }, 1.0F);
        addTensor(mp + "nextn.hnorm.weight", { hcDim }, 1.0F);
        addTensor(mp + "nextn.eh_proj.weight", { hidden * 2, hidden }, 0.02F);
        addTensor(mp + "nextn.hc_head_norm.weight", { hcDim }, 1.0F);
        addTensor(mp + "nextn.hc_head_down.weight", { hcDim, hcLo }, 0.02F);
        addTensor(mp + "nextn.hc_head_up.weight", { hcLo, hcDim }, 0.02F);
        addTensor(mp + "hc_attn_norm.weight", { hidden }, 1.0F);
        addTensor(mp + "hc_attn_down_inject.weight", { hcDim, hcLo + hc }, 0.02F);
        addTensor(mp + "hc_attn_up.weight", { hcLo, hcDim }, 0.02F);
        addTensor(mp + "hc_ffn_norm.weight", { hidden }, 1.0F);
        addTensor(mp + "hc_ffn_down_inject.weight", { hcDim, hcLo + hc }, 0.02F);
        addTensor(mp + "hc_ffn_up.weight", { hcLo, hcDim }, 0.02F);
        addTensor(mp + "attn_q.weight", { hidden, qHeads * headDim * 2 }, 0.01F);
        addTensor(mp + "attn_k.weight", { hidden, kvHeads * headDim }, 0.01F);
        addTensor(mp + "attn_v.weight", { hidden, kvHeads * headDim }, 0.01F);
        addTensor(mp + "attn_output.weight", { qHeads * headDim, hidden }, 0.01F);
        addTensor(mp + "attn_q_norm.weight", { headDim }, 1.0F);
        addTensor(mp + "attn_k_norm.weight", { headDim }, 1.0F);
        addTensor(mp + "ffn_gate_inp.weight", { hidden, experts }, 0.05F);
        addTensor(mp + "ffn_gate_inp_shexp.weight", { hidden }, 0.05F);
        addTensor(mp + "ffn_gate_exps.weight", { hidden, expFf, experts }, 0.02F);
        addTensor(mp + "ffn_up_exps.weight", { hidden, expFf, experts }, 0.02F);
        addTensor(mp + "ffn_down_exps.weight", { expFf, hidden, experts }, 0.02F);
        addTensor(mp + "ffn_gate_shexp.weight", { hidden, expFf }, 0.02F);
        addTensor(mp + "ffn_up_shexp.weight", { hidden, expFf }, 0.02F);
        addTensor(mp + "ffn_down_shexp.weight", { expFf, hidden }, 0.02F);
    }

    std::vector<std::byte> out;
    auto pushU32 = [&](std::uint32_t v) {
        const auto* p = reinterpret_cast<const std::byte*>(&v);
        out.insert(out.end(), p, p + 4);
    };
    auto pushU64 = [&](std::uint64_t v) {
        const auto* p = reinterpret_cast<const std::byte*>(&v);
        out.insert(out.end(), p, p + 8);
    };
    auto pushF32 = [&](float v) {
        const auto* p = reinterpret_cast<const std::byte*>(&v);
        out.insert(out.end(), p, p + 4);
    };
    auto pushStr = [&](std::string_view s) {
        pushU64(s.size());
        const auto* p = reinterpret_cast<const std::byte*>(s.data());
        out.insert(out.end(), p, p + s.size());
    };
    auto kvStr = [&](std::string_view k, std::string_view v) {
        pushStr(k);
        pushU32(8U);
        pushStr(v);
    };
    auto kvU32 = [&](std::string_view k, std::uint32_t v) {
        pushStr(k);
        pushU32(4U);
        pushU32(v);
    };
    auto kvF32 = [&](std::string_view k, float v) {
        pushStr(k);
        pushU32(6U);
        pushF32(v);
    };
    auto kvI32Arr = [&](std::string_view k, const std::vector<std::int32_t>& vals) {
        pushStr(k);
        pushU32(9U);
        pushU32(5U);
        pushU64(vals.size());
        for (const auto v : vals) {
            const auto* p = reinterpret_cast<const std::byte*>(&v);
            out.insert(out.end(), p, p + 4);
        }
    };
    auto kvU64Arr = [&](std::string_view k, const std::vector<std::uint64_t>& vals) {
        pushStr(k);
        pushU32(9U);
        pushU32(10U);
        pushU64(vals.size());
        for (const auto v : vals)
            pushU64(v);
    };
    auto kvBoolArr = [&](std::string_view k, const std::vector<std::uint8_t>& vals) {
        pushStr(k);
        pushU32(9U);
        pushU32(7U);
        pushU64(vals.size());
        for (const auto b : vals)
            out.push_back(static_cast<std::byte>(b));
    };
    auto kvStrArr = [&](std::string_view k, const std::vector<std::string>& vals) {
        pushStr(k);
        pushU32(9U);
        pushU32(8U);
        pushU64(vals.size());
        for (const auto& s : vals)
            pushStr(s);
    };

    std::vector<std::string> tokens = {
        "h", "i", " ", "o", "k", "<|im_start|>", "<|im_end|>", "\n"
    };

    if (opts.strictTokens) {
        tokens = { "h", "i", R"({"items":[{"ok":)", "true", "}]}", "<|im_start|>", "<|im_end|>", "x" };
    } else if (opts.qwen38NewlineTokens) {
        tokens = { "h", "i", "\xC4\x8A", "\xC4\x8A\xC4\x8A", "<|im_start|>", "<|im_end|>", "<think>", "</think>" };
    } else {
        // Default 8-token fixture vocabulary.
    }
    std::uint64_t kvCount = 32U + (withQsa ? 4U : 0U)
        + (opts.chatTemplate.empty() ? 0U : 1U)
        + (opts.tokenizerPre.empty() ? 0U : 1U)
        + (opts.qwen38NewlineTokens ? 2U : 0U);
    pushU32(0x46554747U); // "GGUF"
    pushU32(3U);
    pushU64(specs.size());
    pushU64(kvCount);

    kvStr("general.architecture", "qwen4exp");
    kvU32("qwen4exp.block_count", withMtp ? (layers + 1U) : layers);
    kvU32("qwen4exp.nextn_predict_layers", withMtp ? 1U : 0U);
    kvU32("qwen4exp.embedding_length", hidden);
    kvU32("qwen4exp.hyper_connection.count", hc);
    kvU32("qwen4exp.hyper_connection.low_rank", hcLo);
    kvU32("qwen4exp.attention.head_count", qHeads);
    kvU32("qwen4exp.attention.head_count_kv", kvHeads);
    kvU32("qwen4exp.attention.key_length", headDim);
    kvU32("qwen4exp.rope.dimension_count", ropeDim);
    kvF32("qwen4exp.rope.freq_base", 10000000.0F);
    kvF32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6F);
    kvU32("qwen4exp.ssm.conv_kernel", ssmConv);
    kvU32("qwen4exp.ssm.state_size", ssmState);
    kvU32("qwen4exp.ssm.group_count", ssmGroups);
    kvU32("qwen4exp.ssm.time_step_rank", ssmRank);
    kvU32("qwen4exp.ssm.inner_size", ssmInner);
    kvU32("qwen4exp.expert_count", experts);
    kvU32("qwen4exp.expert_used_count", expertsUsed);
    kvU32("qwen4exp.expert_feed_forward_length", expFf);
    kvU32("qwen4exp.expert_shared_feed_forward_length", expFf);
    kvBoolArr("qwen4exp.attention.recurrent_layers", { 1U, 0U });
    kvI32Arr("qwen4exp.ple.layers", { 1 });
    kvU32("qwen4exp.ple.ngram_size", 3U);
    kvU32("qwen4exp.ple.heads_per_ngram", 2U);
    kvU32("qwen4exp.ple.conv_kernel", 2U);
    kvU32("qwen4exp.embedding_length_per_layer_input", 4U);
    kvU32("qwen4exp.ple.eos_token_id", 6U);
    if (withQsa) {
        kvU32("qwen4exp.attention.indexer.head_count", 2U);
        kvU32("qwen4exp.attention.indexer.key_length", 4U);
        kvU32("qwen4exp.attention.indexer.top_k", 8U);
        kvI32Arr("qwen4exp.attention.compress_ratios", { 0, 4 });
    }
    kvU64Arr("qwen4exp.ple.layer_multipliers", { 31ULL, 131ULL, 1313ULL });
    kvU64Arr("qwen4exp.ple.head_offsets", { 0ULL, 2ULL, 4ULL, 6ULL });
    kvU64Arr("qwen4exp.ple.head_vocab_sizes", { 2ULL, 2ULL, 2ULL, 2ULL });
    kvStrArr("tokenizer.ggml.tokens", tokens);
    if (!opts.chatTemplate.empty()) {
        kvStr("tokenizer.chat_template", opts.chatTemplate);
    }
    if (!opts.tokenizerPre.empty()) {
        kvStr("tokenizer.ggml.pre", opts.tokenizerPre);
    }
    if (opts.qwen38NewlineTokens) {
        kvI32Arr("tokenizer.ggml.token_type", { 1, 1, 1, 1, 3, 3, 4, 4 });
        kvStrArr("tokenizer.ggml.merges", { "\xC4\x8A \xC4\x8A" });
    }

    for (const auto& t : specs) {
        pushStr(t.name);
        pushU32(static_cast<std::uint32_t>(t.dims.size()));
        for (const auto d : t.dims)
            pushU64(d);
        pushU32(static_cast<std::uint32_t>(t.type));
        pushU64(t.offset);
    }

    while ((out.size() % 32) != 0)
        out.push_back(std::byte { 0 });
    const std::size_t dataBase = out.size();
    out.resize(dataBase + curOff, std::byte { 0 });
    for (const auto& t : specs)
        std::memcpy(out.data() + dataBase + t.offset, t.bytes.data(), t.bytes.size());

    return out;
}

/// @brief Convenience overload forwarding positional parameters to `SyntheticQwen4Opts` (`REQ-019-01`).
/// @satisfies REQ-019-01
std::vector<std::byte> buildSyntheticQwen4ExpGguf(std::uint32_t qHeads = 2, std::uint32_t kvHeads = 1, std::uint32_t ssmRank = 2, bool withMtp = false, bool withQsa = false)
{
    return buildSyntheticQwen4ExpGguf(SyntheticQwen4Opts {
        .qHeads          = qHeads,
        .kvHeads         = kvHeads,
        .ssmRank         = ssmRank,
        .withMtp         = withMtp,
        .withQsa         = withQsa,
        .bf16Projections = false });
}

/// @brief Exercise strict decoding through the real HTTP and CPU sampling paths.
/// @details REQ-015-02 includes token budget exhaustion and streaming.
/// @param[in] runner Synthetic model with one representable structured answer.
/// @throws std::bad_alloc on allocation failure.
/// @satisfies REQ-015-03
void checkStrictDecode(herald::runner::ModelRunner& runner)
{
    herald::server::InferenceServer server(runner);
    const std::string prefix = R"({"model":"local","messages":[{"role":"user","content":"hi"}],"top_k":1,"response_format":{"type":"json_schema","json_schema":{"name":"result","strict":true,"schema":)";
    const std::string schema = R"({"type":"object","properties":{"items":{"type":"array","minItems":1,"items":{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}}},"required":["items"],"additionalProperties":false})";
    const std::string body   = prefix + schema + "}},";
    const auto response      = server.handleRawRequest(makePostRequest(body + R"("temperature":0,"max_tokens":3})"));
    expect(response.status == http::StatusCode::Ok, "strict greedy response");
    const auto envelope = json::parse(extractBody(response.wireBytes));
    expect(envelope.has_value(), "strict response envelope");
    const auto& choice = envelope->find("choices")->asArray().front();
    expect(choice.find("finish_reason")->asString() == "stop", "complete on final permitted token");
    expect(choice.find("message")->find("content")->asString() == R"({"items":[{"ok":true}]})", "nested strict JSON matches");
    const std::string referenced = R"({"type":"object","$defs":{"flag":{"type":"boolean","enum":[true]}},"properties":{"items":{"type":"array","items":{"type":"object","properties":{"ok":{"anyOf":[{"$ref":"#/$defs/flag"},{"type":"null"}]}},"required":["ok"],"additionalProperties":false}}},"required":["items"],"additionalProperties":false})";
    const auto refReply          = server.handleRawRequest(makePostRequest(prefix + referenced + R"(}},"max_tokens":3})"));
    expect(refReply.wireBytes.contains(R"("finish_reason":"stop")"), "strict local references and anyOf");
    const auto incompatible = server.handleRawRequest(makePostRequest(body + R"("stop":"true"})"));
    expect(incompatible.status == http::StatusCode::BadRequest, "stop cannot truncate strict output");
    const auto shortReply = server.handleRawRequest(makePostRequest(body + R"("max_tokens":1})"));
    expect(shortReply.wireBytes.contains(R"("finish_reason":"length")"), "strict truncation reports length");
    const auto stream = server.handleRawRequest(makePostRequest(body + R"("stream":true,"temperature":0.8,"max_tokens":4})"));
    expect(stream.wireBytes.contains(R"("content":"true")") && stream.wireBytes.contains(R"("finish_reason":"stop")") && stream.wireBytes.contains("data: [DONE]"), "strict sampling streams legal deltas");
    for (const std::string_view bad : { "null", R"({"type":"string"})", R"({"type":"object","properties":{},"required":[]})",
             R"({"type":"object","properties":{"x":{"type":"string"}},"required":[],"additionalProperties":false})",
             R"({"type":"object","properties":{"x":{"type":"string","pattern":"a"}},"required":["x"],"additionalProperties":false})" }) {
        const auto invalid = server.handleRawRequest(makePostRequest(prefix + std::string(bad) + "}}}"));
        expect(invalid.status == http::StatusCode::BadRequest, "unsupported strict schema rejected before dispatch");
    }
}

/// @brief Verify strict output with both synthetic Qwen runners.
/// @details REQ-015-02 uses CPU inference with thinking enabled by default.
/// @throws std::bad_alloc on allocation failure.
/// @satisfies REQ-015-03
void testStrictDecode()
{
    auto cpu          = std::make_shared<compute::CpuBackend>();
    const auto bytes4 = buildSyntheticQwen4ExpGguf(SyntheticQwen4Opts { .strictTokens = true });
    auto q4           = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(bytes4, cpu,
        herald::runner::Qwen4ExpRunnerOptions { .maxConcurrent = 1, .maxContextTokens = 512, .enableThinking = true, .moeThreads = 1 });
    expect(q4.has_value(), "load strict Qwen4");
    checkStrictDecode(**q4);
    const auto bytes35 = buildSyntheticQwen35Gguf(false, true);
    auto q35           = herald::runner::Qwen35ModelRunner::loadFromBuffer(bytes35, cpu,
        herald::runner::Qwen35RunnerOptions { .maxConcurrent = 1, .maxContextTokens = 512, .enableThinking = true });
    expect(q35.has_value(), "load strict Qwen3.5");
    checkStrictDecode(**q35);
}

/// @brief Verifies synthetic `qwen4exp` loading, forward pass, usage accounting, and cleanup (`REQ-019-01`).
/// @throws None (aborts via `expect` on failure).
/// @satisfies REQ-019-04
void testQwen4ExpSyntheticForward()
{
    const auto ggufBytes = buildSyntheticQwen4ExpGguf();
    auto cpu             = std::make_shared<compute::CpuBackend>();
    auto runner          = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(
        ggufBytes,
        cpu,
        herald::runner::Qwen4ExpRunnerOptions {
            .maxConcurrent    = 1,
            .maxContextTokens = 128,
            .enableThinking   = false,
            .moeThreads       = 1 });
    expect(runner.has_value(), "load synthetic qwen4exp GGUF");
    expect((*runner)->config().numLayers == 2U, "synthetic qwen4exp has 2 layers");
    expect((*runner)->config().hcCount == 2U, "synthetic qwen4exp has hcCount=2");
    expect((*runner)->config().expertCount == 2U, "synthetic qwen4exp has 2 experts");
    expect(!(*runner)->config().pleLayers[0] && (*runner)->config().pleLayers[1], "synthetic qwen4exp enables PLE on layer 1 from ARR<I32>");

    herald::server::InferenceServer server(**runner);
    const std::string body = R"({"model":"qwen4exp-tiny","messages":[{"role":"user","content":"hi"}],"temperature":0.0,"max_tokens":4})";
    const auto resp        = server.handleRawRequest(makePostRequest(body));
    expect(resp.status == http::StatusCode::Ok, "synthetic qwen4exp HTTP 200");
    const auto parsed = json::parse(extractBody(resp.wireBytes));
    expect(parsed.has_value(), "synthetic qwen4exp valid JSON");
    expect(json::validate(*parsed, herald::types::chatCompletionResponseSchema()).has_value(),
        "synthetic qwen4exp matches response schema");
    // Follow-up turn sharing the first turn prefix must hit the prefix state cache and match uncached output (m_liveTokens sync).
    const std::string body2 = R"({"model":"qwen4exp-tiny","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"ok"},{"role":"user","content":"hi"}],"temperature":0.0,"max_tokens":4})";
    const auto resp2        = server.handleRawRequest(makePostRequest(body2));
    expect(resp2.status == http::StatusCode::Ok, "synthetic qwen4exp follow-up HTTP 200");
    const auto tel = (*runner)->telemetrySnapshot();
    expect(tel.prefixCacheHits >= 1 && tel.prefixCacheTokensReused > 0, "synthetic qwen4exp prefix cache hit");
    // Verify Qwen4ExpModelRunner populates prefillUs/decodeUs and reports decodeUs == 0 for max_tokens=1 (REQ-018-01).
    {
        const herald::types::ChatCompletionRequest q4TimingReq {
            .model       = "qwen4exp-tiny",
            .messages    = { herald::types::ChatMessage { .role = herald::types::MessageRole::User, .content = "hi", .toolCalls = { } } },
            .stream      = false,
            .maxTokens   = 3,
            .temperature = 0.0,
            .topP        = 1.0,
            .stop        = { }
        };
        const auto multiOut = (*runner)->generate(q4TimingReq);
        expect(multiOut.has_value() && multiOut->usage.prefillUs.has_value() && multiOut->usage.decodeUs.has_value(),
            "Qwen4ExpModelRunner reports prefillUs and decodeUs");
        herald::types::ChatCompletionRequest q4OneReq = q4TimingReq;
        q4OneReq.maxTokens                            = 1;
        const auto oneOut                             = (*runner)->generate(q4OneReq);
        expect(oneOut.has_value() && oneOut->usage.prefillUs.has_value()
                && oneOut->usage.decodeUs.has_value() && *oneOut->usage.decodeUs == 0,
            "Qwen4ExpModelRunner reports zero decodeUs for max_tokens=1");
    }
    {
        auto cpuNoCache    = std::make_shared<compute::CpuBackend>();
        auto noCacheRunner = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(
            ggufBytes,
            cpuNoCache,
            herald::runner::Qwen4ExpRunnerOptions {
                .maxConcurrent    = 1,
                .maxContextTokens = 128,
                .enableThinking   = false,
                .prefixCacheSlots = 0,
                .moeThreads       = 1 });
        expect(noCacheRunner.has_value(), "load synthetic qwen4exp uncached");
        herald::server::InferenceServer noCacheServer(**noCacheRunner);
        const auto noCacheResp2 = noCacheServer.handleRawRequest(makePostRequest(body2));
        expect(noCacheResp2.status == http::StatusCode::Ok, "uncached qwen4exp follow-up HTTP 200");
        const auto cachedJson2   = json::parse(extractBody(resp2.wireBytes));
        const auto uncachedJson2 = json::parse(extractBody(noCacheResp2.wireBytes));
        expect(cachedJson2.has_value() && uncachedJson2.has_value()
                && cachedJson2->find("choices")->asArray()[0].find("message")->find("content")->asString()
                    == uncachedJson2->find("choices")->asArray()[0].find("message")->find("content")->asString(),
            "cached turn2 matches uncached greedy output after multi-token turn1 decode");
        noCacheRunner->reset();
        expect(cpuNoCache->liveBufferCount() == 0, "uncached qwen4exp frees all buffers");
    }
    // Omitting max_tokens must not silently truncate at 256 tokens (REQ-013-01, REQ-019-01).
    {
        auto cpuLong    = std::make_shared<compute::CpuBackend>();
        auto longRunner = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(
            ggufBytes,
            cpuLong,
            herald::runner::Qwen4ExpRunnerOptions {
                .maxConcurrent    = 1,
                .maxContextTokens = 320,
                .enableThinking   = false,
                .prefixCacheSlots = 0,
                .moeThreads       = 1 });
        expect(longRunner.has_value(), "load synthetic qwen4exp for omitted max_tokens");
        herald::server::InferenceServer longServer(**longRunner);
        const std::string noMaxBody = R"({"model":"qwen4exp-tiny","messages":[{"role":"user","content":"hi"}],"temperature":0.0})";
        const auto longResp         = longServer.handleRawRequest(makePostRequest(noMaxBody));
        expect(longResp.status == http::StatusCode::Ok, "omitted max_tokens HTTP 200");
        const auto longJson = json::parse(extractBody(longResp.wireBytes));
        expect(longJson.has_value(), "omitted max_tokens JSON valid");
        const auto compTokens   = static_cast<std::uint64_t>(longJson->find("usage")->find("completion_tokens")->asNumber());
        const auto finishReason = longJson->find("choices")->asArray()[0].find("finish_reason")->asString();
        expect(compTokens > 256 || finishReason == "stop",
            "omitted max_tokens is not artificially capped at 256");
        longRunner->reset();
        expect(cpuLong->liveBufferCount() == 0, "long qwen4exp frees all buffers");
    }
    runner->reset();
    expect(cpu->liveBufferCount() == 0, "synthetic qwen4exp frees all backend buffers");

    // Verify batched prefill (maxPrefillBatch=64) matches token-by-token (maxPrefillBatch=1) greedy output (REQ-008, REQ-019-01).
    {
        auto cpuUnbatched    = std::make_shared<compute::CpuBackend>();
        auto unbatchedRunner = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(
            ggufBytes,
            cpuUnbatched,
            herald::runner::Qwen4ExpRunnerOptions {
                .maxConcurrent    = 1,
                .maxContextTokens = 128,
                .enableThinking   = false,
                .maxPrefillBatch  = 1,
                .moeThreads       = 1 });
        expect(unbatchedRunner.has_value(), "load synthetic qwen4exp unbatched");
        herald::server::InferenceServer unbatchedServer(**unbatchedRunner);
        const auto unbatchedResp = unbatchedServer.handleRawRequest(makePostRequest(body));
        expect(unbatchedResp.status == http::StatusCode::Ok, "unbatched qwen4exp HTTP 200");
        const auto batchedJson   = json::parse(extractBody(resp.wireBytes));
        const auto unbatchedJson = json::parse(extractBody(unbatchedResp.wireBytes));
        expect(batchedJson.has_value() && unbatchedJson.has_value(), "batched/unbatched JSON parse");
        const auto& bContent = batchedJson->find("choices")->asArray()[0].find("message")->find("content")->asString();
        const auto& uContent = unbatchedJson->find("choices")->asArray()[0].find("message")->find("content")->asString();
        expect(bContent == uContent, "batched prefill matches unbatched greedy output");
        unbatchedRunner->reset();
        expect(cpuUnbatched->liveBufferCount() == 0, "unbatched qwen4exp frees all buffers");
    }

    // Verify 2-device pipeline-parallel execution matches single-device greedy output (REQ-008, REQ-019-01).
    const std::string_view singleBody = extractBody(resp.wireBytes);
    for (const std::size_t moeOpt : { std::size_t { 0 }, std::size_t { 2 } }) {
        auto cpu0       = std::make_shared<compute::CpuBackend>();
        auto cpu1       = std::make_shared<compute::CpuBackend>();
        auto dualRunner = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(
            ggufBytes,
            std::vector<std::shared_ptr<compute::Backend>> { cpu0, cpu1 },
            herald::runner::Qwen4ExpRunnerOptions {
                .maxConcurrent    = 1,
                .maxContextTokens = 128,
                .enableThinking   = false,
                .gpuMoeLayers     = moeOpt,
                .moeThreads       = 1 });
        expect(dualRunner.has_value(), "load synthetic qwen4exp across 2 devices");
        expect((*dualRunner)->deviceCount() == 2U, "dual runner reports 2 devices");
        const auto& counts = (*dualRunner)->perDeviceLayerCounts();
        expect(counts.size() == 2U && counts[0] + counts[1] == 2U, "dual runner layer counts sum to numLayers");

        herald::server::InferenceServer dualServer(**dualRunner);
        const auto dualResp = dualServer.handleRawRequest(makePostRequest(body));
        expect(dualResp.status == http::StatusCode::Ok, "dual-device qwen4exp HTTP 200");
        const auto singleJson = json::parse(singleBody);
        const auto dualJson   = json::parse(extractBody(dualResp.wireBytes));
        expect(singleJson.has_value() && dualJson.has_value(), "dual-device JSON parse");
        const auto* sChoices = singleJson->find("choices");
        const auto* dChoices = dualJson->find("choices");
        expect(sChoices != nullptr && dChoices != nullptr, "choices present");
        const auto& sContent = sChoices->asArray()[0].find("message")->find("content")->asString();
        const auto& dContent = dChoices->asArray()[0].find("message")->find("content")->asString();
        expect(sContent == dContent, "dual-device qwen4exp matches single-device greedy output");
        dualRunner->reset();
        expect(cpu0->liveBufferCount() == 0 && cpu1->liveBufferCount() == 0, "dual-device qwen4exp frees all buffers");
    }

    // Verify dual-device tensor-parallel (TP=2) rejects indivisible kvHeads=1 and matches single-device on kvHeads=2/ssmRatio=2 (REQ-008, REQ-019-01).
    {
        auto bad0 = std::make_shared<compute::CpuBackend>();
        auto bad1 = std::make_shared<compute::CpuBackend>();
        herald::runner::Qwen4ExpRunnerOptions badOpts;
        badOpts.maxContextTokens = 128;
        badOpts.gpuMoeLayers     = 2;
        badOpts.tensorParallel   = true;
        auto badRes              = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(
            ggufBytes, std::vector<std::shared_ptr<compute::Backend>> { bad0, bad1 }, badOpts);
        expect(!badRes.has_value(), "TP=2 rejects indivisible kvHeads=1");

        const auto tpGguf = buildSyntheticQwen4ExpGguf(4U, 2U, 4U);
        auto refCpu       = std::make_shared<compute::CpuBackend>();
        herald::runner::Qwen4ExpRunnerOptions refOpts;
        refOpts.maxConcurrent    = 1;
        refOpts.maxContextTokens = 128;
        refOpts.enableThinking   = false;
        refOpts.maxPrefillBatch  = 16;
        refOpts.gpuMoeLayers     = 2;
        refOpts.moeThreads       = 1;
        auto refRunner           = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(tpGguf, refCpu, refOpts);
        expect(refRunner.has_value(), "load TP reference single-device qwen4exp");
        herald::server::InferenceServer refServer(**refRunner);
        const auto refResp = refServer.handleRawRequest(makePostRequest(body));
        expect(refResp.status == http::StatusCode::Ok, "TP reference single-device HTTP 200");

        auto tp0                                     = std::make_shared<compute::CpuBackend>();
        auto tp1                                     = std::make_shared<compute::CpuBackend>();
        herald::runner::Qwen4ExpRunnerOptions tpOpts = refOpts;
        tpOpts.tensorParallel                        = true;
        auto tpRunner                                = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(
            tpGguf, std::vector<std::shared_ptr<compute::Backend>> { tp0, tp1 }, tpOpts);
        expect(tpRunner.has_value(), "load TP=2 qwen4exp");
        expect((*tpRunner)->tensorParallelActive(), "TP=2 mode active");
        expect((*tpRunner)->deviceCount() == 2 && (*tpRunner)->perDeviceLayerCounts().size() == 2
                && (*tpRunner)->perDeviceLayerCounts()[0] == 2 && (*tpRunner)->perDeviceLayerCounts()[1] == 2,
            "TP=2 replicates layer count across both devices");
        expect((*tpRunner)->gpuMoeLayerCount() == 2, "TP=2 offloads MoE shards to both devices");
        herald::server::InferenceServer tpServer(**tpRunner);
        const auto tpResp = tpServer.handleRawRequest(makePostRequest(body));
        expect(tpResp.status == http::StatusCode::Ok, "TP=2 qwen4exp non-stream 200");
        const auto refJson  = json::parse(extractBody(refResp.wireBytes));
        const auto tpParsed = json::parse(extractBody(tpResp.wireBytes));
        expect(refJson.has_value() && tpParsed.has_value(), "TP=2 JSON parse");
        const auto* rChoices  = refJson->find("choices");
        const auto* tpChoices = tpParsed->find("choices");
        expect(rChoices != nullptr && tpChoices != nullptr, "TP=2 choices present");
        const auto& tpContent = tpChoices->asArray()[0].find("message")->find("content")->asString();
        expect(tpContent == rChoices->asArray()[0].find("message")->find("content")->asString(),
            "TP=2 qwen4exp matches single-device greedy output");
        // Verify TP=2 prefix cache hit path as well.
        const auto tpResp2 = tpServer.handleRawRequest(makePostRequest(body2));
        expect(tpResp2.status == http::StatusCode::Ok, "TP=2 qwen4exp warm prefix cache 200");
        // Verify seeded stochastic sampling with on-device penalties + topKSelect matches between PP and TP=2.
        const std::string stochBody = R"({"model":"qwen4exp-tiny","messages":[{"role":"user","content":"hi"}],"temperature":0.7,"top_k":20,"top_p":0.95,"min_p":0.05,"repetition_penalty":1.1,"presence_penalty":0.2,"seed":42,"max_tokens":6})";
        const auto refStoch         = refServer.handleRawRequest(makePostRequest(stochBody));
        const auto tpStoch          = tpServer.handleRawRequest(makePostRequest(stochBody));
        expect(refStoch.status == http::StatusCode::Ok && tpStoch.status == http::StatusCode::Ok,
            "TP=2 and PP stochastic penalty sampling HTTP 200");
        const auto refStochJ = json::parse(extractBody(refStoch.wireBytes));
        const auto tpStochJ  = json::parse(extractBody(tpStoch.wireBytes));
        expect(refStochJ.has_value() && tpStochJ.has_value()
                && refStochJ->find("choices")->asArray()[0].find("message")->find("content")->asString()
                    == tpStochJ->find("choices")->asArray()[0].find("message")->find("content")->asString(),
            "TP=2 on-device applyTokenPenalties+topKSelect matches single-device PP");
        refRunner->reset();
        tpRunner->reset();
        expect(refCpu->liveBufferCount() == 0 && tp0->liveBufferCount() == 0 && tp1->liveBufferCount() == 0,
            "TP=2 qwen4exp frees all buffers");
    }

    // Verify BF16 2D projection tensors (matching GSQ-RCO-IQ3_XXS) shard and execute identically under PP and TP=2 (`REQ-019-01`, `REQ-019-06`).
    {
        const auto bf16Gguf = buildSyntheticQwen4ExpGguf(SyntheticQwen4Opts {
            .qHeads          = 4U,
            .kvHeads         = 2U,
            .ssmRank         = 4U,
            .bf16Projections = true });
        auto ppCpu          = std::make_shared<compute::CpuBackend>();
        herald::runner::Qwen4ExpRunnerOptions ppOpts;
        ppOpts.maxConcurrent    = 1;
        ppOpts.maxContextTokens = 128;
        ppOpts.enableThinking   = false;
        ppOpts.maxPrefillBatch  = 16;
        ppOpts.gpuMoeLayers     = 2;
        ppOpts.moeThreads       = 1;
        auto ppRunner           = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(bf16Gguf, ppCpu, ppOpts);
        expect(ppRunner.has_value(), "load BF16-projection single-device qwen4exp");
        herald::server::InferenceServer ppServer(**ppRunner);
        const auto ppResp = ppServer.handleRawRequest(makePostRequest(body));
        expect(ppResp.status == http::StatusCode::Ok, "BF16-projection PP HTTP 200");

        auto tp0                                     = std::make_shared<compute::CpuBackend>();
        auto tp1                                     = std::make_shared<compute::CpuBackend>();
        herald::runner::Qwen4ExpRunnerOptions tpOpts = ppOpts;
        tpOpts.tensorParallel                        = true;
        auto tpRunner                                = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(
            bf16Gguf, std::vector<std::shared_ptr<compute::Backend>> { tp0, tp1 }, tpOpts);
        expect(tpRunner.has_value(), "load BF16-projection TP=2 qwen4exp");
        herald::server::InferenceServer tpServer(**tpRunner);
        const auto tpResp = tpServer.handleRawRequest(makePostRequest(body));
        expect(tpResp.status == http::StatusCode::Ok, "BF16-projection TP=2 HTTP 200");
        const auto ppJson = json::parse(extractBody(ppResp.wireBytes));
        const auto tpJson = json::parse(extractBody(tpResp.wireBytes));
        expect(ppJson.has_value() && tpJson.has_value()
                && ppJson->find("choices")->asArray()[0].find("message")->find("content")->asString()
                    == tpJson->find("choices")->asArray()[0].find("message")->find("content")->asString(),
            "BF16-projection TP=2 matches PP greedy output");
        ppRunner->reset();
        tpRunner->reset();
        expect(ppCpu->liveBufferCount() == 0 && tp0->liveBufferCount() == 0 && tp1->liveBufferCount() == 0,
            "BF16-projection TP=2 frees all buffers");
    }

    // Verify draftless SAM/PLD speculative decoding matches greedy baseline verbatim on qwen4exp (PP and TP=2, REQ-020-01).
    {
        const auto specGguf         = buildSyntheticQwen4ExpGguf(4U, 2U, 4U);
        const std::string specBody  = R"({"model":"qwen4exp-tiny","messages":[{"role":"user","content":"hi hi hi hi hi"}],"temperature":0.0,"max_tokens":10})";
        const std::string specBody2 = R"({"model":"qwen4exp-tiny","messages":[{"role":"user","content":"hi hi hi hi hi"},{"role":"assistant","content":"ok"},{"role":"user","content":"hi hi hi hi hi"}],"temperature":0.0,"max_tokens":6})";

        auto ppCpu = std::make_shared<compute::CpuBackend>();
        herald::runner::Qwen4ExpRunnerOptions ppRefOpts;
        ppRefOpts.maxContextTokens = 128;
        ppRefOpts.enableThinking   = false;
        ppRefOpts.maxPrefillBatch  = 16;
        ppRefOpts.gpuMoeLayers     = 2;
        ppRefOpts.moeThreads       = 1;
        auto ppRef                 = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(specGguf, ppCpu, ppRefOpts);
        expect(ppRef.has_value(), "load qwen4exp PP draftless reference");
        herald::server::InferenceServer ppRefServer(**ppRef);
        const auto ppRefResp = ppRefServer.handleRawRequest(makePostRequest(specBody));
        expect(ppRefResp.status == http::StatusCode::Ok, "qwen4exp PP reference HTTP 200");
        const std::string refText = json::parse(extractBody(ppRefResp.wireBytes))
                                        ->find("choices")
                                        ->asArray()[0]
                                        .find("message")
                                        ->find("content")
                                        ->asString();

        herald::runner::Qwen4ExpRunnerOptions ppSpecOpts = ppRefOpts;
        ppSpecOpts.specConfig                            = speculative::NgramConfig { .kind = speculative::NgramKind::Sam, .n = 2, .m = 8, .minHits = 1, .specK = 4 };
        auto ppSpec                                      = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(specGguf, ppCpu, ppSpecOpts);
        expect(ppSpec.has_value(), "load qwen4exp PP SAM/PLD runner");
        herald::server::InferenceServer ppSpecServer(**ppSpec);
        const auto ppSpecResp = ppSpecServer.handleRawRequest(makePostRequest(specBody));
        expect(ppSpecResp.status == http::StatusCode::Ok, "qwen4exp PP SAM/PLD HTTP 200");
        const std::string ppSpecText = json::parse(extractBody(ppSpecResp.wireBytes))
                                           ->find("choices")
                                           ->asArray()[0]
                                           .find("message")
                                           ->find("content")
                                           ->asString();
        expect(ppSpecText == refText, "qwen4exp PP SAM/PLD matches greedy baseline verbatim");
        const auto ppSpecResp2 = ppSpecServer.handleRawRequest(makePostRequest(specBody2));
        expect(ppSpecResp2.status == http::StatusCode::Ok, "qwen4exp PP SAM/PLD warm prefix cache HTTP 200");
        const auto metricsResp = ppSpecServer.handleRawRequest("GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
        expect(metricsResp.status == http::StatusCode::Ok
                && extractBody(metricsResp.wireBytes).find("herald_spec_drafts_proposed_total") != std::string::npos
                && extractBody(metricsResp.wireBytes).find("herald_spec_drafts_accepted_total") != std::string::npos
                && extractBody(metricsResp.wireBytes).find("herald_spec_drafts_examined_total") != std::string::npos,
            "Prometheus /metrics exposes herald_spec_drafts_* counters");

        auto sTp0                                        = std::make_shared<compute::CpuBackend>();
        auto sTp1                                        = std::make_shared<compute::CpuBackend>();
        herald::runner::Qwen4ExpRunnerOptions tpSpecOpts = ppSpecOpts;
        tpSpecOpts.tensorParallel                        = true;
        auto tpSpec                                      = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(
            specGguf, std::vector<std::shared_ptr<compute::Backend>> { sTp0, sTp1 }, tpSpecOpts);
        expect(tpSpec.has_value(), "load qwen4exp TP=2 SAM/PLD runner");
        herald::server::InferenceServer tpSpecServer(**tpSpec);
        const auto tpSpecResp = tpSpecServer.handleRawRequest(makePostRequest(specBody));
        expect(tpSpecResp.status == http::StatusCode::Ok, "qwen4exp TP=2 SAM/PLD HTTP 200");
        const std::string tpSpecText = json::parse(extractBody(tpSpecResp.wireBytes))
                                           ->find("choices")
                                           ->asArray()[0]
                                           .find("message")
                                           ->find("content")
                                           ->asString();
        expect(tpSpecText == refText, "qwen4exp TP=2 SAM/PLD matches greedy baseline verbatim");
        const auto tpSpecResp2 = tpSpecServer.handleRawRequest(makePostRequest(specBody2));
        expect(tpSpecResp2.status == http::StatusCode::Ok, "qwen4exp TP=2 SAM/PLD warm prefix cache HTTP 200");

        ppRef->reset();
        ppSpec->reset();
        tpSpec->reset();
        expect(ppCpu->liveBufferCount() == 0 && sTp0->liveBufferCount() == 0 && sTp1->liveBufferCount() == 0,
            "qwen4exp draftless SAM/PLD frees all buffers");
    }

    // Verify Qwen4 native chat template formatting (reasoning effort + <tools> + assistant thinking history).
    herald::types::ChatCompletionRequest q4Req;
    q4Req.model           = "qwen4exp-tiny";
    q4Req.reasoningEffort = "low";
    herald::types::ToolDefinition tool;
    tool.type          = "function";
    tool.function.name = "get_weather";
    tool.rawJson       = R"({"type":"function","function":{"name":"get_weather"}})";
    q4Req.tools.push_back(std::move(tool));
    q4Req.messages.push_back(herald::types::ChatMessage { .role = herald::types::MessageRole::User, .content = "hi", .toolCalls = { } });
    herald::types::ChatMessage asst;
    asst.role             = herald::types::MessageRole::Assistant;
    asst.reasoningContent = "checking weather";
    asst.content          = "Sunny";
    q4Req.messages.push_back(std::move(asst));
    q4Req.messages.push_back(herald::types::ChatMessage { .role = herald::types::MessageRole::Tool, .content = "20C", .toolCalls = { } });
    const auto formattedLow = herald::types::formatQwen4ChatPrompt(q4Req, true);
    expect(formattedLow.fullPrompt.find("Reasoning effort is set to low.") != std::string::npos
            && formattedLow.fullPrompt.find("<tools>") != std::string::npos
            && formattedLow.fullPrompt.find("<think>checking weather</think>Sunny") != std::string::npos
            && formattedLow.fullPrompt.find("<|im_start|>tool\n20C\n<|im_end|>\n") != std::string::npos
            && formattedLow.fullPrompt.ends_with("<|im_start|>assistant\n<think>"),
        "formatQwen4ChatPrompt matches Qwen4 chat_template with reasoning_effort=low");
    q4Req.reasoningEffort   = "off";
    const auto formattedOff = herald::types::formatQwen4ChatPrompt(q4Req, false);
    expect(formattedOff.fullPrompt.find("Reasoning effort is set to off.") != std::string::npos
            && formattedOff.fullPrompt.ends_with("<|im_start|>assistant\n<think></think>"),
        "formatQwen4ChatPrompt closes think block when reasoning_effort=off");

    // Verify metadata-driven Qwen3.8 vs Qwen4 ChatML template selection (REQ-019-42).
    SyntheticQwen4Opts q38Opts;
    q38Opts.chatTemplate = "{{ '<tool_response>' }}";
    const auto q38Gguf   = buildSyntheticQwen4ExpGguf(q38Opts);
    const auto q38Runner = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(q38Gguf, std::make_shared<compute::CpuBackend>());
    expect(q38Runner.has_value() && (*q38Runner)->config().usesQwen38ChatTemplate,
        "loadFromBuffer selects Qwen3.8 ChatML for <tool_response> template");

    SyntheticQwen4Opts q4Opts;
    q4Opts.chatTemplate = "{{ '<|im_start|>tool' }}";
    const auto q4Gguf   = buildSyntheticQwen4ExpGguf(q4Opts);
    const auto q4Runner = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(q4Gguf, std::make_shared<compute::CpuBackend>());
    expect(q4Runner.has_value() && !(*q4Runner)->config().usesQwen38ChatTemplate,
        "loadFromBuffer selects native Qwen4 ChatML for <|im_start|>tool template");
}

/// @brief Verifies native Qwen4 `blk.2` MTP speculative decoding parity across PP, TP=2, prefix cache, and stochastic mode (`REQ-019-01`).
/// @throws None (aborts via `expect` on assertion failure).
/// @satisfies REQ-019-07
void testQwen4ExpMtpEquivalence()
{
    const auto mtpGguf           = buildSyntheticQwen4ExpGguf(4U, 2U, 4U, true);
    const std::string bodyGreedy = R"({"model":"qwen4exp-mtp","messages":[{"role":"user","content":"hi ok"}],"max_tokens":8,"temperature":0.0})";
    const std::string bodyWarm   = R"({"model":"qwen4exp-mtp","messages":[{"role":"user","content":"hi ok hi"}],"max_tokens":6,"temperature":0.0})";
    const std::string bodyStoch  = R"({"model":"qwen4exp-mtp","messages":[{"role":"user","content":"hi ok"}],"max_tokens":6,"temperature":0.7,"seed":42})";

    auto refCpu = std::make_shared<compute::CpuBackend>();
    herald::runner::Qwen4ExpRunnerOptions refOpts;
    refOpts.maxContextTokens = 64;
    refOpts.prefixCacheSlots = 0;
    refOpts.enableMtp        = false;
    auto refRunner           = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(mtpGguf, refCpu, refOpts);
    expect(refRunner.has_value() && !(*refRunner)->mtpActive(), "load qwen4exp MTP ref runner (disabled)");
    herald::server::InferenceServer refServer(**refRunner);
    const auto refResp = refServer.handleRawRequest(makePostRequest(bodyGreedy));
    expect(refResp.status == http::StatusCode::Ok, "qwen4exp MTP ref HTTP 200");
    const std::string refText = json::parse(extractBody(refResp.wireBytes))
                                    ->find("choices")
                                    ->asArray()[0]
                                    .find("message")
                                    ->find("content")
                                    ->asString();
    const auto refWarmResp    = refServer.handleRawRequest(makePostRequest(bodyWarm));
    expect(refWarmResp.status == http::StatusCode::Ok, "qwen4exp MTP ref warm HTTP 200");
    const std::string refWarmText = json::parse(extractBody(refWarmResp.wireBytes))
                                        ->find("choices")
                                        ->asArray()[0]
                                        .find("message")
                                        ->find("content")
                                        ->asString();

    // 1. PP greedy + prefix cache + stochastic
    auto ppCpu = std::make_shared<compute::CpuBackend>();
    herald::runner::Qwen4ExpRunnerOptions ppOpts;
    ppOpts.maxContextTokens = 64;
    ppOpts.prefixCacheSlots = 4;
    ppOpts.enableMtp        = true;
    ppOpts.mtpDraftTokens   = 2;
    auto ppRunner           = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(mtpGguf, ppCpu, ppOpts);
    expect(ppRunner.has_value() && (*ppRunner)->mtpActive(), "load qwen4exp PP MTP runner");
    herald::server::InferenceServer ppServer(**ppRunner);
    const auto ppResp = ppServer.handleRawRequest(makePostRequest(bodyGreedy));
    expect(ppResp.status == http::StatusCode::Ok, "qwen4exp PP MTP greedy HTTP 200");
    const std::string ppText = json::parse(extractBody(ppResp.wireBytes))
                                   ->find("choices")
                                   ->asArray()[0]
                                   .find("message")
                                   ->find("content")
                                   ->asString();
    expect(ppText == refText, "qwen4exp PP MTP greedy matches baseline verbatim");
    expect((*ppRunner)->lastMtpStats().draftsProposed > 0, "qwen4exp PP MTP proposed drafts > 0");

    // Regression: kvGrow with small step forces ensureKvCapacity() copyBuffer reallocations.
    auto growCpu = std::make_shared<compute::CpuBackend>();
    herald::runner::Qwen4ExpRunnerOptions growOpts;
    growOpts.maxContextTokens = 64;
    growOpts.kvGrow           = true;
    growOpts.kvGrowStep       = 4;
    growOpts.prefixCacheSlots = 0;
    growOpts.enableMtp        = false;
    auto growRunner           = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(mtpGguf, growCpu, growOpts);
    expect(growRunner.has_value(), "load qwen4exp kvGrow regression runner");
    herald::server::InferenceServer growServer(**growRunner);
    const auto growResp = growServer.handleRawRequest(makePostRequest(bodyGreedy));
    expect(growResp.status == http::StatusCode::Ok, "qwen4exp kvGrow regression HTTP 200");
    const std::string growText = json::parse(extractBody(growResp.wireBytes))
                                     ->find("choices")
                                     ->asArray()[0]
                                     .find("message")
                                     ->find("content")
                                     ->asString();
    expect(growText == refText, "qwen4exp kvGrow greedy matches non-growing baseline verbatim");
    const auto ppWarmResp = ppServer.handleRawRequest(makePostRequest(bodyWarm));
    expect(ppWarmResp.status == http::StatusCode::Ok, "qwen4exp PP MTP warm prefix HTTP 200");
    const std::string ppWarmText = json::parse(extractBody(ppWarmResp.wireBytes))
                                       ->find("choices")
                                       ->asArray()[0]
                                       .find("message")
                                       ->find("content")
                                       ->asString();
    expect(ppWarmText == refWarmText, "qwen4exp PP MTP warm prefix matches baseline verbatim");
    const auto ppStochResp = ppServer.handleRawRequest(makePostRequest(bodyStoch));
    expect(ppStochResp.status == http::StatusCode::Ok, "qwen4exp PP MTP stochastic HTTP 200");
    expect((*ppRunner)->telemetrySnapshot().mtpDraftsProposedTotal > 0, "qwen4exp PP MTP telemetry proposed > 0");

    // 2. TP=2 greedy + prefix cache
    auto tp0                                     = std::make_shared<compute::CpuBackend>();
    auto tp1                                     = std::make_shared<compute::CpuBackend>();
    herald::runner::Qwen4ExpRunnerOptions tpOpts = ppOpts;
    tpOpts.gpuMoeLayers                          = 2;
    tpOpts.tensorParallel                        = true;
    auto tpRunner                                = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(
        mtpGguf, std::vector<std::shared_ptr<compute::Backend>> { tp0, tp1 }, tpOpts);
    expect(tpRunner.has_value() && (*tpRunner)->mtpActive(), "load qwen4exp TP=2 MTP runner");
    herald::server::InferenceServer tpServer(**tpRunner);
    const auto tpResp = tpServer.handleRawRequest(makePostRequest(bodyGreedy));
    expect(tpResp.status == http::StatusCode::Ok, "qwen4exp TP=2 MTP greedy HTTP 200");
    const std::string tpText = json::parse(extractBody(tpResp.wireBytes))
                                   ->find("choices")
                                   ->asArray()[0]
                                   .find("message")
                                   ->find("content")
                                   ->asString();
    expect(tpText == refText, "qwen4exp TP=2 MTP greedy matches baseline verbatim");
    expect((*tpRunner)->lastMtpStats().draftsProposed > 0, "qwen4exp TP=2 MTP proposed drafts > 0");
    const auto tpWarmResp = tpServer.handleRawRequest(makePostRequest(bodyWarm));
    expect(tpWarmResp.status == http::StatusCode::Ok, "qwen4exp TP=2 MTP warm prefix HTTP 200");
    const std::string tpWarmText = json::parse(extractBody(tpWarmResp.wireBytes))
                                       ->find("choices")
                                       ->asArray()[0]
                                       .find("message")
                                       ->find("content")
                                       ->asString();
    expect(tpWarmText == refWarmText, "qwen4exp TP=2 MTP warm prefix matches baseline verbatim");

    refRunner->reset();
    ppRunner->reset();
    tpRunner->reset();
    expect(refCpu->liveBufferCount() == 0 && ppCpu->liveBufferCount() == 0
            && tp0->liveBufferCount() == 0 && tp1->liveBufferCount() == 0,
        "qwen4exp MTP frees all buffers with zero leaks");
}

/// @brief Verifies Qwen4 QSA sparse FlashAttention across PP, TP=2, warm prefix cache, and zero leaks (`REQ-019-01`).
/// @throws None (aborts via `expect` on assertion failure).
/// @satisfies REQ-019-04
void testQwen4ExpQsaSparseAttention()
{
    const auto qsaGguf      = buildSyntheticQwen4ExpGguf(4U, 2U, 4U, false, true);
    const std::string body  = R"({"model":"qwen4exp-qsa","messages":[{"role":"user","content":"hi ok hi ok hi ok"}],"max_tokens":6,"temperature":0.0})";
    const std::string body2 = R"({"model":"qwen4exp-qsa","messages":[{"role":"user","content":"hi ok hi ok hi ok hi"}],"max_tokens":4,"temperature":0.0})";

    auto ppCpu = std::make_shared<compute::CpuBackend>();
    herald::runner::Qwen4ExpRunnerOptions ppOpts;
    ppOpts.maxContextTokens = 128;
    ppOpts.prefixCacheSlots = 4;
    ppOpts.enableQsa        = true;
    ppOpts.enableMtp        = false;
    auto ppRunner           = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(qsaGguf, ppCpu, ppOpts);
    expect(ppRunner.has_value() && (*ppRunner)->qsaActive(), "load qwen4exp PP QSA runner");
    herald::server::InferenceServer ppServer(**ppRunner);
    const auto ppResp = ppServer.handleRawRequest(makePostRequest(body));
    expect(ppResp.status == http::StatusCode::Ok, "qwen4exp PP QSA HTTP 200");
    const std::string ppText = json::parse(extractBody(ppResp.wireBytes))
                                   ->find("choices")
                                   ->asArray()[0]
                                   .find("message")
                                   ->find("content")
                                   ->asString();
    const auto ppResp2       = ppServer.handleRawRequest(makePostRequest(body2));
    expect(ppResp2.status == http::StatusCode::Ok, "qwen4exp PP QSA warm prefix HTTP 200");

    auto tp0                                     = std::make_shared<compute::CpuBackend>();
    auto tp1                                     = std::make_shared<compute::CpuBackend>();
    herald::runner::Qwen4ExpRunnerOptions tpOpts = ppOpts;
    tpOpts.gpuMoeLayers                          = 2;
    tpOpts.tensorParallel                        = true;
    auto tpRunner                                = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(
        qsaGguf, std::vector<std::shared_ptr<compute::Backend>> { tp0, tp1 }, tpOpts);
    expect(tpRunner.has_value() && (*tpRunner)->qsaActive(), "load qwen4exp TP=2 QSA runner");
    herald::server::InferenceServer tpServer(**tpRunner);
    const auto tpResp = tpServer.handleRawRequest(makePostRequest(body));
    expect(tpResp.status == http::StatusCode::Ok, "qwen4exp TP=2 QSA HTTP 200");
    const std::string tpText = json::parse(extractBody(tpResp.wireBytes))
                                   ->find("choices")
                                   ->asArray()[0]
                                   .find("message")
                                   ->find("content")
                                   ->asString();
    expect(tpText == ppText, "qwen4exp TP=2 QSA matches PP greedy output verbatim");
    const auto tpResp2 = tpServer.handleRawRequest(makePostRequest(body2));
    expect(tpResp2.status == http::StatusCode::Ok, "qwen4exp TP=2 QSA warm prefix HTTP 200");

    ppRunner->reset();
    tpRunner->reset();
    expect(ppCpu->liveBufferCount() == 0 && tp0->liveBufferCount() == 0 && tp1->liveBufferCount() == 0,
        "qwen4exp QSA frees all buffers with zero leaks");
}

/// @brief Verifies overflow-safe proportional multi-GPU layer placement at multi-GiB scales (`REQ-008`, `REQ-019-01`).
/// @details Guards against 64-bit unsigned multiplication overflow when `effBudget[d] * totalLayerBytes`
///          or `budget[d] * totalDense` exceeds `SIZE_MAX`, and checks 3-GPU share re-evaluation inside
///          the device-advance loop.
/// @throws None (aborts via `expect` on assertion failure).
/// @satisfies REQ-019-08
void testPipelineLayerPlacementOverflow()
{
    constexpr std::size_t miB = 1024ULL * 1024ULL;
    constexpr std::size_t giB = 1024ULL * miB;

    // 1. Dual 16 GiB full-fit repro: 11 GiB * 21 GiB > UINT64_MAX.
    {
        const std::vector<std::size_t> budgets { 11ULL * giB, 14ULL * giB };
        const std::vector<std::size_t> dense(40, 75ULL * miB);
        const std::vector<std::size_t> moe(40, 450ULL * miB);
        const std::vector<bool> moeSupported(40, true);
        const std::size_t outputBytes = 1ULL * giB;
        const auto plan               = herald::runner::planPipelineLayerPlacement(herald::runner::PipelinePlacementInput {
            .deviceBudgets      = budgets,
            .denseBytes         = dense,
            .moeBytes           = moe,
            .moeSupported       = &moeSupported,
            .outputBytes        = outputBytes,
            .targetGpuMoeLayers = 40,
            .explicitMoeCount   = false });

        expect(plan.layerDevice.size() == 40 && plan.wantMoeOnDevice.size() == 40, "dual-GPU plan covers 40 layers");
        expect(plan.outputDeviceIdx == 1, "dual-GPU output resides on last GPU");
        std::size_t count0 = 0;
        std::size_t count1 = 0;
        std::array<std::size_t, 2> used { 0, 0 };
        for (std::size_t i = 0; i < 40; ++i) {
            expect(plan.wantMoeOnDevice[i], "dual-GPU full-fit enables MoE on all 40 layers");
            const std::size_t d = plan.layerDevice[i];
            expect(d < 2, "dual-GPU device index in range");
            if (d == 0)
                ++count0;
            else
                ++count1;
            used[d] += dense[i] + moe[i];
        }
        used[plan.outputDeviceIdx] += outputBytes;
        expect(count0 >= 16 && count0 <= 20, "dual-GPU 0 receives proportional 16..20 layers");
        expect(count1 >= 20 && count1 <= 24, "dual-GPU 1 receives proportional 20..24 layers");
        expect(count0 + count1 == 40, "dual-GPU layer counts sum to 40");
        expect(used[0] <= budgets[0] && used[1] <= budgets[1], "dual-GPU usage stays within free-VRAM budgets");
    }

    // 2. 3-GPU full-fit proportional split verifying share re-evaluation on curDev advance.
    {
        const std::vector<std::size_t> budgets { 10ULL * giB, 16ULL * giB, 16ULL * giB };
        const std::vector<std::size_t> dense(40, 75ULL * miB);
        const std::vector<std::size_t> moe(40, 450ULL * miB);
        const std::vector<bool> moeSupported(40, true);
        const std::size_t outputBytes = 1ULL * giB;
        const auto plan               = herald::runner::planPipelineLayerPlacement(herald::runner::PipelinePlacementInput {
            .deviceBudgets      = budgets,
            .denseBytes         = dense,
            .moeBytes           = moe,
            .moeSupported       = &moeSupported,
            .outputBytes        = outputBytes,
            .targetGpuMoeLayers = 40,
            .explicitMoeCount   = false });

        expect(plan.outputDeviceIdx == 2, "tri-GPU output resides on last GPU");
        std::array<std::size_t, 3> counts { 0, 0, 0 };
        std::array<std::size_t, 3> used { 0, 0, 0 };
        for (std::size_t i = 0; i < 40; ++i) {
            expect(plan.wantMoeOnDevice[i], "tri-GPU full-fit enables MoE on all 40 layers");
            const std::size_t d = plan.layerDevice[i];
            expect(d < 3, "tri-GPU device index in range");
            ++counts[d];
            used[d] += dense[i] + moe[i];
        }
        used[plan.outputDeviceIdx] += outputBytes;
        expect(counts[0] > 0 && counts[1] > 0 && counts[2] > 0, "tri-GPU assigns layers to all 3 devices");
        expect(counts[0] < counts[1], "tri-GPU 10 GiB device receives fewer layers than 16 GiB device");
        expect(counts[0] + counts[1] + counts[2] == 40, "tri-GPU layer counts sum to 40");
        expect(used[0] <= budgets[0] && used[1] <= budgets[1] && used[2] <= budgets[2],
            "tri-GPU usage stays within free-VRAM budgets");
    }

    // 3. Exceeds-VRAM else-branch overflow repro: 12 GiB * 7 GiB > UINT64_MAX.
    {
        const std::vector<std::size_t> budgets { 12ULL * giB, 16ULL * giB };
        const std::vector<std::size_t> dense(40, 150ULL * miB);
        const std::vector<std::size_t> moe(40, 800ULL * miB);
        const std::vector<bool> moeSupported(40, true);
        const std::size_t outputBytes = 1ULL * giB;
        const auto plan               = herald::runner::planPipelineLayerPlacement(herald::runner::PipelinePlacementInput {
            .deviceBudgets      = budgets,
            .denseBytes         = dense,
            .moeBytes           = moe,
            .moeSupported       = &moeSupported,
            .outputBytes        = outputBytes,
            .targetGpuMoeLayers = 40,
            .explicitMoeCount   = false });

        std::size_t count0 = 0;
        std::size_t count1 = 0;
        std::array<std::size_t, 2> used { 0, 0 };
        for (std::size_t i = 0; i < 40; ++i) {
            const std::size_t d = plan.layerDevice[i];
            expect(d < 2, "overflow-branch device index in range");
            if (d == 0)
                ++count0;
            else
                ++count1;
            used[d] += dense[i] + (plan.wantMoeOnDevice[i] ? moe[i] : 0);
        }
        used[plan.outputDeviceIdx] += outputBytes;
        expect(count0 >= 15 && count0 <= 20, "overflow-branch GPU 0 receives proportional 15..20 dense layers");
        expect(count1 >= 20 && count1 <= 25, "overflow-branch GPU 1 receives proportional 20..25 dense layers");
        expect(count0 + count1 == 40, "overflow-branch layer counts sum to 40");
        expect(used[0] <= budgets[0] && used[1] <= budgets[1],
            "overflow-branch usage stays within free-VRAM budgets");
    }
}

/// @brief Verifies asymmetric dual-GPU PCIe spill keeps slow-PCIe stage VRAM-resident (`REQ-019-36`).
/// @throws None (aborts via `expect` on assertion failure).
/// @satisfies REQ-019-36
void testAsymmetricPcieSpillPlacement()
{
    constexpr std::size_t miB = 1024ULL * 1024ULL;
    constexpr std::size_t giB = 1024ULL * miB;
    const std::vector<std::size_t> budgets { 12ULL * giB, 15ULL * giB };
    const std::vector<double> pcieBw { 31.5, 3.9 };
    const std::vector<std::size_t> dense(48, 72ULL * miB);
    std::vector<std::size_t> moe(48, 500ULL * miB);
    moe[2] = 370ULL * miB;
    moe[7] = 370ULL * miB;
    const std::vector<bool> moeSupported(48, true);
    const std::size_t outputBytes = 574ULL * miB;
    const auto plan               = herald::runner::planPipelineLayerPlacement(herald::runner::PipelinePlacementInput {
        .deviceBudgets      = budgets,
        .denseBytes         = dense,
        .moeBytes           = moe,
        .moeSupported       = &moeSupported,
        .outputBytes        = outputBytes,
        .targetGpuMoeLayers = 48,
        .explicitMoeCount   = false,
        .devicePcieBwGBps   = pcieBw });
    expect(plan.outputDeviceIdx == 1U, "asymmetric spill keeps output on stage 1");
    std::size_t stage1Spilled = 0U;
    std::size_t stage0Spilled = 0U;
    std::size_t used0         = 0U;
    for (std::size_t i = 0U; i < 48U; ++i) {
        if (plan.layerDevice[i] == 1U) {
            stage1Spilled += plan.wantMoeOnDevice[i] ? 0U : 1U;
        } else {
            stage0Spilled += plan.wantMoeOnDevice[i] ? 0U : 1U;
            used0 += dense[i] + (plan.wantMoeOnDevice[i] ? moe[i] : 0U);
        }
    }
    expect(stage1Spilled == 0U, "slow-PCIe stage 1 has zero spilled MoE layers");
    expect((stage0Spilled > 0U) && (!plan.wantMoeOnDevice[2]) && (!plan.wantMoeOnDevice[7]),
        "smallest MoE layers spill on fast-PCIe stage 0");
    expect((used0 + (320ULL * miB)) <= budgets[0],
        "spilling stage 0 reserves 320 MiB VRAM for async cold staging");
}

/// @brief Verifies tiered grouped MoE dispatch matches resident execution across dedup and WMMA sizes (`REQ-019-37`).
/// @throws None (aborts via `expect` on assertion failure).
/// @satisfies REQ-019-37
void testTieredGroupedMoePrefill()
{
    compute::CpuBackend cpu;
    constexpr std::size_t numExperts = 8;
    constexpr std::size_t rows       = 64;
    constexpr std::size_t cols       = 256;
    constexpr std::size_t topK       = 2;
    const std::vector<std::int32_t> coldRemap { -1, -2, -3, -4, -5, -6, -7, -8 };
    const std::size_t wBytes = numExperts * rows * (cols / 256) * sizeof(gguf::BlockQ4K);
    std::vector<std::byte> weights(wBytes);
    for (std::size_t i = 0; i < wBytes; ++i) {
        weights[i] = static_cast<std::byte>((i * 29U + 7U) & 0xFFU);
    }
    for (std::size_t off = 0; off < wBytes; off += sizeof(gguf::BlockQ4K)) {
        const std::uint16_t d    = 0x3800U;
        const std::uint16_t dmin = 0x2C00U;
        std::memcpy(weights.data() + off, &d, sizeof(d));
        std::memcpy(weights.data() + off + 2U, &dmin, sizeof(dmin));
    }
    auto wBuf  = *cpu.allocate(wBytes);
    auto rmBuf = *cpu.allocate(coldRemap.size() * sizeof(std::int32_t));
    expect(cpu.upload(wBuf, weights).has_value()
            && cpu.upload(rmBuf, std::as_bytes(std::span(coldRemap))).has_value(),
        "upload tiered grouped prefill test weights");
    for (const std::size_t batch : { std::size_t { 4 }, std::size_t { 32 } }) {
        const std::size_t active = batch * topK;
        std::vector<float> x(batch * cols);
        std::vector<std::uint32_t> ids(active);
        for (std::size_t i = 0; i < x.size(); ++i) {
            x[i] = 0.05F * std::sin(static_cast<float>(i) * 0.11F);
        }
        for (std::size_t k = 0; k < active; ++k) {
            ids[k] = static_cast<std::uint32_t>(k % numExperts);
        }
        auto xBuf   = *cpu.allocate(x.size() * sizeof(float));
        auto idBuf  = *cpu.allocate(active * sizeof(std::uint32_t));
        auto offBuf = *cpu.allocate((numExperts + 1) * sizeof(std::uint32_t));
        auto slBuf  = *cpu.allocate(active * sizeof(std::uint32_t));
        auto refOut = *cpu.allocate(active * rows * sizeof(float));
        auto trOut  = *cpu.allocate(active * rows * sizeof(float));
        expect(cpu.upload(xBuf, std::as_bytes(std::span(x))).has_value()
                && cpu.upload(idBuf, std::as_bytes(std::span(ids))).has_value()
                && cpu.moeBuildExpertSchedule(offBuf, slBuf, idBuf, active, numExperts).has_value(),
            "upload tiered grouped prefill inputs");
        expect(cpu.moeGroupedFusedSwiGlu({ refOut, wBuf, wBuf, gguf::TensorType::Q4_K, xBuf, idBuf, offBuf, slBuf, rows, cols, numExperts, active, topK }).has_value()
                && cpu.moeGroupedFusedSwiGlu({ trOut, wBuf, wBuf, gguf::TensorType::Q4_K, xBuf, idBuf, offBuf, slBuf, rows, cols, numExperts, active, topK, wBuf, wBuf, rmBuf }).has_value(),
            "tiered grouped SwiGLU dispatch ok");
        std::vector<float> ref(active * rows);
        std::vector<float> got(active * rows);
        expect(cpu.download(refOut, std::as_writable_bytes(std::span(ref))).has_value()
                && cpu.download(trOut, std::as_writable_bytes(std::span(got))).has_value(),
            "download tiered grouped SwiGLU outputs");
        for (std::size_t i = 0; i < ref.size(); ++i) {
            expect(std::fabs(ref[i] - got[i]) <= 1e-6F, "tiered grouped SwiGLU parity");
        }
        expect(cpu.moeGroupedMatMul({ refOut, wBuf, gguf::TensorType::Q4_K, xBuf, idBuf, offBuf, slBuf, rows, cols, numExperts, active, topK }).has_value()
                && cpu.moeGroupedMatMul({ trOut, wBuf, gguf::TensorType::Q4_K, xBuf, idBuf, offBuf, slBuf, rows, cols, numExperts, active, topK, wBuf, rmBuf }).has_value(),
            "tiered grouped matmul dispatch ok");
        expect(cpu.download(refOut, std::as_writable_bytes(std::span(ref))).has_value()
                && cpu.download(trOut, std::as_writable_bytes(std::span(got))).has_value(),
            "download tiered grouped matmul outputs");
        for (std::size_t i = 0; i < ref.size(); ++i) {
            expect(std::fabs(ref[i] - got[i]) <= 1e-6F, "tiered grouped matmul parity");
        }
        for (const compute::BufferId id : { xBuf, idBuf, offBuf, slBuf, refOut, trOut }) {
            (void)cpu.free(id);
        }
    }
    (void)cpu.free(wBuf);
    (void)cpu.free(rmBuf);
}

/// @brief Check independent ring growth and reject a failed expert transfer.
/// @details REQ-019-16. Scale the 144 to 176 MiB transition down to bytes on the CPU backend.
/// @throws std::bad_alloc If the test backend cannot allocate memory.
/// @satisfies REQ-019-16
void testExpertStaging()
{
    compute::CpuBackend cpu;
    std::array<compute::BufferId, 2> slots { compute::invalidBufferId, compute::invalidBufferId };
    for (std::size_t layer = 30; layer < 34; ++layer) {
        const std::size_t bytes = layer < 32 ? 144U : 176U;
        auto& slot              = slots[layer % 2];
        herald::runner::ensureStagingSlot(cpu, slot, bytes);
        expect(cpu.bufferSize(slot).value_or(0) >= bytes, "independent expert ring capacity");
    }
    const auto src   = *cpu.allocate(176);
    const auto down  = *cpu.allocate(176);
    const auto small = *cpu.allocate(144);
    const std::array<compute::BufferId, 3> inputs { src, src, src };
    const std::array<std::size_t, 3> sizes { 176, 176, 176 };
    std::array<compute::BufferId, 3> outputs { slots[0], slots[1], down };
    expect(herald::runner::copyStagedExperts(cpu, outputs, inputs, sizes).has_value(), "expert triplet fits");
    for (auto& output : outputs) {
        const auto saved  = output;
        output            = small;
        const auto copied = herald::runner::copyStagedExperts(cpu, outputs, inputs, sizes);
        expect(!copied && copied.error() == compute::ErrorCode::OutOfBounds, "reject short expert staging slot");
        output = saved;
    }
}

/// @brief Check that host MoE fallback disables prefill overlap.
/// @details REQ-019-08 uses two synthetic devices with one unallocated expert layer.
/// @throws std::bad_alloc if synthetic weights or buffers cannot be allocated.
/// @satisfies REQ-019-08
void testQwen4ExpSpillPlacement()
{
    const auto gguf = buildSyntheticQwen4ExpGguf();
    auto d0         = std::make_shared<compute::CpuBackend>();
    auto d1         = std::make_shared<compute::CpuBackend>();
    herald::runner::Qwen4ExpRunnerOptions ppOpts;
    ppOpts.gpuMoeLayers = 1;
    auto spill          = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(
        gguf, std::vector<std::shared_ptr<compute::Backend>> { d0, d1 }, ppOpts);
    expect(spill && (*spill)->placementSummary().contains("device_moe_layers=1/2")
            && (*spill)->placementSummary().contains("prefill_pipeline=ineligible"),
        "one host expert layer excludes pipeline overlap");
    expect((*spill)->placementSummary().contains("reason=layer_placement"), "host fallback reports placement reason");
}

/// @brief Check exact candidate order on uneven vocabulary partitions.
/// @details REQ-019-20 covers ties across the cut, local truncation, temperature scaling and a failed peer.
/// @throws std::bad_alloc if CPU scratch allocation fails.
/// @satisfies REQ-019-20
void testPartitionCandidates()
{
    using Ops = herald::runner::DecodeOps;
    Ops::DeviceSlot out;
    Ops::DeviceSlot peer;
    peer.tailLogits.resize(3);
    const std::array<float, 8> scores { 2, -1, 3, 2, 1, 3, 5, 2 };
    constexpr std::size_t cut = 5;
    for (auto* slot : { &out, &peer }) {
        slot->backend     = std::make_shared<compute::CpuBackend>();
        const auto rows   = (slot == &out) ? std::span(scores).first(cut) : std::span(scores).subspan(cut);
        slot->bufLogits   = slot->backend->allocate(rows.size_bytes()).value();
        slot->bufTopKVals = slot->backend->allocate(rows.size_bytes()).value();
        slot->bufTopKIds  = slot->backend->allocate(rows.size_bytes()).value();
        expect(slot->backend->upload(slot->bufLogits, std::as_bytes(rows)).has_value(), "upload candidate rows");
    }
    const std::array<std::uint32_t, 8> order { 6, 2, 5, 0, 3, 7, 4, 1 };
    for (std::size_t k = 1; k <= scores.size(); ++k) {
        const auto result = Ops::gatherPartitionTopK(out, peer, cut, k, 0.7F);
        expect(result && (result->size() == k), "merge bounded candidates");
        for (std::size_t i = 0; i < k; ++i) {
            expect((*result)[i] == herald::runner::LogitPair { scores[order[i]] / 0.7F, order[i] }, "global candidate order and exact scaling");
        }
    }
    expect(!Ops::gatherPartitionTopK(out, peer, cut, 0, 1.0F), "reject empty selection");
    expect(!Ops::gatherPartitionTopK(out, peer, cut, 257, 1.0F), "reject excessive selection");
    expect(peer.backend->free(peer.bufLogits).has_value(), "release peer rows");
    expect(!Ops::gatherPartitionTopK(out, peer, cut, 2, 1.0F), "reject failed peer selection");
    expect(out.backend->free(out.bufLogits).has_value(), "release output rows");
    for (auto* slot : { &out, &peer }) {
        expect(slot->backend->free(slot->bufTopKVals).has_value(), "release candidate scores");
        expect(slot->backend->free(slot->bufTopKIds).has_value(), "release candidate indices");
    }
}

/// @brief Check penalty history without changing the generated sequence.
/// @details REQ-019-21 excludes inactive penalties and retains the first occurrence of each penalised token.
/// @throws std::bad_alloc if history allocation fails.
/// @satisfies REQ-019-21
void testPenaltyHistory()
{
    herald::runner::DecodeOps::SessionCtx ctx;
    ctx.trackPenalty(2);
    expect(ctx.uniqueSeenSet.empty() && ctx.uniqueSeenIds.empty(), "skip disabled penalty history");
    ctx.hasPenaltiesReq = true;
    ctx.trackPenalty(2);
    ctx.trackPenalty(2);
    ctx.trackPenalty(1);
    expect(ctx.uniqueSeenIds == std::vector<std::uint32_t> { 2, 1 }, "preserve distinct tokens in generation order");
}

/// @brief Verify bounded read-ahead, early stops and reuse across a short tail.
/// @details `REQ-019-30` protects runtime memory even when headroom falls after the first read.
/// @throws None (terminates the test process on failure).
/// @satisfies REQ-019-30
void testEmbeddingReadAhead()
{
    using Ops                       = herald::runner::RunnerInitOps;
    constexpr std::size_t block     = 32ULL * 1024ULL * 1024ULL;
    constexpr std::size_t threshold = 10ULL * 1024ULL * 1024ULL * 1024ULL + 2U * block;
    std::size_t freeBytes           = threshold - 1U;
    const auto available            = [&]() noexcept { return freeBytes; };
    std::size_t calls               = 0U;
    const std::byte* base           = nullptr;
    const auto read                 = [&](std::size_t offset, std::span<std::byte> dst) noexcept {
        expect(offset == calls * block, "visit each embedding block once");
        expect(dst.size() == (calls == 0U ? block : 3U), "bound the last read");
        if (calls == 0U) {
            base = dst.data();
        }
        expect(base == dst.data(), "reuse one host buffer");
        ++calls;
        return true;
    };
    Ops::warmEmbeddingCache(block + 3U, available, read);
    expect(calls == 0U, "skip read-ahead below the threshold");
    freeBytes = threshold;
    Ops::warmEmbeddingCache(0U, available, read);
    Ops::warmEmbeddingCache(block + 3U, available, read);
    expect(calls == 2U, "read the exact tail at the threshold");
    calls = 0U;
    Ops::warmEmbeddingCache(block + 3U, available, [&](std::size_t offset, std::span<std::byte> dst) noexcept {
        freeBytes = 0U;
        return read(offset, dst);
    });
    expect(calls == 1U, "recheck memory before continuing");
    freeBytes = threshold;
    calls     = 0U;
    Ops::warmEmbeddingCache(block + 3U, available, [&](std::size_t, std::span<std::byte>) noexcept {
        ++calls;
        return false;
    });
    expect(calls == 1U, "stop after read failure");
}

/// @brief Exercise positional reads on a real GGUF v3 range crossing two stripe boundaries.
/// @details `REQ-019-27` and `REQ-019-28` preserve all bytes, including the final scalar.
/// @throws std::bad_alloc if test data allocation fails.
/// @satisfies REQ-019-28
void testFileWeightStripes()
{
    using Ops                   = herald::runner::RunnerInitOps;
    constexpr std::size_t count = 2U * 1024U * 1024U + 1U;
    std::vector<std::byte> file;
    appendLe<std::uint32_t>(file, 0x46554747U);
    appendLe<std::uint32_t>(file, 3U);
    appendLe<std::uint64_t>(file, 1U);
    appendLe<std::uint64_t>(file, 0U);
    appendGgufStr(file, "weight");
    appendLe<std::uint32_t>(file, 1U);
    appendLe<std::uint64_t>(file, count);
    appendLe<std::uint32_t>(file, 0U);
    appendLe<std::uint64_t>(file, 0U);
    const std::size_t offset = (file.size() + 31U) & ~std::size_t { 31U };
    file.resize(offset + count * sizeof(float));
    for (std::size_t i = offset; i < file.size(); ++i) {
        file[i] = static_cast<std::byte>(i % 251U);
    }
    char path[]  = "/tmp/herald-weight-XXXXXX";
    const int fd = ::mkstemp(path);
    expect(fd >= 0, "create private weight fixture");
    const ssize_t written                                          = ::write(fd, file.data(), file.size());
    const std::expected<gguf::ShardedModel, gguf::ErrorCode> model = gguf::ShardedModel::open(path);
    (void)::close(fd);
    (void)::unlink(path);
    expect(written == static_cast<ssize_t>(file.size()) && model.has_value(), "open weight fixture");
    const std::optional<gguf::TensorRef> ref = model->findTensor("weight");
    expect(ref && (ref->data.size() == file.size() - offset), "validate file extent");
    const std::unique_ptr<const std::byte[]> staged = Ops::stageExpertWeight(ref->data.size(), std::numeric_limits<std::size_t>::max(), [&](std::span<std::byte> dst) noexcept {
        return Ops::readWeightStripes(*model, *ref, dst);
    });
    expect(staged && std::equal(file.begin() + static_cast<std::ptrdiff_t>(offset), file.end(), staged.get()), "reassemble file bytes in source order");
}

/// @brief Check parallel mapped fallback, a short final stripe and extent rejection.
/// @details `REQ-019-28` keeps the entire destination inside the supplied range.
/// @throws std::bad_alloc if the synthetic model or test vectors cannot be allocated.
/// @satisfies REQ-019-28
void testWeightStripes()
{
    using Ops                                                      = herald::runner::RunnerInitOps;
    const std::vector<std::byte> bytes                             = buildSyntheticQwen35Gguf();
    const std::expected<gguf::ShardedModel, gguf::ErrorCode> model = gguf::ShardedModel::fromSingleBuffer(bytes);
    expect(model.has_value(), "in-memory model for mapped fallback");
    constexpr std::size_t stripe = 4U * 1024U * 1024U;
    std::vector<std::byte> input(2U * stripe + 3U, std::byte { 0x81 });
    input[stripe - 1U] = std::byte { 0x42 };
    input[stripe]      = std::byte { 0xff };
    input.back()       = std::byte { 0x34 };
    std::vector<std::byte> output(input.size() + 2U);
    const gguf::TensorRef ref { .data = input };
    expect(!Ops::readWeightStripes(*model, ref, output), "reject oversized destination");
    expect(!Ops::readWeightStripes(*model, ref, std::span(output).first(input.size() - 1U)), "reject undersized destination");
    expect(Ops::readWeightStripes(*model, ref, std::span(output).subspan(1U, input.size())), "complete striped read");
    expect(output.front() == std::byte { } && output.back() == std::byte { }, "preserve both sentinels");
    expect(std::equal(input.begin(), input.end(), output.begin() + 1), "join all readers before publication");
}

/// @brief Verify exact expert uploads and rejection of incomplete reads.
/// @details `REQ-019-27` retains the original source below the host reserve.
/// @throws None (terminates the test process on failure).
/// @satisfies REQ-019-27
void testExpertWeightStaging()
{
    using Ops                     = herald::runner::RunnerInitOps;
    constexpr std::size_t reserve = 8ULL * 1024ULL * 1024ULL * 1024ULL;
    constexpr std::size_t limit   = 256ULL * 1024ULL * 1024ULL;
    constexpr std::array<std::byte, 3> expected { std::byte { 0x80 }, std::byte { 0 }, std::byte { 0xff } };
    std::size_t calls = 0;
    const auto read   = [&](std::span<std::byte> out) noexcept {
        ++calls;
        expect(out.size() == expected.size(), "exact unaligned tensor extent");
        std::copy(expected.begin(), expected.end(), out.begin());
        return true;
    };
    expect(!Ops::stageExpertWeight(0, reserve, read), "skip empty tensor");
    expect(!Ops::stageExpertWeight(limit + 1U, reserve + limit + 1U, read), "bound staging allocation");
    expect(!Ops::stageExpertWeight(expected.size(), reserve + expected.size() - 1U, read), "protect host reserve");
    expect(calls == 0U, "reject ineligible weights before reading");
    const std::unique_ptr<const std::byte[]> data = Ops::stageExpertWeight(expected.size(), reserve + expected.size(), read);
    expect(data && (calls == 1U) && std::equal(expected.begin(), expected.end(), data.get()), "preserve encoded bytes");
    const auto partial = [](std::span<std::byte> out) noexcept {
        out.front() = std::byte { 0x42 };
        return false;
    };
    expect(!Ops::stageExpertWeight(expected.size(), reserve + expected.size(), partial), "never publish partial bytes");
}

/// @brief Check page advice eligibility for each device topology.
/// @details `REQ-019-26` limits the policy to two pipelined gfx1200 devices.
/// @throws None (terminates the test process on failure).
/// @satisfies REQ-019-26
void testPipelinePageAdvice()
{
    using Ops                      = herald::runner::RunnerInitOps;
    constexpr std::string_view gpu = "amd/gfx1200";
    expect(Ops::ordinaryPlePages(2U, false, gpu, gpu), "ordinary pages for the profiled pipeline");
    expect(!Ops::ordinaryPlePages(1U, false, gpu, gpu), "retain single device policy");
    expect(!Ops::ordinaryPlePages(3U, false, gpu, gpu), "retain wider pipeline policy");
    expect(!Ops::ordinaryPlePages(2U, true, gpu, gpu), "retain tensor parallel policy");
    expect(!Ops::ordinaryPlePages(2U, false, "", gpu), "check the first profile");
    expect(!Ops::ordinaryPlePages(2U, false, gpu, ""), "check the last profile");
}

/// @brief Check encoded token storage at the host budget boundary.
/// @details `REQ-019-25` keeps the GGUF v3 encoding intact after the mapping changes.
/// @throws None (terminates the test process on failure).
/// @satisfies REQ-019-25
void testTokenEmbeddingStorage()
{
    using Ops                     = herald::runner::RunnerInitOps;
    constexpr std::size_t reserve = 8ULL * 1024ULL * 1024ULL * 1024ULL;
    std::array<std::byte, 68> rows { };
    rows.front()                             = std::byte { 0x81 };
    rows[34]                                 = std::byte { 0xff };
    rows.back()                              = std::byte { 0x7f };
    const std::array<std::byte, 68> expected = rows;
    const std::size_t budget                 = reserve + 2U * rows.size();
    expect(!Ops::copyTokenEmbeddings({ }, budget, true), "leave empty mappings unchanged");
    expect(!Ops::copyTokenEmbeddings(rows, budget, false), "retain ordinary file mappings");
    expect(!Ops::copyTokenEmbeddings(rows, 0U, true), "retain mapping when memory is unknown");
    expect(!Ops::copyTokenEmbeddings(rows, budget - 1U, true), "account for both source and destination");
    const std::unique_ptr<const std::byte[]> storage = Ops::copyTokenEmbeddings(rows, budget, true);
    rows.fill(std::byte { 0 });
    expect(storage && std::equal(expected.begin(), expected.end(), storage.get()), "retain all bytes independently at the exact budget");
}

/// @brief Check peer placement at both budget thresholds.
/// @details REQ-019-23 checks the GGUF v3 Q8_0 shape and the original fallback.
/// @throws std::bad_alloc if the test configuration cannot allocate.
/// @satisfies REQ-019-23
void testVocabularyBalance()
{
    using Ops  = herald::runner::RunnerInitOps;
    using Type = gguf::TensorType;
    herald::runner::Qwen4ExpConfig config { };
    config.vocabSize              = 248320U;
    config.hiddenDim              = 2048U;
    constexpr std::size_t output  = 540344320U;
    constexpr std::size_t half    = 270172160U + 496640U + 2056U;
    constexpr std::size_t smaller = 216137728U + 397312U + 2056U;
    expect(Ops::planPeerRows(config, Type::Q8_0, output, half) == 124160U, "equal partition fits exactly");
    expect(Ops::planPeerRows(config, Type::Q8_0, output, half - 1U) == 99328U, "retain smaller peer when one byte short");
    expect(Ops::planPeerRows(config, Type::Q8_0, output, smaller) == 99328U, "smaller partition fits exactly");
    expect(Ops::planPeerRows(config, Type::Q8_0, output, smaller - 1U) == 0U, "preserve the unsplit fallback");
    expect(Ops::planPeerRows(config, Type::Q8_0, std::numeric_limits<std::size_t>::max(), half) == 0U, "avoid overflow in the proportional charge");
    expect(Ops::planPeerRows(config, Type::Q4_K, output, half) == 99328U, "retain split for other encodings");
    config.hiddenDim = 4096U;
    expect(Ops::planPeerRows(config, Type::Q8_0, output, half) == 99328U, "retain split for wider heads");
    config.hiddenDim = 2048U;
    config.vocabSize = 248319U;
    expect(Ops::planPeerRows(config, Type::Q8_0, output, half) == 99296U, "align other vocabulary partitions");
    config.vocabSize = 8U;
    expect(Ops::planPeerRows(config, Type::Q8_0, output, half) == 0U, "leave small device heads intact");
}

/// @brief Check positional reads across device boundaries.
/// @details REQ-019-31 requires independent work on the same queue.
/// @throws std::bad_alloc if layer allocation fails.
/// @satisfies REQ-019-31
void testEmbeddingOverlap()
{
    using Ops = herald::runner::ForwardOps;
    std::vector<Ops::LayerWeights> layers(2);
    layers[1].hasPle = true;
    expect(Ops::shouldDeferPle(layers, 1U, true), "cover positional reads");
    expect(!Ops::shouldDeferPle(layers, 1U, false), "retain resident path");
    expect(!Ops::shouldDeferPle(layers, 2U, true), "reject missing candidate");
    expect(!Ops::shouldDeferPle({ }, 1U, true), "reject empty pipeline");
    layers[0].hasPle = true;
    expect(!Ops::shouldDeferPle(layers, 1U, true), "first layer needs embedding");
    layers[0].hasPle    = false;
    layers[1].deviceIdx = 1U;
    expect(!Ops::shouldDeferPle(layers, 1U, true), "reject handoff");
}

/// @brief Check direct copies and history boundaries.
/// @details REQ-019-32 requires exact Qwen4 contexts even for hash collisions.
/// @throws None.
/// @satisfies REQ-019-32
void testEmbeddingReuse()
{
    using herald::runner::planPleReuse;
    const std::array<std::uint32_t, 2> prior { 7, 8 };
    const std::array<std::uint32_t, 7> tokens { 9, 7, 8, 9, 7, 8, 9 };
    const herald::runner::PleSources sources = planPleReuse(prior, tokens, 3, 99);
    expect((sources[3] == 1U) && (sources[6] == 1U), "direct history sources");
    expect(planPleReuse({ }, tokens, 3, 99)[3] == 0U, "different history");
    std::array<float, 14> rows { 1, 2, 3, 4, 5, 6 };
    herald::runner::copyPleRows(sources, 2, rows);
    expect((rows[6] == 1) && (rows[13] == 2) && (rows[8] == 3), "copy complete rows");
    const std::array<std::uint32_t, 4> reset { 9, 7, 99, 9 };
    expect(planPleReuse({ }, reset, 3, 99)[3] == 1U, "end token resets history");
    const std::array<std::uint32_t, 3> collision { 1, 1025, 1 };
    const herald::runner::PleSources hits = planPleReuse({ }, collision, 1, 99);
    expect((hits[1] == 0U) && (hits[2] == 1U), "hash collision");
    const std::array<std::uint32_t, 1025> large { };
    expect(planPleReuse({ }, large, 3, 99) == herald::runner::PleSources { }, "oversized batch");
}

/// @brief Check every two-stage cut of the profiled trunk.
/// @details REQ-019-24 checks that only a blocking read replaces a scheduled flush.
/// @throws std::bad_alloc if the layer vector cannot allocate.
/// @satisfies REQ-019-24
void testBoundarySubmission()
{
    using Ops = herald::runner::ForwardOps;
    std::vector<Ops::LayerWeights> layers(40);
    for (std::size_t cut = 1; cut < layers.size(); ++cut) {
        layers[cut - 1U].deviceIdx = 0U;
        for (std::size_t i = cut; i < layers.size(); ++i) {
            layers[i].deviceIdx = 1U;
        }
        for (std::size_t i = 0; i < layers.size(); ++i) {
            const std::size_t local = i < cut ? i : i - cut;
            const bool scheduled    = ((local % 4U) == 0U) && (i + 1U != cut);
            expect(Ops::shouldFlushLayer(layers, i, local) == scheduled, "preserve submission cadence away from the handoff");
        }
    }
    expect(!Ops::shouldFlushLayer({ }, 0U, 0U), "empty pipeline has no submissions");
}

/// @brief Check greedy reductions on disjoint, uneven CPU partitions.
/// @details REQ-019-17 checks local and global ties, the peer offset and a failed reduction.
/// @throws std::bad_alloc if CPU scratch allocation fails.
/// @satisfies REQ-019-17
void testPartitionWinner()
{
    using Ops = herald::runner::DecodeOps;
    Ops::DeviceSlot out;
    Ops::DeviceSlot peer;
    peer.tailLogits.resize(3);
    const std::array<float, 5> prefix { -4, -2, -3, -2, -5 };
    for (auto* slot : { &out, &peer }) {
        slot->backend          = std::make_shared<compute::CpuBackend>();
        slot->bufArgmaxVal     = slot->backend->allocate(sizeof(float)).value();
        slot->bufArgmaxIdx     = slot->backend->allocate(sizeof(std::uint32_t)).value();
        const std::size_t rows = slot == &out ? prefix.size() : peer.tailLogits.size();
        slot->bufLogits        = slot->backend->allocate(rows * sizeof(float)).value();
    }
    expect(out.backend->upload(out.bufLogits, std::as_bytes(std::span(prefix))).has_value(), "upload lower vocabulary rows");
    const auto check = [&](std::array<float, 3> tail, std::uint32_t expected) {
        expect(peer.backend->upload(peer.bufLogits, std::as_bytes(std::span(tail))).has_value(), "upload higher vocabulary rows");
        expect(Ops::selectPartitionWinner(out, peer, prefix.size()) == expected, "partitioned greedy token matches global index");
    };
    check({ -3, -4, -5 }, 1U);
    check({ -2, -2, -2 }, 1U);
    check({ -1, -1, -3 }, 5U);
    check({ -3, -4, 0 }, 7U);
    expect(peer.backend->free(peer.bufLogits).has_value(), "release peer rows");
    expect(!Ops::selectPartitionWinner(out, peer, prefix.size()), "reject failed peer argmax without reading stale scores");
    expect(out.backend->free(out.bufLogits).has_value(), "release prefix rows");
    for (auto* slot : { &out, &peer }) {
        expect(slot->backend->free(slot->bufArgmaxVal).has_value(), "release maximum");
        expect(slot->backend->free(slot->bufArgmaxIdx).has_value(), "release token");
    }
}

/// @brief Compare gathered sampling on repeated requests with the single-device reference.
/// @details REQ-019-18 checks penalties and seeded sampling after greedy prefix reuse.
///          REQ-019-19 checks repeated transfers during a longer greedy continuation.
/// @param[in,out] reference Single-device server.
/// @param[in,out] pipeline Partitioned server.
/// @param[in] body Greedy request with a shared prompt.
/// @throws std::bad_alloc if request construction fails.
/// @satisfies REQ-019-18
void checkGatheredSampling(herald::server::InferenceServer& reference, herald::server::InferenceServer& pipeline, const std::string& body)
{
    for (const std::string_view settings : { R"("temperature":0.0)", R"("temperature":0.0,"presence_penalty":1.0,"repetition_penalty":1.2)", R"("temperature":0.8,"top_k":6)", R"("temperature":0.7,"top_k":2,"min_p":0.05)", R"("temperature":0.8,"top_k":257)", R"("temperature":0.7,"top_k":2,"presence_penalty":0.25)" }) {
        std::string request        = body;
        const std::string_view key = R"("temperature":0.0)";
        request.replace(request.find(key), key.size(), settings);
        if (settings == key) {
            // REQ-019-19. Reuse the cached prefix and overwrite host scratch across successive handoffs.
            constexpr std::string_view limit = R"("max_tokens":4)";
            request.replace(request.find(limit), limit.size(), R"("max_tokens":16)");
        }
        const auto expected = reference.handleRawRequest(makePostRequest(request));
        const auto actual   = pipeline.handleRawRequest(makePostRequest(request));
        expect(expected.status == http::StatusCode::Ok && actual.status == http::StatusCode::Ok, "gathered sampling HTTP 200");
        const auto expectedJson = json::parse(extractBody(expected.wireBytes));
        const auto actualJson   = json::parse(extractBody(actual.wireBytes));
        expect(actualJson->find("choices")->asArray()[0].find("message")->find("content")->asString()
                == expectedJson->find("choices")->asArray()[0].find("message")->find("content")->asString(),
            "gathered sampling matches full vocabulary");
    }
}

/// @brief Verifies bit-exact greedy parity for dual-device chunk-pipelined prefill (`REQ-008`, `REQ-019-01`).
/// @details Forces multi-chunk prefill (`maxPrefillBatch = 64`) across 2 `CpuBackend` devices and
///          verifies the pipelined output matches single-device execution verbatim.
/// @throws None (aborts via `expect` on assertion failure).
/// @satisfies REQ-019-05
void testQwen4ExpDualDevicePipelinedPrefill()
{
    const auto gguf        = buildSyntheticQwen4ExpGguf();
    const std::string body = R"({"model":"qwen4exp-synth","messages":[{"role":"user","content":")" + std::string(300, 'h') + R"("}],"max_tokens":4,"temperature":0.0,"seed":42,"stream":false})";

    auto cpuRef = std::make_shared<compute::CpuBackend>();
    herald::runner::Qwen4ExpRunnerOptions refOpts;
    refOpts.maxContextTokens = 512;
    refOpts.maxPrefillBatch  = 64;
    refOpts.prefixCacheSlots = 4;
    refOpts.gpuMoeLayers     = 2;
    refOpts.enableMtp        = false;
    auto refRunner           = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(gguf, cpuRef, refOpts);
    expect(refRunner.has_value(), "load single-device pipelined prefill baseline");
    herald::server::InferenceServer refServer(**refRunner);
    const auto refResp = refServer.handleRawRequest(makePostRequest(body));
    expect(refResp.status == http::StatusCode::Ok, "single-device baseline HTTP 200");
    const std::string refText = json::parse(extractBody(refResp.wireBytes))
                                    ->find("choices")
                                    ->asArray()[0]
                                    .find("message")
                                    ->find("content")
                                    ->asString();

    auto d0                                      = std::make_shared<compute::CpuBackend>();
    auto d1                                      = std::make_shared<compute::CpuBackend>();
    herald::runner::Qwen4ExpRunnerOptions ppOpts = refOpts;
    ppOpts.tensorParallel                        = false;
    auto ppRunner                                = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(
        gguf, std::vector<std::shared_ptr<compute::Backend>> { d0, d1 }, ppOpts);
    expect(ppRunner.has_value() && (*ppRunner)->deviceCount() == 2, "load dual-device pipelined prefill runner");
    // REQ-019-08: exercise the actual 256-token overlap threshold with caching enabled.
    const std::string placement = (*ppRunner)->placementSummary();
    // REQ-019-15 checks an uneven five-row and three-row partition against the unsplit reference.
    expect(placement.contains("peer_vocab_rows=3") && (*refRunner)->placementSummary().contains("peer_vocab_rows=0"), "partition only the dual-device vocabulary");
    expect(placement.contains("device_moe_layers=2/2") && placement.contains("prefill_pipeline=eligible"), "pipeline reports fully resident experts");
    expect(placement.contains("device[0]=1 layers") && placement.contains("device[1]=1 layers"), "pipeline reports both layer partitions");
    expect(placement.contains("ubatch_limit=64") && placement.contains("max_context=512"), "pipeline reports effective limits");
    expect((*refRunner)->placementSummary().contains("prefill_pipeline=ineligible"), "single device excludes pipeline overlap");
    herald::server::InferenceServer ppServer(**ppRunner);
    const auto ppResp = ppServer.handleRawRequest(makePostRequest(body));
    expect(ppResp.status == http::StatusCode::Ok, "dual-device pipelined prefill HTTP 200");
    const std::string ppText = json::parse(extractBody(ppResp.wireBytes))
                                   ->find("choices")
                                   ->asArray()[0]
                                   .find("message")
                                   ->find("content")
                                   ->asString();
    expect(ppText == refText, "dual-device pipelined prefill matches single-device greedy output verbatim");
    checkGatheredSampling(refServer, ppServer, body);
    ppRunner->reset();
    refRunner->reset();
    expect(cpuRef->liveBufferCount() == 0 && d0->liveBufferCount() == 0 && d1->liveBufferCount() == 0,
        "pipelined prefill frees all buffers with zero leaks");
}

/// @brief Builds a minimal synthetic `dflash` GGUF v3 draft model matching `buildSyntheticQwen4ExpGguf` (`REQ-021-01`).
/// @details Uses 1 transformer block, `block_size = 4`, `hidden = 8`, `ffn = 16`, `qHeads = 2`,
///          `kvHeads = 1`, `headDim = 4`, `conv_kernel_size = 2`, `conv_group_size = 4`,
///          `selector_rank = 4`, `selector_top_k = 2`, and `target_layers = [0, 1]`.
/// @param[in] slidingWindow KV sliding-window capacity (`dflash.attention.sliding_window`).
/// @param[in] blockSize Parallel draft block size (`dflash.block_size`).
/// @param[in] emitSlidingWindow When `false`, omits `dflash.attention.sliding_window` to exercise default full-context growth.
/// @param[in] causalAttn Optional `dflash.attention.causal` boolean override; `std::nullopt` omits the key (defaults to `false`).
/// @return Complete GGUF v3 binary image.
/// @throws std::bad_alloc if buffer allocation fails.
/// @satisfies REQ-021-01
std::vector<std::byte> buildSyntheticDFlash2Gguf(
    std::uint32_t slidingWindow = 64U,
    std::uint32_t blockSize     = 4U,
    bool emitSlidingWindow      = true,
    int causalAttn              = -1)
{
    constexpr std::uint32_t layers    = 1;
    constexpr std::uint32_t hidden    = 8;
    constexpr std::uint32_t ffn       = 16;
    constexpr std::uint32_t qHeads    = 2;
    constexpr std::uint32_t kvHeads   = 1;
    constexpr std::uint32_t headDim   = 4;
    constexpr std::uint32_t ropeDim   = 4;
    constexpr std::uint32_t convK     = 2;
    constexpr std::uint32_t convGroup = 4;
    constexpr std::uint32_t nGroups   = hidden / convGroup;
    constexpr std::uint32_t convDyn   = 2U * convK * nGroups;
    constexpr std::uint32_t selRank   = 4;
    constexpr std::uint32_t selTopK   = 2;
    constexpr std::uint32_t vocab     = 8;
    constexpr std::uint32_t nTarget   = 2;

    struct TensorSpec {
        std::string name;
        std::vector<std::uint64_t> dims;
        std::uint64_t offset;
        std::vector<std::byte> bytes;
    };

    std::vector<TensorSpec> specs;
    std::uint64_t curOff = 0;
    auto addTensor       = [&](std::string name, std::vector<std::uint64_t> dims, float fillVal) {
        std::uint64_t count = 1;
        for (const auto d : dims)
            count *= d;
        while ((curOff % 32) != 0)
            ++curOff;
        std::vector<float> vals(count, fillVal);
        std::vector<std::byte> raw(count * sizeof(float));
        std::memcpy(raw.data(), vals.data(), raw.size());
        specs.push_back(TensorSpec {
            .name   = std::move(name),
            .dims   = std::move(dims),
            .offset = curOff,
            .bytes  = std::move(raw) });
        curOff += count * sizeof(float);
    };

    addTensor("fc.weight", { nTarget * hidden, hidden }, 0.02F);
    addTensor("enc.output_norm.weight", { hidden }, 1.0F);
    addTensor("output_norm.weight", { hidden }, 1.0F);
    addTensor("selector_hidden.weight", { hidden, selRank }, 0.03F);
    addTensor("selector_predecessor.weight", { selRank, vocab }, 0.04F);
    addTensor("selector_successor.weight", { selRank, vocab }, 0.04F);

    for (std::uint32_t i = 0; i < layers; ++i) {
        const std::string pfx = "blk." + std::to_string(i) + ".";
        addTensor(pfx + "attn_norm.weight", { hidden }, 1.0F);
        addTensor(pfx + "attn_conv_base", { hidden, convK, 2U }, 0.1F);
        addTensor(pfx + "attn_conv_proj.weight", { hidden, convDyn }, 0.02F);
        addTensor(pfx + "attn_q.weight", { hidden, qHeads * headDim }, 0.02F);
        addTensor(pfx + "attn_k.weight", { hidden, kvHeads * headDim }, 0.02F);
        addTensor(pfx + "attn_v.weight", { hidden, kvHeads * headDim }, 0.02F);
        addTensor(pfx + "attn_output.weight", { qHeads * headDim, hidden }, 0.02F);
        addTensor(pfx + "attn_q_norm.weight", { headDim }, 1.0F);
        addTensor(pfx + "attn_k_norm.weight", { headDim }, 1.0F);
        addTensor(pfx + "ffn_norm.weight", { hidden }, 1.0F);
        addTensor(pfx + "ffn_conv_base", { hidden, convK, 2U }, 0.1F);
        addTensor(pfx + "ffn_conv_proj.weight", { hidden, convDyn }, 0.02F);
        addTensor(pfx + "ffn_gate.weight", { hidden, ffn }, 0.02F);
        addTensor(pfx + "ffn_up.weight", { hidden, ffn }, 0.02F);
        addTensor(pfx + "ffn_down.weight", { ffn, hidden }, 0.02F);
    }

    std::vector<std::byte> out;
    auto pushU32 = [&](std::uint32_t v) {
        const auto* p = reinterpret_cast<const std::byte*>(&v);
        out.insert(out.end(), p, p + sizeof(v));
    };
    auto pushU64 = [&](std::uint64_t v) {
        const auto* p = reinterpret_cast<const std::byte*>(&v);
        out.insert(out.end(), p, p + sizeof(v));
    };
    auto pushF32 = [&](float v) {
        const auto* p = reinterpret_cast<const std::byte*>(&v);
        out.insert(out.end(), p, p + sizeof(v));
    };
    auto pushStr = [&](std::string_view s) {
        pushU64(s.size());
        const auto* p = reinterpret_cast<const std::byte*>(s.data());
        out.insert(out.end(), p, p + s.size());
    };
    auto kvStr = [&](std::string_view k, std::string_view v) {
        pushStr(k);
        pushU32(8U);
        pushStr(v);
    };
    auto kvU32 = [&](std::string_view k, std::uint32_t v) {
        pushStr(k);
        pushU32(4U);
        pushU32(v);
    };
    auto kvF32 = [&](std::string_view k, float v) {
        pushStr(k);
        pushU32(6U);
        pushF32(v);
    };
    auto kvBool = [&](std::string_view k, bool v) {
        pushStr(k);
        pushU32(7U);
        out.push_back(std::byte { static_cast<std::uint8_t>(v ? 1U : 0U) });
    };
    auto kvI32Arr = [&](std::string_view k, const std::vector<std::int32_t>& vals) {
        pushStr(k);
        pushU32(9U);
        pushU32(5U);
        pushU64(vals.size());
        for (const auto v : vals) {
            const auto* p = reinterpret_cast<const std::byte*>(&v);
            out.insert(out.end(), p, p + sizeof(v));
        }
    };

    const std::uint64_t kvCount = 18U + (emitSlidingWindow ? 1U : 0U) + ((causalAttn >= 0) ? 1U : 0U);
    pushU32(0x46554747U); // "GGUF"
    pushU32(3U);
    pushU64(specs.size());
    pushU64(kvCount);

    kvStr("general.architecture", "dflash");
    kvU32("dflash.block_count", layers);
    kvU32("dflash.block_size", blockSize);
    kvU32("dflash.embedding_length", hidden);
    kvU32("dflash.feed_forward_length", ffn);
    kvU32("dflash.attention.head_count", qHeads);
    kvU32("dflash.attention.head_count_kv", kvHeads);
    kvU32("dflash.attention.key_length", headDim);
    kvU32("dflash.rope.dimension_count", ropeDim);
    kvF32("dflash.rope.freq_base", 10000000.0F);
    kvF32("dflash.attention.layer_norm_rms_epsilon", 1e-6F);
    kvU32("dflash.conv_kernel_size", convK);
    kvU32("dflash.conv_group_size", convGroup);
    kvU32("dflash.selector_rank", selRank);
    kvU32("dflash.selector_top_k", selTopK);
    kvF32("dflash.logit_scale", 1.0F);
    if (emitSlidingWindow) {
        kvU32("dflash.attention.sliding_window", slidingWindow);
    }
    if (causalAttn >= 0) {
        kvBool("dflash.attention.causal", causalAttn != 0);
    }
    kvU32("tokenizer.ggml.mask_token_id", 0U);
    // Match real dflash2-Qwen4-35B-A3B-Q8_0.gguf metadata encoding (arr<i32>).
    kvI32Arr("dflash.target_layers", { 0, 1 });

    for (const auto& t : specs) {
        pushStr(t.name);
        pushU32(static_cast<std::uint32_t>(t.dims.size()));
        for (const auto d : t.dims)
            pushU64(d);
        pushU32(static_cast<std::uint32_t>(gguf::TensorType::F32));
        pushU64(t.offset);
    }

    while ((out.size() % 32) != 0)
        out.push_back(std::byte { 0 });
    const std::size_t dataBase = out.size();
    out.resize(dataBase + curOff, std::byte { 0 });
    for (const auto& t : specs)
        std::memcpy(out.data() + dataBase + t.offset, t.bytes.data(), t.bytes.size());

    return out;
}

/// @brief Verifies DFlash2 synthetic drafting, greedy parity, and zero buffer leaks (`REQ-021-01`).
/// @details Loads a minimal `dflash` GGUF v3 drafter alongside the synthetic `qwen4exp` model on
///          `CpuBackend`, confirms drafts are proposed and accepted/rejected cleanly, and asserts
///          exact greedy output parity against baseline decoding.
/// @throws None (aborts via `expect` on assertion failure).
/// @satisfies REQ-021-01
void testDFlash2SyntheticDraftAndParity()
{
    const auto targetGguf                  = buildSyntheticQwen4ExpGguf();
    const auto dflashGguf                  = buildSyntheticDFlash2Gguf(64U, 8U);
    const std::filesystem::path dflashPath = "/tmp/herald_test_dflash2.gguf";
    {
        std::ofstream ofs(dflashPath, std::ios::binary | std::ios::trunc);
        expect(ofs.is_open(), "create synthetic dflash2 temp file");
        ofs.write(reinterpret_cast<const char*>(dflashGguf.data()), static_cast<std::streamsize>(dflashGguf.size()));
        expect(ofs.good(), "write synthetic dflash2 temp file");
    }

    const std::string body = R"({"model":"qwen4exp-synth","messages":[{"role":"user","content":"hi ok"}],"max_tokens":12,"temperature":0.0,"seed":42,"stream":false})";

    auto cpuBase = std::make_shared<compute::CpuBackend>();
    herald::runner::Qwen4ExpRunnerOptions baseOpts;
    baseOpts.maxContextTokens = 64;
    baseOpts.maxPrefillBatch  = 4;
    baseOpts.prefixCacheSlots = 0;
    baseOpts.gpuMoeLayers     = 2;
    baseOpts.enableMtp        = false;
    auto baseRunner           = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(targetGguf, cpuBase, baseOpts);
    expect(baseRunner.has_value(), "load dflash2 parity baseline runner");
    herald::server::InferenceServer baseServer(**baseRunner);
    const auto baseResp = baseServer.handleRawRequest(makePostRequest(body));
    expect(baseResp.status == http::StatusCode::Ok, "dflash2 baseline HTTP 200");
    const std::string baseText = json::parse(extractBody(baseResp.wireBytes))
                                     ->find("choices")
                                     ->asArray()[0]
                                     .find("message")
                                     ->find("content")
                                     ->asString();

    auto cpuDflash                               = std::make_shared<compute::CpuBackend>();
    herald::runner::Qwen4ExpRunnerOptions dfOpts = baseOpts;
    dfOpts.mtpPMin                               = 0.0;
    dfOpts.dflashModelPath                       = dflashPath.string();
    auto dfRunner                                = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(targetGguf, cpuDflash, dfOpts);
    std::error_code rmEc;
    std::filesystem::remove(dflashPath, rmEc);
    expect(dfRunner.has_value(), "load qwen4exp runner with synthetic DFlash2 drafter");
    expect((*dfRunner)->dflashActive(), "dflashActive() reports true");
    expect(!(*dfRunner)->mtpActive(), "mtpActive() suppressed when DFlash2 active");

    herald::server::InferenceServer dfServer(**dfRunner);
    const auto dfResp = dfServer.handleRawRequest(makePostRequest(body));
    expect(dfResp.status == http::StatusCode::Ok, "dflash2 HTTP 200");
    const std::string dfText = json::parse(extractBody(dfResp.wireBytes))
                                   ->find("choices")
                                   ->asArray()[0]
                                   .find("message")
                                   ->find("content")
                                   ->asString();
    expect((*dfRunner)->lastMtpStats().draftsProposed > 0, "DFlash2 proposed > 0 drafts");
    expect(dfText == baseText, "DFlash2 greedy output matches baseline verbatim");

    dfRunner->reset();
    baseRunner->reset();
    expect(cpuBase->liveBufferCount() == 0 && cpuDflash->liveBufferCount() == 0,
        "DFlash2 frees all backend buffers with zero leaks");
}

/// @brief Verifies DFlash2 preserves absolute RoPE phases across sliding-window KV compaction (`REQ-021-01`).
/// @details Feeds 10 distinct feature rows into a compacting drafter (`slidingWindow=8`, `blockSize=4`,
///          `m_kvCap=12`) in chunks `[0..5]` and `[6..9]`, triggering `ensureKvSpace(4)` (`keep=4`, `drop=2`).
///          Compares `draftBlock(anchor=1, absPos=10)` against a non-compacting reference drafter fed the
///          surviving tail rows `[2..9]` at `startPos=2`, requiring bit-exact identical drafts.
/// @throws None (aborts via `expect` on assertion failure).
/// @satisfies REQ-021-01
void testDFlash2CompactionRopeParity()
{
    constexpr std::size_t hidden      = 8;
    constexpr std::size_t nTarget     = 2;
    constexpr std::size_t featDim     = nTarget * hidden;
    constexpr std::size_t vocab       = 8;
    constexpr std::size_t totalTokens = 10;

    const auto compactGguf = buildSyntheticDFlash2Gguf(8U);
    const auto refGguf     = buildSyntheticDFlash2Gguf(64U);
    auto cpu               = std::make_shared<compute::CpuBackend>();

    auto compact = herald::runner::DFlash2Drafter::loadFromBuffer(compactGguf, cpu);
    auto ref     = herald::runner::DFlash2Drafter::loadFromBuffer(refGguf, cpu);
    expect(compact.has_value() && ref.has_value(), "load compacting and reference DFlash2 drafters");

    std::vector<float> allFeatures(totalTokens * featDim);
    for (std::size_t t = 0; t < totalTokens; ++t) {
        for (std::size_t d = 0; d < featDim; ++d)
            allFeatures[t * featDim + d] = std::sin(static_cast<float>(t * 17U + d * 3U + 1U)) * 0.5F;
    }
    std::vector<float> tokEmbdHost(vocab * hidden);
    std::vector<float> lmHeadHost(vocab * hidden);
    for (std::size_t v = 0; v < vocab; ++v) {
        for (std::size_t d = 0; d < hidden; ++d) {
            tokEmbdHost[v * hidden + d] = std::cos(static_cast<float>(v * 11U + d * 5U + 2U)) * 0.3F;
            lmHeadHost[v * hidden + d]  = std::sin(static_cast<float>(v * 13U + d * 7U + 3U)) * 0.4F;
        }
    }

    auto featBuf0  = cpu->allocate(6 * featDim * sizeof(float));
    auto featBuf1  = cpu->allocate(4 * featDim * sizeof(float));
    auto refBuf    = cpu->allocate(8 * featDim * sizeof(float));
    auto lmHeadBuf = cpu->allocate(lmHeadHost.size() * sizeof(float));
    expect(featBuf0 && featBuf1 && refBuf && lmHeadBuf, "allocate DFlash2 compaction parity buffers");
    expect(cpu->upload(*featBuf0, std::as_bytes(std::span<const float>(allFeatures.data(), 6 * featDim)))
            && cpu->upload(*featBuf1, std::as_bytes(std::span<const float>(allFeatures.data() + 6 * featDim, 4 * featDim)))
            && cpu->upload(*refBuf, std::as_bytes(std::span<const float>(allFeatures.data() + 2 * featDim, 8 * featDim)))
            && cpu->upload(*lmHeadBuf, std::as_bytes(std::span<const float>(lmHeadHost.data(), lmHeadHost.size()))),
        "upload DFlash2 compaction parity buffers");

    // Compacting drafter: 6 at startPos=0, then 4 at startPos=6 (drops [0..1], keeps [2..9]).
    expect((*compact)->injectTargetFeatures(*featBuf0, 6, 0).has_value(), "inject first chunk into compacting DFlash2");
    expect((*compact)->injectTargetFeatures(*featBuf1, 4, 6).has_value(), "inject second chunk triggering compaction");
    expect((*compact)->kvLen() == 8, "compacting DFlash2 holds 8 surviving KV rows");

    // Reference drafter: exact surviving tail [2..9] at startPos=2 without compaction.
    expect((*ref)->injectTargetFeatures(*refBuf, 8, 2).has_value(), "inject tail rows into reference DFlash2");
    expect((*ref)->kvLen() == 8, "reference DFlash2 holds 8 KV rows");

    const herald::runner::DFlash2TokEmbdView tokView {
        .data      = reinterpret_cast<const std::byte*>(tokEmbdHost.data()),
        .type      = gguf::TensorType::F32,
        .rowBytes  = hidden * sizeof(float),
        .cols      = hidden,
        .vocabSize = vocab
    };

    const herald::runner::DFlash2DraftRequest draftReq {
        .anchorToken = 1U,
        .absPos      = 10U,
        .tokEmbd     = &tokView,
        .lmHeadId    = *lmHeadBuf,
        .lmHeadType  = gguf::TensorType::F32,
        .vocabSize   = vocab,
        .pMin        = 0.0,
        .maxDrafts   = 3U
    };
    const auto compactDraft = (*compact)->draftBlock(draftReq);
    const auto refDraft     = (*ref)->draftBlock(draftReq);
    expect(compactDraft.has_value() && refDraft.has_value(), "draftBlock succeeds on compacting and reference drafters");
    expect(!compactDraft->empty() && *compactDraft == *refDraft, "DFlash2 compacted drafts match non-compacted reference verbatim");

    // Verify stochastic lattice sampling returns normalised distributions q_s and is seed-reproducible.
    std::mt19937_64 rngA(12345ULL);
    std::mt19937_64 rngB(12345ULL);
    std::vector<herald::runner::DFlash2SlotDist> distsA;
    std::vector<herald::runner::DFlash2SlotDist> distsB;
    auto stochReqA             = draftReq;
    stochReqA.sample           = true;
    stochReqA.temperature      = 0.7F;
    stochReqA.rng              = &rngA;
    stochReqA.outDistributions = &distsA;
    auto stochReqB             = stochReqA;
    stochReqB.rng              = &rngB;
    stochReqB.outDistributions = &distsB;
    const auto sDraftA         = (*ref)->draftBlock(stochReqA);
    const auto sDraftB         = (*ref)->draftBlock(stochReqB);
    expect(sDraftA.has_value() && sDraftB.has_value(), "stochastic DFlash2 draftBlock succeeds");
    expect(*sDraftA == *sDraftB && distsA.size() == sDraftA->size() && distsB.size() == sDraftB->size(),
        "stochastic DFlash2 drafts are reproducible per seed and emit matching distributions");
    for (std::size_t s = 0U; s < sDraftA->size(); ++s) {
        double sumP   = 0.0;
        double picked = 0.0;
        for (const auto& [tid, prob] : distsA[s]) {
            sumP += prob;
            if (tid == (*sDraftA)[s]) {
                picked = prob;
            }
        }
        expect(std::abs(sumP - 1.0) < 1e-6 && picked > 0.0, "DFlash2 slot distribution sums to 1 with positive draft mass");
    }

    // Active-block sizing parity: causal=true prefix matches leading tokens of maxDrafts=3.
    const auto causalGguf = buildSyntheticDFlash2Gguf(64U, 4U, true, 1);
    auto causalDrafter    = herald::runner::DFlash2Drafter::loadFromBuffer(causalGguf, cpu);
    expect(causalDrafter.has_value() && (*causalDrafter)->config().causalAttn, "load causal DFlash2 drafter");
    expect((*causalDrafter)->injectTargetFeatures(*refBuf, 8, 2).has_value(), "inject tail rows into causal DFlash2");
    const auto causalFull = (*causalDrafter)->draftBlock(draftReq);
    auto shortReq         = draftReq;
    shortReq.maxDrafts    = 2U;
    const auto shortD     = (*causalDrafter)->draftBlock(shortReq);
    expect(causalFull.has_value() && shortD.has_value() && shortD->size() == 2U, "active-block short draftBlock succeeds");
    expect((*shortD)[0] == (*causalFull)[0] && (*shortD)[1] == (*causalFull)[1],
        "active-block causal DFlash2 matches full-block greedy prefix verbatim");
    causalDrafter->reset();

    // Default non-causal full-context DFlash2: omitting causal & sliding_window sets causalAttn=false, slidingWindow=0, and grows KV past 4096.
    const auto fullCtxGguf = buildSyntheticDFlash2Gguf(0U, 4U, false, -1);
    auto fullCtxDrafter    = herald::runner::DFlash2Drafter::loadFromBuffer(fullCtxGguf, cpu, 6000U);
    expect(fullCtxDrafter.has_value(), "load full-context default non-causal DFlash2 drafter");
    expect(!(*fullCtxDrafter)->config().causalAttn && (*fullCtxDrafter)->config().slidingWindow == 0U,
        "DFlash2 defaults to causalAttn=false and slidingWindow=0 when keys are omitted");
    std::vector<float> growFeats(4105U * featDim, 0.05F);
    auto growBuf = cpu->allocate(growFeats.size() * sizeof(float));
    expect(growBuf.has_value() && cpu->upload(*growBuf, std::as_bytes(std::span<const float>(growFeats))), "upload full-context growth features");
    expect((*fullCtxDrafter)->injectTargetFeatures(*growBuf, 4105U, 0U).has_value(), "inject past initial 4100 KV capacity");
    expect((*fullCtxDrafter)->kvLen() == 4105U, "full-context DFlash2 grows KV beyond 4096+blockSize without dropping rows");
    const auto growSnap = (*fullCtxDrafter)->captureSnapshot();
    expect(growSnap.has_value() && growSnap->kvLen == 4105U, "captureSnapshot succeeds after dynamic KV growth");
    expect((*fullCtxDrafter)->injectTargetFeatures(*featBuf1, 4U, 4105U).has_value() && (*fullCtxDrafter)->kvLen() == 4109U,
        "inject after snapshot succeeds on grown KV");
    expect((*fullCtxDrafter)->restoreSnapshot(*growSnap).has_value() && (*fullCtxDrafter)->kvLen() == 4105U,
        "restoreSnapshot restores grown KV state cleanly");
    fullCtxDrafter->reset();
    expect(cpu->free(*growBuf).has_value(), "free full-context growth feature buffer");

    // Tail-preserving injectTargetFeatures when count >= m_kvCap (compact slidingWindow=8, m_kvCap=12).
    const std::size_t overCount = 14U;
    std::vector<float> overFeats(overCount * featDim);
    for (std::size_t t = 0; t < overCount; ++t) {
        for (std::size_t d = 0; d < featDim; ++d) {
            overFeats[t * featDim + d] = std::cos(static_cast<float>(t * 7U + d * 5U + 3U)) * 0.25F;
        }
    }
    auto overBuf = cpu->allocate(overFeats.size() * sizeof(float));
    expect(overBuf.has_value() && cpu->upload(*overBuf, std::as_bytes(std::span<const float>(overFeats))), "upload over-window DFlash2 features");
    expect((*compact)->injectTargetFeatures(*overBuf, overCount, 0U).has_value(), "inject over-window chunk into compacting DFlash2");
    expect((*compact)->kvLen() == 8U, "over-window DFlash2 inject preserves slidingWindow tail rows");
    expect(cpu->free(*overBuf).has_value(), "free over-window DFlash2 buffer");

    // Tail-only pruning: pMin = 0.0, tailPMin = 0.99 must retain slot 0 while pruning tail slots >= 1.
    auto tailReq     = draftReq;
    tailReq.pMin     = 0.0;
    tailReq.tailPMin = 0.99;
    const auto tailD = (*ref)->draftBlock(tailReq);
    expect(tailD.has_value() && (tailD->size() == 1U), "tailPMin preserves slot 0 and prunes uncertain tail slots");

    // Window retention: slidingWindow = 512 keeps >= 512 - 128 - 8 = 376 rows instead of halving to m_kvCap / 2.
    const auto winGguf = buildSyntheticDFlash2Gguf(512U, 8U);
    auto winDrafter    = herald::runner::DFlash2Drafter::loadFromBuffer(winGguf, cpu);
    expect(winDrafter.has_value(), "load slidingWindow=512 DFlash2 drafter");
    std::vector<float> winFeats(522U * featDim, 0.1F);
    auto winBuf = cpu->allocate(winFeats.size() * sizeof(float));
    expect(winBuf.has_value() && cpu->upload(*winBuf, std::as_bytes(std::span<const float>(winFeats))), "upload window retention features");
    expect((*winDrafter)->injectTargetFeatures(*winBuf, 520U, 0U).has_value(), "inject initial window rows");
    expect((*winDrafter)->injectTargetFeatures(*winBuf, 2U, 520U).has_value(), "inject triggering amortised compaction");
    expect((*winDrafter)->kvLen() >= (512U - 128U - 8U), "amortised compaction preserves sliding window instead of halving");
    winDrafter->reset();
    expect(cpu->free(*winBuf).has_value(), "free window retention feature buffer");

    compact->reset();
    ref->reset();
    expect(cpu->free(*featBuf0).has_value()
            && cpu->free(*featBuf1).has_value()
            && cpu->free(*refBuf).has_value()
            && cpu->free(*lmHeadBuf).has_value(),
        "free DFlash2 compaction parity test buffers");
    expect(cpu->liveBufferCount() == 0, "DFlash2 compaction parity frees all buffers with zero leaks");
}

/// @brief Tests free-VRAM-aware KV tier selection, live prefix continuation, partial rollback, and delta snapshots (`REQ-008`, `REQ-018-01`, `REQ-019-01`).
/// @throws None (aborts via `expect` on assertion failure).
/// @satisfies REQ-019-03
void testQwen4ExpLongContextAndPrefixCacheOpts()
{
    // 1. Unit tests for selectKvCacheTier (REQ-008, REQ-019-01).
    constexpr std::size_t kGiB = 1024ULL * 1024ULL * 1024ULL;
    constexpr std::size_t kMiB = 1024ULL * 1024ULL;
    expect(herald::runner::selectKvCacheTier(true, false, 4ULL * kGiB, 75ULL * kMiB) == compute::MemoryTier::DeviceLocal,
        "selectKvCacheTier keeps 131K q4_0 layer in DeviceLocal when 4 GiB VRAM is free");
    expect(herald::runner::selectKvCacheTier(true, false, 400ULL * kMiB, 75ULL * kMiB) == compute::MemoryTier::PinnedHostZeroCopy,
        "selectKvCacheTier spills to PinnedHostZeroCopy when free VRAM drops below 512 MiB guard");
    expect(herald::runner::selectKvCacheTier(false, false, 400ULL * kMiB, 75ULL * kMiB) == compute::MemoryTier::DeviceLocal,
        "selectKvCacheTier respects --no-kv-streaming even when free VRAM is tight");
    expect(herald::runner::selectKvCacheTier(true, true, 0ULL, 75ULL * kMiB) == compute::MemoryTier::DeviceLocal,
        "selectKvCacheTier stays DeviceLocal on CPU reference backend");
    expect(herald::runner::selectKvCacheTier(true, false, 0ULL, 75ULL * kMiB) == compute::MemoryTier::DeviceLocal,
        "selectKvCacheTier stays DeviceLocal when free VRAM telemetry is unavailable");
    expect(herald::runner::selectKvCacheTier(true, false, std::numeric_limits<std::size_t>::max(), std::numeric_limits<std::size_t>::max()) == compute::MemoryTier::PinnedHostZeroCopy,
        "selectKvCacheTier handles extreme byte sizes without overflow");

    // 2. Parity tests for live post-decode prefix continuation, diverged-tail partial restore,
    //    and delta prefix snapshot extension across QSA off/on and single/dual-device PP.
    auto extractMsgContent = [](const std::string& wireBytes) -> std::string {
        const auto parsed = json::parse(extractBody(wireBytes));
        expect(parsed.has_value(), "prefix opt response parses as JSON");
        return parsed->find("choices")->asArray()[0].find("message")->find("content")->asString();
    };
    auto extractPromptAndCached = [](const std::string& wireBytes) -> std::pair<std::uint64_t, std::uint64_t> {
        const auto parsed = json::parse(extractBody(wireBytes));
        expect(parsed.has_value(), "prefix opt usage response parses as JSON");
        const auto* usage    = parsed->find("usage");
        const auto promptTok = static_cast<std::uint64_t>(usage->find("prompt_tokens")->asNumber());
        const auto* details  = usage->find("prompt_tokens_details");
        const auto cachedTok = details ? static_cast<std::uint64_t>(details->find("cached_tokens")->asNumber()) : 0ULL;
        return { promptTok, cachedTok };
    };
    auto jsonEscape = [](std::string_view s) -> std::string {
        std::string out;
        out.reserve(s.size());
        for (const char c : s) {
            if (c == '\\' || c == '"') {
                out.push_back('\\');
                out.push_back(c);
            } else if (c == '\n') {
                out.append("\\n");
            } else if (c == '\r') {
                out.append("\\r");
            } else if (c == '\t') {
                out.append("\\t");
            } else {
                out.push_back(c);
            }
        }
        return out;
    };

    for (const bool withQsa : { false, true }) {
        const auto ggufBytes = withQsa
            ? buildSyntheticQwen4ExpGguf(4U, 2U, 4U, false, true)
            : buildSyntheticQwen4ExpGguf();

        for (const bool dualDevice : { false, true }) {
            std::vector<std::shared_ptr<compute::CpuBackend>> cachedCpuBackends;
            std::vector<std::shared_ptr<compute::Backend>> cachedBackends;
            auto cpu0 = std::make_shared<compute::CpuBackend>();
            cachedCpuBackends.push_back(cpu0);
            cachedBackends.push_back(cpu0);
            if (dualDevice) {
                auto cpu1 = std::make_shared<compute::CpuBackend>();
                cachedCpuBackends.push_back(cpu1);
                cachedBackends.push_back(cpu1);
            }

            herald::runner::Qwen4ExpRunnerOptions cachedOpts;
            cachedOpts.maxConcurrent    = 1;
            cachedOpts.maxContextTokens = 128;
            cachedOpts.enableThinking   = false;
            cachedOpts.enableMtp        = false;
            cachedOpts.enableQsa        = withQsa;
            cachedOpts.prefixCacheSlots = 4;
            cachedOpts.kvGrow           = true;
            cachedOpts.kvGrowStep       = 8;
            cachedOpts.moeThreads       = 1;

            auto cachedRunner = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(ggufBytes, cachedBackends, cachedOpts);
            expect(cachedRunner.has_value(), "load synthetic qwen4exp for prefix cache opt parity");
            herald::server::InferenceServer cachedServer(**cachedRunner);

            auto cpuCold                                   = std::make_shared<compute::CpuBackend>();
            herald::runner::Qwen4ExpRunnerOptions coldOpts = cachedOpts;
            coldOpts.prefixCacheSlots                      = 0;
            auto coldRunner                                = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(ggufBytes, cpuCold, coldOpts);
            expect(coldRunner.has_value(), "load synthetic qwen4exp cold baseline");
            herald::server::InferenceServer coldServer(**coldRunner);

            // Turn 1: cold prompt prefill + 3-token decode (captures P1, leaves P1 + [t0,t1] live).
            const std::string turn1Body = R"({"model":"qwen4exp-tiny","messages":[{"role":"user","content":"hi"}],"temperature":0.0,"max_tokens":3})";
            const auto resp1            = cachedServer.handleRawRequest(makePostRequest(turn1Body));
            const auto cold1            = coldServer.handleRawRequest(makePostRequest(turn1Body));
            expect(resp1.status == http::StatusCode::Ok && cold1.status == http::StatusCode::Ok, "turn1 HTTP 200");
            const std::string reply1 = extractMsgContent(resp1.wireBytes);
            expect(reply1 == extractMsgContent(cold1.wireBytes), "turn1 matches cold baseline");
            const auto [p1Tok, c1Tok] = extractPromptAndCached(resp1.wireBytes);
            expect(c1Tok == 0 && p1Tok > 0, "turn1 is cold cache miss");

            // Turn 2a: exact live continuation over prompt1 + reply1 (tests liveIsStrictPrefix zero-restore path).
            const std::string turn2aBody = std::string(R"({"model":"qwen4exp-tiny","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":")")
                + jsonEscape(reply1)
                + R"("},{"role":"user","content":"next"}],"temperature":0.0,"max_tokens":3})";
            const auto resp2a = cachedServer.handleRawRequest(makePostRequest(turn2aBody));
            const auto cold2a = coldServer.handleRawRequest(makePostRequest(turn2aBody));
            expect(resp2a.status == http::StatusCode::Ok && cold2a.status == http::StatusCode::Ok, "turn2a HTTP 200");
            expect(extractMsgContent(resp2a.wireBytes) == extractMsgContent(cold2a.wireBytes),
                "live post-decode prefix continuation matches cold baseline verbatim");
            const auto [p2aTok, c2aTok] = extractPromptAndCached(resp2a.wireBytes);
            expect(c2aTok >= p1Tok && p2aTok > c2aTok, "turn2a hits prefix/live cache");
            expect((*cachedRunner)->telemetrySnapshot().prefixCacheHits == 1U, "turn2a records 1 prefix cache hit");

            // Turn 2b: shares prompt1 but diverges inside assistant tail (tests partial recurrent-only restore).
            const std::string turn2bBody = R"({"model":"qwen4exp-tiny","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"ZZ"},{"role":"user","content":"xyz"}],"temperature":0.0,"max_tokens":3})";
            const auto resp2b            = cachedServer.handleRawRequest(makePostRequest(turn2bBody));
            const auto cold2b            = coldServer.handleRawRequest(makePostRequest(turn2bBody));
            expect(resp2b.status == http::StatusCode::Ok && cold2b.status == http::StatusCode::Ok, "turn2b HTTP 200");
            expect(extractMsgContent(resp2b.wireBytes) == extractMsgContent(cold2b.wireBytes),
                "diverged-tail partial recurrent restore matches cold baseline verbatim");
            expect((*cachedRunner)->telemetrySnapshot().prefixCacheHits == 2U, "turn2b records 2nd prefix cache hit");

            // Turn 3: extends turn2b (tests delta capturePrefixSnapshot extension).
            const std::string turn3Body = R"({"model":"qwen4exp-tiny","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"ZZ"},{"role":"user","content":"xyz"},{"role":"assistant","content":"WW"},{"role":"user","content":"end"}],"temperature":0.0,"max_tokens":3})";
            const auto resp3            = cachedServer.handleRawRequest(makePostRequest(turn3Body));
            const auto cold3            = coldServer.handleRawRequest(makePostRequest(turn3Body));
            expect(resp3.status == http::StatusCode::Ok && cold3.status == http::StatusCode::Ok, "turn3 HTTP 200");
            expect(extractMsgContent(resp3.wireBytes) == extractMsgContent(cold3.wireBytes),
                "delta-extended prefix snapshot continuation matches cold baseline verbatim");
            expect((*cachedRunner)->telemetrySnapshot().prefixCacheHits == 3U, "turn3 records 3rd prefix cache hit");

            // Turn 4: hits turn2b's delta-captured snapshot with a diverged suffix.
            const std::string turn4Body = R"({"model":"qwen4exp-tiny","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"ZZ"},{"role":"user","content":"xyz"},{"role":"assistant","content":"DIFF"},{"role":"user","content":"end"}],"temperature":0.0,"max_tokens":3})";
            const auto resp4            = cachedServer.handleRawRequest(makePostRequest(turn4Body));
            const auto cold4            = coldServer.handleRawRequest(makePostRequest(turn4Body));
            expect(resp4.status == http::StatusCode::Ok && cold4.status == http::StatusCode::Ok, "turn4 HTTP 200");
            expect(extractMsgContent(resp4.wireBytes) == extractMsgContent(cold4.wireBytes),
                "delta snapshot restore after diverged suffix matches cold baseline verbatim");
            expect((*cachedRunner)->telemetrySnapshot().prefixCacheHits == 4U, "turn4 records 4th prefix cache hit");

            cachedRunner->reset();
            coldRunner->reset();
            for (const auto& b : cachedCpuBackends)
                expect(b->liveBufferCount() == 0, "prefix cache opt cached runner frees all buffers");
            expect(cpuCold->liveBufferCount() == 0, "prefix cache opt cold runner frees all buffers");
        }
    }
}

/// @brief Verifies Qwen3.8 ChatML system/history prefix checkpoints across `\n` vs `\n\n` BPE merge (`REQ-019-43`).
/// @throws None (aborts via `expect` on assertion failure).
/// @satisfies REQ-019-43
void testQwen38TurnBoundaryPrefixCache()
{
    auto extractMsgContent = [](const std::string& wireBytes) -> std::string {
        const auto parsed = json::parse(extractBody(wireBytes));
        expect(parsed.has_value(), "qwen38 cache response parses as JSON");
        return parsed->find("choices")->asArray()[0].find("message")->find("content")->asString();
    };
    auto extractPromptAndCached = [](const std::string& wireBytes) -> std::pair<std::uint64_t, std::uint64_t> {
        const auto parsed = json::parse(extractBody(wireBytes));
        expect(parsed.has_value(), "qwen38 cache usage response parses as JSON");
        const auto* usage    = parsed->find("usage");
        const auto promptTok = static_cast<std::uint64_t>(usage->find("prompt_tokens")->asNumber());
        const auto* details  = usage->find("prompt_tokens_details");
        const auto cachedTok = details ? static_cast<std::uint64_t>(details->find("cached_tokens")->asNumber()) : 0ULL;
        return { promptTok, cachedTok };
    };

    SyntheticQwen4Opts q38Opts;
    q38Opts.chatTemplate        = "{{ '<tool_response>' }}";
    q38Opts.qwen38NewlineTokens = true;
    const auto ggufBytes        = buildSyntheticQwen4ExpGguf(q38Opts);

    auto cpuCached = std::make_shared<compute::CpuBackend>();
    herald::runner::Qwen4ExpRunnerOptions cachedOpts;
    cachedOpts.maxConcurrent    = 1;
    cachedOpts.maxContextTokens = 128;
    cachedOpts.enableThinking   = true;
    cachedOpts.enableMtp        = false;
    cachedOpts.prefixCacheSlots = 4;
    cachedOpts.kvGrow           = true;
    cachedOpts.kvGrowStep       = 8;
    cachedOpts.moeThreads       = 1;
    auto cachedRunner           = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(ggufBytes, cpuCached, cachedOpts);
    expect(cachedRunner.has_value() && (*cachedRunner)->config().usesQwen38ChatTemplate,
        "load qwen38 synthetic runner for turn-boundary prefix cache test");
    herald::server::InferenceServer cachedServer(**cachedRunner);

    auto cpuCold                                   = std::make_shared<compute::CpuBackend>();
    herald::runner::Qwen4ExpRunnerOptions coldOpts = cachedOpts;
    coldOpts.prefixCacheSlots                      = 0;
    auto coldRunner                                = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(ggufBytes, cpuCold, coldOpts);
    expect(coldRunner.has_value(), "load qwen38 cold baseline runner");
    herald::server::InferenceServer coldServer(**coldRunner);

    // Turn 1: cold miss captures system and history checkpoints before <think>\n.
    const std::string turn1 = R"({"model":"qwen3.8","messages":[{"role":"system","content":"hi"},{"role":"user","content":"hi"}],"temperature":0.0,"max_tokens":3})";
    const auto r1           = cachedServer.handleRawRequest(makePostRequest(turn1));
    const auto c1           = coldServer.handleRawRequest(makePostRequest(turn1));
    expect(r1.status == http::StatusCode::Ok && c1.status == http::StatusCode::Ok, "qwen38 turn1 HTTP 200");
    const auto [p1, hit1] = extractPromptAndCached(r1.wireBytes);
    expect(hit1 == 0 && p1 > 0, "qwen38 turn1 is cold miss");
    expect((*cachedRunner)->telemetrySnapshot().prefixCacheEntries == 2U,
        "qwen38 turn1 captures system and history checkpoints");

    // Turn 2: omitted reasoning_content causes <think>\n\n</think>\n\n to merge \n\n into single token;
    // must still hit Turn 1's history checkpoint with exact output parity.
    const std::string turn2 = R"({"model":"qwen3.8","messages":[{"role":"system","content":"hi"},{"role":"user","content":"hi"},{"role":"assistant","content":"hi"},{"role":"user","content":"hi"}],"temperature":0.0,"max_tokens":3})";
    const auto r2           = cachedServer.handleRawRequest(makePostRequest(turn2));
    const auto c2           = coldServer.handleRawRequest(makePostRequest(turn2));
    expect(r2.status == http::StatusCode::Ok && c2.status == http::StatusCode::Ok, "qwen38 turn2 HTTP 200");
    expect(extractMsgContent(r2.wireBytes) == extractMsgContent(c2.wireBytes),
        "qwen38 turn2 matches cold baseline verbatim");
    const auto [p2, hit2] = extractPromptAndCached(r2.wireBytes);
    expect(hit2 > 0 && hit2 < p2, "qwen38 turn2 hits history checkpoint despite \\n vs \\n\\n merge");
    expect((*cachedRunner)->telemetrySnapshot().prefixCacheHits == 1U, "qwen38 turn2 records 1st hit");

    // Turn 3: new conversation sharing only system prompt hits preserved system checkpoint.
    const std::string turn3 = R"({"model":"qwen3.8","messages":[{"role":"system","content":"hi"},{"role":"user","content":"hiih"}],"temperature":0.0,"max_tokens":3})";
    const auto r3           = cachedServer.handleRawRequest(makePostRequest(turn3));
    const auto c3           = coldServer.handleRawRequest(makePostRequest(turn3));
    expect(r3.status == http::StatusCode::Ok && c3.status == http::StatusCode::Ok, "qwen38 turn3 HTTP 200");
    expect(extractMsgContent(r3.wireBytes) == extractMsgContent(c3.wireBytes),
        "qwen38 turn3 matches cold baseline verbatim");
    const auto [p3, hit3] = extractPromptAndCached(r3.wireBytes);
    expect(hit3 > 0 && hit3 < hit2 && hit3 < p3, "qwen38 turn3 hits preserved system checkpoint");
    expect((*cachedRunner)->telemetrySnapshot().prefixCacheHits == 2U, "qwen38 turn3 records 2nd hit");

    cachedRunner->reset();
    coldRunner->reset();
    expect(cpuCached->liveBufferCount() == 0 && cpuCold->liveBufferCount() == 0,
        "qwen38 turn-boundary prefix cache runners free all buffers");
}

/// @brief Verifies host-RAM-aware OpenZFS PLE I/O mode selection and anonymous RAM parity (`REQ-019-02`).
/// @throws None (aborts via `expect` on assertion failure).
/// @satisfies REQ-019-08
void testPleIoModeDecision()
{
    using herald::runner::PleIoMode;
    using herald::runner::resolvePleIoMode;
    using herald::runner::shouldUseZfsPlePread;
    constexpr std::size_t giB     = 1024ULL * 1024ULL * 1024ULL;
    constexpr std::size_t ple10G  = 10ULL * giB;
    constexpr std::size_t mem30G  = 30ULL * giB;
    constexpr std::size_t mem14G  = 14ULL * giB;
    constexpr std::size_t maxSize = std::numeric_limits<std::size_t>::max();

    expect(resolvePleIoMode(PleIoMode::Auto, false, ple10G, mem14G) == PleIoMode::Mmap, "auto on non-ZFS keeps mmap");
    expect(resolvePleIoMode(PleIoMode::Auto, true, ple10G, mem30G) == PleIoMode::Ram, "auto on ZFS with 30 GiB picks anonymous ram");
    // REQ-019-29. A second copy can enter the file cache while the private table is populated.
    constexpr std::size_t threshold = 2U * ple10G + herald::runner::kPleMmapHeadroomBytes;
    expect(resolvePleIoMode(PleIoMode::Auto, true, ple10G, threshold) == PleIoMode::Ram, "allow both copies at the reserve boundary");
    expect(resolvePleIoMode(PleIoMode::Auto, true, ple10G, threshold - 1U) == PleIoMode::Pread, "preserve the final byte of headroom");
    expect(resolvePleIoMode(PleIoMode::Auto, true, maxSize, maxSize) == PleIoMode::Pread, "avoid doubling a maximum length");
    expect(resolvePleIoMode(PleIoMode::Ram, true, ple10G, 0U) == PleIoMode::Ram, "honour an explicit RAM request");
    expect(resolvePleIoMode(PleIoMode::Auto, true, ple10G, mem14G) == PleIoMode::Pread, "auto on ZFS with 14 GiB picks pread");
    expect(resolvePleIoMode(PleIoMode::Auto, true, ple10G, 0ULL) == PleIoMode::Pread, "auto on ZFS with unknown RAM picks pread");
    expect(resolvePleIoMode(PleIoMode::Auto, true, maxSize - 1ULL, mem30G) == PleIoMode::Pread, "auto handles headroom overflow via pread");
    expect(resolvePleIoMode(PleIoMode::Ram, false, ple10G, mem14G) == PleIoMode::Ram, "explicit ram overrides heuristic");
    expect(resolvePleIoMode(PleIoMode::Mmap, true, ple10G, mem14G) == PleIoMode::Mmap, "explicit mmap overrides ZFS heuristic");
    expect(resolvePleIoMode(PleIoMode::Pread, false, ple10G, mem30G) == PleIoMode::Pread, "explicit pread overrides non-ZFS heuristic");
    expect(!shouldUseZfsPlePread(PleIoMode::Auto, true, ple10G, mem30G), "auto ZFS ram does not use pread");
    expect(shouldUseZfsPlePread(PleIoMode::Auto, true, ple10G, mem14G), "auto ZFS tight RAM uses pread");

    const std::vector<std::byte> gguf = buildSyntheticQwen4ExpGguf();
    auto cpuMmap                      = std::make_shared<compute::CpuBackend>();
    auto cpuRam                       = std::make_shared<compute::CpuBackend>();
    herald::runner::Qwen4ExpRunnerOptions mmapOpts;
    mmapOpts.maxContextTokens = 64;
    mmapOpts.enableThinking   = false;
    mmapOpts.enableMtp        = false;
    mmapOpts.pleIoMode        = PleIoMode::Mmap;
    auto ramOpts              = mmapOpts;
    ramOpts.pleIoMode         = PleIoMode::Ram;
    auto mmapRunner           = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(gguf, cpuMmap, mmapOpts);
    auto ramRunner            = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(gguf, cpuRam, ramOpts);
    expect(mmapRunner.has_value() && ramRunner.has_value(), "load mmap and ram PLE synthetic runners");
    expect((*ramRunner)->activePleIoMode() == PleIoMode::Ram, "ram runner reports activePleIoMode() == Ram");
    const std::string body = R"({"model":"qwen4exp-ple","messages":[{"role":"user","content":"hi ok"}],"temperature":0.0,"max_tokens":6})";
    herald::server::InferenceServer mmapServer(**mmapRunner);
    herald::server::InferenceServer ramServer(**ramRunner);
    const auto mResp = mmapServer.handleRawRequest(makePostRequest(body));
    const auto rResp = ramServer.handleRawRequest(makePostRequest(body));
    expect((mResp.status == http::StatusCode::Ok) && (rResp.status == http::StatusCode::Ok), "PLE mmap and ram HTTP 200");
    const auto mJson = json::parse(extractBody(mResp.wireBytes));
    const auto rJson = json::parse(extractBody(rResp.wireBytes));
    expect(mJson->find("choices")->asArray()[0].find("message")->find("content")->asString()
            == rJson->find("choices")->asArray()[0].find("message")->find("content")->asString(),
        "PLE anonymous RAM matches mmap verbatim");
    ramRunner->reset();
    mmapRunner->reset();
    expect((cpuMmap->liveBufferCount() == 0U) && (cpuRam->liveBufferCount() == 0U), "PLE mode test frees all buffers");
}

/// @brief Verifies topology-aware `--split-mode auto` selection (`REQ-019-06`).
/// @throws None (aborts via `expect` on assertion failure).
/// @satisfies REQ-019-06
void testAutoSplitModeTopologyDecision()
{
    using herald::runner::shouldUseAutoTensorParallel;
    constexpr std::size_t giB = 1024ULL * 1024ULL * 1024ULL;
    const compute::DeviceTopologyInfo fast16A { .totalMemBytes = 16ULL * giB, .freeMemBytes = 16ULL * giB, .estPcieBandwidthGBps = 31.5, .pciBdf = { } };
    const compute::DeviceTopologyInfo fast16B { .totalMemBytes = 16ULL * giB, .freeMemBytes = 16ULL * giB, .estPcieBandwidthGBps = 31.5, .pciBdf = { } };
    const compute::DeviceTopologyInfo slowChipset { .totalMemBytes = 16ULL * giB, .freeMemBytes = 16ULL * giB, .estPcieBandwidthGBps = 3.94, .pciBdf = { } };
    const compute::DeviceTopologyInfo dispTight { .totalMemBytes = 16ULL * giB, .freeMemBytes = 13500ULL * 1024ULL * 1024ULL, .estPcieBandwidthGBps = 31.5, .pciBdf = { } };

    expect(shouldUseAutoTensorParallel(std::array { fast16A, fast16B }, false), "symmetric fast PCIe + VRAM selects TP");
    expect(!shouldUseAutoTensorParallel(std::array { fast16A, slowChipset }, false), "asymmetric chipset PCIe keeps PP");
    expect(!shouldUseAutoTensorParallel(std::array { dispTight, fast16B }, false), "asymmetric display VRAM keeps PP");
    expect(shouldUseAutoTensorParallel(std::array { fast16A, fast16B }, true), "DFlash2 active allows TP on symmetric GPUs");
    expect(!shouldUseAutoTensorParallel(std::array { fast16A }, false), "single GPU never selects TP");
}

/// @brief Verifies DFlash2 sliding-window prefix caching and rollback parity (`REQ-021-02`, `REQ-019-03`).
/// @throws None (aborts via `expect` on assertion failure).
/// @satisfies REQ-021-02
void testDFlash2PrefixCacheParity()
{
    const std::vector<std::byte> targetGguf = buildSyntheticQwen4ExpGguf();
    const std::vector<std::byte> dflashGguf = buildSyntheticDFlash2Gguf(64U, 8U);
    const std::filesystem::path dflashPath  = "/tmp/herald_test_dflash2_pcache.gguf";
    {
        std::ofstream ofs(dflashPath, std::ios::binary | std::ios::trunc);
        expect(ofs.is_open(), "create dflash2 prefix cache temp file");
        ofs.write(reinterpret_cast<const char*>(dflashGguf.data()), static_cast<std::streamsize>(dflashGguf.size()));
        expect(ofs.good(), "write dflash2 prefix cache temp file");
    }
    auto extractMsg = [](const std::string& wireBytes) -> std::string {
        const auto parsed = json::parse(extractBody(wireBytes));
        expect(parsed.has_value(), "dflash2 prefix cache response parses as JSON");
        return parsed->find("choices")->asArray()[0].find("message")->find("content")->asString();
    };
    auto cpuBase = std::make_shared<compute::CpuBackend>();
    herald::runner::Qwen4ExpRunnerOptions baseOpts;
    baseOpts.maxContextTokens = 128;
    baseOpts.enableThinking   = false;
    baseOpts.maxPrefillBatch  = 4;
    baseOpts.prefixCacheSlots = 0;
    baseOpts.gpuMoeLayers     = 2;
    baseOpts.enableMtp        = false;
    auto baseRunner           = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(targetGguf, cpuBase, baseOpts);
    expect(baseRunner.has_value(), "load dflash2 prefix cache baseline");
    herald::server::InferenceServer baseServer(**baseRunner);

    auto cpuDf                                   = std::make_shared<compute::CpuBackend>();
    herald::runner::Qwen4ExpRunnerOptions dfOpts = baseOpts;
    dfOpts.prefixCacheSlots                      = 4;
    dfOpts.mtpPMin                               = 0.0;
    dfOpts.dflashModelPath                       = dflashPath.string();
    auto dfRunner                                = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(targetGguf, cpuDf, dfOpts);
    std::error_code rmEc;
    std::filesystem::remove(dflashPath, rmEc);
    expect(dfRunner.has_value() && (*dfRunner)->dflashActive(), "load dflash2 prefix cache runner");
    herald::server::InferenceServer dfServer(**dfRunner);

    const std::string t1 = R"({"model":"qwen4exp-df","messages":[{"role":"user","content":"hi ok"}],"temperature":0.0,"max_tokens":6})";
    const auto r1        = dfServer.handleRawRequest(makePostRequest(t1));
    const auto c1        = baseServer.handleRawRequest(makePostRequest(t1));
    expect((r1.status == http::StatusCode::Ok) && (c1.status == http::StatusCode::Ok), "dflash2 pcache turn1 HTTP 200");
    const std::string reply1 = extractMsg(r1.wireBytes);
    expect(reply1 == extractMsg(c1.wireBytes), "dflash2 pcache turn1 matches baseline");

    const std::string t2 = std::string(R"({"model":"qwen4exp-df","messages":[{"role":"user","content":"hi ok"},{"role":"assistant","content":")")
        + reply1 + R"("},{"role":"user","content":"next"}],"temperature":0.0,"max_tokens":6})";
    const auto r2 = dfServer.handleRawRequest(makePostRequest(t2));
    const auto c2 = baseServer.handleRawRequest(makePostRequest(t2));
    expect((r2.status == http::StatusCode::Ok) && (c2.status == http::StatusCode::Ok), "dflash2 pcache turn2 HTTP 200");
    expect(extractMsg(r2.wireBytes) == extractMsg(c2.wireBytes), "dflash2 pcache turn2 live continuation matches baseline");

    const std::string t3 = R"({"model":"qwen4exp-df","messages":[{"role":"user","content":"hi ok"},{"role":"assistant","content":"ZZ"},{"role":"user","content":"alt"}],"temperature":0.0,"max_tokens":6})";
    const auto r3        = dfServer.handleRawRequest(makePostRequest(t3));
    const auto c3        = baseServer.handleRawRequest(makePostRequest(t3));
    expect((r3.status == http::StatusCode::Ok) && (c3.status == http::StatusCode::Ok), "dflash2 pcache turn3 HTTP 200");
    expect(extractMsg(r3.wireBytes) == extractMsg(c3.wireBytes), "dflash2 pcache turn3 diverged restore matches baseline");
    expect((*dfRunner)->telemetrySnapshot().prefixCacheHits >= 2U, "dflash2 pcache recorded >= 2 prefix cache hits");

    dfRunner->reset();
    baseRunner->reset();
    expect((cpuBase->liveBufferCount() == 0U) && (cpuDf->liveBufferCount() == 0U), "dflash2 pcache frees all buffers");
}

/// @brief Verifies `TP=2` on-device PLE ring parity and prefix caching against cold PP (`REQ-019-06`, `REQ-019-03`).
/// @throws None (aborts via `expect` on assertion failure).
/// @satisfies REQ-019-06
void testQwen4ExpTpPleParityAndPrefixCache()
{
    auto extractMsg = [](const std::string& wireBytes) -> std::string {
        const auto parsed = json::parse(extractBody(wireBytes));
        expect(parsed.has_value(), "TP+PLE response parses as JSON");
        return parsed->find("choices")->asArray()[0].find("message")->find("content")->asString();
    };
    auto escJson = [](std::string_view s) -> std::string {
        std::string out;
        for (const char c : s) {
            if ((c == '\\') || (c == '"')) {
                out.push_back('\\');
            }
            out.push_back(c);
        }
        return out;
    };
    const std::vector<std::byte> gguf = buildSyntheticQwen4ExpGguf(4U, 2U, 4U);
    auto cpuRef                       = std::make_shared<compute::CpuBackend>();
    herald::runner::Qwen4ExpRunnerOptions refOpts;
    refOpts.maxContextTokens = 128;
    refOpts.enableThinking   = false;
    refOpts.maxPrefillBatch  = 16;
    refOpts.gpuMoeLayers     = 2;
    refOpts.moeThreads       = 1;
    refOpts.prefixCacheSlots = 0;
    refOpts.enableMtp        = false;
    auto refRunner           = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(gguf, cpuRef, refOpts);
    expect(refRunner.has_value(), "load TP+PLE cold PP reference runner");
    herald::server::InferenceServer refServer(**refRunner);

    auto tp0                                     = std::make_shared<compute::CpuBackend>();
    auto tp1                                     = std::make_shared<compute::CpuBackend>();
    herald::runner::Qwen4ExpRunnerOptions tpOpts = refOpts;
    tpOpts.tensorParallel                        = true;
    tpOpts.prefixCacheSlots                      = 4;
    auto tpRunner                                = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(
        gguf, std::vector<std::shared_ptr<compute::Backend>> { tp0, tp1 }, tpOpts);
    expect(tpRunner.has_value() && ((*tpRunner)->deviceCount() == 2U), "load TP=2 PLE runner");
    herald::server::InferenceServer tpServer(**tpRunner);

    const std::string t1 = R"({"model":"qwen4exp-tp-ple","messages":[{"role":"user","content":"hi ok"}],"temperature":0.0,"max_tokens":4})";
    const auto r1        = tpServer.handleRawRequest(makePostRequest(t1));
    const auto c1        = refServer.handleRawRequest(makePostRequest(t1));
    expect((r1.status == http::StatusCode::Ok) && (c1.status == http::StatusCode::Ok), "TP+PLE turn1 HTTP 200");
    const std::string reply1 = extractMsg(r1.wireBytes);
    expect(reply1 == extractMsg(c1.wireBytes), "TP+PLE turn1 matches cold PP baseline");

    const std::string t2 = std::string(R"({"model":"qwen4exp-tp-ple","messages":[{"role":"user","content":"hi ok"},{"role":"assistant","content":")")
        + escJson(reply1) + R"("},{"role":"user","content":"next"}],"temperature":0.0,"max_tokens":4})";
    const auto r2 = tpServer.handleRawRequest(makePostRequest(t2));
    const auto c2 = refServer.handleRawRequest(makePostRequest(t2));
    expect((r2.status == http::StatusCode::Ok) && (c2.status == http::StatusCode::Ok), "TP+PLE turn2 HTTP 200");
    expect(extractMsg(r2.wireBytes) == extractMsg(c2.wireBytes), "TP+PLE turn2 continuation matches cold PP");

    const std::string t3 = R"({"model":"qwen4exp-tp-ple","messages":[{"role":"user","content":"hi ok"},{"role":"assistant","content":"ZZ"},{"role":"user","content":"alt"}],"temperature":0.0,"max_tokens":4})";
    const auto r3        = tpServer.handleRawRequest(makePostRequest(t3));
    const auto c3        = refServer.handleRawRequest(makePostRequest(t3));
    expect((r3.status == http::StatusCode::Ok) && (c3.status == http::StatusCode::Ok), "TP+PLE turn3 HTTP 200");
    expect(extractMsg(r3.wireBytes) == extractMsg(c3.wireBytes), "TP+PLE turn3 diverged restore matches cold PP");
    expect((*tpRunner)->telemetrySnapshot().prefixCacheHits >= 2U, "TP+PLE recorded prefix cache hits on turns 2 and 3");

    tpRunner->reset();
    refRunner->reset();
    expect((cpuRef->liveBufferCount() == 0U) && (tp0->liveBufferCount() == 0U) && (tp1->liveBufferCount() == 0U),
        "TP+PLE test frees all buffers with zero leaks");
}

/// @brief Exercises stochastic `SAM` draftless speculation and multi-turn proposer cache reuse (`REQ-020-02`).
/// @param[in] gguf Synthetic Qwen4Exp GGUF image.
/// @throws None (aborts via `expect` on assertion failure).
/// @satisfies REQ-020-02
void verifyStochasticSamQwen4Exp(const std::vector<std::byte>& gguf)
{
    auto cpu = std::make_shared<compute::CpuBackend>();
    herald::runner::Qwen4ExpRunnerOptions opts;
    opts.maxContextTokens = 128;
    opts.enableThinking   = false;
    opts.maxPrefillBatch  = 16;
    opts.gpuMoeLayers     = 2;
    opts.moeThreads       = 1;
    opts.prefixCacheSlots = 4;
    opts.enableMtp        = false;
    opts.specConfig       = speculative::NgramConfig {
        .kind    = speculative::NgramKind::Sam,
        .n       = 2U,
        .m       = 8U,
        .minHits = 1U,
        .specK   = 4U
    };
    auto runner = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(gguf, cpu, opts);
    expect(runner.has_value(), "load Qwen4Exp stochastic SAM runner");
    herald::server::InferenceServer server(**runner);

    for (const int seed : { 1, 2, 3, 4, 5, 6 }) {
        const std::string t1 = std::string(R"({"model":"qwen4exp-sam","messages":[{"role":"user","content":"hi ho hk ih io ik oh oi ok kh ki ko"}],"temperature":0.7,"seed":)")
            + std::to_string(seed) + R"(,"max_tokens":12})";
        const auto r1 = server.handleRawRequest(makePostRequest(t1));
        expect(r1.status == http::StatusCode::Ok, "stochastic SAM turn1 HTTP 200");
        const auto j1 = json::parse(extractBody(r1.wireBytes));
        expect(j1.has_value() && json::validate(*j1, herald::types::chatCompletionResponseSchema()).has_value(),
            "stochastic SAM turn1 schema valid");

        const std::string t2 = std::string(R"({"model":"qwen4exp-sam","messages":[{"role":"user","content":"hi ho hk ih io ik oh oi ok kh ki ko"},{"role":"assistant","content":"hi ok"},{"role":"user","content":"hi ho hk ih io ik"}],"temperature":0.7,"seed":)")
            + std::to_string(seed) + R"(,"max_tokens":12})";
        const auto r2 = server.handleRawRequest(makePostRequest(t2));
        expect(r2.status == http::StatusCode::Ok, "stochastic SAM turn2 HTTP 200");
    }
    expect((*runner)->telemetrySnapshot().specDraftsProposedTotal > 0U, "stochastic SAM proposed drafts > 0");

    runner->reset();
    expect(cpu->liveBufferCount() == 0U, "stochastic SAM runner frees all buffers");
}

/// @brief Exercises stochastic `DFlash2` speculation at `temperature = 0.7` (`REQ-021-02`).
/// @param[in] targetGguf Synthetic Qwen4Exp GGUF image.
/// @throws None (aborts via `expect` on assertion failure).
/// @satisfies REQ-021-02
void verifyStochasticDflashQwen4Exp(const std::vector<std::byte>& targetGguf)
{
    const std::vector<std::byte> dflashGguf = buildSyntheticDFlash2Gguf(64U, 8U);
    const std::filesystem::path dflashPath  = "/tmp/herald_test_dflash2_stoch.gguf";
    {
        std::ofstream ofs(dflashPath, std::ios::binary | std::ios::trunc);
        expect(ofs.is_open(), "create stochastic dflash2 temp file");
        ofs.write(reinterpret_cast<const char*>(dflashGguf.data()), static_cast<std::streamsize>(dflashGguf.size()));
        expect(ofs.good(), "write stochastic dflash2 temp file");
    }
    auto cpu = std::make_shared<compute::CpuBackend>();
    herald::runner::Qwen4ExpRunnerOptions opts;
    opts.maxContextTokens = 64;
    opts.maxPrefillBatch  = 4;
    opts.prefixCacheSlots = 0;
    opts.gpuMoeLayers     = 2;
    opts.enableMtp        = false;
    opts.mtpPMin          = 0.0;
    opts.dflashModelPath  = dflashPath.string();
    auto runner           = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(targetGguf, cpu, opts);
    std::error_code rmEc;
    std::filesystem::remove(dflashPath, rmEc);
    expect(runner.has_value() && (*runner)->dflashActive(), "load Qwen4Exp stochastic DFlash2 runner");

    herald::server::InferenceServer server(**runner);
    for (const int seed : { 1, 2, 3, 4, 5, 6 }) {
        const std::string body = std::string(R"({"model":"qwen4exp-dflash","messages":[{"role":"user","content":"hi ok"}],"temperature":0.7,"seed":)")
            + std::to_string(seed) + R"(,"max_tokens":10,"stream":false})";
        const auto resp = server.handleRawRequest(makePostRequest(body));
        expect(resp.status == http::StatusCode::Ok, "stochastic DFlash2 HTTP 200");
    }
    expect((*runner)->telemetrySnapshot().mtpDraftsProposedTotal > 0U, "stochastic DFlash2 proposed drafts > 0");

    runner->reset();
    expect(cpu->liveBufferCount() == 0U, "stochastic DFlash2 runner frees all buffers");
}

/// @brief Tests stochastic `SAM` and `DFlash2` speculation on `Qwen4ExpModelRunner` (`REQ-020-02`, `REQ-021-02`).
/// @throws None (aborts via `expect` on assertion failure).
/// @satisfies REQ-020-02
void testQwen4ExpStochasticSpecAndProposerCache()
{
    const std::vector<std::byte> gguf = buildSyntheticQwen4ExpGguf();
    verifyStochasticSamQwen4Exp(gguf);
    verifyStochasticDflashQwen4Exp(gguf);
}

/// @brief Stub runner emitting an empty first-token sentinel before a buffered tool call (`REQ-003-02`, `REQ-013-03`).
/// @satisfies REQ-013-03
struct BufferedToolCallRunner final : public herald::runner::ModelRunner {
    std::vector<std::string>* wireFrames { nullptr }; ///< Sink frame log sampled right after sentinel delivery.
    std::size_t framesAfterSentinel { 0U }; ///< Count of frames flushed before the tool call event arrived.

    /// @brief Always grants a capacity slot for deterministic testing.
    /// @return `true`.
    /// @throws None (noexcept).
    [[nodiscard]] bool tryAcquireSlot() noexcept override { return true; }

    /// @brief Releases capacity slot (no-op).
    /// @throws None (noexcept).
    void releaseSlot() noexcept override { }

    /// @brief Builds the tool call + terminal event pair used by both sync and streaming paths.
    /// @return Populated `ToolCall` record.
    /// @throws std::bad_alloc if strings fail to allocate.
    [[nodiscard]] static herald::types::ToolCall makeSampleToolCall()
    {
        return herald::types::ToolCall {
            .id       = "call_buf_0",
            .type     = "function",
            .function = herald::types::ToolCallFunction { .name = "ping", .arguments = R"({"ok":true})" }
        };
    }

    /// @brief Returns non-streaming buffered tool-call output.
    /// @param[in] request Ignored chat request.
    /// @return `GenerationOutput` ending with `FinishReason::ToolCalls`.
    /// @throws std::bad_alloc if event allocation fails.
    [[nodiscard]] std::expected<GenerationOutput, herald::types::APIError> generate(
        const herald::types::ChatCompletionRequest& request) override
    {
        (void)request;
        GenerationOutput out;
        out.events.push_back(herald::types::TokenEvent { .text = { }, .toolCall = makeSampleToolCall(), .isFinal = false });
        out.events.push_back(herald::types::TokenEvent { .text = { }, .isFinal = true, .finishReason = herald::types::FinishReason::ToolCalls });
        out.usage = *herald::types::makeTokenUsage(4U, 2U);
        return out;
    }

    /// @brief Streams an empty sentinel token before the tool-call delta to verify early header commit.
    /// @param[in] request Ignored chat request.
    /// @param[in] onToken Streaming callback.
    /// @return Validated `TokenUsage`.
    /// @throws std::bad_alloc if event allocation fails.
    [[nodiscard]] std::expected<herald::types::TokenUsage, herald::types::APIError> generateStreaming(
        const herald::types::ChatCompletionRequest& request,
        const TokenCallback& onToken) override
    {
        (void)request;
        (void)onToken(herald::types::TokenEvent { .text = { } });
        framesAfterSentinel = (wireFrames != nullptr) ? wireFrames->size() : 0U;
        (void)onToken(herald::types::TokenEvent { .text = { }, .toolCall = makeSampleToolCall(), .isFinal = false });
        (void)onToken(herald::types::TokenEvent { .text = { }, .isFinal = true, .finishReason = herald::types::FinishReason::ToolCalls });
        return *herald::types::makeTokenUsage(4U, 2U);
    }
};

/// @brief Verifies immediate SSE header commit and role-only first delta on buffered tool calls (`REQ-003-02`, `REQ-013-03`).
/// @throws None (aborts via `expect` on assertion failure).
/// @satisfies REQ-003-03
void testStreamingBufferedToolCallImmediateHeaders()
{
    std::vector<std::string> frames;
    BufferedToolCallRunner runner;
    runner.wireFrames = &frames;
    herald::server::InferenceServer server(runner);

    const std::string streamBody = R"({"model":"qwen3.5","messages":[{"role":"user","content":"call ping"}],"stream":true})";
    const auto streamResp        = server.handleRawRequest(makePostRequest(streamBody), [&](std::string_view chunk) {
        frames.emplace_back(chunk);
    });
    expect(streamResp.status == http::StatusCode::Ok, "buffered tool call stream HTTP 200");
    expect(streamResp.headersCommitted && streamResp.doneEmitted, "buffered tool call stream committed and terminated");
    expect(runner.framesAfterSentinel >= 2U, "empty sentinel flushed SSE headers and role-only delta before tool_call arrived");
    expect(frames[0].find("text/event-stream") != std::string::npos, "first frame holds SSE headers");
    const std::size_t dataStart = frames[1].find("data: ");
    expect(dataStart != std::string::npos, "sentinel frame contains SSE data prefix");
    const std::size_t dataEnd        = frames[1].find("\n\n", dataStart);
    const std::string_view firstData = std::string_view(frames[1]).substr(dataStart + 6U, dataEnd - (dataStart + 6U));
    const auto firstJson             = json::parse(firstData);
    expect(firstJson.has_value() && json::validate(*firstJson, herald::types::chatCompletionChunkSchema()).has_value(),
        "role-only sentinel chunk matches chat_completion_chunk.schema.json");
    const json::Value* deltaObj = firstJson->find("choices")->asArray()[0].find("delta");
    expect((deltaObj->find("role") != nullptr) && (deltaObj->find("role")->asString() == "assistant") && (deltaObj->find("content") == nullptr),
        "sentinel delta carries role=assistant without content");
    std::string allWire;
    for (const std::string& f : frames) {
        allWire.append(f);
    }
    expect(allWire.find(R"("finish_reason":"tool_calls")") != std::string::npos, "stream finishes with tool_calls");

    const std::string syncBody = R"({"model":"qwen3.5","messages":[{"role":"user","content":"call ping"}],"stream":false})";
    const auto syncResp        = server.handleRawRequest(makePostRequest(syncBody));
    expect(syncResp.status == http::StatusCode::Ok, "buffered tool call non-streaming HTTP 200");
    const auto syncJson = json::parse(extractBody(syncResp.wireBytes));
    expect(syncJson.has_value() && json::validate(*syncJson, herald::types::chatCompletionResponseSchema()).has_value(),
        "non-streaming buffered tool call response valid");
    expect(syncJson->find("choices")->asArray()[0].find("finish_reason")->asString() == "tool_calls",
        "non-streaming finish_reason remains tool_calls");
}

/// @brief Tests TP geometric `--kv-grow` parity against non-growing baseline (`REQ-019-01`, `REQ-019-03`).
/// @throws None (aborts via `expect` on assertion failure).
/// @satisfies REQ-019-06
void testQwen4ExpTpKvGrowParity()
{
    auto extractMsg = [](const std::string& wireBytes) -> std::string {
        const auto parsed = json::parse(extractBody(wireBytes));
        expect(parsed.has_value(), "TP kvGrow response parses as JSON");
        return parsed->find("choices")->asArray()[0].find("message")->find("content")->asString();
    };
    const std::vector<std::byte> gguf = buildSyntheticQwen4ExpGguf(4U, 2U, 4U);
    herald::runner::Qwen4ExpRunnerOptions opts;
    opts.maxContextTokens = 64;
    opts.enableThinking   = false;
    opts.maxPrefillBatch  = 8;
    opts.gpuMoeLayers     = 2;
    opts.moeThreads       = 1;
    opts.prefixCacheSlots = 0;
    opts.enableMtp        = false;
    opts.tensorParallel   = true;
    opts.kvGrow           = false;

    auto base0      = std::make_shared<compute::CpuBackend>();
    auto base1      = std::make_shared<compute::CpuBackend>();
    auto baseRunner = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(
        gguf, std::vector<std::shared_ptr<compute::Backend>> { base0, base1 }, opts);
    expect(baseRunner.has_value(), "load TP=2 non-growing baseline runner");

    auto grow0      = std::make_shared<compute::CpuBackend>();
    auto grow1      = std::make_shared<compute::CpuBackend>();
    opts.kvGrow     = true;
    opts.kvGrowStep = 4;
    auto growRunner = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(
        gguf, std::vector<std::shared_ptr<compute::Backend>> { grow0, grow1 }, opts);
    expect(growRunner.has_value(), "load TP=2 kvGrow runner");

    herald::server::InferenceServer baseServer(**baseRunner);
    herald::server::InferenceServer growServer(**growRunner);
    const std::string req = R"({"model":"qwen4exp-tp-kvgrow","messages":[{"role":"user","content":"hi ho hk ih io ik oh oi ok"}],"temperature":0.0,"max_tokens":6})";
    const auto baseResp   = baseServer.handleRawRequest(makePostRequest(req));
    const auto growResp   = growServer.handleRawRequest(makePostRequest(req));
    expect((baseResp.status == http::StatusCode::Ok) && (growResp.status == http::StatusCode::Ok), "TP kvGrow HTTP 200");
    expect(extractMsg(growResp.wireBytes) == extractMsg(baseResp.wireBytes), "TP kvGrow greedy matches non-growing TP baseline");

    baseRunner->reset();
    growRunner->reset();
    expect((base0->liveBufferCount() == 0U) && (base1->liveBufferCount() == 0U), "TP baseline frees all buffers");
    expect((grow0->liveBufferCount() == 0U) && (grow1->liveBufferCount() == 0U), "TP kvGrow frees all buffers");
}

/// @brief Tests TP=2 batched prefill (`batch = 20`) and DFlash2 verify (`batch = 4`) parity vs single-device (`REQ-019-06`, `REQ-020-02`).
/// @throws None (aborts via `expect` on assertion failure).
/// @satisfies REQ-019-06
void testQwen4ExpTpBatch20AndVerifyParity()
{
    auto extractMsg = [](const std::string& wireBytes) -> std::string {
        const auto parsed = json::parse(extractBody(wireBytes));
        expect(parsed.has_value(), "TP batch20 response parses as JSON");
        return parsed->find("choices")->asArray()[0].find("message")->find("content")->asString();
    };
    const std::vector<std::byte> gguf       = buildSyntheticQwen4ExpGguf(4U, 2U, 4U);
    const std::vector<std::byte> dflashGguf = buildSyntheticDFlash2Gguf(128U, 8U);
    const std::filesystem::path dflashPath  = "/tmp/herald_test_dflash2_tp_b20.gguf";
    {
        std::ofstream ofs(dflashPath, std::ios::binary | std::ios::trunc);
        expect(ofs.is_open(), "create dflash2 tp batch20 temp file");
        ofs.write(reinterpret_cast<const char*>(dflashGguf.data()), static_cast<std::streamsize>(dflashGguf.size()));
        expect(ofs.good(), "write dflash2 tp batch20 temp file");
    }
    herald::runner::Qwen4ExpRunnerOptions refOpts;
    refOpts.maxContextTokens = 128;
    refOpts.enableThinking   = false;
    refOpts.maxPrefillBatch  = 24;
    refOpts.gpuMoeLayers     = 2;
    refOpts.moeThreads       = 1;
    refOpts.prefixCacheSlots = 0;
    refOpts.enableMtp        = false;
    refOpts.mtpPMin          = 0.0;
    refOpts.dflashModelPath  = dflashPath.string();

    auto refCpu    = std::make_shared<compute::CpuBackend>();
    auto refRunner = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(gguf, refCpu, refOpts);
    expect(refRunner.has_value() && (*refRunner)->dflashActive(), "load 1-device DFlash2 reference for TP batch20 parity");

    herald::runner::Qwen4ExpRunnerOptions tpOpts = refOpts;
    tpOpts.tensorParallel                        = true;
    auto tp0                                     = std::make_shared<compute::CpuBackend>();
    auto tp1                                     = std::make_shared<compute::CpuBackend>();
    auto tpRunner                                = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(
        gguf, std::vector<std::shared_ptr<compute::Backend>> { tp0, tp1 }, tpOpts);
    std::error_code rmEc;
    std::filesystem::remove(dflashPath, rmEc);
    expect(tpRunner.has_value() && (*tpRunner)->dflashActive(), "load TP=2 DFlash2 runner for batch20 and verify parity");

    herald::server::InferenceServer refServer(**refRunner);
    herald::server::InferenceServer tpServer(**tpRunner);
    const std::string req = R"({"model":"qwen4exp-tp-b20","messages":[{"role":"user","content":"hi ho hk ih io ik oh oi ok kh ki ko hi ho hk ih io ik oh oi ok kh ki ko"}],"temperature":0.0,"max_tokens":10,"stream":false})";
    const auto refResp    = refServer.handleRawRequest(makePostRequest(req));
    const auto tpResp     = tpServer.handleRawRequest(makePostRequest(req));
    expect((refResp.status == http::StatusCode::Ok) && (tpResp.status == http::StatusCode::Ok), "TP batch20 HTTP 200");
    expect(extractMsg(tpResp.wireBytes) == extractMsg(refResp.wireBytes), "TP batch20+DFlash2 greedy matches 1-device reference");
    expect((*tpRunner)->telemetrySnapshot().mtpDraftsProposedTotal > 0U, "TP DFlash2 proposed verify drafts > 0");

    refRunner->reset();
    tpRunner->reset();
    expect((refCpu->liveBufferCount() == 0U) && (tp0->liveBufferCount() == 0U) && (tp1->liveBufferCount() == 0U),
        "TP batch20/verify parity frees all buffers");
}

/// @brief Tests on-device strided `DFlash2` tap parity at `batch = 16` (`> kMaxSpecBatch`) (`REQ-021-02`).
/// @throws None (aborts via `expect` on assertion failure).
/// @satisfies REQ-021-02
void testDFlash2StridedTapBatch16Parity()
{
    const std::vector<std::byte> targetGguf = buildSyntheticQwen4ExpGguf();
    const std::vector<std::byte> dflashGguf = buildSyntheticDFlash2Gguf(128U, 8U);
    const std::filesystem::path dflashPath  = "/tmp/herald_test_dflash2_tap16.gguf";
    {
        std::ofstream ofs(dflashPath, std::ios::binary | std::ios::trunc);
        expect(ofs.is_open(), "create dflash2 tap16 temp file");
        ofs.write(reinterpret_cast<const char*>(dflashGguf.data()), static_cast<std::streamsize>(dflashGguf.size()));
        expect(ofs.good(), "write dflash2 tap16 temp file");
    }
    auto makeRunner = [&](std::size_t maxBatch) {
        auto cpu = std::make_shared<compute::CpuBackend>();
        herald::runner::Qwen4ExpRunnerOptions opts;
        opts.maxContextTokens = 128;
        opts.enableThinking   = false;
        opts.maxPrefillBatch  = maxBatch;
        opts.prefixCacheSlots = 0;
        opts.gpuMoeLayers     = 2;
        opts.enableMtp        = false;
        opts.mtpPMin          = 0.0;
        opts.dflashModelPath  = dflashPath.string();
        auto r                = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(targetGguf, cpu, opts);
        expect(r.has_value() && (*r)->dflashActive(), "load DFlash2 tap16 runner");
        return std::pair { cpu, std::move(*r) };
    };
    auto [seqCpu, seqRunner]     = makeRunner(1U);
    auto [batchCpu, batchRunner] = makeRunner(16U);
    std::error_code rmEc;
    std::filesystem::remove(dflashPath, rmEc);

    herald::server::InferenceServer seqServer(*seqRunner);
    herald::server::InferenceServer batchServer(*batchRunner);
    const std::string req = R"({"model":"qwen4exp-dflash-tap16","messages":[{"role":"user","content":"hi ho hk ih io ik oh oi ok kh ki ko hi ho hk ih"}],"temperature":0.0,"max_tokens":8,"stream":false})";
    const auto seqResp    = seqServer.handleRawRequest(makePostRequest(req));
    const auto batchResp  = batchServer.handleRawRequest(makePostRequest(req));
    expect((seqResp.status == http::StatusCode::Ok) && (batchResp.status == http::StatusCode::Ok), "tap16 HTTP 200");
    const auto seqJson   = json::parse(extractBody(seqResp.wireBytes));
    const auto batchJson = json::parse(extractBody(batchResp.wireBytes));
    expect(seqJson.has_value() && batchJson.has_value(), "tap16 JSON parses");
    expect(batchJson->find("choices")->asArray()[0].find("message")->find("content")->asString()
            == seqJson->find("choices")->asArray()[0].find("message")->find("content")->asString(),
        "DFlash2 batch=16 strided tap matches sequential batch=1 greedy output");

    seqRunner.reset();
    batchRunner.reset();
    expect((seqCpu->liveBufferCount() == 0U) && (batchCpu->liveBufferCount() == 0U), "tap16 frees all buffers");
}

/// @brief Stub runner emitting repeated empty keep-alive probes simulating buffered `<tool_call>` decoding (`REQ-003-03`, `REQ-013-05`).
/// @satisfies REQ-003-02
struct SilentHeartbeatRunner final : public herald::runner::ModelRunner {
    std::atomic<std::size_t> probesSent { 0U }; ///< Count of empty sentinel/keep-alive frames delivered.

    /// @brief Always grants a capacity slot.
    /// @return `true`.
    /// @throws None (noexcept).
    [[nodiscard]] bool tryAcquireSlot() noexcept override { return true; }

    /// @brief Releases capacity slot (no-op).
    /// @throws None (noexcept).
    void releaseSlot() noexcept override { }

    /// @brief Returns empty output for health-check follow-up requests.
    /// @param[in] request Ignored request.
    /// @return Minimal `GenerationOutput`.
    /// @throws std::bad_alloc if event allocation fails.
    [[nodiscard]] std::expected<GenerationOutput, herald::types::APIError> generate(
        const herald::types::ChatCompletionRequest& request) override
    {
        (void)request;
        GenerationOutput out;
        out.events.push_back(herald::types::TokenEvent { .text = "ok", .isFinal = false });
        out.events.push_back(herald::types::TokenEvent { .text = { }, .isFinal = true, .finishReason = herald::types::FinishReason::Stop });
        out.usage = *herald::types::makeTokenUsage(4U, 1U);
        return out;
    }

    /// @brief Streams empty sentinel and keep-alive events until `onToken` returns `false`.
    /// @param[in] request Ignored request.
    /// @param[in] onToken Streaming callback.
    /// @return Validated `TokenUsage`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<herald::types::TokenUsage, herald::types::APIError> generateStreaming(
        const herald::types::ChatCompletionRequest& request,
        const TokenCallback& onToken) override
    {
        (void)request;
        probesSent.store(0U, std::memory_order_relaxed);
        for (std::size_t i = 0U; i < 200U; ++i) {
            probesSent.fetch_add(1U, std::memory_order_relaxed);
            if (!onToken(herald::types::TokenEvent { .text = { } })) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        (void)onToken(herald::types::TokenEvent { .text = { }, .isFinal = true, .finishReason = herald::types::FinishReason::Stop });
        return *herald::types::makeTokenUsage(4U, probesSent.load(std::memory_order_relaxed));
    }
};

/// @brief Verifies `defaultMaxTokens` caps omitted `max_tokens` while honouring explicit overrides (`REQ-019-02`).
/// @throws None (aborts via `expect` on assertion failure).
/// @satisfies REQ-006-02
void testQwen4ExpDefaultMaxTokensCap()
{
    const auto ggufBytes = buildSyntheticQwen4ExpGguf();
    auto cpu             = std::make_shared<compute::CpuBackend>();
    herald::runner::Qwen4ExpRunnerOptions opts;
    opts.maxConcurrent    = 1;
    opts.maxContextTokens = 64;
    opts.defaultMaxTokens = 3;
    opts.enableThinking   = false;
    opts.enableMtp        = false;
    opts.prefixCacheSlots = 0;
    opts.moeThreads       = 1;
    auto runner           = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(ggufBytes, cpu, opts);
    expect(runner.has_value(), "load qwen4exp runner for defaultMaxTokens test");
    herald::server::InferenceServer server(**runner);

    const std::string omittedBody = R"({"model":"qwen4exp-tiny","messages":[{"role":"user","content":"hi"}],"temperature":0.0})";
    const auto omittedResp        = server.handleRawRequest(makePostRequest(omittedBody));
    expect(omittedResp.status == http::StatusCode::Ok, "omitted max_tokens HTTP 200");
    const auto omittedJson = json::parse(extractBody(omittedResp.wireBytes));
    expect(omittedJson.has_value(), "omitted max_tokens JSON valid");
    const auto omittedToks = static_cast<std::uint64_t>(omittedJson->find("usage")->find("completion_tokens")->asNumber());
    expect(omittedToks <= 3U, "defaultMaxTokens caps omitted max_tokens to 3");

    const std::string explicitBody = R"({"model":"qwen4exp-tiny","messages":[{"role":"user","content":"hi"}],"temperature":0.0,"max_tokens":5})";
    const auto explicitResp        = server.handleRawRequest(makePostRequest(explicitBody));
    expect(explicitResp.status == http::StatusCode::Ok, "explicit max_tokens HTTP 200");
    const auto explicitJson = json::parse(extractBody(explicitResp.wireBytes));
    expect(explicitJson.has_value(), "explicit max_tokens JSON valid");
    const auto explicitToks = static_cast<std::uint64_t>(explicitJson->find("usage")->find("completion_tokens")->asNumber());
    expect(explicitToks > 3U && explicitToks <= 5U, "explicit max_tokens overrides defaultMaxTokens");

    runner->reset();
    expect(cpu->liveBufferCount() == 0U, "defaultMaxTokens test frees all buffers");
}

/// @brief Verifies `cancelQueuedSlots()` aborts an active streaming decode promptly (`REQ-014-03`).
/// @throws None (aborts via `expect` on assertion failure).
/// @satisfies REQ-014-03
void testQwen4ExpShutdownCancelActiveDecode()
{
    const auto ggufBytes = buildSyntheticQwen4ExpGguf();
    auto cpu             = std::make_shared<compute::CpuBackend>();
    herald::runner::Qwen4ExpRunnerOptions opts;
    opts.maxConcurrent    = 1;
    opts.maxContextTokens = 96;
    opts.enableThinking   = false;
    opts.enableMtp        = false;
    opts.prefixCacheSlots = 0;
    opts.moeThreads       = 1;
    auto runner           = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(ggufBytes, cpu, opts);
    expect(runner.has_value(), "load qwen4exp runner for shutdown cancel test");

    const herald::types::ChatCompletionRequest req {
        .model       = "qwen4exp-tiny",
        .messages    = { herald::types::ChatMessage { .role = herald::types::MessageRole::User, .content = "hi", .toolCalls = { } } },
        .stream      = true,
        .maxTokens   = 40,
        .temperature = 0.0,
        .topP        = 1.0,
        .stop        = { }
    };
    std::size_t events = 0U;
    const auto usage   = (*runner)->generateStreaming(req, [&](const herald::types::TokenEvent& ev) {
        if (!ev.isFinal) {
            ++events;
            if (events == 2U) {
                (*runner)->cancelQueuedSlots();
            }
        }
        return true;
    });
    expect(usage.has_value() && (usage->completionTokens < 10U), "cancelQueuedSlots aborts active decode early");
    runner->reset();
    expect(cpu->liveBufferCount() == 0U, "shutdown cancel test frees all buffers");
}

/// @brief Verifies SSE keep-alive comments detect peer disconnects during buffered `<tool_call>` output (`REQ-003-03`, `REQ-013-05`).
/// @throws None (aborts via `expect` on assertion failure).
/// @satisfies REQ-003-02
void testBufferedToolCallKeepAliveDisconnect()
{
    SilentHeartbeatRunner runner;
    herald::server::InferenceServer server(runner);
    herald::server::TcpServerConfig cfg;
    cfg.host                 = "127.0.0.1";
    cfg.port                 = 0;
    cfg.maxConnections       = 2;
    cfg.readTimeoutMs        = 300;
    cfg.maxKeepAliveRequests = 1;
    auto bound               = herald::server::TcpServer::bind(server, cfg);
    expect(bound.has_value(), "bind TcpServer for buffered heartbeat disconnect test");
    herald::server::TcpServer* tcp = bound->get();
    std::thread serverThread([tcp]() { tcp->serve(); });

    const std::string streamBody = R"({"model":"qwen3.5","messages":[{"role":"user","content":"tool"}],"stream":true})";
    const int fd                 = connectLoopback(tcp->boundPort());
    sendAllLoopback(fd, makePostRequest(streamBody));
    char buf[1024];
    const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    expect(n > 0 && std::string_view(buf, static_cast<std::size_t>(n)).find("text/event-stream") != std::string_view::npos,
        "heartbeat disconnect test received SSE headers");
    ::close(fd);

    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    expect(runner.probesSent.load(std::memory_order_relaxed) < 200U,
        "SSE keep-alive probes abort generation after peer disconnect");

    const int fdAfter = connectLoopback(tcp->boundPort());
    sendAllLoopback(fdAfter, makePostRequest(R"({"model":"qwen3.5","messages":[{"role":"user","content":"ok"}]})"));
    const std::string respAfter = readAllLoopback(fdAfter);
    ::close(fdAfter);
    expect(respAfter.starts_with("HTTP/1.1 200 OK\r\n"), "server stays healthy after buffered heartbeat disconnect");

    tcp->requestStop();
    serverThread.join();
}

/// @brief Generates greedy token text for a synthetic Qwen4Exp fixture (`REQ-019-33`, `REQ-019-34`).
/// @param[in] gguf Synthetic GGUF bytes.
/// @param[in] opts Runner options.
/// @param[in] tp Attach two CPU backends when `true`.
/// @return Generated text vector (one entry per non-final event).
/// @throws std::bad_alloc if vector allocation fails.
/// @satisfies REQ-019-34
std::vector<std::string> runQwen4Fixture(
    const std::vector<std::byte>& gguf,
    const herald::runner::Qwen4ExpRunnerOptions& opts,
    bool tp)
{
    auto b0 = std::make_shared<compute::CpuBackend>();
    auto b1 = std::make_shared<compute::CpuBackend>();
    std::vector<std::shared_ptr<compute::Backend>> devs { b0 };
    if (tp) {
        devs.push_back(b1);
    }
    auto runner = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(gguf, devs, opts);
    expect(runner.has_value(), "load Qwen4Exp fixture runner");
    herald::types::ChatCompletionRequest req;
    req.messages.push_back(herald::types::ChatMessage { .role = herald::types::MessageRole::User, .content = "hi hi hi hi hi", .toolCalls = { } });
    req.maxTokens   = 4;
    req.temperature = 0.0;
    const auto out  = (*runner)->generate(req);
    expect(out.has_value(), "generate Qwen4Exp fixture output");
    std::vector<std::string> texts;
    for (const auto& ev : out->events) {
        if (!ev.isFinal) {
            texts.push_back(ev.text);
        }
    }
    runner->reset();
    expect((b0->liveBufferCount() == 0U) && (b1->liveBufferCount() == 0U), "fixture frees all buffers");
    return texts;
}

/// @brief Tests directory model path resolution (`REQ-023-05`).
/// @throws None (aborts via `expect` on failure).
/// @satisfies REQ-023-05
void testResolveModelDirCases()
{
    namespace fs       = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / ("herald_dir_test_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(tmp, ec);
    const fs::path iqDir = tmp / "IQ1_M";
    fs::create_directories(iqDir, ec);
    const auto touch = [](const fs::path& p) {
        std::ofstream ofs(p, std::ios::binary);
        ofs << "gguf";
    };
    touch(tmp / "mmproj-Qwen3.8-BF16.gguf");
    const fs::path shard1 = iqDir / "model-00001-of-00002.gguf";
    touch(shard1);
    touch(iqDir / "model-00002-of-00002.gguf");
    const auto rRoot = herald::runner::resolveModelPath(tmp.string());
    const auto rSub  = herald::runner::resolveModelPath(iqDir.string());
    expect(rRoot.has_value() && (*rRoot == shard1.string()), "resolveModelPath root skips mmproj and shard2");
    expect(rSub.has_value() && (*rSub == shard1.string()), "resolveModelPath subdir picks shard1");
    const fs::path q4Dir = tmp / "Q4_K_M";
    fs::create_directories(q4Dir, ec);
    touch(q4Dir / "model-00001-of-00002.gguf");
    expect(!herald::runner::resolveModelPath(tmp.string()).has_value(), "resolveModelPath rejects ambiguous quants");
    const fs::path emptyDir = tmp / "empty";
    fs::create_directories(emptyDir, ec);
    expect(!herald::runner::resolveModelPath(emptyDir.string()).has_value(), "resolveModelPath rejects empty dir");
    fs::remove_all(tmp, ec);
}

/// @brief Tests directory resolution, unfused Qwen4Exp parity, and small-block MoE experts (`REQ-019-33`, `REQ-019-34`, `REQ-019-35`, `REQ-023-05`).
/// @throws None (aborts via `expect` on failure).
/// @satisfies REQ-023-05
void testModelDirAndUnfusedQwen4Exp()
{
    testResolveModelDirCases();

    herald::runner::Qwen4ExpRunnerOptions base;
    base.maxContextTokens = 128;
    base.enableThinking   = false;
    base.maxPrefillBatch  = 16;
    base.gpuMoeLayers     = 2;
    base.moeThreads       = 1;
    base.prefixCacheSlots = 0;
    base.enableMtp        = false;

    const auto fusedGguf   = buildSyntheticQwen4ExpGguf(SyntheticQwen4Opts { .qHeads = 4U, .kvHeads = 2U, .ssmRank = 4U });
    const auto unfusedGguf = buildSyntheticQwen4ExpGguf(SyntheticQwen4Opts { .qHeads = 4U, .kvHeads = 2U, .ssmRank = 4U, .unfusedProjections = true });
    auto tpOpts            = base;
    tpOpts.tensorParallel  = true;
    auto specOpts          = tpOpts;
    specOpts.specConfig    = speculative::NgramConfig { .kind = speculative::NgramKind::Sam, .n = 2, .m = 8, .minHits = 1, .specK = 4 };

    const auto fusedPp   = runQwen4Fixture(fusedGguf, base, false);
    const auto unfusedPp = runQwen4Fixture(unfusedGguf, base, false);
    const auto fusedTp   = runQwen4Fixture(fusedGguf, tpOpts, true);
    const auto unfusedTp = runQwen4Fixture(unfusedGguf, tpOpts, true);
    const auto specTp    = runQwen4Fixture(unfusedGguf, specOpts, true);
    expect(fusedPp == unfusedPp, "unfused PP matches fused PP");
    expect(fusedTp == unfusedTp, "unfused TP matches fused TP");
    expect(unfusedTp == specTp, "unfused TP speculative verify matches greedy baseline");

    const auto q2Gguf    = buildSyntheticQwen4ExpGguf(SyntheticQwen4Opts { .qHeads = 4U, .kvHeads = 2U, .ssmRank = 4U, .unfusedProjections = true, .expFf = 128U, .downExpsType = gguf::TensorType::Q2_0 });
    const auto iq4nlGguf = buildSyntheticQwen4ExpGguf(SyntheticQwen4Opts { .qHeads = 4U, .kvHeads = 2U, .ssmRank = 4U, .unfusedProjections = true, .expFf = 128U, .downExpsType = gguf::TensorType::IQ4_NL });
    expect(runQwen4Fixture(q2Gguf, base, false) == runQwen4Fixture(q2Gguf, tpOpts, true), "Q2_0 TP matches PP");
    expect(runQwen4Fixture(iq4nlGguf, base, false) == runQwen4Fixture(iq4nlGguf, tpOpts, true), "IQ4_NL TP matches PP");
}

/// @cond INTERNAL
/// @brief Mock compute backend composing `CpuBackend` to simulate an OpenCL device with configurable free VRAM (`REQ-019-38`, `REQ-019-39`).
/// @satisfies REQ-019-38
class ColdMoeMockBackend final : public compute::Backend {
public:
    /// @brief Constructs the mock with configurable free VRAM bytes.
    /// @param[in] freeBytes Reported free VRAM capacity in bytes.
    /// @throws None (noexcept).
    explicit ColdMoeMockBackend(std::size_t freeBytes) noexcept
        : m_freeBytes(freeBytes)
    {
        m_info.kind          = compute::BackendKind::OpenCL;
        m_info.name          = "mock-opencl-gfx1200";
        m_info.kernelProfile = "amd/gfx1200";
    }

    /// @brief Returns synthetic OpenCL backend metadata.
    /// @return Const reference to `BackendInfo`.
    /// @throws None (noexcept).
    [[nodiscard]] const compute::BackendInfo& info() const noexcept override { return m_info; }

    /// @brief Returns synthetic global VRAM capacity matching `deviceTopology()`.
    /// @return Total device global memory in bytes (`16 GiB`).
    /// @throws None (noexcept).
    [[nodiscard]] std::size_t deviceGlobalMemBytes() const noexcept override { return 16ULL * 1024ULL * 1024ULL * 1024ULL; }

    /// @brief Returns synthetic VRAM topology with configured free headroom.
    /// @return Populated `DeviceTopologyInfo`.
    /// @throws None (noexcept).
    [[nodiscard]] compute::DeviceTopologyInfo deviceTopology() const noexcept override
    {
        compute::DeviceTopologyInfo topo;
        topo.totalMemBytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
        topo.freeMemBytes  = m_freeBytes;
        return topo;
    }

    [[nodiscard]] std::expected<compute::BufferId, compute::ErrorCode> allocate(std::size_t byteSize) override { return m_cpu.allocate(byteSize); }
    [[nodiscard]] std::expected<void, compute::ErrorCode> free(compute::BufferId id) noexcept override { return m_cpu.free(id); }
    [[nodiscard]] std::expected<std::size_t, compute::ErrorCode> bufferSize(compute::BufferId id) const noexcept override { return m_cpu.bufferSize(id); }
    [[nodiscard]] std::expected<void, compute::ErrorCode> upload(compute::BufferId dst, std::span<const std::byte> src, std::size_t dstOffset) noexcept override { return m_cpu.upload(dst, src, dstOffset); }
    [[nodiscard]] std::expected<void, compute::ErrorCode> download(compute::BufferId src, std::span<std::byte> dst, std::size_t srcOffset) const noexcept override { return m_cpu.download(src, dst, srcOffset); }
    [[nodiscard]] std::expected<void, compute::ErrorCode> copyBuffer(compute::BufferId dst, compute::BufferId src, std::size_t byteSize, std::size_t dstOffset, std::size_t srcOffset) noexcept override { return m_cpu.copyBuffer(dst, src, byteSize, dstOffset, srcOffset); }

    /// @brief Records a synthetic compute fence.
    /// @return Monotonic `FenceId`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<compute::FenceId, compute::ErrorCode> recordComputeFence() noexcept override
    {
        ++m_liveFences;
        return compute::FenceId { m_nextFence++ };
    }

    /// @brief Performs synchronous copy while tracking async transfer fence lifecycle.
    /// @param[in] params Transfer copy parameters.
    /// @return Synthetic transfer `FenceId`.
    /// @throws None (noexcept).
    [[nodiscard]] std::expected<compute::FenceId, compute::ErrorCode> copyBufferAsyncOnTransferQueue(
        const compute::CopyBufferAsyncOnTransferQueueParams& params) noexcept override
    {
        const std::expected<void, compute::ErrorCode> ok = copyBuffer(params.dst, params.src, params.byteSize, params.dstOffset, params.srcOffset);
        if (!ok.has_value()) {
            return std::unexpected(ok.error());
        }
        ++m_asyncCopies;
        ++m_liveFences;
        return compute::FenceId { m_nextFence++ };
    }

    /// @brief Releases a synthetic fence handle.
    /// @param[in] fence Fence handle to release.
    /// @throws None (noexcept).
    void releaseFence(compute::FenceId fence) noexcept override
    {
        if ((fence != compute::invalidFenceId) && (m_liveFences > 0U)) {
            --m_liveFences;
        }
    }

    /// @brief Returns live buffer count tracked by the underlying CPU backend.
    /// @return Count of live buffers.
    /// @throws None (noexcept).
    [[nodiscard]] std::size_t liveBufferCount() const noexcept { return m_cpu.liveBufferCount(); }

    /// @brief Returns total live unreleased synthetic fences.
    /// @return Count of active fences.
    /// @throws None (noexcept).
    [[nodiscard]] std::size_t liveFences() const noexcept { return m_liveFences; }

    /// @brief Returns total async copies issued.
    /// @return Count of async transfers.
    /// @throws None (noexcept).
    [[nodiscard]] std::size_t asyncCopies() const noexcept { return m_asyncCopies; }

    /// @brief Updates synthetic free VRAM headroom.
    /// @param[in] freeBytes New free VRAM value in bytes.
    /// @throws None (noexcept).
    void setFreeBytes(std::size_t freeBytes) noexcept { m_freeBytes = freeBytes; }

private:
    using Err = std::expected<void, compute::ErrorCode>;
    using Buf = compute::BufferId;
    static Err unsupported() noexcept { return std::unexpected(compute::ErrorCode::NotSupported); }

public:
    Err add(Buf, Buf, Buf, std::size_t) noexcept override { return unsupported(); }
    Err rmsNorm(Buf, Buf, Buf, std::size_t, float) noexcept override { return unsupported(); }
    Err siluMul(Buf, Buf, Buf, std::size_t) noexcept override { return unsupported(); }
    Err softmax(Buf, Buf, std::size_t) noexcept override { return unsupported(); }
    Err rope(const compute::RopeParams&) noexcept override { return unsupported(); }
    Err matVecF32(Buf, Buf, Buf, std::size_t, std::size_t) noexcept override { return unsupported(); }
    Err matVecQ4K(Buf, Buf, Buf, std::size_t, std::size_t) noexcept override { return unsupported(); }
    Err matVecQ5K(Buf, Buf, Buf, std::size_t, std::size_t) noexcept override { return unsupported(); }
    Err matVecQ6K(Buf, Buf, Buf, std::size_t, std::size_t) noexcept override { return unsupported(); }
    Err gatedDeltaNetStep(const compute::GatedDeltaNetStepParams&) noexcept override { return unsupported(); }
    Err gqaAttention(const compute::GqaAttentionParams&) override { return unsupported(); }
    Err headRmsNorm(const compute::HeadRmsNormParams&) noexcept override { return unsupported(); }
    Err sigmoidMul(Buf, Buf, Buf, std::size_t) noexcept override { return unsupported(); }
    Err kvCacheAppend(const compute::KvCacheAppendParams&) noexcept override { return unsupported(); }
    Err causalConv1dSilu(const compute::CausalConv1dSiluParams&) noexcept override { return unsupported(); }
    Err deltaNetPrepare(const compute::DeltaNetPrepareParams&) noexcept override { return unsupported(); }
    Err gatedRmsNormSilu(const compute::GatedRmsNormSiluParams&) noexcept override { return unsupported(); }
    Err addRmsNorm(const compute::AddRmsNormParams&) noexcept override { return unsupported(); }
    Err fusedSwiGluQ4K(const compute::FusedSwiGluParams&) noexcept override { return unsupported(); }
    Err embeddingLookupF32(Buf, Buf, std::size_t, std::size_t, std::size_t) noexcept override { return unsupported(); }
    Err embeddingLookupQ4K(Buf, Buf, std::size_t, std::size_t, std::size_t) noexcept override { return unsupported(); }
    Err embeddingLookupQ5K(Buf, Buf, std::size_t, std::size_t, std::size_t) noexcept override { return unsupported(); }
    Err embeddingLookupQ6K(Buf, Buf, std::size_t, std::size_t, std::size_t) noexcept override { return unsupported(); }
    Err argmax(Buf, Buf, Buf, std::size_t) noexcept override { return unsupported(); }
    Err filterLogitsAbove(const compute::FilterLogitsAboveParams&) noexcept override { return unsupported(); }
    Err applyTokenPenalties(const compute::ApplyTokenPenaltiesParams&) noexcept override { return unsupported(); }
    Err topKSelect(Buf, Buf, Buf, std::size_t, std::size_t) noexcept override { return unsupported(); }
    Err copyFloatSlice(Buf, Buf, std::size_t, std::size_t) noexcept override { return unsupported(); }
    Err matMatF32(const compute::MatMatParams&) noexcept override { return unsupported(); }
    Err matMatQ4K(const compute::MatMatParams&) noexcept override { return unsupported(); }
    Err matMatQ5K(const compute::MatMatParams&) noexcept override { return unsupported(); }
    Err matMatQ6K(const compute::MatMatParams&) noexcept override { return unsupported(); }
    Err embeddingLookupBatchF32(const compute::EmbeddingBatchParams&) noexcept override { return unsupported(); }
    Err embeddingLookupBatchQ4K(const compute::EmbeddingBatchParams&) noexcept override { return unsupported(); }
    Err embeddingLookupBatchQ5K(const compute::EmbeddingBatchParams&) noexcept override { return unsupported(); }
    Err embeddingLookupBatchQ6K(const compute::EmbeddingBatchParams&) noexcept override { return unsupported(); }
    Err rmsNormBatch(const compute::RmsNormBatchParams&) noexcept override { return unsupported(); }
    Err addRmsNormBatch(const compute::AddRmsNormBatchParams&) noexcept override { return unsupported(); }
    Err ropeBatch(const compute::RopeBatchParams&) noexcept override { return unsupported(); }
    Err kvCacheAppendBatch(const compute::KvCacheAppendBatchParams&) noexcept override { return unsupported(); }
    Err causalConv1dSiluBatch(const compute::CausalConv1dSiluBatchParams&) noexcept override { return unsupported(); }
    Err deltaNetPrepareBatch(const compute::DeltaNetPrepareBatchParams&) noexcept override { return unsupported(); }
    Err gatedDeltaNetBatch(const compute::GatedDeltaNetBatchParams&) noexcept override { return unsupported(); }
    Err matVecQ80(Buf, Buf, Buf, std::size_t, std::size_t) noexcept override { return unsupported(); }
    Err matMatQ80(const compute::MatMatParams&) noexcept override { return unsupported(); }
    Err causalConv1dSiluBatchSnap(const compute::CausalConv1dSiluBatchSnapParams&) noexcept override { return unsupported(); }
    Err gatedDeltaNetBatchSnap(const compute::GatedDeltaNetBatchSnapParams&) noexcept override { return unsupported(); }
    Err gqaAttentionBatch(const compute::GqaAttentionBatchParams&) override { return unsupported(); }
    Err copyFloatSliceBatch(const compute::CopyFloatSliceBatchParams&) noexcept override { return unsupported(); }
    Err groupedRmsNorm(const compute::GroupedRmsNormParams&) noexcept override { return unsupported(); }
    Err hcActivateLo(Buf, std::size_t, std::size_t, std::size_t, Buf) noexcept override { return unsupported(); }
    Err hcCombineStreams(const compute::HcCombineStreamsParams&) noexcept override { return unsupported(); }
    Err hcResidualInject(const compute::HcResidualInjectParams&) noexcept override { return unsupported(); }
    Err hcResidualInjectAndNorm(const compute::HcResidualInjectAndNormParams&) noexcept override { return unsupported(); }
    Err moeTopKRouter(const compute::MoeTopKRouterParams&) noexcept override { return unsupported(); }
    Err moeMatVec(const compute::MoeMatVecParams&) noexcept override { return unsupported(); }
    Err moeWeightedCombine(const compute::MoeWeightedCombineParams&) noexcept override { return unsupported(); }
    Err moeFusedSwiGlu(const compute::MoeFusedSwiGluParams&) noexcept override { return unsupported(); }
    Err moeBuildExpertSchedule(Buf, Buf, Buf, std::size_t, std::size_t) noexcept override { return unsupported(); }
    Err moeGroupedFusedSwiGlu(const compute::MoeGroupedFusedSwiGluParams&) noexcept override { return unsupported(); }
    Err moeGroupedMatMul(const compute::MoeGroupedMatMulParams&) noexcept override { return unsupported(); }
    Err flush() noexcept override { return { }; }
    Err f32ToF16(Buf, Buf, std::size_t) noexcept override { return unsupported(); }
    Err f16ToF32(Buf, Buf, std::size_t) noexcept override { return unsupported(); }
    Err headRmsNormRope(const compute::HeadRmsNormRopeParams&) noexcept override { return unsupported(); }
    Err splitInterleaved(Buf, Buf, Buf, std::size_t, std::size_t) noexcept override { return unsupported(); }
    Err kNormRopeKvStore(const compute::KNormRopeKvStoreParams&) noexcept override { return unsupported(); }
    Err mtpConcatHc(const compute::MtpConcatHcParams&) noexcept override { return unsupported(); }
    Err qsaAppendAndPoolKeys(const compute::QsaAppendAndPoolKeysParams&) noexcept override { return unsupported(); }
    Err qsaScoreAndSelectTopK(const compute::QsaScoreAndSelectTopKParams&) noexcept override { return unsupported(); }
    Err gqaAttentionSparse(const compute::GqaAttentionSparseParams&) override { return unsupported(); }
    Err gqaAttentionBatchSparse(const compute::GqaAttentionBatchSparseParams&) override { return unsupported(); }

private:
    compute::CpuBackend m_cpu; ///< Backing host allocator and buffer table.
    compute::BackendInfo m_info; ///< Synthetic OpenCL backend info.
    std::size_t m_freeBytes { 0 }; ///< Reported free VRAM bytes.
    std::uint64_t m_nextFence { 1 }; ///< Monotonic synthetic fence counter.
    std::size_t m_liveFences { 0 }; ///< Count of unreleased fences.
    std::size_t m_asyncCopies { 0 }; ///< Count of async SDMA copies.
};
/// @endcond

/// @brief Verifies Wave 2 prefill optimisations: chunk sizing, PLE reuse, cold slot staging, and FP16 conversion (`REQ-019-38`, `REQ-019-39`).
/// @throws None (aborts via `expect` on assertion failure).
/// @satisfies REQ-019-38
/// @satisfies REQ-019-39
void testWave2PrefillOptimisations()
{
    expect(herald::runner::computePipeChunkLen(272U, 512U, false) == 128U, "VRAM-resident 272-tok chunk preserves quarter split");
    expect(herald::runner::computePipeChunkLen(992U, 512U, false) == 256U, "VRAM-resident 992-tok chunk preserves quarter split");
    expect(herald::runner::computePipeChunkLen(272U, 512U, true) == 512U, "cold-MoE 272-tok chunk avoids micro-splitting");
    expect(herald::runner::computePipeChunkLen(992U, 512U, true) == 512U, "cold-MoE 992-tok chunk uses maxChunk");

    const std::array<std::uint32_t, 5> toks { 10U, 20U, 10U, 20U, 30U };
    const herald::runner::PleSources reused = herald::runner::planPleReuse({ }, toks, 2U, 0U);
    expect(reused[3] == 2U, "PLE reuse deduplicates repeated n-gram context");

    const std::shared_ptr<ColdMoeMockBackend> mock = std::make_shared<ColdMoeMockBackend>(900ULL * 1024ULL * 1024ULL);
    herald::runner::BatchOps::DeviceSlot dev;
    dev.backend = mock;
    herald::runner::BatchOps::LayerWeights coldLayer;
    coldLayer.moeOnDevice     = true;
    coldLayer.coldExpertCount = 256U;
    coldLayer.vramExpertCount = 0U;
    expect(herald::runner::BatchOps::canStageColdMoe(dev, coldLayer, 64U), "cold staging activates at batch 64");
    expect(!herald::runner::BatchOps::canStageColdMoe(dev, coldLayer, 32U), "cold staging skips small batch 32");

    const std::array<std::size_t, 3> slotSizes { 64U * 1024U, 64U * 1024U, 64U * 1024U };
    coldLayer.downExps.type = gguf::TensorType::Q4_K;
    bool stageDown          = false;
    expect(herald::runner::BatchOps::ensureSingleColdSlot(dev, coldLayer, slotSizes, stageDown) && stageDown, "single cold Q4_K slot stages full triplet in 900 MiB free VRAM");
    const std::expected<compute::BufferId, compute::ErrorCode> srcBuf = mock->allocate(64U * 1024U);
    expect(srcBuf.has_value(), "allocate mock host expert buffer");
    herald::runner::BatchOps::ColdMoePrefetch pf;
    const std::expected<compute::FenceId, compute::ErrorCode> rf = mock->recordComputeFence();
    expect(rf.has_value(), "record mock compute fence");
    pf.readyFence                                                = *rf;
    const std::expected<compute::FenceId, compute::ErrorCode> cf = mock->copyBufferAsyncOnTransferQueue({ .dst = dev.stageGate[0], .src = *srcBuf, .dstOffset = 0U, .srcOffset = 0U, .byteSize = 64U * 1024U, .waitComputeFence = pf.readyFence });
    expect(cf.has_value(), "async SDMA copy mock succeeds");
    pf.copyFences[0] = *cf;
    herald::runner::BatchOps::releaseColdPrefetch(*mock, pf);
    expect((mock->liveFences() == 0U) && (mock->asyncCopies() == 1U), "releaseColdPrefetch releases all fences");

    mock->setFreeBytes(684ULL * 1024ULL * 1024ULL);
    coldLayer.downExps.type = gguf::TensorType::Q2_0;
    const std::array<std::size_t, 3> qwen38Sizes { 128ULL * 1024ULL * 1024ULL, 128ULL * 1024ULL * 1024ULL, 112ULL * 1024ULL * 1024ULL };
    expect(herald::runner::BatchOps::ensureSingleColdSlot(dev, coldLayer, qwen38Sizes, stageDown) && (!stageDown), "Qwen3.8 Q2_0 cold layer stages gate+up only at 684 MiB free VRAM");

    herald::runner::detail::releaseComputeBufferId(*mock, dev.stageGate[0]);
    herald::runner::detail::releaseComputeBufferId(*mock, dev.stageUp[0]);
    herald::runner::detail::releaseComputeBufferId(*mock, dev.stageDown[0]);
    mock->setFreeBytes(360ULL * 1024ULL * 1024ULL);
    expect(herald::runner::BatchOps::ensureSingleColdSlot(dev, coldLayer, qwen38Sizes, stageDown) && (!stageDown), "Qwen3.8 Q2_0 cold layer stages gate+up only under tight 360 MiB headroom");

    mock->setFreeBytes(128ULL * 1024ULL * 1024ULL);
    const std::array<std::size_t, 3> bigSizes { 256ULL * 1024ULL * 1024ULL, 256ULL * 1024ULL * 1024ULL, 128ULL * 1024ULL * 1024ULL };
    expect(!herald::runner::BatchOps::ensureSingleColdSlot(dev, coldLayer, bigSizes, stageDown), "oversized cold slot respects gate+up VRAM reserve");
    herald::runner::detail::releaseComputeBufferId(*mock, *srcBuf);
    for (const compute::BufferId id : { dev.stageGate[0], dev.stageUp[0], dev.stageDown[0] }) {
        herald::runner::detail::releaseComputeBufferId(*mock, id);
    }

    gguf::TensorInfo iqInfo { };
    iqInfo.type           = gguf::TensorType::IQ4_NL;
    iqInfo.dimensionCount = 2U;
    iqInfo.dimensions     = { 32U, 4U, 1U, 1U };
    const gguf::TensorRef iqRef { &iqInfo, { }, 0U };
    expect(herald::runner::RunnerInitOps::canUploadAsF16(*mock, iqRef, false), "non-native 2D IQ4_NL converts to FP16 on device");
    expect(!herald::runner::RunnerInitOps::canUploadAsF16(*mock, iqRef, true), "forceF32 blocks FP16 conversion");
    compute::CpuBackend cpu;
    expect(!herald::runner::RunnerInitOps::canUploadAsF16(cpu, iqRef, false), "CPU backend retains F32 conversion");
    expect(mock->liveBufferCount() == 0U, "no mock buffers leaked");
}

/// @brief Verifies in-place `hcActivateLo` + `hcUpCombine` parity and trailing inject scaling (`REQ-019-40`).
/// @param[in,out] cpu Reference CPU backend.
/// @param[in] loInject Raw `[loDim + hc]` input vector.
/// @param[in] bufs Pair of `{bRes, bUpF16}` device buffers.
/// @param[in] ref Expected combined hidden output.
/// @throws None (aborts via `expect` on assertion failure).
/// @satisfies REQ-019-40
void checkHalfPrecisionHyperCombineInPlace(
    compute::CpuBackend& cpu,
    const std::vector<float>& loInject,
    std::pair<compute::BufferId, compute::BufferId> bufs,
    const std::vector<float>& ref)
{
    constexpr std::size_t hc       = 4U;
    constexpr std::size_t h        = 16U;
    constexpr std::size_t loDim    = 8U;
    const compute::BufferId bLoRef = *cpu.allocate(loInject.size() * sizeof(float));
    const compute::BufferId bLoRaw = *cpu.allocate(loInject.size() * sizeof(float));
    const compute::BufferId bFused = *cpu.allocate(h * sizeof(float));
    expect(cpu.upload(bLoRef, std::as_bytes(std::span<const float>(loInject))).has_value(), "upload ref loInject");
    expect(cpu.upload(bLoRaw, std::as_bytes(std::span<const float>(loInject))).has_value(), "upload raw loInject");
    expect(cpu.hcActivateLo(bLoRef, loDim, hc, 1U).has_value(), "reference hcActivateLo");
    expect(cpu.hcUpCombine({ bFused, bufs.first, bufs.second, bLoRaw, hc, h, loDim, loDim + hc, 1U, true }).has_value(), "fused in-place hcUpCombine");
    std::vector<float> fused(h, 0.0F);
    expect(cpu.download(bFused, std::as_writable_bytes(std::span<float>(fused))).has_value(), "download fused in-place");
    for (std::size_t i = 0U; i < ref.size(); ++i) {
        expect(std::fabs(ref[i] - fused[i]) < 1e-4F, "in-place hcUpCombine matches unfused path");
    }
    std::vector<float> loRef(loInject.size(), 0.0F);
    std::vector<float> loInPlace(loInject.size(), 0.0F);
    expect(cpu.download(bLoRef, std::as_writable_bytes(std::span<float>(loRef))).has_value(), "download activated lo");
    expect(cpu.download(bLoRaw, std::as_writable_bytes(std::span<float>(loInPlace))).has_value(), "download in-place lo");
    for (std::size_t s = 0U; s < hc; ++s) {
        expect(std::fabs(loRef[loDim + s] - loInPlace[loDim + s]) < 1e-5F, "trailing inject scalars scaled by 1/hc");
    }
    for (const compute::BufferId id : { bLoRef, bLoRaw, bFused }) {
        herald::runner::detail::releaseComputeBufferId(cpu, id);
    }
}

/// @brief Checks one batch size for fused FP16 hyper-connection combine parity (`REQ-019-40`).
/// @param[in] batch Token count (`1` for inline `lo`, `> 1` for compact `loOnly`).
/// @param[in] loStride Stride of `loInject` in floats.
/// @throws None (aborts via `expect` on assertion failure).
/// @satisfies REQ-019-40
void checkHalfPrecisionHyperCombineBatch(std::size_t batch, std::size_t loStride)
{
    compute::CpuBackend cpu;
    constexpr std::size_t hc    = 4U;
    constexpr std::size_t h     = 16U;
    constexpr std::size_t loDim = 8U;
    std::vector<float> resHc(batch * hc * h, 0.0F);
    std::vector<float> loInject(batch * loStride, 0.0F);
    std::vector<float> upF32(hc * h * loDim, 0.0F);
    for (std::size_t i = 0U; i < resHc.size(); ++i) {
        resHc[i] = static_cast<float>(static_cast<int>(i % 13U) - 6) * 0.25F;
    }
    for (std::size_t i = 0U; i < loInject.size(); ++i) {
        loInject[i] = static_cast<float>(static_cast<int>(i % 9U) - 4) * 0.125F;
    }
    for (std::size_t i = 0U; i < upF32.size(); ++i) {
        upF32[i] = static_cast<float>(static_cast<int>(i % 7U) - 3) * 0.125F;
    }
    const compute::BufferId bRes    = *cpu.allocate(resHc.size() * sizeof(float));
    const compute::BufferId bLo     = *cpu.allocate(loInject.size() * sizeof(float));
    const compute::BufferId bLoOnly = *cpu.allocate(batch * loDim * sizeof(float));
    const compute::BufferId bUpF32  = *cpu.allocate(upF32.size() * sizeof(float));
    const compute::BufferId bUpF16  = *cpu.allocate(upF32.size() * sizeof(std::uint16_t));
    const compute::BufferId bGate   = *cpu.allocate(batch * hc * h * sizeof(float));
    const compute::BufferId bRef    = *cpu.allocate(batch * h * sizeof(float));
    const compute::BufferId bFused  = *cpu.allocate(batch * h * sizeof(float));
    expect(cpu.upload(bRes, std::as_bytes(std::span<const float>(resHc))).has_value(), "upload resHc");
    expect(cpu.upload(bLo, std::as_bytes(std::span<const float>(loInject))).has_value(), "upload loInject");
    expect(cpu.upload(bUpF32, std::as_bytes(std::span<const float>(upF32))).has_value(), "upload upF32");
    expect(cpu.f32ToF16(bUpF16, bUpF32, upF32.size()).has_value(), "convert up weights to F16");
    const compute::BufferId actDst = (batch == 1U) ? compute::invalidBufferId : bLoOnly;
    expect(cpu.hcActivateLo(bLo, loDim, hc, batch, actDst).has_value(), "hcActivateLo succeeds");
    const compute::BufferId loSrc = (batch == 1U) ? bLo : bLoOnly;
    const std::size_t fusedStride = (batch == 1U) ? (loDim + hc) : loDim;
    expect(cpu.matMatF32({ bGate, bUpF32, loSrc, hc * h, loDim, batch }).has_value(), "unfused matMatF32");
    expect(cpu.hcCombineStreams({ bRef, bRes, bGate, hc, h, batch }).has_value(), "unfused hcCombineStreams");
    expect(cpu.hcUpCombine({ bFused, bRes, bUpF16, loSrc, hc, h, loDim, fusedStride, batch }).has_value(), "fused hcUpCombine");
    std::vector<float> ref(batch * h, 0.0F);
    std::vector<float> fused(batch * h, 0.0F);
    expect(cpu.download(bRef, std::as_writable_bytes(std::span<float>(ref))).has_value(), "download ref");
    expect(cpu.download(bFused, std::as_writable_bytes(std::span<float>(fused))).has_value(), "download fused");
    for (std::size_t i = 0U; i < ref.size(); ++i) {
        expect(std::fabs(ref[i] - fused[i]) < 1e-4F, "fused FP16 hcUpCombine matches unfused path");
    }
    if (batch == 1U) {
        checkHalfPrecisionHyperCombineInPlace(cpu, loInject, { bRes, bUpF16 }, ref);
    }
    for (const compute::BufferId id : { bRes, bLo, bLoOnly, bUpF32, bUpF16, bGate, bRef, bFused }) {
        herald::runner::detail::releaseComputeBufferId(cpu, id);
    }
}

/// @brief Verifies fused FP16 hyper-connection combine parity at `batch = 1` and `batch = 4` and fallback (`REQ-019-40`).
/// @throws None (aborts via `expect` on assertion failure).
/// @satisfies REQ-019-40
void testHalfPrecisionHyperCombine()
{
    checkHalfPrecisionHyperCombineBatch(1U, 12U);
    checkHalfPrecisionHyperCombineBatch(4U, 12U);
    ColdMoeMockBackend mock(900ULL * 1024ULL * 1024ULL);
    const std::expected<void, compute::ErrorCode> res = mock.hcUpCombine({ compute::invalidBufferId, compute::invalidBufferId, compute::invalidBufferId, compute::invalidBufferId, 4U, 16U, 8U, 8U, 1U });
    expect(!res.has_value() && (res.error() == compute::ErrorCode::NotSupported), "mock signals NotSupported for fallback");
}

/// @brief Verifies `computePpDeviceBudgets` deducts recurrent snapshots plus `384 MiB` on stage 0 (`REQ-019-41`).
/// @throws None (aborts via `expect` on assertion failure).
/// @satisfies REQ-019-41
void checkStageZeroSpecReserve()
{
    constexpr std::size_t miB                    = 1024ULL * 1024ULL;
    const std::vector<std::byte> ggufBytes       = buildSyntheticQwen4ExpGguf();
    const std::shared_ptr<ColdMoeMockBackend> m0 = std::make_shared<ColdMoeMockBackend>(13ULL * 1024ULL * miB);
    const std::shared_ptr<ColdMoeMockBackend> m1 = std::make_shared<ColdMoeMockBackend>(16ULL * 1024ULL * miB);
    herald::runner::Qwen4ExpRunnerOptions optsOff;
    optsOff.maxConcurrent                                                                             = 1U;
    optsOff.maxContextTokens                                                                          = 128U;
    optsOff.enableMtp                                                                                 = false;
    herald::runner::Qwen4ExpRunnerOptions optsSam                                                     = optsOff;
    optsSam.specConfig                                                                                = speculative::NgramConfig { .kind = speculative::NgramKind::Sam, .n = 2U, .m = 8U, .minHits = 1U, .specK = 4U };
    std::expected<std::unique_ptr<herald::runner::Qwen4ExpModelRunner>, herald::types::APIError> rOff = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(
        ggufBytes, std::vector<std::shared_ptr<compute::Backend>> { m0, m1 }, optsOff);
    expect(rOff.has_value(), "load synthetic qwen4exp on mock pair without spec");
    std::size_t totalOff                                                                              = 0U;
    const std::vector<std::size_t> bOff                                                               = herald::runner::RunnerInitOps::computePpDeviceBudgets(**rOff, totalOff);
    std::expected<std::unique_ptr<herald::runner::Qwen4ExpModelRunner>, herald::types::APIError> rSam = herald::runner::Qwen4ExpModelRunner::loadFromBuffer(
        ggufBytes, std::vector<std::shared_ptr<compute::Backend>> { m0, m1 }, optsSam);
    expect(rSam.has_value(), "load synthetic qwen4exp on mock pair with SAM spec");
    std::size_t totalSam                = 0U;
    const std::vector<std::size_t> bSam = herald::runner::RunnerInitOps::computePpDeviceBudgets(**rSam, totalSam);
    expect((bOff.size() == 2U) && (bSam.size() == 2U), "PP budget vector has 2 entries");
    expect((bOff[1] > bSam[1]) && ((bOff[0] - bSam[0]) == ((bOff[1] - bSam[1]) + (384ULL * miB))),
        "speculative verify deducts snapshots plus extra 384 MiB on stage 0 only");
    expect(m0->liveBufferCount() > 0U, "active mock runners own buffers before reset");
    rOff->reset();
    rSam->reset();
    expect((m0->liveBufferCount() == 0U) && (m1->liveBufferCount() == 0U), "no mock spec reserve buffers leaked");
}

/// @brief Verifies display headroom and 96 MiB gate+up cold staging reserve (`REQ-019-41`).
/// @throws None (aborts via `expect` on assertion failure).
/// @satisfies REQ-019-41
void testWave2PlacementAndReserves()
{
    constexpr std::size_t miB                      = 1024ULL * 1024ULL;
    const std::shared_ptr<ColdMoeMockBackend> mock = std::make_shared<ColdMoeMockBackend>(13ULL * 1024ULL * miB);
    const std::size_t baseRes                      = 784ULL * miB;
    const std::size_t budget                       = herald::runner::RunnerInitOps::computeSinglePpDeviceBudget(*mock, 0U, 2U, baseRes);
    expect(budget == (13ULL * 1024ULL * miB - baseRes - 384ULL * miB), "display-bearing GPU reserves 384 MiB headroom");
    mock->setFreeBytes(16ULL * 1024ULL * miB);
    const std::size_t cleanBudget = herald::runner::RunnerInitOps::computeSinglePpDeviceBudget(*mock, 0U, 2U, baseRes);
    expect(cleanBudget == (16ULL * 1024ULL * miB - baseRes), "full-VRAM GPU adds zero display headroom");

    herald::runner::BatchOps::DeviceSlot dev;
    dev.backend = mock;
    herald::runner::BatchOps::LayerWeights q2Layer;
    q2Layer.moeOnDevice     = true;
    q2Layer.coldExpertCount = 256U;
    q2Layer.downExps.type   = gguf::TensorType::Q2_0;
    mock->setFreeBytes(360ULL * miB);
    const std::array<std::size_t, 3> q2Sizes { 128ULL * miB, 128ULL * miB, 112ULL * miB };
    bool stageDown = true;
    expect(herald::runner::BatchOps::ensureSingleColdSlot(dev, q2Layer, q2Sizes, stageDown) && (!stageDown), "256 MiB Q2_0 gate+up stages inside 360 MiB free VRAM");
    for (const compute::BufferId id : { dev.stageGate[0], dev.stageUp[0], dev.stageDown[0] }) {
        herald::runner::detail::releaseComputeBufferId(*mock, id);
    }
    expect(mock->liveBufferCount() == 0U, "no Wave 2 reserve test buffers leaked");
    checkStageZeroSpecReserve();
}

/// @brief Entry point for Herald core server end-to-end tests (`REQ-001-01`..`REQ-021-01`).
/// @return `EXIT_SUCCESS` when all assertions pass.
/// @throws None (aborts via `expect` on assertion failure).
/// @satisfies REQ-007-02
/// @brief Builds a raw HTTP/1.1 `POST /v1/embeddings` request string (`REQ-025-02`).
std::string makeEmbedPostRequest(std::string_view body, std::string_view authHeader = "")
{
    std::string req;
    req.append("POST /v1/embeddings HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n");
    if (!authHeader.empty()) {
        req.append("Authorization: ");
        req.append(authHeader);
        req.append("\r\n");
    }
    req.append("Content-Length: ");
    req.append(std::to_string(body.size()));
    req.append("\r\n\r\n");
    req.append(body);
    return req;
}

/// @brief Decodes RFC 4648 base64 into IEEE-754 little-endian floats (`REQ-025-03`).
/// @satisfies REQ-025-03
std::vector<float> decodeBase64Floats(std::string_view b64)
{
    auto val = [](char c) -> int {
        if ((c >= 'A') && (c <= 'Z')) {
            return c - 'A';
        }
        if ((c >= 'a') && (c <= 'z')) {
            return 26 + (c - 'a');
        }
        if ((c >= '0') && (c <= '9')) {
            return 52 + (c - '0');
        }
        if (c == '+') {
            return 62;
        }
        if (c == '/') {
            return 63;
        }
        return -1;
    };
    std::vector<std::uint8_t> raw;
    for (std::size_t i = 0; i + 3 < b64.size(); i += 4) {
        const int a           = val(b64[i]);
        const int b           = val(b64[i + 1]);
        const int c           = b64[i + 2] == '=' ? 0 : val(b64[i + 2]);
        const int d           = b64[i + 3] == '=' ? 0 : val(b64[i + 3]);
        const std::uint32_t t = (static_cast<std::uint32_t>(a) << 18U) | (static_cast<std::uint32_t>(b) << 12U) | (static_cast<std::uint32_t>(c) << 6U) | static_cast<std::uint32_t>(d);
        raw.push_back(static_cast<std::uint8_t>((t >> 16U) & 0xFFU));
        if (b64[i + 2] != '=') {
            raw.push_back(static_cast<std::uint8_t>((t >> 8U) & 0xFFU));
        }
        if (b64[i + 3] != '=') {
            raw.push_back(static_cast<std::uint8_t>(t & 0xFFU));
        }
    }
    std::vector<float> out(raw.size() / 4U);
    std::memcpy(out.data(), raw.data(), out.size() * sizeof(float));
    return out;
}

/// @brief Computes L2 norm of a float vector (`REQ-025-03`, `REQ-025-05`).
/// @satisfies REQ-025-03
double vectorL2Norm(const std::vector<float>& vec) noexcept
{
    double sumSq = 0.0;
    for (const float v : vec) {
        sumSq += static_cast<double>(v) * static_cast<double>(v);
    }
    return std::sqrt(sumSq);
}

/// @brief Tests `/v1/embeddings` inputs, base64, MRL truncation, auth, and co-hosted routes (`REQ-025-01`..`REQ-025-04`).
/// @satisfies REQ-025-04
void testEmbeddingsEndpointContract()
{
    herald::runner::DeterministicModelRunner chatRunner(2, "hi");
    herald::runner::DeterministicEmbeddingRunner embedRunner(8, 32, 64, 1);
    herald::server::ServerConfig cfg;
    cfg.bearerToken  = "secret";
    cfg.modelId      = "chat-m";
    cfg.embedModelId = "embed-m";
    cfg.corsOrigin   = "*";
    herald::server::InferenceServer server(chatRunner, cfg, &embedRunner);

    // Float single string + MRL truncation.
    const auto r1 = server.handleRawRequest(makeEmbedPostRequest(R"({"model":"embed-m","input":"hello","dimensions":4})", "Bearer secret"));
    expect(r1.status == http::StatusCode::Ok && r1.finalState == herald::types::RequestState::Done, "embed 200 single string");
    const auto j1 = json::parse(extractBody(r1.wireBytes));
    expect(j1.has_value() && json::validate(*j1, herald::types::embeddingResponseSchema()).has_value(), "embed response schema valid");
    const auto& emb1Arr = j1->find("data")->asArray()[0].find("embedding")->asArray();
    expect(emb1Arr.size() == 4U, "embed dimensions truncation applied");
    std::vector<float> emb1;
    for (const auto& v : emb1Arr) {
        emb1.push_back(static_cast<float>(v.asNumber()));
    }
    expect(std::abs(vectorL2Norm(emb1) - 1.0) < 1e-5, "embed unit L2 norm");

    // Base64 encoding exact bit parity against float response.
    const auto rb = server.handleRawRequest(makeEmbedPostRequest(R"({"model":"embed-m","input":"hello","dimensions":4,"encoding_format":"base64"})", "Bearer secret"));
    expect(rb.status == http::StatusCode::Ok, "embed base64 200");
    const auto jb      = json::parse(extractBody(rb.wireBytes));
    const auto decoded = decodeBase64Floats(jb->find("data")->asArray()[0].find("embedding")->asString());
    expect(decoded.size() == emb1.size(), "base64 decoded length matches");
    for (std::size_t i = 0; i < emb1.size(); ++i) {
        expect(std::abs(decoded[i] - emb1[i]) < 1e-6F, "base64 float parity");
    }

    // Batch strings, single token array, batch token arrays.
    const auto rs = server.handleRawRequest(makeEmbedPostRequest(R"({"model":"embed-m","input":["a","b"]})", "Bearer secret"));
    expect(rs.status == http::StatusCode::Ok && json::parse(extractBody(rs.wireBytes))->find("data")->asArray().size() == 2U, "embed string batch");
    const auto rt = server.handleRawRequest(makeEmbedPostRequest(R"({"model":"embed-m","input":[1,2,3]})", "Bearer secret"));
    expect(rt.status == http::StatusCode::Ok && static_cast<int>(json::parse(extractBody(rt.wireBytes))->find("usage")->find("prompt_tokens")->asNumber()) == 3, "embed token array");
    const auto rtb = server.handleRawRequest(makeEmbedPostRequest(R"({"model":"embed-m","input":[[1,2],[3,4,5]]})", "Bearer secret"));
    expect(rtb.status == http::StatusCode::Ok && static_cast<int>(json::parse(extractBody(rtb.wireBytes))->find("usage")->find("total_tokens")->asNumber()) == 5, "embed token batch");

    // Co-hosted /v1/models, CORS OPTIONS, and Prometheus metrics route counter.
    const auto rm = server.handleRawRequest("GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret\r\n\r\n");
    expect(rm.status == http::StatusCode::Ok && json::parse(extractBody(rm.wireBytes))->find("data")->asArray().size() == 2U, "co-hosted /v1/models lists both");
    const auto ro = server.handleRawRequest("OPTIONS /v1/embeddings HTTP/1.1\r\nHost: localhost\r\n\r\n");
    expect(ro.status == http::StatusCode::NoContent, "OPTIONS /v1/embeddings returns 204");
    const std::string metrics = server.renderPrometheusMetrics();
    expect(metrics.find("route=\"embeddings\"") != std::string::npos, "metrics tracks embeddings route");

    // Errors: 401, 405, 400 (schema, dimensions, mixed, bad token), 500, 404 (unconfigured).
    expectApiError(server.handleRawRequest(makeEmbedPostRequest(R"({"model":"embed-m","input":"hi"})")), http::StatusCode::Unauthorized, "embed 401");
    expectApiError(server.handleRawRequest("GET /v1/embeddings HTTP/1.1\r\nHost: localhost\r\n\r\n"), http::StatusCode::MethodNotAllowed, "embed 405");
    expectApiError(server.handleRawRequest(makeEmbedPostRequest(R"({"model":"embed-m","input":[]})", "Bearer secret")), http::StatusCode::BadRequest, "embed empty array 400");
    expectApiError(server.handleRawRequest(makeEmbedPostRequest(R"({"model":"embed-m","input":["a",1]})", "Bearer secret")), http::StatusCode::BadRequest, "embed mixed array 400");
    expectApiError(server.handleRawRequest(makeEmbedPostRequest(R"({"model":"embed-m","input":"a","dimensions":99})", "Bearer secret")), http::StatusCode::BadRequest, "embed dimensions > hidden 400");
    expectApiError(server.handleRawRequest(makeEmbedPostRequest(R"({"model":"embed-m","input":"a","dimensions":1e30})", "Bearer secret")), http::StatusCode::BadRequest, "embed huge dimensions 400");
    expectApiError(server.handleRawRequest(makeEmbedPostRequest(R"({"model":"embed-m","input":[999]})", "Bearer secret")), http::StatusCode::BadRequest, "embed bad token id 400");
    embedRunner.setSimulateFailure(true);
    expectApiError(server.handleRawRequest(makeEmbedPostRequest(R"({"model":"embed-m","input":"a"})", "Bearer secret")), http::StatusCode::InternalServerError, "embed 500");

    herald::server::InferenceServer noEmbed(chatRunner);
    expectApiError(noEmbed.handleRawRequest(makeEmbedPostRequest(R"({"model":"m","input":"a"})")), http::StatusCode::NotFound, "embed 404 without runner");
}

/// @brief Deterministic Q8_0 tensor builder helper for synthetic Qwen3 embedding GGUF (`REQ-025-06`).
/// @satisfies REQ-025-06
struct SynthTensor {
    std::string name; ///< Tensor name stored in the GGUF header.
    std::vector<std::uint64_t> dims; ///< Tensor dimensions in GGML inner-first order.
    gguf::TensorType type; ///< GGUF storage type (`Q8_0` or `F32`).
    std::uint64_t offset; ///< Byte offset relative to the aligned tensor data section.
    std::vector<std::byte> bytes; ///< Encoded tensor payload bytes.
};

/// @brief Appends a deterministic FP32 or Q8_0 tensor to a synthetic GGUF list (`REQ-025-06`).
/// @satisfies REQ-025-06
void pushSynthQ80OrF32(
    std::vector<SynthTensor>& specs,
    std::uint64_t& curOff,
    std::string name,
    std::vector<std::uint64_t> dims,
    bool q80,
    std::uint32_t& seed)
{
    std::uint64_t count = 1U;
    for (const std::uint64_t d : dims) {
        count *= d;
    }
    while ((curOff % 32U) != 0U) {
        ++curOff;
    }
    auto nextFloat = [&](float scale) -> float {
        seed = seed * 1664525U + 1013904223U;
        return (static_cast<float>(static_cast<std::int16_t>(seed >> 16U)) / 32768.0F) * scale;
    };
    std::vector<std::byte> raw;
    if (q80) {
        const std::size_t blocks = static_cast<std::size_t>(count / gguf::q80BlockElements);
        raw.resize(blocks * sizeof(gguf::BlockQ80));
        for (std::size_t b = 0; b < blocks; ++b) {
            float vals[gguf::q80BlockElements] { };
            for (float& v : vals) {
                v = nextFloat(0.25F);
            }
            gguf::BlockQ80 blk { };
            gguf::quantizeQ80(std::span<const float, gguf::q80BlockElements>(vals, gguf::q80BlockElements), blk);
            std::memcpy(raw.data() + b * sizeof(gguf::BlockQ80), &blk, sizeof(gguf::BlockQ80));
        }
    } else {
        std::vector<float> vals(static_cast<std::size_t>(count));
        for (float& v : vals) {
            v = 1.0F + nextFloat(0.08F);
        }
        raw.resize(vals.size() * sizeof(float));
        std::memcpy(raw.data(), vals.data(), raw.size());
    }
    const gguf::TensorType type = q80 ? gguf::TensorType::Q8_0 : gguf::TensorType::F32;
    specs.push_back(SynthTensor { std::move(name), std::move(dims), type, curOff, std::move(raw) });
    curOff += specs.back().bytes.size();
}

/// @brief Builds a synthetic Qwen3 embedding GGUF v3 buffer exercising `qDim != hiddenDim` (`REQ-025-06`).
/// @param[in] normAsQ80 When `true`, encodes `blk.0.attn_norm.weight` as `Q8_0` to test load rejection.
/// @param[in] addEos When `true`, sets `tokenizer.ggml.add_eos_token=true`.
/// @satisfies REQ-025-06
std::vector<std::byte> buildSyntheticQwen3EmbedGguf(bool normAsQ80 = false, bool addEos = true)
{
    constexpr std::uint32_t layers  = 2;
    constexpr std::uint32_t hidden  = 32;
    constexpr std::uint32_t ffn     = 64;
    constexpr std::uint32_t qHeads  = 4;
    constexpr std::uint32_t kvHeads = 2;
    constexpr std::uint32_t headDim = 16; // qDim = 64 != hidden = 32
    constexpr std::uint32_t qDim    = qHeads * headDim;
    constexpr std::uint32_t kvDim   = kvHeads * headDim;
    constexpr std::uint32_t vocab   = 10;

    std::vector<SynthTensor> specs;
    std::uint64_t curOff = 0U;
    std::uint32_t seed   = 0x20270101U;
    pushSynthQ80OrF32(specs, curOff, "token_embd.weight", { hidden, vocab }, true, seed);
    pushSynthQ80OrF32(specs, curOff, "output_norm.weight", { hidden }, false, seed);
    for (std::uint32_t l = 0; l < layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        pushSynthQ80OrF32(specs, curOff, p + "attn_norm.weight", { hidden }, normAsQ80 && (l == 0U), seed);
        pushSynthQ80OrF32(specs, curOff, p + "attn_q.weight", { hidden, qDim }, true, seed);
        pushSynthQ80OrF32(specs, curOff, p + "attn_k.weight", { hidden, kvDim }, true, seed);
        pushSynthQ80OrF32(specs, curOff, p + "attn_v.weight", { hidden, kvDim }, true, seed);
        pushSynthQ80OrF32(specs, curOff, p + "attn_q_norm.weight", { headDim }, false, seed);
        pushSynthQ80OrF32(specs, curOff, p + "attn_k_norm.weight", { headDim }, false, seed);
        pushSynthQ80OrF32(specs, curOff, p + "attn_output.weight", { qDim, hidden }, true, seed);
        pushSynthQ80OrF32(specs, curOff, p + "ffn_norm.weight", { hidden }, false, seed);
        pushSynthQ80OrF32(specs, curOff, p + "ffn_gate.weight", { hidden, ffn }, true, seed);
        pushSynthQ80OrF32(specs, curOff, p + "ffn_up.weight", { hidden, ffn }, true, seed);
        pushSynthQ80OrF32(specs, curOff, p + "ffn_down.weight", { ffn, hidden }, true, seed);
    }

    std::vector<std::byte> buf;
    for (const char c : gguf::magicBytes) {
        buf.push_back(static_cast<std::byte>(c));
    }
    appendLe<std::uint32_t>(buf, gguf::supportedVersion);
    appendLe<std::uint64_t>(buf, specs.size());
    appendLe<std::uint64_t>(buf, 15U);
    auto kvU32 = [&](std::string_view k, std::uint32_t v) {
        appendGgufStr(buf, k);
        appendLe<std::uint32_t>(buf, 4U);
        appendLe<std::uint32_t>(buf, v);
    };
    auto kvStr = [&](std::string_view k, std::string_view v) {
        appendGgufStr(buf, k);
        appendLe<std::uint32_t>(buf, 8U);
        appendGgufStr(buf, v);
    };
    kvStr("general.architecture", "qwen3");
    kvU32("qwen3.block_count", layers);
    kvU32("qwen3.embedding_length", hidden);
    kvU32("qwen3.feed_forward_length", ffn);
    kvU32("qwen3.attention.head_count", qHeads);
    kvU32("qwen3.attention.head_count_kv", kvHeads);
    kvU32("qwen3.attention.key_length", headDim);
    appendGgufStr(buf, "qwen3.rope.freq_base");
    appendLe<std::uint32_t>(buf, 6U);
    appendLe<float>(buf, 1000000.0F);
    appendGgufStr(buf, "qwen3.attention.layer_norm_rms_epsilon");
    appendLe<std::uint32_t>(buf, 6U);
    appendLe<float>(buf, 1e-6F);
    kvU32("qwen3.context_length", 64U);
    kvU32("qwen3.pooling_type", 3U);
    kvU32("tokenizer.ggml.eos_token_id", 9U);
    appendGgufStr(buf, "tokenizer.ggml.add_eos_token");
    appendLe<std::uint32_t>(buf, 7U);
    appendLe<std::uint8_t>(buf, addEos ? 1U : 0U);
    appendGgufStr(buf, "tokenizer.ggml.tokens");
    appendLe<std::uint32_t>(buf, 9U);
    appendLe<std::uint32_t>(buf, 8U);
    appendLe<std::uint64_t>(buf, vocab);
    const char* tokNames[vocab] = { "a", "b", "c", "d", "e", "f", "g", "h", "i", "<|endoftext|>" };
    for (const char* t : tokNames) {
        appendGgufStr(buf, t);
    }
    appendGgufStr(buf, "tokenizer.ggml.token_type");
    appendLe<std::uint32_t>(buf, 9U);
    appendLe<std::uint32_t>(buf, 5U); // INT32
    appendLe<std::uint64_t>(buf, vocab);
    for (std::uint32_t i = 0; i < vocab; ++i) {
        appendLe<std::int32_t>(buf, (i == 9U) ? 3 : 1); // 3 = CONTROL, 1 = NORMAL
    }
    for (const SynthTensor& sp : specs) {
        appendGgufStr(buf, sp.name);
        appendLe<std::uint32_t>(buf, static_cast<std::uint32_t>(sp.dims.size()));
        for (const std::uint64_t d : sp.dims) {
            appendLe<std::uint64_t>(buf, d);
        }
        appendLe<std::uint32_t>(buf, static_cast<std::uint32_t>(sp.type));
        appendLe<std::uint64_t>(buf, sp.offset);
    }
    while ((buf.size() % 32U) != 0U) {
        buf.push_back(std::byte { 0 });
    }
    const std::size_t dataBase = buf.size();
    buf.resize(dataBase + static_cast<std::size_t>(curOff), std::byte { 0 });
    for (const SynthTensor& sp : specs) {
        std::memcpy(buf.data() + dataBase + static_cast<std::size_t>(sp.offset), sp.bytes.data(), sp.bytes.size());
    }
    return buf;
}

/// @brief Tests `Qwen3EmbeddingRunner` synthetic GGUF batch isolation, MRL truncation, and long-sequence chunking (`REQ-025-05`).
/// @satisfies REQ-025-05
void testSyntheticQwen3EmbeddingRunner()
{
    const std::vector<std::byte> ggufBytes = buildSyntheticQwen3EmbedGguf();
    auto cpu                               = std::make_shared<compute::CpuBackend>(compute::CpuOptions { .profile = compute::KernelProfile::Generic });
    herald::runner::Qwen3EmbeddingOptions opts;
    opts.maxBatchTokens = 4U; // Forces chunking on seq length 6.
    auto loaded         = herald::runner::Qwen3EmbeddingRunner::loadFromBuffer(ggufBytes, cpu, opts);
    expect(loaded.has_value(), "synthetic Qwen3 embedding GGUF loads");
    auto& runner = **loaded;
    expect(runner.embeddingDim() == 32U && runner.config().addEosToken, "Qwen3 embedding config parsed");

    // Compare packed multi-sequence batch vs individual single-sequence runs (exact causal isolation!).
    herald::types::EmbeddingRequest r1 { .model = "qwen3", .textInputs = { }, .tokenInputs = { { 1, 2, 3 } } };
    herald::types::EmbeddingRequest r2 { .model = "qwen3", .textInputs = { }, .tokenInputs = { { 4 } } };
    herald::types::EmbeddingRequest rb { .model = "qwen3", .textInputs = { }, .tokenInputs = { { 1, 2, 3 }, { 4 } } };
    auto o1 = runner.embed(r1);
    auto o2 = runner.embed(r2);
    auto ob = runner.embed(rb);
    expect(o1.has_value() && o2.has_value() && ob.has_value(), "synthetic embed calls succeed");
    expect(ob->usage.promptTokens == 4U && ob->usage.totalTokens == 4U, "embed usage sums tokens");
    expect(std::abs(vectorL2Norm(o1->embeddings[0]) - 1.0) < 1e-5, "synthetic single unit norm");
    for (std::size_t i = 0; i < 32U; ++i) {
        expect(std::abs(ob->embeddings[0][i] - o1->embeddings[0][i]) < 1e-5F, "packed batch isolates seq 0");
        expect(std::abs(ob->embeddings[1][i] - o2->embeddings[0][i]) < 1e-5F, "packed batch isolates seq 1");
    }

    // MRL truncation preserves component ratio and unit L2 norm.
    herald::types::EmbeddingRequest rm { .model = "qwen3", .textInputs = { }, .tokenInputs = { { 1, 2, 3 } }, .dimensions = 16U };
    auto om = runner.embed(rm);
    expect(om.has_value() && om->embeddings[0].size() == 16U, "synthetic MRL width");
    expect(std::abs(vectorL2Norm(om->embeddings[0]) - 1.0) < 1e-5, "synthetic MRL unit norm");
    expect(std::abs(om->embeddings[0][0] * o1->embeddings[0][1] - om->embeddings[0][1] * o1->embeddings[0][0]) < 1e-5F, "MRL ratio preserved");

    // Long-sequence chunked path (len 6 > maxBatchTokens 4) matches unchunked execution.
    auto cpuFull = std::make_shared<compute::CpuBackend>(compute::CpuOptions { .profile = compute::KernelProfile::Generic });
    herald::runner::Qwen3EmbeddingOptions optsFull;
    optsFull.maxBatchTokens = 16U;
    auto loadedFull         = herald::runner::Qwen3EmbeddingRunner::loadFromBuffer(ggufBytes, cpuFull, optsFull);
    expect(loadedFull.has_value(), "unchunked Qwen3 runner loads");
    herald::types::EmbeddingRequest rl { .model = "qwen3", .textInputs = { }, .tokenInputs = { { 0, 1, 2, 3, 4, 5 } } };
    auto oChunk = runner.embed(rl);
    auto oFull  = (*loadedFull)->embed(rl);
    expect(oChunk.has_value() && oFull.has_value(), "chunked and unchunked long-seq succeed");
    for (std::size_t i = 0; i < 32U; ++i) {
        expect(std::abs(oChunk->embeddings[0][i] - oFull->embeddings[0][i]) < 1e-4F, "chunked long-seq matches unchunked");
    }

    // String input appends EOS when add_eos_token=true, without duplicating trailing EOS.
    herald::types::EmbeddingRequest rt { .model = "qwen3", .textInputs = { "ab" }, .tokenInputs = { } };
    auto ot = runner.embed(rt);
    expect(ot.has_value() && ot->usage.promptTokens == 3U, "add_eos_token appends EOS on string input");
    herald::types::EmbeddingRequest rtDup { .model = "qwen3", .textInputs = { "<|endoftext|>" }, .tokenInputs = { } };
    auto otDup = runner.embed(rtDup);
    expect(otDup.has_value() && otDup->usage.promptTokens == 1U, "add_eos_token does not duplicate trailing EOS");

    // Non-F32 per-layer norm tensor is rejected at load time.
    const std::vector<std::byte> badNormGguf = buildSyntheticQwen3EmbedGguf(true, true);
    auto cpuBadNorm                          = std::make_shared<compute::CpuBackend>(compute::CpuOptions { .profile = compute::KernelProfile::Generic });
    auto loadedBadNorm                       = herald::runner::Qwen3EmbeddingRunner::loadFromBuffer(badNormGguf, cpuBadNorm);
    expect(!loadedBadNorm.has_value(), "non-F32 layer norm tensor rejected at load");

    // Empty string with add_eos_token=false returns 400 invalid_input_length.
    const std::vector<std::byte> noEosGguf = buildSyntheticQwen3EmbedGguf(false, false);
    auto cpuNoEos                          = std::make_shared<compute::CpuBackend>(compute::CpuOptions { .profile = compute::KernelProfile::Generic });
    auto loadedNoEos                       = herald::runner::Qwen3EmbeddingRunner::loadFromBuffer(noEosGguf, cpuNoEos);
    expect(loadedNoEos.has_value(), "no-EOS Qwen3 embedding GGUF loads");
    herald::types::EmbeddingRequest rEmpty { .model = "qwen3", .textInputs = { "" }, .tokenInputs = { } };
    auto oEmpty = (*loadedNoEos)->embed(rEmpty);
    expect(!oEmpty.has_value() && oEmpty.error().httpStatus == http::StatusCode::BadRequest
            && oEmpty.error().code.has_value() && (*oEmpty.error().code == "invalid_input_length"),
        "empty string returns invalid_input_length");
}

/// @brief Optional live parity check against `/models/Qwen/Qwen3-Embedding-0.6B-GGUF/Qwen3-Embedding-0.6B-Q8_0.gguf` (`REQ-025-05`).
/// @satisfies REQ-025-05
void testLiveQwen3EmbeddingIfAvailable()
{
    constexpr std::string_view modelPath = "/models/Qwen/Qwen3-Embedding-0.6B-GGUF/Qwen3-Embedding-0.6B-Q8_0.gguf";
    if (!std::filesystem::exists(modelPath)) {
        return;
    }
    auto cpu    = std::make_shared<compute::CpuBackend>(compute::CpuOptions { });
    auto loaded = herald::runner::Qwen3EmbeddingRunner::loadFromFile(modelPath, cpu);
    expect(loaded.has_value(), "live Qwen3-Embedding-0.6B-Q8_0.gguf loads");
    herald::types::EmbeddingRequest req;
    req.model      = "qwen3-embedding-0.6b";
    req.textInputs = {
        "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:What is the capital of China?",
        "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:Explain gravity",
        "The capital of China is Beijing.",
        "Gravity is a force that attracts two bodies towards each other. It gives weight to physical objects and is responsible for the movement of planets around the sun."
    };
    auto out = (*loaded)->embed(req);
    expect(out.has_value() && out->embeddings.size() == 4U, "live Qwen3-Embedding-0.6B produces 4 vectors");
    auto dot = [](const std::vector<float>& a, const std::vector<float>& b) {
        double acc = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            acc += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        }
        return acc;
    };
    const double s00 = dot(out->embeddings[0], out->embeddings[2]);
    const double s01 = dot(out->embeddings[0], out->embeddings[3]);
    const double s10 = dot(out->embeddings[1], out->embeddings[2]);
    const double s11 = dot(out->embeddings[1], out->embeddings[3]);
    expect(std::abs(s00 - 0.7646) < 0.02, "live cos(q0,d0) matches reference");
    expect(std::abs(s01 - 0.1414) < 0.02, "live cos(q0,d1) matches reference");
    expect(std::abs(s10 - 0.1355) < 0.02, "live cos(q1,d0) matches reference");
    expect(std::abs(s11 - 0.6000) < 0.02, "live cos(q1,d1) matches reference");
}

/// @brief Runs all Herald server, runner, and embedding verification tests.
/// @return Zero on success; aborts via `expect` on any failure.
/// @satisfies REQ-025-04
int main()
{
    testNonStreamingSuccess();
    testStreamingSSE();
    testIncrementalSSESink();
    testAllErrorStatuses();
    testTcpServerHardening();
    testSyntheticQwen35EndToEnd();
    testSyntheticQwen35MtpEquivalence();
    testDraftlessSpeculativeQwen35();
    testModelCardSamplingAndThinking();
    testPrefixStateCaching();
    testClientCompatibilityEndpoints();
    testToolCallingEndToEnd();
    testBoundedAdmissionQueue();
    testStructuredOutputs();
    testReasoningContentExtraction();
    testHttpTransportErgonomics();
    testOperationalTelemetry();
    testPipelineLayerPlacementOverflow();
    testAsymmetricPcieSpillPlacement();
    testTieredGroupedMoePrefill();
    testStrictDecode();
    testQwen4ExpSyntheticForward();
    testQwen4ExpMtpEquivalence();
    testQwen4ExpQsaSparseAttention();
    testExpertStaging();
    testQwen4ExpSpillPlacement();
    testPenaltyHistory();
    testPartitionCandidates();
    testEmbeddingReadAhead();
    testFileWeightStripes();
    testWeightStripes();
    testExpertWeightStaging();
    testPipelinePageAdvice();
    testTokenEmbeddingStorage();
    testVocabularyBalance();
    testEmbeddingOverlap();
    testEmbeddingReuse();
    testBoundarySubmission();
    testPartitionWinner();
    testQwen4ExpDualDevicePipelinedPrefill();
    testQwen4ExpLongContextAndPrefixCacheOpts();
    testQwen38TurnBoundaryPrefixCache();
    testDFlash2SyntheticDraftAndParity();
    testDFlash2CompactionRopeParity();
    testPleIoModeDecision();
    testAutoSplitModeTopologyDecision();
    testDFlash2PrefixCacheParity();
    testQwen4ExpTpPleParityAndPrefixCache();
    testQwen4ExpTpKvGrowParity();
    testQwen4ExpTpBatch20AndVerifyParity();
    testDFlash2StridedTapBatch16Parity();
    testQwen4ExpStochasticSpecAndProposerCache();
    testStreamingBufferedToolCallImmediateHeaders();
    testQwen4ExpDefaultMaxTokensCap();
    testQwen4ExpShutdownCancelActiveDecode();
    testBufferedToolCallKeepAliveDisconnect();
    testModelDirAndUnfusedQwen4Exp();
    testWave2PrefillOptimisations();
    testHalfPrecisionHyperCombine();
    testWave2PlacementAndReserves();
    testEmbeddingsEndpointContract();
    testSyntheticQwen3EmbeddingRunner();
    testLiveQwen3EmbeddingIfAvailable();
    testLiveQwen35PioneerIfAvailable();
    std::cout << "herald_tests PASSED\n";
    return EXIT_SUCCESS;
}
