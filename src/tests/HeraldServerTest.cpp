// REQ-001, REQ-002, REQ-003, REQ-004, REQ-005, REQ-006, REQ-007, REQ-009, REQ-010, REQ-011.
#include "compute/CpuBackend.hpp"
#include "gguf/Quant.hpp"
#include "gguf/Types.hpp"
#include "herald/InferenceServer.hpp"
#include "herald/ModelRunner.hpp"
#include "herald/Qwen35Runner.hpp"
#include "herald/Schemas.hpp"
#include "herald/Types.hpp"
#include "opencl/OpenCLBackend.hpp"
#include "json/Parser.hpp"
#include "json/Schema.hpp"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

/// @brief Standalone end-to-end contract tests for Herald's 13-state `InferenceServer` (`REQ-001`..`REQ-007`).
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

/// @brief Verifies that an error response matches `apiErrorSchema()` and terminates cleanly (`REQ-004`).
/// @param[in] resp Handled server response.
/// @param[in] expectedStatus Expected HTTP error status.
/// @param[in] label Assertion label.
/// @throws None (aborts via `expect` on failure).
void expectApiError(const Herald::HandledResponse& resp, Http::StatusCode expectedStatus, std::string_view label)
{
    expect(resp.status == expectedStatus, label);
    expect(resp.finalState == Herald::RequestState::Done, "TerminalCleanInv: finalState is Done");
    expect(resp.headersCommitted, "headersCommitted on error response");
    expect(!resp.doneEmitted, "doneEmitted false on error response");

    const auto parsed = Json::parse(extractBody(resp.wireBytes));
    expect(parsed.has_value(), "error body parses as JSON");
    expect(Json::validate(*parsed, Herald::apiErrorSchema()).has_value(), "error body matches api_error.schema.json");
}

/// @brief Tests non-streaming `200`, `REQ-002`, `REQ-005` usage accounting, and `REQ-006` finish reasons.
/// @throws None (aborts via `expect` on failure).
void testNonStreamingSuccess()
{
    Herald::DeterministicModelRunner runner(2, "one two three");
    Herald::InferenceServer server(runner);

    const std::string body = R"({"model":"qwen3.5-4b","messages":[{"role":"user","content":"hello world"}]})";
    const auto resp = server.handleRawRequest(makePostRequest(body));
    expect(resp.status == Http::StatusCode::Ok, "non-streaming HTTP 200");
    expect(resp.finalState == Herald::RequestState::Done, "non-streaming reaches Done");
    expect(resp.headersCommitted && !resp.doneEmitted, "non-streaming flags");

    const auto parsed = Json::parse(extractBody(resp.wireBytes));
    expect(parsed.has_value(), "response body is valid JSON");
    expect(Json::validate(*parsed, Herald::chatCompletionResponseSchema()).has_value(),
        "response matches chat_completion_response.schema.json");

    const auto* usage = parsed->find("usage");
    const auto prompt = static_cast<std::uint64_t>(usage->find("prompt_tokens")->asNumber());
    const auto completion = static_cast<std::uint64_t>(usage->find("completion_tokens")->asNumber());
    const auto total = static_cast<std::uint64_t>(usage->find("total_tokens")->asNumber());
    expect(total == prompt + completion, "REQ-005 total_tokens == prompt + completion");

    const auto* choices = parsed->find("choices");
    expect(choices->asArray()[0].find("finish_reason")->asString() == "stop", "default finish_reason is stop");

    // max_tokens = 2 forces finish_reason == "length".
    const std::string lenBody = R"({"model":"qwen3.5-4b","messages":[{"role":"user","content":"hi"}],"max_tokens":2})";
    const auto lenResp = server.handleRawRequest(makePostRequest(lenBody));
    expect(lenResp.status == Http::StatusCode::Ok, "max_tokens HTTP 200");
    const auto lenJson = Json::parse(extractBody(lenResp.wireBytes));
    expect(lenJson->find("choices")->asArray()[0].find("finish_reason")->asString() == "length",
        "max_tokens produces finish_reason=length");

    // Overflow guard in makeTokenUsage (REQ-005).
    expect(!Herald::makeTokenUsage(std::numeric_limits<std::uint64_t>::max(), 1).has_value(),
        "makeTokenUsage rejects uint64 overflow");
}

/// @brief Tests streaming SSE wire framing, chunk schemas, and `[DONE]` termination (`REQ-003`, `REQ-006`).
/// @throws None (aborts via `expect` on failure).
void testStreamingSSE()
{
    Herald::DeterministicModelRunner runner(2, "alpha beta");
    Herald::InferenceServer server(runner);

    const std::string body = R"({"model":"qwen3.5-4b","messages":[{"role":"user","content":"go"}],"stream":true})";
    const auto resp = server.handleRawRequest(makePostRequest(body));
    expect(resp.status == Http::StatusCode::Ok, "SSE HTTP 200");
    expect(resp.finalState == Herald::RequestState::Done, "SSE reaches Done");
    expect(resp.headersCommitted && resp.doneEmitted, "SSE headersCommitted and doneEmitted true");
    expect(resp.wireBytes.find("Content-Type: text/event-stream\r\n") != std::string::npos,
        "SSE Content-Type header");

    std::string_view remaining = extractBody(resp.wireBytes);
    expect(!remaining.empty(), "SSE body non-empty");

    bool sawDone = false;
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
            const auto chunkJson = Json::parse(payload);
            expect(chunkJson.has_value(), "SSE chunk is valid JSON");
            expect(Json::validate(*chunkJson, Herald::chatCompletionChunkSchema()).has_value(),
                "SSE chunk matches chat_completion_chunk.schema.json");
            ++chunkCount;
        }
    }
    expect(sawDone && chunkCount >= 2, "SSE emitted chunks and terminal [DONE]");
}

/// @brief Tests all error status codes `400`, `401`, `404`, `405`, `429`, and `500` (`REQ-004`).
/// @throws None (aborts via `expect` on failure).
void testAllErrorStatuses()
{
    Herald::DeterministicModelRunner runner(1, "ok");
    Herald::ServerConfig cfg;
    cfg.bearerToken = "secret-token";
    Herald::InferenceServer server(runner, cfg);

    expectApiError(server.handleRawRequest("BADREQUEST\r\n\r\n"), Http::StatusCode::BadRequest, "400 malformed HTTP");
    expectApiError(server.handleRawRequest("POST /wrong HTTP/1.1\r\n\r\n"), Http::StatusCode::NotFound, "404 wrong path");
    expectApiError(server.handleRawRequest("GET /v1/chat/completions HTTP/1.1\r\n\r\n"),
        Http::StatusCode::MethodNotAllowed, "405 GET method");
    expectApiError(server.handleRawRequest(makePostRequest("{}")), Http::StatusCode::Unauthorized, "401 missing bearer");
    expectApiError(server.handleRawRequest(makePostRequest("{}", "Bearer wrong")),
        Http::StatusCode::Unauthorized, "401 wrong bearer");
    expectApiError(server.handleRawRequest(makePostRequest("{bad-json", "Bearer secret-token")),
        Http::StatusCode::BadRequest, "400 invalid JSON");
    expectApiError(server.handleRawRequest(makePostRequest(R"({"model":"x"})", "Bearer secret-token")),
        Http::StatusCode::BadRequest, "400 schema missing messages");
    expectApiError(server.handleRawRequest(
                       makePostRequest(R"({"model":"x","messages":[{"role":"user","content":"hi"}],"temperature":3.0})",
                           "Bearer secret-token")),
        Http::StatusCode::BadRequest, "400 temperature out of range");

    // Exhaust concurrency slot to trigger 429 Too Many Requests.
    expect(runner.tryAcquireSlot(), "acquire sole slot");
    expectApiError(server.handleRawRequest(
                       makePostRequest(R"({"model":"x","messages":[{"role":"user","content":"hi"}]})",
                           "Bearer secret-token")),
        Http::StatusCode::TooManyRequests, "429 capacity exhausted");
    runner.releaseSlot();

    // Simulate pre-commit model failure to trigger 500 Internal Server Error.
    runner.setSimulateFailure(true);
    expectApiError(server.handleRawRequest(
                       makePostRequest(R"({"model":"x","messages":[{"role":"user","content":"hi"}]})",
                           "Bearer secret-token")),
        Http::StatusCode::InternalServerError, "500 pre-commit failure");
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
/// @param[in] includeMtp When `true`, appends a `blk.4` NextN/MTP layer with `Q8_0` `eh_proj` weights.
/// @return Complete GGUF v3 binary image.
/// @throws std::bad_alloc if buffer allocation fails.
std::vector<std::byte> buildSyntheticQwen35Gguf(bool includeMtp = false)
{
    constexpr std::uint32_t layers = 4;
    constexpr std::uint32_t hidden = 16;
    constexpr std::uint32_t ffn = 32;
    constexpr std::uint32_t qHeads = 2;
    constexpr std::uint32_t kvHeads = 1;
    constexpr std::uint32_t headDim = 8;
    constexpr std::uint32_t ropeDim = 4;
    constexpr std::uint32_t ssmConv = 4;
    constexpr std::uint32_t ssmState = 4;
    constexpr std::uint32_t ssmGroups = 2;
    constexpr std::uint32_t ssmRank = 4;
    constexpr std::uint32_t ssmInner = 16;
    constexpr std::uint32_t convDim = 2 * ssmGroups * ssmState + ssmRank * ssmState; // 32
    constexpr std::uint32_t vocab = 12;

    struct TensorSpec {
        std::string name;
        std::vector<std::uint64_t> dims;
        Gguf::TensorType type;
        std::uint64_t offset;
        std::vector<std::byte> bytes;
    };

    std::vector<TensorSpec> specs;
    std::uint64_t curOff = 0;
    auto addTensor = [&](std::string name, std::vector<std::uint64_t> dims, float fillVal) {
        std::uint64_t count = 1;
        for (const auto d : dims)
            count *= d;
        while ((curOff % 32) != 0)
            ++curOff;
        std::vector<float> vals(count, fillVal);
        std::vector<std::byte> raw(count * sizeof(float));
        std::memcpy(raw.data(), vals.data(), raw.size());
        specs.push_back(TensorSpec {
            .name = std::move(name),
            .dims = std::move(dims),
            .type = Gguf::TensorType::F32,
            .offset = curOff,
            .bytes = std::move(raw) });
        curOff += count * sizeof(float);
    };
    auto addQ80Tensor = [&](std::string name, std::vector<std::uint64_t> dims) {
        std::uint64_t count = 1;
        for (const auto d : dims)
            count *= d;
        while ((curOff % 32) != 0)
            ++curOff;
        const std::size_t nBlocks = count / 32;
        std::vector<Gguf::BlockQ80> blocks(nBlocks);
        for (std::size_t b = 0; b < nBlocks; ++b) {
            blocks[b].d = 0x2400U; // ~0.0078125
            for (std::size_t j = 0; j < 32; ++j)
                blocks[b].qs[j] = static_cast<std::int8_t>((b + j) % 5 - 2);
        }
        std::vector<std::byte> raw(blocks.size() * sizeof(Gguf::BlockQ80));
        std::memcpy(raw.data(), blocks.data(), raw.size());
        specs.push_back(TensorSpec {
            .name = std::move(name),
            .dims = std::move(dims),
            .type = Gguf::TensorType::Q8_0,
            .offset = curOff,
            .bytes = std::move(raw) });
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

    const std::vector<std::string> vocabTokens {
        "h", "i", "o", "k", " ", "\xC4\xA0", "\xC4\x8A",
        "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"
    };
    const std::vector<std::int32_t> vocabTypes { 1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 4, 4 };

    std::vector<std::byte> buf;
    for (const char c : Gguf::magicBytes)
        buf.push_back(static_cast<std::byte>(c));
    appendLe<std::uint32_t>(buf, 3);
    appendLe<std::uint64_t>(buf, specs.size());
    appendLe<std::uint64_t>(buf, 17); // KV metadata count

    auto kvStr = [&](std::string_view k, std::string_view v) {
        appendGgufStr(buf, k);
        appendLe<std::uint32_t>(buf, static_cast<std::uint32_t>(Gguf::MetadataType::String));
        appendGgufStr(buf, v);
    };
    auto kvU32 = [&](std::string_view k, std::uint32_t v) {
        appendGgufStr(buf, k);
        appendLe<std::uint32_t>(buf, static_cast<std::uint32_t>(Gguf::MetadataType::UInt32));
        appendLe<std::uint32_t>(buf, v);
    };
    auto kvF32 = [&](std::string_view k, float v) {
        appendGgufStr(buf, k);
        appendLe<std::uint32_t>(buf, static_cast<std::uint32_t>(Gguf::MetadataType::Float32));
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
    appendLe<std::uint32_t>(buf, static_cast<std::uint32_t>(Gguf::MetadataType::Array));
    appendLe<std::uint32_t>(buf, static_cast<std::uint32_t>(Gguf::MetadataType::String));
    appendLe<std::uint64_t>(buf, vocabTokens.size());
    for (const auto& t : vocabTokens)
        appendGgufStr(buf, t);

    // Replace KV count from placeholder to real count before writing remaining keys.
    const std::uint64_t realKvCount = includeMtp ? 20 : 19;
    std::memcpy(buf.data() + 16, &realKvCount, sizeof(realKvCount));

    if (includeMtp)
        kvU32("qwen35.nextn_predict_layers", 1);

    appendGgufStr(buf, "tokenizer.ggml.token_type");
    appendLe<std::uint32_t>(buf, static_cast<std::uint32_t>(Gguf::MetadataType::Array));
    appendLe<std::uint32_t>(buf, static_cast<std::uint32_t>(Gguf::MetadataType::Int32));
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
    auto cpu = std::make_shared<Compute::CpuBackend>();
    auto runner = Herald::Qwen35ModelRunner::loadFromBuffer(
        ggufBytes,
        cpu,
        Herald::Qwen35RunnerOptions { .maxConcurrent = 1, .maxContextTokens = 64, .enableThinking = false });
    expect(runner.has_value(), "load synthetic Qwen3.5-4L GGUF");
    expect((*runner)->config().numLayers == 4U, "synthetic model has 4 layers");

    Herald::InferenceServer server(**runner);
    const std::string body = R"({"model":"qwen3.5-tiny","messages":[{"role":"user","content":"hi"}],"temperature":0.0,"max_tokens":4})";
    const auto resp = server.handleRawRequest(makePostRequest(body));
    expect(resp.status == Http::StatusCode::Ok, "synthetic Qwen3.5 HTTP 200");
    const auto parsed = Json::parse(extractBody(resp.wireBytes));
    expect(parsed.has_value(), "synthetic Qwen3.5 valid JSON");
    expect(Json::validate(*parsed, Herald::chatCompletionResponseSchema()).has_value(),
        "synthetic Qwen3.5 matches response schema");
    runner->reset();
    expect(cpu->liveBufferCount() == 0, "synthetic Qwen3.5 frees all backend buffers");
}

/// @brief Verifies synthetic MTP speculative decoding matches non-MTP greedy output verbatim (`REQ-009`).
/// @throws None (aborts via `expect` on failure).
void testSyntheticQwen35MtpEquivalence()
{
    const auto ggufBytes = buildSyntheticQwen35Gguf(true);
    auto cpu = std::make_shared<Compute::CpuBackend>();

    auto refRunner = Herald::Qwen35ModelRunner::loadFromBuffer(
        ggufBytes,
        cpu,
        Herald::Qwen35RunnerOptions { .maxConcurrent = 1, .maxContextTokens = 64, .enableThinking = false, .enableMtp = false });
    expect(refRunner.has_value() && !(*refRunner)->mtpActive(), "load synthetic model with MTP disabled");

    const Herald::ChatCompletionRequest req {
        .model = "qwen3.5-tiny",
        .messages = { Herald::ChatMessage { .role = Herald::MessageRole::User, .content = "hi" } },
        .stream = false,
        .maxTokens = 6,
        .temperature = 0.0,
        .topP = 1.0,
        .stop = { }
    };
    const auto refOut = (*refRunner)->generate(req);
    expect(refOut.has_value(), "baseline greedy generation succeeds");
    std::string refText;
    for (const auto& ev : refOut->events)
        refText.append(ev.text);

    for (std::size_t drafts : { std::size_t { 1 }, std::size_t { 2 } }) {
        auto mtpRunner = Herald::Qwen35ModelRunner::loadFromBuffer(
            ggufBytes,
            cpu,
            Herald::Qwen35RunnerOptions {
                .maxConcurrent = 1,
                .maxContextTokens = 64,
                .enableThinking = false,
                .enableMtp = true,
                .mtpDraftTokens = drafts });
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
            "MTP usage accounting matches REQ-005");
        expect((*mtpRunner)->lastMtpStats().draftsProposed > 0, "MTP proposed drafts");
    }

    refRunner->reset();
    expect(cpu->liveBufferCount() == 0, "synthetic Qwen3.5 MTP frees all backend buffers");
}

/// @brief Runs live end-to-end `POST /v1/chat/completions` against Qwen3.5-4B on AMD `gfx1200` when available (`REQ-009`).
/// @throws None (aborts via `expect` only when both model and OpenCL device are available).
void testLiveQwen35PioneerIfAvailable()
{
    constexpr std::string_view pioneerPath { "/models/unsloth/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-Q4_K_M.gguf" };
    if (::access(std::string(pioneerPath).c_str(), R_OK) != 0)
        return;

    auto ocl = OpenCL::OpenCLBackend::create();
    if (!ocl)
        return;

    std::shared_ptr<Compute::Backend> backend(std::move(*ocl));
    std::cout << "Loading live Qwen3.5-4B on OpenCL device: " << backend->info().deviceName << '\n';
    const auto t0 = std::chrono::steady_clock::now();
    auto runner = Herald::Qwen35ModelRunner::loadFromFile(
        pioneerPath,
        backend,
        Herald::Qwen35RunnerOptions { .maxConcurrent = 1, .maxContextTokens = 256, .enableThinking = false });
    expect(runner.has_value(), "load live Qwen3.5-4B-Q4_K_M.gguf");
    const auto t1 = std::chrono::steady_clock::now();
    std::cout << "Model loaded in "
              << std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count() << " ms\n";

    Herald::InferenceServer server(**runner);
    const std::string body = R"({"model":"qwen3.5-4b","messages":[{"role":"user","content":"What is the capital of France? Reply in one word."}],"temperature":0.0,"max_tokens":16})";
    const auto g0 = std::chrono::steady_clock::now();
    const auto resp = server.handleRawRequest(makePostRequest(body));
    const auto g1 = std::chrono::steady_clock::now();
    expect(resp.status == Http::StatusCode::Ok, "live Qwen3.5-4B HTTP 200");

    const auto parsed = Json::parse(extractBody(resp.wireBytes));
    expect(parsed.has_value(), "live Qwen3.5-4B valid JSON");
    expect(Json::validate(*parsed, Herald::chatCompletionResponseSchema()).has_value(),
        "live Qwen3.5-4B matches response schema");
    const auto* usage = parsed->find("usage");
    const auto promptTok = static_cast<std::uint64_t>(usage->find("prompt_tokens")->asNumber());
    const auto compTok = static_cast<std::uint64_t>(usage->find("completion_tokens")->asNumber());
    const auto totalTok = static_cast<std::uint64_t>(usage->find("total_tokens")->asNumber());
    expect(totalTok == promptTok + compTok, "live REQ-005 usage accounting");

    const auto& content = parsed->find("choices")->asArray()[0].find("message")->find("content")->asString();
    expect(!content.empty(), "live Qwen3.5-4B produced non-empty reply");
    std::cout << "Live reply (" << compTok << " tok, "
              << std::chrono::duration_cast<std::chrono::milliseconds>(g1 - g0).count() << " ms): \""
              << content << "\"\n";

    // Measure live MTP acceptance rate on a longer greedy completion (REQ-009).
    const std::string longBody = R"({"model":"qwen3.5-4b","messages":[{"role":"user","content":"Explain in one concise paragraph why formal verification helps protocol servers avoid subtle bugs."}],"temperature":0.0,"max_tokens":64})";
    const auto lg0 = std::chrono::steady_clock::now();
    const auto lresp = server.handleRawRequest(makePostRequest(longBody));
    const auto lg1 = std::chrono::steady_clock::now();
    expect(lresp.status == Http::StatusCode::Ok, "live Qwen3.5-4B long HTTP 200");
    const auto lparsed = Json::parse(extractBody(lresp.wireBytes));
    expect(lparsed.has_value(), "live Qwen3.5-4B long valid JSON");
    const auto lcomp = static_cast<std::uint64_t>(lparsed->find("usage")->find("completion_tokens")->asNumber());
    const auto lms = std::chrono::duration_cast<std::chrono::milliseconds>(lg1 - lg0).count();
    const auto stats = (*runner)->lastMtpStats();
    const double rate = stats.draftsProposed > 0
        ? (100.0 * static_cast<double>(stats.draftsAccepted) / static_cast<double>(stats.draftsProposed))
        : 0.0;
    std::cout << "Live MTP stats: " << lcomp << " tok in " << lms << " ms, drafts="
              << stats.draftsAccepted << "/" << stats.draftsProposed << " (" << rate << "%)\n";
}

} // namespace

/// @brief Verifies incremental `WireSink` SSE emission ordering (`REQ-003`).
/// @throws None (aborts via `expect` on failure).
void testIncrementalSSESink()
{
    Herald::DeterministicModelRunner runner(2, "Hi there");
    Herald::InferenceServer server(runner);
    const std::string body = R"({"model":"qwen3.5","messages":[{"role":"user","content":"hello"}],"stream":true})";

    std::vector<std::string> chunks;
    const auto resp = server.handleRawRequest(makePostRequest(body), [&](std::string_view chunk) {
        chunks.emplace_back(chunk);
    });
    expect(resp.status == Http::StatusCode::Ok, "incremental SSE HTTP 200");
    expect(resp.headersCommitted, "incremental SSE headers committed");
    expect(resp.doneEmitted, "incremental SSE DONE emitted");
    expect(resp.finalState == Herald::RequestState::Done, "incremental SSE final state Done");
    expect(chunks.size() >= 3U, "incremental SSE emitted headers + delta(s) + final frame separately");
    expect(chunks.front().find("text/event-stream") != std::string::npos, "first sink chunk is SSE headers");
    expect(chunks.back().find("data: [DONE]\n\n") != std::string::npos, "last sink chunk ends with [DONE]");
}

/// @brief Entry point for Herald core server end-to-end tests (`REQ-001`..`REQ-011`).
/// @return `EXIT_SUCCESS` when all assertions pass.
/// @throws None (aborts via `expect` on assertion failure).
int main()
{
    testNonStreamingSuccess();
    testStreamingSSE();
    testIncrementalSSESink();
    testAllErrorStatuses();
    testSyntheticQwen35EndToEnd();
    testSyntheticQwen35MtpEquivalence();
    testLiveQwen35PioneerIfAvailable();
    std::cout << "herald_tests PASSED\n";
    return EXIT_SUCCESS;
}
