"""JSON Schema, usage invariant, finish_reason, and SSE wire-format tests."""

from __future__ import annotations

import json
from pathlib import Path

import fastjsonschema
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCHEMA_DIR = ROOT / "model" / "schemas"


def load_validator(name: str):
    schema = json.loads((SCHEMA_DIR / name).read_text(encoding="utf-8"))
    return fastjsonschema.compile(schema)


validate_request = load_validator("chat_completion_request.schema.json")
validate_response = load_validator("chat_completion_response.schema.json")
validate_chunk = load_validator("chat_completion_chunk.schema.json")
validate_error = load_validator("api_error.schema.json")
validate_models = load_validator("models_list_response.schema.json")
validate_health = load_validator("health_response.schema.json")
validate_embed_request = load_validator("embedding_request.schema.json")
validate_embed_response = load_validator("embedding_response.schema.json")


def parse_and_verify_sse(raw_stream: str) -> list[dict]:
    """Verify REQ-003 SSE wire format: 'data: {json}\\n\\n' ending with 'data: [DONE]\\n\\n'."""
    assert raw_stream.endswith("data: [DONE]\n\n"), "SSE stream must terminate with 'data: [DONE]\\n\\n'"
    parts = raw_stream.split("\n\n")
    assert parts[-1] == "", "SSE stream must end with blank line delimiter"
    frames = parts[:-1]
    assert len(frames) >= 2, "SSE stream must include at least one chunk and [DONE]"
    assert frames[-1] == "data: [DONE]", "Final SSE frame must be [DONE]"

    chunks: list[dict] = []
    for frame in frames[:-1]:
        assert frame.startswith("data: "), f"Malformed SSE frame prefix: {frame!r}"
        payload = json.loads(frame[len("data: ") :])
        validate_chunk(payload)
        chunks.append(payload)
    return chunks


def test_request_schema_valid():
    validate_request(
        {
            "model": "llama-3.2-3b-instruct.Q4_K_M.gguf",
            "messages": [{"role": "user", "content": "Hello"}],
        }
    )
    validate_request(
        {
            "model": "llama-3.2-3b-instruct.Q4_K_M.gguf",
            "messages": [
                {"role": "system", "content": "You are concise."},
                {"role": "user", "content": "Say hi"},
                {"role": "assistant", "content": "Hi!"},
                {"role": "tool", "content": "ok"},
            ],
            "stream": True,
            "max_tokens": 128,
            "temperature": 0.7,
            "top_p": 0.9,
            "min_p": 0.05,
            "top_k": 20,
            "presence_penalty": 1.5,
            "repetition_penalty": 1.1,
            "reasoning_effort": "low",
            "enable_thinking": True,
            "stop": ["</s>", "\n\n"],
        }
    )
    validate_request(
        {
            "model": "qwen3.5-4b",
            "messages": [{"role": "user", "content": "Bounds check"}],
            "top_k": 1,
            "presence_penalty": -2.0,
            "reasoning_effort": "off",
            "enable_thinking": False,
        }
    )
    validate_request(
        {
            "model": "qwen3.5-4b",
            "messages": [{"role": "user", "content": "Null check"}],
            "top_k": None,
            "min_p": None,
            "presence_penalty": 2.0,
            "repetition_penalty": None,
            "reasoning_effort": "xhigh",
            "enable_thinking": None,
            "max_completion_tokens": 64,
            "seed": 42,
            "n": 1,
            "user": "client-user",
            "stream_options": {"include_usage": True},
        }
    )


@pytest.mark.parametrize(
    "payload",
    [
        {"model": "m", "messages": []},
        {"model": "m", "messages": [{"role": "invalid", "content": "x"}]},
        {"model": "m", "messages": [{"role": "user", "content": "x"}], "temperature": 2.1},
        {"model": "m", "messages": [{"role": "user", "content": "x"}], "temperature": -0.1},
        {"model": "m", "messages": [{"role": "user", "content": "x"}], "max_tokens": 0},
        {"model": "m", "messages": [{"role": "user", "content": "x"}], "top_k": 0},
        {"model": "m", "messages": [{"role": "user", "content": "x"}], "top_k": 1.5},
        {"model": "m", "messages": [{"role": "user", "content": "x"}], "presence_penalty": -2.1},
        {"model": "m", "messages": [{"role": "user", "content": "x"}], "presence_penalty": 2.1},
        {"model": "m", "messages": [{"role": "user", "content": "x"}], "min_p": -0.1},
        {"model": "m", "messages": [{"role": "user", "content": "x"}], "min_p": 1.1},
        {"model": "m", "messages": [{"role": "user", "content": "x"}], "repetition_penalty": 0},
        {"model": "m", "messages": [{"role": "user", "content": "x"}], "repetition_penalty": 11},
        {"model": "m", "messages": [{"role": "user", "content": "x"}], "reasoning_effort": "ultra"},
        {"model": "m", "messages": [{"role": "user", "content": "x"}], "enable_thinking": "yes"},
        {"model": "m", "messages": [{"role": "user", "content": "x"}], "max_completion_tokens": 0},
        {"model": "m", "messages": [{"role": "user", "content": "x"}], "seed": 1.5},
        {"model": "m", "messages": [{"role": "user", "content": "x"}], "n": 0},
        {"model": "m", "messages": [{"role": "user", "content": "x"}], "n": 2},
        {"model": "m", "messages": [{"role": "user", "content": "x"}], "stream_options": {"extra": True}},
        {
            "model": "m",
            "messages": [{"role": "user", "content": "x"}],
            "stop": ["a", "b", "c", "d", "e"],
        },
        {"model": "m", "messages": [{"role": "user", "content": "x"}], "unknown": True},
    ],
)
def test_request_schema_invalid(payload: dict):
    with pytest.raises(fastjsonschema.JsonSchemaException):
        validate_request(payload)


def test_response_schema_and_req005_req006():
    resp = {
        "id": "chatcmpl-001",
        "object": "chat.completion",
        "created": 1734640000,
        "model": "llama-3.2-3b-instruct.Q4_K_M.gguf",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hello!"},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 2,
            "total_tokens": 12,
            "prompt_tokens_details": {"cached_tokens": 4},
        },
    }
    validate_response(resp)
    # REQ-005 usage accounting invariant
    assert resp["usage"]["total_tokens"] == (
        resp["usage"]["prompt_tokens"] + resp["usage"]["completion_tokens"]
    )
    assert resp["usage"]["prompt_tokens_details"]["cached_tokens"] <= resp["usage"]["prompt_tokens"]

    bad_cached = json.loads(json.dumps(resp))
    bad_cached["usage"]["prompt_tokens_details"]["cached_tokens"] = -1
    with pytest.raises(fastjsonschema.JsonSchemaException):
        validate_response(bad_cached)

    bad_details_extra = json.loads(json.dumps(resp))
    bad_details_extra["usage"]["prompt_tokens_details"]["extra"] = 1
    with pytest.raises(fastjsonschema.JsonSchemaException):
        validate_response(bad_details_extra)
    # REQ-006 finish reason
    assert resp["choices"][0]["finish_reason"] in {
        "stop",
        "length",
        "content_filter",
        "tool_calls",
        "function_call",
    }


def test_response_schema_rejects_bad_object_and_finish_reason():
    bad = {
        "id": "chatcmpl-002",
        "object": "chat.completion.chunk",
        "created": 1734640000,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "x"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    with pytest.raises(fastjsonschema.JsonSchemaException):
        validate_response(bad)

    bad["object"] = "chat.completion"
    bad["choices"][0]["finish_reason"] = "cancelled"
    with pytest.raises(fastjsonschema.JsonSchemaException):
        validate_response(bad)


def test_sse_stream_wire_format_req003():
    frames = [
        {
            "id": "chatcmpl-s1",
            "object": "chat.completion.chunk",
            "created": 1734640000,
            "model": "m",
            "choices": [
                {"index": 0, "delta": {"role": "assistant", "content": "He"}, "finish_reason": None}
            ],
        },
        {
            "id": "chatcmpl-s1",
            "object": "chat.completion.chunk",
            "created": 1734640000,
            "model": "m",
            "choices": [{"index": 0, "delta": {"content": "llo"}, "finish_reason": None}],
        },
        {
            "id": "chatcmpl-s1",
            "object": "chat.completion.chunk",
            "created": 1734640000,
            "model": "m",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        },
    ]
    wire = "".join(f"data: {json.dumps(f)}\n\n" for f in frames) + "data: [DONE]\n\n"
    parsed = parse_and_verify_sse(wire)
    assert len(parsed) == 3
    assert parsed[-1]["choices"][0]["finish_reason"] == "stop"

    with pytest.raises(AssertionError):
        parse_and_verify_sse(f"data: {json.dumps(frames[0])}\n\n")


def test_error_schema_req004():
    validate_error({"error": {"message": "Unauthorized", "type": "auth_error"}})
    validate_error(
        {
            "error": {
                "message": "temperature must be between 0 and 2",
                "type": "invalid_request_error",
                "code": "invalid_temperature",
                "param": "temperature",
            }
        }
    )
    validate_error({"error": {"message": "Bad request", "type": "invalid_request_error", "code": None}})

    with pytest.raises(fastjsonschema.JsonSchemaException):
        validate_error({"error": {"message": "missing type"}})
    with pytest.raises(fastjsonschema.JsonSchemaException):
        validate_error({"error": {"type": "missing_message"}})


def test_models_and_health_and_stream_usage_schemas_req012():
    validate_health({"status": "ok"})
    with pytest.raises(fastjsonschema.JsonSchemaException):
        validate_health({"status": "degraded"})
    with pytest.raises(fastjsonschema.JsonSchemaException):
        validate_health({"status": "ok", "extra": 1})

    validate_models(
        {
            "object": "list",
            "data": [
                {
                    "id": "Qwen3.5-4B-Q4_K_M",
                    "object": "model",
                    "created": 1734640000,
                    "owned_by": "herald",
                }
            ],
        }
    )
    with pytest.raises(fastjsonschema.JsonSchemaException):
        validate_models({"object": "list", "data": []})

    usage_chunk = {
        "id": "chatcmpl-u1",
        "object": "chat.completion.chunk",
        "created": 1734640000,
        "model": "m",
        "choices": [],
        "usage": {
            "prompt_tokens": 8,
            "completion_tokens": 4,
            "total_tokens": 12,
            "prompt_tokens_details": {"cached_tokens": 6},
        },
    }
    validate_chunk(usage_chunk)

    bad_usage_chunk = json.loads(json.dumps(usage_chunk))
    bad_usage_chunk["usage"]["prompt_tokens_details"]["cached_tokens"] = -1
    with pytest.raises(fastjsonschema.JsonSchemaException):
        validate_chunk(bad_usage_chunk)

    bad_usage_chunk_extra = json.loads(json.dumps(usage_chunk))
    bad_usage_chunk_extra["usage"]["prompt_tokens_details"]["unknown"] = True
    with pytest.raises(fastjsonschema.JsonSchemaException):
        validate_chunk(bad_usage_chunk_extra)


def test_tool_calling_schemas_req013():
    tool_def = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Fetch weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string"}, "unit": {"type": "string"}},
                "required": ["location"],
            },
        },
    }
    tool_call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"location":"Tokyo","unit":"celsius"}'},
    }

    for choice in ("auto", "none", "required", {"type": "function", "function": {"name": "get_weather"}}):
        validate_request(
            {
                "model": "qwen3.5",
                "messages": [
                    {"role": "user", "content": "Weather in Tokyo?"},
                    {"role": "assistant", "content": None, "tool_calls": [tool_call]},
                    {"role": "tool", "tool_call_id": "call_1", "content": '{"temp_c":18}'},
                ],
                "tools": [tool_def],
                "tool_choice": choice,
            }
        )

    validate_response(
        {
            "id": "chatcmpl-tc1",
            "object": "chat.completion",
            "created": 1734640000,
            "model": "qwen3.5",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": None, "tool_calls": [tool_call]},
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
        }
    )

    validate_chunk(
        {
            "id": "chatcmpl-tc1",
            "object": "chat.completion.chunk",
            "created": 1734640000,
            "model": "qwen3.5",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": '{"location":"Tokyo"}'},
                            }
                        ],
                    },
                    "finish_reason": None,
                }
            ],
        }
    )

    with pytest.raises(fastjsonschema.JsonSchemaException):
        validate_request(
            {
                "model": "qwen3.5",
                "messages": [{"role": "user", "content": "hi"}],
                "tool_choice": "invalid_mode",
            }
        )
    with pytest.raises(fastjsonschema.JsonSchemaException):
        validate_request(
            {
                "model": "qwen3.5",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "invalid", "function": {"name": "f"}}],
            }
        )


def test_response_format_schemas_req015():
    for fmt in (
        {"type": "text"},
        {"type": "json_object"},
        {"type": "json_schema", "json_schema": {"name": "answer"}},
        {
            "type": "json_schema",
            "json_schema": {
                "name": "person",
                "description": "Structured person record",
                "schema": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
                    "required": ["name", "age"],
                    "additionalProperties": False,
                },
                "strict": True,
            },
        },
        {
            "type": "json_schema",
            "json_schema": {
                "name": "nullable_opt",
                "description": None,
                "schema": None,
                "strict": None,
            },
        },
        None,
    ):
        validate_request(
            {
                "model": "qwen3.5",
                "messages": [{"role": "user", "content": "hi"}],
                "response_format": fmt,
            }
        )

    for bad_fmt in (
        {"type": "xml"},
        {"type": "json_schema"},
        {"type": "json_schema", "json_schema": {"name": ""}},
        {"type": "json_schema", "json_schema": {"name": "bad name"}},
        {"type": "json_schema", "json_schema": {"name": "answer", "strict": True}},
        {"type": "json_schema", "json_schema": {"name": "answer", "strict": True, "schema": None}},
        {"type": "text", "extra": 1},
    ):
        with pytest.raises(fastjsonschema.JsonSchemaException):
            validate_request(
                {
                    "model": "qwen3.5",
                    "messages": [{"role": "user", "content": "hi"}],
                    "response_format": bad_fmt,
                }
            )


def test_reasoning_content_schemas_req016():
    validate_request(
        {
            "model": "qwen3.5",
            "messages": [
                {"role": "user", "content": "2+2?"},
                {"role": "assistant", "content": "4", "reasoning_content": "Add 2 and 2."},
                {"role": "user", "content": "Thanks"},
            ],
        }
    )
    validate_response(
        {
            "id": "chatcmpl-r1",
            "object": "chat.completion",
            "created": 1734640000,
            "model": "qwen3.5",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "4",
                        "reasoning_content": "Add 2 and 2.",
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 8, "total_tokens": 13},
        }
    )
    validate_chunk(
        {
            "id": "chatcmpl-r1",
            "object": "chat.completion.chunk",
            "created": 1734640000,
            "model": "qwen3.5",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "reasoning_content": "Thinking..."},
                    "finish_reason": None,
                }
            ],
        }
    )
    with pytest.raises(fastjsonschema.JsonSchemaException):
        validate_response(
            {
                "id": "chatcmpl-r2",
                "object": "chat.completion",
                "created": 1734640000,
                "model": "qwen3.5",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "4", "reasoning_content": 123},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 8, "total_tokens": 13},
            }
        )


def test_embedding_request_and_response_schemas_req025():
    for valid_req in (
        {"model": "qwen3-embedding-0.6b", "input": "hello"},
        {"model": "qwen3-embedding-0.6b", "input": ["hello", "world"]},
        {"model": "qwen3-embedding-0.6b", "input": [1, 2, 3]},
        {"model": "qwen3-embedding-0.6b", "input": [[1, 2], [3, 4, 5]]},
        {
            "model": "qwen3-embedding-0.6b",
            "input": "hello",
            "encoding_format": "float",
            "dimensions": 256,
            "user": "caller-1",
        },
        {
            "model": "qwen3-embedding-0.6b",
            "input": "hello",
            "encoding_format": "base64",
            "dimensions": None,
            "user": None,
        },
        {"model": "qwen3-embedding-0.6b", "input": "hello", "encoding_format": None},
    ):
        validate_embed_request(valid_req)

    for bad_req in (
        {"model": "m"},
        {"input": "hello"},
        {"model": "", "input": "hello"},
        {"model": "m", "input": []},
        {"model": "m", "input": ["a", 1]},
        {"model": "m", "input": [-1, 2]},
        {"model": "m", "input": [[]]},
        {"model": "m", "input": "a", "encoding_format": "int8"},
        {"model": "m", "input": "a", "dimensions": 0},
        {"model": "m", "input": "a", "extra": True},
    ):
        with pytest.raises(fastjsonschema.JsonSchemaException):
            validate_embed_request(bad_req)

    validate_embed_response(
        {
            "object": "list",
            "data": [{"object": "embedding", "index": 0, "embedding": [0.5, -0.5]}],
            "model": "qwen3-embedding-0.6b",
            "usage": {"prompt_tokens": 3, "total_tokens": 3},
        }
    )
    validate_embed_response(
        {
            "object": "list",
            "data": [{"object": "embedding", "index": 0, "embedding": "AAAA"}],
            "model": "qwen3-embedding-0.6b",
            "usage": {"prompt_tokens": 3, "total_tokens": 3},
        }
    )
    with pytest.raises(fastjsonschema.JsonSchemaException):
        validate_embed_response(
            {
                "object": "list",
                "data": [],
                "model": "qwen3-embedding-0.6b",
                "usage": {"prompt_tokens": 0, "total_tokens": 0},
            }
        )
    with pytest.raises(fastjsonschema.JsonSchemaException):
        validate_embed_response(
            {
                "object": "embedding",
                "data": [{"object": "embedding", "index": 0, "embedding": [0.1]}],
                "model": "m",
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            }
        )
