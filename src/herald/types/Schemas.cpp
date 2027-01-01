// REQ-001-01, REQ-002-01, REQ-003-01, REQ-004-03, REQ-005-01, REQ-006-01, REQ-007-01.
#include "herald/types/Schemas.hpp"

#include "json/Parser.hpp"

#include <stdexcept>
#include <string_view>

namespace herald::types {

namespace {

    /// @brief Parses a static schema literal once and returns a cached `json::Value`.
    /// @param[in] source JSON Schema Draft-07 text literal matching `model/schemas/*.schema.json`.
    /// @param[in] label Schema name used in failure diagnostics.
    /// @return Parsed `json::Value`.
    /// @throws std::runtime_error if the embedded literal fails to parse (programmer error).
    [[nodiscard]] json::Value parseStaticSchema(std::string_view source, const char* label)
    {
        std::expected<json::Value, json::ParseError> parsed = json::parse(source);
        if (!parsed) {
            throw std::runtime_error(std::string("Failed to parse embedded schema: ") + label);
        }
        return std::move(*parsed);
    }

    /// @brief Embedded Draft-07 schema text for `POST /v1/chat/completions` requests (`REQ-001-01`).
    inline constexpr std::string_view chatCompletionRequestSchemaJson = R"({
            "type": "object",
            "additionalProperties": false,
            "required": ["model", "messages"],
            "properties": {
                "model": { "type": "string", "minLength": 1 },
                "messages": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "additionalProperties": false,
                        "required": ["role"],
                        "properties": {
                            "role": { "type": "string", "enum": ["system", "user", "assistant", "tool"] },
                            "content": {
                                "anyOf": [
                                    { "type": "string" },
                                    { "type": "null" }
                                ]
                            },
                            "reasoning_content": {
                                "anyOf": [
                                    { "type": "string" },
                                    { "type": "null" }
                                ]
                            },
                            "name": {
                                "anyOf": [
                                    { "type": "string" },
                                    { "type": "null" }
                                ]
                            },
                            "tool_call_id": {
                                "anyOf": [
                                    { "type": "string" },
                                    { "type": "null" }
                                ]
                            },
                            "tool_calls": {
                                "anyOf": [
                                    {
                                        "type": "array",
                                        "items": {
                                            "type": "object",
                                            "additionalProperties": false,
                                            "required": ["id", "type", "function"],
                                            "properties": {
                                                "id": { "type": "string", "minLength": 1 },
                                                "type": { "type": "string", "const": "function" },
                                                "function": {
                                                    "type": "object",
                                                    "additionalProperties": false,
                                                    "required": ["name", "arguments"],
                                                    "properties": {
                                                        "name": { "type": "string", "minLength": 1 },
                                                        "arguments": { "type": "string" }
                                                    }
                                                }
                                            }
                                        }
                                    },
                                    { "type": "null" }
                                ]
                            }
                        }
                    }
                },
                "stream": { "type": "boolean" },
                "max_tokens": {
                    "anyOf": [
                        { "type": "integer", "minimum": 1 },
                        { "type": "null" }
                    ]
                },
                "max_completion_tokens": {
                    "anyOf": [
                        { "type": "integer", "minimum": 1 },
                        { "type": "null" }
                    ]
                },
                "seed": {
                    "anyOf": [
                        { "type": "integer" },
                        { "type": "null" }
                    ]
                },
                "n": {
                    "anyOf": [
                        { "type": "integer", "minimum": 1, "maximum": 1 },
                        { "type": "null" }
                    ]
                },
                "user": {
                    "anyOf": [
                        { "type": "string" },
                        { "type": "null" }
                    ]
                },
                "stream_options": {
                    "anyOf": [
                        {
                            "type": "object",
                            "additionalProperties": false,
                            "properties": {
                                "include_usage": { "type": "boolean" }
                            }
                        },
                        { "type": "null" }
                    ]
                },
                "temperature": {
                    "anyOf": [
                        { "type": "number", "minimum": 0, "maximum": 2 },
                        { "type": "null" }
                    ]
                },
                "top_p": {
                    "anyOf": [
                        { "type": "number", "minimum": 0, "maximum": 1 },
                        { "type": "null" }
                    ]
                },
                "top_k": {
                    "anyOf": [
                        { "type": "integer", "minimum": 1 },
                        { "type": "null" }
                    ]
                },
                "presence_penalty": {
                    "anyOf": [
                        { "type": "number", "minimum": -2, "maximum": 2 },
                        { "type": "null" }
                    ]
                },
                "min_p": {
                    "anyOf": [
                        { "type": "number", "minimum": 0, "maximum": 1 },
                        { "type": "null" }
                    ]
                },
                "repetition_penalty": {
                    "anyOf": [
                        { "type": "number", "minimum": 0.01, "maximum": 10 },
                        { "type": "null" }
                    ]
                },
                "reasoning_effort": {
                    "anyOf": [
                        { "type": "string", "enum": ["off", "none", "minimal", "low", "medium", "high", "xhigh"] },
                        { "type": "null" }
                    ]
                },
                "enable_thinking": {
                    "anyOf": [
                        { "type": "boolean" },
                        { "type": "null" }
                    ]
                },
                "tools": {
                    "anyOf": [
                        {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "additionalProperties": false,
                                "required": ["type", "function"],
                                "properties": {
                                    "type": { "type": "string", "const": "function" },
                                    "function": {
                                        "type": "object",
                                        "additionalProperties": false,
                                        "required": ["name"],
                                        "properties": {
                                            "name": { "type": "string", "minLength": 1 },
                                            "description": {
                                                "anyOf": [
                                                    { "type": "string" },
                                                    { "type": "null" }
                                                ]
                                            },
                                            "parameters": {
                                                "anyOf": [
                                                    { "type": "object" },
                                                    { "type": "null" }
                                                ]
                                            },
                                            "strict": {
                                                "anyOf": [
                                                    { "type": "boolean" },
                                                    { "type": "null" }
                                                ]
                                            }
                                        }
                                    }
                                }
                            }
                        },
                        { "type": "null" }
                    ]
                },
                "tool_choice": {
                    "anyOf": [
                        { "type": "string", "enum": ["none", "auto", "required"] },
                        {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["type", "function"],
                            "properties": {
                                "type": { "type": "string", "const": "function" },
                                "function": {
                                    "type": "object",
                                    "additionalProperties": false,
                                    "required": ["name"],
                                    "properties": {
                                        "name": { "type": "string", "minLength": 1 }
                                    }
                                }
                            }
                        },
                        { "type": "null" }
                    ]
                },
                "response_format": {
                    "anyOf": [
                        {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["type"],
                            "properties": {
                                "type": { "type": "string", "const": "text" }
                            }
                        },
                        {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["type"],
                            "properties": {
                                "type": { "type": "string", "const": "json_object" }
                            }
                        },
                        {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["type", "json_schema"],
                            "properties": {
                                "type": { "type": "string", "const": "json_schema" },
                                "json_schema": {
                                    "type": "object",
                                    "additionalProperties": false,
                                    "required": ["name"],
                                    "if": { "required": ["strict"], "properties": { "strict": { "const": true } } },
                                    "then": { "required": ["schema"], "properties": { "schema": { "type": "object" } } },
                                    "properties": {
                                        "name": { "type": "string", "minLength": 1, "maxLength": 64, "pattern": "^[A-Za-z0-9_-]+$" },
                                        "description": {
                                            "anyOf": [
                                                { "type": "string" },
                                                { "type": "null" }
                                            ]
                                        },
                                        "schema": {
                                            "anyOf": [
                                                { "type": "object" },
                                                { "type": "null" }
                                            ]
                                        },
                                        "strict": {
                                            "anyOf": [
                                                { "type": "boolean" },
                                                { "type": "null" }
                                            ]
                                        }
                                    }
                                }
                            }
                        },
                        { "type": "null" }
                    ]
                },
                "stop": {
                    "anyOf": [
                        { "type": "string" },
                        {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": 4,
                            "items": { "type": "string" }
                        },
                        { "type": "null" }
                    ]
                }
            }
        })";

    /// @brief Embedded Draft-07 schema text for non-streaming `200` responses (`REQ-002-01`).
    inline constexpr std::string_view chatCompletionResponseSchemaJson = R"({
            "type": "object",
            "additionalProperties": false,
            "required": ["id", "object", "created", "model", "choices", "usage"],
            "properties": {
                "id": { "type": "string", "minLength": 1 },
                "object": { "type": "string", "const": "chat.completion" },
                "created": { "type": "integer", "minimum": 0 },
                "model": { "type": "string", "minLength": 1 },
                "choices": {
                    "type": "array",
                    "minItems": 0,
                    "items": {
                        "type": "object",
                        "additionalProperties": false,
                        "required": ["index", "message", "finish_reason"],
                        "properties": {
                            "index": { "type": "integer", "minimum": 0 },
                            "message": {
                                "type": "object",
                                "additionalProperties": false,
                                "required": ["role", "content"],
                                "properties": {
                                    "role": { "type": "string", "const": "assistant" },
                                    "content": {
                                        "anyOf": [
                                            { "type": "string" },
                                            { "type": "null" }
                                        ]
                                    },
                                    "reasoning_content": {
                                        "anyOf": [
                                            { "type": "string" },
                                            { "type": "null" }
                                        ]
                                    },
                                    "tool_calls": {
                                        "type": "array",
                                        "minItems": 1,
                                        "items": {
                                            "type": "object",
                                            "additionalProperties": false,
                                            "required": ["id", "type", "function"],
                                            "properties": {
                                                "id": { "type": "string", "minLength": 1 },
                                                "type": { "type": "string", "const": "function" },
                                                "function": {
                                                    "type": "object",
                                                    "additionalProperties": false,
                                                    "required": ["name", "arguments"],
                                                    "properties": {
                                                        "name": { "type": "string", "minLength": 1 },
                                                        "arguments": { "type": "string" }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            },
                            "finish_reason": {
                                "type": "string",
                                "enum": ["stop", "length", "content_filter", "tool_calls", "function_call"]
                            }
                        }
                    }
                },
                "usage": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["prompt_tokens", "completion_tokens", "total_tokens"],
                    "properties": {
                        "prompt_tokens": { "type": "integer", "minimum": 0 },
                        "completion_tokens": { "type": "integer", "minimum": 0 },
                        "total_tokens": { "type": "integer", "minimum": 0 },
                        "prompt_tokens_details": {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["cached_tokens"],
                            "properties": {
                                "cached_tokens": { "type": "integer", "minimum": 0 }
                            }
                        }
                    }
                }
            }
        })";

    /// @brief Embedded Draft-07 schema text for SSE streaming chunk payloads (`REQ-003-01`).
    inline constexpr std::string_view chatCompletionChunkSchemaJson = R"({
            "type": "object",
            "additionalProperties": false,
            "required": ["id", "object", "created", "model", "choices"],
            "properties": {
                "id": { "type": "string", "minLength": 1 },
                "object": { "type": "string", "const": "chat.completion.chunk" },
                "created": { "type": "integer", "minimum": 0 },
                "model": { "type": "string", "minLength": 1 },
                "choices": {
                    "type": "array",
                    "minItems": 0,
                    "items": {
                        "type": "object",
                        "additionalProperties": false,
                        "required": ["index", "delta", "finish_reason"],
                        "properties": {
                            "index": { "type": "integer", "minimum": 0 },
                            "delta": {
                                "type": "object",
                                "additionalProperties": false,
                                "properties": {
                                    "role": { "type": "string", "const": "assistant" },
                                    "content": { "type": "string" },
                                    "reasoning_content": { "type": "string" },
                                    "tool_calls": {
                                        "type": "array",
                                        "minItems": 1,
                                        "items": {
                                            "type": "object",
                                            "additionalProperties": false,
                                            "required": ["index", "function"],
                                            "properties": {
                                                "index": { "type": "integer", "minimum": 0 },
                                                "id": { "type": "string", "minLength": 1 },
                                                "type": { "type": "string", "const": "function" },
                                                "function": {
                                                    "type": "object",
                                                    "additionalProperties": false,
                                                    "properties": {
                                                        "name": { "type": "string", "minLength": 1 },
                                                        "arguments": { "type": "string" }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            },
                            "finish_reason": {
                                "anyOf": [
                                    {
                                        "type": "string",
                                        "enum": ["stop", "length", "content_filter", "tool_calls", "function_call"]
                                    },
                                    { "type": "null" }
                                ]
                            }
                        }
                    }
                },
                "usage": {
                    "anyOf": [
                        {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["prompt_tokens", "completion_tokens", "total_tokens"],
                            "properties": {
                                "prompt_tokens": { "type": "integer", "minimum": 0 },
                                "completion_tokens": { "type": "integer", "minimum": 0 },
                                "total_tokens": { "type": "integer", "minimum": 0 },
                                "prompt_tokens_details": {
                                    "type": "object",
                                    "additionalProperties": false,
                                    "required": ["cached_tokens"],
                                    "properties": {
                                        "cached_tokens": { "type": "integer", "minimum": 0 }
                                    }
                                }
                            }
                        },
                        { "type": "null" }
                    ]
                }
            }
        })";

    /// @brief Embedded Draft-07 schema text for `POST /v1/embeddings` requests (`REQ-025-01`).
    inline constexpr std::string_view embeddingRequestSchemaJson = R"({
            "type": "object",
            "additionalProperties": false,
            "required": ["model", "input"],
            "properties": {
                "model": { "type": "string", "minLength": 1 },
                "input": {
                    "anyOf": [
                        { "type": "string" },
                        {
                            "type": "array",
                            "minItems": 1,
                            "items": { "type": "string" }
                        },
                        {
                            "type": "array",
                            "minItems": 1,
                            "items": { "type": "integer", "minimum": 0 }
                        },
                        {
                            "type": "array",
                            "minItems": 1,
                            "items": {
                                "type": "array",
                                "minItems": 1,
                                "items": { "type": "integer", "minimum": 0 }
                            }
                        }
                    ]
                },
                "encoding_format": {
                    "anyOf": [
                        { "type": "string", "enum": ["float", "base64"] },
                        { "type": "null" }
                    ]
                },
                "dimensions": {
                    "anyOf": [
                        { "type": "integer", "minimum": 1 },
                        { "type": "null" }
                    ]
                },
                "user": {
                    "anyOf": [
                        { "type": "string" },
                        { "type": "null" }
                    ]
                }
            }
        })";

    /// @brief Embedded Draft-07 schema text for `POST /v1/embeddings` responses (`REQ-025-01`).
    inline constexpr std::string_view embeddingResponseSchemaJson = R"({
            "type": "object",
            "additionalProperties": false,
            "required": ["object", "data", "model", "usage"],
            "properties": {
                "object": { "type": "string", "const": "list" },
                "data": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "additionalProperties": false,
                        "required": ["object", "index", "embedding"],
                        "properties": {
                            "object": { "type": "string", "const": "embedding" },
                            "index": { "type": "integer", "minimum": 0 },
                            "embedding": {
                                "anyOf": [
                                    {
                                        "type": "array",
                                        "minItems": 1,
                                        "items": { "type": "number" }
                                    },
                                    { "type": "string", "minLength": 1 }
                                ]
                            }
                        }
                    }
                },
                "model": { "type": "string", "minLength": 1 },
                "usage": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["prompt_tokens", "total_tokens"],
                    "properties": {
                        "prompt_tokens": { "type": "integer", "minimum": 0 },
                        "total_tokens": { "type": "integer", "minimum": 0 }
                    }
                }
            }
        })";

} // namespace

/// @satisfies REQ-004-02
const json::Value& chatCompletionRequestSchema()
{
    static const json::Value schema = parseStaticSchema(
        chatCompletionRequestSchemaJson,
        "chat_completion_request.schema.json");
    return schema;
}

/// @satisfies REQ-002-01
const json::Value& chatCompletionResponseSchema()
{
    static const json::Value schema = parseStaticSchema(
        chatCompletionResponseSchemaJson,
        "chat_completion_response.schema.json");
    return schema;
}

/// @satisfies REQ-003-01
const json::Value& chatCompletionChunkSchema()
{
    static const json::Value schema = parseStaticSchema(
        chatCompletionChunkSchemaJson,
        "chat_completion_chunk.schema.json");
    return schema;
}

/// @satisfies REQ-004-03
const json::Value& apiErrorSchema()
{
    static const json::Value schema = parseStaticSchema(
        R"({
            "type": "object",
            "additionalProperties": false,
            "required": ["error"],
            "properties": {
                "error": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["message", "type"],
                    "properties": {
                        "message": { "type": "string", "minLength": 1 },
                        "type": { "type": "string", "minLength": 1 },
                        "code": {
                            "anyOf": [
                                { "type": "string" },
                                { "type": "null" }
                            ]
                        },
                        "param": {
                            "anyOf": [
                                { "type": "string" },
                                { "type": "null" }
                            ]
                        }
                    }
                }
            }
        })",
        "api_error.schema.json");
    return schema;
}

/// @satisfies REQ-012-03
const json::Value& modelsListResponseSchema()
{
    static const json::Value schema = parseStaticSchema(
        R"({
            "type": "object",
            "additionalProperties": false,
            "required": ["object", "data"],
            "properties": {
                "object": { "type": "string", "const": "list" },
                "data": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "additionalProperties": false,
                        "required": ["id", "object", "created", "owned_by"],
                        "properties": {
                            "id": { "type": "string", "minLength": 1 },
                            "object": { "type": "string", "const": "model" },
                            "created": { "type": "integer", "minimum": 0 },
                            "owned_by": { "type": "string", "minLength": 1 }
                        }
                    }
                }
            }
        })",
        "models_list_response.schema.json");
    return schema;
}

/// @satisfies REQ-012-03
const json::Value& healthResponseSchema()
{
    static const json::Value schema = parseStaticSchema(
        R"({
            "type": "object",
            "additionalProperties": false,
            "required": ["status"],
            "properties": {
                "status": { "type": "string", "const": "ok" }
            }
        })",
        "health_response.schema.json");
    return schema;
}

/// @satisfies REQ-025-01
const json::Value& embeddingRequestSchema()
{
    static const json::Value schema = parseStaticSchema(
        embeddingRequestSchemaJson,
        "embedding_request.schema.json");
    return schema;
}

/// @satisfies REQ-025-01
const json::Value& embeddingResponseSchema()
{
    static const json::Value schema = parseStaticSchema(
        embeddingResponseSchemaJson,
        "embedding_response.schema.json");
    return schema;
}

} // namespace herald::types
