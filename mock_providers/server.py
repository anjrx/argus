"""Mock paid x402 API providers and OpenAI-style LLM endpoint for argus.

Runs on port 8001 and exposes:
  1. Three competing HTTP 402 (x402) endpoints:
     - /provider-a: $0.05/call, ~120ms latency, occasional 429 & 500 errors
     - /provider-b: $0.02/call, ~180ms latency, stable
     - /provider-c: $0.03/call,  ~50ms latency, fast & stable
     Each returns 402 Payment Required with a JSON `PAYMENT-REQUIRED` header when
     called without `PAYMENT-SIGNATURE`, and 200 OK with simulated latency when signed.

  2. One OpenAI-style Chat Completions mock:
     - POST /llm/v1/chat/completions: returns standard OpenAI `choices` + token `usage`
       (`prompt_tokens`, `completion_tokens`, `total_tokens`) priced per 1K tokens.
     - GET /llm/v1/models: lists available mock models and their per-1K-token rates.
"""

from __future__ import annotations

import asyncio
import json
import math
import random
import time
import uuid
from typing import Any

from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from config import (
    DEFAULT_LLM_MODEL,
    LLM_MODEL_PRICING,
    MOCK_PROVIDERS,
    ProviderSpec,
    calculate_llm_cost_usd,
    get_llm_pricing,
    settings,
)

# Backwards-compatible aliases
ProviderConfig = ProviderSpec
PROVIDERS: dict[str, ProviderSpec] = dict(MOCK_PROVIDERS)
LATENCY_JITTER: float = settings.mock_latency_jitter

app = FastAPI(
    title="argus Mock Providers",
    version="0.2.0",
    description=(
        "Simulated paid HTTP 402 (x402) API providers and an OpenAI-style "
        "/llm/v1/chat/completions mock for local zero-cost testing."
    ),
)


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: str = "user"
    content: str | list[Any] | None = ""


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = Field(default=DEFAULT_LLM_MODEL)
    messages: list[ChatMessage] = Field(default_factory=list)
    max_tokens: int | None = Field(default=None, ge=1)
    temperature: float | None = Field(default=0.7)
    stream: bool = Field(default=False)
    stream_options: dict[str, Any] | None = Field(default=None)


async def _extract_payload(request: Request) -> dict[str, Any]:
    """Read JSON body if present, otherwise fall back to query parameters."""
    if request.method in ("POST", "PUT", "PATCH"):
        raw = await request.body()
        if raw:
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    return parsed
                return {"payload": parsed}
            except json.JSONDecodeError:
                return {"raw": raw.decode("utf-8", errors="replace")}
    if request.query_params:
        return dict(request.query_params)
    return {}


def _simulated_latency_seconds(base_ms: float) -> float:
    if base_ms <= 0:
        return 0.0
    jitter = max(0.0, LATENCY_JITTER)
    factor = random.uniform(1.0 - jitter, 1.0 + jitter) if jitter > 0 else 1.0
    return max(0.0, (base_ms * factor) / 1000.0)


def _parse_forced_status(force_status: str | None) -> int | None:
    if force_status is None:
        return None
    try:
        return int(force_status)
    except ValueError:
        return None


def _message_text(content: str | list[Any] | None) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for item in content:
        if isinstance(item, dict) and "text" in item:
            parts.append(str(item["text"]))
        else:
            parts.append(str(item))
    return " ".join(parts)


def _estimate_tokens(text: str) -> int:
    """Rough ~4 chars/token heuristic for deterministic local simulation."""
    cleaned = text.strip()
    if not cleaned:
        return 1
    return max(1, math.ceil(len(cleaned) / 4))


async def _handle_provider_request(
    provider: ProviderSpec,
    request: Request,
    payment_signature: str | None,
    force_status: str | None,
) -> JSONResponse:
    # 1. Require payment signature (HTTP 402 x402 flow)
    if not payment_signature or not payment_signature.strip():
        quote = provider.payment_required_payload()
        return JSONResponse(
            status_code=402,
            content={
                "error": "payment_required",
                "message": (
                    f"{provider.name} requires ${provider.price_usd:.2f} USDC payment. "
                    "Retry with a valid PAYMENT-SIGNATURE header."
                ),
                "payment_required": quote,
            },
            headers={
                "PAYMENT-REQUIRED": json.dumps(quote, separators=(",", ":")),
                "X-Provider-ID": provider.id,
            },
        )

    # 2. Simulate upstream processing latency
    start_ns = time.perf_counter_ns()
    sleep_s = _simulated_latency_seconds(provider.latency_ms)
    if sleep_s > 0:
        await asyncio.sleep(sleep_s)

    # 3. Support deterministic status override for testing, or probabilistic failure injection
    forced_code = _parse_forced_status(force_status)
    roll = random.random()

    if forced_code == 429 or (forced_code is None and roll < provider.rate_limit_prob):
        return JSONResponse(
            status_code=429,
            content={
                "error": "rate_limited",
                "provider": provider.id,
                "message": f"{provider.name} rate limit exceeded. Please retry or fail over.",
            },
            headers={
                "Retry-After": "1",
                "X-Provider-ID": provider.id,
            },
        )

    if forced_code == 500 or (
        forced_code is None
        and roll < (provider.rate_limit_prob + provider.server_error_prob)
    ):
        return JSONResponse(
            status_code=500,
            content={
                "error": "upstream_error",
                "provider": provider.id,
                "message": f"{provider.name} encountered a transient internal error.",
            },
            headers={"X-Provider-ID": provider.id},
        )

    # 4. Return simulated paid API response
    payload = await _extract_payload(request)
    elapsed_ms = round((time.perf_counter_ns() - start_ns) / 1_000_000, 2)
    query_text = payload.get("query") or payload.get("q") or "default"

    return JSONResponse(
        status_code=200,
        content={
            "status": "ok",
            "provider": provider.id,
            "provider_name": provider.name,
            "price_usd": provider.price_usd,
            "currency": "USDC",
            "simulated_latency_ms": elapsed_ms,
            "payment_signature_received": True,
            "data": {
                "query": query_text,
                "results": [
                    {
                        "title": f"{provider.name} result for '{query_text}'",
                        "score": 0.98,
                        "source": provider.id,
                    }
                ],
                "echo": payload,
            },
        },
        headers={
            "X-Provider-ID": provider.id,
            "X-Charged-USD": f"{provider.price_usd:.4f}",
            "PAYMENT-RESPONSE": json.dumps(
                {
                    "settled": True,
                    "provider": provider.id,
                    "amount_usd": provider.price_usd,
                    "asset": "USDC",
                },
                separators=(",", ":"),
            ),
        },
    )


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "providers": list(PROVIDERS.keys()),
        "llm_endpoint": "/llm/v1/chat/completions",
        "llm_models": list(LLM_MODEL_PRICING.keys()),
    }


@app.get("/providers")
async def list_providers() -> dict[str, Any]:
    return {
        "providers": [
            {
                "id": p.id,
                "name": p.name,
                "path": p.path,
                "price_usd": p.price_usd,
                "latency_ms": p.latency_ms,
                "rate_limit_prob": p.rate_limit_prob,
                "server_error_prob": p.server_error_prob,
                "description": p.description,
            }
            for p in PROVIDERS.values()
        ],
        "llm": {
            "endpoint": "/llm/v1/chat/completions",
            "pricing_unit": "usd_per_1k_tokens",
            "models": [
                {
                    "model": m.model,
                    "prompt_per_1k_usd": m.prompt_per_1k_usd,
                    "completion_per_1k_usd": m.completion_per_1k_usd,
                    "latency_ms": m.latency_ms,
                    "description": m.description,
                }
                for m in LLM_MODEL_PRICING.values()
            ],
        },
    }


@app.api_route("/provider-a", methods=["GET", "POST"])
async def provider_a(
    request: Request,
    payment_signature: str | None = Header(default=None, alias="PAYMENT-SIGNATURE"),
    force_status: str | None = Header(default=None, alias="X-Mock-Force-Status"),
) -> JSONResponse:
    return await _handle_provider_request(
        PROVIDERS["provider-a"], request, payment_signature, force_status
    )


@app.api_route("/provider-b", methods=["GET", "POST"])
async def provider_b(
    request: Request,
    payment_signature: str | None = Header(default=None, alias="PAYMENT-SIGNATURE"),
    force_status: str | None = Header(default=None, alias="X-Mock-Force-Status"),
) -> JSONResponse:
    return await _handle_provider_request(
        PROVIDERS["provider-b"], request, payment_signature, force_status
    )


@app.api_route("/provider-c", methods=["GET", "POST"])
async def provider_c(
    request: Request,
    payment_signature: str | None = Header(default=None, alias="PAYMENT-SIGNATURE"),
    force_status: str | None = Header(default=None, alias="X-Mock-Force-Status"),
) -> JSONResponse:
    return await _handle_provider_request(
        PROVIDERS["provider-c"], request, payment_signature, force_status
    )


@app.get("/llm/v1/models")
@app.get("/v1/models")
async def list_llm_models() -> dict[str, Any]:
    created = int(time.time())
    return {
        "object": "list",
        "data": [
            {
                "id": m.model,
                "object": "model",
                "created": created,
                "owned_by": "argus-mock",
                "pricing_per_1k_tokens": {
                    "prompt_usd": m.prompt_per_1k_usd,
                    "completion_usd": m.completion_per_1k_usd,
                },
            }
            for m in LLM_MODEL_PRICING.values()
        ],
    }


@app.post("/llm/v1/chat/completions")
@app.post("/v1/chat/completions")
async def llm_chat_completions(
    body: ChatCompletionRequest,
    force_status: str | None = Header(default=None, alias="X-Mock-Force-Status"),
) -> Response:
    pricing = get_llm_pricing(body.model)

    # 1. Simulate model latency (for streaming, spread across chunks instead of blocking first byte)
    sleep_s = _simulated_latency_seconds(pricing.latency_ms)
    if not body.stream and sleep_s > 0:
        await asyncio.sleep(sleep_s)

    # 2. Optional deterministic or probabilistic error injection
    forced_code = _parse_forced_status(force_status)
    roll = random.random()

    if forced_code == 429 or (
        forced_code is None and roll < settings.llm_mock_429_prob
    ):
        return JSONResponse(
            status_code=429,
            content={
                "error": {
                    "message": f"Rate limit exceeded for model '{body.model}'.",
                    "type": "rate_limit_error",
                    "code": "rate_limit_exceeded",
                }
            },
            headers={"Retry-After": "1", "X-Provider-ID": "llm-mock"},
        )

    if forced_code == 500 or (
        forced_code is None
        and roll < (settings.llm_mock_429_prob + settings.llm_mock_500_prob)
    ):
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "message": f"Mock LLM server error for model '{body.model}'.",
                    "type": "server_error",
                    "code": "internal_error",
                }
            },
            headers={"X-Provider-ID": "llm-mock"},
        )

    # 3. Compute prompt tokens and build deterministic mock completion
    last_user_prompt = ""
    prompt_tokens = 3  # OpenAI chat framing overhead
    for msg in body.messages:
        text = _message_text(msg.content)
        prompt_tokens += 4 + _estimate_tokens(text)
        if msg.role == "user" and text:
            last_user_prompt = text

    snippet = last_user_prompt[:120] if last_user_prompt else "empty prompt"
    reply_text = (
        f"[Mock {body.model}] Completed request for: {snippet}. "
        "Verified simulated response with per-1K-token usage accounting."
    )

    raw_completion_tokens = _estimate_tokens(reply_text)
    if body.max_tokens is not None and raw_completion_tokens > body.max_tokens:
        completion_tokens = body.max_tokens
        reply_text = reply_text[: max(4, body.max_tokens * 4)]
        finish_reason = "length"
    else:
        completion_tokens = raw_completion_tokens
        finish_reason = "stop"

    total_tokens = prompt_tokens + completion_tokens
    cost_usd = calculate_llm_cost_usd(body.model, prompt_tokens, completion_tokens)
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created_ts = int(time.time())

    if body.stream:
        include_usage = bool(
            isinstance(body.stream_options, dict)
            and body.stream_options.get("include_usage")
        )
        words = reply_text.split(" ")
        chunk_size = max(1, math.ceil(len(words) / 5))
        text_chunks = [
            (" " if i > 0 else "") + " ".join(words[i : i + chunk_size])
            for i in range(0, len(words), chunk_size)
        ]
        per_chunk_sleep = (sleep_s / max(1, len(text_chunks))) if sleep_s > 0 else 0.0

        async def _sse_generator():
            for idx, piece in enumerate(text_chunks):
                if idx > 0 and per_chunk_sleep > 0:
                    await asyncio.sleep(per_chunk_sleep)
                delta: dict[str, Any] = {"content": piece}
                if idx == 0:
                    delta["role"] = "assistant"
                evt = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": body.model,
                    "choices": [
                        {"index": 0, "delta": delta, "finish_reason": None}
                    ],
                }
                yield f"data: {json.dumps(evt, separators=(',', ':'))}\n\n".encode("utf-8")

            finish_evt = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created_ts,
                "model": body.model,
                "choices": [
                    {"index": 0, "delta": {}, "finish_reason": finish_reason}
                ],
            }
            yield f"data: {json.dumps(finish_evt, separators=(',', ':'))}\n\n".encode("utf-8")

            if include_usage:
                usage_evt = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": body.model,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": total_tokens,
                    },
                }
                yield f"data: {json.dumps(usage_evt, separators=(',', ':'))}\n\n".encode("utf-8")

            yield b"data: [DONE]\n\n"

        return StreamingResponse(
            _sse_generator(),
            status_code=200,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Provider-ID": "llm-mock",
                "X-Model": body.model,
            },
        )

    response_body = {
        "id": completion_id,
        "object": "chat.completion",
        "created": created_ts,
        "model": body.model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": reply_text,
                },
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        },
    }

    return JSONResponse(
        status_code=200,
        content=response_body,
        headers={
            "X-Provider-ID": "llm-mock",
            "X-Model": body.model,
            "X-Charged-USD": f"{cost_usd:.6f}",
            "X-Prompt-Price-Per-1K": f"{pricing.prompt_per_1k_usd:.6f}",
            "X-Completion-Price-Per-1K": f"{pricing.completion_per_1k_usd:.6f}",
        },
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "mock_providers.server:app",
        host=settings.mock_providers_host,
        port=settings.mock_providers_port,
        reload=False,
    )
