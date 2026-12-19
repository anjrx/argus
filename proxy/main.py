"""argus FastAPI Reverse Proxy.

Sits between AI agents and paid HTTP 402 (x402) endpoints or OpenAI-style LLM
APIs via a 1-line `base_url` swap (default http://127.0.0.1:8000):

  - Spend Firewall & Loop Circuit-Breaker (`proxy/firewall.py`):
    Enforces per-call, per-task, per-agent, and velocity caps (including
    worst-case `max_tokens` pre-checks for LLM calls), hash-based loop blocking
    with `ALLOW_REPEAT_PATHS`, and `SHADOW_MODE` observe-only execution.
  - Smart Execution Router (`proxy/router.py`):
    Online EWMA cost + latency + failure scorer across competing x402 providers
    (`/smart`, `/search`, or any provider with `X-Argus-Route: smart`) with
    5% exploration and automatic failover on `429`/`5xx`.
  - Telemetry Engine (`proxy/telemetry.py`):
    Nanosecond-precision `p50`/`p95`/`p99` proxy overhead and exact verified
    savings (`(naive_cost - routed_cost) + loop_savings + cap_savings`).
  - Async JSONL Call Logger (`proxy/calllog.py`):
    Zero-hot-path-I/O audit sequence log (`logs/calls.jsonl`) written on every
    call in both active and shadow modes.
"""

from __future__ import annotations

import json
import math
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel

from config import (
    MOCK_PROVIDERS,
    Settings,
    calculate_llm_cost_usd,
    settings,
)
from proxy.calllog import AsyncCallLogger
from proxy.firewall import (
    FirewallDecision,
    SpendFirewall,
    estimate_llm_worst_case,
    normalize_path,
)
from proxy.router import ProviderStats, SmartRouter
from proxy.telemetry import CallTimer, TelemetryEngine

_HOP_BY_HOP_REQUEST_HEADERS = frozenset(
    {
        "host",
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "content-length",
    }
)

_STRIP_RESPONSE_HEADERS = _HOP_BY_HOP_REQUEST_HEADERS | frozenset(
    {"date", "server", "content-encoding"}
)

_SMART_ROUTE_PATHS = frozenset(
    {"/smart", "/search", "/v1/search", "/route", "/api/search", "/api/data"}
)


class ShadowModeUpdate(BaseModel):
    shadow_mode: bool


def _filter_request_headers(request: Request) -> dict[str, str]:
    return {
        k: v
        for k, v in request.headers.items()
        if k.lower() not in _HOP_BY_HOP_REQUEST_HEADERS
    }


def _filter_response_headers(headers: httpx.Headers) -> dict[str, str]:
    return {
        k: v
        for k, v in headers.items()
        if k.lower() not in _STRIP_RESPONSE_HEADERS
    }


def _parse_402_quote_usd(resp: httpx.Response) -> tuple[float, dict[str, Any]]:
    """Extract USD price from `PAYMENT-REQUIRED` header or 402 JSON body."""
    header_val = resp.headers.get("PAYMENT-REQUIRED")
    if header_val:
        try:
            parsed = json.loads(header_val)
            if isinstance(parsed, dict) and "amount_usd" in parsed:
                return float(parsed["amount_usd"]), parsed
        except (json.JSONDecodeError, TypeError, ValueError):
            pass

    try:
        body = resp.json()
        if isinstance(body, dict):
            pr = body.get("payment_required")
            if isinstance(pr, dict) and "amount_usd" in pr:
                return float(pr["amount_usd"]), pr
            if "amount_usd" in body:
                return float(body["amount_usd"]), body
    except Exception:
        pass

    return 0.0, {}


def _block_json_response(
    decision: FirewallDecision,
    *,
    overhead_ms: float,
    shadow_mode: bool,
    log_seq: int,
) -> JSONResponse:
    headers = {
        "X-Argus-Decision": "block",
        "X-Argus-Shadow-Mode": str(shadow_mode).lower(),
        "X-Argus-Block-Reason": decision.reason or "BLOCKED",
        "X-Argus-Overhead-Ms": f"{overhead_ms:.3f}",
        "X-Argus-Estimated-Cost-USD": f"{decision.estimated_cost_usd:.6f}",
        "X-Argus-Actual-Cost-USD": "0.000000",
        "X-Argus-Savings-USD": f"{decision.estimated_cost_usd:.6f}",
        "X-Argus-Log-Seq": str(log_seq),
    }
    if decision.status_code == 429:
        headers["Retry-After"] = "60"

    return JSONResponse(
        status_code=decision.status_code,
        content={
            "error": decision.reason or "ARGUS_BLOCKED",
            "message": decision.detail,
            "estimated_cost_usd": round(decision.estimated_cost_usd, 6),
            "cap_usd": decision.cap_usd,
            "shadow_mode": shadow_mode,
        },
        headers=headers,
    )


def create_app(
    *,
    firewall: SpendFirewall | None = None,
    router: SmartRouter | None = None,
    telemetry: TelemetryEngine | None = None,
    call_logger: AsyncCallLogger | None = None,
    http_client: httpx.AsyncClient | None = None,
    upstream_base_url: str | None = None,
    cfg: Settings | None = None,
) -> FastAPI:
    """Create a configured argus FastAPI proxy instance."""
    c = cfg or settings
    fw = firewall or SpendFirewall(cfg=c)
    rtr = router or SmartRouter(cfg=c)
    tel = telemetry or TelemetryEngine()
    logger = call_logger or AsyncCallLogger(log_path=c.call_log_path)
    upstream_url = (upstream_base_url or c.upstream_base_url).rstrip("/")

    # Seed known prices from configured mock providers; updated live on 402 quotes
    known_path_prices: dict[str, float] = {
        normalize_path(p.path): p.price_usd for p in MOCK_PROVIDERS.values()
    }

    state: dict[str, Any] = {
        "client": http_client,
        "owns_client": http_client is None,
    }

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        logger.start()
        if state["client"] is None:
            state["client"] = httpx.AsyncClient(
                base_url=upstream_url,
                timeout=httpx.Timeout(30.0, connect=5.0),
                limits=httpx.Limits(max_connections=200, max_keepalive_connections=50),
            )
            state["owns_client"] = True
        try:
            yield
        finally:
            if state["owns_client"] and state["client"] is not None:
                await state["client"].aclose()
                state["client"] = None
            await logger.aclose()

    proxy_app = FastAPI(
        title="argus Spend Firewall & Smart Router Proxy",
        version="0.2.0",
        description=(
            "Sub-15ms pre-signing spend firewall, loop circuit-breaker, and "
            "online EWMA smart execution router for AI agents calling paid "
            "HTTP 402 (x402) and OpenAI-style LLM APIs."
        ),
        lifespan=lifespan,
    )

    proxy_app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    dashboard_html_path = (
        Path(__file__).resolve().parent.parent / "dashboard" / "index.html"
    )

    # Expose internals on app.state for tests and dashboards
    proxy_app.state.firewall = fw
    proxy_app.state.router = rtr
    proxy_app.state.telemetry = tel
    proxy_app.state.call_logger = logger
    proxy_app.state.settings = c

    def _get_client() -> httpx.AsyncClient:
        if state["client"] is None:
            state["client"] = httpx.AsyncClient(
                base_url=upstream_url,
                timeout=httpx.Timeout(30.0, connect=5.0),
                limits=httpx.Limits(max_connections=200, max_keepalive_connections=50),
            )
            state["owns_client"] = True
        return state["client"]

    @proxy_app.get("/", include_in_schema=False)
    @proxy_app.get("/dashboard", include_in_schema=False)
    async def serve_dashboard() -> Response:
        if dashboard_html_path.exists():
            return FileResponse(dashboard_html_path, media_type="text/html")
        return JSONResponse(
            status_code=404,
            content={"error": "Dashboard not found", "path": str(dashboard_html_path)},
        )

    @proxy_app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "argus-proxy",
            "run_id": logger.run_id,
            "shadow_mode": fw.shadow_mode,
            "fail_open": c.fail_open,
            "upstream_base_url": upstream_url,
            "llm_upstream_base_url": c.llm_upstream_base_url or upstream_url,
            "call_log_path": str(logger.log_path),
            "allow_repeat_paths": fw.allow_repeat_paths,
            "smart_route_paths": sorted(_SMART_ROUTE_PATHS),
            "best_provider": rtr.get_stats()["best_provider"],
        }

    @proxy_app.get("/router")
    async def router_status() -> dict[str, Any]:
        return rtr.get_stats()

    @proxy_app.get("/metrics")
    async def metrics() -> dict[str, Any]:
        return tel.snapshot(
            shadow_mode=fw.shadow_mode,
            firewall_summary=fw.get_summary(),
            router_stats=rtr.get_stats(),
            call_log_stats={
                "run_id": logger.run_id,
                "path": str(logger.log_path),
                "written_count": logger.written_count,
                "dropped_count": logger.dropped_count,
            },
        )

    @proxy_app.post("/admin/shadow-mode")
    async def set_shadow_mode(payload: ShadowModeUpdate) -> dict[str, Any]:
        fw.shadow_mode = payload.shadow_mode
        return {"shadow_mode": fw.shadow_mode}

    @proxy_app.post("/admin/reset")
    async def reset_state() -> dict[str, Any]:
        fw.reset()
        rtr.reset()
        tel.reset()
        return {"status": "reset", "shadow_mode": fw.shadow_mode}

    @proxy_app.post("/llm/v1/chat/completions")
    @proxy_app.post("/v1/chat/completions")
    async def proxy_llm_chat_completions(request: Request) -> Response:
        timer = CallTimer.start()
        agent_id = request.headers.get("X-Agent-ID", "default-agent")
        task_id = request.headers.get("X-Task-ID", "default-task")
        path = request.url.path
        raw_body = await request.body()

        try:
            body_dict = json.loads(raw_body) if raw_body else {}
            if not isinstance(body_dict, dict):
                body_dict = {}
        except json.JSONDecodeError:
            body_dict = {}

        # Worst-case `max_tokens` pre-check before forwarding
        model, est_prompt_tokens, max_tokens, worst_case_cost = estimate_llm_worst_case(
            body_dict, default_max_tokens=c.default_llm_max_tokens
        )

        # 1 & 2. Loop breaker + budget caps (with fail-open protection)
        fail_open_bypass = False
        loop_dec = FirewallDecision(allowed=True)
        budget_dec = FirewallDecision(allowed=True)
        try:
            loop_dec = fw.check_loop(
                agent_id=agent_id,
                path=path,
                raw_body=raw_body,
                estimated_cost_usd=worst_case_cost,
            )
            if loop_dec.blocked:
                overhead_ms, upstream_ms, total_ms = timer.elapsed_ms()
                tel.record_call(
                    decision="block",
                    block_reason=loop_dec.reason,
                    saved_on_block_usd=worst_case_cost,
                    overhead_ms=overhead_ms,
                    upstream_ms=upstream_ms,
                    total_ms=total_ms,
                )
                seq = logger.log(
                    {
                        "agent_id": agent_id,
                        "task_id": task_id,
                        "method": "POST",
                        "path": path,
                        "call_type": "llm",
                        "provider": model,
                        "payload_hash": loop_dec.call_hash,
                        "shadow_mode": fw.shadow_mode,
                        "decision": "block",
                        "block_reason": loop_dec.reason,
                        "estimated_cost_usd": round(worst_case_cost, 6),
                        "actual_cost_usd": 0.0,
                        "saved_usd": round(worst_case_cost, 6),
                        "max_tokens": max_tokens,
                        "est_prompt_tokens": est_prompt_tokens,
                        "status_code": loop_dec.status_code,
                        "upstream_status": None,
                        "proxy_overhead_ms": overhead_ms,
                        "upstream_latency_ms": upstream_ms,
                        "total_latency_ms": total_ms,
                    }
                )
                return _block_json_response(
                    loop_dec,
                    overhead_ms=overhead_ms,
                    shadow_mode=fw.shadow_mode,
                    log_seq=seq,
                )

            budget_dec = fw.check_and_reserve_budget(
                agent_id=agent_id,
                task_id=task_id,
                estimated_cost_usd=worst_case_cost,
                call_hash=loop_dec.call_hash,
            )
            if budget_dec.blocked:
                overhead_ms, upstream_ms, total_ms = timer.elapsed_ms()
                tel.record_call(
                    decision="block",
                    block_reason=budget_dec.reason,
                    saved_on_block_usd=worst_case_cost,
                    overhead_ms=overhead_ms,
                    upstream_ms=upstream_ms,
                    total_ms=total_ms,
                )
                seq = logger.log(
                    {
                        "agent_id": agent_id,
                        "task_id": task_id,
                        "method": "POST",
                        "path": path,
                        "call_type": "llm",
                        "provider": model,
                        "payload_hash": loop_dec.call_hash,
                        "shadow_mode": fw.shadow_mode,
                        "decision": "block",
                        "block_reason": budget_dec.reason,
                        "estimated_cost_usd": round(worst_case_cost, 6),
                        "actual_cost_usd": 0.0,
                        "saved_usd": round(worst_case_cost, 6),
                        "max_tokens": max_tokens,
                        "est_prompt_tokens": est_prompt_tokens,
                        "status_code": budget_dec.status_code,
                        "upstream_status": None,
                        "proxy_overhead_ms": overhead_ms,
                        "upstream_latency_ms": upstream_ms,
                        "total_latency_ms": total_ms,
                    }
                )
                return _block_json_response(
                    budget_dec,
                    overhead_ms=overhead_ms,
                    shadow_mode=fw.shadow_mode,
                    log_seq=seq,
                )
        except Exception as exc:
            if not c.fail_open:
                return JSONResponse(
                    status_code=503,
                    content={"error": "ARGUS_INTERNAL_ERROR", "message": str(exc)},
                )
            fail_open_bypass = True

        shadow_reasons = [
            d.reason
            for d in (loop_dec, budget_dec)
            if d.shadow_would_block and d.reason
        ]
        decision_label = "shadow_would_block" if shadow_reasons else "allow"
        primary_reason = shadow_reasons[0] if shadow_reasons else None

        # 3. Forward unmodified request to upstream LLM endpoint
        client = _get_client()
        fwd_headers = _filter_request_headers(request)
        target_url = (
            f"{c.llm_upstream_base_url.rstrip('/')}{path}"
            if c.llm_upstream_base_url
            else path
        )
        is_stream = bool(body_dict.get("stream") is True)

        if is_stream:
            t_up = time.perf_counter_ns()
            try:
                upstream_req = client.build_request(
                    "POST",
                    target_url,
                    content=raw_body,
                    headers=fwd_headers,
                    params=request.query_params,
                )
                upstream_resp = await client.send(upstream_req, stream=True)
            except httpx.HTTPError as exc:
                timer.add_upstream_ns(time.perf_counter_ns() - t_up)
                fw.release(budget_dec.reservation_id)
                overhead_ms, upstream_ms, total_ms = timer.elapsed_ms()
                tel.record_call(
                    decision=decision_label,
                    block_reason=primary_reason,
                    overhead_ms=overhead_ms,
                    upstream_ms=upstream_ms,
                    total_ms=total_ms,
                    upstream_error=True,
                )
                logger.log(
                    {
                        "agent_id": agent_id,
                        "task_id": task_id,
                        "method": "POST",
                        "path": path,
                        "call_type": "llm",
                        "stream": True,
                        "provider": model,
                        "payload_hash": loop_dec.call_hash,
                        "shadow_mode": fw.shadow_mode,
                        "fail_open_bypass": fail_open_bypass,
                        "decision": decision_label,
                        "block_reason": primary_reason,
                        "estimated_cost_usd": round(worst_case_cost, 6),
                        "actual_cost_usd": 0.0,
                        "saved_usd": 0.0,
                        "usage_estimated": False,
                        "status_code": 502,
                        "upstream_status": None,
                        "error": str(exc),
                        "proxy_overhead_ms": overhead_ms,
                        "upstream_latency_ms": upstream_ms,
                        "total_latency_ms": total_ms,
                    }
                )
                return JSONResponse(
                    status_code=502,
                    content={"error": "UPSTREAM_UNAVAILABLE", "message": str(exc)},
                )
            timer.add_upstream_ns(time.perf_counter_ns() - t_up)
            pre_stream_overhead_ms, _, _ = timer.elapsed_ms()

            out_headers = _filter_response_headers(upstream_resp.headers)
            out_headers.update(
                {
                    "X-Argus-Decision": decision_label,
                    "X-Argus-Shadow-Mode": str(fw.shadow_mode).lower(),
                    "X-Argus-Overhead-Ms": f"{pre_stream_overhead_ms:.3f}",
                    "X-Argus-Estimated-Cost-USD": f"{worst_case_cost:.6f}",
                }
            )
            if fail_open_bypass:
                out_headers["X-Argus-Fail-Open"] = "true"
            if primary_reason:
                out_headers["X-Argus-Block-Reason"] = primary_reason

            async def _passthrough_sse():
                line_buf = ""
                parsed_usage: dict[str, int] | None = None
                resp_model = model
                streamed_chars = 0
                stream_error = False

                try:
                    aiter = upstream_resp.aiter_bytes()
                    while True:
                        t_chunk = time.perf_counter_ns()
                        try:
                            chunk = await aiter.__anext__()
                        except StopAsyncIteration:
                            timer.add_upstream_ns(time.perf_counter_ns() - t_chunk)
                            break
                        timer.add_upstream_ns(time.perf_counter_ns() - t_chunk)

                        # Yield raw bytes immediately with zero buffering or alteration
                        yield chunk

                        # Inspect SSE lines non-destructively for usage/token estimation
                        try:
                            text = chunk.decode("utf-8", errors="ignore")
                            line_buf += text
                            while "\n" in line_buf:
                                raw_line, line_buf = line_buf.split("\n", 1)
                                line = raw_line.strip()
                                if not line.startswith("data:"):
                                    continue
                                data_str = line[5:].strip()
                                if not data_str or data_str == "[DONE]":
                                    continue
                                evt = json.loads(data_str)
                                if isinstance(evt, dict):
                                    if evt.get("model"):
                                        resp_model = str(evt["model"])
                                    raw_u = evt.get("usage")
                                    if isinstance(raw_u, dict) and (
                                        raw_u.get("prompt_tokens") is not None
                                        or raw_u.get("completion_tokens") is not None
                                    ):
                                        pt = int(raw_u.get("prompt_tokens", 0))
                                        ct = int(raw_u.get("completion_tokens", 0))
                                        tt = int(raw_u.get("total_tokens", pt + ct))
                                        parsed_usage = {
                                            "prompt_tokens": pt,
                                            "completion_tokens": ct,
                                            "total_tokens": tt,
                                        }
                                    choices = evt.get("choices")
                                    if isinstance(choices, list):
                                        for ch in choices:
                                            if isinstance(ch, dict):
                                                delta = ch.get("delta")
                                                if isinstance(delta, dict):
                                                    content_piece = delta.get("content")
                                                    if isinstance(content_piece, str):
                                                        streamed_chars += len(content_piece)
                        except Exception:
                            pass
                except Exception:
                    stream_error = True
                    raise
                finally:
                    await upstream_resp.aclose()
                    is_err = stream_error or not (200 <= upstream_resp.status_code < 300)
                    usage_estimated = False
                    final_usage: dict[str, int] | None = parsed_usage
                    actual_cost_usd = 0.0

                    if not is_err:
                        if final_usage is not None:
                            actual_cost_usd = calculate_llm_cost_usd(
                                resp_model,
                                final_usage["prompt_tokens"],
                                final_usage["completion_tokens"],
                            )
                        else:
                            usage_estimated = True
                            est_ct = (
                                max(1, math.ceil(streamed_chars / 4))
                                if streamed_chars > 0
                                else 0
                            )
                            final_usage = {
                                "prompt_tokens": est_prompt_tokens,
                                "completion_tokens": est_ct,
                                "total_tokens": est_prompt_tokens + est_ct,
                            }
                            actual_cost_usd = calculate_llm_cost_usd(
                                resp_model, est_prompt_tokens, est_ct
                            )
                        fw.settle(budget_dec.reservation_id, actual_cost_usd)
                    else:
                        fw.release(budget_dec.reservation_id)

                    overhead_ms, upstream_ms, total_ms = timer.elapsed_ms()
                    tel.record_call(
                        decision=decision_label,
                        block_reason=primary_reason,
                        naive_cost_usd=actual_cost_usd,
                        routed_cost_usd=actual_cost_usd,
                        shadow_potential_savings_usd=actual_cost_usd
                        if shadow_reasons
                        else 0.0,
                        overhead_ms=overhead_ms,
                        upstream_ms=upstream_ms,
                        total_ms=total_ms,
                        upstream_error=is_err,
                    )
                    logger.log(
                        {
                            "agent_id": agent_id,
                            "task_id": task_id,
                            "method": "POST",
                            "path": path,
                            "call_type": "llm",
                            "stream": True,
                            "provider": resp_model,
                            "payload_hash": loop_dec.call_hash,
                            "shadow_mode": fw.shadow_mode,
                            "fail_open_bypass": fail_open_bypass,
                            "decision": decision_label,
                            "block_reason": primary_reason,
                            "shadow_reasons": shadow_reasons
                            if shadow_reasons
                            else None,
                            "estimated_cost_usd": round(worst_case_cost, 6),
                            "actual_cost_usd": round(actual_cost_usd, 6),
                            "saved_usd": 0.0,
                            "max_tokens": max_tokens,
                            "usage": final_usage,
                            "usage_estimated": usage_estimated,
                            "status_code": upstream_resp.status_code,
                            "upstream_status": upstream_resp.status_code,
                            "proxy_overhead_ms": overhead_ms,
                            "upstream_latency_ms": upstream_ms,
                            "total_latency_ms": total_ms,
                        }
                    )

            return StreamingResponse(
                _passthrough_sse(),
                status_code=upstream_resp.status_code,
                headers=out_headers,
                media_type=upstream_resp.headers.get("content-type"),
            )

        t_up = time.perf_counter_ns()
        try:
            upstream_resp = await client.post(
                target_url,
                content=raw_body,
                headers=fwd_headers,
                params=request.query_params,
            )
        except httpx.HTTPError as exc:
            timer.add_upstream_ns(time.perf_counter_ns() - t_up)
            fw.release(budget_dec.reservation_id)
            overhead_ms, upstream_ms, total_ms = timer.elapsed_ms()
            tel.record_call(
                decision=decision_label,
                block_reason=primary_reason,
                overhead_ms=overhead_ms,
                upstream_ms=upstream_ms,
                total_ms=total_ms,
                upstream_error=True,
            )
            logger.log(
                {
                    "agent_id": agent_id,
                    "task_id": task_id,
                    "method": "POST",
                    "path": path,
                    "call_type": "llm",
                    "provider": model,
                    "payload_hash": loop_dec.call_hash,
                    "shadow_mode": fw.shadow_mode,
                    "decision": decision_label,
                    "block_reason": primary_reason,
                    "estimated_cost_usd": round(worst_case_cost, 6),
                    "actual_cost_usd": 0.0,
                    "saved_usd": 0.0,
                    "status_code": 502,
                    "upstream_status": None,
                    "error": str(exc),
                    "proxy_overhead_ms": overhead_ms,
                    "upstream_latency_ms": upstream_ms,
                    "total_latency_ms": total_ms,
                }
            )
            return JSONResponse(
                status_code=502,
                content={"error": "UPSTREAM_UNAVAILABLE", "message": str(exc)},
            )
        timer.add_upstream_ns(time.perf_counter_ns() - t_up)

        # 4. Settle actual token usage cost (or release reservation on error)
        actual_cost_usd = 0.0
        usage: dict[str, Any] | None = None
        is_error = not (200 <= upstream_resp.status_code < 300)
        if not is_error:
            try:
                resp_json = upstream_resp.json()
                raw_usage = resp_json.get("usage")
                if isinstance(raw_usage, dict):
                    prompt_toks = int(raw_usage.get("prompt_tokens", 0))
                    completion_toks = int(raw_usage.get("completion_tokens", 0))
                    total_toks = int(
                        raw_usage.get("total_tokens", prompt_toks + completion_toks)
                    )
                    usage = {
                        "prompt_tokens": prompt_toks,
                        "completion_tokens": completion_toks,
                        "total_tokens": total_toks,
                    }
                    resp_model = str(resp_json.get("model") or model)
                    actual_cost_usd = calculate_llm_cost_usd(
                        resp_model, prompt_toks, completion_toks
                    )
                else:
                    actual_cost_usd = worst_case_cost
            except Exception:
                actual_cost_usd = worst_case_cost
            fw.settle(budget_dec.reservation_id, actual_cost_usd)
        else:
            fw.release(budget_dec.reservation_id)

        overhead_ms, upstream_ms, total_ms = timer.elapsed_ms()
        tel.record_call(
            decision=decision_label,
            block_reason=primary_reason,
            naive_cost_usd=actual_cost_usd,
            routed_cost_usd=actual_cost_usd,
            shadow_potential_savings_usd=actual_cost_usd if shadow_reasons else 0.0,
            overhead_ms=overhead_ms,
            upstream_ms=upstream_ms,
            total_ms=total_ms,
            upstream_error=is_error,
        )

        seq = logger.log(
            {
                "agent_id": agent_id,
                "task_id": task_id,
                "method": "POST",
                "path": path,
                "call_type": "llm",
                "provider": model,
                "payload_hash": loop_dec.call_hash,
                "shadow_mode": fw.shadow_mode,
                "fail_open_bypass": fail_open_bypass,
                "decision": decision_label,
                "block_reason": primary_reason,
                "shadow_reasons": shadow_reasons if shadow_reasons else None,
                "estimated_cost_usd": round(worst_case_cost, 6),
                "actual_cost_usd": round(actual_cost_usd, 6),
                "saved_usd": 0.0,
                "max_tokens": max_tokens,
                "usage": usage,
                "status_code": upstream_resp.status_code,
                "upstream_status": upstream_resp.status_code,
                "proxy_overhead_ms": overhead_ms,
                "upstream_latency_ms": upstream_ms,
                "total_latency_ms": total_ms,
            }
        )

        out_headers = _filter_response_headers(upstream_resp.headers)
        out_headers.update(
            {
                "X-Argus-Decision": decision_label,
                "X-Argus-Shadow-Mode": str(fw.shadow_mode).lower(),
                "X-Argus-Overhead-Ms": f"{overhead_ms:.3f}",
                "X-Argus-Estimated-Cost-USD": f"{worst_case_cost:.6f}",
                "X-Argus-Actual-Cost-USD": f"{actual_cost_usd:.6f}",
                "X-Argus-Log-Seq": str(seq),
            }
        )
        if fail_open_bypass:
            out_headers["X-Argus-Fail-Open"] = "true"
        if primary_reason:
            out_headers["X-Argus-Block-Reason"] = primary_reason

        return Response(
            content=upstream_resp.content,
            status_code=upstream_resp.status_code,
            headers=out_headers,
            media_type=upstream_resp.headers.get("content-type"),
        )

    async def _execute_routed_x402_pool(
        *,
        request: Request,
        logical_path: str,
        raw_body: bytes,
        query_params: dict[str, Any],
        agent_id: str,
        task_id: str,
        loop_dec: FirewallDecision,
        candidates: list[ProviderStats],
        smart_routed: bool,
        explored: bool,
        naive_baseline_usd: float,
        allow_failover: bool,
        timer: CallTimer,
    ) -> Response:
        """Execute an x402 call across ordered candidate providers with failover."""
        client = _get_client()
        base_fwd_headers = _filter_request_headers(request)
        attempted_providers: list[str] = []
        failovers_count = 0
        last_error_resp: httpx.Response | None = None
        last_error_msg: str | None = None
        last_provider_id: str = candidates[0].provider_id if candidates else "unknown"

        for idx, cand in enumerate(candidates):
            attempted_providers.append(cand.provider_id)
            last_provider_id = cand.provider_id
            is_retry = idx > 0

            # Strip synthetic force-status header on failover retries so deterministic
            # failure injection on attempt 1 tests genuine failover on attempt 2+.
            fwd_headers = dict(base_fwd_headers)
            if is_retry:
                for hk in list(fwd_headers.keys()):
                    if hk.lower() == "x-mock-force-status":
                        del fwd_headers[hk]

            # 1. Probe candidate for 402 quote
            t_probe = time.perf_counter_ns()
            try:
                probe_resp = await client.request(
                    method=request.method,
                    url=cand.path,
                    content=raw_body,
                    headers=fwd_headers,
                    params=request.query_params,
                )
            except httpx.HTTPError as exc:
                probe_elapsed_ns = time.perf_counter_ns() - t_probe
                timer.add_upstream_ns(probe_elapsed_ns)
                rtr.record_outcome(
                    cand.provider_id,
                    success=False,
                    latency_ms=probe_elapsed_ns / 1_000_000,
                )
                last_error_msg = str(exc)
                if allow_failover and idx + 1 < len(candidates):
                    rtr.record_failover(cand.provider_id)
                    failovers_count += 1
                    continue
                break
            timer.add_upstream_ns(time.perf_counter_ns() - t_probe)

            # Handle direct non-402 response
            if probe_resp.status_code != 402:
                is_retryable = (
                    probe_resp.status_code == 429 or probe_resp.status_code >= 500
                )
                if is_retryable:
                    rtr.record_outcome(cand.provider_id, success=False)
                    last_error_resp = probe_resp
                    if allow_failover and idx + 1 < len(candidates):
                        rtr.record_failover(cand.provider_id)
                        failovers_count += 1
                        continue
                    break

                rtr.record_outcome(
                    cand.provider_id,
                    success=200 <= probe_resp.status_code < 300,
                    is_failover_target=is_retry,
                )
                overhead_ms, upstream_ms, total_ms = timer.elapsed_ms()
                decision_label = (
                    "shadow_would_block" if loop_dec.shadow_would_block else "allow"
                )
                tel.record_call(
                    decision=decision_label,
                    block_reason=loop_dec.reason,
                    overhead_ms=overhead_ms,
                    upstream_ms=upstream_ms,
                    total_ms=total_ms,
                    failovers=failovers_count,
                    smart_routed=smart_routed,
                )
                seq = logger.log(
                    {
                        "agent_id": agent_id,
                        "task_id": task_id,
                        "method": request.method,
                        "path": logical_path,
                        "call_type": "x402",
                        "provider": cand.provider_id,
                        "smart_routed": smart_routed,
                        "explored": explored,
                        "failovers": failovers_count,
                        "attempted_providers": attempted_providers,
                        "payload_hash": loop_dec.call_hash,
                        "shadow_mode": fw.shadow_mode,
                        "decision": decision_label,
                        "block_reason": loop_dec.reason,
                        "estimated_cost_usd": 0.0,
                        "actual_cost_usd": 0.0,
                        "naive_cost_usd": 0.0,
                        "saved_usd": 0.0,
                        "status_code": probe_resp.status_code,
                        "upstream_status": probe_resp.status_code,
                        "proxy_overhead_ms": overhead_ms,
                        "upstream_latency_ms": upstream_ms,
                        "total_latency_ms": total_ms,
                    }
                )
                out_headers = _filter_response_headers(probe_resp.headers)
                out_headers.update(
                    {
                        "X-Argus-Decision": decision_label,
                        "X-Argus-Shadow-Mode": str(fw.shadow_mode).lower(),
                        "X-Argus-Selected-Provider": cand.provider_id,
                        "X-Argus-Smart-Routed": str(smart_routed).lower(),
                        "X-Argus-Failovers": str(failovers_count),
                        "X-Argus-Overhead-Ms": f"{overhead_ms:.3f}",
                        "X-Argus-Log-Seq": str(seq),
                    }
                )
                return Response(
                    content=probe_resp.content,
                    status_code=probe_resp.status_code,
                    headers=out_headers,
                    media_type=probe_resp.headers.get("content-type"),
                )

            # 2. Inspect 402 quote & run Spend Firewall budget check
            quote_usd, quote_meta = _parse_402_quote_usd(probe_resp)
            known_path_prices[cand.path] = quote_usd
            provider_id = str(
                quote_meta.get("provider")
                or probe_resp.headers.get("X-Provider-ID")
                or cand.provider_id
            )

            budget_dec = fw.check_and_reserve_budget(
                agent_id=agent_id,
                task_id=task_id,
                estimated_cost_usd=quote_usd,
                call_hash=loop_dec.call_hash,
            )
            if budget_dec.blocked:
                overhead_ms, upstream_ms, total_ms = timer.elapsed_ms()
                tel.record_call(
                    decision="block",
                    block_reason=budget_dec.reason,
                    saved_on_block_usd=quote_usd,
                    overhead_ms=overhead_ms,
                    upstream_ms=upstream_ms,
                    total_ms=total_ms,
                    failovers=failovers_count,
                    smart_routed=smart_routed,
                )
                seq = logger.log(
                    {
                        "agent_id": agent_id,
                        "task_id": task_id,
                        "method": request.method,
                        "path": logical_path,
                        "call_type": "x402",
                        "provider": provider_id,
                        "smart_routed": smart_routed,
                        "explored": explored,
                        "failovers": failovers_count,
                        "attempted_providers": attempted_providers,
                        "payload_hash": loop_dec.call_hash,
                        "shadow_mode": fw.shadow_mode,
                        "decision": "block",
                        "block_reason": budget_dec.reason,
                        "estimated_cost_usd": round(quote_usd, 6),
                        "actual_cost_usd": 0.0,
                        "naive_cost_usd": round(naive_baseline_usd, 6),
                        "saved_usd": round(quote_usd, 6),
                        "status_code": budget_dec.status_code,
                        "upstream_status": 402,
                        "proxy_overhead_ms": overhead_ms,
                        "upstream_latency_ms": upstream_ms,
                        "total_latency_ms": total_ms,
                    }
                )
                return _block_json_response(
                    budget_dec,
                    overhead_ms=overhead_ms,
                    shadow_mode=fw.shadow_mode,
                    log_seq=seq,
                )

            shadow_reasons = [
                d.reason
                for d in (loop_dec, budget_dec)
                if d.shadow_would_block and d.reason
            ]
            decision_label = "shadow_would_block" if shadow_reasons else "allow"
            primary_reason = shadow_reasons[0] if shadow_reasons else None

            # 3. Sign & forward to candidate
            signed_headers = dict(fwd_headers)
            signed_headers["PAYMENT-SIGNATURE"] = (
                f"argus-mock-sig:{agent_id}:{task_id}:{uuid.uuid4().hex[:16]}"
            )

            t_sign = time.perf_counter_ns()
            try:
                final_resp = await client.request(
                    method=request.method,
                    url=cand.path,
                    content=raw_body,
                    headers=signed_headers,
                    params=request.query_params,
                )
            except httpx.HTTPError as exc:
                sign_elapsed_ns = time.perf_counter_ns() - t_sign
                timer.add_upstream_ns(sign_elapsed_ns)
                fw.release(budget_dec.reservation_id)
                rtr.record_outcome(
                    cand.provider_id,
                    success=False,
                    cost_usd=quote_usd,
                    latency_ms=sign_elapsed_ns / 1_000_000,
                )
                last_error_msg = str(exc)
                if allow_failover and idx + 1 < len(candidates):
                    rtr.record_failover(cand.provider_id)
                    failovers_count += 1
                    continue
                break

            sign_elapsed_ns = time.perf_counter_ns() - t_sign
            timer.add_upstream_ns(sign_elapsed_ns)
            attempt_latency_ms = sign_elapsed_ns / 1_000_000

            # Retry next-best provider immediately on 429 or 5xx
            if final_resp.status_code == 429 or final_resp.status_code >= 500:
                fw.release(budget_dec.reservation_id)
                rtr.record_outcome(
                    cand.provider_id,
                    success=False,
                    cost_usd=quote_usd,
                    latency_ms=attempt_latency_ms,
                )
                last_error_resp = final_resp
                if allow_failover and idx + 1 < len(candidates):
                    rtr.record_failover(cand.provider_id)
                    failovers_count += 1
                    continue
                break

            # Success (or non-retryable 4xx)
            is_success = 200 <= final_resp.status_code < 300
            if is_success:
                actual_cost_usd = quote_usd
                fw.settle(budget_dec.reservation_id, actual_cost_usd)
            else:
                actual_cost_usd = 0.0
                fw.release(budget_dec.reservation_id)

            rtr.record_outcome(
                cand.provider_id,
                success=is_success,
                cost_usd=quote_usd,
                latency_ms=attempt_latency_ms,
                is_failover_target=is_retry,
            )

            # Effective naive cost for savings calculation:
            # - Smart-routed calls compare against baseline provider (Provider A, $0.05).
            # - Direct calls compare against the originally requested provider's price
            #   (so failover from A -> C accurately credits $0.02 saved).
            effective_naive_usd = (
                naive_baseline_usd if is_success else 0.0
            )
            routing_saved_usd = max(0.0, effective_naive_usd - actual_cost_usd)

            overhead_ms, upstream_ms, total_ms = timer.elapsed_ms()
            tel.record_call(
                decision=decision_label,
                block_reason=primary_reason,
                naive_cost_usd=effective_naive_usd,
                routed_cost_usd=actual_cost_usd,
                shadow_potential_savings_usd=quote_usd if shadow_reasons else 0.0,
                overhead_ms=overhead_ms,
                upstream_ms=upstream_ms,
                total_ms=total_ms,
                failovers=failovers_count,
                smart_routed=smart_routed,
                upstream_error=not is_success,
            )

            seq = logger.log(
                {
                    "agent_id": agent_id,
                    "task_id": task_id,
                    "method": request.method,
                    "path": logical_path,
                    "call_type": "x402",
                    "provider": provider_id,
                    "smart_routed": smart_routed,
                    "explored": explored,
                    "failovers": failovers_count,
                    "attempted_providers": attempted_providers,
                    "payload_hash": loop_dec.call_hash,
                    "shadow_mode": fw.shadow_mode,
                    "decision": decision_label,
                    "block_reason": primary_reason,
                    "shadow_reasons": shadow_reasons if shadow_reasons else None,
                    "estimated_cost_usd": round(quote_usd, 6),
                    "actual_cost_usd": round(actual_cost_usd, 6),
                    "naive_cost_usd": round(effective_naive_usd, 6),
                    "saved_usd": round(routing_saved_usd, 6),
                    "status_code": final_resp.status_code,
                    "upstream_status": final_resp.status_code,
                    "proxy_overhead_ms": overhead_ms,
                    "upstream_latency_ms": upstream_ms,
                    "total_latency_ms": total_ms,
                }
            )

            out_headers = _filter_response_headers(final_resp.headers)
            out_headers.update(
                {
                    "X-Argus-Decision": decision_label,
                    "X-Argus-Shadow-Mode": str(fw.shadow_mode).lower(),
                    "X-Argus-Selected-Provider": provider_id,
                    "X-Argus-Smart-Routed": str(smart_routed).lower(),
                    "X-Argus-Explored": str(explored).lower(),
                    "X-Argus-Failovers": str(failovers_count),
                    "X-Argus-Overhead-Ms": f"{overhead_ms:.3f}",
                    "X-Argus-Estimated-Cost-USD": f"{quote_usd:.6f}",
                    "X-Argus-Naive-Cost-USD": f"{effective_naive_usd:.6f}",
                    "X-Argus-Actual-Cost-USD": f"{actual_cost_usd:.6f}",
                    "X-Argus-Savings-USD": f"{routing_saved_usd:.6f}",
                    "X-Argus-Log-Seq": str(seq),
                }
            )
            if failovers_count > 0:
                out_headers["X-Argus-Failover-Chain"] = ",".join(
                    attempted_providers
                )
            if primary_reason:
                out_headers["X-Argus-Block-Reason"] = primary_reason

            return Response(
                content=final_resp.content,
                status_code=final_resp.status_code,
                headers=out_headers,
                media_type=final_resp.headers.get("content-type"),
            )

        # All candidates exhausted
        overhead_ms, upstream_ms, total_ms = timer.elapsed_ms()
        status_code = last_error_resp.status_code if last_error_resp is not None else 502
        decision_label = (
            "shadow_would_block" if loop_dec.shadow_would_block else "allow"
        )
        tel.record_call(
            decision=decision_label,
            block_reason=loop_dec.reason,
            overhead_ms=overhead_ms,
            upstream_ms=upstream_ms,
            total_ms=total_ms,
            failovers=failovers_count,
            smart_routed=smart_routed,
            upstream_error=True,
        )
        seq = logger.log(
            {
                "agent_id": agent_id,
                "task_id": task_id,
                "method": request.method,
                "path": logical_path,
                "call_type": "x402",
                "provider": last_provider_id,
                "smart_routed": smart_routed,
                "explored": explored,
                "failovers": failovers_count,
                "attempted_providers": attempted_providers,
                "payload_hash": loop_dec.call_hash,
                "shadow_mode": fw.shadow_mode,
                "decision": decision_label,
                "block_reason": loop_dec.reason,
                "estimated_cost_usd": 0.0,
                "actual_cost_usd": 0.0,
                "naive_cost_usd": 0.0,
                "saved_usd": 0.0,
                "status_code": status_code,
                "upstream_status": last_error_resp.status_code
                if last_error_resp is not None
                else None,
                "error": last_error_msg,
                "proxy_overhead_ms": overhead_ms,
                "upstream_latency_ms": upstream_ms,
                "total_latency_ms": total_ms,
            }
        )

        if last_error_resp is not None:
            out_headers = _filter_response_headers(last_error_resp.headers)
            out_headers.update(
                {
                    "X-Argus-Decision": decision_label,
                    "X-Argus-Shadow-Mode": str(fw.shadow_mode).lower(),
                    "X-Argus-Selected-Provider": last_provider_id,
                    "X-Argus-Smart-Routed": str(smart_routed).lower(),
                    "X-Argus-Failovers": str(failovers_count),
                    "X-Argus-Overhead-Ms": f"{overhead_ms:.3f}",
                    "X-Argus-Log-Seq": str(seq),
                }
            )
            return Response(
                content=last_error_resp.content,
                status_code=last_error_resp.status_code,
                headers=out_headers,
                media_type=last_error_resp.headers.get("content-type"),
            )

        return JSONResponse(
            status_code=502,
            content={
                "error": "UPSTREAM_UNAVAILABLE",
                "message": last_error_msg or "All upstream providers failed.",
                "attempted_providers": attempted_providers,
            },
            headers={
                "X-Argus-Failovers": str(failovers_count),
                "X-Argus-Overhead-Ms": f"{overhead_ms:.3f}",
                "X-Argus-Log-Seq": str(seq),
            },
        )

    @proxy_app.api_route(
        "/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"]
    )
    async def proxy_x402_or_passthrough(path: str, request: Request) -> Response:
        timer = CallTimer.start()
        norm_path = normalize_path(path)
        agent_id = request.headers.get("X-Agent-ID", "default-agent")
        task_id = request.headers.get("X-Task-ID", "default-task")
        raw_body = await request.body()
        query_params = dict(request.query_params)

        route_hdr = request.headers.get("X-Argus-Route", "").strip().lower()
        allow_failover = (
            request.headers.get("X-Argus-No-Failover", "").strip().lower()
            != "true"
        )

        is_smart_endpoint = norm_path in _SMART_ROUTE_PATHS
        direct_provider = rtr.get_provider_by_path(norm_path)
        use_smart_router = is_smart_endpoint or (
            direct_provider is not None and route_hdr == "smart"
        )

        # Estimate loop-saved value before calling upstream
        if use_smart_router:
            known_price = rtr.baseline_cost_usd
        else:
            known_price = known_path_prices.get(norm_path, 0.0)

        # 1. Loop circuit-breaker BEFORE probing or signing
        loop_dec = fw.check_loop(
            agent_id=agent_id,
            path=norm_path,
            raw_body=raw_body,
            query_params=query_params,
            estimated_cost_usd=known_price,
        )
        if loop_dec.blocked:
            overhead_ms, upstream_ms, total_ms = timer.elapsed_ms()
            tel.record_call(
                decision="block",
                block_reason=loop_dec.reason,
                saved_on_block_usd=known_price,
                overhead_ms=overhead_ms,
                upstream_ms=upstream_ms,
                total_ms=total_ms,
                smart_routed=use_smart_router,
            )
            seq = logger.log(
                {
                    "agent_id": agent_id,
                    "task_id": task_id,
                    "method": request.method,
                    "path": norm_path,
                    "call_type": "x402"
                    if (use_smart_router or known_price > 0)
                    else "passthrough",
                    "provider": "smart-router"
                    if use_smart_router
                    else norm_path.lstrip("/"),
                    "smart_routed": use_smart_router,
                    "payload_hash": loop_dec.call_hash,
                    "shadow_mode": fw.shadow_mode,
                    "decision": "block",
                    "block_reason": loop_dec.reason,
                    "estimated_cost_usd": round(known_price, 6),
                    "actual_cost_usd": 0.0,
                    "saved_usd": round(known_price, 6),
                    "status_code": loop_dec.status_code,
                    "upstream_status": None,
                    "proxy_overhead_ms": overhead_ms,
                    "upstream_latency_ms": upstream_ms,
                    "total_latency_ms": total_ms,
                }
            )
            return _block_json_response(
                loop_dec,
                overhead_ms=overhead_ms,
                shadow_mode=fw.shadow_mode,
                log_seq=seq,
            )

        # 2. Smart-routed or competing x402 provider pool (with automatic failover)
        # In shadow mode, never alter routing or perform failovers: observe only.
        if use_smart_router:
            if fw.shadow_mode:
                base_cand = rtr.get_provider(rtr.baseline_provider_id)
                candidates = [base_cand] if base_cand is not None else rtr.select_candidates(allow_explore=False)[0][:1]
                explored = False
                eff_failover = False
            else:
                candidates, explored = rtr.select_candidates(allow_explore=True)
                eff_failover = allow_failover
            naive_baseline = rtr.baseline_cost_usd
            return await _execute_routed_x402_pool(
                request=request,
                logical_path=norm_path,
                raw_body=raw_body,
                query_params=query_params,
                agent_id=agent_id,
                task_id=task_id,
                loop_dec=loop_dec,
                candidates=candidates,
                smart_routed=not fw.shadow_mode,
                explored=explored,
                naive_baseline_usd=naive_baseline,
                allow_failover=eff_failover,
                timer=timer,
            )

        if direct_provider is not None:
            candidates, explored = rtr.select_candidates(
                preferred_first=direct_provider.provider_id,
                allow_explore=False,
            )
            return await _execute_routed_x402_pool(
                request=request,
                logical_path=norm_path,
                raw_body=raw_body,
                query_params=query_params,
                agent_id=agent_id,
                task_id=task_id,
                loop_dec=loop_dec,
                candidates=candidates[:1] if fw.shadow_mode else candidates,
                smart_routed=False,
                explored=explored,
                naive_baseline_usd=direct_provider.ewma_cost_usd,
                allow_failover=False if fw.shadow_mode else allow_failover,
                timer=timer,
            )

        # 3. Generic passthrough for non-provider endpoints (e.g. /providers, /llm/v1/models)
        client = _get_client()
        fwd_headers = _filter_request_headers(request)

        t_up = time.perf_counter_ns()
        try:
            probe_resp = await client.request(
                method=request.method,
                url=norm_path,
                content=raw_body,
                headers=fwd_headers,
                params=request.query_params,
            )
        except httpx.HTTPError as exc:
            timer.add_upstream_ns(time.perf_counter_ns() - t_up)
            overhead_ms, upstream_ms, total_ms = timer.elapsed_ms()
            tel.record_call(
                decision="shadow_would_block"
                if loop_dec.shadow_would_block
                else "allow",
                block_reason=loop_dec.reason,
                overhead_ms=overhead_ms,
                upstream_ms=upstream_ms,
                total_ms=total_ms,
                upstream_error=True,
            )
            logger.log(
                {
                    "agent_id": agent_id,
                    "task_id": task_id,
                    "method": request.method,
                    "path": norm_path,
                    "call_type": "passthrough",
                    "provider": norm_path.lstrip("/"),
                    "payload_hash": loop_dec.call_hash,
                    "shadow_mode": fw.shadow_mode,
                    "decision": "shadow_would_block"
                    if loop_dec.shadow_would_block
                    else "allow",
                    "block_reason": loop_dec.reason,
                    "estimated_cost_usd": 0.0,
                    "actual_cost_usd": 0.0,
                    "saved_usd": 0.0,
                    "status_code": 502,
                    "upstream_status": None,
                    "error": str(exc),
                    "proxy_overhead_ms": overhead_ms,
                    "upstream_latency_ms": upstream_ms,
                    "total_latency_ms": total_ms,
                }
            )
            return JSONResponse(
                status_code=502,
                content={"error": "UPSTREAM_UNAVAILABLE", "message": str(exc)},
            )
        timer.add_upstream_ns(time.perf_counter_ns() - t_up)

        overhead_ms, upstream_ms, total_ms = timer.elapsed_ms()
        decision_label = (
            "shadow_would_block" if loop_dec.shadow_would_block else "allow"
        )
        tel.record_call(
            decision=decision_label,
            block_reason=loop_dec.reason,
            overhead_ms=overhead_ms,
            upstream_ms=upstream_ms,
            total_ms=total_ms,
            upstream_error=probe_resp.status_code >= 500,
        )
        seq = logger.log(
            {
                "agent_id": agent_id,
                "task_id": task_id,
                "method": request.method,
                "path": norm_path,
                "call_type": "passthrough",
                "provider": probe_resp.headers.get(
                    "X-Provider-ID", norm_path.lstrip("/")
                ),
                "payload_hash": loop_dec.call_hash,
                "shadow_mode": fw.shadow_mode,
                "decision": decision_label,
                "block_reason": loop_dec.reason,
                "estimated_cost_usd": 0.0,
                "actual_cost_usd": 0.0,
                "saved_usd": 0.0,
                "status_code": probe_resp.status_code,
                "upstream_status": probe_resp.status_code,
                "proxy_overhead_ms": overhead_ms,
                "upstream_latency_ms": upstream_ms,
                "total_latency_ms": total_ms,
            }
        )

        out_headers = _filter_response_headers(probe_resp.headers)
        out_headers.update(
            {
                "X-Argus-Decision": decision_label,
                "X-Argus-Shadow-Mode": str(fw.shadow_mode).lower(),
                "X-Argus-Overhead-Ms": f"{overhead_ms:.3f}",
                "X-Argus-Estimated-Cost-USD": "0.000000",
                "X-Argus-Actual-Cost-USD": "0.000000",
                "X-Argus-Log-Seq": str(seq),
            }
        )
        if loop_dec.reason:
            out_headers["X-Argus-Block-Reason"] = loop_dec.reason

        return Response(
            content=probe_resp.content,
            status_code=probe_resp.status_code,
            headers=out_headers,
            media_type=probe_resp.headers.get("content-type"),
        )

    return proxy_app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "proxy.main:app",
        host=settings.proxy_host,
        port=settings.proxy_port,
        reload=False,
    )
