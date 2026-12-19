"""Core invariant test suite for argus (shadow mode, firewall, router, logs, audit report).

Run with:
    .venv/bin/python -m pytest -v
"""

from __future__ import annotations

import asyncio
import json
import random
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

import mock_providers.server as mock_srv
from config import Settings
from proxy.calllog import AsyncCallLogger, redact_record
from proxy.firewall import SpendFirewall
from proxy.main import create_app
from proxy.router import SmartRouter
from scripts.audit_report import generate_report, parse_args, render_markdown
from tests.conftest import StreamingASGITransport


def _fast_mock_providers() -> None:
    """Zero out artificial mock sleeps/flakiness for fast deterministic tests."""
    for pid, p in list(mock_srv.PROVIDERS.items()):
        mock_srv.PROVIDERS[pid] = type(p)(
            **{**p.__dict__, "latency_ms": 0.0, "rate_limit_prob": 0.0, "server_error_prob": 0.0}
        )
    for mid, m in list(mock_srv.LLM_MODEL_PRICING.items()):
        mock_srv.LLM_MODEL_PRICING[mid] = type(m)(**{**m.__dict__, "latency_ms": 0.0})


# 1. Shadow mode never blocks, reroutes, fails over, or mutates a request
def test_shadow_mode_never_blocks_reroutes_fails_over_or_mutates_request(tmp_path: Path):
    _fast_mock_providers()
    captured: dict = {}

    echo_app = FastAPI()

    @echo_app.post("/v1/chat/completions")
    async def echo_llm(request: Request):
        captured["raw_body"] = await request.body()
        captured["auth"] = request.headers.get("authorization")
        return JSONResponse(
            status_code=200,
            content={
                "id": "chatcmpl-echo",
                "object": "chat.completion",
                "model": "gpt-4o",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
            headers={"X-Upstream-Custom": "unchanged"},
        )

    async def _run():
        # Part A: LLM body & auth header untouched even when over cap + repeated >3x
        logger = AsyncCallLogger(log_path=tmp_path / "calls.jsonl")
        up = httpx.AsyncClient(transport=StreamingASGITransport(echo_app), base_url="http://up")
        proxy = create_app(
            firewall=SpendFirewall(shadow_mode=True, max_cost_per_call_usd=0.05),
            call_logger=logger,
            http_client=up,
            cfg=Settings(shadow_mode=True, fail_open=True),
        )
        raw_payload = b'{"model": "gpt-4o", "messages": [{"role": "user", "content": "exact bytes"}], "max_tokens": 10000}'
        async with httpx.AsyncClient(transport=StreamingASGITransport(proxy), base_url="http://proxy") as c:
            for _ in range(5):
                r = await c.post(
                    "/v1/chat/completions",
                    content=raw_payload,
                    headers={"Content-Type": "application/json", "Authorization": "Bearer sk-live-xyz"},
                )
                assert r.status_code == 200
                assert r.headers["X-Upstream-Custom"] == "unchanged"
                assert r.headers["X-Argus-Decision"] == "shadow_would_block"
                assert captured["raw_body"] == raw_payload
                assert captured["auth"] == "Bearer sk-live-xyz"
        await logger.aclose()
        await up.aclose()

        # Part B: Direct x402 provider is never rerouted or failed over on 429 in shadow mode
        logger2 = AsyncCallLogger(log_path=tmp_path / "calls2.jsonl")
        mock_up = httpx.AsyncClient(transport=StreamingASGITransport(mock_srv.app), base_url="http://mock")
        proxy2 = create_app(
            firewall=SpendFirewall(shadow_mode=True),
            router=SmartRouter(),
            call_logger=logger2,
            http_client=mock_up,
            cfg=Settings(shadow_mode=True),
        )
        async with httpx.AsyncClient(transport=StreamingASGITransport(proxy2), base_url="http://proxy") as c:
            r = await c.post(
                "/provider-a",
                json={"query": "stay-on-a"},
                headers={"X-Mock-Force-Status": "429"},
            )
            assert r.status_code == 429
            assert r.headers["X-Argus-Failovers"] == "0"
            assert r.headers["X-Argus-Selected-Provider"] == "provider-a"
        await logger2.aclose()
        await mock_up.aclose()

    asyncio.run(_run())


# 2. Shadow mode streaming is unbuffered (chunk 1 arrives before upstream ends) & unmutated
def test_shadow_mode_streaming_unbuffered_and_unmutated(tmp_path: Path):
    async def _run():
        gate = asyncio.Event()
        upstream_done = False
        stream_app = FastAPI()
        chunk1 = b'data: {"id":"1","model":"gpt-4o","choices":[{"index":0,"delta":{"role":"assistant","content":"Hel"},"finish_reason":null}]}\n\n'
        chunk2 = b'data: {"id":"1","model":"gpt-4o","choices":[{"index":0,"delta":{"content":"lo!"},"finish_reason":"stop"}]}\n\n'
        chunk3 = b"data: [DONE]\n\n"

        @stream_app.post("/v1/chat/completions")
        async def sse():
            async def gen():
                nonlocal upstream_done
                yield chunk1
                await gate.wait()
                yield chunk2
                yield chunk3
                upstream_done = True

            return StreamingResponse(gen(), media_type="text/event-stream")

        logger = AsyncCallLogger(log_path=tmp_path / "stream.jsonl")
        up = httpx.AsyncClient(transport=StreamingASGITransport(stream_app), base_url="http://sse")
        proxy = create_app(
            firewall=SpendFirewall(shadow_mode=True),
            call_logger=logger,
            http_client=up,
            cfg=Settings(shadow_mode=True),
        )

        received: list[bytes] = []
        async with httpx.AsyncClient(transport=StreamingASGITransport(proxy), base_url="http://proxy") as c:
            async with c.stream(
                "POST",
                "/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}], "stream": True},
            ) as resp:
                assert resp.status_code == 200
                async for part in resp.aiter_bytes():
                    received.append(part)
                    if len(received) == 1:
                        assert not upstream_done, "Proxy buffered SSE instead of streaming chunk 1 immediately"
                        gate.set()

        assert upstream_done
        assert b"".join(received) == chunk1 + chunk2 + chunk3
        await logger.aclose()
        await up.aclose()

    asyncio.run(_run())


# 3. Streaming logs exact usage when include_usage=True, else marks usage_estimated=True
def test_streaming_usage_exact_vs_estimated(tmp_path: Path):
    _fast_mock_providers()

    async def _run():
        log_path = tmp_path / "stream_usage.jsonl"
        logger = AsyncCallLogger(log_path=log_path)
        up = httpx.AsyncClient(transport=StreamingASGITransport(mock_srv.app), base_url="http://mock")
        proxy = create_app(
            firewall=SpendFirewall(shadow_mode=True),
            call_logger=logger,
            http_client=up,
            cfg=Settings(shadow_mode=True),
        )
        async with httpx.AsyncClient(transport=StreamingASGITransport(proxy), base_url="http://proxy") as c:
            r1 = await c.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "Exact usage stream"}],
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
            )
            assert r1.status_code == 200
            r2 = await c.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "Estimated usage stream"}],
                    "stream": True,
                },
            )
            assert r2.status_code == 200

        await logger.aclose()
        await up.aclose()
        recs = [json.loads(line) for line in log_path.read_text().strip().splitlines()]
        assert len(recs) == 2
        assert recs[0]["stream"] is True and recs[0]["usage_estimated"] is False
        assert recs[0]["usage"]["total_tokens"] > 0
        assert recs[1]["stream"] is True and recs[1]["usage_estimated"] is True
        assert recs[1]["usage"]["completion_tokens"] > 0

    asyncio.run(_run())


# 4. Loop detection triggers on 4th normalized repeat, ignores distinct calls & ALLOW_REPEAT_PATHS
def test_loop_detection_triggers_and_exemptions():
    fw = SpendFirewall(
        shadow_mode=False,
        loop_max_repeats=3,
        loop_window_seconds=60,
        allow_repeat_paths=["/health", "/poll/*"],
    )
    # Differently formatted identical JSON payloads
    bodies = [
        b'{"a": 1, "b": 2}',
        b'{"b":2,"a":1}',
        b'{ "a" : 1 , "b" : 2 }',
        b'{"a":1,"b":2}',
    ]
    decisions = [
        fw.check_loop(agent_id="a1", path="/v1/chat/completions", raw_body=b, now=float(i))
        for i, b in enumerate(bodies)
    ]
    assert [d.allowed for d in decisions] == [True, True, True, False]
    assert decisions[3].reason == "ARGUS_LOOP_BLOCKED"

    # Distinct payloads never trigger
    for i in range(6):
        d = fw.check_loop(agent_id="a1", path="/v1/chat/completions", raw_body=f'{{"n":{i}}}'.encode(), now=10.0 + i)
        assert d.allowed is True

    # Exempt paths (exact and prefix*) never trigger
    for i in range(6):
        assert fw.check_loop(agent_id="a1", path="/health", raw_body=b"", now=float(i)).allowed is True
        assert fw.check_loop(agent_id="a1", path="/poll/status", raw_body=b"same", now=float(i)).allowed is True


# 5. Long loop lasting >60s stays continuously flagged with zero slip-through (shadow & active)
def test_long_loop_over_60s_no_slip_through():
    for shadow in (True, False):
        fw = SpendFirewall(shadow_mode=shadow, loop_max_repeats=3, loop_window_seconds=60)
        labels = []
        for t in range(0, 130, 10):  # 13 calls over 120 seconds
            dec = fw.check_loop(
                agent_id="bot",
                path="/v1/chat/completions",
                raw_body=b'{"stuck": true}',
                estimated_cost_usd=0.02,
                now=float(t),
            )
            labels.append((t, dec.decision_label))

        expected_flagged = "shadow_would_block" if shadow else "block"
        assert all(lbl == "allow" for _, lbl in labels[:3]), labels
        assert all(lbl == expected_flagged for _, lbl in labels[3:]), f"Slip-through in shadow={shadow}: {labels}"

        # Recovers cleanly after >60s of silence (t=190 -> 70s after t=120)
        rec = fw.check_loop(agent_id="bot", path="/v1/chat/completions", raw_body=b'{"stuck": true}', now=190.0)
        assert rec.decision_label == "allow"


# 6. Budget cap enforcement (per-call, per-task, LLM max_tokens pre-check + actual settlement)
def test_budget_caps_and_llm_max_tokens_precheck(tmp_path: Path):
    _fast_mock_providers()

    async def _run():
        logger = AsyncCallLogger(log_path=tmp_path / "caps.jsonl")
        up = httpx.AsyncClient(transport=StreamingASGITransport(mock_srv.app), base_url="http://mock")
        fw = SpendFirewall(
            shadow_mode=False,
            max_cost_per_call_usd=0.10,
            max_cost_per_task_usd=0.07,
            max_cost_per_agent_usd=5.0,
            velocity_cap_usd_per_min=5.0,
        )
        proxy = create_app(firewall=fw, call_logger=logger, http_client=up, cfg=Settings(shadow_mode=False))

        async with httpx.AsyncClient(transport=StreamingASGITransport(proxy), base_url="http://proxy") as c:
            # Per-call cap via LLM worst-case max_tokens (gpt-4o 10,000 completion tokens = $0.15 > $0.10)
            r_big = await c.post(
                "/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "big"}], "max_tokens": 10000},
                headers={"X-Agent-ID": "a", "X-Task-ID": "t-llm"},
            )
            assert r_big.status_code == 403
            assert r_big.headers["X-Argus-Block-Reason"] == "PER_CALL_CAP_EXCEEDED"

            # Per-task cap ($0.07): 1st call to provider-a ($0.05) passes; 2nd ($0.10 > $0.07) blocked
            r1 = await c.post("/provider-a", json={"q": 1}, headers={"X-Agent-ID": "a", "X-Task-ID": "t-cap"})
            r2 = await c.post("/provider-a", json={"q": 2}, headers={"X-Agent-ID": "a", "X-Task-ID": "t-cap"})
            assert r1.status_code == 200
            assert r2.status_code == 403
            assert r2.headers["X-Argus-Block-Reason"] == "PER_TASK_CAP_EXCEEDED"

            # Allowed LLM call settles actual token cost (< worst-case reservation)
            r_ok = await c.post(
                "/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "short"}], "max_tokens": 500},
                headers={"X-Agent-ID": "a", "X-Task-ID": "t-settle"},
            )
            assert r_ok.status_code == 200
            est = float(r_ok.headers["X-Argus-Estimated-Cost-USD"])
            act = float(r_ok.headers["X-Argus-Actual-Cost-USD"])
            assert 0 < act < est
            assert abs(fw.get_task_spend("t-settle") - act) < 1e-6

        await logger.aclose()
        await up.aclose()

    asyncio.run(_run())


# 7. Router never routes to a model or provider outside the allowed list
def test_router_respects_allowed_models_and_providers():
    rtr = SmartRouter(
        allowed_providers=["provider-b", "provider-c"],
        allowed_models=["gpt-4o-mini"],
        exploration_epsilon=0.5,
        rng=random.Random(7),
    )
    for _ in range(50):
        cands, _ = rtr.select_candidates(allow_explore=True)
        assert cands, "Expected allowed providers"
        assert all(c.provider_id in {"provider-b", "provider-c"} for c in cands)
        assert all(c.provider_id != "provider-a" for c in cands)

    # Active mode: never routes to disallowed model
    selected = rtr.select_model(
        "gpt-4o",
        candidate_models=["o1-preview", "claude-3-5-sonnet"],
        shadow_mode=False,
    )
    assert selected == "gpt-4o-mini"

    # Shadow mode: never alters requested model
    assert rtr.select_model("gpt-4o", shadow_mode=True) == "gpt-4o"


# 8. Fail-open by default passes request through on internal error; fail-closed returns 503
def test_fail_open_and_fail_closed(tmp_path: Path):
    _fast_mock_providers()

    async def _run():
        for fail_open, expected_status in ((True, 200), (False, 503)):
            logger = AsyncCallLogger(log_path=tmp_path / f"fo_{fail_open}.jsonl")
            up = httpx.AsyncClient(transport=StreamingASGITransport(mock_srv.app), base_url="http://mock")
            fw = SpendFirewall(shadow_mode=False)
            fw.check_loop = lambda **_: (_ for _ in ()).throw(RuntimeError("boom"))  # type: ignore[method-assign]
            proxy = create_app(
                firewall=fw,
                call_logger=logger,
                http_client=up,
                cfg=Settings(shadow_mode=False, fail_open=fail_open),
            )
            async with httpx.AsyncClient(transport=StreamingASGITransport(proxy), base_url="http://proxy") as c:
                r = await c.post(
                    "/v1/chat/completions",
                    json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 50},
                )
                assert r.status_code == expected_status
                if fail_open:
                    assert r.headers.get("X-Argus-Fail-Open") == "true"
            await logger.aclose()
            await up.aclose()

    asyncio.run(_run())


# 9. Zero-custody redaction: no auth headers or prompt text ever written to logs
def test_zero_custody_redaction(tmp_path: Path):
    _fast_mock_providers()
    redacted = redact_record(
        {
            "agent_id": "a1",
            "Authorization": "Bearer sk-leak",
            "x-api-key": "secret",
            "prompt": "private text",
            "nested": {"messages": [{"role": "user", "content": "pii"}], "ok": 1},
        }
    )
    assert "Authorization" not in redacted and "x-api-key" not in redacted and "prompt" not in redacted
    assert redacted["nested"] == {"ok": 1}

    async def _run():
        log_path = tmp_path / "redacted.jsonl"
        logger = AsyncCallLogger(log_path=log_path)
        up = httpx.AsyncClient(transport=StreamingASGITransport(mock_srv.app), base_url="http://mock")
        proxy = create_app(firewall=SpendFirewall(shadow_mode=True), call_logger=logger, http_client=up)
        secret_key = "sk-never-log-this-key-999"
        secret_prompt = "CONFIDENTIAL_CUSTOMER_PROMPT_TEXT"
        async with httpx.AsyncClient(transport=StreamingASGITransport(proxy), base_url="http://proxy") as c:
            r = await c.post(
                "/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": secret_prompt}], "max_tokens": 50},
                headers={"Authorization": f"Bearer {secret_key}", "x-api-key": "raw-api-key-888"},
            )
            assert r.status_code == 200
        await logger.aclose()
        await up.aclose()
        raw_log = log_path.read_text(encoding="utf-8")
        assert secret_key not in raw_log
        assert "raw-api-key-888" not in raw_log
        assert secret_prompt not in raw_log

    asyncio.run(_run())


# 10. run_id & stable log schema across restarts, plus --run-id filtering in audit_report
def test_run_id_and_stable_log_schema_across_restarts(tmp_path: Path):
    _fast_mock_providers()

    async def _run():
        log_path = tmp_path / "multi_run.jsonl"
        up = httpx.AsyncClient(transport=StreamingASGITransport(mock_srv.app), base_url="http://mock")

        for rid, q in (("run-aaa", "first-run"), ("run-bbb", "second-run")):
            logger = AsyncCallLogger(log_path=log_path, run_id=rid)
            proxy = create_app(firewall=SpendFirewall(shadow_mode=True), call_logger=logger, http_client=up)
            async with httpx.AsyncClient(transport=StreamingASGITransport(proxy), base_url="http://proxy") as c:
                r = await c.post("/provider-b", json={"query": q})
                assert r.status_code == 200
            await logger.aclose()
        await up.aclose()

        recs = [json.loads(line) for line in log_path.read_text().strip().splitlines()]
        assert len(recs) == 2
        required_keys = {
            "run_id", "seq", "ts", "ts_iso", "agent_id", "task_id", "method", "path",
            "call_type", "provider", "payload_hash", "shadow_mode", "decision",
            "estimated_cost_usd", "actual_cost_usd", "status_code", "proxy_overhead_ms",
        }
        for rec in recs:
            assert required_keys.issubset(rec.keys())
        assert [r["run_id"] for r in recs] == ["run-aaa", "run-bbb"]
        assert [r["seq"] for r in recs] == [1, 1]

        rep_all, _ = generate_report(parse_args(["--input", str(log_path), "--out-dir", str(tmp_path / "r1"), "--format", "json"]))
        assert rep_all["input"]["run_count"] == 2
        assert rep_all["summary"]["total_calls"] == 2

        rep_latest, _ = generate_report(parse_args(["--input", str(log_path), "--out-dir", str(tmp_path / "r2"), "--format", "json", "--run-id", "latest"]))
        assert rep_latest["input"]["run_count"] == 1
        assert rep_latest["input"]["runs"][0]["run_id"] == "run-bbb"
        assert rep_latest["summary"]["total_calls"] == 1

    asyncio.run(_run())


# 11. audit_report numbers match a small hand-computed shadow-mode fixture
def test_audit_report_matches_hand_computed_fixture(tmp_path: Path):
    fixture_path = tmp_path / "fixture.jsonl"
    rows = [
        # 3 normal routed calls: naive $0.05, actual $0.03 -> routing savings = 3 * $0.02 = $0.06
        {"run_id": "r1", "seq": 1, "ts": 100.0, "agent_id": "ok", "task_id": "t1", "path": "/api/search", "provider": "fast", "payload_hash": "u1", "shadow_mode": True, "decision": "allow", "actual_cost_usd": 0.03, "naive_cost_usd": 0.05, "proxy_overhead_ms": 1.0, "is_legitimate": True},
        {"run_id": "r1", "seq": 2, "ts": 101.0, "agent_id": "ok", "task_id": "t1", "path": "/api/search", "provider": "fast", "payload_hash": "u2", "shadow_mode": True, "decision": "allow", "actual_cost_usd": 0.03, "naive_cost_usd": 0.05, "proxy_overhead_ms": 2.0, "is_legitimate": True},
        {"run_id": "r1", "seq": 3, "ts": 102.0, "agent_id": "ok", "task_id": "t1", "path": "/api/search", "provider": "fast", "payload_hash": "u3", "shadow_mode": True, "decision": "allow", "actual_cost_usd": 0.03, "naive_cost_usd": 0.05, "proxy_overhead_ms": 3.0, "is_legitimate": True},
        # 1 legitimate call flagged by per-call cap ($0.12) -> cap savings = $0.12; FP = 1/4 = 25.0%
        {"run_id": "r1", "seq": 4, "ts": 103.0, "agent_id": "ok", "task_id": "t1", "path": "/v1/chat/completions", "provider": "gpt-4o", "payload_hash": "u4", "shadow_mode": True, "decision": "shadow_would_block", "block_reason": "PER_CALL_CAP_EXCEEDED", "shadow_reasons": ["PER_CALL_CAP_EXCEEDED"], "actual_cost_usd": 0.12, "proxy_overhead_ms": 4.0, "is_legitimate": True},
        # 5-call runaway loop ($0.04 each): 3 warmup allowed, 2 redundant caught -> loop savings = 2 * $0.04 = $0.08
        {"run_id": "r1", "seq": 5, "ts": 110.0, "agent_id": "buggy", "task_id": "t2", "path": "/v1/chat/completions", "provider": "gpt-4o", "payload_hash": "loop1", "shadow_mode": True, "decision": "allow", "actual_cost_usd": 0.04, "proxy_overhead_ms": 1.0, "is_legitimate": False},
        {"run_id": "r1", "seq": 6, "ts": 111.0, "agent_id": "buggy", "task_id": "t2", "path": "/v1/chat/completions", "provider": "gpt-4o", "payload_hash": "loop1", "shadow_mode": True, "decision": "allow", "actual_cost_usd": 0.04, "proxy_overhead_ms": 1.0, "is_legitimate": False},
        {"run_id": "r1", "seq": 7, "ts": 112.0, "agent_id": "buggy", "task_id": "t2", "path": "/v1/chat/completions", "provider": "gpt-4o", "payload_hash": "loop1", "shadow_mode": True, "decision": "allow", "actual_cost_usd": 0.04, "proxy_overhead_ms": 1.0, "is_legitimate": False},
        {"run_id": "r1", "seq": 8, "ts": 113.0, "agent_id": "buggy", "task_id": "t2", "path": "/v1/chat/completions", "provider": "gpt-4o", "payload_hash": "loop1", "shadow_mode": True, "decision": "shadow_would_block", "block_reason": "ARGUS_LOOP_BLOCKED", "shadow_reasons": ["ARGUS_LOOP_BLOCKED", "PER_TASK_CAP_EXCEEDED"], "actual_cost_usd": 0.04, "proxy_overhead_ms": 1.0, "is_legitimate": False},
        {"run_id": "r1", "seq": 9, "ts": 114.0, "agent_id": "buggy", "task_id": "t2", "path": "/v1/chat/completions", "provider": "gpt-4o", "payload_hash": "loop1", "shadow_mode": True, "decision": "shadow_would_block", "block_reason": "ARGUS_LOOP_BLOCKED", "shadow_reasons": ["ARGUS_LOOP_BLOCKED"], "actual_cost_usd": 0.04, "proxy_overhead_ms": 5.0, "is_legitimate": False},
    ]
    fixture_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    rep, written = generate_report(parse_args(["--input", str(fixture_path), "--out-dir", str(tmp_path / "out"), "--format", "both"]))
    assert len(written) == 2
    s = rep["summary"]
    assert s["total_calls"] == 9
    assert abs(s["total_spend_observed_usd"] - 0.41) < 1e-6  # 0.09 + 0.12 + 0.20
    assert s["runaway_loop_incidents_caught"] == 1
    assert s["runaway_loop_calls_caught"] == 2
    assert abs(s["estimated_loop_prevention_savings_usd"] - 0.08) < 1e-6
    assert abs(s["estimated_cap_prevention_savings_usd"] - 0.12) < 1e-6  # deduplicated from loop!
    assert abs(s["estimated_routing_savings_usd"] - 0.06) < 1e-6
    assert abs(s["total_estimated_savings_usd"] - 0.26) < 1e-6
    assert s["false_positive"]["rate_pct"] == 25.0
    assert s["false_positive"]["structural_loop_anomalies"] == 0
    assert rep["top_5_runaway_loops"][0]["loop_length_total_calls"] == 5
    assert rep["top_5_runaway_loops"][0]["redundant_calls_caught"] == 2


# 12. Replay mode outputs UNVERIFIED EXTERNAL and "insufficient data" where appropriate
def test_audit_report_replay_unverified_external_and_insufficient_data(tmp_path: Path):
    ext_path = tmp_path / "external.jsonl"
    rows = [
        {"timestamp": 1765000000 + i, "session_id": "s1", "endpoint": "https://api.openai.com/v1/chat/completions", "model": "gpt-4o", "messages": [{"role": "user", "content": "same prompt"}], "cost_usd": 0.01}
        for i in range(6)
    ]
    ext_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    rep, _ = generate_report(parse_args(["--replay", "--input", str(ext_path), "--out-dir", str(tmp_path / "out"), "--format", "both"]))
    md = render_markdown(rep)
    assert rep["traffic_assessment"]["classification"] == "unverified_external"
    assert "UNVERIFIED EXTERNAL" in md
    assert "REAL TRAFFIC" not in md
    assert abs(rep["summary"]["estimated_loop_prevention_savings_usd"] - 0.03) < 1e-6  # 3 redundant * $0.01
    assert rep["summary"]["estimated_routing_savings_usd"] == "insufficient data"
    assert rep["summary"]["proxy_overhead"]["p95_ms"] == "insufficient data"
    assert rep["summary"]["false_positive"]["rate_pct"] == "insufficient data"


# 13. Regression: gzip-compressed upstream responses must not fail client decoding
def test_gzip_upstream_response_decoded_cleanly(tmp_path: Path):
    import gzip

    gzip_app = FastAPI()

    @gzip_app.post("/v1/chat/completions")
    async def gzip_llm():
        body = json.dumps(
            {
                "id": "chatcmpl-gz",
                "object": "chat.completion",
                "model": "gpt-4o-mini",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "PONG"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            }
        ).encode("utf-8")
        return StreamingResponse(
            iter([gzip.compress(body)]),
            status_code=200,
            media_type="application/json",
            headers={"Content-Encoding": "gzip"},
        )

    async def _run():
        logger = AsyncCallLogger(log_path=tmp_path / "gz.jsonl")
        up = httpx.AsyncClient(transport=StreamingASGITransport(gzip_app), base_url="http://gz")
        proxy = create_app(firewall=SpendFirewall(shadow_mode=True), call_logger=logger, http_client=up)
        async with httpx.AsyncClient(transport=StreamingASGITransport(proxy), base_url="http://proxy") as c:
            r = await c.post(
                "/v1/chat/completions",
                json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 10},
            )
            assert r.status_code == 200
            assert "content-encoding" not in r.headers
            assert r.json()["choices"][0]["message"]["content"] == "PONG"
        await logger.aclose()
        await up.aclose()

    asyncio.run(_run())

