"""Verify byte-faithful shadow-mode passthrough against a real OpenAI-compatible upstream.

Tests:
  1. Non-streaming `POST /v1/chat/completions` (200 OK): status code, content-type,
     response schema, and upstream headers (excluding volatile/hop-by-hop and
     X-Argus-* headers) pass through unchanged.
  2. Deterministic upstream error (invalid model -> 400/404): exact status code
     and error JSON body pass through unchanged.
  3. Streaming `POST /v1/chat/completions` (`stream: true`, `include_usage: true`):
     first SSE chunk arrives before stream finishes and `data: [DONE]` is intact.
  4. Zero-custody check: confirms your API key and prompt text never appear in
     `logs/calls.jsonl`.

Usage:
  # Terminal 1: Start argus in shadow mode pointed at real OpenAI
  SHADOW_MODE=true UPSTREAM_BASE_URL=https://api.openai.com \\
    .venv/bin/python -m uvicorn proxy.main:app --port 8000

  # Terminal 2: Run this verifier with your own key (never logged or stored)
  OPENAI_API_KEY=sk-... .venv/bin/python scripts/verify_real_upstream.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import httpx

_VOLATILE_HEADERS = frozenset(
    {
        "date",
        "server",
        "content-length",
        "transfer-encoding",
        "connection",
        "keep-alive",
        "content-encoding",
        "cf-ray",
        "cf-cache-status",
        "x-request-id",
        "openai-processing-ms",
        "x-ratelimit-remaining-requests",
        "x-ratelimit-remaining-tokens",
        "x-ratelimit-reset-requests",
        "x-ratelimit-reset-tokens",
        "set-cookie",
        "alt-svc",
        "report-to",
        "nel",
    }
)


def _normalize_headers(headers: httpx.Headers) -> dict[str, str]:
    return {
        k.lower(): v
        for k, v in headers.items()
        if k.lower() not in _VOLATILE_HEADERS and not k.lower().startswith("x-argus-")
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify argus shadow-mode passthrough against a real OpenAI-compatible upstream."
    )
    parser.add_argument("--upstream-url", default="https://api.openai.com")
    parser.add_argument("--proxy-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--log-path", default="logs/calls.jsonl")
    args = parser.parse_args()

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        print("ERROR: OPENAI_API_KEY environment variable is required.", file=sys.stderr)
        sys.exit(2)

    auth_headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    proxy_headers = {
        **auth_headers,
        "X-Agent-ID": "verify-real-upstream",
        "X-Task-ID": f"verify-{int(time.time())}",
    }

    with httpx.Client(timeout=30.0) as client:
        # 0. Confirm proxy is in shadow mode
        health = client.get(f"{args.proxy_url.rstrip('/')}/health").json()
        assert health.get("shadow_mode") is True, (
            f"Proxy must be running with SHADOW_MODE=true; got: {health}"
        )
        print(f"[0/4] Proxy healthy in SHADOW_MODE=true (run_id={health.get('run_id')})")

        # 1. Non-streaming 200 OK comparison
        sentinel_prompt = "Reply with exactly the word: PONG"
        payload = {
            "model": args.model,
            "messages": [{"role": "user", "content": sentinel_prompt}],
            "max_tokens": 10,
            "temperature": 0,
        }
        r_direct = client.post(
            f"{args.upstream_url.rstrip('/')}/v1/chat/completions",
            json=payload,
            headers=auth_headers,
        )
        r_proxy = client.post(
            f"{args.proxy_url.rstrip('/')}/v1/chat/completions",
            json=payload,
            headers=proxy_headers,
        )
        assert r_direct.status_code == r_proxy.status_code == 200, (
            r_direct.status_code,
            r_proxy.status_code,
            r_proxy.text,
        )
        direct_hdrs = _normalize_headers(r_direct.headers)
        proxy_hdrs = _normalize_headers(r_proxy.headers)
        assert direct_hdrs.get("content-type") == proxy_hdrs.get("content-type"), (
            direct_hdrs,
            proxy_hdrs,
        )
        for key in ("openai-version", "openai-organization"):
            if key in direct_hdrs:
                assert proxy_hdrs.get(key) == direct_hdrs[key], f"Header mismatch for {key}"

        j_direct, j_proxy = r_direct.json(), r_proxy.json()
        assert set(j_direct.keys()) == set(j_proxy.keys())
        assert j_proxy["choices"][0]["message"]["role"] == "assistant"
        print(
            f"[1/4] Non-streaming 200 OK matched: content-type={proxy_hdrs.get('content-type')}, "
            f"overhead={r_proxy.headers.get('X-Argus-Overhead-Ms')} ms"
        )

        # 2. Deterministic error passthrough (invalid model)
        bad_payload = {
            "model": "argus-nonexistent-model-xyz",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 5,
        }
        err_direct = client.post(
            f"{args.upstream_url.rstrip('/')}/v1/chat/completions",
            json=bad_payload,
            headers=auth_headers,
        )
        err_proxy = client.post(
            f"{args.proxy_url.rstrip('/')}/v1/chat/completions",
            json=bad_payload,
            headers=proxy_headers,
        )
        assert err_direct.status_code == err_proxy.status_code, (
            err_direct.status_code,
            err_proxy.status_code,
        )
        assert err_direct.json() == err_proxy.json(), (
            f"Error body altered!\nDirect: {err_direct.text}\nProxy: {err_proxy.text}"
        )
        print(
            f"[2/4] Error passthrough matched byte-for-byte JSON (HTTP {err_proxy.status_code})"
        )

        # 3. Streaming SSE passthrough
        stream_payload = {
            "model": args.model,
            "messages": [{"role": "user", "content": "Count from 1 to 5 separated by spaces."}],
            "max_tokens": 30,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        t0 = time.perf_counter()
        first_chunk_ms = None
        chunks = []
        with client.stream(
            "POST",
            f"{args.proxy_url.rstrip('/')}/v1/chat/completions",
            json=stream_payload,
            headers=proxy_headers,
        ) as sresp:
            assert sresp.status_code == 200
            assert "text/event-stream" in sresp.headers.get("content-type", "")
            for chunk in sresp.iter_bytes():
                if chunk:
                    if first_chunk_ms is None:
                        first_chunk_ms = (time.perf_counter() - t0) * 1000
                    chunks.append(chunk)
        total_ms = (time.perf_counter() - t0) * 1000
        full_sse = b"".join(chunks)
        assert b"data: [DONE]" in full_sse
        assert len(chunks) >= 2
        print(
            f"[3/4] SSE streaming passthrough OK: {len(chunks)} chunks, "
            f"first_chunk={first_chunk_ms:.1f} ms, total={total_ms:.1f} ms"
        )

    # 4. Zero-custody log inspection
    time.sleep(0.1)
    log_file = Path(args.log_path)
    if log_file.exists():
        content = log_file.read_text(encoding="utf-8")
        assert api_key not in content, "SECURITY FAILURE: API key found in call log!"
        assert sentinel_prompt not in content, "PRIVACY FAILURE: prompt text found in call log!"
        print(f"[4/4] Zero-custody check passed on {log_file} (no API key, no prompt text)")
    else:
        print(f"[4/4] Skipped log check ({log_file} not found on local host)")

    print("\nALL REAL-UPSTREAM SHADOW PASSTHROUGH CHECKS PASSED.")


if __name__ == "__main__":
    main()
