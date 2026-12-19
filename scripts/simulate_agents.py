"""argus 1,000-Request Mixed Agent & Runaway-Loop Stress Benchmark.

Fires 1,000 async requests simulating 20 concurrent agents:
  - 85% normal agents executing multi-step paid x402 (`/smart`) and LLM
    (`/llm/v1/chat/completions`) tasks with distinct payloads.
  - 15% buggy agents stuck in infinite retry loops repeating identical payloads.

Prints a Proof-of-Value summary table comparing Naive Spend vs. argus Spend,
loops caught, failovers handled, proxy p50/p95/p99 overhead, and false-positive rate.

Usage (against running servers on ports 8001 & 8000):
    .venv/bin/python scripts/simulate_agents.py

Optional flags:
    --proxy-url http://127.0.0.1:8000
    --requests 1000
    --agents 20
    --runaway-ratio 0.15
    --llm-ratio 0.15
    --no-reset
    --in-process   (run against in-memory ASGI apps for offline CI testing)
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

# Ensure project root is importable when executed as `python scripts/simulate_agents.py`
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


@dataclass
class AgentOutcome:
    is_runaway: bool
    requests_sent: int = 0
    succeeded_200: int = 0
    blocked_loop: int = 0
    blocked_cap: int = 0
    other_errors: int = 0


async def _run_normal_agent(
    client: httpx.AsyncClient,
    agent_idx: int,
    num_requests: int,
    llm_ratio: float,
    run_id: str,
) -> AgentOutcome:
    """Simulate a healthy multi-step agent staying within normal task budgets."""
    outcome = AgentOutcome(is_runaway=False)
    steps_per_task = 5
    calls_per_session = 10  # Keep compressed benchmark within 1-min velocity cap

    for step in range(num_requests):
        task_num = step // steps_per_task
        session_num = step // calls_per_session
        agent_id = f"normal-{run_id}-a{agent_idx:02d}-s{session_num}"
        task_id = f"task-{run_id}-a{agent_idx:02d}-t{task_num:03d}"

        use_llm = (step % max(1, int(round(1.0 / llm_ratio)))) == 0 if llm_ratio > 0 else False
        headers = {
            "X-Agent-ID": agent_id,
            "X-Task-ID": task_id,
        }

        if use_llm:
            model = "gpt-4o-mini" if step % 2 == 0 else "gpt-4o"
            resp = await client.post(
                "/llm/v1/chat/completions",
                json={
                    "model": model,
                    "messages": [
                        {
                            "role": "user",
                            "content": (
                                f"Synthesize findings for agent {agent_idx}, "
                                f"task {task_num}, step {step}."
                            ),
                        }
                    ],
                    "max_tokens": 120,
                },
                headers=headers,
            )
        else:
            resp = await client.post(
                "/smart",
                json={
                    "query": f"dispute-check-{run_id}-a{agent_idx}-t{task_num}-s{step}",
                    "step": step,
                },
                headers=headers,
            )

        outcome.requests_sent += 1
        reason = resp.headers.get("X-Argus-Block-Reason", "")
        if resp.status_code == 200:
            outcome.succeeded_200 += 1
        elif reason == "ARGUS_LOOP_BLOCKED":
            outcome.blocked_loop += 1
        elif resp.headers.get("X-Argus-Decision") == "block":
            outcome.blocked_cap += 1
        else:
            outcome.other_errors += 1

    return outcome


async def _run_runaway_agent(
    client: httpx.AsyncClient,
    agent_idx: int,
    num_requests: int,
    run_id: str,
) -> AgentOutcome:
    """Simulate a buggy agent stuck in an infinite retry loop with the same payload."""
    outcome = AgentOutcome(is_runaway=True)
    agent_id = f"runaway-{run_id}-bot{agent_idx:02d}"
    task_id = f"runaway-{run_id}-task{agent_idx:02d}"
    stuck_payload = {
        "query": f"stuck-infinite-retry-payload-bot-{agent_idx}",
        "retry": True,
    }
    headers = {
        "X-Agent-ID": agent_id,
        "X-Task-ID": task_id,
    }

    for _ in range(num_requests):
        resp = await client.post("/smart", json=stuck_payload, headers=headers)
        outcome.requests_sent += 1
        reason = resp.headers.get("X-Argus-Block-Reason", "")
        if resp.status_code == 200:
            outcome.succeeded_200 += 1
        elif reason == "ARGUS_LOOP_BLOCKED":
            outcome.blocked_loop += 1
        elif resp.headers.get("X-Argus-Decision") == "block":
            outcome.blocked_cap += 1
        else:
            outcome.other_errors += 1

    return outcome


def _distribute_requests(total: int, num_agents: int) -> list[int]:
    base, rem = divmod(total, num_agents)
    return [base + (1 if i < rem else 0) for i in range(num_agents)]


def _print_summary(
    *,
    total_requests: int,
    num_agents: int,
    normal_agents: int,
    runaway_agents: int,
    elapsed_s: float,
    outcomes: list[AgentOutcome],
    metrics: dict[str, Any],
) -> None:
    normal_outs = [o for o in outcomes if not o.is_runaway]
    runaway_outs = [o for o in outcomes if o.is_runaway]

    normal_total = sum(o.requests_sent for o in normal_outs)
    normal_blocked = sum(o.blocked_loop + o.blocked_cap for o in normal_outs)
    normal_errors = sum(o.other_errors for o in normal_outs)
    false_positive_pct = (
        (normal_blocked / normal_total) * 100.0 if normal_total > 0 else 0.0
    )

    runaway_total = sum(o.requests_sent for o in runaway_outs)
    runaway_blocked = sum(o.blocked_loop for o in runaway_outs)
    runaway_allowed = sum(o.succeeded_200 for o in runaway_outs)

    naive_total = float(metrics.get("naive_total_baseline_usd", 0.0))
    actual_spend = float(metrics.get("routed_cost_usd", 0.0))
    dollars_saved = float(metrics.get("dollars_saved", 0.0))
    savings_pct = float(metrics.get("savings_pct", 0.0))
    routing_saved = float(metrics.get("routing_savings_usd", 0.0))
    loop_saved = float(metrics.get("loop_savings_usd", 0.0))
    blocked_loops = int(metrics.get("blocked_loops", 0))
    failovers = int(metrics.get("failovers_handled", 0))

    p50 = float(metrics.get("p50_overhead_ms", 0.0))
    p95 = float(metrics.get("p95_overhead_ms", 0.0))
    p99 = float(metrics.get("p99_overhead_ms", 0.0))
    win_rates = metrics.get("provider_win_rates", {})
    call_log = metrics.get("call_log", {})

    rps = total_requests / elapsed_s if elapsed_s > 0 else 0.0
    p95_status = "PASS (< 15 ms)" if p95 < 15.0 else "FAIL (>= 15 ms)"
    fp_status = "PASS (0% target)" if false_positive_pct == 0.0 else "WARN"

    bar = "=" * 68
    thin = "-" * 68

    print(f"\n{bar}")
    print("  argus STRESS BENCHMARK — PROOF-OF-VALUE REPORT")
    print(bar)
    print(f"  Workload          : {total_requests:,} async requests | {num_agents} concurrent agents")
    print(f"  Agent Mix         : {normal_agents} normal ({normal_total} calls) | {runaway_agents} runaway ({runaway_total} calls)")
    print(f"  Duration / Rate   : {elapsed_s:.2f} s ({rps:.1f} req/s)")
    print(thin)
    print(f"  Naive Spend       : ${naive_total:,.4f}  (default Provider A, no firewall)")
    print(f"  argus Spend       : ${actual_spend:,.4f}")
    print(f"  Total Saved       : ${dollars_saved:,.4f}  ({savings_pct:.2f}% saved)")
    print(f"    - Smart Routing : ${routing_saved:,.4f}")
    print(f"    - Loops Killed  : ${loop_saved:,.4f}  ({blocked_loops:,} loop calls blocked)")
    print(thin)
    print(f"  Runaway Loops     : {runaway_blocked:,} blocked / {runaway_allowed:,} warmup allowed (of {runaway_total:,})")
    print(f"  Provider Failovers: {failovers:,} automatic failovers handled")
    win_str = " | ".join(f"{k}: {v:.1f}%" for k, v in win_rates.items())
    print(f"  Provider Win Rates: {win_str}")
    print(thin)
    print(f"  Proxy Overhead    : p50={p50:.3f} ms | p95={p95:.3f} ms | p99={p99:.3f} ms  [{p95_status}]")
    print(f"  False Positives   : {normal_blocked}/{normal_total} ({false_positive_pct:.2f}%)  [{fp_status}]")
    if normal_errors > 0:
        print(f"  Normal Errors     : {normal_errors}")
    print(f"  Async Call Log    : {call_log.get('written_count', 0)} written | {call_log.get('dropped_count', 0)} dropped ({call_log.get('path', 'logs/calls.jsonl')})")
    print(f"{bar}\n")


async def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    num_runaway = max(1, int(round(args.agents * args.runaway_ratio)))
    num_normal = max(1, args.agents - num_runaway)
    total_agents = num_normal + num_runaway
    counts = _distribute_requests(args.requests, total_agents)
    run_id = str(int(time.time()))[-6:]

    cleanup_callbacks: list[Any] = []

    if args.in_process:
        import tempfile
        import mock_providers.server as mock_srv
        from proxy.calllog import AsyncCallLogger
        from proxy.firewall import SpendFirewall
        from proxy.main import create_app
        from proxy.router import SmartRouter
        from proxy.telemetry import TelemetryEngine

        if args.fast_in_process:
            for pid, p in list(mock_srv.PROVIDERS.items()):
                mock_srv.PROVIDERS[pid] = type(p)(
                    **{**p.__dict__, "latency_ms": p.latency_ms / 10.0}
                )
            for mid, m in list(mock_srv.LLM_MODEL_PRICING.items()):
                mock_srv.LLM_MODEL_PRICING[mid] = type(m)(
                    **{**m.__dict__, "latency_ms": m.latency_ms / 10.0}
                )

        tmpdir = tempfile.TemporaryDirectory()
        log_path = Path(tmpdir.name) / "calls.jsonl"
        call_logger = AsyncCallLogger(log_path=log_path)
        call_logger.start()
        upstream_client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=mock_srv.app),
            base_url="http://mock-upstream",
        )
        proxy_app = create_app(
            firewall=SpendFirewall(shadow_mode=False),
            router=SmartRouter(),
            telemetry=TelemetryEngine(),
            call_logger=call_logger,
            http_client=upstream_client,
        )
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=proxy_app),
            base_url="http://proxy",
            timeout=30.0,
        )
        cleanup_callbacks.extend([client.aclose, upstream_client.aclose, call_logger.aclose, tmpdir.cleanup])
    else:
        client = httpx.AsyncClient(
            base_url=args.proxy_url.rstrip("/"),
            timeout=httpx.Timeout(30.0, connect=5.0),
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=50),
        )
        cleanup_callbacks.append(client.aclose)

    try:
        # Verify proxy health and ensure active mode before starting
        health_resp = await client.get("/health")
        health_resp.raise_for_status()

        if not args.no_reset:
            await client.post("/admin/reset")
            await client.post("/admin/shadow-mode", json={"shadow_mode": False})

        print(
            f"Launching argus benchmark: {args.requests:,} requests across "
            f"{total_agents} concurrent agents ({num_normal} normal, {num_runaway} runaway)..."
        )

        tasks = []
        for idx in range(num_normal):
            tasks.append(
                _run_normal_agent(client, idx + 1, counts[idx], args.llm_ratio, run_id)
            )
        for idx in range(num_runaway):
            tasks.append(
                _run_runaway_agent(
                    client, idx + 1, counts[num_normal + idx], run_id
                )
            )

        t0 = time.perf_counter()
        outcomes = await asyncio.gather(*tasks)
        elapsed_s = time.perf_counter() - t0

        # Brief pause so background writer thread finishes flushing last batch
        await asyncio.sleep(0.05)
        metrics = (await client.get("/metrics")).json()

        _print_summary(
            total_requests=args.requests,
            num_agents=total_agents,
            normal_agents=num_normal,
            runaway_agents=num_runaway,
            elapsed_s=elapsed_s,
            outcomes=outcomes,
            metrics=metrics,
        )
        return metrics
    finally:
        for cb in cleanup_callbacks:
            res = cb()
            if asyncio.iscoroutine(res):
                await res


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="argus 1,000-call mixed normal + runaway-loop stress benchmark."
    )
    parser.add_argument(
        "--proxy-url",
        default="http://127.0.0.1:8000",
        help="Base URL of the running argus proxy (default: http://127.0.0.1:8000)",
    )
    parser.add_argument(
        "--requests",
        type=int,
        default=1000,
        help="Total async requests to fire (default: 1000)",
    )
    parser.add_argument(
        "--agents",
        type=int,
        default=20,
        help="Number of concurrent simulated agents (default: 20)",
    )
    parser.add_argument(
        "--runaway-ratio",
        type=float,
        default=0.15,
        help="Fraction of buggy runaway-loop agents (default: 0.15)",
    )
    parser.add_argument(
        "--llm-ratio",
        type=float,
        default=0.15,
        help="Fraction of normal calls routed to /llm/v1/chat/completions (default: 0.15)",
    )
    parser.add_argument(
        "--no-reset",
        action="store_true",
        help="Do not reset proxy metrics before running",
    )
    parser.add_argument(
        "--in-process",
        action="store_true",
        help="Run against in-process ASGI apps instead of network HTTP",
    )
    parser.add_argument(
        "--fast-in-process",
        action="store_true",
        help="Scale mock latencies 10x faster when using --in-process",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    asyncio.run(run_benchmark(args))


if __name__ == "__main__":
    main()
