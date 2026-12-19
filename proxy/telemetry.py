"""Latency percentile & verified savings telemetry engine for argus.

Tracks exact proxy overhead (total_ns - upstream_ns) via `time.perf_counter_ns()`
for p50 / p95 / p99 calculation, and computes exact verified savings:
    routing_savings = naive_cost - routed_cost
    blocked_savings = loop_savings + cap_savings
    total_savings   = (naive_cost - routed_cost) + blocked_savings
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any


def percentile(values: list[float], pct: float) -> float:
    """Compute nearest-rank percentile on a list of floats in milliseconds."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = int(round((pct / 100.0) * (len(ordered) - 1)))
    idx = max(0, min(len(ordered) - 1, idx))
    return round(ordered[idx], 3)


@dataclass
class CallTimer:
    """Nanosecond timer separating total proxy duration from upstream wait time."""

    start_ns: int = 0
    upstream_ns: int = 0

    @classmethod
    def start(cls) -> "CallTimer":
        return cls(start_ns=time.perf_counter_ns(), upstream_ns=0)

    def add_upstream_ns(self, elapsed_ns: int) -> None:
        if elapsed_ns > 0:
            self.upstream_ns += elapsed_ns

    def elapsed_ms(self) -> tuple[float, float, float]:
        """Return `(proxy_overhead_ms, upstream_latency_ms, total_latency_ms)`."""
        total_ns = max(0, time.perf_counter_ns() - self.start_ns)
        overhead_ns = max(0, total_ns - self.upstream_ns)
        return (
            round(overhead_ns / 1_000_000, 3),
            round(self.upstream_ns / 1_000_000, 3),
            round(total_ns / 1_000_000, 3),
        )


class TelemetryEngine:
    """Thread-safe metrics aggregator for latency percentiles and savings math."""

    def __init__(self, max_samples: int = 20_000) -> None:
        self._lock = threading.RLock()
        self._max_samples = max_samples
        self._overhead_ms: deque[float] = deque(maxlen=max_samples)
        self._upstream_ms: deque[float] = deque(maxlen=max_samples)
        self._total_ms: deque[float] = deque(maxlen=max_samples)

        self.total_calls: int = 0
        self.allowed_calls: int = 0
        self.blocked_calls: int = 0
        self.blocked_loops: int = 0
        self.blocked_caps: int = 0
        self.shadow_would_block_calls: int = 0
        self.upstream_errors: int = 0
        self.failovers_handled: int = 0
        self.smart_routed_calls: int = 0

        # Verified dollar accounting
        self.naive_cost_usd: float = 0.0
        self.routed_cost_usd: float = 0.0
        self.loop_savings_usd: float = 0.0
        self.cap_savings_usd: float = 0.0
        self.shadow_potential_savings_usd: float = 0.0

    def record_call(
        self,
        *,
        decision: str,
        block_reason: str | None = None,
        naive_cost_usd: float = 0.0,
        routed_cost_usd: float = 0.0,
        saved_on_block_usd: float = 0.0,
        shadow_potential_savings_usd: float = 0.0,
        overhead_ms: float = 0.0,
        upstream_ms: float = 0.0,
        total_ms: float = 0.0,
        failovers: int = 0,
        smart_routed: bool = False,
        upstream_error: bool = False,
    ) -> None:
        with self._lock:
            self.total_calls += 1
            self._overhead_ms.append(max(0.0, overhead_ms))
            self._upstream_ms.append(max(0.0, upstream_ms))
            self._total_ms.append(max(0.0, total_ms))

            if smart_routed:
                self.smart_routed_calls += 1
            if failovers > 0:
                self.failovers_handled += failovers
            if upstream_error:
                self.upstream_errors += 1

            if decision == "block":
                self.blocked_calls += 1
                if block_reason == "ARGUS_LOOP_BLOCKED":
                    self.blocked_loops += 1
                    self.loop_savings_usd += max(0.0, saved_on_block_usd)
                else:
                    self.blocked_caps += 1
                    self.cap_savings_usd += max(0.0, saved_on_block_usd)
            else:
                if decision == "shadow_would_block":
                    self.shadow_would_block_calls += 1
                    self.shadow_potential_savings_usd += max(
                        0.0, shadow_potential_savings_usd
                    )
                else:
                    self.allowed_calls += 1

                # Record paid call costs against naive baseline
                self.naive_cost_usd += max(0.0, naive_cost_usd)
                self.routed_cost_usd += max(0.0, routed_cost_usd)

    def snapshot(
        self,
        *,
        shadow_mode: bool,
        firewall_summary: dict[str, Any],
        router_stats: dict[str, Any],
        call_log_stats: dict[str, Any],
    ) -> dict[str, Any]:
        with self._lock:
            overhead = list(self._overhead_ms)
            upstream = list(self._upstream_ms)
            total = list(self._total_ms)

            p50_oh = percentile(overhead, 50)
            p95_oh = percentile(overhead, 95)
            p99_oh = percentile(overhead, 99)

            routing_savings = self.naive_cost_usd - self.routed_cost_usd
            blocked_savings = self.loop_savings_usd + self.cap_savings_usd
            total_savings = routing_savings + blocked_savings

            # Total spend that would have occurred with naive Provider A and no firewall
            naive_total_baseline = self.naive_cost_usd + blocked_savings
            savings_pct = (
                round((total_savings / naive_total_baseline) * 100.0, 2)
                if naive_total_baseline > 0
                else 0.0
            )

            return {
                "total_calls": self.total_calls,
                "allowed_calls": self.allowed_calls,
                "blocked_calls": self.blocked_calls,
                "blocked_loops": self.blocked_loops,
                "blocked_caps": self.blocked_caps,
                "shadow_would_block_calls": self.shadow_would_block_calls,
                "smart_routed_calls": self.smart_routed_calls,
                "failovers_handled": self.failovers_handled,
                "upstream_errors": self.upstream_errors,
                "shadow_mode": shadow_mode,
                # Top-level savings & latency KPIs (consumed by dashboard & benchmark)
                "naive_cost_usd": round(self.naive_cost_usd, 6),
                "routed_cost_usd": round(self.routed_cost_usd, 6),
                "naive_total_baseline_usd": round(naive_total_baseline, 6),
                "routing_savings_usd": round(routing_savings, 6),
                "loop_savings_usd": round(self.loop_savings_usd, 6),
                "cap_savings_usd": round(self.cap_savings_usd, 6),
                "blocked_savings_usd": round(blocked_savings, 6),
                "dollars_saved": round(total_savings, 6),
                "total_savings_usd": round(total_savings, 6),
                "savings_pct": savings_pct,
                "shadow_potential_savings_usd": round(
                    self.shadow_potential_savings_usd, 6
                ),
                "p50_overhead_ms": p50_oh,
                "p95_overhead_ms": p95_oh,
                "p99_overhead_ms": p99_oh,
                "provider_win_rates": router_stats.get("win_rates", {}),
                # Detailed breakdowns
                "proxy_overhead_ms": {
                    "samples": len(overhead),
                    "p50": p50_oh,
                    "p95": p95_oh,
                    "p99": p99_oh,
                },
                "upstream_latency_ms": {
                    "samples": len(upstream),
                    "p50": percentile(upstream, 50),
                    "p95": percentile(upstream, 95),
                    "p99": percentile(upstream, 99),
                },
                "total_latency_ms": {
                    "samples": len(total),
                    "p50": percentile(total, 50),
                    "p95": percentile(total, 95),
                    "p99": percentile(total, 99),
                },
                "firewall": firewall_summary,
                "router": router_stats,
                "call_log": call_log_stats,
            }

    def reset(self) -> None:
        with self._lock:
            self._overhead_ms.clear()
            self._upstream_ms.clear()
            self._total_ms.clear()
            self.total_calls = 0
            self.allowed_calls = 0
            self.blocked_calls = 0
            self.blocked_loops = 0
            self.blocked_caps = 0
            self.shadow_would_block_calls = 0
            self.upstream_errors = 0
            self.failovers_handled = 0
            self.smart_routed_calls = 0
            self.naive_cost_usd = 0.0
            self.routed_cost_usd = 0.0
            self.loop_savings_usd = 0.0
            self.cap_savings_usd = 0.0
            self.shadow_potential_savings_usd = 0.0
