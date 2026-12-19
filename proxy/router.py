"""Online EWMA Cost-Latency-Failure Smart Router with Automatic Failover.

Scores competing paid x402 providers using:
    Score_i = Cost_i + lambda * Expected_Latency_i + Failure_Penalty_i

Lower score wins. Uses cold-start probing + epsilon-greedy exploration (default 5%)
so the router adapts automatically if a provider degrades, slows down, or changes price.
"""

from __future__ import annotations

import random
import threading
import time
from dataclasses import dataclass
from typing import Any, Iterable

from config import MOCK_PROVIDERS, ProviderSpec, Settings, settings


@dataclass
class ProviderStats:
    provider_id: str
    name: str
    path: str
    ewma_cost_usd: float
    ewma_latency_ms: float
    ewma_error_rate: float = 0.0
    requests: int = 0
    successes: int = 0
    failures: int = 0
    wins: int = 0
    failovers_from: int = 0
    failovers_to: int = 0
    last_updated: float = 0.0


class SmartRouter:
    """Thread-safe online bandit / EWMA router across competing x402 providers."""

    def __init__(
        self,
        providers: Iterable[ProviderSpec] | None = None,
        *,
        ewma_alpha: float | None = None,
        latency_weight: float | None = None,
        failure_penalty_usd: float | None = None,
        exploration_epsilon: float | None = None,
        baseline_provider_id: str | None = None,
        allowed_providers: Iterable[str] | None = None,
        allowed_models: Iterable[str] | None = None,
        cfg: Settings | None = None,
        rng: random.Random | None = None,
    ) -> None:
        c = cfg or settings
        self.ewma_alpha: float = (
            c.router_ewma_alpha if ewma_alpha is None else ewma_alpha
        )
        self.latency_weight: float = (
            c.router_latency_weight if latency_weight is None else latency_weight
        )
        self.failure_penalty_usd: float = (
            c.router_failure_penalty_usd
            if failure_penalty_usd is None
            else failure_penalty_usd
        )
        self.exploration_epsilon: float = (
            c.router_exploration_epsilon
            if exploration_epsilon is None
            else exploration_epsilon
        )
        self.baseline_provider_id: str = (
            c.default_baseline_provider
            if baseline_provider_id is None
            else baseline_provider_id
        )
        self.allowed_providers: set[str] | None = (
            set(allowed_providers)
            if allowed_providers is not None
            else (set(c.allowed_providers) if c.allowed_providers else None)
        )
        self.allowed_models: list[str] = (
            list(allowed_models)
            if allowed_models is not None
            else list(c.allowed_models)
        )
        self._rng = rng or random.Random()
        self._lock = threading.RLock()

        specs = list(providers) if providers is not None else list(MOCK_PROVIDERS.values())
        if self.allowed_providers is not None:
            specs = [s for s in specs if s.id in self.allowed_providers]
        self._initial_specs: list[ProviderSpec] = specs
        self._providers: dict[str, ProviderStats] = {}
        self._path_to_id: dict[str, str] = {}
        self._total_failovers: int = 0
        self._exploration_count: int = 0
        self._init_providers()

    def _init_providers(self) -> None:
        self._providers.clear()
        self._path_to_id.clear()
        for spec in self._initial_specs:
            self._providers[spec.id] = ProviderStats(
                provider_id=spec.id,
                name=spec.name,
                path=spec.path,
                ewma_cost_usd=spec.price_usd,
                ewma_latency_ms=spec.latency_ms,
                ewma_error_rate=0.0,
            )
            self._path_to_id[spec.path] = spec.id

    def get_provider_by_path(self, path: str) -> ProviderStats | None:
        with self._lock:
            pid = self._path_to_id.get(path)
            return self._providers.get(pid) if pid else None

    def get_provider(self, provider_id: str) -> ProviderStats | None:
        with self._lock:
            return self._providers.get(provider_id)

    def has_provider_path(self, path: str) -> bool:
        with self._lock:
            return path in self._path_to_id

    @property
    def baseline_cost_usd(self) -> float:
        with self._lock:
            base = self._providers.get(self.baseline_provider_id)
            if base is not None:
                return base.ewma_cost_usd
            if self._providers:
                return max(p.ewma_cost_usd for p in self._providers.values())
            return 0.0

    def score(self, stats: ProviderStats) -> float:
        """Compute Score_i = Cost_i + lambda * Expected_Latency_i + Failure_Penalty_i."""
        return (
            stats.ewma_cost_usd
            + (self.latency_weight * stats.ewma_latency_ms)
            + (self.failure_penalty_usd * stats.ewma_error_rate)
        )

    def select_candidates(
        self,
        *,
        exclude: set[str] | None = None,
        preferred_first: str | None = None,
        allow_explore: bool = True,
    ) -> tuple[list[ProviderStats], bool]:
        """Return an ordered failover list of candidate providers and an exploration flag.

        - If `preferred_first` is specified (e.g. direct call to `/provider-a`),
          that provider is tried first and remaining providers are ordered by score
          as immediate failover backups.
        - Otherwise, cold-start unprobed providers are sampled first, and after warmup
          epsilon-greedy exploration (default 5%) occasionally promotes an alternative
          provider to index 0 so the router stays adaptive.
        """
        excluded = exclude or set()
        with self._lock:
            pool = [
                p
                for pid, p in self._providers.items()
                if pid not in excluded
                and (self.allowed_providers is None or pid in self.allowed_providers)
            ]
            if not pool:
                return [], False

            ranked = sorted(pool, key=lambda p: (self.score(p), p.provider_id))

            if preferred_first and preferred_first in self._providers and preferred_first not in excluded:
                primary = self._providers[preferred_first]
                backups = [p for p in ranked if p.provider_id != preferred_first]
                return [primary] + backups, False

            explored = False
            if allow_explore and len(ranked) > 1:
                unprobed = [p for p in ranked if p.requests == 0]
                if unprobed:
                    chosen = unprobed[0]
                    ranked = [chosen] + [
                        p for p in ranked if p.provider_id != chosen.provider_id
                    ]
                    explored = True
                    self._exploration_count += 1
                elif self._rng.random() < self.exploration_epsilon:
                    alt = self._rng.choice(ranked[1:])
                    ranked = [alt] + [
                        p for p in ranked if p.provider_id != alt.provider_id
                    ]
                    explored = True
                    self._exploration_count += 1

            return ranked, explored

    def select_model(
        self,
        requested_model: str,
        *,
        candidate_models: Iterable[str] | None = None,
        shadow_mode: bool = False,
    ) -> str:
        """Select a target LLM model strictly within `allowed_models`.

        - In shadow mode, never alters the requested model.
        - In active mode, never routes to any model outside `allowed_models`.
        """
        if shadow_mode or not self.allowed_models:
            return requested_model

        allowed_set = set(self.allowed_models)
        if candidate_models is not None:
            valid = [m for m in candidate_models if m in allowed_set]
            if valid:
                return valid[0]

        if requested_model in allowed_set:
            return requested_model
        return self.allowed_models[0]

    def record_outcome(
        self,
        provider_id: str,
        *,
        success: bool,
        cost_usd: float | None = None,
        latency_ms: float | None = None,
        is_failover_target: bool = False,
    ) -> None:
        """Update live EWMA cost, latency, and error rate after an upstream attempt."""
        with self._lock:
            p = self._providers.get(provider_id)
            if p is None:
                return

            alpha = self.ewma_alpha
            err_obs = 0.0 if success else 1.0

            if p.requests == 0:
                p.ewma_error_rate = err_obs
                if latency_ms is not None and latency_ms >= 0.0:
                    p.ewma_latency_ms = latency_ms
                if cost_usd is not None and cost_usd > 0.0:
                    p.ewma_cost_usd = cost_usd
            else:
                p.ewma_error_rate = (alpha * err_obs) + (
                    (1.0 - alpha) * p.ewma_error_rate
                )
                if latency_ms is not None and latency_ms >= 0.0:
                    p.ewma_latency_ms = (alpha * latency_ms) + (
                        (1.0 - alpha) * p.ewma_latency_ms
                    )
                if cost_usd is not None and cost_usd > 0.0:
                    p.ewma_cost_usd = (alpha * cost_usd) + (
                        (1.0 - alpha) * p.ewma_cost_usd
                    )

            p.requests += 1
            if success:
                p.successes += 1
                p.wins += 1
                if is_failover_target:
                    p.failovers_to += 1
            else:
                p.failures += 1
            p.last_updated = time.time()

    def record_failover(self, from_provider_id: str) -> None:
        """Increment failover counters when a provider fails and triggers retry."""
        with self._lock:
            self._total_failovers += 1
            p = self._providers.get(from_provider_id)
            if p is not None:
                p.failovers_from += 1

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            total_wins = sum(p.wins for p in self._providers.values())
            ranked = sorted(
                self._providers.values(),
                key=lambda p: (self.score(p), p.provider_id),
            )
            best_id = ranked[0].provider_id if ranked else None

            providers_out: dict[str, Any] = {}
            win_rates: dict[str, float] = {}
            for p in ranked:
                win_rate = round((p.wins / total_wins) * 100.0, 2) if total_wins > 0 else 0.0
                win_rates[p.provider_id] = win_rate
                providers_out[p.provider_id] = {
                    "id": p.provider_id,
                    "name": p.name,
                    "path": p.path,
                    "score": round(self.score(p), 6),
                    "ewma_cost_usd": round(p.ewma_cost_usd, 6),
                    "ewma_latency_ms": round(p.ewma_latency_ms, 2),
                    "ewma_error_rate": round(p.ewma_error_rate, 4),
                    "requests": p.requests,
                    "successes": p.successes,
                    "failures": p.failures,
                    "wins": p.wins,
                    "win_rate_pct": win_rate,
                    "failovers_from": p.failovers_from,
                    "failovers_to": p.failovers_to,
                }

            return {
                "best_provider": best_id,
                "baseline_provider": self.baseline_provider_id,
                "baseline_cost_usd": round(self.baseline_cost_usd, 6),
                "total_wins": total_wins,
                "total_failovers": self._total_failovers,
                "exploration_count": self._exploration_count,
                "params": {
                    "ewma_alpha": self.ewma_alpha,
                    "latency_weight": self.latency_weight,
                    "failure_penalty_usd": self.failure_penalty_usd,
                    "exploration_epsilon": self.exploration_epsilon,
                },
                "win_rates": win_rates,
                "providers": providers_out,
            }

    def reset(self) -> None:
        with self._lock:
            self._total_failovers = 0
            self._exploration_count = 0
            self._init_providers()
