"""Pre-signing Spend Firewall and Hash-Based Loop Circuit-Breaker for argus.

Enforces:
  1. Hash-based loop circuit-breaker: blocks > `loop_max_repeats` (default 3)
     identical normalized `(agent_id, path, payload)` calls within
     `loop_window_seconds` (default 60s), with an `ALLOW_REPEAT_PATHS` exemption.
  2. Budget caps (thread-safe with atomic reserve -> settle/release):
     - Per-call cap (`max_cost_per_call_usd`)
     - Per-task cap (`max_cost_per_task_usd`)
     - Per-agent cap (`max_cost_per_agent_usd`)
     - Per-agent velocity cap (`velocity_cap_usd_per_min`)
  3. Worst-case `max_tokens` pre-check helper for OpenAI-style LLM calls.
  4. `SHADOW_MODE` toggle: evaluates all rules and flags `shadow_would_block`
     without blocking or stopping the request.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Iterable

from config import DEFAULT_LLM_MODEL, Settings, calculate_llm_cost_usd, settings


_EPS = 1e-9


def normalize_path(path: str) -> str:
    """Normalize URL paths (ensure leading slash, strip trailing slash unless root)."""
    cleaned = "/" + path.lstrip("/")
    if len(cleaned) > 1 and cleaned.endswith("/"):
        cleaned = cleaned.rstrip("/")
    return cleaned


def normalize_payload(
    raw_body: bytes = b"",
    query_params: dict[str, Any] | None = None,
) -> str:
    """Canonicalize JSON/text bodies and query params for deterministic hashing."""
    body_part = ""
    if raw_body:
        try:
            parsed = json.loads(raw_body)
            body_part = json.dumps(
                parsed, sort_keys=True, separators=(",", ":"), ensure_ascii=False
            )
        except (json.JSONDecodeError, UnicodeDecodeError):
            body_part = raw_body.decode("utf-8", errors="replace").strip()

    query_part = ""
    if query_params:
        sorted_items = sorted((str(k), str(v)) for k, v in query_params.items())
        query_part = json.dumps(sorted_items, separators=(",", ":"))

    return f"q={query_part}|b={body_part}"


def compute_call_hash(
    agent_id: str,
    path: str,
    raw_body: bytes = b"",
    query_params: dict[str, Any] | None = None,
) -> str:
    """Compute SHA-256 hash of `(agent_id, normalized_path, normalized_payload)`."""
    norm_path = normalize_path(path)
    norm_payload = normalize_payload(raw_body, query_params)
    material = f"{agent_id}|{norm_path}|{norm_payload}".encode("utf-8")
    return hashlib.sha256(material).hexdigest()


def _message_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return " ".join(parts)
    return str(content)


def estimate_llm_worst_case(
    body: dict[str, Any],
    default_max_tokens: int = 1024,
) -> tuple[str, int, int, float]:
    """Estimate worst-case LLM call cost using `max_tokens` before forwarding.

    Returns `(model, est_prompt_tokens, worst_case_completion_tokens, worst_case_cost_usd)`.
    """
    model = str(body.get("model") or DEFAULT_LLM_MODEL)
    messages = body.get("messages") or []

    est_prompt_tokens = 3
    if isinstance(messages, list):
        for msg in messages:
            if isinstance(msg, dict):
                text = _message_text(msg.get("content")).strip()
                toks = max(1, math.ceil(len(text) / 4)) if text else 1
                est_prompt_tokens += 4 + toks

    raw_max = body.get("max_tokens")
    if raw_max is None:
        raw_max = body.get("max_completion_tokens")
    try:
        max_tokens = int(raw_max) if raw_max is not None else default_max_tokens
    except (TypeError, ValueError):
        max_tokens = default_max_tokens
    max_tokens = max(1, max_tokens)

    worst_case_cost = calculate_llm_cost_usd(model, est_prompt_tokens, max_tokens)
    return model, est_prompt_tokens, max_tokens, worst_case_cost


@dataclass
class FirewallDecision:
    allowed: bool
    blocked: bool = False
    shadow_would_block: bool = False
    status_code: int = 200
    reason: str | None = None
    detail: str = ""
    call_hash: str = ""
    estimated_cost_usd: float = 0.0
    cap_usd: float | None = None
    reservation_id: str | None = None

    @property
    def decision_label(self) -> str:
        if self.blocked:
            return "block"
        if self.shadow_would_block:
            return "shadow_would_block"
        return "allow"


@dataclass
class _Reservation:
    reservation_id: str
    agent_id: str
    task_id: str
    amount_usd: float
    created_monotonic: float


@dataclass
class FirewallStats:
    total_checks: int = 0
    allowed_count: int = 0
    blocked_count: int = 0
    shadow_would_block_count: int = 0
    blocked_by_reason: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    shadow_by_reason: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    blocked_savings_usd: float = 0.0
    shadow_potential_savings_usd: float = 0.0
    total_settled_spend_usd: float = 0.0


class SpendFirewall:
    """Thread-safe in-memory pre-signing spend firewall and loop circuit-breaker."""

    def __init__(
        self,
        *,
        shadow_mode: bool | None = None,
        max_cost_per_call_usd: float | None = None,
        max_cost_per_task_usd: float | None = None,
        max_cost_per_agent_usd: float | None = None,
        velocity_cap_usd_per_min: float | None = None,
        loop_max_repeats: int | None = None,
        loop_window_seconds: int | None = None,
        allow_repeat_paths: Iterable[str] | None = None,
        cfg: Settings | None = None,
    ) -> None:
        c = cfg or settings
        self.shadow_mode: bool = (
            c.shadow_mode if shadow_mode is None else shadow_mode
        )
        self.max_cost_per_call_usd: float = (
            c.max_cost_per_call_usd
            if max_cost_per_call_usd is None
            else max_cost_per_call_usd
        )
        self.max_cost_per_task_usd: float = (
            c.max_cost_per_task_usd
            if max_cost_per_task_usd is None
            else max_cost_per_task_usd
        )
        self.max_cost_per_agent_usd: float = (
            c.max_cost_per_agent_usd
            if max_cost_per_agent_usd is None
            else max_cost_per_agent_usd
        )
        self.velocity_cap_usd_per_min: float = (
            c.velocity_cap_usd_per_min
            if velocity_cap_usd_per_min is None
            else velocity_cap_usd_per_min
        )
        self.loop_max_repeats: int = (
            c.loop_max_repeats if loop_max_repeats is None else loop_max_repeats
        )
        self.loop_window_seconds: int = (
            c.loop_window_seconds
            if loop_window_seconds is None
            else loop_window_seconds
        )

        raw_exempt = (
            c.allow_repeat_paths if allow_repeat_paths is None else allow_repeat_paths
        )
        self._exact_exempt_paths: set[str] = set()
        self._prefix_exempt_paths: list[str] = []
        self.set_allow_repeat_paths(raw_exempt)

        self._lock = threading.RLock()
        self._loop_windows: dict[str, deque[float]] = defaultdict(deque)
        self._task_spend: dict[str, float] = defaultdict(float)
        self._agent_spend: dict[str, float] = defaultdict(float)
        self._reserved_task_spend: dict[str, float] = defaultdict(float)
        self._reserved_agent_spend: dict[str, float] = defaultdict(float)
        self._reservations: dict[str, _Reservation] = {}
        self._agent_velocity: dict[str, deque[tuple[float, float]]] = defaultdict(deque)
        self.stats = FirewallStats()

    def set_allow_repeat_paths(self, paths: Iterable[str]) -> None:
        exact: set[str] = set()
        prefixes: list[str] = []
        for p in paths:
            p_clean = p.strip()
            if not p_clean:
                continue
            if p_clean.endswith("*"):
                prefixes.append(normalize_path(p_clean[:-1]))
            else:
                exact.add(normalize_path(p_clean))
        self._exact_exempt_paths = exact
        self._prefix_exempt_paths = prefixes

    @property
    def allow_repeat_paths(self) -> list[str]:
        return sorted(self._exact_exempt_paths) + [
            f"{p}*" for p in sorted(self._prefix_exempt_paths)
        ]

    def is_repeat_exempt(self, path: str) -> bool:
        norm = normalize_path(path)
        if norm in self._exact_exempt_paths:
            return True
        return any(norm.startswith(prefix) for prefix in self._prefix_exempt_paths)

    def check_loop(
        self,
        *,
        agent_id: str,
        path: str,
        raw_body: bytes = b"",
        query_params: dict[str, Any] | None = None,
        estimated_cost_usd: float = 0.0,
        now: float | None = None,
    ) -> FirewallDecision:
        """Evaluate the hash-based loop circuit-breaker before upstream calls."""
        call_hash = compute_call_hash(agent_id, path, raw_body, query_params)
        if self.is_repeat_exempt(path):
            return FirewallDecision(
                allowed=True,
                call_hash=call_hash,
                estimated_cost_usd=estimated_cost_usd,
            )

        ts = time.monotonic() if now is None else now
        cutoff = ts - self.loop_window_seconds

        with self._lock:
            dq = self._loop_windows[call_hash]
            while dq and dq[0] < cutoff:
                dq.popleft()

            if len(dq) >= self.loop_max_repeats:
                # Keep tracking ongoing loop activity in the sliding window so
                # long loops (> loop_window_seconds) never slip through after 60s.
                dq.append(ts)
                detail = (
                    f"Identical call repeated > {self.loop_max_repeats} times "
                    f"within {self.loop_window_seconds}s for agent '{agent_id}' on '{path}'."
                )
                if self.shadow_mode:
                    self.stats.shadow_would_block_count += 1
                    self.stats.shadow_by_reason["ARGUS_LOOP_BLOCKED"] += 1
                    self.stats.shadow_potential_savings_usd += estimated_cost_usd
                    return FirewallDecision(
                        allowed=True,
                        blocked=False,
                        shadow_would_block=True,
                        status_code=429,
                        reason="ARGUS_LOOP_BLOCKED",
                        detail=detail,
                        call_hash=call_hash,
                        estimated_cost_usd=estimated_cost_usd,
                    )

                self.stats.total_checks += 1
                self.stats.blocked_count += 1
                self.stats.blocked_by_reason["ARGUS_LOOP_BLOCKED"] += 1
                self.stats.blocked_savings_usd += estimated_cost_usd
                return FirewallDecision(
                    allowed=False,
                    blocked=True,
                    shadow_would_block=False,
                    status_code=429,
                    reason="ARGUS_LOOP_BLOCKED",
                    detail=detail,
                    call_hash=call_hash,
                    estimated_cost_usd=estimated_cost_usd,
                )

            dq.append(ts)
            return FirewallDecision(
                allowed=True,
                call_hash=call_hash,
                estimated_cost_usd=estimated_cost_usd,
            )

    def _create_reservation_locked(
        self, agent_id: str, task_id: str, amount_usd: float, now: float
    ) -> str:
        res_id = uuid.uuid4().hex
        self._reservations[res_id] = _Reservation(
            reservation_id=res_id,
            agent_id=agent_id,
            task_id=task_id,
            amount_usd=amount_usd,
            created_monotonic=now,
        )
        self._reserved_task_spend[task_id] += amount_usd
        self._reserved_agent_spend[agent_id] += amount_usd
        return res_id

    def check_and_reserve_budget(
        self,
        *,
        agent_id: str,
        task_id: str,
        estimated_cost_usd: float,
        call_hash: str = "",
        now: float | None = None,
    ) -> FirewallDecision:
        """Check per-call, per-task, per-agent, and velocity caps and reserve spend."""
        cost = max(0.0, float(estimated_cost_usd))
        ts = time.monotonic() if now is None else now
        vel_cutoff = ts - 60.0

        with self._lock:
            self.stats.total_checks += 1

            # Prune sliding 60s velocity window
            vel_dq = self._agent_velocity[agent_id]
            while vel_dq and vel_dq[0][0] < vel_cutoff:
                vel_dq.popleft()
            recent_velocity_spend = sum(amt for _, amt in vel_dq)

            current_task_spend = (
                self._task_spend[task_id] + self._reserved_task_spend[task_id]
            )
            current_agent_spend = (
                self._agent_spend[agent_id] + self._reserved_agent_spend[agent_id]
            )
            current_velocity_spend = (
                recent_velocity_spend + self._reserved_agent_spend[agent_id]
            )

            violation: tuple[int, str, str, float] | None = None

            if cost > self.max_cost_per_call_usd + _EPS:
                violation = (
                    403,
                    "PER_CALL_CAP_EXCEEDED",
                    (
                        f"Estimated call cost ${cost:.4f} exceeds per-call cap "
                        f"${self.max_cost_per_call_usd:.4f}."
                    ),
                    self.max_cost_per_call_usd,
                )
            elif current_task_spend + cost > self.max_cost_per_task_usd + _EPS:
                violation = (
                    403,
                    "PER_TASK_CAP_EXCEEDED",
                    (
                        f"Task '{task_id}' spend ${current_task_spend:.4f} + "
                        f"${cost:.4f} exceeds per-task cap "
                        f"${self.max_cost_per_task_usd:.4f}."
                    ),
                    self.max_cost_per_task_usd,
                )
            elif current_agent_spend + cost > self.max_cost_per_agent_usd + _EPS:
                violation = (
                    403,
                    "PER_AGENT_CAP_EXCEEDED",
                    (
                        f"Agent '{agent_id}' spend ${current_agent_spend:.4f} + "
                        f"${cost:.4f} exceeds per-agent cap "
                        f"${self.max_cost_per_agent_usd:.4f}."
                    ),
                    self.max_cost_per_agent_usd,
                )
            elif current_velocity_spend + cost > self.velocity_cap_usd_per_min + _EPS:
                violation = (
                    429,
                    "VELOCITY_CAP_EXCEEDED",
                    (
                        f"Agent '{agent_id}' 60s velocity spend "
                        f"${current_velocity_spend:.4f} + ${cost:.4f} exceeds cap "
                        f"${self.velocity_cap_usd_per_min:.4f}/min."
                    ),
                    self.velocity_cap_usd_per_min,
                )

            if violation is not None:
                status_code, reason, detail, cap_usd = violation
                if self.shadow_mode:
                    res_id = self._create_reservation_locked(agent_id, task_id, cost, ts)
                    self.stats.shadow_would_block_count += 1
                    self.stats.shadow_by_reason[reason] += 1
                    self.stats.shadow_potential_savings_usd += cost
                    return FirewallDecision(
                        allowed=True,
                        blocked=False,
                        shadow_would_block=True,
                        status_code=status_code,
                        reason=reason,
                        detail=detail,
                        call_hash=call_hash,
                        estimated_cost_usd=cost,
                        cap_usd=cap_usd,
                        reservation_id=res_id,
                    )

                self.stats.blocked_count += 1
                self.stats.blocked_by_reason[reason] += 1
                self.stats.blocked_savings_usd += cost
                return FirewallDecision(
                    allowed=False,
                    blocked=True,
                    shadow_would_block=False,
                    status_code=status_code,
                    reason=reason,
                    detail=detail,
                    call_hash=call_hash,
                    estimated_cost_usd=cost,
                    cap_usd=cap_usd,
                )

            res_id = self._create_reservation_locked(agent_id, task_id, cost, ts)
            self.stats.allowed_count += 1
            return FirewallDecision(
                allowed=True,
                blocked=False,
                shadow_would_block=False,
                status_code=200,
                call_hash=call_hash,
                estimated_cost_usd=cost,
                reservation_id=res_id,
            )

    def settle(
        self,
        reservation_id: str | None,
        actual_cost_usd: float,
        now: float | None = None,
    ) -> None:
        """Replace a spend reservation with the actual settled cost."""
        if not reservation_id:
            return
        actual = max(0.0, float(actual_cost_usd))
        ts = time.monotonic() if now is None else now

        with self._lock:
            res = self._reservations.pop(reservation_id, None)
            if res is None:
                return
            self._reserved_task_spend[res.task_id] = max(
                0.0, self._reserved_task_spend[res.task_id] - res.amount_usd
            )
            self._reserved_agent_spend[res.agent_id] = max(
                0.0, self._reserved_agent_spend[res.agent_id] - res.amount_usd
            )
            if actual > 0.0:
                self._task_spend[res.task_id] += actual
                self._agent_spend[res.agent_id] += actual
                self._agent_velocity[res.agent_id].append((ts, actual))
                self.stats.total_settled_spend_usd += actual

    def release(self, reservation_id: str | None) -> None:
        """Release a spend reservation without recording spend (e.g. upstream failure)."""
        self.settle(reservation_id, 0.0)

    def get_task_spend(self, task_id: str) -> float:
        with self._lock:
            return round(self._task_spend[task_id], 6)

    def get_agent_spend(self, agent_id: str) -> float:
        with self._lock:
            return round(self._agent_spend[agent_id], 6)

    def get_summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "shadow_mode": self.shadow_mode,
                "caps": {
                    "max_cost_per_call_usd": self.max_cost_per_call_usd,
                    "max_cost_per_task_usd": self.max_cost_per_task_usd,
                    "max_cost_per_agent_usd": self.max_cost_per_agent_usd,
                    "velocity_cap_usd_per_min": self.velocity_cap_usd_per_min,
                    "loop_max_repeats": self.loop_max_repeats,
                    "loop_window_seconds": self.loop_window_seconds,
                    "allow_repeat_paths": self.allow_repeat_paths,
                },
                "total_checks": self.stats.total_checks,
                "allowed_count": self.stats.allowed_count,
                "blocked_count": self.stats.blocked_count,
                "shadow_would_block_count": self.stats.shadow_would_block_count,
                "blocked_by_reason": dict(self.stats.blocked_by_reason),
                "shadow_by_reason": dict(self.stats.shadow_by_reason),
                "blocked_savings_usd": round(self.stats.blocked_savings_usd, 6),
                "shadow_potential_savings_usd": round(
                    self.stats.shadow_potential_savings_usd, 6
                ),
                "total_settled_spend_usd": round(
                    self.stats.total_settled_spend_usd, 6
                ),
            }

    def reset(self) -> None:
        with self._lock:
            self._loop_windows.clear()
            self._task_spend.clear()
            self._agent_spend.clear()
            self._reserved_task_spend.clear()
            self._reserved_agent_spend.clear()
            self._reservations.clear()
            self._agent_velocity.clear()
            self.stats = FirewallStats()
