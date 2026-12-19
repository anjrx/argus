"""argus Proof-of-Value Audit Report Generator (Live Log & Offline Replay).

Generates customer-ready Markdown and/or JSON Proof-of-Value reports from:
  1. Direct argus shadow-mode (or active-mode) logs (`logs/calls.jsonl`).
  2. External customer request logs via `--replay` (OpenAI, httpx, LangChain,
     LiteLLM, or custom JSONL/JSON arrays), replayed offline through argus's
     real `SpendFirewall` and `SmartRouter` in shadow mode.

Minimal external log schema for `--replay`:
  Each record (JSONL line or JSON array element) should include:
    - timestamp  : `ts` | `timestamp` | `created` | `created_at` (epoch s/ms or ISO-8601)
    - session    : `agent_id` | `session_id` | `user_id` | `run_id` | `thread_id`
    - endpoint   : `path` | `endpoint` | `url`
    - payload    : `payload_hash` OR `payload` | `body` | `messages` | `prompt` | `query`
    - cost/model : `cost_usd` | `cost` (or `model` + `usage`/`prompt_tokens`+`completion_tokens`)
    - optional   : `task_id`, `method`, `status_code`, `latency_ms`, `is_legitimate`

Usage:
    # From argus shadow-mode log
    .venv/bin/python scripts/audit_report.py --input logs/calls.jsonl --out-dir reports --format both

    # Offline replay of externally exported customer logs
    .venv/bin/python scripts/audit_report.py --replay --input customer_logs.jsonl --out-dir reports --format both
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

# Ensure project root is importable when executed as `python scripts/audit_report.py`
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config import LLM_MODEL_PRICING, MOCK_PROVIDERS, Settings, calculate_llm_cost_usd, settings
from proxy.firewall import SpendFirewall, compute_call_hash, normalize_path
from proxy.router import SmartRouter
from proxy.telemetry import percentile

INSUFFICIENT_DATA = "insufficient data"

_MOCK_PROVIDER_IDS = frozenset(MOCK_PROVIDERS.keys())
_MOCK_PATHS = frozenset({"/provider-a", "/provider-b", "/provider-c", "/smart"})
_MOCK_AGENT_PREFIXES = ("normal-", "runaway-", "bot-loop", "bench-")


# ---------------------------------------------------------------------------
# Timestamp, parsing, and external schema mapping helpers
# ---------------------------------------------------------------------------


def _parse_timestamp(raw: Any) -> float | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        # Heuristic: epoch milliseconds (> year 2286 in seconds, or > 1e12)
        if val > 1e12:
            val /= 1000.0
        return val
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return None
        try:
            val = float(s)
            return val / 1000.0 if val > 1e12 else val
        except ValueError:
            pass
        try:
            if s.endswith("Z"):
                s = s[:-1] + "+00:00"
            return datetime.fromisoformat(s).timestamp()
        except ValueError:
            return None
    return None


def _iso_utc(ts: float | None) -> str | None:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def _extract_path(raw: Any) -> str:
    if not raw:
        return "/unknown"
    s = str(raw).strip()
    if "://" in s:
        parsed = urlparse(s)
        return normalize_path(parsed.path or "/")
    return normalize_path(s.split("?", 1)[0])


def _extract_tokens(rec: dict[str, Any]) -> tuple[int | None, int | None, int | None]:
    usage = rec.get("usage")
    if isinstance(usage, dict):
        pt = usage.get("prompt_tokens", usage.get("input_tokens"))
        ct = usage.get("completion_tokens", usage.get("output_tokens"))
        tt = usage.get("total_tokens")
    else:
        pt = rec.get("prompt_tokens", rec.get("input_tokens"))
        ct = rec.get("completion_tokens", rec.get("output_tokens"))
        tt = rec.get("total_tokens")

    p_int = int(pt) if pt is not None else None
    c_int = int(ct) if ct is not None else None
    t_int = int(tt) if tt is not None else (
        (p_int + c_int) if (p_int is not None and c_int is not None) else None
    )
    return p_int, c_int, t_int


def _extract_ground_truth(rec: dict[str, Any]) -> bool | None:
    """Return True if labeled legitimate/useful, False if labeled unwanted/runaway, else None."""
    for key in ("is_legitimate", "expected_allow"):
        if key in rec and rec[key] is not None:
            val = rec[key]
            if isinstance(val, bool):
                return val
            if isinstance(val, str):
                low = val.strip().lower()
                if low in {"true", "1", "yes", "legitimate", "allow", "normal"}:
                    return True
                if low in {"false", "0", "no", "runaway", "loop", "block", "unwanted"}:
                    return False

    gt = rec.get("ground_truth")
    if gt is not None:
        if isinstance(gt, bool):
            return gt
        low = str(gt).strip().lower()
        if low in {"legitimate", "useful", "normal", "allow", "true"}:
            return True
        if low in {"runaway", "loop", "waste", "block", "false", "unwanted"}:
            return False
    return None


def _load_records(path: Path) -> tuple[list[dict[str, Any]], int]:
    """Load records from JSONL or a JSON array. Returns `(records, malformed_count)`."""
    raw_text = path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return [], 0

    if raw_text.startswith("["):
        parsed = json.loads(raw_text)
        if not isinstance(parsed, list):
            raise ValueError(f"Expected JSON array or JSONL in {path}")
        valid = [r for r in parsed if isinstance(r, dict)]
        return valid, len(parsed) - len(valid)

    records: list[dict[str, Any]] = []
    malformed = 0
    for line in raw_text.splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                records.append(obj)
            else:
                malformed += 1
        except json.JSONDecodeError:
            malformed += 1
    return records, malformed


def map_external_record(rec: dict[str, Any], idx: int) -> dict[str, Any]:
    """Map an external OpenAI/httpx/LangChain-style log record to a normalized replay event."""
    ts = None
    for k in ("ts", "timestamp", "created", "created_at", "time", "date"):
        if k in rec:
            ts = _parse_timestamp(rec[k])
            if ts is not None:
                break
    if ts is None:
        # Preserve sequential ordering with 1s spacing if timestamps are omitted
        ts = float(idx)

    agent_id = None
    for k in ("agent_id", "session_id", "session", "user", "user_id", "thread_id", "run_id"):
        if rec.get(k):
            agent_id = str(rec[k])
            break
    agent_id = agent_id or "default-agent"

    task_id = None
    for k in ("task_id", "trace_id", "workflow_id", "conversation_id", "run_id"):
        if rec.get(k):
            task_id = str(rec[k])
            break
    task_id = task_id or agent_id

    raw_endpoint = (
        rec.get("path")
        or rec.get("endpoint")
        or rec.get("url")
        or rec.get("route")
        or rec.get("api_path")
        or ("/v1/chat/completions" if rec.get("model") else "/unknown")
    )
    path = _extract_path(raw_endpoint)
    method = str(rec.get("method") or rec.get("http_method") or "POST").upper()

    model = rec.get("model") or rec.get("model_name") or rec.get("engine")
    provider = rec.get("provider") or model or path.lstrip("/") or "unknown"

    prompt_tokens, completion_tokens, total_tokens = _extract_tokens(rec)

    # Extract cost strictly from log or known model rate card (never invent unknown prices)
    cost_usd: float | None = None
    cost_source = "missing"
    for k in ("actual_cost_usd", "cost_usd", "cost", "total_cost_usd", "price_usd", "spend_usd"):
        if rec.get(k) is not None:
            try:
                cost_usd = float(rec[k])
                cost_source = "logged"
                break
            except (TypeError, ValueError):
                pass

    if cost_usd is None and model and prompt_tokens is not None and completion_tokens is not None:
        if str(model) in LLM_MODEL_PRICING:
            cost_usd = calculate_llm_cost_usd(str(model), prompt_tokens, completion_tokens)
            cost_source = "pricing_table"

    # Build deterministic payload bytes for firewall hashing
    raw_body = b""
    explicit_hash = rec.get("payload_hash")
    if not explicit_hash:
        payload_obj: Any = None
        for k in ("payload", "body", "request_body", "request", "messages", "prompt", "input", "query"):
            if k in rec and rec[k] is not None:
                payload_obj = rec[k]
                break
        if payload_obj is None and model:
            payload_obj = {"model": model}
        elif isinstance(payload_obj, dict) and model and "model" not in payload_obj:
            payload_obj = {**payload_obj, "model": model}
        elif isinstance(payload_obj, list) and model:
            payload_obj = {"model": model, "messages": payload_obj}

        if isinstance(payload_obj, (dict, list)):
            raw_body = json.dumps(payload_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
        elif payload_obj is not None:
            raw_body = str(payload_obj).encode("utf-8")

    status_code = 200
    for k in ("status_code", "status", "http_status"):
        if rec.get(k) is not None:
            try:
                status_code = int(rec[k])
                break
            except (TypeError, ValueError):
                pass

    latency_ms = None
    for k in ("latency_ms", "upstream_latency_ms", "duration_ms", "elapsed_ms", "response_time_ms"):
        if rec.get(k) is not None:
            try:
                latency_ms = float(rec[k])
                break
            except (TypeError, ValueError):
                pass

    call_type = "llm" if (model or "chat/completions" in path or "completions" in path) else "external_api"
    if path in _MOCK_PATHS or str(provider) in _MOCK_PROVIDER_IDS:
        call_type = "x402"

    return {
        "seq": idx + 1,
        "ts": ts,
        "ts_iso": _iso_utc(ts),
        "agent_id": agent_id,
        "task_id": task_id,
        "method": method,
        "path": path,
        "call_type": call_type,
        "provider": str(provider),
        "model": str(model) if model else None,
        "raw_body": raw_body,
        "explicit_hash": str(explicit_hash) if explicit_hash else None,
        "cost_usd": cost_usd,
        "cost_source": cost_source,
        "status_code": status_code,
        "upstream_latency_ms": latency_ms,
        "usage": (
            {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
            }
            if prompt_tokens is not None or completion_tokens is not None
            else None
        ),
        "ground_truth": _extract_ground_truth(rec),
        "synthetic_hint": bool(rec.get("synthetic", False)),
    }


def replay_external_records(
    raw_records: list[dict[str, Any]],
    *,
    firewall: SpendFirewall,
    router: SmartRouter,
) -> list[dict[str, Any]]:
    """Replay external logs chronologically through SpendFirewall + SmartRouter in shadow mode."""
    firewall.shadow_mode = True
    mapped = [map_external_record(r, i) for i, r in enumerate(raw_records)]
    mapped.sort(key=lambda r: (r["ts"], r["seq"]))

    replayed: list[dict[str, Any]] = []
    for seq_idx, ev in enumerate(mapped, start=1):
        ts = ev["ts"]
        cost = ev["cost_usd"]
        eval_cost = cost if cost is not None else 0.0

        # Use explicit payload_hash if provided, otherwise exact firewall normalization hash
        if ev["explicit_hash"]:
            # Feed the explicit hash as raw_body so SpendFirewall hashes deterministically
            loop_body = ev["explicit_hash"].encode("utf-8")
        else:
            loop_body = ev["raw_body"]

        loop_dec = firewall.check_loop(
            agent_id=ev["agent_id"],
            path=ev["path"],
            raw_body=loop_body,
            estimated_cost_usd=eval_cost,
            now=ts,
        )

        budget_dec = None
        if cost is not None:
            budget_dec = firewall.check_and_reserve_budget(
                agent_id=ev["agent_id"],
                task_id=ev["task_id"],
                estimated_cost_usd=eval_cost,
                call_hash=loop_dec.call_hash,
                now=ts,
            )
            if 200 <= ev["status_code"] < 400:
                firewall.settle(budget_dec.reservation_id, eval_cost, now=ts)
            else:
                firewall.release(budget_dec.reservation_id)

        shadow_reasons: list[str] = []
        if loop_dec.shadow_would_block and loop_dec.reason:
            shadow_reasons.append(loop_dec.reason)
        if budget_dec is not None and budget_dec.shadow_would_block and budget_dec.reason:
            shadow_reasons.append(budget_dec.reason)

        decision = "shadow_would_block" if shadow_reasons else "allow"
        primary_reason = shadow_reasons[0] if shadow_reasons else None

        # Counterfactual routing simulation ONLY when the call matches a known competing provider pool
        naive_cost_usd: float | None = None
        routed_counterfactual_cost_usd: float | None = None
        counterfactual_provider: str | None = None
        if ev["provider"] in MOCK_PROVIDERS or ev["path"] in _MOCK_PATHS:
            cands, _ = router.select_candidates(allow_explore=False)
            if cands and cost is not None:
                best = cands[0]
                counterfactual_provider = best.provider_id
                naive_cost_usd = cost
                routed_counterfactual_cost_usd = best.ewma_cost_usd
                router.record_outcome(
                    ev["provider"],
                    success=200 <= ev["status_code"] < 400,
                    cost_usd=cost,
                    latency_ms=ev["upstream_latency_ms"],
                )

        replayed.append(
            {
                "seq": seq_idx,
                "ts": ts,
                "ts_iso": ev["ts_iso"],
                "agent_id": ev["agent_id"],
                "task_id": ev["task_id"],
                "method": ev["method"],
                "path": ev["path"],
                "call_type": ev["call_type"],
                "provider": ev["provider"],
                "payload_hash": ev["explicit_hash"] or loop_dec.call_hash,
                "shadow_mode": True,
                "decision": decision,
                "block_reason": primary_reason,
                "shadow_reasons": shadow_reasons if shadow_reasons else None,
                "estimated_cost_usd": cost,
                "actual_cost_usd": cost,
                "cost_source": ev["cost_source"],
                "naive_cost_usd": naive_cost_usd,
                "counterfactual_routed_cost_usd": routed_counterfactual_cost_usd,
                "counterfactual_provider": counterfactual_provider,
                "status_code": ev["status_code"],
                "upstream_status": ev["status_code"],
                "proxy_overhead_ms": None,  # Not measurable during offline replay
                "upstream_latency_ms": ev["upstream_latency_ms"],
                "usage": ev["usage"],
                "ground_truth": ev["ground_truth"],
                "synthetic_hint": ev["synthetic_hint"],
                "replayed": True,
            }
        )

    return replayed


# ---------------------------------------------------------------------------
# Core report analyzer
# ---------------------------------------------------------------------------


def _detect_traffic_source(
    records: list[dict[str, Any]], override: str
) -> dict[str, Any]:
    if override in {"synthetic", "real"}:
        is_syn = override == "synthetic"
        return {
            "classification": "synthetic_mock" if is_syn else "real_traffic",
            "detection_method": "cli_override",
            "synthetic_record_count": len(records) if is_syn else 0,
            "indicators": [f"Explicitly marked as {override} via --traffic-source"],
        }

    indicators: set[str] = set()
    synthetic_count = 0
    for r in records:
        hit = False
        prov = str(r.get("provider") or "")
        path = str(r.get("path") or "")
        agent = str(r.get("agent_id") or "")
        if prov in _MOCK_PROVIDER_IDS:
            indicators.add(f"mock provider '{prov}'")
            hit = True
        if path in _MOCK_PATHS:
            indicators.add(f"mock endpoint '{path}'")
            hit = True
        if agent.startswith(_MOCK_AGENT_PREFIXES):
            indicators.add("simulator agent ID prefix")
            hit = True
        if path.startswith("/llm/v1/"):
            indicators.add("local mock LLM path '/llm/v1/...'")
            hit = True
        if r.get("synthetic_hint") or r.get("synthetic"):
            indicators.add("explicit synthetic flag")
            hit = True
        if hit:
            synthetic_count += 1

    if synthetic_count > 0:
        classification = (
            "synthetic_mock"
            if synthetic_count == len(records)
            else "mixed_synthetic_and_real"
        )
    else:
        classification = "unverified_external"

    return {
        "classification": classification,
        "detection_method": "auto",
        "synthetic_record_count": synthetic_count,
        "indicators": sorted(indicators),
    }


def _call_reasons(rec: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    sr = rec.get("shadow_reasons")
    if isinstance(sr, list):
        reasons.extend(str(x) for x in sr if x)
    br = rec.get("block_reason")
    if br and str(br) not in reasons:
        reasons.insert(0, str(br))
    return reasons


def _effective_wasted_cost(rec: dict[str, Any]) -> tuple[float | None, bool]:
    """Return `(wasted_usd, is_upper_bound_estimate)` for a blocked/would-block call.

    - In shadow mode, prefer `actual_cost_usd` (what was genuinely spent).
    - In active block mode (`actual_cost_usd == 0`), fall back to `estimated_cost_usd`
      (exact 402 quote for x402 calls, or worst-case `max_tokens` upper bound for LLM).
    """
    actual = rec.get("actual_cost_usd")
    est = rec.get("estimated_cost_usd")
    decision = rec.get("decision")

    if decision == "shadow_would_block":
        if actual is not None:
            return max(0.0, float(actual)), False
        if est is not None:
            return max(0.0, float(est)), True
        return None, False

    # Active block: call was prevented before upstream execution
    if est is not None:
        is_llm = rec.get("call_type") == "llm"
        return max(0.0, float(est)), is_llm
    if actual is not None:
        return max(0.0, float(actual)), False
    return None, False


def analyze_records(
    records: list[dict[str, Any]],
    *,
    input_path: str,
    replay_mode: bool,
    malformed_lines: int,
    traffic_source_override: str = "auto",
    loop_max_repeats: int = 3,
    loop_window_seconds: int = 60,
    run_id_filter: str = "all",
) -> dict[str, Any]:
    """Compute all Proof-of-Value metrics strictly from logged/replayed records."""
    # Group per-run summaries across proxy restarts (legacy records without run_id -> 'legacy')
    runs_map: dict[str, dict[str, Any]] = {}
    for r in records:
        rid = str(r.get("run_id") or "legacy")
        entry = runs_map.get(rid)
        if entry is None:
            entry = {
                "run_id": rid,
                "calls": 0,
                "shadow_calls": 0,
                "active_calls": 0,
                "spend_usd": 0.0,
                "first_ts": None,
                "last_ts": None,
            }
            runs_map[rid] = entry
        entry["calls"] += 1
        if r.get("shadow_mode") is True:
            entry["shadow_calls"] += 1
        elif r.get("shadow_mode") is False:
            entry["active_calls"] += 1
        if r.get("actual_cost_usd") is not None:
            entry["spend_usd"] += float(r["actual_cost_usd"])
        if r.get("ts") is not None:
            ts_val = float(r["ts"])
            if entry["first_ts"] is None or ts_val < entry["first_ts"]:
                entry["first_ts"] = ts_val
            if entry["last_ts"] is None or ts_val > entry["last_ts"]:
                entry["last_ts"] = ts_val

    runs_summary = [
        {
            "run_id": e["run_id"],
            "calls": e["calls"],
            "shadow_calls": e["shadow_calls"],
            "active_calls": e["active_calls"],
            "spend_usd": round(e["spend_usd"], 6),
            "first_ts_iso": _iso_utc(e["first_ts"]),
            "last_ts_iso": _iso_utc(e["last_ts"]),
        }
        for e in runs_map.values()
    ]

    total_calls = len(records)
    shadow_calls = sum(1 for r in records if r.get("shadow_mode") is True)
    active_calls = sum(1 for r in records if r.get("shadow_mode") is False)
    traffic = _detect_traffic_source(records, traffic_source_override)

    timestamps = [float(r["ts"]) for r in records if r.get("ts") is not None]
    window_start_iso = _iso_utc(min(timestamps)) if timestamps else None
    window_end_iso = _iso_utc(max(timestamps)) if timestamps else None

    # 1. Total spend observed (actual executed spend)
    spend_values = [
        float(r["actual_cost_usd"])
        for r in records
        if r.get("actual_cost_usd") is not None
    ]
    calls_with_cost = len(spend_values)
    total_spend_observed_usd: float | str = (
        round(sum(spend_values), 6) if calls_with_cost > 0 else INSUFFICIENT_DATA
    )

    # 2. Runaway loop tracking, deduplicated savings, and structural verification
    # Scope by run_id so restarts resetting seq=1 never merge unrelated runs
    seq_totals: dict[tuple[str, str, str, str, str], int] = defaultdict(int)
    loop_groups: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}

    # Sliding window verifier to check structural loop-detector integrity
    seen_windows: dict[tuple[str, str, str, str], deque[float]] = defaultdict(deque)
    structural_loop_anomalies = 0

    loop_calls_caught = 0
    loop_savings_usd = 0.0
    loop_savings_has_data = False
    loop_savings_has_upper_bound = False

    cap_only_calls_caught = 0
    cap_only_savings_usd = 0.0
    cap_only_has_data = False
    cap_only_by_reason: dict[str, int] = defaultdict(int)

    routing_savings_usd = 0.0
    routed_baseline_calls = 0
    routing_naive_total_usd = 0.0
    routing_actual_total_usd = 0.0

    overhead_samples_ms: list[float] = []
    failovers_handled = 0

    # Ground-truth false positive tracking (only when explicit labels exist)
    labeled_legitimate_total = 0
    labeled_legitimate_flagged = 0
    labeled_total = 0
    flagged_non_loop_calls: list[dict[str, Any]] = []

    for r in records:
        run_id = str(r.get("run_id") or "legacy")
        agent_id = str(r.get("agent_id") or "default-agent")
        task_id = str(r.get("task_id") or "default-task")
        path = str(r.get("path") or "/unknown")
        provider = str(r.get("provider") or "unknown")
        payload_hash = str(r.get("payload_hash") or "")
        decision = str(r.get("decision") or "allow")
        reasons = _call_reasons(r)
        is_flagged = decision in {"block", "shadow_would_block"}
        is_loop_flagged = is_flagged and ("ARGUS_LOOP_BLOCKED" in reasons)
        is_cap_only_flagged = is_flagged and not is_loop_flagged

        group_key = (run_id, agent_id, task_id, path, payload_hash)
        seq_totals[group_key] += 1

        # Structural check for loop flag (matching continuous sliding window)
        ts = float(r["ts"]) if r.get("ts") is not None else None
        win_key = (run_id, agent_id, path, payload_hash)
        dq = seen_windows[win_key]
        if ts is not None:
            cutoff = ts - loop_window_seconds
            while dq and dq[0] < cutoff:
                dq.popleft()
        if is_loop_flagged:
            if len(dq) < loop_max_repeats:
                structural_loop_anomalies += 1
            if ts is not None:
                dq.append(ts)
        else:
            if ts is not None:
                dq.append(ts)

        # Ground-truth false-positive accounting
        gt = _extract_ground_truth(r)
        if gt is not None:
            labeled_total += 1
            if gt is True:
                labeled_legitimate_total += 1
                if is_flagged:
                    labeled_legitimate_flagged += 1

        # Overhead & failovers
        if r.get("proxy_overhead_ms") is not None:
            overhead_samples_ms.append(float(r["proxy_overhead_ms"]))
        if r.get("failovers"):
            try:
                failovers_handled += int(r["failovers"])
            except (TypeError, ValueError):
                pass

        # Savings accounting (deduplicated: loop > cap > routing)
        if is_loop_flagged:
            loop_calls_caught += 1
            wasted, is_ub = _effective_wasted_cost(r)
            if wasted is not None:
                loop_savings_usd += wasted
                loop_savings_has_data = True
                loop_savings_has_upper_bound = loop_savings_has_upper_bound or is_ub

            grp = loop_groups.get(group_key)
            if grp is None:
                grp = {
                    "agent_id": agent_id,
                    "task_id": task_id,
                    "path": path,
                    "provider": provider,
                    "payload_hash_prefix": payload_hash[:12],
                    "redundant_calls_caught": 0,
                    "wasted_usd": 0.0,
                    "cost_data_available": False,
                    "first_caught_ts_iso": r.get("ts_iso"),
                    "last_caught_ts_iso": r.get("ts_iso"),
                }
                loop_groups[group_key] = grp
            grp["redundant_calls_caught"] += 1
            if wasted is not None:
                grp["wasted_usd"] += wasted
                grp["cost_data_available"] = True
            grp["last_caught_ts_iso"] = r.get("ts_iso")

        elif is_cap_only_flagged:
            cap_only_calls_caught += 1
            primary = reasons[0] if reasons else "CAP_EXCEEDED"
            cap_only_by_reason[primary] += 1
            wasted, _ = _effective_wasted_cost(r)
            if wasted is not None:
                cap_only_savings_usd += wasted
                cap_only_has_data = True
            flagged_non_loop_calls.append(
                {
                    "seq": r.get("seq"),
                    "agent_id": agent_id,
                    "task_id": task_id,
                    "path": path,
                    "reason": primary,
                    "cost_usd": round(wasted, 6) if wasted is not None else None,
                }
            )
        else:
            # Non-flagged call: compute routing savings only if a naive baseline is logged
            naive = r.get("naive_cost_usd")
            # In replay mode, compare counterfactual routed cost vs observed naive cost
            if r.get("replayed"):
                actual_or_cf = r.get("counterfactual_routed_cost_usd")
            else:
                actual_or_cf = r.get("actual_cost_usd")

            if naive is not None and actual_or_cf is not None and float(naive) > 0:
                naive_f = float(naive)
                actual_f = float(actual_or_cf)
                routed_baseline_calls += 1
                routing_naive_total_usd += naive_f
                routing_actual_total_usd += actual_f
                routing_savings_usd += max(0.0, naive_f - actual_f)

    # Finalize top 5 runaway loop examples
    top_loops: list[dict[str, Any]] = []
    for key, grp in loop_groups.items():
        total_len = seq_totals[key]
        top_loops.append(
            {
                "agent_id": grp["agent_id"],
                "task_id": grp["task_id"],
                "path": grp["path"],
                "provider": grp["provider"],
                "payload_hash_prefix": grp["payload_hash_prefix"],
                "loop_length_total_calls": total_len,
                "redundant_calls_caught": grp["redundant_calls_caught"],
                "wasted_usd": (
                    round(grp["wasted_usd"], 6)
                    if grp["cost_data_available"]
                    else INSUFFICIENT_DATA
                ),
                "first_caught_ts_iso": grp["first_caught_ts_iso"],
                "last_caught_ts_iso": grp["last_caught_ts_iso"],
            }
        )
    top_loops.sort(
        key=lambda x: (
            x["wasted_usd"] if isinstance(x["wasted_usd"], (int, float)) else -1.0,
            x["redundant_calls_caught"],
        ),
        reverse=True,
    )
    top_5_loops = top_loops[:5]

    # Summarize savings fields with strict "insufficient data" honesty
    est_loop_savings: float | str
    if loop_calls_caught == 0:
        est_loop_savings = 0.0 if calls_with_cost > 0 else INSUFFICIENT_DATA
    elif loop_savings_has_data:
        est_loop_savings = round(loop_savings_usd, 6)
    else:
        est_loop_savings = INSUFFICIENT_DATA

    est_cap_savings: float | str
    if cap_only_calls_caught == 0:
        est_cap_savings = 0.0 if calls_with_cost > 0 else INSUFFICIENT_DATA
    elif cap_only_has_data:
        est_cap_savings = round(cap_only_savings_usd, 6)
    else:
        est_cap_savings = INSUFFICIENT_DATA

    est_routing_savings: float | str = (
        round(routing_savings_usd, 6)
        if routed_baseline_calls > 0
        else INSUFFICIENT_DATA
    )

    # Combined estimated savings (only summing computable components)
    numeric_parts = [
        v
        for v in (est_loop_savings, est_cap_savings, est_routing_savings)
        if isinstance(v, (int, float))
    ]
    total_estimated_savings: float | str = (
        round(sum(numeric_parts), 6) if numeric_parts else INSUFFICIENT_DATA
    )

    # Overhead percentiles
    if overhead_samples_ms:
        overhead_block: dict[str, Any] = {
            "samples": len(overhead_samples_ms),
            "p50_ms": percentile(overhead_samples_ms, 50),
            "p95_ms": percentile(overhead_samples_ms, 95),
            "p99_ms": percentile(overhead_samples_ms, 99),
        }
    else:
        overhead_block = {
            "samples": 0,
            "p50_ms": INSUFFICIENT_DATA,
            "p95_ms": INSUFFICIENT_DATA,
            "p99_ms": INSUFFICIENT_DATA,
        }

    # False-positive rate
    if labeled_legitimate_total > 0:
        fp_rate_pct: float | str = round(
            (labeled_legitimate_flagged / labeled_legitimate_total) * 100.0, 2
        )
        fp_measurement = (
            f"Computed directly from {labeled_legitimate_total} ground-truth labeled "
            f"legitimate calls ({labeled_legitimate_flagged} flagged)."
        )
    else:
        fp_rate_pct = INSUFFICIENT_DATA
        fp_measurement = (
            "Insufficient data: input logs do not contain ground-truth legitimacy labels "
            "(`is_legitimate` / `ground_truth`). Semantic false-positive rate requires either "
            "labeled replay fixtures or pilot engineering review of flagged calls."
        )

    # Caveats & data-quality notes
    caveats: list[str] = []
    if shadow_calls > 0 and active_calls > 0:
        caveats.append(
            f"Mixed execution modes in input log: {shadow_calls} shadow-mode calls and "
            f"{active_calls} active-mode calls. Pass --shadow-only to isolate shadow traffic."
        )
    elif active_calls > 0 and shadow_calls == 0:
        caveats.append(
            f"All {active_calls} logged calls ran in active enforcement mode (shadow_mode=false), "
            "not shadow mode."
        )
    if loop_savings_has_upper_bound:
        caveats.append(
            "Some active-blocked LLM loop calls used worst-case `max_tokens` estimates "
            "(`estimated_cost_usd`) because the call was blocked before upstream execution."
        )
    if replay_mode:
        caveats.append(
            "Generated via offline `--replay` mode: proxy latency overhead cannot be measured "
            "offline, and routing savings are only computed for calls matching configured "
            "competing providers."
        )
    if malformed_lines > 0:
        caveats.append(f"Skipped {malformed_lines} malformed/non-object JSON line(s).")
    if total_calls > calls_with_cost:
        missing = total_calls - calls_with_cost
        caveats.append(
            f"{missing} of {total_calls} calls had no cost data (missing `cost_usd` or "
            "unmapped model pricing) and were excluded from spend totals."
        )

    return {
        "report_version": "1.0",
        "generated_at_iso": datetime.now(tz=timezone.utc).isoformat(),
        "input": {
            "path": str(input_path),
            "mode": "offline_replay" if replay_mode else "argus_log",
            "run_id_filter": run_id_filter,
            "run_count": len(runs_summary),
            "runs": runs_summary,
            "total_records_parsed": total_calls,
            "malformed_lines_skipped": malformed_lines,
            "shadow_mode_calls": shadow_calls,
            "active_mode_calls": active_calls,
            "window_start_iso": window_start_iso,
            "window_end_iso": window_end_iso,
        },
        "traffic_assessment": traffic,
        "summary": {
            "total_calls": total_calls,
            "calls_with_cost_data": calls_with_cost,
            "total_spend_observed_usd": total_spend_observed_usd,
            "runaway_loop_incidents_caught": len(loop_groups),
            "runaway_loop_calls_caught": loop_calls_caught,
            "non_loop_cap_calls_caught": cap_only_calls_caught,
            "non_loop_cap_by_reason": dict(cap_only_by_reason),
            "estimated_loop_prevention_savings_usd": est_loop_savings,
            "estimated_cap_prevention_savings_usd": est_cap_savings,
            "estimated_routing_savings_usd": est_routing_savings,
            "routed_baseline_calls": routed_baseline_calls,
            "routing_naive_baseline_usd": (
                round(routing_naive_total_usd, 6)
                if routed_baseline_calls > 0
                else INSUFFICIENT_DATA
            ),
            "routing_actual_spend_usd": (
                round(routing_actual_total_usd, 6)
                if routed_baseline_calls > 0
                else INSUFFICIENT_DATA
            ),
            "total_estimated_savings_usd": total_estimated_savings,
            "failovers_handled": failovers_handled,
            "proxy_overhead": overhead_block,
            "false_positive": {
                "definition": (
                    "A call the firewall blocked (or would have blocked in shadow mode) "
                    "that was legitimately unique or useful to the agent's task."
                ),
                "rate_pct": fp_rate_pct,
                "labeled_legitimate_calls": labeled_legitimate_total,
                "labeled_legitimate_flagged": labeled_legitimate_flagged,
                "measurement_note": fp_measurement,
                "structural_loop_anomalies": structural_loop_anomalies,
                "non_loop_flagged_for_review": len(flagged_non_loop_calls),
            },
        },
        "top_5_runaway_loops": top_5_loops,
        "methodology": {
            "loop_threshold": f"> {loop_max_repeats} identical normalized calls within {loop_window_seconds}s",
            "formulas": {
                "total_spend_observed_usd": "sum(actual_cost_usd) across all calls with logged/priced cost",
                "estimated_loop_prevention_savings_usd": (
                    "sum(cost(c)) for calls flagged ARGUS_LOOP_BLOCKED, where cost(c) = "
                    "actual_cost_usd in shadow mode or estimated_cost_usd when blocked pre-flight"
                ),
                "estimated_cap_prevention_savings_usd": (
                    "sum(cost(c)) for non-loop calls flagged by budget/velocity caps (deduplicated from loops)"
                ),
                "estimated_routing_savings_usd": (
                    "sum(max(0, naive_cost_usd - actual_cost_usd)) across non-flagged calls that "
                    "record a naive baseline cost; 'insufficient data' if no baseline exists"
                ),
                "proxy_overhead_ms": "nearest-rank p50/p95/p99 of logged proxy_overhead_ms (total - upstream)",
                "false_positive_rate_pct": (
                    "(flagged_legitimate_calls / total_legitimate_calls) * 100 when ground-truth "
                    "labels exist; otherwise 'insufficient data'"
                ),
            },
        },
        "caveats": caveats,
    }


# ---------------------------------------------------------------------------
# Markdown renderer
# ---------------------------------------------------------------------------


def _fmt_usd(val: Any) -> str:
    if isinstance(val, (int, float)):
        return f"${val:,.4f}"
    return str(val)


def _fmt_ms(val: Any) -> str:
    if isinstance(val, (int, float)):
        return f"{val:.3f} ms"
    return str(val)


def _fmt_pct(val: Any) -> str:
    if isinstance(val, (int, float)):
        return f"{val:.2f}%"
    return str(val)


def render_markdown(report: dict[str, Any]) -> str:
    inp = report["input"]
    traffic = report["traffic_assessment"]
    s = report["summary"]
    oh = s["proxy_overhead"]
    fp = s["false_positive"]
    top_loops = report["top_5_runaway_loops"]
    caveats = report["caveats"]

    lines: list[str] = []
    lines.append("# argus Proof-of-Value Audit Report")
    lines.append("")
    lines.append(f"- **Generated:** `{report['generated_at_iso']}`")
    lines.append(f"- **Input:** `{inp['path']}` (`{inp['mode']}`)")
    if inp["window_start_iso"] and inp["window_end_iso"]:
        lines.append(
            f"- **Observed Window:** `{inp['window_start_iso']}` to `{inp['window_end_iso']}`"
        )
    lines.append(
        f"- **Mode Breakdown:** {inp['shadow_mode_calls']} shadow-mode calls | "
        f"{inp['active_mode_calls']} active-mode calls | "
        f"**Runs:** {inp['run_count']} (filter: `{inp['run_id_filter']}`)"
    )
    lines.append("")

    # Prominent synthetic/mock vs unverified external vs real traffic disclaimer
    cls = traffic["classification"]
    if cls in {"synthetic_mock", "mixed_synthetic_and_real"}:
        indicators = ", ".join(traffic["indicators"]) or "mock endpoints"
        lines.append("> **DISCLAIMER — SYNTHETIC / MOCK TRAFFIC DETECTED**")
        lines.append(
            f"> {traffic['synthetic_record_count']} of {s['total_calls']} calls in this report "
            f"originated from simulated/mock providers or test agents ({indicators}). "
            "Dollar amounts reflect simulated local quotes ($0 real money spent) and must "
            "not be presented as live customer production spend."
        )
        lines.append("")
    elif cls == "real_traffic":
        lines.append("> **TRAFFIC CLASSIFICATION: REAL TRAFFIC**")
        lines.append(
            "> Explicitly verified via `--traffic-source real`. All figures below are "
            "derived solely from the supplied request records."
        )
        lines.append("")
    else:
        lines.append("> **TRAFFIC CLASSIFICATION: UNVERIFIED EXTERNAL**")
        lines.append(
            "> No local mock provider signatures were detected, but traffic provenance has not "
            "been independently verified (pass `--traffic-source real` only after confirming "
            "production provenance). All figures below are derived solely from the supplied records."
        )
        lines.append("")

    # Executive Summary Table
    lines.append("## 1. Executive Summary")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("| :--- | :--- |")
    lines.append(f"| Total Calls Analyzed | {s['total_calls']:,} |")
    lines.append(f"| Total Spend Observed | {_fmt_usd(s['total_spend_observed_usd'])} |")
    lines.append(
        f"| Runaway Loops Caught | {s['runaway_loop_incidents_caught']:,} incident(s) "
        f"({s['runaway_loop_calls_caught']:,} redundant calls) |"
    )
    lines.append(
        f"| Estimated Savings — Loop Prevention | {_fmt_usd(s['estimated_loop_prevention_savings_usd'])} |"
    )
    lines.append(
        f"| Estimated Savings — Budget Caps (non-loop) | {_fmt_usd(s['estimated_cap_prevention_savings_usd'])} "
        f"({s['non_loop_cap_calls_caught']:,} calls) |"
    )
    lines.append(
        f"| Estimated Savings — Smart Routing | {_fmt_usd(s['estimated_routing_savings_usd'])} "
        f"({s['routed_baseline_calls']:,} baseline-compared calls) |"
    )
    lines.append(
        f"| **Total Estimated Savings (Deduplicated)** | **{_fmt_usd(s['total_estimated_savings_usd'])}** |"
    )
    lines.append(
        f"| Proxy Latency Overhead (p50 / p95 / p99) | "
        f"{_fmt_ms(oh['p50_ms'])} / {_fmt_ms(oh['p95_ms'])} / {_fmt_ms(oh['p99_ms'])} "
        f"({oh['samples']:,} samples) |"
    )
    lines.append(f"| Provider Failovers Handled | {s['failovers_handled']:,} |")
    lines.append(f"| False-Positive Rate | {_fmt_pct(fp['rate_pct'])} |")
    lines.append("")

    # Top 5 Runaway Loop Examples
    lines.append("## 2. Top 5 Runaway Loop Examples")
    lines.append("")
    if not top_loops:
        lines.append("No runaway loops were detected in this dataset.")
    else:
        lines.append(
            "| # | Agent / Session ID | Task ID | Endpoint / Provider | Loop Length (Total / Caught) | Wasted Spend |"
        )
        lines.append("| :--- | :--- | :--- | :--- | :--- | :--- |")
        for idx, item in enumerate(top_loops, start=1):
            lines.append(
                f"| {idx} | `{item['agent_id']}` | `{item['task_id']}` | "
                f"`{item['path']}` (`{item['provider']}`) | "
                f"{item['loop_length_total_calls']} total / {item['redundant_calls_caught']} caught | "
                f"{_fmt_usd(item['wasted_usd'])} |"
            )
    lines.append("")

    # False-Positive Definition & Measurement
    lines.append("## 3. False-Positive Definition & Measurement")
    lines.append("")
    lines.append(f"- **Definition:** {fp['definition']}")
    lines.append(f"- **Measured Rate:** `{_fmt_pct(fp['rate_pct'])}`")
    lines.append(f"- **How It Was Measured:** {fp['measurement_note']}")
    lines.append(
        f"- **Structural Loop-Detector Sanity Check:** {fp['structural_loop_anomalies']} anomaly(ies) "
        "(calls flagged `ARGUS_LOOP_BLOCKED` without meeting the sliding-window repeat threshold)."
    )
    lines.append(
        f"- **Non-Loop Cap Flags for Pilot Review:** {fp['non_loop_flagged_for_review']} call(s)."
    )
    lines.append("")

    # Methodology
    lines.append("## 4. Methodology & Formulas")
    lines.append("")
    lines.append(f"- **Loop Circuit-Breaker Rule:** `{report['methodology']['loop_threshold']}`")
    for k, formula in report["methodology"]["formulas"].items():
        lines.append(f"- **`{k}`:** {formula}")
    lines.append("")

    if caveats:
        lines.append("## 5. Data Quality Notes & Caveats")
        lines.append("")
        for c in caveats:
            lines.append(f"- {c}")
        lines.append("")

    if inp["run_count"] > 1:
        lines.append("## 6. Proxy Runs Included")
        lines.append("")
        lines.append("| Run ID | Calls | Shadow | Active | Observed Spend |")
        lines.append("| :--- | :--- | :--- | :--- | :--- |")
        for run in inp["runs"]:
            lines.append(
                f"| `{run['run_id']}` | {run['calls']:,} | {run['shadow_calls']:,} | "
                f"{run['active_calls']:,} | {_fmt_usd(run['spend_usd'])} |"
            )
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a Proof-of-Value audit report from argus logs or replayed external logs."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to input JSONL (or JSON array in --replay mode), e.g. logs/calls.jsonl",
    )
    parser.add_argument(
        "--out-dir",
        default="reports",
        help="Directory to write audit_report.md and/or audit_report.json (default: reports)",
    )
    parser.add_argument(
        "--format",
        choices=("md", "json", "both"),
        default="both",
        help="Output format: md, json, or both (default: both)",
    )
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Offline replay mode: map external OpenAI/httpx/LangChain logs and run through firewall/router in shadow mode",
    )
    parser.add_argument(
        "--shadow-only",
        action="store_true",
        help="Analyze only records where shadow_mode == true (for direct argus logs)",
    )
    parser.add_argument(
        "--run-id",
        default="all",
        help="Filter direct logs by proxy run_id ('all', 'latest', or a specific run_id)",
    )
    parser.add_argument(
        "--traffic-source",
        choices=("auto", "synthetic", "real"),
        default="auto",
        help="Traffic classification override for report disclaimer (default: auto)",
    )
    parser.add_argument("--loop-max-repeats", type=int, default=settings.loop_max_repeats)
    parser.add_argument("--loop-window-seconds", type=int, default=settings.loop_window_seconds)
    parser.add_argument(
        "--allow-repeat-paths",
        default=",".join(settings.allow_repeat_paths),
        help="Comma-separated paths exempt from loop detection in --replay mode",
    )
    parser.add_argument("--max-call-usd", type=float, default=settings.max_cost_per_call_usd)
    parser.add_argument("--max-task-usd", type=float, default=settings.max_cost_per_task_usd)
    parser.add_argument("--max-agent-usd", type=float, default=settings.max_cost_per_agent_usd)
    parser.add_argument("--velocity-cap-usd", type=float, default=settings.velocity_cap_usd_per_min)
    return parser.parse_args(argv)


def generate_report(args: argparse.Namespace) -> tuple[dict[str, Any], list[Path]]:
    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    raw_records, malformed = _load_records(input_path)

    if args.replay:
        exempt = [p.strip() for p in args.allow_repeat_paths.split(",") if p.strip()]
        fw = SpendFirewall(
            shadow_mode=True,
            max_cost_per_call_usd=args.max_call_usd,
            max_cost_per_task_usd=args.max_task_usd,
            max_cost_per_agent_usd=args.max_agent_usd,
            velocity_cap_usd_per_min=args.velocity_cap_usd,
            loop_max_repeats=args.loop_max_repeats,
            loop_window_seconds=args.loop_window_seconds,
            allow_repeat_paths=exempt,
        )
        rtr = SmartRouter()
        records = replay_external_records(raw_records, firewall=fw, router=rtr)
    else:
        records = raw_records
        if args.run_id and args.run_id != "all":
            if args.run_id == "latest":
                run_ids_in_order = [str(r.get("run_id") or "legacy") for r in records]
                target_run = run_ids_in_order[-1] if run_ids_in_order else None
                records = [
                    r for r in records if str(r.get("run_id") or "legacy") == target_run
                ]
            else:
                records = [
                    r for r in records if str(r.get("run_id") or "legacy") == args.run_id
                ]
        if args.shadow_only:
            records = [r for r in records if r.get("shadow_mode") is True]

    report = analyze_records(
        records,
        input_path=str(input_path),
        replay_mode=args.replay,
        malformed_lines=malformed,
        traffic_source_override=args.traffic_source,
        loop_max_repeats=args.loop_max_repeats,
        loop_window_seconds=args.loop_window_seconds,
        run_id_filter=args.run_id,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    if args.format in ("md", "both"):
        md_path = out_dir / "audit_report.md"
        md_path.write_text(render_markdown(report), encoding="utf-8")
        written.append(md_path)

    if args.format in ("json", "both"):
        json_path = out_dir / "audit_report.json"
        json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        written.append(json_path)

    return report, written


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    report, written = generate_report(args)
    print(render_markdown(report))
    print("Written files:")
    for p in written:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
