# argus

**Self-hosted, zero-custody spend firewall, loop circuit-breaker, and execution router for AI agents.**

argus sits inside your own VPC behind a 1-line `base_url` swap. Start in **Shadow Mode** (`SHADOW_MODE=true`, the default) to measure runaway loops, budget breaches, and wasted spend without blocking, rerouting, or modifying a single live request.

---

## 1. 5-Minute Quickstart

### Option A: One-Command VPC Deployment (Docker Compose — Shadow Mode Default)

```bash
cp .env.example .env
# Edit .env to set UPSTREAM_BASE_URL (default: https://api.openai.com)
# SHADOW_MODE=true and FAIL_OPEN=true are enabled by default.
docker compose up -d
```

Verify health & open the live dashboard:

```bash
curl http://127.0.0.1:8000/health
# Dashboard: http://127.0.0.1:8000/dashboard
```

Want to test locally with zero spend using the built-in mock `402` and mock LLM server?

```bash
UPSTREAM_BASE_URL=http://mock-providers:8001 docker compose --profile demo up --build
```

### Option B: Local Python (Without Docker)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Terminal 1 (optional local mock providers on :8001)
python -m uvicorn mock_providers.server:app --port 8001

# Terminal 2 (argus proxy on :8000 in shadow mode)
SHADOW_MODE=true UPSTREAM_BASE_URL=http://127.0.0.1:8001 \
  python -m uvicorn proxy.main:app --port 8000
```

---

## 2. 1-Line `base_url` Integration Snippets

Your agents keep passing their own API keys (`Authorization` / `x-api-key`). argus forwards them in memory and never stores them. Pass optional `X-Agent-ID` and `X-Task-ID` headers for per-agent and per-task tracking.

### OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(
    api_key="sk-...",  # Your key stays in your app; never stored by argus
    base_url="http://127.0.0.1:8000/v1",  # <-- 1-line swap
    default_headers={"X-Agent-ID": "billing-agent", "X-Task-ID": "ticket-4219"},
)

resp = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Summarize dispute #4219"}],
    max_tokens=200,
)
```

### `httpx` (Direct REST / Paid `402` APIs)

```python
import httpx

with httpx.Client(
    base_url="http://127.0.0.1:8000",  # <-- 1-line swap
    headers={
        "Authorization": "Bearer sk-...",
        "X-Agent-ID": "research-agent",
        "X-Task-ID": "job-108",
    },
) as client:
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "Check carrier status"}],
            "max_tokens": 150,
        },
    )
    print(r.status_code, r.headers.get("X-Argus-Decision"), r.json()["usage"])
```

### LangChain (`langchain-openai`)

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="gpt-4o",
    api_key="sk-...",
    base_url="http://127.0.0.1:8000/v1",  # <-- 1-line swap
    default_headers={"X-Agent-ID": "lc-agent", "X-Task-ID": "run-77"},
)

result = llm.invoke("Extract invoice line items from this receipt.")
```

### CrewAI *(requires Python 3.10–3.13; untested on Python 3.14)*

```python
from crewai import Agent, LLM

llm = LLM(
    model="openai/gpt-4o",
    api_key="sk-...",
    base_url="http://127.0.0.1:8000/v1",  # <-- 1-line swap
    extra_headers={"X-Agent-ID": "crew-analyst", "X-Task-ID": "sprint-12"},
)

analyst = Agent(
    role="Risk Analyst",
    goal="Review flagged chargebacks without runaway retries",
    backstory="Handles high-volume merchant disputes.",
    llm=llm,
)
```

---

## 3. Zero-Custody Guarantee & Privacy

argus runs **100% inside your own VPC/container** with zero external telemetry or key custody.

| Category | Stored or Logged? | Details |
| :--- | :--- | :--- |
| API Keys (`Authorization`, `x-api-key`, `Cookie`) | **NEVER** | Forwarded in memory only; stripped by defensive redaction in `proxy/calllog.py`. |
| Wallet Private Keys / Funds | **NEVER** | No wallet custody; no keys in `.env` or container images. |
| Request Prompts / Payload Bodies / Responses | **NEVER** | Only an irreversible SHA-256 `payload_hash` (of canonicalized payload) is logged for loop detection. |
| Operational Metadata | **YES** (`logs/calls.jsonl`) | Timestamp, `agent_id`, `task_id`, `method`, `path`, `provider`/`model`, `payload_hash`, `decision`, `block_reason`, token counts, estimated/actual USD cost, HTTP status, and millisecond latency. |

---

## 4. Generating a Proof-of-Value Audit Report

### From a Live Shadow-Mode Run (`logs/calls.jsonl`)

```bash
python scripts/audit_report.py \
  --input logs/calls.jsonl \
  --out-dir reports \
  --format both \
  --shadow-only \
  --run-id latest
```

Every proxy start generates a unique `run_id` written to every record, so `--run-id latest` (or a specific `run_id`) isolates a single run cleanly across restarts. Writes `reports/audit_report.md` and `reports/audit_report.json` with total spend observed, top 5 runaway loops, deduplicated savings estimates, `p50`/`p95`/`p99` proxy overhead, methodology formulas, and a synthetic / unverified-external / real traffic banner.

### Offline 24-Hour Replay Mode (`--replay`) — Zero Infra Changes Required

A pilot can export historical request logs (JSONL or a JSON array from OpenAI middleware, LangChain, LiteLLM, or httpx) and generate the same report offline:

```bash
python scripts/audit_report.py \
  --replay \
  --input customer_export.jsonl \
  --out-dir reports/replay \
  --format both
```

**Minimal external log record schema (common aliases are mapped automatically):**

```json
{
  "timestamp": "2026-12-06T12:00:10Z",
  "session_id": "agent-worker-7",
  "endpoint": "https://api.openai.com/v1/chat/completions",
  "model": "gpt-4o",
  "messages": [{"role": "user", "content": "Parse tool output"}],
  "usage": {"prompt_tokens": 1200, "completion_tokens": 300},
  "cost_usd": 0.0105,
  "status_code": 200
}
```

Supported aliases: `ts`/`timestamp`/`created_at`, `agent_id`/`session_id`/`user_id`/`run_id`, `path`/`endpoint`/`url`, `payload_hash` or `payload`/`body`/`messages`/`prompt`/`query`, `cost_usd`/`cost` (or `model` + `usage`), and optional `is_legitimate` for ground-truth false-positive scoring.

---

## 5. Switching from Shadow Mode to Enforce Mode

1. **Review your Shadow Mode report** (`reports/audit_report.md`).
2. **Add any intentional polling endpoints** to `ALLOW_REPEAT_PATHS` in `.env` (e.g. `ALLOW_REPEAT_PATHS=/health,/metrics,/v1/status`).
3. **Tune budget caps** (`MAX_COST_PER_CALL_USD`, `MAX_COST_PER_TASK_USD`, `VELOCITY_CAP_USD_PER_MIN`) based on observed legitimate task spend.
4. **Enable enforcement** either by restarting with `.env`:
   ```bash
   # In .env:
   SHADOW_MODE=false
   docker compose up -d
   ```
   or toggling live at runtime (for staging validation):
   ```bash
   curl -X POST http://127.0.0.1:8000/admin/shadow-mode \
     -H "Content-Type: application/json" \
     -d '{"shadow_mode": false}'
   ```

---

## 6. FAQ: Latency Overhead & Failure Behavior

- **How much latency does argus add?**
  Typically **< 1 ms** (`p95 < 15 ms` target). Loop hashing and budget checks run in memory in microseconds, and JSONL call logging uses a non-blocking `queue.Queue.put_nowait()` drained by a background writer thread so disk I/O never sits on the request hot path.
- **What happens if argus hits an internal error?**
  **Fail-open by default (`FAIL_OPEN=true`).** If an internal firewall or telemetry exception occurs during pre-checks, argus bypasses enforcement and forwards your original request unmodified to the upstream API (tagging `X-Argus-Fail-Open: true`). Set `FAIL_OPEN=false` only if you want strict fail-closed (`503`) behavior.
- **Does Shadow Mode ever block, reroute, or modify my requests?**
  No. With `SHADOW_MODE=true`, requests are forwarded unmodified to the exact upstream endpoint requested, with zero blocking and zero automatic rerouting/failover.
- **How fast can we roll back?**
  Revert your 1-line `base_url` back to `https://api.openai.com` (or your original upstream) in 5 seconds—no SDK lock-in, no data migration.
- **Does streaming (`stream: true`) work without buffering?**
  Yes. SSE chunks are yielded as they arrive from upstream (`StreamingResponse` over `aiter_bytes()`, decoding upstream compression cleanly with zero buffering). If `stream_options: {"include_usage": true}` is set, exact token usage is logged (`usage_estimated: false`); otherwise argus estimates tokens from streamed content (`usage_estimated: true`).

---

## 7. Running Tests & Real-Upstream Verification

Run the invariant test suite in one command:

```bash
.venv/bin/python -m pytest -v
```

Verify shadow-mode passthrough against a real OpenAI-compatible upstream using your own key (never stored or logged):

```bash
# Terminal 1: Start proxy in shadow mode pointed at OpenAI
SHADOW_MODE=true UPSTREAM_BASE_URL=https://api.openai.com \
  .venv/bin/python -m uvicorn proxy.main:app --port 8000

# Terminal 2: Run byte-faithful & streaming passthrough verifier
OPENAI_API_KEY=sk-... .venv/bin/python scripts/verify_real_upstream.py
```
