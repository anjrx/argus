"""Centralized configuration and pricing tables for argus.

All settings can be overridden via environment variables so the proxy,
mock providers, and benchmark scripts stay in sync without hardcoding.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw is not None else default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw is not None else default


def _env_list(name: str, default: list[str]) -> list[str]:
    raw = os.getenv(name)
    if raw is None:
        return list(default)
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass(frozen=True)
class ProviderSpec:
    id: str
    name: str
    path: str
    price_usd: float
    latency_ms: float
    rate_limit_prob: float = 0.0
    server_error_prob: float = 0.0
    pay_to: str = "0x0000000000000000000000000000000000000000"
    description: str = ""

    def payment_required_payload(self) -> dict[str, Any]:
        return {
            "scheme": "exact",
            "network": "base-sepolia",
            "asset": "USDC",
            "amount_usd": self.price_usd,
            "amount_atomic": int(round(self.price_usd * 1_000_000)),
            "pay_to": self.pay_to,
            "provider": self.id,
            "resource": self.path,
        }


@dataclass(frozen=True)
class LLMModelPricing:
    """USD pricing per 1,000 tokens for OpenAI-style chat completion models."""

    model: str
    prompt_per_1k_usd: float
    completion_per_1k_usd: float
    latency_ms: float = 80.0
    description: str = ""

    def calculate_cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        prompt_cost = (max(0, prompt_tokens) / 1000.0) * self.prompt_per_1k_usd
        completion_cost = (max(0, completion_tokens) / 1000.0) * self.completion_per_1k_usd
        return round(prompt_cost + completion_cost, 6)


# OpenAI-style mock LLM rate card (USD per 1K tokens)
LLM_MODEL_PRICING: dict[str, LLMModelPricing] = {
    "gpt-4o": LLMModelPricing(
        model="gpt-4o",
        prompt_per_1k_usd=0.005,
        completion_per_1k_usd=0.015,
        latency_ms=95.0,
        description="Flagship reasoning model ($0.005 / 1K prompt, $0.015 / 1K completion)",
    ),
    "gpt-4o-mini": LLMModelPricing(
        model="gpt-4o-mini",
        prompt_per_1k_usd=0.0005,
        completion_per_1k_usd=0.0015,
        latency_ms=45.0,
        description="Fast low-cost chat model ($0.0005 / 1K prompt, $0.0015 / 1K completion)",
    ),
    "claude-3-5-sonnet": LLMModelPricing(
        model="claude-3-5-sonnet",
        prompt_per_1k_usd=0.003,
        completion_per_1k_usd=0.015,
        latency_ms=85.0,
        description="Balanced agentic model ($0.003 / 1K prompt, $0.015 / 1K completion)",
    ),
}

DEFAULT_LLM_MODEL = "gpt-4o"


def get_llm_pricing(model: str) -> LLMModelPricing:
    """Return pricing for a model, falling back to DEFAULT_LLM_MODEL if unknown."""
    return LLM_MODEL_PRICING.get(model, LLM_MODEL_PRICING[DEFAULT_LLM_MODEL])


def calculate_llm_cost_usd(
    model: str, prompt_tokens: int, completion_tokens: int
) -> float:
    """Compute exact USD cost for an LLM call from token usage and 1K-token rates."""
    return get_llm_pricing(model).calculate_cost_usd(prompt_tokens, completion_tokens)


class Settings(BaseModel):
    # Network / Server ports
    proxy_host: str = Field(default="127.0.0.1")
    proxy_port: int = Field(default=8000)
    mock_providers_host: str = Field(default="127.0.0.1")
    mock_providers_port: int = Field(default=8001)
    upstream_base_url: str = Field(default="http://127.0.0.1:8001")
    llm_upstream_base_url: str | None = Field(default=None)

    # Firewall, Shadow Mode & Failure Policy
    shadow_mode: bool = Field(default=False)
    fail_open: bool = Field(default=True)
    max_cost_per_call_usd: float = Field(default=0.10)
    max_cost_per_task_usd: float = Field(default=0.50)
    max_cost_per_agent_usd: float = Field(default=5.00)
    velocity_cap_usd_per_min: float = Field(default=1.00)
    loop_max_repeats: int = Field(default=3)
    loop_window_seconds: int = Field(default=60)
    allow_repeat_paths: list[str] = Field(
        default_factory=lambda: [
            "/health",
            "/metrics",
            "/providers",
            "/llm/v1/models",
            "/v1/models",
        ]
    )
    default_llm_max_tokens: int = Field(default=1024)
    call_log_path: str = Field(default="logs/calls.jsonl")

    # Smart Router
    router_ewma_alpha: float = Field(default=0.30)
    router_latency_weight: float = Field(default=0.0001)
    router_failure_penalty_usd: float = Field(default=0.05)
    router_exploration_epsilon: float = Field(default=0.05)
    default_baseline_provider: str = Field(default="provider-a")
    allowed_providers: list[str] = Field(
        default_factory=lambda: ["provider-a", "provider-b", "provider-c"]
    )
    allowed_models: list[str] = Field(
        default_factory=lambda: list(LLM_MODEL_PRICING.keys())
    )

    # Mock Provider simulation knobs
    mock_latency_jitter: float = Field(default=0.10)
    provider_a_429_prob: float = Field(default=0.15)
    provider_a_500_prob: float = Field(default=0.05)
    llm_mock_429_prob: float = Field(default=0.0)
    llm_mock_500_prob: float = Field(default=0.0)

    @classmethod
    def from_env(cls) -> "Settings":
        mock_host = os.getenv("MOCK_PROVIDERS_HOST", "127.0.0.1")
        mock_port = _env_int("MOCK_PROVIDERS_PORT", 8001)
        default_upstream = f"http://{mock_host}:{mock_port}"

        return cls(
            proxy_host=os.getenv("PROXY_HOST", "127.0.0.1"),
            proxy_port=_env_int("PROXY_PORT", 8000),
            mock_providers_host=mock_host,
            mock_providers_port=mock_port,
            upstream_base_url=os.getenv("UPSTREAM_BASE_URL", default_upstream),
            llm_upstream_base_url=os.getenv("LLM_UPSTREAM_BASE_URL") or None,
            shadow_mode=_env_bool("SHADOW_MODE", False),
            fail_open=_env_bool("FAIL_OPEN", True),
            max_cost_per_call_usd=_env_float("MAX_COST_PER_CALL_USD", 0.10),
            max_cost_per_task_usd=_env_float("MAX_COST_PER_TASK_USD", 0.50),
            max_cost_per_agent_usd=_env_float("MAX_COST_PER_AGENT_USD", 5.00),
            velocity_cap_usd_per_min=_env_float("VELOCITY_CAP_USD_PER_MIN", 1.00),
            loop_max_repeats=_env_int("LOOP_MAX_REPEATS", 3),
            loop_window_seconds=_env_int("LOOP_WINDOW_SECONDS", 60),
            allow_repeat_paths=_env_list(
                "ALLOW_REPEAT_PATHS",
                ["/health", "/metrics", "/providers", "/llm/v1/models", "/v1/models"],
            ),
            default_llm_max_tokens=_env_int("DEFAULT_LLM_MAX_TOKENS", 1024),
            call_log_path=os.getenv("CALL_LOG_PATH", "logs/calls.jsonl"),
            router_ewma_alpha=_env_float("ROUTER_EWMA_ALPHA", 0.30),
            router_latency_weight=_env_float("ROUTER_LATENCY_WEIGHT", 0.0001),
            router_failure_penalty_usd=_env_float("ROUTER_FAILURE_PENALTY_USD", 0.05),
            router_exploration_epsilon=_env_float("ROUTER_EXPLORATION_EPSILON", 0.05),
            default_baseline_provider=os.getenv("DEFAULT_BASELINE_PROVIDER", "provider-a"),
            allowed_providers=_env_list(
                "ALLOWED_PROVIDERS", ["provider-a", "provider-b", "provider-c"]
            ),
            allowed_models=_env_list("ALLOWED_MODELS", list(LLM_MODEL_PRICING.keys())),
            mock_latency_jitter=_env_float("MOCK_LATENCY_JITTER", 0.10),
            provider_a_429_prob=_env_float("PROVIDER_A_429_PROB", 0.15),
            provider_a_500_prob=_env_float("PROVIDER_A_500_PROB", 0.05),
            llm_mock_429_prob=_env_float("LLM_MOCK_429_PROB", 0.0),
            llm_mock_500_prob=_env_float("LLM_MOCK_500_PROB", 0.0),
        )


settings = Settings.from_env()


def build_mock_providers(cfg: Settings | None = None) -> dict[str, ProviderSpec]:
    """Build the 3 simulated HTTP 402 provider specs from settings."""
    c = cfg or settings
    return {
        "provider-a": ProviderSpec(
            id="provider-a",
            name="Mock Provider A",
            path="/provider-a",
            price_usd=0.05,
            latency_ms=120.0,
            rate_limit_prob=c.provider_a_429_prob,
            server_error_prob=c.provider_a_500_prob,
            pay_to="0xMockProviderA000000000000000000000000001",
            description="Default premium search/data API ($0.05/call, ~120ms, occasional 429/500)",
        ),
        "provider-b": ProviderSpec(
            id="provider-b",
            name="Mock Provider B",
            path="/provider-b",
            price_usd=0.02,
            latency_ms=180.0,
            rate_limit_prob=0.0,
            server_error_prob=0.0,
            pay_to="0xMockProviderB000000000000000000000000002",
            description="Low-cost stable search/data API ($0.02/call, ~180ms, stable)",
        ),
        "provider-c": ProviderSpec(
            id="provider-c",
            name="Mock Provider C",
            path="/provider-c",
            price_usd=0.03,
            latency_ms=50.0,
            rate_limit_prob=0.0,
            server_error_prob=0.0,
            pay_to="0xMockProviderC000000000000000000000000003",
            description="Low-latency fast search/data API ($0.03/call, ~50ms, fast)",
        ),
    }


MOCK_PROVIDERS: dict[str, ProviderSpec] = build_mock_providers(settings)
