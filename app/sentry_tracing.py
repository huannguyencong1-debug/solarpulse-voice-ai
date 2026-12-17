"""Sentry AI Agent Monitoring (SDK v3.x) for SolarPulse AI.

Emits clean OpenTelemetry `gen_ai.*` spans populating all Sentry AI Observability views:
- Dashboards -> AI Agents (Overview, Models, Tools)
- Trace -> AI Spans waterfall (strictly sibling `gen_ai.chat` and `gen_ai.execute_tool`)
- Conversations view (`gen_ai.conversation.id` + `sentry_sdk.ai.utils.set_conversation_id`)
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from typing import Any, Iterator

import sentry_sdk
from sentry_sdk.ai.utils import set_conversation_id
from sentry_sdk.consts import SPANDATA
from sentry_sdk.integrations.openai import OpenAIIntegration

AGENT_NAME = "SolarPulse PE Voice Coordinator"
_SENTRY_ENABLED = False


def init_sentry() -> bool:
    """Initializes Sentry SDK v3 with AI Agent Monitoring when SENTRY_DSN is set."""
    global _SENTRY_ENABLED
    dsn = (os.getenv("SENTRY_DSN") or "").strip()
    if not dsn:
        _SENTRY_ENABLED = False
        return False
    sentry_sdk.init(
        dsn=dsn,
        traces_sample_rate=float(os.getenv("SENTRY_TRACES_SAMPLE_RATE", "1.0") or "1.0"),
        send_default_pii=True,
        environment=os.getenv("SENTRY_ENVIRONMENT", "production"),
        release=os.getenv("SENTRY_RELEASE", "solarpulse-ai@2.1.0"),
        # Disable auto OpenAI spans so our explicit gen_ai.chat spans (with Vertex AI
        # reasoning tokens, TTFT, and conversation_id) are never double-counted.
        disabled_integrations=[OpenAIIntegration()],
    )
    _SENTRY_ENABLED = True
    return True


def is_sentry_enabled() -> bool:
    return _SENTRY_ENABLED


def detect_provider_name(llm_model: str) -> str:
    if (os.getenv("VERTEX_PROJECT_ID") or "").strip() and not (os.getenv("LLM_API_KEY") or "").strip():
        return "gcp.vertex_ai"
    if "gemini" in (llm_model or "").lower():
        return "google_genai"
    return "openai"


def compact_tool_result_for_llm(tool_name: str, result: dict[str, Any]) -> dict[str, Any]:
    """Strips verbose 20-year/12-month chart arrays before returning tool JSON to the LLM.

    The full arrays stay persisted in SQLite for the Live Ops Dashboard & /brief SVG charts,
    while the voice LLM receives only the concise engineering/financial summary (~65-75% fewer tokens).
    """
    if tool_name != "calculate_solar_bess_system" or "sizing" not in result:
        return result
    if os.getenv("COMPACT_TOOL_JSON", "true").strip().lower() == "false":
        return result

    sz = result["sizing"]
    pr = result["production"]
    fn = result["financials"]
    rg = result["region"]
    irr = result.get("irradiance") or {}
    comp = result.get("engineering_compliance") or {}
    st = comp.get("structural") or {}
    el = comp.get("electrical") or {}

    return {
        "site": {
            "region": rg.get("display_name"),
            "currency": rg.get("currency"),
            "peak_sun_hours": rg.get("peak_sun_hours"),
            "irradiance_source": irr.get("source"),
            "optimal_tilt_deg": irr.get("optimal_tilt_deg"),
        },
        "sizing": {
            "pv_kwp": sz.get("pv_kwp"),
            "panel_count": sz.get("panel_count"),
            "panel_watts": sz.get("panel_watts"),
            "inverter_kw": sz.get("inverter_kw"),
            "bess_kwh": sz.get("bess_kwh"),
            "backup_hours": sz.get("backup_hours"),
            "required_roof_m2": sz.get("required_roof_m2"),
            "roof_constrained": sz.get("roof_constrained"),
        },
        "production": {
            "year1_generation_kwh": pr.get("year1_generation_kwh"),
            "achieved_offset_pct": pr.get("achieved_offset_pct"),
            "co2_offset_tons_per_year": pr.get("co2_offset_tons_per_year"),
        },
        "financials": {
            "currency": fn.get("currency"),
            "net_capex": fn.get("net_capex"),
            "incentive_amount": fn.get("incentive_amount"),
            "year1_savings": fn.get("year1_savings"),
            "payback_years": fn.get("payback_years"),
            "net_20yr_profit": fn.get("net_20yr_profit"),
        },
        "compliance": {
            "asce7_status": st.get("status"),
            "asce7_psf": st.get("added_dead_load_psf"),
            "asce7_kg_m2": st.get("added_dead_load_kg_m2"),
            "asce7_summary": st.get("summary"),
            "nec_status": el.get("status"),
            "nec_summary": el.get("summary"),
        },
        "engineering_warnings": result.get("engineering_warnings") or [],
    }


def _safe_json(obj: Any, limit: int = 8000) -> str:
    try:
        raw = json.dumps(obj, ensure_ascii=False, default=str)
    except Exception:
        raw = str(obj)
    return raw if len(raw) <= limit else raw[: limit - 3] + "..."


@contextmanager
def trace_invoke_agent(
    *,
    call_sid: str,
    model: str,
    user_text: str,
    language: str,
    channel: str = "voice",
) -> Iterator[Any]:
    """Starts a root `gen_ai.invoke_agent` span bound to `gen_ai.conversation.id`."""
    provider = detect_provider_name(model)
    try:
        set_conversation_id(call_sid)
    except Exception:
        pass
    attrs: dict[str, Any] = {
        SPANDATA.SENTRY_OP: "gen_ai.invoke_agent",
        SPANDATA.GEN_AI_OPERATION_NAME: "invoke_agent",
        SPANDATA.GEN_AI_AGENT_NAME: AGENT_NAME,
        SPANDATA.GEN_AI_PROVIDER_NAME: provider,
        SPANDATA.GEN_AI_REQUEST_MODEL: model,
        SPANDATA.GEN_AI_CONVERSATION_ID: call_sid,
        SPANDATA.GEN_AI_USER_MESSAGE: user_text[:1000],
        "solarpulse.language": language,
        "solarpulse.channel": channel,
        "solarpulse.compact_tool_json": os.getenv("COMPACT_TOOL_JSON", "true").lower() != "false",
    }
    with sentry_sdk.start_span(name=f"invoke_agent {AGENT_NAME}", attributes=attrs) as span:
        yield span


@contextmanager
def trace_chat_call(
    *,
    call_sid: str,
    model: str,
    messages: list[dict[str, Any]],
    reasoning_effort: str = "",
    round_idx: int = 0,
) -> Iterator[Any]:
    """Starts a sibling `gen_ai.chat` span (must close BEFORE executing any tools)."""
    provider = detect_provider_name(model)
    compact_msgs = [
        {"role": m.get("role"), "content": str(m.get("content") or "")[:600]}
        for m in messages[-6:]
    ]
    attrs: dict[str, Any] = {
        SPANDATA.SENTRY_OP: "gen_ai.chat",
        SPANDATA.GEN_AI_OPERATION_NAME: "chat",
        SPANDATA.GEN_AI_AGENT_NAME: AGENT_NAME,
        SPANDATA.GEN_AI_PROVIDER_NAME: provider,
        SPANDATA.GEN_AI_REQUEST_MODEL: model,
        SPANDATA.GEN_AI_CONVERSATION_ID: call_sid,
        SPANDATA.GEN_AI_REQUEST_TEMPERATURE: 0.3,
        SPANDATA.GEN_AI_REQUEST_MAX_TOKENS: 512,
        SPANDATA.GEN_AI_RESPONSE_STREAMING: True,
        SPANDATA.GEN_AI_REQUEST_MESSAGES: _safe_json(compact_msgs, 4000),
        "solarpulse.chat_round": round_idx,
    }
    if reasoning_effort:
        attrs[SPANDATA.GEN_AI_REQUEST_REASONING_LEVEL] = reasoning_effort
    with sentry_sdk.start_span(name=f"chat {model}", attributes=attrs) as span:
        yield span


def record_chat_metrics(
    span: Any,
    *,
    usage: Any | None,
    ttft_ms: float,
    response_text: str,
    tool_calls: list[dict[str, Any]],
    response_model: str | None = None,
) -> None:
    """Attaches token counts, TTFT, response text, and tool-call metadata to a `gen_ai.chat` span."""
    if response_model:
        span.set_attribute(SPANDATA.GEN_AI_RESPONSE_MODEL, response_model)
    if ttft_ms > 0:
        span.set_attribute(SPANDATA.GEN_AI_RESPONSE_TIME_TO_FIRST_TOKEN, round(ttft_ms / 1000.0, 4))
        span.set_attribute("solarpulse.ttft_ms", round(ttft_ms, 1))
    if response_text:
        span.set_attribute(SPANDATA.GEN_AI_RESPONSE_TEXT, response_text[:2000])
    if tool_calls:
        span.set_attribute(SPANDATA.GEN_AI_RESPONSE_TOOL_CALLS, _safe_json(tool_calls, 2500))
    if usage is not None:
        in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        tot_tok = int(getattr(usage, "total_tokens", in_tok + out_tok) or (in_tok + out_tok))
        span.set_attribute(SPANDATA.GEN_AI_USAGE_INPUT_TOKENS, in_tok)
        span.set_attribute(SPANDATA.GEN_AI_USAGE_OUTPUT_TOKENS, out_tok)
        span.set_attribute(SPANDATA.GEN_AI_USAGE_TOTAL_TOKENS, tot_tok)
        comp_det = getattr(usage, "completion_tokens_details", None)
        if comp_det is not None:
            reas = int(getattr(comp_det, "reasoning_tokens", 0) or 0)
            if reas > 0:
                span.set_attribute(SPANDATA.GEN_AI_USAGE_OUTPUT_TOKENS_REASONING, reas)
        prompt_det = getattr(usage, "prompt_tokens_details", None)
        if prompt_det is not None:
            cached = int(getattr(prompt_det, "cached_tokens", 0) or 0)
            if cached > 0:
                span.set_attribute(SPANDATA.GEN_AI_USAGE_INPUT_TOKENS_CACHED, cached)


@contextmanager
def trace_execute_tool(
    *,
    call_sid: str,
    tool_name: str,
    tool_call_id: str,
    args: dict[str, Any],
) -> Iterator[Any]:
    """Starts a sibling `gen_ai.execute_tool` span under `gen_ai.invoke_agent`."""
    attrs: dict[str, Any] = {
        SPANDATA.SENTRY_OP: "gen_ai.execute_tool",
        SPANDATA.GEN_AI_OPERATION_NAME: "execute_tool",
        SPANDATA.GEN_AI_AGENT_NAME: AGENT_NAME,
        SPANDATA.GEN_AI_TOOL_NAME: tool_name,
        "gen_ai.tool.call.id": tool_call_id,
        SPANDATA.GEN_AI_TOOL_INPUT: _safe_json(args, 2000),
        SPANDATA.GEN_AI_CONVERSATION_ID: call_sid,
    }
    with sentry_sdk.start_span(name=f"execute_tool {tool_name}", attributes=attrs) as span:
        yield span


@contextmanager
def trace_subspan(op: str, name: str, attributes: dict[str, Any] | None = None) -> Iterator[Any]:
    """Starts an internal engineering/HTTP sub-span under a tool execution span."""
    attrs: dict[str, Any] = {SPANDATA.SENTRY_OP: op}
    if attributes:
        attrs.update(attributes)
    with sentry_sdk.start_span(name=name, attributes=attrs) as span:
        yield span
