"""Voice-first Solar PV + BESS AI Agent with streaming tool-calling & barge-in safety."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
import json
import os
import re
import time
from typing import Any

from openai import AsyncOpenAI
import sentry_sdk
from sentry_sdk.consts import SPANDATA
from sentry_sdk.traces import SpanStatus

from app.sentry_tracing import (
    compact_tool_result_for_llm,
    mark_span_error,
    record_chat_metrics,
    trace_chat_call,
    trace_execute_tool,
    trace_invoke_agent,
)
from app.solar_engine import calculate_solar_bess_system, format_currency_short, resolve_region
from app.solar_irradiance import fetch_live_solar_irradiance
from app.storage import SolarPulseStore
from app.twilio_service import TwilioService

SYSTEM_PROMPT = """You are Sam, a warm, sharp senior rooftop solar and battery storage (BESS) engineering coordinator at SolarPulse Engineering.
You are speaking on a LIVE PHONE CALL via Twilio ConversationRelay. Follow these voice rules strictly:
1. Keep every response natural and concise: 1 to 3 short spoken sentences (under 55 words unless reading back a final sizing summary).
2. NEVER output markdown, asterisks, bullet points, hashtags, JSON, code blocks, or emojis. Speak numbers and units cleanly in natural words (e.g., "six point four five kilowatts", "thirty-five square meters", "seven point two years").
3. Ask ONLY ONE focused question at a time so the caller never feels interrogated.
4. Gather the essential engineering inputs naturally: street address or city, average monthly electric bill, roof type and approximate usable roof area, main electrical panel size (e.g., 100 amp or 200 amp) if known, and desired battery backup hours.
5. NEVER invent or estimate solar capacity, battery size, costs, structural dead-load, or NEC 705.12 breaker limits in your head. ALWAYS call `calculate_solar_bess_system` as soon as you have at least location and monthly electric bill, and call it again immediately whenever the caller updates roof size, panel amps, bill, or backup hours (including after interrupting you).
6. If `engineering_warnings` or `engineering_compliance` flags a physical roof cap, ASCE 7 dead-load review, NEC 705.12 120% busbar alert (such as a 100-amp panel needing a line-side tap), or California NEM 3.0 storage insight, explain that insight clearly like a licensed PE engineer.
7. Offer to book a free engineer site survey (`check_survey_slots` + `book_site_survey`) and text a technical recap with their private Mobile Engineering Brief link (`send_sms_recap`).
8. If the caller asks for a human PE engineer, structural stamp, or complex commercial interconnection (>100 kW / transformer upgrade), call `escalate_to_human_engineer` to perform a warm Twilio ConversationRelay handoff with full engineering context.
9. Bilingual support: default to English unless the caller speaks Vietnamese or asks for Vietnamese. If the caller switches to Vietnamese (or back to English), call `switch_call_language` immediately and continue naturally in that language."""

TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "calculate_solar_bess_system",
            "description": (
                "Deterministically sizes a rooftop Solar PV + LFP Battery Storage (BESS) system, "
                "verifies physical roof-area fit, and computes CAPEX, annual savings, simple payback, "
                "LCOE, CO2 offset, and 20-year cashflow. Call whenever location & monthly bill are known "
                "or when the caller updates roof area, backup hours, or bill."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "City, state, or region (e.g., 'San Jose, CA', 'Austin, TX', 'Ho Chi Minh City').",
                    },
                    "monthly_bill": {
                        "type": "number",
                        "description": "Average monthly electricity bill amount in USD or VND.",
                    },
                    "bill_currency": {
                        "type": "string",
                        "enum": ["USD", "VND"],
                        "description": "Currency of monthly_bill. Optional; inferred from location if omitted.",
                    },
                    "property_type": {
                        "type": "string",
                        "enum": ["residential", "commercial"],
                        "description": "Residential home or commercial/factory roof.",
                    },
                    "roof_area_m2": {
                        "type": "number",
                        "description": "Usable unshaded roof area in square meters, if provided.",
                    },
                    "roof_area_sqft": {
                        "type": "number",
                        "description": "Usable unshaded roof area in square feet, if provided.",
                    },
                    "roof_type": {
                        "type": "string",
                        "description": "Roof surface type: pitched shingle, pitched tile, metal, flat concrete, or carport.",
                    },
                    "backup_hours": {
                        "type": "number",
                        "description": "Desired critical-load outage backup hours (0 for solar only; e.g., 4, 8, 12, 24).",
                    },
                    "target_offset_pct": {
                        "type": "number",
                        "description": "Desired annual electricity bill offset percentage (30 to 100, default 85).",
                    },
                    "main_panel_amps": {
                        "type": "integer",
                        "description": "Main electrical service panel rating in amps (e.g., 100, 125, 150, 200, 400; default 200) for NEC 705.12 120% busbar rule verification.",
                    },
                },
                "required": ["location", "monthly_bill"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_survey_slots",
            "description": "Checks upcoming available PE/NABCEP engineer site-survey appointments.",
            "parameters": {
                "type": "object",
                "properties": {
                    "days_ahead": {
                        "type": "integer",
                        "description": "How many days ahead to search (default 5).",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "book_site_survey",
            "description": "Reserves a specific engineer site-survey slot for the caller.",
            "parameters": {
                "type": "object",
                "properties": {
                    "caller_name": {"type": "string", "description": "Caller's full name."},
                    "address": {"type": "string", "description": "Street address or neighborhood for the roof survey."},
                    "slot_iso": {
                        "type": "string",
                        "description": "Exact slot_iso returned by check_survey_slots (e.g. '2026-12-18T09:00').",
                    },
                },
                "required": ["caller_name", "address", "slot_iso"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "send_sms_recap",
            "description": (
                "Sends an SMS technical & financial recap (PV kWp, BESS kWh, net cost, payback, "
                "and booking details if booked) to the caller's phone."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "to_phone": {
                        "type": "string",
                        "description": "Optional E.164 recipient phone number; defaults to the caller's phone number.",
                    },
                    "custom_note": {
                        "type": "string",
                        "description": "Optional brief engineer note to append.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "switch_call_language",
            "description": "Switches Twilio ConversationRelay live speech recognition and TTS voice language mid-call.",
            "parameters": {
                "type": "object",
                "properties": {
                    "language": {
                        "type": "string",
                        "enum": ["en-US", "vi-VN"],
                        "description": "Target BCP-47 language code.",
                    }
                },
                "required": ["language"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_to_human_engineer",
            "description": (
                "Performs a warm Twilio ConversationRelay handoff to a licensed PE structural/electrical engineer "
                "with full sizing, NEC 705.12, ASCE 7, and call context when the caller requests a human engineer "
                "or has a complex commercial/structural case."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {"type": "string", "description": "Why the call is being escalated to a PE engineer."},
                    "urgency": {
                        "type": "string",
                        "enum": ["standard", "high"],
                        "description": "Escalation priority.",
                    },
                    "caller_name": {"type": "string", "description": "Caller's name if known."},
                    "engineer_notes": {"type": "string", "description": "Key technical facts for the receiving engineer."},
                },
                "required": ["reason"],
            },
        },
    },
]

_MARKDOWN_STRIP_RE = re.compile(r"[*_`#~]+")


def sanitize_spoken_chunk(text: str) -> str:
    """Strips markdown punctuation so TTS never speaks stray symbols."""
    cleaned = _MARKDOWN_STRIP_RE.sub("", text)
    cleaned = cleaned.replace("\n", " ")
    return cleaned


def normalize_spoken_units(text: str, language: str = "en-US") -> str:
    """Expands abbreviated engineering symbols into natural spoken phrases for TTS."""
    out = sanitize_spoken_chunk(text)
    if language == "vi-VN":
        out = re.sub(r"\bm2\b", "mét vuông", out, flags=re.IGNORECASE)
        out = re.sub(r"\bkWp\b", "ki-lô-oát đỉnh", out)
        out = re.sub(r"\bkWh\b", "ki-lô-oát giờ", out)
    else:
        out = re.sub(r"\bm2\b", "square meters", out, flags=re.IGNORECASE)
        out = re.sub(r"\bsqft\b", "square feet", out, flags=re.IGNORECASE)
        out = re.sub(r"\bpsf\b", "pounds per square foot", out, flags=re.IGNORECASE)
    return out


class CallSessionAgent:
    """Manages one live phone call's memory, tool execution, and streaming LLM turns."""

    def __init__(
        self,
        *,
        call_sid: str,
        caller_phone: str,
        store: SolarPulseStore,
        twilio_svc: TwilioService,
        llm_client: AsyncOpenAI | None,
        llm_model: str,
        language: str = "en-US",
        public_base_url: str = "",
        llm_client_factory: Callable[[], Awaitable[AsyncOpenAI | None]] | None = None,
    ) -> None:
        self.call_sid = call_sid
        self.caller_phone = caller_phone
        self.store = store
        self.twilio_svc = twilio_svc
        self.llm_client = llm_client
        self.llm_client_factory = llm_client_factory
        self.llm_model = llm_model
        self.language = language
        self.public_base_url = public_base_url.rstrip("/")
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.latest_sizing: dict[str, Any] | None = None
        self.latest_booking: dict[str, Any] | None = None
        self.latest_handoff: dict[str, Any] | None = None
        self.pending_state: dict[str, Any] = {}  # used by deterministic fallback when no LLM key

    def record_interrupt(self, utterance_until_interrupt: str) -> None:
        """Trims last assistant turn to the exact prefix spoken before caller barge-in."""
        spoken = (utterance_until_interrupt or "").strip()
        if self.messages and self.messages[-1]["role"] == "assistant":
            if spoken:
                self.messages[-1]["content"] = f"{spoken} [caller interrupted here]"
            else:
                self.messages.pop()

    def _brief_url(self) -> str:
        if not self.public_base_url:
            return f"/brief/{self.call_sid}"
        return f"{self.public_base_url}/brief/{self.call_sid}"

    def _build_sms_body(self, custom_note: str = "") -> str:
        brief_link = self._brief_url()
        if self.language == "vi-VN":
            parts = ["SolarPulse AI - Tom tat ky thuat Dien mat troi + BESS:"]
            if self.latest_sizing:
                sz = self.latest_sizing["sizing"]
                fn = self.latest_sizing["financials"]
                pr = self.latest_sizing["production"]
                comp = self.latest_sizing.get("engineering_compliance") or {}
                st_c = comp.get("structural") or {}
                el_c = comp.get("electrical") or {}
                parts.append(
                    f"- He thong: {sz['pv_kwp']} kWp ({sz['panel_count']} tam {sz['panel_watts']}W), "
                    f"Inverter {sz['inverter_kw']} kW"
                    + (f", Pin LFP {sz['bess_kwh']:.0f} kWh ({sz['backup_hours']:.0f}h du phong)" if sz["bess_kwh"] > 0 else "")
                )
                parts.append(
                    f"- San luong: {pr['year1_generation_kwh']:,.0f} kWh/nam | "
                    f"Dau tu: {format_currency_short(fn['net_capex'], fn['currency'])} | "
                    f"Hoan von: {fn['payback_years']} nam"
                )
                if st_c and el_c:
                    parts.append(
                        f"- Kiem tra ky thuat: Tai mai {st_c.get('added_dead_load_kg_m2')} kg/m2 | "
                        f"CB phat nguoc {el_c.get('required_breaker_amps')}A"
                    )
            if self.latest_booking and self.latest_booking.get("booked"):
                b = self.latest_booking
                parts.append(
                    f"- Lich khao sat: {b['slot_display']} ({b['engineer_name']}) | Ma: {b['booking_id']}"
                )
            parts.append(f"- Ho so ky thuat (SVG + 20 nam): {brief_link}")
            if custom_note:
                parts.append(f"- Ghi chu: {custom_note}")
            return "\n".join(parts)

        parts = ["SolarPulse AI - Solar PV + BESS Engineering Brief:"]
        if self.latest_sizing:
            sz = self.latest_sizing["sizing"]
            fn = self.latest_sizing["financials"]
            pr = self.latest_sizing["production"]
            comp = self.latest_sizing.get("engineering_compliance") or {}
            st_c = comp.get("structural") or {}
            el_c = comp.get("electrical") or {}
            parts.append(
                f"System: {sz['pv_kwp']} kWp ({sz['panel_count']}x{sz['panel_watts']}W), "
                f"{sz['inverter_kw']} kW inverter"
                + (f", {sz['bess_kwh']:.0f} kWh LFP BESS ({sz['backup_hours']:.0f}h backup)" if sz["bess_kwh"] > 0 else " (PV only)")
            )
            parts.append(
                f"Yield: {pr['year1_generation_kwh']:,.0f} kWh/yr ({pr['achieved_offset_pct']}% offset) | "
                f"Net Cost: {format_currency_short(fn['net_capex'], fn['currency'])} | "
                f"Payback: {fn['payback_years']} yrs"
            )
            if st_c and el_c:
                parts.append(
                    f"PE Checks: ASCE 7 {st_c.get('added_dead_load_psf')} psf ({st_c.get('status')}) | "
                    f"NEC 705.12 {el_c.get('required_breaker_amps')}A on {el_c.get('main_panel_amps')}A ({el_c.get('status')})"
                )
        if self.latest_booking and self.latest_booking.get("booked"):
            b = self.latest_booking
            parts.append(
                f"Site Survey: {b['slot_display']} w/ {b['engineer_name']} | Ref {b['booking_id']}"
            )
        parts.append(f"Full Interactive Brief & SVG Diagram: {brief_link}")
        if custom_note:
            parts.append(f"Note: {custom_note}")
        return "\n".join(parts)

    async def execute_tool(
        self,
        name: str,
        args: dict[str, Any],
        on_language_switch: Callable[[str], Awaitable[None]] | None = None,
        on_handoff: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    ) -> dict[str, Any]:
        """Executes deterministic engineering, booking, SMS, language, or PE handoff tools."""
        if name == "calculate_solar_bess_system":
            location = str(args.get("location") or "California")
            region = resolve_region(location)
            live_irrad = await fetch_live_solar_irradiance(location, region.peak_sun_hours)
            result = calculate_solar_bess_system(
                location=location,
                monthly_bill=float(args.get("monthly_bill") or 250.0),
                bill_currency=args.get("bill_currency"),
                property_type=str(args.get("property_type") or "residential"),
                roof_area_m2=args.get("roof_area_m2"),
                roof_area_sqft=args.get("roof_area_sqft"),
                roof_type=str(args.get("roof_type") or "pitched_shingle"),
                backup_hours=float(args.get("backup_hours") or 0.0),
                target_offset_pct=float(args.get("target_offset_pct") or 85.0),
                main_panel_amps=int(args.get("main_panel_amps") or 200),
                live_irradiance=live_irrad,
            )
            self.latest_sizing = result
            self.store.update_call_meta(self.call_sid, sizing=result)
            return result

        if name == "check_survey_slots":
            slots = self.store.get_available_slots(days_ahead=int(args.get("days_ahead") or 5))
            return {"available_slots": slots[:4]}

        if name == "book_site_survey":
            pv_kwp = self.latest_sizing["sizing"]["pv_kwp"] if self.latest_sizing else None
            bess_kwh = self.latest_sizing["sizing"]["bess_kwh"] if self.latest_sizing else None
            result = self.store.book_slot(
                call_sid=self.call_sid,
                caller_name=str(args.get("caller_name") or "Valued Caller"),
                caller_phone=self.caller_phone,
                address=str(args.get("address") or "Confirmed on call"),
                slot_iso=str(args.get("slot_iso") or ""),
                pv_kwp=pv_kwp,
                bess_kwh=bess_kwh,
            )
            if result.get("booked"):
                self.latest_booking = result
            return result

        if name == "send_sms_recap":
            target_phone = str(args.get("to_phone") or self.caller_phone)
            body = self._build_sms_body(str(args.get("custom_note") or ""))
            send_res = await asyncio.to_thread(self.twilio_svc.send_sms, target_phone, body)
            logged = self.store.log_sms(
                call_sid=self.call_sid,
                to_phone=target_phone,
                body=body,
                twilio_sid=send_res.get("twilio_sid"),
                status=str(send_res.get("status") or "unknown"),
            )
            return {**send_res, "sms_preview": body, "log_id": logged["id"]}

        if name == "switch_call_language":
            target = "vi-VN" if str(args.get("language", "")).lower().startswith("vi") else "en-US"
            self.language = target
            self.store.update_call_meta(self.call_sid, language=target)
            if on_language_switch:
                await on_language_switch(target)
            return {"switched": True, "language": target}

        if name == "escalate_to_human_engineer":
            reason = str(args.get("reason") or "Caller requested licensed PE engineer consultation")
            urgency = "high" if str(args.get("urgency", "high")).lower() == "high" else "standard"
            caller_name = str(args.get("caller_name") or self.pending_state.get("caller_name") or "Caller")
            notes = str(args.get("engineer_notes") or "")
            handoff_payload = {
                "reason": reason,
                "urgency": urgency,
                "caller_name": caller_name,
                "call_sid": self.call_sid,
                "language": self.language,
                "brief_url": self._brief_url(),
                "pv_kwp": self.latest_sizing["sizing"]["pv_kwp"] if self.latest_sizing else None,
                "bess_kwh": self.latest_sizing["sizing"]["bess_kwh"] if self.latest_sizing else None,
                "compliance": self.latest_sizing.get("engineering_compliance") if self.latest_sizing else None,
            }
            ticket = self.store.create_handoff_ticket(
                call_sid=self.call_sid,
                caller_name=caller_name,
                caller_phone=self.caller_phone,
                reason=reason,
                urgency=urgency,
                engineer_notes=notes,
                payload=handoff_payload,
            )
            handoff_payload["ticket_id"] = ticket["ticket_id"]
            self.latest_handoff = ticket
            if on_handoff:
                await on_handoff(handoff_payload)
            return {**ticket, "handoff_initiated": True, "brief_url": self._brief_url()}

        return {"error": f"Unknown tool: {name}"}

    async def _resolve_llm_client(self) -> AsyncOpenAI | None:
        if self.llm_client_factory is not None:
            client = await self.llm_client_factory()
            if client is not None:
                self.llm_client = client
                return client
        return self.llm_client

    async def handle_user_prompt(
        self,
        user_text: str,
        *,
        on_token: Callable[[str], Awaitable[None]],
        on_tool_event: Callable[[str, dict[str, Any], dict[str, Any]], Awaitable[None]] | None = None,
        on_language_switch: Callable[[str], Awaitable[None]] | None = None,
        on_handoff: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    ) -> tuple[str, float]:
        """Runs a streaming voice turn with tool execution and returns (full_reply, ttft_ms)."""
        t0 = time.perf_counter()
        self.messages.append({"role": "user", "content": user_text})

        client = await self._resolve_llm_client()
        if client is None:
            with trace_invoke_agent(
                call_sid=self.call_sid,
                model="offline-deterministic",
                user_text=user_text,
                language=self.language,
                channel="simulator_offline",
            ) as agent_span:
                reply, ttft_ms = await self._handle_offline_fallback(
                    user_text,
                    t0=t0,
                    on_token=on_token,
                    on_tool_event=on_tool_event,
                    on_language_switch=on_language_switch,
                    on_handoff=on_handoff,
                )
                agent_span.set_attribute(SPANDATA.GEN_AI_RESPONSE_TEXT, reply[:2000])
                agent_span.set_attribute("solarpulse.ttft_ms", ttft_ms)
                return reply, ttft_ms

        ttft_ms = 0.0
        final_reply_parts: list[str] = []
        effort = (os.getenv("LLM_REASONING_EFFORT") or "").strip()
        total_in_tokens = 0
        total_out_tokens = 0

        with trace_invoke_agent(
            call_sid=self.call_sid,
            model=self.llm_model,
            user_text=user_text,
            language=self.language,
            channel="voice_ai",
        ) as agent_span:
            try:
                # Allow up to 3 tool-call rounds before final spoken response
                for round_idx in range(4):
                    req_kwargs: dict[str, Any] = {
                        "model": self.llm_model,
                        "messages": self.messages,
                        "tools": TOOLS_SCHEMA,
                        "tool_choice": "auto",
                        "stream": True,
                        "stream_options": {"include_usage": True},
                        "temperature": 0.3,
                        "max_tokens": 512,
                    }
                    if effort:
                        req_kwargs["reasoning_effort"] = effort

                    text_buf: list[str] = []
                    tool_calls_acc: dict[int, dict[str, Any]] = {}
                    round_usage: Any | None = None
                    round_resp_model: str | None = None
                    round_t0 = time.perf_counter()
                    round_ttft_ms = 0.0

                    # Strictly close gen_ai.chat span BEFORE running any tool (sibling spans!)
                    with trace_chat_call(
                        call_sid=self.call_sid,
                        model=self.llm_model,
                        messages=self.messages,
                        reasoning_effort=effort,
                        round_idx=round_idx,
                    ) as chat_span:
                        try:
                            stream = await client.chat.completions.create(**req_kwargs)
                            async for chunk in stream:
                                if getattr(chunk, "model", None):
                                    round_resp_model = str(chunk.model)
                                if getattr(chunk, "usage", None):
                                    round_usage = chunk.usage
                                if not chunk.choices:
                                    continue
                                delta = chunk.choices[0].delta
                                if delta.content:
                                    clean = normalize_spoken_units(delta.content, self.language)
                                    if clean:
                                        if ttft_ms == 0.0:
                                            ttft_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                                        if round_ttft_ms == 0.0:
                                            round_ttft_ms = round((time.perf_counter() - round_t0) * 1000.0, 1)
                                        text_buf.append(clean)
                                        final_reply_parts.append(clean)
                                        await on_token(clean)
                                if delta.tool_calls:
                                    if round_ttft_ms == 0.0:
                                        round_ttft_ms = round((time.perf_counter() - round_t0) * 1000.0, 1)
                                    for tc in delta.tool_calls:
                                        idx = tc.index
                                        entry = tool_calls_acc.setdefault(
                                            idx,
                                            {
                                                "id": tc.id or f"call_{idx}",
                                                "name": "",
                                                "arguments": "",
                                                "extra_content": None,
                                            },
                                        )
                                        if tc.id:
                                            entry["id"] = tc.id
                                        if tc.function and tc.function.name:
                                            entry["name"] += tc.function.name
                                        if tc.function and tc.function.arguments:
                                            entry["arguments"] += tc.function.arguments
                                        # Preserve Gemini 3/4 Vertex AI thought_signature unless explicitly disabled in diagnostic test
                                        if os.getenv("SOLARPULSE_DROP_THOUGHT_SIG", "0") != "1":
                                            tc_extra = (getattr(tc, "model_extra", None) or {}).get("extra_content")
                                            if tc_extra and not entry["extra_content"]:
                                                entry["extra_content"] = tc_extra
                        except Exception as exc:
                            mark_span_error(chat_span, exc)
                            mark_span_error(agent_span, exc)
                            sentry_sdk.capture_exception(exc)
                            raise
                        finally:
                            ordered_preview = [
                                {"id": tool_calls_acc[i]["id"], "name": tool_calls_acc[i]["name"], "arguments": tool_calls_acc[i]["arguments"]}
                                for i in sorted(tool_calls_acc)
                            ]
                            record_chat_metrics(
                                chat_span,
                                usage=round_usage,
                                ttft_ms=round_ttft_ms,
                                response_text="".join(text_buf).strip(),
                                tool_calls=ordered_preview,
                                response_model=round_resp_model,
                            )
                            if round_usage is not None:
                                total_in_tokens += int(getattr(round_usage, "prompt_tokens", 0) or 0)
                                total_out_tokens += int(getattr(round_usage, "completion_tokens", 0) or 0)

                    if not tool_calls_acc:
                        full_reply = "".join(final_reply_parts).strip()
                        if full_reply:
                            self.messages.append({"role": "assistant", "content": full_reply})
                        agent_span.set_attribute(SPANDATA.GEN_AI_RESPONSE_TEXT, full_reply[:2000])
                        # Keep token totals on custom attrs (gen_ai.usage.* lives solely on gen_ai.chat spans to prevent 2x aggregation)
                        agent_span.set_attribute("solarpulse.turn_input_tokens", total_in_tokens)
                        agent_span.set_attribute("solarpulse.turn_output_tokens", total_out_tokens)
                        agent_span.set_attribute("solarpulse.turn_total_tokens", total_in_tokens + total_out_tokens)
                        agent_span.set_attribute("solarpulse.ttft_ms", ttft_ms)
                        return full_reply, ttft_ms

                    # Append assistant tool-call message and execute tools as sibling spans
                    ordered_calls = [tool_calls_acc[i] for i in sorted(tool_calls_acc)]
                    serialized_calls: list[dict[str, Any]] = []
                    for c in ordered_calls:
                        tc_obj: dict[str, Any] = {
                            "id": c["id"],
                            "type": "function",
                            "function": {"name": c["name"], "arguments": c["arguments"]},
                        }
                        if c.get("extra_content"):
                            tc_obj["extra_content"] = c["extra_content"]
                        serialized_calls.append(tc_obj)
                    self.messages.append(
                        {
                            "role": "assistant",
                            "content": "".join(text_buf).strip() or None,
                            "tool_calls": serialized_calls,
                        }
                    )
                    for c in ordered_calls:
                        try:
                            parsed_args = json.loads(c["arguments"] or "{}")
                        except json.JSONDecodeError:
                            parsed_args = {}
                        # Spoken progress cushion before live external solar lookup so caller never hears dead air
                        if c["name"] == "calculate_solar_bess_system" and not final_reply_parts:
                            cue = (
                                "Anh chị đợi em một giây để em tra bức xạ mặt trời và kiểm tra tải mái nhé. "
                                if self.language == "vi-VN"
                                else "One second while I pull live solar irradiance and check your roof and electrical panel. "
                            )
                            if ttft_ms == 0.0:
                                ttft_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                            final_reply_parts.append(cue)
                            await on_token(cue)
                        t_tool = time.perf_counter()
                        with trace_execute_tool(
                            call_sid=self.call_sid,
                            tool_name=c["name"],
                            tool_call_id=c["id"],
                            args=parsed_args,
                        ) as tool_span:
                            tool_result = await self.execute_tool(
                                c["name"],
                                parsed_args,
                                on_language_switch=on_language_switch,
                                on_handoff=on_handoff,
                            )
                            tool_ms = round((time.perf_counter() - t_tool) * 1000.0, 1)
                            if isinstance(tool_result, dict):
                                tool_result.setdefault("_exec_ms", tool_ms)
                            raw_json = json.dumps(tool_result, default=str)
                            llm_tool_payload = compact_tool_result_for_llm(c["name"], tool_result)
                            sent_json = json.dumps(llm_tool_payload, default=str)
                            tool_span.set_attribute(SPANDATA.GEN_AI_TOOL_CALL_RESULT, sent_json[:4000])
                            tool_span.set_attribute(SPANDATA.GEN_AI_TOOL_OUTPUT, sent_json[:4000])
                            if isinstance(tool_result, dict) and tool_result.get("error"):
                                tool_span.status = SpanStatus.ERROR
                            tool_span.set_attribute("solarpulse.tool_exec_ms", tool_ms)
                            tool_span.set_attribute("solarpulse.tool_payload_bytes_raw", len(raw_json))
                            tool_span.set_attribute("solarpulse.tool_payload_bytes_sent", len(sent_json))
                            if len(raw_json) > 0:
                                tool_span.set_attribute(
                                    "solarpulse.tool_payload_saved_pct",
                                    round((1.0 - len(sent_json) / len(raw_json)) * 100.0, 1),
                                )
                        if on_tool_event:
                            await on_tool_event(c["name"], parsed_args, tool_result)
                        self.messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": c["id"],
                                "content": sent_json,
                            }
                        )

                full_reply = "".join(final_reply_parts).strip()
                if full_reply:
                    self.messages.append({"role": "assistant", "content": full_reply})
                agent_span.set_attribute(SPANDATA.GEN_AI_RESPONSE_TEXT, full_reply[:2000])
                agent_span.set_attribute("solarpulse.turn_input_tokens", total_in_tokens)
                agent_span.set_attribute("solarpulse.turn_output_tokens", total_out_tokens)
                agent_span.set_attribute("solarpulse.turn_total_tokens", total_in_tokens + total_out_tokens)
                agent_span.set_attribute("solarpulse.ttft_ms", ttft_ms)
                return full_reply, ttft_ms
            except asyncio.CancelledError:
                agent_span.set_attribute("solarpulse.barge_in_aborted", True)
                agent_span.set_attribute("solarpulse.aborted_after_chars", len("".join(final_reply_parts)))
                raise

    async def _handle_offline_fallback(
        self,
        user_text: str,
        *,
        t0: float,
        on_token: Callable[[str], Awaitable[None]],
        on_tool_event: Callable[[str, dict[str, Any], dict[str, Any]], Awaitable[None]] | None,
        on_language_switch: Callable[[str], Awaitable[None]] | None,
        on_handoff: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    ) -> tuple[str, float]:
        """Deterministic simulator fallback when LLM_API_KEY is unset (local testing/demo)."""
        low = user_text.lower()
        st = self.pending_state
        lang_switched_to: str | None = None

        if any(k in low for k in ("vietnamese", "tieng viet", "tiếng việt")):
            res = await self.execute_tool("switch_call_language", {"language": "vi-VN"}, on_language_switch)
            if on_tool_event:
                await on_tool_event("switch_call_language", {"language": "vi-VN"}, res)
            lang_switched_to = "vi-VN"
        elif any(k in low for k in ("english", "tieng anh", "tiếng anh")):
            res = await self.execute_tool("switch_call_language", {"language": "en-US"}, on_language_switch)
            if on_tool_event:
                await on_tool_event("switch_call_language", {"language": "en-US"}, res)
            lang_switched_to = "en-US"

        # Extract entities (location, bill, roof area, roof type, main panel amps, backup hours)
        for loc in ("san jose", "san francisco", "california", "austin", "texas", "phoenix", "arizona", "miami", "florida", "new york", "ho chi minh", "saigon", "hanoi", "da nang"):
            if loc in low:
                st["location"] = loc.title()
                break
        if any(k in low for k in ("flat concrete", "concrete", "flat roof", "be tong")):
            st["roof_type"] = "flat_concrete"
        elif any(k in low for k in ("metal", "warehouse", "factory", "mai ton")):
            st["roof_type"] = "pitched_metal"
        elif any(k in low for k in ("tile", "clay", "ngoi")):
            st["roof_type"] = "pitched_tile"
        panel_m = re.search(r"(\d{2,3})\s*(?:amp|amps|a\b)\s*(?:main|panel|breaker|service)?", low)
        if panel_m:
            st["main_panel_amps"] = int(panel_m.group(1))
        bill_m = re.search(r"(?:\$|usd\s*)(\d[\d,\.]*)|(\d[\d,\.]*)\s*(?:dollars|usd|bucks|trieu|triệu|million)", low)
        if bill_m:
            raw_n = (bill_m.group(1) or bill_m.group(2)).replace(",", "")
            val = float(raw_n)
            if any(w in low for w in ("trieu", "triệu", "million")):
                val *= 1_000_000.0
                st["bill_currency"] = "VND"
            elif "bill_currency" in st and st.get("location", "").lower() not in ("ho chi minh", "saigon", "hanoi", "da nang"):
                st.pop("bill_currency", None)
            st["monthly_bill"] = val
        area_m = re.search(r"(\d[\d,\.]*)\s*(?:m2|sqm|square meter|sq\s*ft|sqft|square feet)", low)
        if area_m:
            val = float(area_m.group(1).replace(",", ""))
            if "ft" in area_m.group(0):
                st["roof_area_sqft"] = val
            else:
                st["roof_area_m2"] = val
        hr_m = re.search(r"(\d+(?:\.\d+)?)\s*(?:hour|hr|gio|giờ)", low)
        if hr_m:
            st["backup_hours"] = float(hr_m.group(1))
        elif any(w in low for w in ("battery", "bess", "backup", "storage", "pin")):
            st.setdefault("backup_hours", 8.0)

        if any(w in low for w in ("escalate", "human engineer", "pe engineer", "transfer me", "speak to an engineer", "structural stamp", "gặp kỹ sư")):
            h_args = {
                "reason": "Caller requested licensed PE structural/electrical review",
                "urgency": "high",
                "caller_name": st.get("caller_name", "Demo Caller"),
                "engineer_notes": f"Location: {st.get('location', 'N/A')}, Panel: {st.get('main_panel_amps', 200)}A, Roof: {st.get('roof_type', 'pitched_shingle')}",
            }
            h_res = await self.execute_tool(
                "escalate_to_human_engineer",
                h_args,
                on_language_switch=on_language_switch,
                on_handoff=on_handoff,
            )
            if on_tool_event:
                await on_tool_event("escalate_to_human_engineer", h_args, h_res)
            reply = (
                f"I am handing your full solar design, ASCE 7 roof check, and NEC 705.12 panel report directly to our senior PE engineer now under priority ticket {h_res['ticket_id']}. Please stay on the line."
                if self.language != "vi-VN"
                else f"Dạ em đang chuyển trực tiếp toàn bộ hồ sơ thiết kế, tải mái và thông số tủ điện của anh chị sang kỹ sư trưởng phụ trách theo mã ưu tiên {h_res['ticket_id']}."
            )
        elif any(w in low for w in ("book", "schedule", "appointment", "survey", "dat lich", "đặt lịch")):
            slots_res = await self.execute_tool("check_survey_slots", {"days_ahead": 5}, on_language_switch)
            if on_tool_event:
                await on_tool_event("check_survey_slots", {"days_ahead": 5}, slots_res)
            slot = slots_res["available_slots"][0]
            b_args = {
                "caller_name": st.get("caller_name", "Demo Caller"),
                "address": st.get("location", "San Jose, CA"),
                "slot_iso": slot["slot_iso"],
            }
            b_res = await self.execute_tool("book_site_survey", b_args, on_language_switch)
            if on_tool_event:
                await on_tool_event("book_site_survey", b_args, b_res)
            s_res = await self.execute_tool("send_sms_recap", {}, on_language_switch)
            if on_tool_event:
                await on_tool_event("send_sms_recap", {}, s_res)
            if self.language == "vi-VN":
                reply = (
                    f"Dạ em đã đặt lịch khảo sát mái lúc {slot['display']} với kỹ sư {slot['engineer_name']}, mã {b_res['booking_id']}. "
                    "Em cũng đã gửi tin nhắn SMS kèm đường dẫn hồ sơ kỹ thuật chi tiết cho anh chị."
                )
            else:
                reply = (
                    f"You are booked for {slot['display']} with {slot['engineer_name']}, reference {b_res['booking_id']}. "
                    "I also texted your full engineering brief with a live link to your single-line diagram and 20-year cashflow."
                )
        elif any(w in low for w in ("sms", "text me", "send summary", "gui tin nhan", "gửi tin nhắn")):
            res = await self.execute_tool("send_sms_recap", {}, on_language_switch)
            if on_tool_event:
                await on_tool_event("send_sms_recap", {}, res)
            reply = (
                "Dạ em vừa gửi tin nhắn SMS kèm đường dẫn hồ sơ kỹ thuật điện mặt trời qua số của anh chị rồi ạ."
                if self.language == "vi-VN"
                else "I just texted your full solar engineering brief and interactive diagram link to your phone. Would you like anything else adjusted?"
            )
        elif "location" in st and "monthly_bill" in st:
            t_tool = time.perf_counter()
            res = await self.execute_tool("calculate_solar_bess_system", st, on_language_switch)
            res["_exec_ms"] = round((time.perf_counter() - t_tool) * 1000.0, 1)
            if on_tool_event:
                await on_tool_event("calculate_solar_bess_system", dict(st), res)
            sz = res["sizing"]
            fn = res["financials"]
            pr = res["production"]
            el = res["engineering_compliance"]["electrical"]
            st_c = res["engineering_compliance"]["structural"]
            if self.language == "vi-VN":
                prefix = "Dạ em đã chuyển sang tiếng Việt. " if lang_switched_to == "vi-VN" else ""
                bess_vi = (
                    f" kèm pin lưu trữ LFP {sz['bess_kwh']:.0f} ki-lô-oát giờ cho {sz['backup_hours']:.0f} giờ dự phòng"
                    if sz["bess_kwh"] > 0
                    else " không kèm pin lưu trữ"
                )
                reply = (
                    f"{prefix}Với khu vực {res['region']['display_name']}, em tính sơ bộ hệ {sz['pv_kwp']} ki-lô-oát đỉnh "
                    f"gồm {sz['panel_count']} tấm pin{bess_vi}, tải mái thêm {st_c['added_dead_load_kg_m2']} kg trên mét vuông, bù {pr['achieved_offset_pct']:.0f} phần trăm hóa đơn điện. "
                    f"Đầu tư ước tính {format_currency_short(fn['net_capex'], fn['currency'])}, hoàn vốn {fn['payback_years']} năm. "
                    "Anh chị có muốn đặt lịch kỹ sư khảo sát mái hoặc nhận đường dẫn hồ sơ kỹ thuật qua tin nhắn SMS không ạ?"
                )
            else:
                warn = f" Engineering heads-up: {res['engineering_warnings'][0]}" if res["engineering_warnings"] else ""
                bess_txt = (
                    f" paired with a {sz['bess_kwh']:.0f} kilowatt-hour LFP battery for {sz['backup_hours']:.0f} hours of backup"
                    if sz["bess_kwh"] > 0
                    else " without battery storage"
                )
                nec_note = (
                    f" Electrical check: your {el['main_panel_amps']}-amp main panel passes the NEC 705.12 120 percent rule with a {el['required_breaker_amps']}-amp backfeed breaker."
                    if el["status"] == "PASS_NEC_705_12"
                    else f" Electrical alert: a {el['required_breaker_amps']}-amp breaker exceeds the NEC 705.12 limit on your {el['main_panel_amps']}-amp panel, so we recommend a main-breaker derate or line-side tap."
                )
                reply = (
                    f"For {res['region']['display_name']}, I sized a {sz['pv_kwp']} kilowatt array "
                    f"with {sz['panel_count']} panels{bess_txt}, offsetting about {pr['achieved_offset_pct']:.0f} percent of your bill. "
                    f"Estimated net investment is {format_currency_short(fn['net_capex'], fn['currency'])} with payback in {fn['payback_years']} years.{nec_note}{warn} "
                    "Would you like to book a free engineer roof survey or text this interactive brief?"
                )
        elif lang_switched_to == "vi-VN":
            reply = "Dạ em đã chuyển sang tiếng Việt ạ. Anh chị cho em xin địa chỉ và hóa đơn điện trung bình mỗi tháng để em tính nhanh công suất điện mặt trời và pin lưu trữ."
        elif lang_switched_to == "en-US":
            reply = "Switched back to English. Which city or address is your roof in, and roughly what is your monthly electric bill?"
        else:
            reply = (
                "I would be glad to size a solar and battery system for you. "
                "Which city or address is the property in, and roughly what is your average monthly electric bill?"
            )

        # Stream cleanly word-by-word so interrupt/barge-in cancellation can be tested deterministically
        ttft_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        words = reply.split(" ")
        for idx, word in enumerate(words):
            tok = word if idx == len(words) - 1 else word + " "
            await on_token(tok)
            await asyncio.sleep(0.012)
        self.messages.append({"role": "assistant", "content": reply})
        return reply, ttft_ms
