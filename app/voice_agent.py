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

from app.solar_engine import calculate_solar_bess_system, format_currency_short
from app.storage import SolarPulseStore
from app.twilio_service import TwilioService

SYSTEM_PROMPT = """You are Sam, a warm, sharp senior rooftop solar and battery storage (BESS) engineering coordinator at SolarPulse Engineering.
You are speaking on a LIVE PHONE CALL via Twilio ConversationRelay. Follow these voice rules strictly:
1. Keep every response natural and concise: 1 to 3 short spoken sentences (under 55 words unless reading back a final sizing summary).
2. NEVER output markdown, asterisks, bullet points, hashtags, JSON, code blocks, or emojis. Speak numbers cleanly in plain words or simple figures (e.g., "eight point six kilowatts", "five point four years").
3. Ask ONLY ONE focused question at a time so the caller never feels interrogated.
4. Gather the essential engineering inputs naturally: city or state, average monthly electric bill, roof type and approximate usable roof area if known, and whether they want outage battery backup (and roughly how many hours).
5. NEVER invent or estimate solar capacity, battery size, costs, or payback in your head. ALWAYS call `calculate_solar_bess_system` as soon as you have at least location and monthly electric bill, and call it again immediately whenever the caller changes roof size, bill, or backup hours (including after interrupting you).
6. If `engineering_warnings` is non-empty (such as roof area capping the system or California NEM 3.0 storage advice), explain that engineering insight clearly like a licensed engineer.
7. Offer to book a free engineer site survey using `check_survey_slots` and `book_site_survey`, and offer to text a technical summary using `send_sms_recap`.
8. Bilingual support: default to English unless the caller speaks Vietnamese or asks for Vietnamese. If the caller switches to Vietnamese (or back to English), call `switch_call_language` immediately and continue naturally in that language."""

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
]

_MARKDOWN_STRIP_RE = re.compile(r"[*_`#~]+")


def sanitize_spoken_chunk(text: str) -> str:
    """Strips markdown punctuation so TTS never speaks stray symbols."""
    cleaned = _MARKDOWN_STRIP_RE.sub("", text)
    cleaned = cleaned.replace("\n", " ")
    return cleaned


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
    ) -> None:
        self.call_sid = call_sid
        self.caller_phone = caller_phone
        self.store = store
        self.twilio_svc = twilio_svc
        self.llm_client = llm_client
        self.llm_model = llm_model
        self.language = language
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.latest_sizing: dict[str, Any] | None = None
        self.latest_booking: dict[str, Any] | None = None
        self.pending_state: dict[str, Any] = {}  # used by deterministic fallback when no LLM key

    def record_interrupt(self, utterance_until_interrupt: str) -> None:
        """Trims last assistant turn to the exact prefix spoken before caller barge-in."""
        spoken = (utterance_until_interrupt or "").strip()
        if self.messages and self.messages[-1]["role"] == "assistant":
            if spoken:
                self.messages[-1]["content"] = f"{spoken} [caller interrupted here]"
            else:
                self.messages.pop()

    def _build_sms_body(self, custom_note: str = "") -> str:
        if self.language == "vi-VN":
            parts = ["SolarPulse AI - Tom tat ky thuat Dien mat troi + BESS:"]
            if self.latest_sizing:
                sz = self.latest_sizing["sizing"]
                fn = self.latest_sizing["financials"]
                pr = self.latest_sizing["production"]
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
            if self.latest_booking and self.latest_booking.get("booked"):
                b = self.latest_booking
                parts.append(
                    f"- Lich khao sat: {b['slot_display']} ({b['engineer_name']}) | Ma: {b['booking_id']}"
                )
            if custom_note:
                parts.append(f"- Ghi chu: {custom_note}")
            return "\n".join(parts)

        parts = ["SolarPulse AI - Solar PV + BESS Engineering Brief:"]
        if self.latest_sizing:
            sz = self.latest_sizing["sizing"]
            fn = self.latest_sizing["financials"]
            pr = self.latest_sizing["production"]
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
        if self.latest_booking and self.latest_booking.get("booked"):
            b = self.latest_booking
            parts.append(
                f"Site Survey: {b['slot_display']} w/ {b['engineer_name']} | Ref {b['booking_id']}"
            )
        if custom_note:
            parts.append(f"Note: {custom_note}")
        return "\n".join(parts)

    async def execute_tool(
        self,
        name: str,
        args: dict[str, Any],
        on_language_switch: Callable[[str], Awaitable[None]] | None = None,
    ) -> dict[str, Any]:
        """Executes deterministic engineering, booking, SMS, or language tools."""
        if name == "calculate_solar_bess_system":
            result = calculate_solar_bess_system(
                location=str(args.get("location") or "California"),
                monthly_bill=float(args.get("monthly_bill") or 250.0),
                bill_currency=args.get("bill_currency"),
                property_type=str(args.get("property_type") or "residential"),
                roof_area_m2=args.get("roof_area_m2"),
                roof_area_sqft=args.get("roof_area_sqft"),
                roof_type=str(args.get("roof_type") or "pitched_shingle"),
                backup_hours=float(args.get("backup_hours") or 0.0),
                target_offset_pct=float(args.get("target_offset_pct") or 85.0),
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

        return {"error": f"Unknown tool: {name}"}

    def _has_real_llm(self) -> bool:
        key = (os.getenv("LLM_API_KEY") or "").strip()
        return bool(self.llm_client is not None and key and not key.startswith("sk-or-gemini") and key != "missing")

    async def handle_user_prompt(
        self,
        user_text: str,
        *,
        on_token: Callable[[str], Awaitable[None]],
        on_tool_event: Callable[[str, dict[str, Any], dict[str, Any]], Awaitable[None]] | None = None,
        on_language_switch: Callable[[str], Awaitable[None]] | None = None,
    ) -> tuple[str, float]:
        """Runs a streaming voice turn with tool execution and returns (full_reply, ttft_ms)."""
        t0 = time.perf_counter()
        self.messages.append({"role": "user", "content": user_text})

        if not self._has_real_llm():
            return await self._handle_offline_fallback(
                user_text,
                t0=t0,
                on_token=on_token,
                on_tool_event=on_tool_event,
                on_language_switch=on_language_switch,
            )

        ttft_ms = 0.0
        final_reply_parts: list[str] = []

        # Allow up to 3 tool-call rounds before final spoken response
        for _ in range(4):
            stream = await self.llm_client.chat.completions.create(  # type: ignore[union-attr]
                model=self.llm_model,
                messages=self.messages,
                tools=TOOLS_SCHEMA,
                tool_choice="auto",
                stream=True,
                temperature=0.35,
                max_tokens=240,
            )
            text_buf: list[str] = []
            tool_calls_acc: dict[int, dict[str, str]] = {}

            async for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta.content:
                    clean = sanitize_spoken_chunk(delta.content)
                    if clean:
                        if ttft_ms == 0.0:
                            ttft_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                        text_buf.append(clean)
                        final_reply_parts.append(clean)
                        await on_token(clean)
                if delta.tool_calls:
                    for tc in delta.tool_calls:
                        idx = tc.index
                        entry = tool_calls_acc.setdefault(
                            idx, {"id": tc.id or f"call_{idx}", "name": "", "arguments": ""}
                        )
                        if tc.id:
                            entry["id"] = tc.id
                        if tc.function and tc.function.name:
                            entry["name"] += tc.function.name
                        if tc.function and tc.function.arguments:
                            entry["arguments"] += tc.function.arguments

            if not tool_calls_acc:
                full_reply = "".join(final_reply_parts).strip()
                if full_reply:
                    self.messages.append({"role": "assistant", "content": full_reply})
                return full_reply, ttft_ms

            # Append assistant tool-call message and execute tools deterministically
            ordered_calls = [tool_calls_acc[i] for i in sorted(tool_calls_acc)]
            self.messages.append(
                {
                    "role": "assistant",
                    "content": "".join(text_buf).strip() or None,
                    "tool_calls": [
                        {
                            "id": c["id"],
                            "type": "function",
                            "function": {"name": c["name"], "arguments": c["arguments"]},
                        }
                        for c in ordered_calls
                    ],
                }
            )
            for c in ordered_calls:
                try:
                    parsed_args = json.loads(c["arguments"] or "{}")
                except json.JSONDecodeError:
                    parsed_args = {}
                tool_result = await self.execute_tool(
                    c["name"], parsed_args, on_language_switch=on_language_switch
                )
                if on_tool_event:
                    await on_tool_event(c["name"], parsed_args, tool_result)
                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": c["id"],
                        "content": json.dumps(tool_result),
                    }
                )

        full_reply = "".join(final_reply_parts).strip()
        if full_reply:
            self.messages.append({"role": "assistant", "content": full_reply})
        return full_reply, ttft_ms

    async def _handle_offline_fallback(
        self,
        user_text: str,
        *,
        t0: float,
        on_token: Callable[[str], Awaitable[None]],
        on_tool_event: Callable[[str, dict[str, Any], dict[str, Any]], Awaitable[None]] | None,
        on_language_switch: Callable[[str], Awaitable[None]] | None,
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

        # Extract numbers and entities for offline deterministic demo (also works inside bilingual switch prompts)
        for loc in ("san jose", "san francisco", "california", "austin", "texas", "phoenix", "arizona", "miami", "florida", "new york", "ho chi minh", "saigon", "hanoi", "da nang"):
            if loc in low:
                st["location"] = loc.title()
                break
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

        if any(w in low for w in ("book", "schedule", "appointment", "survey", "dat lich", "đặt lịch")):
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
                    "Em cũng đã gửi tin nhắn SMS tóm tắt kỹ thuật và xác nhận lịch hẹn cho anh chị."
                )
            else:
                reply = (
                    f"You are booked for {slot['display']} with {slot['engineer_name']}, reference {b_res['booking_id']}. "
                    "I also texted your full system brief and appointment confirmation."
                )
        elif any(w in low for w in ("sms", "text me", "send summary", "gui tin nhan", "gửi tin nhắn")):
            res = await self.execute_tool("send_sms_recap", {}, on_language_switch)
            if on_tool_event:
                await on_tool_event("send_sms_recap", {}, res)
            reply = (
                "Dạ em vừa gửi tin nhắn SMS tóm tắt cấu hình điện mặt trời và pin lưu trữ qua số điện thoại của anh chị rồi ạ."
                if self.language == "vi-VN"
                else "I just texted your full solar and battery engineering summary to your phone. Would you like anything else adjusted?"
            )
        elif "location" in st and "monthly_bill" in st:
            res = await self.execute_tool("calculate_solar_bess_system", st, on_language_switch)
            if on_tool_event:
                await on_tool_event("calculate_solar_bess_system", dict(st), res)
            sz = res["sizing"]
            fn = res["financials"]
            pr = res["production"]
            if self.language == "vi-VN":
                prefix = "Dạ em đã chuyển sang tiếng Việt. " if lang_switched_to == "vi-VN" else ""
                bess_vi = (
                    f" kèm pin lưu trữ LFP {sz['bess_kwh']:.0f} kWh cho {sz['backup_hours']:.0f} giờ dự phòng"
                    if sz["bess_kwh"] > 0
                    else " không kèm pin lưu trữ"
                )
                reply = (
                    f"{prefix}Với khu vực {res['region']['display_name']}, em tính sơ bộ hệ {sz['pv_kwp']} kWp "
                    f"gồm {sz['panel_count']} tấm pin{bess_vi}, bù khoảng {pr['achieved_offset_pct']:.0f} phần trăm hóa đơn điện. "
                    f"Chi phí đầu tư ước tính {format_currency_short(fn['net_capex'], fn['currency'])}, hoàn vốn trong {fn['payback_years']} năm. "
                    "Anh chị có muốn đặt lịch kỹ sư khảo sát mái miễn phí hoặc nhận tin nhắn SMS tóm tắt không ạ?"
                )
            else:
                warn = f" Heads up: {res['engineering_warnings'][0]}" if res["engineering_warnings"] else ""
                bess_txt = (
                    f" paired with a {sz['bess_kwh']:.0f} kilowatt-hour LFP battery for {sz['backup_hours']:.0f} hours of backup"
                    if sz["bess_kwh"] > 0
                    else " without battery storage"
                )
                reply = (
                    f"For {res['region']['display_name']}, I sized a {sz['pv_kwp']} kilowatt array "
                    f"with {sz['panel_count']} panels{bess_txt}, offsetting about {pr['achieved_offset_pct']:.0f} percent of your bill. "
                    f"Estimated net investment is {format_currency_short(fn['net_capex'], fn['currency'])} with payback in {fn['payback_years']} years.{warn} "
                    "Would you like to book a free engineer roof survey or text this summary?"
                )
        elif lang_switched_to == "vi-VN":
            reply = "Dạ em đã chuyển sang tiếng Việt ạ. Anh chị cho em xin tỉnh thành và hóa đơn điện trung bình mỗi tháng để em tính nhanh công suất điện mặt trời và pin lưu trữ."
        elif lang_switched_to == "en-US":
            reply = "Switched back to English. Which city is your roof in, and roughly what is your monthly electric bill?"
        else:
            reply = (
                "I would be glad to size a solar and battery system for you. "
                "Which city is the property in, and roughly what is your average monthly electric bill?"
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
