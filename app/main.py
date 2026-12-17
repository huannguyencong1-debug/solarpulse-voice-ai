"""SolarPulse AI — FastAPI + Twilio ConversationRelay + Live Engineering Ops Dashboard.

Key capabilities:
- Twilio ConversationRelay WebSocket (/ws) with decoupled receiver & true asyncio.Task
  cancellation on caller barge-in (`interrupt` event) + DTMF bilingual toggle (1=EN, 2=VI).
- Live Outbound Call Trigger (POST /api/calls/outbound) so hackathon judges can have
  SolarPulse AI call their own phone in one click.
- Synchronized Live Ops Dashboard (/ + /ws/dashboard) streaming live transcripts,
  TTFT latency, barge-in metrics, dynamic Single-Line SVG diagram, 20-year cashflow chart,
  tool calls, survey bookings, and SMS delivery logs.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import time
from typing import Any
from urllib.parse import urlencode
import uuid
from xml.sax.saxutils import quoteattr

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
import httpx
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from app.brief_renderer import render_engineering_brief_html
from app.sentry_tracing import init_sentry, is_sentry_enabled
from app.solar_engine import calculate_solar_bess_system
from app.solar_irradiance import warm_irradiance_cache
from app.storage import SolarPulseStore
from app.twilio_service import TwilioService
from app.voice_agent import CallSessionAgent

load_dotenv()
init_sentry()

STATIC_DIR = Path(__file__).resolve().parent / "static"
PUBLIC_HOST = os.getenv("PUBLIC_HOST", "").strip()
VOICE_LANGUAGE = os.getenv("VOICE_LANGUAGE", "en-US").strip()
VOICE_NAME_EN = os.getenv("VOICE_NAME", "Google.en-US-Journey-F").strip()
VOICE_NAME_VI = os.getenv("VOICE_NAME_VI", "Google.vi-VN-Wavenet-A").strip()
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-2.5-flash").strip()

@asynccontextmanager
async def _lifespan(_app: FastAPI):
    asyncio.create_task(warm_irradiance_cache())
    yield


app = FastAPI(
    title="SolarPulse AI — Twilio Voice AI Solar & BESS Engineering Concierge",
    lifespan=_lifespan,
)
store = SolarPulseStore()
twilio_svc = TwilioService()

# Cached Google Cloud Run keyless Vertex AI OAuth2 token (zero API keys stored!)
_vertex_token_cache: dict[str, Any] = {"token": "", "expires_at": 0.0}
_sim_rate_hits: dict[str, list[float]] = {}
_sim_daily_counter: dict[str, Any] = {"day": "", "count": 0}


def _vertex_base_url() -> str | None:
    proj = os.getenv("VERTEX_PROJECT_ID", "").strip()
    if not proj:
        return None
    loc = os.getenv("VERTEX_LOCATION", "global").strip() or "global"
    host = "aiplatform.googleapis.com" if loc == "global" else f"{loc}-aiplatform.googleapis.com"
    return f"https://{host}/v1/projects/{proj}/locations/{loc}/endpoints/openapi"


async def _get_vertex_access_token() -> str | None:
    now = time.monotonic()
    if _vertex_token_cache["token"] and now < _vertex_token_cache["expires_at"]:
        return str(_vertex_token_cache["token"])
    try:
        async with httpx.AsyncClient() as client:
            r = await client.get(
                "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token",
                headers={"Metadata-Flavor": "Google"},
                timeout=1.5,
            )
            if r.status_code == 200:
                data = r.json()
                tok = str(data.get("access_token") or "")
                exp = float(data.get("expires_in") or 3600)
                if tok:
                    _vertex_token_cache["token"] = tok
                    _vertex_token_cache["expires_at"] = now + max(60.0, exp - 300.0)
                    return tok
    except Exception:
        return None
    return None


def _is_llm_configured() -> bool:
    api_key = os.getenv("LLM_API_KEY", "").strip()
    if api_key and api_key != "missing" and not api_key.startswith("sk-or-gemini"):
        return True
    return bool(os.getenv("VERTEX_PROJECT_ID", "").strip())


async def _make_llm_client_async() -> AsyncOpenAI | None:
    api_key = os.getenv("LLM_API_KEY", "").strip()
    if api_key and api_key != "missing" and not api_key.startswith("sk-or-gemini"):
        return AsyncOpenAI(
            api_key=api_key,
            base_url=os.getenv("LLM_BASE_URL") or None,
        )
    v_url = _vertex_base_url()
    if v_url:
        tok = await _get_vertex_access_token()
        if tok:
            return AsyncOpenAI(api_key=tok, base_url=v_url)
    return None


class DashboardHub:
    """Broadcasts live call, tool, sizing, booking, and SMS updates to connected browsers."""

    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._clients.add(ws)
        await ws.send_text(
            json.dumps({"type": "snapshot", "data": store.get_dashboard_snapshot()})
        )

    def disconnect(self, ws: WebSocket) -> None:
        self._clients.discard(ws)

    async def broadcast(self, payload: dict[str, Any]) -> None:
        if not self._clients:
            return
        msg = json.dumps(payload)
        dead: list[WebSocket] = []
        for ws in list(self._clients):
            try:
                await ws.send_text(msg)
            except Exception:  # noqa: BLE001
                dead.append(ws)
        for ws in dead:
            self._clients.discard(ws)


hub = DashboardHub()
sim_agents: dict[str, CallSessionAgent] = {}
_outbound_rate_limit: dict[str, float] = {}


def _resolve_public_host(request: Request) -> str:
    if PUBLIC_HOST:
        return PUBLIC_HOST.replace("https://", "").replace("http://", "").rstrip("/")
    fwd = request.headers.get("x-forwarded-host") or request.headers.get("host") or "localhost:8080"
    return fwd.strip().rstrip("/")


def _resolve_public_base_url(request: Request) -> str:
    host = _resolve_public_host(request)
    is_local = host.startswith("localhost") or host.startswith("127.")
    scheme = "http" if is_local else request.headers.get("x-forwarded-proto", "https")
    return f"{scheme}://{host}"


class OutboundCallRequest(BaseModel):
    to_phone: str = Field(..., description="Destination phone number in E.164 format, e.g. +14155551234")
    language: str = Field(default="en-US", description="Initial language: en-US or vi-VN")


class SimTurnRequest(BaseModel):
    session_id: str | None = None
    text: str = Field(..., min_length=1, max_length=600)
    caller_phone: str = Field(default="+14155550199")


class DirectCalcRequest(BaseModel):
    location: str
    monthly_bill: float = Field(..., gt=0)
    bill_currency: str | None = None
    property_type: str = "residential"
    roof_area_m2: float | None = None
    roof_area_sqft: float | None = None
    roof_type: str = "pitched_shingle"
    backup_hours: float = 0.0
    target_offset_pct: float = 85.0
    main_panel_amps: int = 200


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/favicon.ico")
async def favicon() -> Response:
    return Response(status_code=204)


@app.get("/brief/{call_sid}", response_class=HTMLResponse)
async def engineering_brief(call_sid: str) -> HTMLResponse:
    """Serves a mobile-first, print-to-PDF Engineering Dossier linked inside Twilio SMS."""
    call = store.get_call(call_sid)
    if not call:
        raise HTTPException(status_code=404, detail="Engineering brief not found")
    return HTMLResponse(content=render_engineering_brief_html(call))


@app.get("/health")
async def health() -> dict[str, Any]:
    daily_limit = max(1, int(os.getenv("MAX_OUTBOUND_CALLS_PER_DAY", "20") or "20"))
    return {
        "status": "ok",
        "service": "solarpulse-ai",
        "twilio_configured": twilio_svc.configured,
        "twilio_phone_number": twilio_svc.from_number if twilio_svc.configured else None,
        "llm_configured": _is_llm_configured(),
        "llm_provider": "vertex_ai_keyless" if (not os.getenv("LLM_API_KEY", "").strip() and os.getenv("VERTEX_PROJECT_ID", "").strip()) else ("api_key" if _is_llm_configured() else "offline_deterministic"),
        "llm_model": LLM_MODEL,
        "sentry_enabled": is_sentry_enabled(),
        "compact_tool_json": os.getenv("COMPACT_TOOL_JSON", "true").lower() != "false",
        "outbound_calls_today": store.count_outbound_today(),
        "outbound_daily_limit": daily_limit,
        "allowed_outbound_prefixes": list(twilio_svc.allowed_outbound_prefixes),
    }


@app.get("/api/dashboard")
async def api_dashboard() -> dict[str, Any]:
    daily_limit = max(1, int(os.getenv("MAX_OUTBOUND_CALLS_PER_DAY", "20") or "20"))
    return {
        **store.get_dashboard_snapshot(),
        "twilio_configured": twilio_svc.configured,
        "twilio_phone_number": twilio_svc.from_number if twilio_svc.configured else None,
        "llm_configured": _is_llm_configured(),
        "outbound_calls_today": store.count_outbound_today(),
        "outbound_daily_limit": daily_limit,
    }


@app.get("/api/calls/{call_sid}")
async def api_get_call(call_sid: str) -> dict[str, Any]:
    call = store.get_call(call_sid)
    if not call:
        raise HTTPException(status_code=404, detail="Call not found")
    return call


@app.post("/api/calculate")
async def api_calculate(req: DirectCalcRequest) -> dict[str, Any]:
    return calculate_solar_bess_system(**req.model_dump())


@app.post("/api/calls/outbound")
async def api_outbound_call(req: OutboundCallRequest, request: Request) -> JSONResponse:
    """Triggers a live outbound Twilio call to a judge's phone number with abuse guardrails."""
    client_ip = (
        request.headers.get("x-forwarded-for", "").split(",")[0].strip()
        or (request.client.host if request.client else "unknown")
    )
    now = time.monotonic()
    last = _outbound_rate_limit.get(client_ip, 0.0)
    if now - last < 20.0:
        return JSONResponse(
            status_code=429,
            content={"ok": False, "error": "Please wait 20 seconds between outbound test calls."},
        )
    daily_limit = max(1, int(os.getenv("MAX_OUTBOUND_CALLS_PER_DAY", "20") or "20"))
    used_today = store.count_outbound_today()
    if used_today >= daily_limit:
        return JSONResponse(
            status_code=429,
            content={
                "ok": False,
                "error": f"Daily outbound demo limit reached ({daily_limit}/day). Use the Browser Simulator below or dial the hotline directly.",
            },
        )
    host = _resolve_public_host(request)
    scheme = "http" if host.startswith("localhost") or host.startswith("127.") else "https"
    lang = "vi-VN" if req.language.lower().startswith("vi") else "en-US"
    twiml_url = f"{scheme}://{host}/twiml?{urlencode({'direction': 'outbound', 'lang': lang})}"
    res = await asyncio.to_thread(twilio_svc.trigger_outbound_call, req.to_phone, twiml_url)
    if res.get("ok"):
        _outbound_rate_limit[client_ip] = now
        store.log_outbound_attempt(
            to_phone=req.to_phone, client_ip=client_ip, call_sid=res.get("call_sid")
        )
    return JSONResponse(status_code=200 if res.get("ok") else 400, content=res)


@app.post("/api/simulate/turn")
async def api_simulate_turn(req: SimTurnRequest, request: Request) -> dict[str, Any]:
    """Browser-based turn simulator driving the exact same CallSessionAgent + Live Dashboard."""
    # Lightweight per-IP & daily cap protecting live LLM credits on the public demo desk
    client_ip = (
        request.headers.get("x-forwarded-for", "").split(",")[0].strip()
        or (request.client.host if request.client else "unknown")
    )
    now_m = time.monotonic()
    hits = [t for t in _sim_rate_hits.get(client_ip, []) if now_m - t < 3600.0]
    max_per_hr = max(10, int(os.getenv("MAX_SIM_TURNS_PER_HOUR", "40") or "40"))
    if len(hits) >= max_per_hr:
        raise HTTPException(status_code=429, detail="Simulator hourly limit reached; please try again shortly.")
    today_key = time.strftime("%Y-%m-%d", time.gmtime())
    if _sim_daily_counter["day"] != today_key:
        _sim_daily_counter["day"] = today_key
        _sim_daily_counter["count"] = 0
    max_daily_sim = max(50, int(os.getenv("MAX_SIM_TURNS_PER_DAY", "300") or "300"))
    if _sim_daily_counter["count"] >= max_daily_sim:
        raise HTTPException(status_code=429, detail="Daily simulator demo budget reached.")
    hits.append(now_m)
    _sim_rate_hits[client_ip] = hits
    _sim_daily_counter["count"] += 1

    sid = req.session_id or f"SIM-{uuid.uuid4().hex[:8].upper()}"
    base_url = _resolve_public_base_url(request)
    agent = sim_agents.get(sid)
    if agent is None:
        store.upsert_call(sid, req.caller_phone, direction="browser_sim", language="en-US")
        agent = CallSessionAgent(
            call_sid=sid,
            caller_phone=req.caller_phone,
            store=store,
            twilio_svc=twilio_svc,
            llm_client=await _make_llm_client_async(),
            llm_client_factory=_make_llm_client_async,
            llm_model=LLM_MODEL,
            language="en-US",
            public_base_url=base_url,
        )
        sim_agents[sid] = agent
        await hub.broadcast({"type": "snapshot", "data": store.get_dashboard_snapshot()})

    store.add_event(sid, "transcript", speaker="caller", text=req.text)
    await hub.broadcast({"type": "snapshot", "data": store.get_dashboard_snapshot()})

    tokens: list[str] = []
    handoff_events: list[dict[str, Any]] = []

    async def _on_tok(tok: str) -> None:
        tokens.append(tok)

    async def _on_tool(tool_name: str, args: dict[str, Any], result: dict[str, Any]) -> None:
        store.add_event(
            sid,
            "tool_call",
            speaker="engine",
            text=tool_name,
            meta={"args": args, "result_summary": _summarize_tool_result(tool_name, result)},
        )
        await hub.broadcast({"type": "snapshot", "data": store.get_dashboard_snapshot()})

    async def _on_handoff(payload: dict[str, Any]) -> None:
        handoff_events.append(payload)
        store.add_event(
            sid,
            "handoff",
            speaker="system",
            text=f"Warm PE Escalation ({payload.get('ticket_id')}): {payload.get('reason')}",
            meta=payload,
        )
        await hub.broadcast({"type": "snapshot", "data": store.get_dashboard_snapshot()})

    reply, ttft_ms = await agent.handle_user_prompt(
        req.text, on_token=_on_tok, on_tool_event=_on_tool, on_handoff=_on_handoff
    )
    store.update_call_meta(sid, ttft_ms=ttft_ms)
    store.add_event(sid, "transcript", speaker="agent", text=reply, meta={"ttft_ms": ttft_ms})
    snapshot = store.get_dashboard_snapshot()
    await hub.broadcast({"type": "snapshot", "data": snapshot})

    return {
        "session_id": sid,
        "reply": reply,
        "ttft_ms": ttft_ms,
        "language": agent.language,
        "sizing": agent.latest_sizing,
        "booking": agent.latest_booking,
        "handoff": agent.latest_handoff,
        "brief_url": f"{base_url}/brief/{sid}",
        "call": store.get_call(sid),
    }


def _summarize_tool_result(tool_name: str, result: dict[str, Any]) -> dict[str, Any]:
    if tool_name == "calculate_solar_bess_system" and "sizing" in result:
        irr = result.get("irradiance") or {}
        el = (result.get("engineering_compliance") or {}).get("electrical") or {}
        st = (result.get("engineering_compliance") or {}).get("structural") or {}
        return {
            "pv_kwp": result["sizing"]["pv_kwp"],
            "bess_kwh": result["sizing"]["bess_kwh"],
            "payback_yrs": result["financials"]["payback_years"],
            "source": "satellite" if irr.get("source") == "live_open_meteo_satellite" else "regional",
            "nec_705_12": el.get("status"),
            "asce7_psf": st.get("added_dead_load_psf"),
            "tool_ms": result.get("_exec_ms", irr.get("fetch_ms", 0)),
        }
    if tool_name == "book_site_survey":
        return {"booked": result.get("booked"), "booking_id": result.get("booking_id"), "slot": result.get("slot_display")}
    if tool_name == "send_sms_recap":
        return {"sent": result.get("sent"), "status": result.get("status")}
    if tool_name == "switch_call_language":
        return {"language": result.get("language")}
    if tool_name == "escalate_to_human_engineer":
        return {"ticket_id": result.get("ticket_id"), "urgency": result.get("urgency"), "handoff": True}
    return {"keys": list(result.keys())[:6]}


@app.post("/twiml")
async def twiml_webhook(request: Request) -> Response:
    """Returns TwiML opening a Twilio ConversationRelay WebSocket with bilingual support."""
    form = dict(await request.form())
    sig = request.headers.get("X-Twilio-Signature", "")
    host = _resolve_public_host(request)
    is_local = host.startswith("localhost") or host.startswith("127.")
    ext_scheme = "http" if is_local else request.headers.get("x-forwarded-proto", "https")
    query_str = f"?{request.url.query}" if request.url.query else ""
    external_url = f"{ext_scheme}://{host}{request.url.path}{query_str}"
    if not twilio_svc.verify_signature(external_url, form, sig):
        raise HTTPException(status_code=403, detail="Invalid Twilio signature")

    ws_scheme = "ws" if is_local else "wss"
    lang_param = request.query_params.get("lang") or VOICE_LANGUAGE
    direction = request.query_params.get("direction") or "inbound"
    ws_url = f"{ws_scheme}://{host}/ws"
    base_url = f"{ext_scheme}://{host}"
    handoff_action_url = f"{base_url}/twiml/handoff"

    if lang_param.lower().startswith("vi"):
        greeting = (
            "Xin chào, đây là Sam, kỹ sư tư vấn điện mặt trời và pin lưu trữ của SolarPulse. "
            "Anh chị đang quan tâm lắp hệ thống tại khu vực nào và hóa đơn điện mỗi tháng khoảng bao nhiêu ạ?"
        )
        lang_code = "vi-VN"
        voice_name = VOICE_NAME_VI
    else:
        greeting = (
            "Hi, this is Sam, your solar and battery engineering coordinator at SolarPulse. "
            "Which city is your roof in, and roughly what is your monthly electric bill? "
            "You can also press 2 anytime for Vietnamese."
        )
        lang_code = "en-US"
        voice_name = VOICE_NAME_EN

    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
  <Connect action={quoteattr(handoff_action_url)}>
    <ConversationRelay
      url={quoteattr(ws_url)}
      welcomeGreeting={quoteattr(greeting)}
      welcomeGreetingInterruptible="any"
      language={quoteattr(lang_code)}
      voice={quoteattr(voice_name)}
      interruptible="true"
      dtmfDetection="true"
    >
      <Language code="en-US" ttsProvider="Google" voice={quoteattr(VOICE_NAME_EN)} />
      <Language code="vi-VN" ttsProvider="Google" voice={quoteattr(VOICE_NAME_VI)} />
      <Parameter name="direction" value={quoteattr(direction)} />
      <Parameter name="initialLanguage" value={quoteattr(lang_code)} />
      <Parameter name="publicBaseUrl" value={quoteattr(base_url)} />
    </ConversationRelay>
  </Connect>
</Response>"""
    return Response(content=xml.strip(), media_type="application/xml")


@app.post("/twiml/handoff")
async def twiml_handoff_action(request: Request) -> Response:
    """Twilio <Connect action> callback handling native ConversationRelay warm PE handoffs."""
    form = dict(await request.form())
    call_sid = str(form.get("CallSid") or "")
    raw_handoff = str(form.get("HandoffData") or "").strip()
    if not raw_handoff:
        return Response(content='<?xml version="1.0" encoding="UTF-8"?><Response><Hangup/></Response>', media_type="application/xml")

    try:
        data = json.loads(raw_handoff)
    except json.JSONDecodeError:
        data = {"raw": raw_handoff}

    ticket_id = str(data.get("ticket_id") or "PE-PRIORITY")
    if call_sid:
        store.add_event(
            call_sid,
            "handoff",
            speaker="twilio",
            text=f"Twilio Connect action received handoffData for ticket {ticket_id}",
            meta=data,
        )
        await hub.broadcast({"type": "snapshot", "data": store.get_dashboard_snapshot()})

    escalation_phone = os.getenv("ENGINEER_ESCALATION_PHONE", "").strip()
    if escalation_phone and escalation_phone.startswith("+"):
        xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
  <Say voice="Google.en-US-Journey-F">Connecting you now to our licensed P E solar engineer with priority ticket {ticket_id}.</Say>
  <Dial>{escalation_phone}</Dial>
</Response>"""
    else:
        xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
  <Say voice="Google.en-US-Journey-F">Your priority engineering handoff ticket {ticket_id} is confirmed. Our licensed structural and electrical engineer has your full solar diagram and compliance sheet and will call you back within 15 minutes. Thank you for calling SolarPulse.</Say>
  <Hangup/>
</Response>"""
    return Response(content=xml.strip(), media_type="application/xml")


@app.websocket("/ws/dashboard")
async def dashboard_ws(ws: WebSocket) -> None:
    await hub.connect(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        hub.disconnect(ws)


@app.websocket("/ws")
async def conversation_relay_ws(ws: WebSocket) -> None:
    """Twilio ConversationRelay WebSocket handler with true real-time barge-in cancellation."""
    await ws.accept()
    call_sid = f"CR-{uuid.uuid4().hex[:10]}"
    caller_phone = "unknown"
    agent: CallSessionAgent | None = None
    active_task: asyncio.Task[None] | None = None
    send_lock = asyncio.Lock()

    async def safe_send(payload: dict[str, Any]) -> None:
        async with send_lock:
            await ws.send_text(json.dumps(payload))

    async def cancel_active_response() -> None:
        nonlocal active_task
        if active_task and not active_task.done():
            active_task.cancel()
            try:
                await active_task
            except asyncio.CancelledError:
                pass
        active_task = None

    async def switch_twilio_language(lang_code: str) -> None:
        await safe_send(
            {
                "type": "language",
                "ttsLanguage": lang_code,
                "transcriptionLanguage": lang_code,
            }
        )

    pending_handoff: list[dict[str, Any]] = []

    async def queue_twilio_handoff(payload: dict[str, Any]) -> None:
        pending_handoff.append(payload)
        store.add_event(
            call_sid,
            "handoff",
            speaker="system",
            text=f"Warm PE Escalation queued ({payload.get('ticket_id')}): {payload.get('reason')}",
            meta=payload,
        )
        await hub.broadcast({"type": "snapshot", "data": store.get_dashboard_snapshot()})

    async def run_prompt_turn(user_text: str) -> None:
        assert agent is not None
        store.add_event(call_sid, "transcript", speaker="caller", text=user_text)
        await hub.broadcast({"type": "snapshot", "data": store.get_dashboard_snapshot()})

        async def _on_tok(tok: str) -> None:
            await safe_send({"type": "text", "token": tok, "last": False})

        async def _on_tool(tool_name: str, args: dict[str, Any], result: dict[str, Any]) -> None:
            store.add_event(
                call_sid,
                "tool_call",
                speaker="engine",
                text=tool_name,
                meta={"args": args, "result_summary": _summarize_tool_result(tool_name, result)},
            )
            await hub.broadcast({"type": "snapshot", "data": store.get_dashboard_snapshot()})

        try:
            reply, ttft_ms = await agent.handle_user_prompt(
                user_text,
                on_token=_on_tok,
                on_tool_event=_on_tool,
                on_language_switch=switch_twilio_language,
                on_handoff=queue_twilio_handoff,
            )
            await safe_send({"type": "text", "token": "", "last": True})
            store.update_call_meta(call_sid, ttft_ms=ttft_ms)
            if reply:
                store.add_event(
                    call_sid, "transcript", speaker="agent", text=reply, meta={"ttft_ms": ttft_ms}
                )
            if pending_handoff:
                payload = pending_handoff.pop(0)
                await safe_send({"type": "end", "handoffData": json.dumps(payload)})
            await hub.broadcast({"type": "snapshot", "data": store.get_dashboard_snapshot()})
        except asyncio.CancelledError:
            # Cleanly aborted due to caller barge-in; do not emit trailing last=True
            raise
        except Exception as exc:  # noqa: BLE001
            fallback = (
                "Xin lỗi anh chị, kết nối hơi chậm một chút. Anh chị nhắc lại giúp em nhé?"
                if agent.language == "vi-VN"
                else "Sorry about that brief hiccup. Could you repeat that last detail for me?"
            )
            await safe_send({"type": "text", "token": fallback, "last": True})
            store.add_event(call_sid, "error", speaker="system", text=str(exc))
            await hub.broadcast({"type": "snapshot", "data": store.get_dashboard_snapshot()})

    try:
        while True:
            raw = await ws.receive_text()
            event = json.loads(raw)
            kind = event.get("type")

            if kind == "setup":
                call_sid = str(event.get("callSid") or call_sid)
                custom = event.get("customParameters") or {}
                direction = str(custom.get("direction") or "inbound")
                init_lang = str(custom.get("initialLanguage") or VOICE_LANGUAGE)
                pub_base = str(custom.get("publicBaseUrl") or (f"https://{PUBLIC_HOST}" if PUBLIC_HOST else ""))
                caller_phone = str(
                    event.get("to") if direction == "outbound" else event.get("from") or "unknown"
                )
                store.upsert_call(call_sid, caller_phone, direction=direction, language=init_lang)
                store.add_event(
                    call_sid,
                    "system",
                    speaker="system",
                    text=f"Connected via Twilio ConversationRelay ({direction}, {init_lang})",
                )
                agent = CallSessionAgent(
                    call_sid=call_sid,
                    caller_phone=caller_phone,
                    store=store,
                    twilio_svc=twilio_svc,
                    llm_client=await _make_llm_client_async(),
                    llm_client_factory=_make_llm_client_async,
                    llm_model=LLM_MODEL,
                    language=init_lang,
                    public_base_url=pub_base,
                )
                await hub.broadcast({"type": "snapshot", "data": store.get_dashboard_snapshot()})

            elif kind == "prompt":
                user_text = str(event.get("voicePrompt") or "").strip()
                if not user_text:
                    continue
                if agent is None:
                    store.upsert_call(call_sid, caller_phone)
                    agent = CallSessionAgent(
                        call_sid=call_sid,
                        caller_phone=caller_phone,
                        store=store,
                        twilio_svc=twilio_svc,
                        llm_client=await _make_llm_client_async(),
                        llm_client_factory=_make_llm_client_async,
                        llm_model=LLM_MODEL,
                    )
                await cancel_active_response()
                active_task = asyncio.create_task(run_prompt_turn(user_text))

            elif kind == "interrupt":
                utterance = str(event.get("utteranceUntilInterrupt") or "")
                await cancel_active_response()
                if agent is not None:
                    agent.record_interrupt(utterance)
                store.update_call_meta(call_sid, barge_in_inc=1)
                store.add_event(
                    call_sid,
                    "barge_in",
                    speaker="caller",
                    text=f"Caller interrupted after: {utterance[:120]}",
                )
                await hub.broadcast({"type": "snapshot", "data": store.get_dashboard_snapshot()})

            elif kind == "dtmf":
                digit = str(event.get("digit") or "")
                store.add_event(call_sid, "dtmf", speaker="caller", text=f"Pressed key {digit}")
                if agent is not None and digit in ("1", "2"):
                    await cancel_active_response()
                    target_lang = "vi-VN" if digit == "2" else "en-US"
                    await agent.execute_tool(
                        "switch_call_language",
                        {"language": target_lang},
                        on_language_switch=switch_twilio_language,
                    )
                    ack = (
                        "Dạ em đã chuyển sang tiếng Việt. Anh chị cho em xin khu vực và hóa đơn điện hàng tháng ạ?"
                        if target_lang == "vi-VN"
                        else "Switched to English. How can I help size your solar and battery system?"
                    )
                    await safe_send({"type": "text", "token": ack, "last": True})
                    store.add_event(call_sid, "transcript", speaker="agent", text=ack)
                    await hub.broadcast({"type": "snapshot", "data": store.get_dashboard_snapshot()})

            elif kind == "error":
                store.add_event(
                    call_sid,
                    "error",
                    speaker="twilio",
                    text=str(event.get("description") or event),
                )
                await hub.broadcast({"type": "snapshot", "data": store.get_dashboard_snapshot()})

    except WebSocketDisconnect:
        await cancel_active_response()
        store.update_call_meta(call_sid, status="ended")
        store.add_event(call_sid, "system", speaker="system", text="Call ended cleanly")
        await hub.broadcast({"type": "snapshot", "data": store.get_dashboard_snapshot()})
