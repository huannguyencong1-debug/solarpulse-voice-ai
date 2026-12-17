# SolarPulse AI — Real-Time Solar PV & Battery Storage (BESS) Voice Engineering Concierge

**Twilio Voice AI Hackathon (Track 1: The Voice AI Agent)**  
**Live Deployment (24/7 Cloud Run):** https://solarpulse-ai-531644132267.us-central1.run.app  
**License:** Apache-2.0

SolarPulse AI is a real-time phone engineering concierge built with **Twilio ConversationRelay**, **FastAPI WebSockets**, **deterministic Python solar/BESS physics & financial modeling**, **automated Twilio SMS technical recaps**, an **Outbound Call Trigger**, and a **synchronized Live Engineering Ops Dashboard**.

Instead of putting a generic chatbot on a phone line, callers speak naturally with **Sam**—an engineering coordinator who never hallucinates kilowatt-hours or payback numbers. Mid-call, Sam invokes deterministic sizing tools, checks physical roof-area constraints, recalculates instantly on caller barge-in interruptions, books an engineer site survey with conflict protection, texts a concise engineering brief via Twilio SMS, and updates a live Single-Line SVG diagram and 20-year cashflow curve in real time.

---

## Architecture

```
Caller Phone / Judge Phone (Inbound Dial OR 1-Click Outbound Trigger)
         |
         v
  Twilio Voice + ConversationRelay (STT + TTS + Barge-In + DTMF + Multi-Language)
         |   wss://<PUBLIC_HOST>/ws  (JSON: setup / prompt / interrupt / dtmf / language / text)
         v
  FastAPI Orchestrator (app/main.py)
   ├── Decoupled WebSocket Receiver + Cancellable asyncio.Task (<50 ms barge-in abort)
   ├── Voice-First Streaming Agent (app/voice_agent.py) + Markdown Spoken Sanitizer
   ├── Deterministic Engineering Tools:
   │     1. calculate_solar_bess_system (app/solar_engine.py — US & VN irradiance, roof-fit gate, 20-yr cashflow)
   │     2. check_survey_slots / book_site_survey (app/storage.py — SQLite conflict-free scheduler)
   │     3. send_sms_recap (app/twilio_service.py — Twilio REST Messages API)
   │     4. switch_call_language (dynamic ConversationRelay EN <-> VI switching via voice or DTMF 1/2)
   └── Live Dashboard Hub (/ws/dashboard -> app/static/index.html)
         ├── Real-Time Transcript, TTFT Latency, Tool Execution & Barge-In Telemetry
         ├── Dynamic Single-Line Engineering Diagram (SVG)
         ├── 20-Year Cumulative Cashflow & Breakeven Curve (SVG)
         └── 1-Click Outbound Call Trigger + Interactive Browser Call Simulator
```

---

## Key Features Built for Real Phone Calls (V2.0)

- **True Barge-In Cancellation:** Every spoken turn executes inside a dedicated `asyncio.Task`. When Twilio emits `{"type": "interrupt"}`, the active LLM stream cancels immediately (`<50 ms`), conversation history trims to `utteranceUntilInterrupt`, and the agent pivots to the caller's correction without talking over them.
- **Live Satellite Solar Irradiance + 12-Month Yield (`Open-Meteo`):** Geocodes real street addresses or cities mid-call (with pre-warmed metro cache and `<2.2s` strict fallback), pulling real 12-month historical solar radiation (`kWh/m2/day`), latitude-optimal tilt angle, and seasonal Jan–Dec generation curves.
- **Authentic PE Engineering Compliance (`ASCE 7-22` + `NEC 705.12`):** Automatically calculates added roof dead-load (`psf` & `kg/m2`) for shingled, tile, metal, and ballasted flat-concrete roofs, and verifies the **NEC 705.12 120% Busbar Rule** against the caller's `100A`/`200A` main panel—flagging line-side taps or structural reviews right on the call.
- **Clickable Mobile Engineering Brief in Twilio SMS (`/brief/<call_sid>`):** Every SMS recap includes a live private link to a mobile-responsive, print-to-PDF Engineering Dossier containing the caller's Single-Line Electrical SVG, 12-month solar yield chart, 20-year cashflow curve, ASCE 7 / NEC 705.12 compliance cards, and confirmed PE survey ticket.
- **Native Twilio ConversationRelay Warm PE Handoff (`handoffData` + `/twiml/handoff`):** Complex commercial or structural-stamp requests cleanly emit Twilio's native `{"type": "end", "handoffData": ...}` escalation payload into `<Connect action="/twiml/handoff">` with a persistent priority ticket and full engineering context.
- **Bilingual Live Switching (`en-US` <-> `vi-VN`):** Defaults to English for international callers and switches ConversationRelay's STT + TTS language seamlessly mid-call via voice request or pressing **`2`** (`DTMF`).
- **Two Ways for Judges to Test Live + Abuse Guardrails:** Dial the Twilio hotline directly **OR** click **Call My Phone** (`POST /api/calls/outbound`), guarded by `20s` per-IP cooldowns, `+1`/`+84` prefix allowlists, persistent SQLite daily cap (`20/day`), `10-minute` call cap (`time_limit=600`), and proxy-aware `X-Twilio-Signature` validation.

---

## Local Setup & Running

```bash
cd 02-twilio-voice-ai
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS / Linux:     source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your LLM_API_KEY and Twilio credentials (Account SID, Auth Token, Phone Number, PUBLIC_HOST)
uvicorn app.main:app --host 0.0.0.0 --port 8080 --reload
```

Open `http://localhost:8080` to view the Live Engineering Ops Dashboard and run interactive browser tests immediately (works even before entering Twilio or LLM credentials via deterministic offline fallback!).

### Run Automated Tests

```bash
python -m unittest discover -s tests -v
```

---

## Connecting Twilio ConversationRelay & 24/7 Cloud Deployment

1. **Deploy 24/7 (Cloud Run / Render / Fly.io):**
   ```bash
   gcloud run deploy solarpulse-ai \
     --source . \
     --region us-central1 \
     --allow-unauthenticated \
     --set-env-vars "PUBLIC_HOST=your-service.run.app,VALIDATE_TWILIO_SIGNATURE=true,TWILIO_ACCOUNT_SID=...,TWILIO_AUTH_TOKEN=...,TWILIO_PHONE_NUMBER=...,LLM_API_KEY=...,LLM_BASE_URL=...,LLM_MODEL=gemini-2.5-flash"
   ```
2. **Configure Twilio Phone Number:**
   - In Twilio Console -> **Phone Numbers** -> **Manage** -> **Active numbers** -> select your number.
   - Under **Voice Configuration** -> **A call comes in** -> set **Webhook** (`HTTP POST`) to `https://<PUBLIC_HOST>/twiml`.
3. **Call the number** (or click **Call My Phone** on `https://<PUBLIC_HOST>/`) and watch the Live Engineering Ops Dashboard update in real time!
