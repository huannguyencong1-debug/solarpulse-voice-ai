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

## Key Features Built for Real Phone Calls

- **True Barge-In Cancellation:** Every spoken turn executes inside a dedicated `asyncio.Task`. When Twilio emits `{"type": "interrupt"}`, the active LLM stream cancels immediately, conversation history trims to `utteranceUntilInterrupt`, and the agent pivots to the caller's correction without talking over them.
- **Physics-Backed Roof & BESS Engineering (Zero Hallucinated Math):** Models 9 regional solar irradiance & utility tariff profiles across the US (CA NEM 3.0, TX, AZ, FL, NY, National Avg) and Vietnam (Ho Chi Minh City, Hanoi, Da Nang). Enforces real roof-area packing limits (`m2/kWp` by roof type), caps capacity automatically if a roof is tight, flags engineering warnings, and simulates 20-year cumulative net cashflow with `0.5%/yr` degradation, `2.5%/yr` tariff escalation, and Year-12 LFP battery refresh.
- **Bilingual Live Switching (`en-US` <-> `vi-VN`):** Defaults to English for international callers and switches ConversationRelay's STT + TTS language seamlessly mid-call via voice request or pressing **`2`** (`DTMF`).
- **Two Ways for Judges to Test Live:** Dial the Twilio hotline directly **OR** open the Live Dashboard, enter a phone number, and click **Call My Phone** (`POST /api/calls/outbound`), plus an offline-ready **Browser Call Simulator** driving the exact same agent and dashboard WebSocket.
- **Production Abuse & Budget Guardrails:** Outbound demo calls enforce per-IP cooldowns (`20s`), destination prefix allowlists (`+1`, `+84`), a persistent SQLite daily cap (`MAX_OUTBOUND_CALLS_PER_DAY=20`), a `10-minute` Twilio call duration cap (`time_limit=600`), and proxy-aware `X-Twilio-Signature` validation for Cloud Run.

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
