"""Automated test suite for SolarPulse AI (engine, storage, API, ConversationRelay WS & barge-in)."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient

from app import main as main_mod
from app.sentry_tracing import compact_tool_result_for_llm
from app.solar_engine import calculate_solar_bess_system
from app.storage import SolarPulseStore
from app.voice_agent import sanitize_spoken_chunk


class TestSolarEngine(unittest.TestCase):
    def test_california_residential_with_bess_and_itc(self) -> None:
        res = calculate_solar_bess_system(
            location="San Jose, CA",
            monthly_bill=380.0,
            property_type="residential",
            roof_type="pitched shingle",
            backup_hours=12.0,
        )
        self.assertEqual(res["region"]["key"], "california")
        self.assertEqual(res["financials"]["currency"], "USD")
        self.assertGreater(res["sizing"]["pv_kwp"], 4.0)
        self.assertGreaterEqual(res["sizing"]["bess_kwh"], 10.0)
        self.assertGreater(res["financials"]["incentive_amount"], 0.0)
        self.assertEqual(len(res["financials"]["cashflow_20yr"]), 21)
        self.assertAlmostEqual(
            res["financials"]["cashflow_20yr"][0]["net_cashflow"],
            -res["financials"]["net_capex"],
            places=2,
        )
        self.assertLess(res["financials"]["payback_years"], 15.0)

    def test_tight_roof_triggers_physical_cap_and_warning(self) -> None:
        res = calculate_solar_bess_system(
            location="San Jose, CA",
            monthly_bill=500.0,
            roof_area_m2=28.0,
            roof_type="flat concrete",
            backup_hours=0.0,
            main_panel_amps=100,
        )
        self.assertTrue(res["sizing"]["roof_constrained"])
        self.assertLessEqual(res["sizing"]["required_roof_m2"], 28.5)
        self.assertTrue(any("caps the array" in w for w in res["engineering_warnings"]))
        self.assertTrue(any("NEM 3.0" in w for w in res["engineering_warnings"]))
        # V2.0 PE compliance checks: ASCE 7 flat-roof ballast review + NEC 705.12 100A panel alert
        self.assertEqual(res["engineering_compliance"]["structural"]["status"], "PE_STRUCTURAL_REVIEW")
        self.assertGreater(res["engineering_compliance"]["structural"]["added_dead_load_psf"], 5.0)
        self.assertEqual(res["engineering_compliance"]["electrical"]["status"], "LINE_SIDE_TAP_OR_DERATE")
        self.assertTrue(any("NEC 705.12" in w for w in res["engineering_warnings"]))
        self.assertEqual(len(res["production"]["monthly_generation_12"]), 12)
        self.assertAlmostEqual(
            sum(m["kwh"] for m in res["production"]["monthly_generation_12"]),
            res["production"]["year1_generation_kwh"],
            delta=15,
        )

    def test_standard_200a_panel_passes_nec_705_12_and_asce7(self) -> None:
        res = calculate_solar_bess_system(
            location="San Jose, CA",
            monthly_bill=380.0,
            roof_type="pitched shingle",
            backup_hours=12.0,
            main_panel_amps=200,
        )
        self.assertEqual(res["engineering_compliance"]["structural"]["status"], "PASS_STANDARD")
        self.assertLessEqual(res["engineering_compliance"]["structural"]["added_dead_load_psf"], 4.0)
        self.assertEqual(res["engineering_compliance"]["electrical"]["status"], "PASS_NEC_705_12")
        self.assertLessEqual(
            res["engineering_compliance"]["electrical"]["required_breaker_amps"],
            res["engineering_compliance"]["electrical"]["max_120pct_breaker_amps"],
        )

    def test_vietnam_hcmc_vnd_commercial(self) -> None:
        res = calculate_solar_bess_system(
            location="Ho Chi Minh City",
            monthly_bill=18_000_000.0,
            bill_currency="VND",
            property_type="commercial",
            roof_type="metal factory roof",
            backup_hours=4.0,
        )
        self.assertEqual(res["region"]["key"], "hcmc")
        self.assertEqual(res["financials"]["currency"], "VND")
        self.assertEqual(res["sizing"]["panel_watts"], 550)
        self.assertEqual(res["financials"]["incentive_amount"], 0.0)
        self.assertGreater(res["production"]["co2_offset_tons_per_year"], 10.0)

    def test_spoken_sanitizer_removes_markdown(self) -> None:
        self.assertEqual(sanitize_spoken_chunk("**8.6 kWp** `system`\n#1"), "8.6 kWp system 1")

    def test_sentry_tool_payload_compaction_reduces_llm_tokens(self) -> None:
        import json as _json

        full = calculate_solar_bess_system(
            location="San Jose, CA",
            monthly_bill=380.0,
            roof_area_m2=35.0,
            roof_type="flat concrete",
            backup_hours=12.0,
            main_panel_amps=100,
        )
        compact = compact_tool_result_for_llm("calculate_solar_bess_system", full)
        raw_bytes = len(_json.dumps(full))
        compact_bytes = len(_json.dumps(compact))
        self.assertLess(compact_bytes, raw_bytes * 0.50, "Expected >50% tool JSON reduction for voice LLM")
        self.assertEqual(compact["sizing"]["pv_kwp"], full["sizing"]["pv_kwp"])
        self.assertEqual(compact["compliance"]["nec_status"], "LINE_SIDE_TAP_OR_DERATE")
        self.assertEqual(compact["compliance"]["asce7_status"], "PE_STRUCTURAL_REVIEW")


class TestStorageAndScheduler(unittest.TestCase):
    def test_booking_conflict_prevention(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            st = SolarPulseStore(Path(td) / "test.db")
            st.upsert_call("CALL-1", "+14155551111")
            slots = st.get_available_slots()
            initial_open = len(slots)
            self.assertGreaterEqual(initial_open, 6)
            slot_iso = slots[0]["slot_iso"]

            b1 = st.book_slot(
                call_sid="CALL-1",
                caller_name="Jane Doe",
                caller_phone="+14155551111",
                address="123 Solar Way, San Jose",
                slot_iso=slot_iso,
                pv_kwp=8.6,
                bess_kwh=15.0,
            )
            self.assertTrue(b1["booked"])
            self.assertEqual(st.get_dashboard_snapshot()["total_available_slots"], initial_open - 1)

            # Second caller requesting exact same slot must be prevented cleanly
            st.upsert_call("CALL-2", "+14155552222")
            b2 = st.book_slot(
                call_sid="CALL-2",
                caller_name="John Smith",
                caller_phone="+14155552222",
                address="456 Oak Ave",
                slot_iso=slot_iso,
            )
            self.assertFalse(b2["booked"])
            self.assertIn("available_slots", b2)


class TestFastAPIAndConversationRelayWS(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self._orig_store = main_mod.store
        self._orig_key = os.environ.get("LLM_API_KEY")
        self._orig_vertex = os.environ.get("VERTEX_PROJECT_ID")
        self._orig_offline_solar = os.environ.get("SOLARPULSE_OFFLINE_SOLAR")
        os.environ["LLM_API_KEY"] = ""  # force deterministic offline fallback for unit tests
        os.environ["VERTEX_PROJECT_ID"] = ""
        os.environ["SOLARPULSE_OFFLINE_SOLAR"] = "1"  # deterministic fast irradiance in unit tests
        main_mod.store = SolarPulseStore(Path(self._tmpdir.name) / "api_test.db")
        main_mod.sim_agents.clear()
        main_mod._sim_rate_hits.clear()
        self.client = TestClient(main_mod.app)

    def tearDown(self) -> None:
        main_mod.store = self._orig_store
        if self._orig_key is None:
            os.environ.pop("LLM_API_KEY", None)
        else:
            os.environ["LLM_API_KEY"] = self._orig_key
        if self._orig_vertex is None:
            os.environ.pop("VERTEX_PROJECT_ID", None)
        else:
            os.environ["VERTEX_PROJECT_ID"] = self._orig_vertex
        if self._orig_offline_solar is None:
            os.environ.pop("SOLARPULSE_OFFLINE_SOLAR", None)
        else:
            os.environ["SOLARPULSE_OFFLINE_SOLAR"] = self._orig_offline_solar
        self._tmpdir.cleanup()

    def test_health_index_twiml_and_outbound_validation(self) -> None:
        r_idx = self.client.get("/")
        self.assertEqual(r_idx.status_code, 200)
        self.assertIn("SolarPulse AI", r_idx.text)

        r_h = self.client.get("/health")
        self.assertEqual(r_h.status_code, 200)
        self.assertEqual(r_h.json()["status"], "ok")

        r_twiml = self.client.post("/twiml", data={"CallSid": "CA123"})
        self.assertEqual(r_twiml.status_code, 200)
        self.assertIn("<ConversationRelay", r_twiml.text)
        self.assertIn('interruptible="true"', r_twiml.text)
        self.assertIn('dtmfDetection="true"', r_twiml.text)
        self.assertIn('code="vi-VN"', r_twiml.text)

        r_bad = self.client.post("/api/calls/outbound", json={"to_phone": "not-a-phone"})
        self.assertEqual(r_bad.status_code, 400)

        # Unsupported country prefix must be blocked to protect Twilio credits
        r_geo = self.client.post("/api/calls/outbound", json={"to_phone": "+442079460123"})
        self.assertEqual(r_geo.status_code, 400)
        self.assertIn("restricted to prefixes", r_geo.json()["error"])

        # Daily outbound cap must return HTTP 429 once reached
        orig_cap = os.environ.get("MAX_OUTBOUND_CALLS_PER_DAY")
        try:
            os.environ["MAX_OUTBOUND_CALLS_PER_DAY"] = "2"
            main_mod.store.log_outbound_attempt(to_phone="+14155551111", client_ip="1.1.1.1", call_sid="CA1")
            main_mod.store.log_outbound_attempt(to_phone="+14155552222", client_ip="1.1.1.2", call_sid="CA2")
            r_cap = self.client.post("/api/calls/outbound", json={"to_phone": "+14155553333"})
            self.assertEqual(r_cap.status_code, 429)
            self.assertIn("Daily outbound demo limit", r_cap.json()["error"])
        finally:
            if orig_cap is None:
                os.environ.pop("MAX_OUTBOUND_CALLS_PER_DAY", None)
            else:
                os.environ["MAX_OUTBOUND_CALLS_PER_DAY"] = orig_cap

    def test_browser_simulator_full_engineering_flow(self) -> None:
        r1 = self.client.post(
            "/api/simulate/turn",
            json={"text": "I live in San Jose California and my bill is $380 a month with 12 hours backup."},
        )
        self.assertEqual(r1.status_code, 200)
        d1 = r1.json()
        sid = d1["session_id"]
        self.assertIsNotNone(d1["sizing"])
        self.assertGreater(d1["sizing"]["sizing"]["bess_kwh"], 0)

        # Follow-up tight roof recalculation
        r2 = self.client.post(
            "/api/simulate/turn",
            json={"session_id": sid, "text": "Wait my usable roof is only 30 m2 of flat concrete."},
        )
        self.assertEqual(r2.status_code, 200)
        self.assertTrue(r2.json()["sizing"]["sizing"]["roof_constrained"])

        # Book site survey + SMS recap (includes clickable Mobile Engineering Brief URL)
        r3 = self.client.post(
            "/api/simulate/turn",
            json={"session_id": sid, "text": "Please book the earliest survey and send me an SMS summary."},
        )
        self.assertEqual(r3.status_code, 200)
        d3 = r3.json()
        self.assertTrue(d3["booking"]["booked"])
        self.assertGreaterEqual(len(d3["call"]["sms_logs"]), 1)
        self.assertIn(f"/brief/{sid}", d3["call"]["sms_logs"][0]["body"])

        # Mobile-first printable Engineering Brief HTML endpoint
        r_brief = self.client.get(f"/brief/{sid}")
        self.assertEqual(r_brief.status_code, 200)
        self.assertIn("Preliminary Solar PV &amp; BESS Engineering Brief", r_brief.text)
        self.assertIn("ASCE 7", r_brief.text)
        self.assertIn("NEC 705.12", r_brief.text)
        self.assertIn("12-Month Seasonal Solar Yield", r_brief.text)

    def test_conversation_relay_ws_streaming_interrupt_and_dtmf_language(self) -> None:
        with self.client.websocket_connect("/ws") as ws:
            ws.send_json(
                {
                    "type": "setup",
                    "callSid": "CA_TEST_RELAY_01",
                    "from": "+14155550101",
                    "customParameters": {"direction": "inbound", "initialLanguage": "en-US"},
                }
            )
            ws.send_json(
                {
                    "type": "prompt",
                    "voicePrompt": "My home is in Austin Texas and my bill is $320 a month with 8 hours battery backup.",
                }
            )
            # Receive streaming text frames until last=True
            tokens = []
            while True:
                frame = ws.receive_json()
                self.assertEqual(frame["type"], "text")
                tokens.append(frame["token"])
                if frame["last"]:
                    break
            full_text = "".join(tokens)
            self.assertIn("Texas", full_text)

            # Test barge-in interrupt + immediate recovery
            ws.send_json(
                {
                    "type": "prompt",
                    "voicePrompt": "Can you recalculate for San Jose California with $450 monthly bill and 12 hours backup?",
                }
            )
            first_tok = ws.receive_json()
            self.assertEqual(first_tok["type"], "text")
            ws.send_json({"type": "interrupt", "utteranceUntilInterrupt": first_tok["token"]})

            # Test DTMF key 2 -> live bilingual switch to vi-VN
            ws.send_json({"type": "dtmf", "digit": "2"})
            saw_lang = False
            saw_ack = False
            for _ in range(25):
                frame = ws.receive_json()
                if frame["type"] == "language" and frame["ttsLanguage"] == "vi-VN":
                    saw_lang = True
                elif frame["type"] == "text" and frame["last"] and "tiếng Việt" in frame["token"]:
                    saw_ack = True
                    break
            self.assertTrue(saw_lang, "Expected Twilio ConversationRelay language control frame for vi-VN")
            self.assertTrue(saw_ack, "Expected Vietnamese confirmation utterance after DTMF 2")

        saved = main_mod.store.get_call("CA_TEST_RELAY_01")
        self.assertIsNotNone(saved)
        assert saved is not None
        self.assertEqual(saved["status"], "ended")
        self.assertEqual(saved["language"], "vi-VN")
        self.assertGreaterEqual(saved["barge_in_count"], 1)
        self.assertIsNotNone(saved["sizing"])

    def test_bilingual_vietnamese_single_utterance_switch_and_size(self) -> None:
        r = self.client.post(
            "/api/simulate/turn",
            json={
                "text": "Chuyen sang tieng Viet, nha toi o Ho Chi Minh City hoa don dien 8 trieu moi thang va can pin 6 gio."
            },
        )
        self.assertEqual(r.status_code, 200)
        d = r.json()
        self.assertEqual(d["language"], "vi-VN")
        self.assertIsNotNone(d["sizing"])
        self.assertEqual(d["sizing"]["region"]["key"], "hcmc")
        self.assertEqual(d["sizing"]["financials"]["currency"], "VND")
        self.assertGreater(d["sizing"]["sizing"]["bess_kwh"], 0)
        self.assertIn("tiếng Việt", d["reply"])

    def test_native_conversation_relay_warm_pe_handoff_and_action_webhook(self) -> None:
        with self.client.websocket_connect("/ws") as ws:
            ws.send_json(
                {
                    "type": "setup",
                    "callSid": "CA_HANDOFF_TEST_01",
                    "from": "+14155550177",
                    "customParameters": {"direction": "inbound", "initialLanguage": "en-US"},
                }
            )
            ws.send_json(
                {
                    "type": "prompt",
                    "voicePrompt": "Please escalate me to a human PE engineer for a structural stamp review.",
                }
            )
            saw_end_handoff = False
            handoff_data_str = ""
            for _ in range(80):
                frame = ws.receive_json()
                if frame["type"] == "end":
                    saw_end_handoff = True
                    handoff_data_str = frame.get("handoffData", "")
                    break
            self.assertTrue(saw_end_handoff, "Expected ConversationRelay native end + handoffData frame")
            self.assertIn("ticket_id", handoff_data_str)

        # Verify Twilio <Connect action="/twiml/handoff"> receives HandoffData cleanly
        r_ho = self.client.post(
            "/twiml/handoff",
            data={"CallSid": "CA_HANDOFF_TEST_01", "HandoffData": handoff_data_str},
        )
        self.assertEqual(r_ho.status_code, 200)
        self.assertIn("priority engineering handoff ticket", r_ho.text.lower())

        saved = main_mod.store.get_call("CA_HANDOFF_TEST_01")
        self.assertIsNotNone(saved)
        assert saved is not None
        self.assertGreaterEqual(len(saved["handoffs"]), 1)

    def test_sentry_v3_init_and_payload_compaction(self) -> None:
        import json
        from app.sentry_tracing import compact_tool_result_for_llm, init_sentry

        # Verify sentry-sdk 3.1+ init succeeds cleanly with valid options (no deprecated send_default_pii)
        old_dsn = os.environ.get("SENTRY_DSN")
        try:
            os.environ["SENTRY_DSN"] = "https://00000000000000000000000000000000@o1.ingest.us.sentry.io/1"
            self.assertTrue(init_sentry())
        finally:
            if old_dsn is None:
                os.environ.pop("SENTRY_DSN", None)
            else:
                os.environ["SENTRY_DSN"] = old_dsn
            init_sentry()

        full = calculate_solar_bess_system(
            location="San Jose, CA",
            monthly_bill=420,
            roof_area_m2=35,
            roof_type="flat_concrete",
            main_panel_amps=100,
            backup_hours=12,
        )
        compact = compact_tool_result_for_llm("calculate_solar_bess_system", full)
        raw_len = len(json.dumps(full))
        comp_len = len(json.dumps(compact))
        self.assertLess(comp_len, raw_len * 0.5)
        self.assertEqual(compact["sizing"]["pv_kwp"], full["sizing"]["pv_kwp"])
        self.assertEqual(compact["compliance"]["nec_status"], full["engineering_compliance"]["electrical"]["status"])


if __name__ == "__main__":
    unittest.main()
