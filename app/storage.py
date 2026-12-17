"""SQLite persistence for SolarPulse AI calls, transcripts, sizing, bookings, and SMS."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sqlite3
import threading
from typing import Any


class SolarPulseStore:
    """Thread-safe SQLite repository powering the Live Ops Dashboard & scheduler."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        default_path = Path(__file__).resolve().parent.parent / "data" / "solarpulse.db"
        self.db_path = Path(db_path or os.getenv("SOLARPULSE_DB_PATH") or default_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS calls (
                    call_sid TEXT PRIMARY KEY,
                    caller_phone TEXT NOT NULL,
                    direction TEXT NOT NULL DEFAULT 'inbound',
                    language TEXT NOT NULL DEFAULT 'en-US',
                    status TEXT NOT NULL DEFAULT 'live',
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    barge_in_count INTEGER NOT NULL DEFAULT 0,
                    avg_ttft_ms REAL NOT NULL DEFAULT 0.0,
                    sizing_json TEXT,
                    caller_name TEXT,
                    caller_address TEXT
                );

                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    call_sid TEXT NOT NULL,
                    ts TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    speaker TEXT,
                    text TEXT,
                    meta_json TEXT
                );

                CREATE TABLE IF NOT EXISTS bookings (
                    booking_id TEXT PRIMARY KEY,
                    call_sid TEXT NOT NULL,
                    caller_name TEXT NOT NULL,
                    caller_phone TEXT NOT NULL,
                    address TEXT NOT NULL,
                    slot_iso TEXT NOT NULL UNIQUE,
                    engineer_name TEXT NOT NULL,
                    pv_kwp REAL,
                    bess_kwh REAL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sms_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    call_sid TEXT NOT NULL,
                    to_phone TEXT NOT NULL,
                    body TEXT NOT NULL,
                    twilio_sid TEXT,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS outbound_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    day_utc TEXT NOT NULL,
                    to_phone_masked TEXT NOT NULL,
                    client_ip TEXT NOT NULL,
                    call_sid TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS handoff_tickets (
                    ticket_id TEXT PRIMARY KEY,
                    call_sid TEXT NOT NULL,
                    caller_name TEXT NOT NULL,
                    caller_phone_masked TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    urgency TEXT NOT NULL DEFAULT 'standard',
                    engineer_notes TEXT,
                    payload_json TEXT,
                    status TEXT NOT NULL DEFAULT 'queued_for_pe',
                    created_at TEXT NOT NULL
                );
                """
            )

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    @staticmethod
    def mask_phone(phone: str) -> str:
        s = (phone or "").strip()
        if len(s) <= 4:
            return s or "browser-sim"
        return f"{s[:3]}***{s[-4:]}"

    def upsert_call(
        self,
        call_sid: str,
        caller_phone: str,
        direction: str = "inbound",
        language: str = "en-US",
    ) -> dict[str, Any]:
        now = self._now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO calls (call_sid, caller_phone, direction, language, status, started_at)
                VALUES (?, ?, ?, ?, 'live', ?)
                ON CONFLICT(call_sid) DO UPDATE SET
                    status='live',
                    language=excluded.language
                """,
                (call_sid, caller_phone, direction, language, now),
            )
        return self.get_call(call_sid) or {}

    def update_call_meta(
        self,
        call_sid: str,
        *,
        status: str | None = None,
        language: str | None = None,
        barge_in_inc: int = 0,
        ttft_ms: float | None = None,
        sizing: dict[str, Any] | None = None,
        caller_name: str | None = None,
        caller_address: str | None = None,
    ) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM calls WHERE call_sid = ?", (call_sid,)).fetchone()
            if not row:
                return {}
            new_barge = int(row["barge_in_count"]) + int(barge_in_inc)
            new_ttft = float(row["avg_ttft_ms"])
            if ttft_ms is not None and ttft_ms > 0:
                new_ttft = round(ttft_ms if new_ttft <= 0 else (new_ttft * 0.65 + ttft_ms * 0.35), 1)
            ended_at = self._now_iso() if status == "ended" else row["ended_at"]
            conn.execute(
                """
                UPDATE calls
                SET status = ?,
                    language = ?,
                    ended_at = ?,
                    barge_in_count = ?,
                    avg_ttft_ms = ?,
                    sizing_json = ?,
                    caller_name = ?,
                    caller_address = ?
                WHERE call_sid = ?
                """,
                (
                    status or row["status"],
                    language or row["language"],
                    ended_at,
                    new_barge,
                    new_ttft,
                    json.dumps(sizing) if sizing is not None else row["sizing_json"],
                    caller_name if caller_name is not None else row["caller_name"],
                    caller_address if caller_address is not None else row["caller_address"],
                    call_sid,
                ),
            )
        return self.get_call(call_sid) or {}

    def add_event(
        self,
        call_sid: str,
        kind: str,
        speaker: str | None = None,
        text: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ts = self._now_iso()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO events (call_sid, ts, kind, speaker, text, meta_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (call_sid, ts, kind, speaker, text, json.dumps(meta) if meta else None),
            )
            eid = cur.lastrowid
        return {
            "id": eid,
            "call_sid": call_sid,
            "ts": ts,
            "kind": kind,
            "speaker": speaker,
            "text": text,
            "meta": meta or {},
        }

    def get_available_slots(self, days_ahead: int = 5) -> list[dict[str, str]]:
        """Generates upcoming engineering site-survey slots excluding already-booked ones."""
        with self._lock, self._connect() as conn:
            taken = {
                row["slot_iso"]
                for row in conn.execute("SELECT slot_iso FROM bookings").fetchall()
            }
        now = datetime.now(timezone.utc)
        engineers = ["Alex Nguyen, PE", "Maya Chen, NABCEP", "David Park, PE"]
        slots: list[dict[str, str]] = []
        workdays_seen = 0
        day_offset = 1
        while workdays_seen < max(days_ahead, 1) and day_offset <= max(days_ahead * 2 + 4, 14):
            day = now + timedelta(days=day_offset)
            day_offset += 1
            if day.weekday() == 6:  # Skip Sunday
                continue
            workdays_seen += 1
            for hour, label in ((9, "09:00 AM"), (14, "02:00 PM")):
                iso = day.strftime(f"%Y-%m-%dT{hour:02d}:00")
                if iso in taken:
                    continue
                slots.append(
                    {
                        "slot_iso": iso,
                        "display": f"{day.strftime('%A, %b %d')} at {label}",
                        "engineer_name": engineers[(len(slots) + day.day) % len(engineers)],
                    }
                )
        return slots

    def book_slot(
        self,
        *,
        call_sid: str,
        caller_name: str,
        caller_phone: str,
        address: str,
        slot_iso: str,
        pv_kwp: float | None = None,
        bess_kwh: float | None = None,
    ) -> dict[str, Any]:
        """Books an engineer site-survey slot with strict unique-slot conflict protection."""
        avail = self.get_available_slots(days_ahead=7)
        matched = next((s for s in avail if s["slot_iso"] == slot_iso), None)
        if not matched:
            # Allow fuzzy date/index match or return conflict
            matched = next((s for s in avail if slot_iso.lower() in s["display"].lower()), None)
        if not matched:
            return {
                "booked": False,
                "error": f"Slot '{slot_iso}' is unavailable.",
                "available_slots": avail[:4],
            }

        booking_id = f"SP-{datetime.now(timezone.utc).strftime('%m%d%H%M%S')}"
        now = self._now_iso()
        try:
            with self._lock, self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO bookings
                    (booking_id, call_sid, caller_name, caller_phone, address, slot_iso, engineer_name, pv_kwp, bess_kwh, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        booking_id,
                        call_sid,
                        caller_name.strip(),
                        caller_phone.strip(),
                        address.strip(),
                        matched["slot_iso"],
                        matched["engineer_name"],
                        pv_kwp,
                        bess_kwh,
                        now,
                    ),
                )
        except sqlite3.IntegrityError:
            return {
                "booked": False,
                "error": f"Slot {matched['display']} was just reserved by another caller.",
                "available_slots": self.get_available_slots(days_ahead=7)[:4],
            }

        self.update_call_meta(call_sid, caller_name=caller_name.strip(), caller_address=address.strip())
        return {
            "booked": True,
            "booking_id": booking_id,
            "slot_iso": matched["slot_iso"],
            "slot_display": matched["display"],
            "engineer_name": matched["engineer_name"],
            "caller_name": caller_name.strip(),
            "address": address.strip(),
            "pv_kwp": pv_kwp,
            "bess_kwh": bess_kwh,
        }

    def log_sms(
        self,
        *,
        call_sid: str,
        to_phone: str,
        body: str,
        twilio_sid: str | None,
        status: str,
    ) -> dict[str, Any]:
        now = self._now_iso()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO sms_logs (call_sid, to_phone, body, twilio_sid, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (call_sid, to_phone, body, twilio_sid, status, now),
            )
            sid = cur.lastrowid
        return {
            "id": sid,
            "call_sid": call_sid,
            "to_phone_masked": self.mask_phone(to_phone),
            "body": body,
            "twilio_sid": twilio_sid,
            "status": status,
            "created_at": now,
        }

    def count_outbound_today(self) -> int:
        day_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM outbound_logs WHERE day_utc = ?", (day_utc,)
            ).fetchone()
            return int(row["cnt"]) if row else 0

    def log_outbound_attempt(self, *, to_phone: str, client_ip: str, call_sid: str | None) -> int:
        day_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        now = self._now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO outbound_logs (day_utc, to_phone_masked, client_ip, call_sid, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (day_utc, self.mask_phone(to_phone), client_ip, call_sid, now),
            )
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM outbound_logs WHERE day_utc = ?", (day_utc,)
            ).fetchone()
            return int(row["cnt"]) if row else 1

    def create_handoff_ticket(
        self,
        *,
        call_sid: str,
        caller_name: str,
        caller_phone: str,
        reason: str,
        urgency: str = "high",
        engineer_notes: str = "",
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ticket_id = f"PE-{datetime.now(timezone.utc).strftime('%m%d%H%M%S')}"
        now = self._now_iso()
        masked = self.mask_phone(caller_phone)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO handoff_tickets (
                    ticket_id, call_sid, caller_name, caller_phone_masked,
                    reason, urgency, engineer_notes, payload_json, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'queued_for_pe', ?)
                """,
                (
                    ticket_id,
                    call_sid,
                    caller_name,
                    masked,
                    reason,
                    urgency,
                    engineer_notes,
                    json.dumps(payload or {}),
                    now,
                ),
            )
        return {
            "ticket_id": ticket_id,
            "call_sid": call_sid,
            "caller_name": caller_name,
            "caller_phone_masked": masked,
            "reason": reason,
            "urgency": urgency,
            "engineer_notes": engineer_notes,
            "status": "queued_for_pe",
            "created_at": now,
        }

    def get_call(self, call_sid: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM calls WHERE call_sid = ?", (call_sid,)).fetchone()
            if not row:
                return None
            events = [
                {
                    "id": e["id"],
                    "ts": e["ts"],
                    "kind": e["kind"],
                    "speaker": e["speaker"],
                    "text": e["text"],
                    "meta": json.loads(e["meta_json"]) if e["meta_json"] else {},
                }
                for e in conn.execute(
                    "SELECT * FROM events WHERE call_sid = ? ORDER BY id ASC", (call_sid,)
                ).fetchall()
            ]
            bookings = [
                dict(b)
                for b in conn.execute(
                    "SELECT * FROM bookings WHERE call_sid = ? ORDER BY created_at DESC", (call_sid,)
                ).fetchall()
            ]
            sms = [
                {
                    "id": s["id"],
                    "to_phone_masked": self.mask_phone(s["to_phone"]),
                    "body": s["body"],
                    "twilio_sid": s["twilio_sid"],
                    "status": s["status"],
                    "created_at": s["created_at"],
                }
                for s in conn.execute(
                    "SELECT * FROM sms_logs WHERE call_sid = ? ORDER BY id DESC", (call_sid,)
                ).fetchall()
            ]
            handoffs = [
                {
                    "ticket_id": h["ticket_id"],
                    "caller_name": h["caller_name"],
                    "reason": h["reason"],
                    "urgency": h["urgency"],
                    "engineer_notes": h["engineer_notes"],
                    "status": h["status"],
                    "created_at": h["created_at"],
                }
                for h in conn.execute(
                    "SELECT * FROM handoff_tickets WHERE call_sid = ? ORDER BY created_at DESC",
                    (call_sid,),
                ).fetchall()
            ]
            return {
                "call_sid": row["call_sid"],
                "caller_phone_masked": self.mask_phone(row["caller_phone"]),
                "direction": row["direction"],
                "language": row["language"],
                "status": row["status"],
                "started_at": row["started_at"],
                "ended_at": row["ended_at"],
                "barge_in_count": row["barge_in_count"],
                "avg_ttft_ms": row["avg_ttft_ms"],
                "sizing": json.loads(row["sizing_json"]) if row["sizing_json"] else None,
                "caller_name": row["caller_name"],
                "caller_address": row["caller_address"],
                "events": events,
                "bookings": bookings,
                "sms_logs": sms,
                "handoffs": handoffs,
            }

    def get_dashboard_snapshot(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            call_rows = conn.execute(
                "SELECT call_sid FROM calls ORDER BY started_at DESC, rowid DESC LIMIT 12"
            ).fetchall()
            booking_rows = conn.execute(
                "SELECT booking_id, call_sid, caller_name, caller_phone, address, slot_iso, engineer_name, pv_kwp, bess_kwh, created_at FROM bookings ORDER BY created_at DESC LIMIT 10"
            ).fetchall()
            handoff_rows = conn.execute(
                "SELECT ticket_id, call_sid, caller_name, caller_phone_masked, reason, urgency, engineer_notes, status, created_at FROM handoff_tickets ORDER BY created_at DESC LIMIT 6"
            ).fetchall()
        calls = [c for r in call_rows if (c := self.get_call(r["call_sid"]))]
        bookings = [
            {**dict(b), "caller_phone_masked": self.mask_phone(b["caller_phone"])}
            for b in booking_rows
        ]
        for b in bookings:
            b.pop("caller_phone", None)
        handoffs = [dict(h) for h in handoff_rows]
        all_open = self.get_available_slots(days_ahead=5)
        return {
            "active_call": calls[0] if calls else None,
            "recent_calls": [
                {
                    "call_sid": c["call_sid"],
                    "caller_phone_masked": c["caller_phone_masked"],
                    "direction": c["direction"],
                    "language": c["language"],
                    "status": c["status"],
                    "started_at": c["started_at"],
                    "barge_in_count": c["barge_in_count"],
                    "avg_ttft_ms": c["avg_ttft_ms"],
                    "pv_kwp": c["sizing"]["sizing"]["pv_kwp"] if c["sizing"] else None,
                    "bess_kwh": c["sizing"]["sizing"]["bess_kwh"] if c["sizing"] else None,
                }
                for c in calls
            ],
            "bookings": bookings,
            "handoffs": handoffs,
            "available_slots": all_open[:4],
            "total_available_slots": len(all_open),
        }
