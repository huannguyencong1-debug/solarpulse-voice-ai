"""Twilio REST API integration: Outbound Call Trigger, SMS Recap, and Webhook Validation."""

from __future__ import annotations

import os
import re
from typing import Any

from twilio.request_validator import RequestValidator
from twilio.rest import Client

E164_RE = re.compile(r"^\+[1-9]\d{7,14}$")


class TwilioService:
    """Wraps Twilio REST calls with graceful dry-run mode when credentials are unset."""

    def __init__(self) -> None:
        self.account_sid = os.getenv("TWILIO_ACCOUNT_SID", "").strip()
        self.auth_token = os.getenv("TWILIO_AUTH_TOKEN", "").strip()
        self.from_number = os.getenv("TWILIO_PHONE_NUMBER", "").strip()
        self.validate_signatures = os.getenv("VALIDATE_TWILIO_SIGNATURE", "false").lower() == "true"
        raw_prefixes = os.getenv("ALLOWED_OUTBOUND_PREFIXES", "+1,+84")
        self.allowed_outbound_prefixes = tuple(
            p.strip() for p in raw_prefixes.split(",") if p.strip()
        )
        self.max_call_duration_seconds = max(
            60, int(os.getenv("MAX_CALL_DURATION_SECONDS", "600") or "600")
        )

    @property
    def configured(self) -> bool:
        return bool(
            self.account_sid.startswith("AC")
            and len(self.auth_token) >= 16
            and E164_RE.match(self.from_number)
        )

    def _client(self) -> Client:
        return Client(self.account_sid, self.auth_token)

    def verify_signature(self, url: str, params: dict[str, Any], signature: str) -> bool:
        if not self.validate_signatures:
            return True
        if not self.auth_token or not signature:
            return False
        validator = RequestValidator(self.auth_token)
        return bool(validator.validate(url, params, signature))

    def validate_phone(self, phone: str) -> str | None:
        cleaned = re.sub(r"[\s\-().]", "", (phone or "").strip())
        if cleaned.startswith("00"):
            cleaned = "+" + cleaned[2:]
        if not E164_RE.match(cleaned):
            return None
        return cleaned

    def send_sms(self, to_phone: str, body: str) -> dict[str, Any]:
        """Sends an engineering recap SMS via Twilio, or returns a clean dry-run receipt."""
        normalized = self.validate_phone(to_phone)
        if not normalized:
            return {
                "sent": False,
                "status": "invalid_phone",
                "twilio_sid": None,
                "error": "Phone number must be in E.164 format (e.g., +14155551234).",
            }
        if not self.configured:
            return {
                "sent": True,
                "status": "simulated_local",
                "twilio_sid": "SM_SIMULATED_LOCAL",
                "note": "Twilio credentials not configured; SMS logged locally on dashboard.",
            }
        try:
            msg = self._client().messages.create(
                body=body[:1500],
                from_=self.from_number,
                to=normalized,
            )
            return {
                "sent": True,
                "status": msg.status or "queued",
                "twilio_sid": msg.sid,
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "sent": False,
                "status": "twilio_error",
                "twilio_sid": None,
                "error": str(exc),
            }

    def is_allowed_outbound_destination(self, normalized_phone: str) -> bool:
        if not self.allowed_outbound_prefixes:
            return True
        return any(normalized_phone.startswith(p) for p in self.allowed_outbound_prefixes)

    def trigger_outbound_call(self, to_phone: str, twiml_url: str) -> dict[str, Any]:
        """Places a live outbound Twilio call that connects into ConversationRelay."""
        normalized = self.validate_phone(to_phone)
        if not normalized:
            return {
                "ok": False,
                "error": "Phone number must be in E.164 format (e.g., +14155551234 or +84901234567).",
            }
        if not self.is_allowed_outbound_destination(normalized):
            allowed = ", ".join(self.allowed_outbound_prefixes)
            return {
                "ok": False,
                "error": f"Outbound demo calls are restricted to prefixes ({allowed}) to protect hackathon credits.",
            }
        if not self.configured:
            return {
                "ok": False,
                "error": "Twilio live credentials are not configured yet. Use the Browser Simulator below or configure TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, and TWILIO_PHONE_NUMBER.",
            }
        try:
            call = self._client().calls.create(
                to=normalized,
                from_=self.from_number,
                url=twiml_url,
                method="POST",
                time_limit=self.max_call_duration_seconds,
            )
            return {
                "ok": True,
                "call_sid": call.sid,
                "status": call.status or "queued",
                "to": normalized,
            }
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": str(exc)}
