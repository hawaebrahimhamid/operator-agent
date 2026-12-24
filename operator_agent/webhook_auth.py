"""Standard Webhooks verification failing closed before JSON parsing.

Follows Sim Hours Standard Webhooks signing specification:
- Required headers: `webhook-id`, `webhook-timestamp`, `webhook-signature`
- Replay window: `abs(now_epoch - timestamp) <= 300` seconds
- Secret format: `whsec_<base64>`
- Signed message: `{webhook-id}.{webhook-timestamp}.{raw_body_bytes}` using HMAC-SHA256
- Never logs or includes secrets or signature material in errors or return objects.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import math
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

WEBHOOK_SECRET_PREFIX = "whsec_"
WEBHOOK_TOLERANCE_SECONDS = 300
REQUIRED_WEBHOOK_HEADERS = (
    "webhook-id",
    "webhook-timestamp",
    "webhook-signature",
)

_INTEGER_PATTERN = re.compile(r"^[0-9]+$")


class WebhookAuthError(ValueError):
    """Base error for Standard Webhooks header, timestamp, or signature failures."""


class WebhookValidationError(WebhookAuthError):
    """Raised when webhook headers, raw body, or JSON body fail validation."""


class WebhookSignatureError(WebhookAuthError):
    """Raised when secret, timestamp window, or HMAC verification fails."""


@dataclass(frozen=True)
class VerifiedWebhook:
    """Safe verification outcome containing zero secrets or signature values."""

    webhook_id: str
    webhook_timestamp: int
    verified: bool = True


def _clean_header_value(value: Any, header_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise WebhookValidationError(f"Missing or invalid header {header_name!r}.")
    if any(ch in value for ch in ("\r", "\n", "\x00")):
        raise WebhookValidationError(
            f"Header {header_name!r} contains disallowed control characters."
        )
    return value.strip()


def extract_webhook_headers(headers: Mapping[str, Any]) -> dict[str, str]:
    """Extract required Standard Webhooks headers case-insensitively."""
    if not isinstance(headers, Mapping):
        raise WebhookValidationError("headers must be a mapping.")

    normalized: dict[str, str] = {}
    for raw_key, raw_value in headers.items():
        if not isinstance(raw_key, str):
            raise WebhookValidationError("Header names must be strings.")
        key_lower = raw_key.strip().lower()
        if key_lower in REQUIRED_WEBHOOK_HEADERS:
            cleaned = _clean_header_value(raw_value, key_lower)
            if key_lower in normalized and normalized[key_lower] != cleaned:
                raise WebhookValidationError(f"Conflicting duplicate header {key_lower!r}.")
            normalized[key_lower] = cleaned

    missing = [name for name in REQUIRED_WEBHOOK_HEADERS if name not in normalized]
    if missing:
        raise WebhookValidationError(f"Missing required webhook headers: {missing}.")

    return normalized


def decode_webhook_secret(secret: Any) -> bytes:
    """Decode a `whsec_` base64 secret without ever returning secrets in errors."""
    if not isinstance(secret, str) or not secret.strip():
        raise WebhookSignatureError("Webhook secret must be a non-empty string.")
    if secret != secret.strip() or any(ch.isspace() for ch in secret):
        raise WebhookSignatureError("Webhook secret must not contain whitespace.")
    if not secret.startswith(WEBHOOK_SECRET_PREFIX):
        raise WebhookSignatureError("Webhook secret must start with 'whsec_'.")

    encoded = secret[len(WEBHOOK_SECRET_PREFIX) :]
    if not encoded:
        raise WebhookSignatureError("Webhook secret payload is empty.")

    try:
        decoded = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise WebhookSignatureError("Webhook secret is not valid base64.") from exc

    if not decoded:
        raise WebhookSignatureError("Decoded webhook secret cannot be empty.")
    return decoded


def validate_webhook_timestamp(
    raw_timestamp: Any,
    *,
    now_epoch: int | float | None = None,
    tolerance_seconds: int = WEBHOOK_TOLERANCE_SECONDS,
) -> int:
    """Verify Unix epoch timestamp string falls within `±tolerance_seconds`."""
    current_epoch = time.time() if now_epoch is None else now_epoch
    if (
        isinstance(current_epoch, bool)
        or not isinstance(current_epoch, (int, float))
        or not math.isfinite(current_epoch)
    ):
        raise WebhookValidationError("now_epoch must be a finite numeric Unix timestamp.")

    if (
        isinstance(tolerance_seconds, bool)
        or not isinstance(tolerance_seconds, int)
        or tolerance_seconds < 0
    ):
        raise WebhookValidationError("tolerance_seconds must be a non-negative integer.")

    ts_str = _clean_header_value(raw_timestamp, "webhook-timestamp")
    if not _INTEGER_PATTERN.fullmatch(ts_str):
        raise WebhookSignatureError("webhook-timestamp must be a base-10 Unix epoch integer.")

    ts = int(ts_str)
    if abs(current_epoch - ts) > tolerance_seconds:
        raise WebhookSignatureError(
            f"Webhook timestamp outside allowed ±{tolerance_seconds}s replay window."
        )
    return ts


def parse_v1_signatures(signature_header: str) -> list[str]:
    """Parse space-delimited Standard Webhooks tokens and return all `v1` signatures."""
    tokens = signature_header.split()
    if not tokens:
        raise WebhookSignatureError("webhook-signature header is empty.")

    v1_signatures: list[str] = []
    for token in tokens:
        if "," not in token:
            raise WebhookSignatureError("Malformed token in webhook-signature header.")
        version, _, sig_value = token.partition(",")
        if not version or not sig_value or "," in sig_value:
            raise WebhookSignatureError("Malformed version/signature pair in webhook-signature.")
        if version == "v1":
            try:
                decoded_sig = base64.b64decode(sig_value, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise WebhookSignatureError("Malformed base64 v1 signature.") from exc
            if not decoded_sig:
                raise WebhookSignatureError("Empty decoded v1 signature.")
            v1_signatures.append(sig_value)

    if not v1_signatures:
        raise WebhookSignatureError("webhook-signature contains no v1 signatures.")
    return v1_signatures


def compute_webhook_signature(
    *,
    webhook_id: str,
    webhook_timestamp: str,
    raw_body: bytes,
    secret_bytes: bytes,
) -> str:
    """Compute the Standard Webhooks base64 HMAC-SHA256 signature over raw bytes."""
    if not isinstance(raw_body, bytes):
        raise WebhookValidationError("raw_body must be bytes.")
    if not isinstance(secret_bytes, bytes) or not secret_bytes:
        raise WebhookSignatureError("Decoded secret must be non-empty bytes.")

    signed_payload = f"{webhook_id}.{webhook_timestamp}.".encode("utf-8") + raw_body
    digest = hmac.new(secret_bytes, signed_payload, hashlib.sha256).digest()
    return base64.b64encode(digest).decode("ascii")


def verify_webhook_request(
    *,
    raw_body: bytes,
    headers: Mapping[str, Any],
    secret: str,
    now_epoch: int | float | None = None,
    tolerance_seconds: int = WEBHOOK_TOLERANCE_SECONDS,
) -> VerifiedWebhook:
    """Verify Standard Webhooks headers, replay window, and raw-body HMAC signature."""
    if not isinstance(raw_body, bytes):
        raise WebhookValidationError("raw_body must be bytes.")

    extracted = extract_webhook_headers(headers)
    secret_bytes = decode_webhook_secret(secret)
    timestamp = validate_webhook_timestamp(
        extracted["webhook-timestamp"],
        now_epoch=now_epoch,
        tolerance_seconds=tolerance_seconds,
    )
    candidates = parse_v1_signatures(extracted["webhook-signature"])
    expected = compute_webhook_signature(
        webhook_id=extracted["webhook-id"],
        webhook_timestamp=extracted["webhook-timestamp"],
        raw_body=raw_body,
        secret_bytes=secret_bytes,
    )

    matched = False
    for candidate in candidates:
        if hmac.compare_digest(candidate, expected):
            matched = True

    if not matched:
        raise WebhookSignatureError("Webhook signature verification failed.")

    return VerifiedWebhook(
        webhook_id=extracted["webhook-id"],
        webhook_timestamp=timestamp,
        verified=True,
    )


def _reject_non_finite(token: str) -> Any:
    raise WebhookValidationError(f"Webhook body contains invalid JSON constant {token!r}.")


def verify_and_parse_json_webhook(
    *,
    raw_body: bytes,
    headers: Mapping[str, Any],
    secret: str,
    now_epoch: int | float | None = None,
    tolerance_seconds: int = WEBHOOK_TOLERANCE_SECONDS,
) -> tuple[VerifiedWebhook, dict[str, Any]]:
    """Fail-closed wrapper: verify signature/timestamp strictly before JSON parsing."""
    verified = verify_webhook_request(
        raw_body=raw_body,
        headers=headers,
        secret=secret,
        now_epoch=now_epoch,
        tolerance_seconds=tolerance_seconds,
    )
    try:
        decoded_body = raw_body.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise WebhookValidationError("Webhook body is not valid UTF-8.") from exc

    try:
        parsed = json.loads(decoded_body, parse_constant=_reject_non_finite)
    except json.JSONDecodeError as exc:
        raise WebhookValidationError("Webhook body is not valid JSON.") from exc

    if not isinstance(parsed, dict):
        raise WebhookValidationError("Webhook JSON body must be an object.")
    return verified, parsed
