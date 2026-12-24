"""Focused security and boundary tests for Standard Webhooks verification."""

from __future__ import annotations

import base64
import hashlib
import hmac
from pathlib import Path
from typing import Any

import pytest

from operator_agent.logging_setup import configure_logging
from operator_agent.store import OperatorStore
from operator_agent.webhook_auth import (
    WebhookSignatureError,
    WebhookValidationError,
    decode_webhook_secret,
    verify_and_parse_json_webhook,
    verify_webhook_request,
)

TEST_RAW_SECRET = b"0123456789abcdef0123456789abcdef"
TEST_WHSEC = "whsec_" + base64.b64encode(TEST_RAW_SECRET).decode("ascii")
NOW_EPOCH = 1_766_500_000


def _sign(msg_id: str, ts: str | int, body: bytes, raw_secret: bytes = TEST_RAW_SECRET) -> str:
    signed = f"{msg_id}.{ts}.".encode("utf-8") + body
    digest = hmac.new(raw_secret, signed, hashlib.sha256).digest()
    return "v1," + base64.b64encode(digest).decode("ascii")


def _headers(msg_id: str, ts: Any, sig: Any) -> dict[str, Any]:
    return {
        "Webhook-Id": msg_id,
        "Webhook-Timestamp": ts,
        "Webhook-Signature": sig,
    }


def test_valid_signature_and_multi_sig_rotation_accepted() -> None:
    body = b'{"type":"mail.reply","data":{"prospect":"omar"}}'
    ts = str(NOW_EPOCH)
    sig_valid = _sign("msg_valid_1", ts, body)
    sig_old_key = _sign("msg_valid_1", ts, body, raw_secret=b"oldkey_oldkey_oldkey_oldkey_old!")
    verified, payload = verify_and_parse_json_webhook(
        raw_body=body,
        headers=_headers("msg_valid_1", ts, f"{sig_old_key} {sig_valid}"),
        secret=TEST_WHSEC,
        now_epoch=NOW_EPOCH,
    )

    assert verified.verified is True
    assert verified.webhook_id == "msg_valid_1"
    assert verified.webhook_timestamp == NOW_EPOCH
    assert payload["type"] == "mail.reply"
    assert TEST_WHSEC not in repr(verified)


def test_invalid_signature_and_body_tampering_rejected_before_json_parse() -> None:
    invalid_json_body = b"{not-valid-json"
    ts = str(NOW_EPOCH)

    # Wrong signature fails with WebhookSignatureError before JSONDecodeError
    bad_sig = _sign("msg_bad", ts, invalid_json_body, raw_secret=b"wrong_wrong_wrong_wrong_wrong_!!")
    with pytest.raises(WebhookSignatureError):
        verify_and_parse_json_webhook(
            raw_body=invalid_json_body,
            headers=_headers("msg_bad", ts, bad_sig),
            secret=TEST_WHSEC,
            now_epoch=NOW_EPOCH,
        )

    # Tampered body after signing fails signature verification
    orig = b'{"amount":10}'
    sig = _sign("msg_tamper", ts, orig)
    tampered = b'{"amount":999}'
    with pytest.raises(WebhookSignatureError):
        verify_webhook_request(
            raw_body=tampered,
            headers=_headers("msg_tamper", ts, sig),
            secret=TEST_WHSEC,
            now_epoch=NOW_EPOCH,
        )


def test_missing_and_malformed_headers_rejected() -> None:
    body = b"{}"
    ts = str(NOW_EPOCH)
    sig = _sign("msg_hdr", ts, body)

    for missing_key in ("webhook-id", "webhook-timestamp", "webhook-signature"):
        hdrs = {
            "webhook-id": "msg_hdr",
            "webhook-timestamp": ts,
            "webhook-signature": sig,
        }
        del hdrs[missing_key]
        with pytest.raises(WebhookValidationError):
            verify_webhook_request(
                raw_body=body,
                headers=hdrs,
                secret=TEST_WHSEC,
                now_epoch=NOW_EPOCH,
            )

    # Conflicting duplicate headers differing only by case
    with pytest.raises(WebhookValidationError):
        verify_webhook_request(
            raw_body=body,
            headers={
                "webhook-id": "id-1",
                "Webhook-Id": "id-2",
                "webhook-timestamp": ts,
                "webhook-signature": sig,
            },
            secret=TEST_WHSEC,
            now_epoch=NOW_EPOCH,
        )


@pytest.mark.parametrize(
    "ts_offset,should_pass",
    [
        (-300, True),
        (300, True),
        (-301, False),
        (301, False),
        (-3600, False),
        (3600, False),
    ],
)
def test_replay_window_300s_boundary_and_expired_future(
    ts_offset: int, should_pass: bool
) -> None:
    body = b'{"event":"ping"}'
    ts = str(NOW_EPOCH + ts_offset)
    sig = _sign("msg_window", ts, body)
    hdrs = _headers("msg_window", ts, sig)

    if should_pass:
        res = verify_webhook_request(
            raw_body=body,
            headers=hdrs,
            secret=TEST_WHSEC,
            now_epoch=NOW_EPOCH,
        )
        assert res.verified is True
    else:
        with pytest.raises(WebhookSignatureError):
            verify_webhook_request(
                raw_body=body,
                headers=hdrs,
                secret=TEST_WHSEC,
                now_epoch=NOW_EPOCH,
            )


@pytest.mark.parametrize(
    "bad_ts",
    ["not-an-int", "1766500000.5", "-100", "", "   ", "1766500000\n"],
)
def test_malformed_timestamps_rejected(bad_ts: str) -> None:
    body = b"{}"
    sig = _sign("msg_bad_ts", "1766500000", body)
    with pytest.raises((WebhookSignatureError, WebhookValidationError)):
        verify_webhook_request(
            raw_body=body,
            headers=_headers("msg_bad_ts", bad_ts, sig),
            secret=TEST_WHSEC,
            now_epoch=NOW_EPOCH,
        )


@pytest.mark.parametrize(
    "bad_sig_header",
    [
        "   ",
        "no_comma_here",
        "v1,not-valid-base64!!!",
        "v1,",
        ",YWJj",
        "v1,YWJj,extra",
        "v2," + base64.b64encode(b"abc").decode("ascii"),
    ],
)
def test_malformed_signatures_rejected(bad_sig_header: str) -> None:
    body = b"{}"
    ts = str(NOW_EPOCH)
    with pytest.raises((WebhookSignatureError, WebhookValidationError)):
        verify_webhook_request(
            raw_body=body,
            headers=_headers("msg_bad_sig", ts, bad_sig_header),
            secret=TEST_WHSEC,
            now_epoch=NOW_EPOCH,
        )


@pytest.mark.parametrize(
    "bad_secret",
    ["", "   ", "raw_no_prefix", "whsec_", "whsec_!not-b64!", "whsec_ YWJj"],
)
def test_malformed_whsec_secrets_rejected(bad_secret: str) -> None:
    with pytest.raises(WebhookSignatureError):
        decode_webhook_secret(bad_secret)


def test_secrets_never_appear_in_errors_logs_or_sqlite(tmp_path: Path) -> None:
    body = b'{"secret_hint":"ok"}'
    ts = str(NOW_EPOCH)
    bad_sig = "v1," + base64.b64encode(b"deadbeef").decode("ascii")

    # Failure error message must never leak TEST_WHSEC or raw secret
    with pytest.raises(WebhookSignatureError) as exc_info:
        verify_webhook_request(
            raw_body=body,
            headers=_headers("msg_err", ts, bad_sig),
            secret=TEST_WHSEC,
            now_epoch=NOW_EPOCH,
        )
    assert TEST_WHSEC not in str(exc_info.value)

    # Logging redacted error and writing verified event into SQLite leaves zero secret on disk
    log_path = tmp_path / "logs" / "webhook.jsonl"
    logger = configure_logging(log_file=log_path, logger_name="operator_agent.test_webhook_sec")
    try:
        logger.warning(
            f"Webhook check failed with secret={TEST_WHSEC}",
            extra={"structured": {"webhook_secret": TEST_WHSEC, "webhook_id": "msg_err"}},
        )
    finally:
        for h in list(logger.handlers):
            logger.removeHandler(h)
            h.close()

    assert TEST_WHSEC not in log_path.read_text(encoding="utf-8")

    db_path = tmp_path / "op.sqlite3"
    store = OperatorStore(db_path)
    store.create_session_idempotent(
        "sess-wh", idempotency_key="k-wh", request_payload={"session_id": "sess-wh"}
    )
    good_sig = _sign("msg_good_db", ts, body)
    verified, parsed = verify_and_parse_json_webhook(
        raw_body=body,
        headers=_headers("msg_good_db", ts, good_sig),
        secret=TEST_WHSEC,
        now_epoch=NOW_EPOCH,
    )
    store.record_event_idempotent(
        "sess-wh",
        event_id=verified.webhook_id,
        event_type="webhook",
        payload={"webhook_secret": TEST_WHSEC, **parsed},
    )
    raw_db = db_path.read_bytes().decode("utf-8", errors="ignore")
    assert TEST_WHSEC not in raw_db
