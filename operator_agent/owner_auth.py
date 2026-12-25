"""Independent HMAC-SHA256 owner authentication verifier for Phase 5.

IMPORTANT SECURITY BOUNDARY:
- This runtime module exposes ONLY proof verification (`OwnerAuthenticator`).
- It intentionally exposes ZERO proof-generation / signing helpers to agents,
  LLM wrappers, or ordinary application callers.
- Signing secrets live strictly in RAM (or dedicated owner-only env vars outside
  YAML registries, SQLite, agent prompts, logs, and JSONL traces).

External Trusted Owner Process Signing Protocol (`operator-owner-auth.v1`):
1. Compute `decision_digest = canonical_decision_digest(decision_details)`.
2. Build `msg = canonical_owner_decision_message(principal_id=..., action=...,
   target_ref=..., decision_digest=..., issued_at_epoch=..., nonce=...)`.
3. Compute `signature = HMAC-SHA256(owner_signing_secret.encode("utf-8"),
   msg.encode("utf-8")).hexdigest()` inside the trusted owner CLI/process.
4. Pass `OwnerDecisionProof(...)` to `ApprovalManager` / `BusinessConfigManager`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import hmac
import json
import os
import time
from typing import Any

from operator_agent.registries import OwnerRegistryEntry
from operator_agent.runtime_state import sanitize_for_persistence

OWNER_AUTH_SECRET_ENV = "OPERATOR_OWNER_AUTH_SECRET"
DELEGATE_AUTH_SECRET_ENV = "OPERATOR_DELEGATE_AUTH_SECRET"
MIN_OWNER_SECRET_LEN = 16
DEFAULT_MAX_PROOF_SKEW_S = 300

# Explicitly block common agent, LLM, and untrusted actor identifiers regardless of registry config.
FORBIDDEN_ACTOR_IDS = frozenset(
    {
        "lead-agent",
        "research-agent",
        "outreach-agent",
        "conversation-agent",
        "pilot-delivery-agent",
        "llm",
        "agent",
        "assistant",
        "model",
        "system",
        "supervisor",
        "prospect",
        "untrusted",
    }
)


class OwnerAuthenticationError(PermissionError):
    """Raised whenever an owner action lacks valid independent authentication."""


class OwnerAuthConfigError(OwnerAuthenticationError):
    """Raised when owner authentication is unconfigured or misconfigured."""


class OwnerReplayError(OwnerAuthenticationError):
    """Raised when an owner proof nonce has already been used."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _validate_secret(secret: str | None, *, label: str) -> str:
    if not isinstance(secret, str) or not secret:
        raise OwnerAuthConfigError(f"{label} is not configured; failing closed.")
    if any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in secret):
        raise OwnerAuthConfigError(f"{label} must not contain whitespace or control characters.")
    if len(secret) < MIN_OWNER_SECRET_LEN:
        raise OwnerAuthConfigError(
            f"{label} must be at least {MIN_OWNER_SECRET_LEN} characters long."
        )
    return secret


def _require_clean_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise OwnerAuthenticationError(f"{field_name} must be a non-empty string.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise OwnerAuthenticationError(f"{field_name} must not contain control characters.")
    return value.strip()


def canonical_decision_digest(details: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 hex digest over decision details."""
    clean = sanitize_for_persistence(dict(details))
    encoded = json.dumps(
        clean,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def canonical_owner_decision_message(
    *,
    principal_id: str,
    action: str,
    target_ref: str,
    decision_digest: str,
    issued_at_epoch: int,
    nonce: str,
) -> str:
    """Return the exact canonical message string verified for HMAC-SHA256 owner proofs."""
    return "\n".join(
        [
            "operator-owner-auth.v1",
            principal_id,
            action,
            target_ref,
            decision_digest,
            str(issued_at_epoch),
            nonce,
        ]
    )


@dataclass(frozen=True)
class OwnerDecisionProof:
    """Detached owner authentication proof produced by a trusted owner process."""

    principal_id: str
    action: str
    target_ref: str
    decision_digest: str
    issued_at_epoch: int
    nonce: str
    signature: str = field(repr=False)

    def __repr__(self) -> str:
        return (
            f"OwnerDecisionProof(principal_id={self.principal_id!r}, "
            f"action={self.action!r}, target_ref={self.target_ref!r}, "
            f"nonce={self.nonce!r}, has_signature={bool(self.signature)})"
        )


@dataclass(frozen=True)
class VerifiedOwnerPrincipal:
    """Verified non-secret owner authentication result."""

    principal_id: str
    is_delegate: bool
    max_spend_usd: float | None
    auth_method: str
    nonce: str
    verified_at_utc: str
    decision_digest: str


class OwnerAuthenticator:
    """Verify detached HMAC-SHA256 owner decision proofs; exposes NO signing helper."""

    def __init__(
        self,
        *,
        owner_signing_secret: str | None = None,
        delegate_signing_secret: str | None = None,
        max_skew_seconds: int = DEFAULT_MAX_PROOF_SKEW_S,
        now_epoch_fn: Callable[[], float] | None = None,
    ) -> None:
        if max_skew_seconds < 1:
            raise ValueError("max_skew_seconds must be >= 1.")
        self._owner_secret: str | None = None
        if owner_signing_secret is not None:
            self._owner_secret = _validate_secret(owner_signing_secret, label="owner_signing_secret")
        self._delegate_secret: str | None = None
        if delegate_signing_secret is not None:
            self._delegate_secret = _validate_secret(
                delegate_signing_secret, label="delegate_signing_secret"
            )
        self._max_skew_seconds = max_skew_seconds
        self._now_epoch_fn = now_epoch_fn or time.time

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        **kwargs: Any,
    ) -> OwnerAuthenticator:
        source = env if env is not None else os.environ
        owner_sec = source.get(OWNER_AUTH_SECRET_ENV)
        delegate_sec = source.get(DELEGATE_AUTH_SECRET_ENV)
        return cls(
            owner_signing_secret=owner_sec.strip() if owner_sec and owner_sec.strip() else None,
            delegate_signing_secret=(
                delegate_sec.strip() if delegate_sec and delegate_sec.strip() else None
            ),
            **kwargs,
        )

    def __repr__(self) -> str:
        return (
            f"OwnerAuthenticator(configured={self.is_configured()}, "
            f"has_delegate_secret={self._delegate_secret is not None})"
        )

    def __str__(self) -> str:
        return self.__repr__()

    def is_configured(self) -> bool:
        return self._owner_secret is not None

    def make_scrubber(self) -> Callable[[str], str]:
        """Return an opaque one-way text scrubber; raw signing secrets stay unexposed."""
        from operator_agent.config import redact_text

        snapshot = tuple(
            sorted(
                {s for s in (self._owner_secret, self._delegate_secret) if isinstance(s, str) and s},
                key=len,
                reverse=True,
            )
        )

        def _scrub(text: str) -> str:
            return redact_text(str(text), secrets=snapshot)

        return _scrub

    def verify_proof(
        self,
        proof: Any,
        *,
        owner: OwnerRegistryEntry,
        expected_action: str,
        expected_target_ref: str,
        expected_details: Mapping[str, Any],
        allow_delegate: bool = True,
        spend_usd: float | None = None,
        require_bounded_spend: bool = False,
        spend_ambiguity_error: str | None = None,
    ) -> VerifiedOwnerPrincipal:
        """Strictly verify owner HMAC proof, identity, timestamp freshness, and payload digest."""
        if self._owner_secret is None:
            raise OwnerAuthConfigError(
                "Owner authentication secret is not configured; failing closed."
            )

        if not isinstance(proof, OwnerDecisionProof):
            raise OwnerAuthenticationError(
                "Missing or invalid OwnerDecisionProof; bare actor_id or dict decisions are rejected."
            )

        principal_id = _require_clean_str(proof.principal_id, "proof.principal_id")
        action = _require_clean_str(proof.action, "proof.action")
        target_ref = _require_clean_str(proof.target_ref, "proof.target_ref")
        digest = _require_clean_str(proof.decision_digest, "proof.decision_digest").lower()
        nonce = _require_clean_str(proof.nonce, "proof.nonce")
        signature = _require_clean_str(proof.signature, "proof.signature").lower()

        if len(nonce) < 8:
            raise OwnerAuthenticationError("proof.nonce must be at least 8 characters.")
        if isinstance(proof.issued_at_epoch, bool) or not isinstance(proof.issued_at_epoch, int):
            raise OwnerAuthenticationError("proof.issued_at_epoch must be an integer Unix epoch.")

        lower_principal = principal_id.lower()
        if lower_principal in FORBIDDEN_ACTOR_IDS or lower_principal.endswith("-agent"):
            raise OwnerAuthenticationError(
                f"Agent/LLM or untrusted actor {principal_id!r} cannot authenticate as owner."
            )

        is_delegate = False
        max_spend_usd: float | None = None
        secret_to_use: str

        if hmac.compare_digest(principal_id, owner.owner_id):
            secret_to_use = self._owner_secret
        elif (
            allow_delegate
            and owner.stand_in is not None
            and hmac.compare_digest(principal_id, owner.stand_in.delegate_id)
        ):
            if self._delegate_secret is None:
                raise OwnerAuthConfigError(
                    "Stand-in delegate proof presented but delegate signing secret is not configured."
                )
            if hmac.compare_digest(self._delegate_secret, self._owner_secret):
                raise OwnerAuthConfigError(
                    "Delegate signing secret must be distinct from the owner signing secret."
                )
            is_delegate = True
            max_spend_usd = float(owner.stand_in.max_spend_usd)
            if spend_ambiguity_error:
                raise OwnerAuthenticationError(spend_ambiguity_error)
            if require_bounded_spend and spend_usd is None:
                raise OwnerAuthenticationError(
                    "Delegate approval requires a determinable bounded spend amount."
                )
            if spend_usd is not None:
                if isinstance(spend_usd, bool) or not isinstance(spend_usd, (int, float)) or spend_usd < 0:
                    raise OwnerAuthenticationError("Derived spend_usd must be a non-negative number.")
                if float(spend_usd) > max_spend_usd:
                    raise OwnerAuthenticationError(
                        f"Requested spend {spend_usd} USD exceeds stand-in delegate limit {max_spend_usd} USD."
                    )
            secret_to_use = self._delegate_secret
        else:
            raise OwnerAuthenticationError(
                f"Principal {principal_id!r} is not authorized as owner for this operation."
            )

        if not hmac.compare_digest(action, expected_action):
            raise OwnerAuthenticationError(
                f"Proof action mismatch: expected {expected_action!r}, got {action!r}."
            )
        if not hmac.compare_digest(target_ref, expected_target_ref):
            raise OwnerAuthenticationError(
                f"Proof target_ref mismatch: expected {expected_target_ref!r}, got {target_ref!r}."
            )

        now_epoch = float(self._now_epoch_fn())
        if abs(now_epoch - float(proof.issued_at_epoch)) > float(self._max_skew_seconds):
            raise OwnerAuthenticationError(
                "Owner decision proof timestamp is outside the allowed freshness window."
            )

        expected_digest = canonical_decision_digest(expected_details)
        if not hmac.compare_digest(digest, expected_digest):
            raise OwnerAuthenticationError(
                "Owner decision proof digest does not match current action/version payload."
            )

        canonical_msg = canonical_owner_decision_message(
            principal_id=principal_id,
            action=action,
            target_ref=target_ref,
            decision_digest=expected_digest,
            issued_at_epoch=proof.issued_at_epoch,
            nonce=nonce,
        )
        expected_sig = hmac.new(
            secret_to_use.encode("utf-8"),
            canonical_msg.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

        if not hmac.compare_digest(signature, expected_sig):
            raise OwnerAuthenticationError("Invalid owner HMAC signature.")

        return VerifiedOwnerPrincipal(
            principal_id=principal_id,
            is_delegate=is_delegate,
            max_spend_usd=max_spend_usd,
            auth_method="hmac-sha256.v1",
            nonce=nonce,
            verified_at_utc=_utc_now_iso(),
            decision_digest=expected_digest,
        )
