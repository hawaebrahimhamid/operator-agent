"""Phase 5 durable owner approvals, reusable templates, and versioned business overlays.

Shares the existing SQLite WAL database via ``OperatorMemoryStore`` and enforces:
- Independent HMAC-SHA256 owner authentication via ``OwnerAuthenticator`` (no bare actor_id trust)
- Single-use canonical action/version approvals bound to one ``outbox_id`` + ``execution_key``
- Reusable outreach template approvals pinned to ``template_id``, ``template_version``, and content SHA-256
- Immutable append-only audit trails (``event_ledger``, ``owner_auth_nonces``, ``business_overlays``)
- Versioned owner pricing/rule overlays without mutating Phase 1/3 YAML files on disk
- Owner global kill switch state
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import sqlite3
from typing import Any, Literal
import uuid

from operator_agent.memory import OperatorMemoryStore
from operator_agent.owner_auth import (
    OwnerAuthenticator,
    OwnerDecisionProof,
    OwnerReplayError,
    VerifiedOwnerPrincipal,
)
from operator_agent.registries import (
    AuthorityLimits,
    OwnerRule,
    RegistryBundle,
    RegistryLoader,
)
from operator_agent.runtime_state import sanitize_for_persistence

SINGLE_USE_APPROVAL_STATUSES = frozenset(
    {
        "pending_approval",
        "approved",
        "rejected",
        "expired",
        "revoked",
        "superseded",
        "reserved",
        "consumed",
    }
)
TEMPLATE_STATUSES = frozenset({"pending_approval", "approved", "rejected", "revoked", "superseded"})


class ApprovalError(RuntimeError):
    """Base error for Phase 5 owner approvals and business configuration changes."""


class ApprovalNotFoundError(ApprovalError, LookupError):
    """Raised when an approval or template record cannot be found."""


class ApprovalConflictError(ApprovalError):
    """Raised on conflicting state transitions or version collisions."""


class ApprovalPendingError(ApprovalError):
    """Raised when an action still awaits an owner decision."""


class ApprovalRejectedError(ApprovalError):
    """Raised when an owner explicitly rejected the requested action."""


class ApprovalExpiredError(ApprovalError):
    """Raised when an approval TTL elapsed before execution."""


class ApprovalRevokedError(ApprovalError):
    """Raised when an owner revoked the approval prior to execution."""


class ApprovalStaleError(ApprovalError):
    """Raised when pricing/rules/bundle versions changed since the approval was issued."""


class ApprovalMismatchError(ApprovalError):
    """Raised when action details/target/template do not match the approved payload hash."""


class ApprovalReplayError(ApprovalError):
    """Raised when attempting to reuse a single-use approval on another outbox/execution key."""


def _utc_now(now_fn: Callable[[], datetime] | None = None) -> datetime:
    if now_fn is not None:
        dt = now_fn()
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    return datetime.now(timezone.utc)


def _to_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_iso(ts: str) -> datetime:
    normalized = ts.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    dt = datetime.fromisoformat(normalized)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:16]}"


MONETARY_DELEGATE_ACTIONS = frozenset(
    {
        "quote_custom_price",
        "quote_discount",
        "quote_price",
        "delivery_submit_order",
        "submit_pilot_order",
    }
)
_EXACT_MONETARY_KEYS = frozenset(
    {
        "amount",
        "spend",
        "price",
        "fee",
        "cost",
        "total",
        "budget",
        "deal_value",
        "pilot_fee",
        "pilot_price",
        "quoted_price",
        "approved_price",
        "unit_price",
    }
)
_MONETARY_SUFFIXES = (
    "_usd",
    "_price",
    "_fee",
    "_cost",
    "_amount",
    "_spend",
    "_total",
    "_budget",
    "_value",
)
_NON_MONETARY_SUFFIXES = (
    "_pct",
    "_percent",
    "_ratio",
    "_currency",
    "_unit",
    "_count",
    "_days",
    "_id",
    "_hash",
    "_version",
    "_status",
)
_UNIT_PRICE_KEYS = frozenset({"unit_price", "unit_price_usd", "price_per_unit", "price_per_unit_usd"})
_QTY_KEYS = ("quantity", "qty", "units", "seats", "count", "scope_changes", "batches")


def _is_monetary_key(key: str) -> bool:
    norm = key.strip().lower()
    if any(norm.endswith(suf) for suf in _NON_MONETARY_SUFFIXES):
        return False
    return norm in _EXACT_MONETARY_KEYS or any(norm.endswith(suf) for suf in _MONETARY_SUFFIXES)


def _validate_finite_non_neg(raw: Any, field_path: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ApprovalMismatchError(f"Stored monetary field {field_path!r} must be numeric.")
    val = float(raw)
    if not math.isfinite(val) or val < 0.0:
        raise ApprovalMismatchError(f"Stored monetary field {field_path!r} must be finite and non-negative.")
    return val


def _extract_approval_spend_usd(
    *,
    action_type: str,
    payload: Mapping[str, Any],
    bundle: RegistryBundle,
    product_id: str | None,
) -> tuple[float | None, str | None]:
    """Derive authoritative spend recursively from stored payload/catalog; flag ambiguity."""
    observations: list[tuple[str, float]] = []
    ambiguities: list[str] = []

    def _scan(node: Any, prefix: str = "") -> None:
        if isinstance(node, Mapping):
            unit_keys_present: list[tuple[str, float]] = []
            for raw_k, raw_v in node.items():
                key = str(raw_k)
                path = f"{prefix}.{key}" if prefix else key
                if _is_monetary_key(key):
                    if raw_v is None:
                        continue
                    val = _validate_finite_non_neg(raw_v, path)
                    if key.strip().lower() in _UNIT_PRICE_KEYS:
                        unit_keys_present.append((path, val))
                    else:
                        observations.append((path, val))
                elif isinstance(raw_v, (Mapping, list, tuple)):
                    _scan(raw_v, path)

            if unit_keys_present:
                qty_vals: list[float] = []
                for qk in _QTY_KEYS:
                    if qk in node and node[qk] is not None:
                        q = _validate_finite_non_neg(node[qk], f"{prefix}.{qk}" if prefix else qk)
                        if q <= 0:
                            raise ApprovalMismatchError(f"Quantity field {qk!r} must be positive.")
                        qty_vals.append(q)
                if len(qty_vals) == 1:
                    for up_path, up_val in unit_keys_present:
                        observations.append((f"{up_path}*{qty_vals[0]}", up_val * qty_vals[0]))
                else:
                    ambiguities.append(
                        f"Ambiguous unit pricing without unique quantity at {[p for p, _ in unit_keys_present]}."
                    )
        elif isinstance(node, (list, tuple)):
            for idx, item in enumerate(node):
                if isinstance(item, (Mapping, list, tuple)):
                    _scan(item, f"{prefix}[{idx}]")

    _scan(payload)

    if observations:
        unique_vals: list[float] = []
        for _, val in observations:
            if not any(abs(val - existing) <= 1e-9 for existing in unique_vals):
                unique_vals.append(val)
        if len(unique_vals) > 1:
            detail = ", ".join(f"{p}={v}" for p, v in observations)
            ambiguities.append(f"Conflicting monetary values in stored payload: {detail}.")
        reason = " ".join(ambiguities) if ambiguities else None
        # Return maximum observed monetary figure (never silently trust a lower fallback)
        return max(val for _, val in observations), reason

    if ambiguities:
        return None, " ".join(ambiguities)

    if action_type in {"delivery_submit_order", "submit_pilot_order"} and product_id is not None:
        prod = bundle.get_product(product_id, allow_draft=True)
        if prod.pricing.pilot_price_usd is not None:
            return float(prod.pricing.pilot_price_usd), None
    return None, None


def _scrub_string_leaves(value: Any, *, secrets: Sequence[str] = (), scrubber: Any = None) -> Any:
    """Mask secret patterns/literals inside validated schema dicts without dropping schema keys."""
    if isinstance(value, str):
        from operator_agent.config import redact_text

        cleaned = redact_text(value, secrets=secrets)
        return scrubber(cleaned) if scrubber is not None else cleaned
    if isinstance(value, Mapping):
        return {
            str(k): _scrub_string_leaves(v, secrets=secrets, scrubber=scrubber)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_scrub_string_leaves(v, secrets=secrets, scrubber=scrubber) for v in value]
    return value


def _canonical_json_bytes(value: Any) -> bytes:
    clean = sanitize_for_persistence(value)
    return json.dumps(
        clean,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def compute_action_hash(
    *,
    action_type: str,
    target_key: str,
    prospect_id: str | None = None,
    company_id: str | None = None,
    product_id: str | None = None,
    payload: Mapping[str, Any] | None = None,
) -> str:
    """Compute canonical SHA-256 hash binding an approval strictly to exact action & details."""
    raw_payload = dict(payload or {})
    # Never include transient approval-reference or dispatch bookkeeping fields inside action hash.
    filtered_payload = {
        k: v
        for k, v in raw_payload.items()
        if k not in {"approval_id", "outbox_id", "idempotency_key", "execution_key"}
    }
    canonical = {
        "action_type": action_type,
        "target_key": target_key,
        "prospect_id": prospect_id,
        "company_id": company_id,
        "product_id": product_id,
        "payload": filtered_payload,
    }
    return "sha256:" + hashlib.sha256(_canonical_json_bytes(canonical)).hexdigest()


def compute_template_content_hash(
    *,
    template_id: str,
    subject_template: str,
    body_template: str,
    claim_ids: Sequence[str] = (),
) -> str:
    """Compute canonical SHA-256 hash over normalized template subject, body, and claims."""
    canonical = {
        "template_id": template_id,
        "subject_template": subject_template,
        "body_template": body_template,
        "claim_ids": list(claim_ids),
    }
    return "sha256:" + hashlib.sha256(_canonical_json_bytes(canonical)).hexdigest()


class BusinessConfigManager:
    """Manages active RegistryBundle plus owner-authenticated versioned SQLite overlays."""

    def __init__(
        self,
        *,
        memory_store: OperatorMemoryStore,
        registry_loader: RegistryLoader,
        authenticator: OwnerAuthenticator,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self.memory_store = memory_store
        self.registry_loader = registry_loader
        self.authenticator = authenticator
        self._now_fn = now_fn
        self._initialize_tables()

    def _initialize_tables(self) -> None:
        with self.memory_store._connect(immediate=True) as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS owner_auth_nonces (
                    nonce TEXT PRIMARY KEY,
                    principal_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    target_ref TEXT NOT NULL,
                    used_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS business_overlays (
                    overlay_id TEXT PRIMARY KEY,
                    version_seq INTEGER NOT NULL UNIQUE,
                    bundle_hash TEXT NOT NULL,
                    owner_version TEXT NOT NULL,
                    product_versions_json TEXT NOT NULL,
                    compiled_bundle_json TEXT NOT NULL,
                    change_type TEXT NOT NULL,
                    change_note TEXT NOT NULL,
                    updated_by TEXT NOT NULL,
                    auth_nonce TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('active', 'superseded')),
                    superseded_by TEXT REFERENCES business_overlays(overlay_id),
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS owner_global_controls (
                    control_key TEXT PRIMARY KEY,
                    enabled INTEGER NOT NULL CHECK (enabled IN (0, 1)),
                    reason TEXT,
                    updated_by TEXT NOT NULL,
                    auth_nonce TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TRIGGER IF NOT EXISTS prevent_owner_auth_nonces_delete
                BEFORE DELETE ON owner_auth_nonces
                BEGIN
                    SELECT RAISE(ABORT, 'owner_auth_nonces cannot be deleted');
                END;

                CREATE TRIGGER IF NOT EXISTS prevent_business_overlays_delete
                BEFORE DELETE ON business_overlays
                BEGIN
                    SELECT RAISE(ABORT, 'business_overlays audit history cannot be deleted');
                END;
                """
            )

    def get_active_bundle(self) -> RegistryBundle:
        """Return latest active RegistryBundle (YAML baseline + latest active SQLite overlay)."""
        base_bundle = self.registry_loader.current_bundle()
        with self.memory_store._connect() as conn:
            row = conn.execute(
                "SELECT * FROM business_overlays WHERE status = 'active' ORDER BY version_seq DESC LIMIT 1"
            ).fetchone()
        if row is None:
            return base_bundle
        compiled = json.loads(row["compiled_bundle_json"])
        return RegistryBundle.from_compiled_dict(
            compiled,
            schema_versions=base_bundle.version_info.schema_versions,
        )

    def list_overlay_history(self) -> list[dict[str, Any]]:
        """List all persisted owner pricing/rule overlay versions chronologically."""
        with self.memory_store._connect() as conn:
            rows = conn.execute("SELECT * FROM business_overlays ORDER BY version_seq ASC").fetchall()
            return [
                {
                    "overlay_id": r["overlay_id"],
                    "version_seq": r["version_seq"],
                    "bundle_hash": r["bundle_hash"],
                    "owner_version": r["owner_version"],
                    "product_versions": json.loads(r["product_versions_json"]),
                    "change_type": r["change_type"],
                    "change_note": r["change_note"],
                    "updated_by": r["updated_by"],
                    "auth_nonce": r["auth_nonce"],
                    "status": r["status"],
                    "superseded_by": r["superseded_by"],
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    def is_global_kill_switch_enabled(self) -> tuple[bool, str | None]:
        """Return (enabled, reason) for owner-controlled global kill switch."""
        with self.memory_store._connect() as conn:
            row = conn.execute(
                "SELECT enabled, reason FROM owner_global_controls WHERE control_key = 'global_kill_switch'"
            ).fetchone()
            if row is None:
                return False, None
            return bool(row["enabled"]), row["reason"]

    def _claim_nonce_tx(
        self,
        conn: sqlite3.Connection,
        principal: VerifiedOwnerPrincipal,
        *,
        action: str,
        target_ref: str,
        now_iso: str,
    ) -> None:
        existing = conn.execute(
            "SELECT nonce FROM owner_auth_nonces WHERE nonce = ?",
            (principal.nonce,),
        ).fetchone()
        if existing is not None:
            raise OwnerReplayError(
                f"Owner proof nonce {principal.nonce!r} was already consumed."
            )
        conn.execute(
            """
            INSERT INTO owner_auth_nonces (nonce, principal_id, action, target_ref, used_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (principal.nonce, principal.principal_id, action, target_ref, now_iso),
        )

    def _persist_new_bundle_tx(
        self,
        conn: sqlite3.Connection,
        *,
        old_bundle: RegistryBundle,
        new_bundle: RegistryBundle,
        principal: VerifiedOwnerPrincipal,
        change_type: str,
        change_note: str,
        now_iso: str,
        session_id: str,
    ) -> dict[str, Any]:
        overlay_id = _new_id("bov")
        max_row = conn.execute("SELECT COALESCE(MAX(version_seq), 0) AS max_seq FROM business_overlays").fetchone()
        next_seq = int(max_row["max_seq"]) + 1 if max_row is not None else 1

        compiled = {
            "owner": new_bundle.owner.model_dump(mode="json"),
            "products": {
                pid: new_bundle.products[pid].model_dump(mode="json")
                for pid in sorted(new_bundle.products)
            },
            "agents": {
                aid: new_bundle.agents[aid].model_dump(mode="json")
                for aid in sorted(new_bundle.agents)
            },
        }
        compiled_clean = _scrub_string_leaves(
            compiled,
            secrets=self.memory_store._effective_secrets(),
            scrubber=self.authenticator.make_scrubber(),
        )
        compiled_json = json.dumps(compiled_clean, ensure_ascii=False, allow_nan=False)
        prod_vers_json = json.dumps(dict(new_bundle.version_info.product_versions), sort_keys=True)

        prev_active = conn.execute(
            "SELECT overlay_id FROM business_overlays WHERE status = 'active'"
        ).fetchall()
        conn.execute(
            """
            INSERT INTO business_overlays (
                overlay_id, version_seq, bundle_hash, owner_version,
                product_versions_json, compiled_bundle_json, change_type,
                change_note, updated_by, auth_nonce, status, superseded_by, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', NULL, ?)
            """,
            (
                overlay_id,
                next_seq,
                new_bundle.version_info.bundle_hash,
                new_bundle.version_info.owner_version,
                prod_vers_json,
                compiled_json,
                change_type,
                self.memory_store._scrub_str(change_note),
                principal.principal_id,
                principal.nonce,
                now_iso,
            ),
        )
        for prev in prev_active:
            conn.execute(
                "UPDATE business_overlays SET status = 'superseded', superseded_by = ? WHERE overlay_id = ?",
                (overlay_id, prev["overlay_id"]),
            )

        # Invalidate approvals & templates pinned to prior bundle hash so stale approvals never execute.
        has_approvals_tbl = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='owner_approvals'"
        ).fetchone()
        if has_approvals_tbl is not None:
            conn.execute(
                """
                UPDATE owner_approvals
                SET status = 'superseded', updated_at = ?
                WHERE status IN ('pending_approval', 'approved', 'reserved')
                  AND bundle_hash != ?
                """,
                (now_iso, new_bundle.version_info.bundle_hash),
            )
        has_tpl_tbl = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='approved_templates'"
        ).fetchone()
        if has_tpl_tbl is not None:
            conn.execute(
                """
                UPDATE approved_templates
                SET status = 'superseded', updated_at = ?
                WHERE status IN ('pending_approval', 'approved')
                  AND bundle_hash != ?
                """,
                (now_iso, new_bundle.version_info.bundle_hash),
            )

        self.memory_store._append_ledger_tx(
            conn,
            session_id=session_id,
            scope="business",
            event_type=f"business.{change_type}",
            entity_ref=overlay_id,
            payload={
                "version_seq": next_seq,
                "old_bundle_hash": old_bundle.version_info.bundle_hash,
                "new_bundle_hash": new_bundle.version_info.bundle_hash,
                "old_owner_version": old_bundle.version_info.owner_version,
                "new_owner_version": new_bundle.version_info.owner_version,
                "old_product_versions": old_bundle.version_info.product_versions,
                "new_product_versions": new_bundle.version_info.product_versions,
                "updated_by": principal.principal_id,
                "auth_nonce": principal.nonce,
                "change_note": self.memory_store._scrub_str(change_note),
            },
            source=principal.principal_id,
            ts_utc=now_iso,
        )
        return {
            "overlay_id": overlay_id,
            "version_seq": next_seq,
            "bundle_hash": new_bundle.version_info.bundle_hash,
            "owner_version": new_bundle.version_info.owner_version,
            "product_versions": dict(new_bundle.version_info.product_versions),
        }

    def update_product_pricing(
        self,
        product_id: str,
        *,
        proof: OwnerDecisionProof,
        approval_status: Literal["approved", "pending_owner_confirmation"],
        approved_price_usd: float | None,
        pilot_price_usd: float | None,
        discount_policy: str | None = None,
        status: Literal["draft", "live", "paused", "retired"] | None = None,
        new_version: str | None = None,
        change_note: str,
        session_id: str = "business-governance",
    ) -> RegistryBundle:
        """Apply an owner-authenticated pricing update, bump version, and sync business_memory."""
        now_iso = _to_iso(_utc_now(self._now_fn))
        current = self.get_active_bundle()
        expected_details = {
            "product_id": product_id,
            "approval_status": approval_status,
            "approved_price_usd": approved_price_usd,
            "pilot_price_usd": pilot_price_usd,
            "discount_policy": discount_policy,
            "status": status,
            "new_version": new_version,
            "base_bundle_hash": current.version_info.bundle_hash,
        }
        principal = self.authenticator.verify_proof(
            proof,
            owner=current.owner,
            expected_action="business.update_pricing",
            expected_target_ref=product_id,
            expected_details=expected_details,
            allow_delegate=False,  # Only primary owner may alter catalog pricing.
        )
        new_bundle = current.with_product_pricing(
            product_id,
            approval_status=approval_status,
            approved_price_usd=approved_price_usd,
            pilot_price_usd=pilot_price_usd,
            discount_policy=discount_policy,
            status=status,
            new_version=new_version,
            updated_at=now_iso,
            updated_by=principal.principal_id,
            change_note=change_note,
        )
        with self.memory_store._connect(immediate=True) as conn:
            active_row = conn.execute(
                "SELECT bundle_hash FROM business_overlays WHERE status = 'active' ORDER BY version_seq DESC LIMIT 1"
            ).fetchone()
            db_active_hash = (
                active_row["bundle_hash"]
                if active_row is not None
                else self.registry_loader.current_bundle().version_info.bundle_hash
            )
            if db_active_hash != current.version_info.bundle_hash:
                raise ApprovalConflictError(
                    "Concurrent pricing update detected: active business bundle changed before commit."
                )
            self._claim_nonce_tx(
                conn,
                principal,
                action="business.update_pricing",
                target_ref=product_id,
                now_iso=now_iso,
            )
            self._persist_new_bundle_tx(
                conn,
                old_bundle=current,
                new_bundle=new_bundle,
                principal=principal,
                change_type="pricing_updated",
                change_note=change_note,
                now_iso=now_iso,
                session_id=session_id,
            )
            self.memory_store._sync_business_memory_tx(
                conn,
                new_bundle,
                session_id=session_id,
                source=principal.principal_id,
                ts_utc=now_iso,
            )
        return new_bundle

    def update_owner_rules(
        self,
        *,
        proof: OwnerDecisionProof,
        rules: Sequence[OwnerRule] | None = None,
        authority_limits: AuthorityLimits | None = None,
        new_version: str | None = None,
        change_note: str,
        session_id: str = "business-governance",
    ) -> RegistryBundle:
        """Apply an owner-authenticated rule/authority-limit update and bump version."""
        now_iso = _to_iso(_utc_now(self._now_fn))
        current = self.get_active_bundle()
        expected_details = {
            "rules": [r.model_dump(mode="json") for r in rules] if rules is not None else None,
            "authority_limits": authority_limits.model_dump(mode="json") if authority_limits is not None else None,
            "new_version": new_version,
            "base_bundle_hash": current.version_info.bundle_hash,
        }
        principal = self.authenticator.verify_proof(
            proof,
            owner=current.owner,
            expected_action="business.update_rules",
            expected_target_ref=current.owner.owner_id,
            expected_details=expected_details,
            allow_delegate=False,
        )
        new_bundle = current.with_owner_update(
            rules=rules,
            authority_limits=authority_limits,
            new_version=new_version,
            updated_at=now_iso,
            updated_by=principal.principal_id,
            change_note=change_note,
        )
        with self.memory_store._connect(immediate=True) as conn:
            active_row = conn.execute(
                "SELECT bundle_hash FROM business_overlays WHERE status = 'active' ORDER BY version_seq DESC LIMIT 1"
            ).fetchone()
            db_active_hash = (
                active_row["bundle_hash"]
                if active_row is not None
                else self.registry_loader.current_bundle().version_info.bundle_hash
            )
            if db_active_hash != current.version_info.bundle_hash:
                raise ApprovalConflictError(
                    "Concurrent rule update detected: active business bundle changed before commit."
                )
            self._claim_nonce_tx(
                conn,
                principal,
                action="business.update_rules",
                target_ref=current.owner.owner_id,
                now_iso=now_iso,
            )
            self._persist_new_bundle_tx(
                conn,
                old_bundle=current,
                new_bundle=new_bundle,
                principal=principal,
                change_type="owner_rules_updated",
                change_note=change_note,
                now_iso=now_iso,
                session_id=session_id,
            )
            self.memory_store._sync_business_memory_tx(
                conn,
                new_bundle,
                session_id=session_id,
                source=principal.principal_id,
                ts_utc=now_iso,
            )
        return new_bundle

    def set_global_kill_switch(
        self,
        *,
        enabled: bool,
        reason: str,
        proof: OwnerDecisionProof,
        session_id: str = "business-governance",
    ) -> dict[str, Any]:
        """Enable or clear the owner-authenticated global kill switch."""
        now_iso = _to_iso(_utc_now(self._now_fn))
        current = self.get_active_bundle()
        clean_reason = self.memory_store._scrub_str(reason)
        expected_details = {"enabled": bool(enabled), "reason": clean_reason}
        principal = self.authenticator.verify_proof(
            proof,
            owner=current.owner,
            expected_action="business.set_global_kill_switch",
            expected_target_ref="global_kill_switch",
            expected_details=expected_details,
            allow_delegate=True,
        )
        with self.memory_store._connect(immediate=True) as conn:
            self._claim_nonce_tx(
                conn,
                principal,
                action="business.set_global_kill_switch",
                target_ref="global_kill_switch",
                now_iso=now_iso,
            )
            conn.execute(
                """
                INSERT INTO owner_global_controls (
                    control_key, enabled, reason, updated_by, auth_nonce, updated_at
                ) VALUES ('global_kill_switch', ?, ?, ?, ?, ?)
                ON CONFLICT(control_key) DO UPDATE SET
                    enabled = excluded.enabled,
                    reason = excluded.reason,
                    updated_by = excluded.updated_by,
                    auth_nonce = excluded.auth_nonce,
                    updated_at = excluded.updated_at
                """,
                (1 if enabled else 0, clean_reason, principal.principal_id, principal.nonce, now_iso),
            )
            self.memory_store._append_ledger_tx(
                conn,
                session_id=session_id,
                scope="system",
                event_type="kill_switch.global_updated",
                entity_ref="global_kill_switch",
                payload={
                    "enabled": bool(enabled),
                    "reason": clean_reason,
                    "updated_by": principal.principal_id,
                    "auth_nonce": principal.nonce,
                },
                source=principal.principal_id,
                ts_utc=now_iso,
            )
        return {"enabled": bool(enabled), "reason": clean_reason, "updated_by": principal.principal_id, "updated_at": now_iso}


class ApprovalManager:
    """Durable SQLite WAL manager for single-use action approvals and reusable templates."""

    def __init__(
        self,
        *,
        memory_store: OperatorMemoryStore,
        business_config: BusinessConfigManager,
        authenticator: OwnerAuthenticator,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self.memory_store = memory_store
        self.business_config = business_config
        self.authenticator = authenticator
        self._now_fn = now_fn
        self._initialize_tables()

    def _initialize_tables(self) -> None:
        with self.memory_store._connect(immediate=True) as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS owner_approvals (
                    approval_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    action_type TEXT NOT NULL,
                    target_key TEXT NOT NULL,
                    prospect_id TEXT,
                    company_id TEXT,
                    product_id TEXT,
                    action_hash TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    bundle_hash TEXT NOT NULL,
                    owner_version TEXT NOT NULL,
                    product_version TEXT,
                    template_id TEXT,
                    template_version TEXT,
                    template_sha256 TEXT,
                    single_use INTEGER NOT NULL DEFAULT 1 CHECK (single_use = 1),
                    status TEXT NOT NULL CHECK (status IN (
                        'pending_approval', 'approved', 'rejected', 'expired',
                        'revoked', 'superseded', 'reserved', 'consumed'
                    )),
                    requested_by TEXT NOT NULL,
                    request_reason TEXT NOT NULL,
                    decided_by TEXT,
                    auth_method TEXT,
                    auth_nonce TEXT,
                    decision_note TEXT,
                    decided_at TEXT,
                    expires_at TEXT NOT NULL,
                    revoked_at TEXT,
                    bound_outbox_id TEXT,
                    bound_execution_key TEXT,
                    reserved_at TEXT,
                    consumed_at TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_approvals_session_status
                    ON owner_approvals(session_id, status);

                CREATE TABLE IF NOT EXISTS approved_templates (
                    template_record_id TEXT PRIMARY KEY,
                    template_id TEXT NOT NULL,
                    template_version TEXT NOT NULL,
                    content_sha256 TEXT NOT NULL,
                    subject_template TEXT NOT NULL,
                    body_template TEXT NOT NULL,
                    product_id TEXT NOT NULL,
                    product_version TEXT NOT NULL,
                    owner_version TEXT NOT NULL,
                    bundle_hash TEXT NOT NULL,
                    claim_ids_json TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN (
                        'pending_approval', 'approved', 'rejected', 'revoked', 'superseded'
                    )),
                    requested_by TEXT NOT NULL,
                    decided_by TEXT,
                    auth_method TEXT,
                    auth_nonce TEXT,
                    decision_note TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    revoked_at TEXT,
                    UNIQUE (template_id, template_version)
                );

                CREATE TRIGGER IF NOT EXISTS prevent_owner_approvals_delete
                BEFORE DELETE ON owner_approvals
                BEGIN
                    SELECT RAISE(ABORT, 'owner_approvals audit history cannot be deleted');
                END;

                CREATE TRIGGER IF NOT EXISTS prevent_approved_templates_delete
                BEFORE DELETE ON approved_templates
                BEGIN
                    SELECT RAISE(ABORT, 'approved_templates audit history cannot be deleted');
                END;
                """
            )

    @staticmethod
    def _row_to_approval_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "approval_id": row["approval_id"],
            "session_id": row["session_id"],
            "action_type": row["action_type"],
            "target_key": row["target_key"],
            "prospect_id": row["prospect_id"],
            "company_id": row["company_id"],
            "product_id": row["product_id"],
            "action_hash": row["action_hash"],
            "payload": json.loads(row["payload_json"]),
            "bundle_hash": row["bundle_hash"],
            "owner_version": row["owner_version"],
            "product_version": row["product_version"],
            "template_id": row["template_id"],
            "template_version": row["template_version"],
            "template_sha256": row["template_sha256"],
            "single_use": bool(row["single_use"]),
            "status": row["status"],
            "requested_by": row["requested_by"],
            "request_reason": row["request_reason"],
            "decided_by": row["decided_by"],
            "auth_method": row["auth_method"],
            "auth_nonce": row["auth_nonce"],
            "decision_note": row["decision_note"],
            "decided_at": row["decided_at"],
            "expires_at": row["expires_at"],
            "revoked_at": row["revoked_at"],
            "bound_outbox_id": row["bound_outbox_id"],
            "bound_execution_key": row["bound_execution_key"],
            "reserved_at": row["reserved_at"],
            "consumed_at": row["consumed_at"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    @staticmethod
    def _row_to_template_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "template_record_id": row["template_record_id"],
            "template_id": row["template_id"],
            "template_version": row["template_version"],
            "content_sha256": row["content_sha256"],
            "subject_template": row["subject_template"],
            "body_template": row["body_template"],
            "product_id": row["product_id"],
            "product_version": row["product_version"],
            "owner_version": row["owner_version"],
            "bundle_hash": row["bundle_hash"],
            "claim_ids": json.loads(row["claim_ids_json"]),
            "status": row["status"],
            "requested_by": row["requested_by"],
            "decided_by": row["decided_by"],
            "auth_method": row["auth_method"],
            "auth_nonce": row["auth_nonce"],
            "decision_note": row["decision_note"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "revoked_at": row["revoked_at"],
        }

    def get_approval(self, approval_id: str) -> dict[str, Any] | None:
        with self.memory_store._connect() as conn:
            row = conn.execute(
                "SELECT * FROM owner_approvals WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
            return self._row_to_approval_dict(row) if row is not None else None

    def get_template_record(self, template_record_id: str) -> dict[str, Any] | None:
        with self.memory_store._connect() as conn:
            row = conn.execute(
                "SELECT * FROM approved_templates WHERE template_record_id = ?",
                (template_record_id,),
            ).fetchone()
            return self._row_to_template_dict(row) if row is not None else None

    def request_approval(
        self,
        *,
        session_id: str,
        action_type: str,
        target_key: str,
        payload: Mapping[str, Any],
        requested_by: str,
        request_reason: str,
        prospect_id: str | None = None,
        company_id: str | None = None,
        product_id: str | None = None,
        template_id: str | None = None,
        template_version: str | None = None,
        template_sha256: str | None = None,
        ttl_seconds: int = 86400,
        approval_id: str | None = None,
        secrets: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Persist a Tier-3 approval request. Requests NEVER grant approval."""
        if ttl_seconds < 1:
            raise ValueError("ttl_seconds must be >= 1.")
        now = _utc_now(self._now_fn)
        now_iso = _to_iso(now)
        expires_iso = _to_iso(now + timedelta(seconds=ttl_seconds))
        bundle = self.business_config.get_active_bundle()
        product_version: str | None = None
        if product_id is not None:
            product_version = bundle.get_product(product_id, allow_draft=True).version

        rec_id = approval_id or _new_id("apr")
        clean_payload = sanitize_for_persistence(
            dict(payload), secrets=self.memory_store._effective_secrets(secrets)
        )
        action_hash = compute_action_hash(
            action_type=action_type,
            target_key=target_key,
            prospect_id=prospect_id,
            company_id=company_id,
            product_id=product_id,
            payload=clean_payload,
        )
        payload_json = self.memory_store._sanitize_json_str(clean_payload, secrets=secrets)
        clean_reason = self.memory_store._scrub_str(request_reason, secrets=secrets)

        with self.memory_store._connect(immediate=True) as conn:
            existing = conn.execute(
                "SELECT approval_id FROM owner_approvals WHERE approval_id = ?",
                (rec_id,),
            ).fetchone()
            if existing is not None:
                raise ApprovalConflictError(f"Approval {rec_id!r} already exists.")

            conn.execute(
                """
                INSERT INTO owner_approvals (
                    approval_id, session_id, action_type, target_key, prospect_id, company_id,
                    product_id, action_hash, payload_json, bundle_hash, owner_version, product_version,
                    template_id, template_version, template_sha256, single_use, status,
                    requested_by, request_reason, expires_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 'pending_approval', ?, ?, ?, ?, ?)
                """,
                (
                    rec_id,
                    session_id,
                    action_type,
                    target_key,
                    prospect_id,
                    company_id,
                    product_id,
                    action_hash,
                    payload_json,
                    bundle.version_info.bundle_hash,
                    bundle.version_info.owner_version,
                    product_version,
                    template_id,
                    template_version,
                    template_sha256,
                    requested_by,
                    clean_reason,
                    expires_iso,
                    now_iso,
                    now_iso,
                ),
            )
            self.memory_store._append_ledger_tx(
                conn,
                session_id=session_id,
                scope="work",
                event_type="approval.requested",
                entity_ref=rec_id,
                payload={
                    "action_type": action_type,
                    "target_key": target_key,
                    "action_hash": action_hash,
                    "bundle_hash": bundle.version_info.bundle_hash,
                    "requested_by": requested_by,
                },
                source=requested_by,
                ts_utc=now_iso,
                secrets=secrets,
            )
            created = conn.execute(
                "SELECT * FROM owner_approvals WHERE approval_id = ?",
                (rec_id,),
            ).fetchone()
            assert created is not None
            return self._row_to_approval_dict(created)

    def approve_approval(
        self,
        approval_id: str,
        *,
        proof: OwnerDecisionProof,
        decision_note: str = "",
        expires_in_seconds: int | None = None,
    ) -> dict[str, Any]:
        """Verify HMAC owner proof and approve one pending approval matching current business versions."""
        now = _utc_now(self._now_fn)
        now_iso = _to_iso(now)
        bundle = self.business_config.get_active_bundle()

        with self.memory_store._connect(immediate=True) as conn:
            row = conn.execute(
                "SELECT * FROM owner_approvals WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
            if row is None:
                raise ApprovalNotFoundError(f"Unknown approval_id: {approval_id!r}")
            if _parse_iso(row["expires_at"]) <= now and row["status"] in {"pending_approval", "approved"}:
                conn.execute(
                    "UPDATE owner_approvals SET status = 'expired', updated_at = ? WHERE approval_id = ?",
                    (now_iso, approval_id),
                )
                raise ApprovalExpiredError(f"Approval {approval_id!r} expired before owner decision.")
            if row["status"] != "pending_approval":
                raise ApprovalConflictError(
                    f"Approval {approval_id!r} cannot be approved from status {row['status']!r}."
                )
            if row["bundle_hash"] != bundle.version_info.bundle_hash:
                conn.execute(
                    "UPDATE owner_approvals SET status = 'superseded', updated_at = ? WHERE approval_id = ?",
                    (now_iso, approval_id),
                )
                raise ApprovalStaleError(
                    f"Approval {approval_id!r} was created under superseded business bundle {row['bundle_hash']}."
                )

            stored_payload = json.loads(row["payload_json"])
            derived_spend_usd, spend_ambiguity_error = _extract_approval_spend_usd(
                action_type=row["action_type"],
                payload=stored_payload,
                bundle=bundle,
                product_id=row["product_id"],
            )
            principal = self.authenticator.verify_proof(
                proof,
                owner=bundle.owner,
                expected_action="approval.approve",
                expected_target_ref=approval_id,
                expected_details={
                    "approval_id": approval_id,
                    "action_hash": row["action_hash"],
                    "bundle_hash": row["bundle_hash"],
                    "decision": "approve",
                },
                allow_delegate=True,
                spend_usd=derived_spend_usd,
                require_bounded_spend=(row["action_type"] in MONETARY_DELEGATE_ACTIONS),
                spend_ambiguity_error=spend_ambiguity_error,
            )
            self.business_config._claim_nonce_tx(
                conn,
                principal,
                action="approval.approve",
                target_ref=approval_id,
                now_iso=now_iso,
            )
            new_expires = (
                _to_iso(now + timedelta(seconds=expires_in_seconds))
                if expires_in_seconds is not None
                else row["expires_at"]
            )
            if expires_in_seconds is not None and expires_in_seconds < 1:
                raise ValueError("expires_in_seconds must be >= 1.")

            conn.execute(
                """
                UPDATE owner_approvals
                SET status = 'approved',
                    decided_by = ?,
                    auth_method = ?,
                    auth_nonce = ?,
                    decision_note = ?,
                    decided_at = ?,
                    expires_at = ?,
                    updated_at = ?
                WHERE approval_id = ?
                """,
                (
                    principal.principal_id,
                    principal.auth_method,
                    principal.nonce,
                    self.memory_store._scrub_str(decision_note),
                    now_iso,
                    new_expires,
                    now_iso,
                    approval_id,
                ),
            )
            self.memory_store._append_ledger_tx(
                conn,
                session_id=row["session_id"],
                scope="work",
                event_type="approval.approved",
                entity_ref=approval_id,
                payload={
                    "decided_by": principal.principal_id,
                    "auth_method": principal.auth_method,
                    "auth_nonce": principal.nonce,
                    "action_hash": row["action_hash"],
                    "expires_at": new_expires,
                },
                source=principal.principal_id,
                ts_utc=now_iso,
            )
            updated = conn.execute(
                "SELECT * FROM owner_approvals WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
            assert updated is not None
            return self._row_to_approval_dict(updated)

    def reject_approval(
        self,
        approval_id: str,
        *,
        proof: OwnerDecisionProof,
        decision_note: str = "",
    ) -> dict[str, Any]:
        """Verify HMAC owner proof and reject an unconsumed approval."""
        now_iso = _to_iso(_utc_now(self._now_fn))
        bundle = self.business_config.get_active_bundle()

        with self.memory_store._connect(immediate=True) as conn:
            row = conn.execute(
                "SELECT * FROM owner_approvals WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
            if row is None:
                raise ApprovalNotFoundError(f"Unknown approval_id: {approval_id!r}")
            if row["bound_outbox_id"] is not None:
                bound_out = conn.execute(
                    "SELECT status FROM outbox_actions WHERE outbox_id = ?",
                    (row["bound_outbox_id"],),
                ).fetchone()
                if bound_out is not None and bound_out["status"] == "completed":
                    raise ApprovalConflictError(
                        f"Approval {approval_id!r} is bound to completed outbox {row['bound_outbox_id']!r}; cannot reject."
                    )
            if row["status"] == "consumed":
                raise ApprovalConflictError(f"Approval {approval_id!r} was already consumed.")
            if row["status"] in {"rejected", "revoked", "expired"}:
                raise ApprovalConflictError(
                    f"Approval {approval_id!r} is already in terminal status {row['status']!r}."
                )
            principal = self.authenticator.verify_proof(
                proof,
                owner=bundle.owner,
                expected_action="approval.reject",
                expected_target_ref=approval_id,
                expected_details={
                    "approval_id": approval_id,
                    "action_hash": row["action_hash"],
                    "decision": "reject",
                },
                allow_delegate=True,
            )
            self.business_config._claim_nonce_tx(
                conn,
                principal,
                action="approval.reject",
                target_ref=approval_id,
                now_iso=now_iso,
            )
            conn.execute(
                """
                UPDATE owner_approvals
                SET status = 'rejected',
                    decided_by = ?,
                    auth_method = ?,
                    auth_nonce = ?,
                    decision_note = ?,
                    decided_at = ?,
                    updated_at = ?
                WHERE approval_id = ?
                """,
                (
                    principal.principal_id,
                    principal.auth_method,
                    principal.nonce,
                    self.memory_store._scrub_str(decision_note),
                    now_iso,
                    now_iso,
                    approval_id,
                ),
            )
            self.memory_store._append_ledger_tx(
                conn,
                session_id=row["session_id"],
                scope="work",
                event_type="approval.rejected",
                entity_ref=approval_id,
                payload={
                    "decided_by": principal.principal_id,
                    "auth_nonce": principal.nonce,
                    "decision_note": self.memory_store._scrub_str(decision_note),
                },
                source=principal.principal_id,
                ts_utc=now_iso,
            )
            updated = conn.execute(
                "SELECT * FROM owner_approvals WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
            assert updated is not None
            return self._row_to_approval_dict(updated)

    def revoke_approval(
        self,
        approval_id: str,
        *,
        proof: OwnerDecisionProof,
        decision_note: str = "",
    ) -> dict[str, Any]:
        """Verify HMAC owner proof and revoke a previously approved (unconsumed) ticket."""
        now_iso = _to_iso(_utc_now(self._now_fn))
        bundle = self.business_config.get_active_bundle()

        with self.memory_store._connect(immediate=True) as conn:
            row = conn.execute(
                "SELECT * FROM owner_approvals WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
            if row is None:
                raise ApprovalNotFoundError(f"Unknown approval_id: {approval_id!r}")
            if row["bound_outbox_id"] is not None:
                bound_out = conn.execute(
                    "SELECT status FROM outbox_actions WHERE outbox_id = ?",
                    (row["bound_outbox_id"],),
                ).fetchone()
                if bound_out is not None and bound_out["status"] == "completed":
                    raise ApprovalConflictError(
                        f"Approval {approval_id!r} is bound to completed outbox {row['bound_outbox_id']!r}; cannot revoke."
                    )
            if row["status"] == "consumed":
                raise ApprovalConflictError(f"Approval {approval_id!r} was already consumed.")
            if row["status"] not in {"approved", "reserved", "pending_approval"}:
                raise ApprovalConflictError(
                    f"Approval {approval_id!r} cannot be revoked from status {row['status']!r}."
                )
            principal = self.authenticator.verify_proof(
                proof,
                owner=bundle.owner,
                expected_action="approval.revoke",
                expected_target_ref=approval_id,
                expected_details={
                    "approval_id": approval_id,
                    "action_hash": row["action_hash"],
                    "decision": "revoke",
                },
                allow_delegate=True,
            )
            self.business_config._claim_nonce_tx(
                conn,
                principal,
                action="approval.revoke",
                target_ref=approval_id,
                now_iso=now_iso,
            )
            conn.execute(
                """
                UPDATE owner_approvals
                SET status = 'revoked',
                    revoked_at = ?,
                    decision_note = ?,
                    updated_at = ?
                WHERE approval_id = ?
                """,
                (now_iso, self.memory_store._scrub_str(decision_note), now_iso, approval_id),
            )
            self.memory_store._append_ledger_tx(
                conn,
                session_id=row["session_id"],
                scope="work",
                event_type="approval.revoked",
                entity_ref=approval_id,
                payload={
                    "revoked_by": principal.principal_id,
                    "auth_nonce": principal.nonce,
                    "decision_note": self.memory_store._scrub_str(decision_note),
                },
                source=principal.principal_id,
                ts_utc=now_iso,
            )
            updated = conn.execute(
                "SELECT * FROM owner_approvals WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
            assert updated is not None
            return self._row_to_approval_dict(updated)

    def expire_stale_approvals(self) -> list[str]:
        """Transition any pending/approved/reserved approvals past expires_at to 'expired'."""
        now = _utc_now(self._now_fn)
        now_iso = _to_iso(now)
        expired_ids: list[str] = []
        with self.memory_store._connect(immediate=True) as conn:
            rows = conn.execute(
                """
                SELECT * FROM owner_approvals
                WHERE status IN ('pending_approval', 'approved', 'reserved')
                """
            ).fetchall()
            for r in rows:
                if _parse_iso(r["expires_at"]) <= now:
                    conn.execute(
                        "UPDATE owner_approvals SET status = 'expired', updated_at = ? WHERE approval_id = ?",
                        (now_iso, r["approval_id"]),
                    )
                    expired_ids.append(r["approval_id"])
                    self.memory_store._append_ledger_tx(
                        conn,
                        session_id=r["session_id"],
                        scope="work",
                        event_type="approval.expired",
                        entity_ref=r["approval_id"],
                        payload={"expires_at": r["expires_at"]},
                        source="approval_manager",
                        ts_utc=now_iso,
                    )
        return expired_ids

    def _validate_approval_row(
        self,
        conn: sqlite3.Connection,
        row: sqlite3.Row,
        *,
        session_id: str,
        action_type: str,
        target_key: str,
        payload: Mapping[str, Any],
        prospect_id: str | None,
        company_id: str | None,
        product_id: str | None,
        outbox_id: str | None,
        execution_key: str | None,
        now: datetime,
        now_iso: str,
    ) -> RegistryBundle:
        bundle = self.business_config.get_active_bundle()
        if row["session_id"] != session_id:
            raise ApprovalMismatchError(
                f"Approval {row['approval_id']!r} belongs to a different session."
            )

        status = row["status"]
        if status == "rejected":
            raise ApprovalRejectedError(f"Approval {row['approval_id']!r} was rejected.")
        if status == "revoked":
            raise ApprovalRevokedError(f"Approval {row['approval_id']!r} was revoked.")
        if status == "superseded":
            raise ApprovalStaleError(f"Approval {row['approval_id']!r} was superseded.")
        if status == "expired":
            raise ApprovalExpiredError(f"Approval {row['approval_id']!r} is expired.")
        if status == "pending_approval":
            raise ApprovalPendingError(f"Approval {row['approval_id']!r} is still pending owner approval.")
        if status == "consumed":
            raise ApprovalReplayError(
                f"Single-use approval {row['approval_id']!r} was already consumed."
            )

        if _parse_iso(row["expires_at"]) <= now:
            conn.execute(
                "UPDATE owner_approvals SET status = 'expired', updated_at = ? WHERE approval_id = ?",
                (now_iso, row["approval_id"]),
            )
            raise ApprovalExpiredError(f"Approval {row['approval_id']!r} has expired.")

        # Belt-and-suspenders check: if bound outbox already completed externally, treat as consumed!
        if row["bound_outbox_id"] is not None:
            bound_outbox = conn.execute(
                "SELECT status FROM outbox_actions WHERE outbox_id = ?",
                (row["bound_outbox_id"],),
            ).fetchone()
            if bound_outbox is not None and bound_outbox["status"] == "completed":
                conn.execute(
                    """
                    UPDATE owner_approvals
                    SET status = 'consumed', consumed_at = COALESCE(consumed_at, ?), updated_at = ?
                    WHERE approval_id = ?
                    """,
                    (now_iso, now_iso, row["approval_id"]),
                )
                raise ApprovalReplayError(
                    f"Single-use approval {row['approval_id']!r} bound outbox already completed."
                )

        if status == "reserved":
            if (
                outbox_id is None
                or execution_key is None
                or row["bound_outbox_id"] != outbox_id
                or row["bound_execution_key"] != execution_key
            ):
                raise ApprovalReplayError(
                    f"Approval {row['approval_id']!r} is already bound to outbox {row['bound_outbox_id']!r}."
                )
        elif status != "approved":
            raise ApprovalConflictError(f"Unsupported approval status {status!r}.")

        expected_hash = compute_action_hash(
            action_type=action_type,
            target_key=target_key,
            prospect_id=prospect_id,
            company_id=company_id,
            product_id=product_id,
            payload=payload,
        )
        if row["action_hash"] != expected_hash:
            raise ApprovalMismatchError(
                f"Action payload/target changed since approval {row['approval_id']!r} was granted."
            )

        if row["bundle_hash"] != bundle.version_info.bundle_hash or row["owner_version"] != bundle.owner.lineage.version:
            conn.execute(
                "UPDATE owner_approvals SET status = 'superseded', updated_at = ? WHERE approval_id = ?",
                (now_iso, row["approval_id"]),
            )
            raise ApprovalStaleError(
                f"Approval {row['approval_id']!r} is stale relative to active business version."
            )
        if row["product_id"] is not None:
            active_prod = bundle.get_product(row["product_id"], allow_draft=True)
            if row["product_version"] != active_prod.version:
                conn.execute(
                    "UPDATE owner_approvals SET status = 'superseded', updated_at = ? WHERE approval_id = ?",
                    (now_iso, row["approval_id"]),
                )
                raise ApprovalStaleError(
                    f"Approval {row['approval_id']!r} product version {row['product_version']} is stale."
                )

        return bundle

    def verify_approval(
        self,
        approval_id: str,
        *,
        session_id: str,
        action_type: str,
        target_key: str,
        payload: Mapping[str, Any],
        prospect_id: str | None = None,
        company_id: str | None = None,
        product_id: str | None = None,
        outbox_id: str | None = None,
        execution_key: str | None = None,
    ) -> dict[str, Any]:
        """Non-mutating verification (flips expired/stale if invalid) prior to claim."""
        now = _utc_now(self._now_fn)
        now_iso = _to_iso(now)
        with self.memory_store._connect(immediate=True) as conn:
            row = conn.execute(
                "SELECT * FROM owner_approvals WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
            if row is None:
                raise ApprovalNotFoundError(f"Unknown approval_id: {approval_id!r}")
            self._validate_approval_row(
                conn,
                row,
                session_id=session_id,
                action_type=action_type,
                target_key=target_key,
                payload=payload,
                prospect_id=prospect_id,
                company_id=company_id,
                product_id=product_id,
                outbox_id=outbox_id,
                execution_key=execution_key,
                now=now,
                now_iso=now_iso,
            )
            return self._row_to_approval_dict(row)

    def reserve_for_outbox(
        self,
        approval_id: str,
        *,
        session_id: str,
        action_type: str,
        target_key: str,
        payload: Mapping[str, Any],
        outbox_id: str,
        execution_key: str,
        prospect_id: str | None = None,
        company_id: str | None = None,
        product_id: str | None = None,
    ) -> dict[str, Any]:
        """Atomically verify and bind a single-use approval strictly to one outbox_id + execution_key."""
        now = _utc_now(self._now_fn)
        now_iso = _to_iso(now)
        with self.memory_store._connect(immediate=True) as conn:
            row = conn.execute(
                "SELECT * FROM owner_approvals WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
            if row is None:
                raise ApprovalNotFoundError(f"Unknown approval_id: {approval_id!r}")

            self._validate_approval_row(
                conn,
                row,
                session_id=session_id,
                action_type=action_type,
                target_key=target_key,
                payload=payload,
                prospect_id=prospect_id,
                company_id=company_id,
                product_id=product_id,
                outbox_id=outbox_id,
                execution_key=execution_key,
                now=now,
                now_iso=now_iso,
            )

            if row["status"] == "approved":
                conn.execute(
                    """
                    UPDATE owner_approvals
                    SET status = 'reserved',
                        bound_outbox_id = ?,
                        bound_execution_key = ?,
                        reserved_at = ?,
                        updated_at = ?
                    WHERE approval_id = ?
                    """,
                    (outbox_id, execution_key, now_iso, now_iso, approval_id),
                )
                self.memory_store._append_ledger_tx(
                    conn,
                    session_id=session_id,
                    scope="work",
                    event_type="approval.reserved_for_outbox",
                    entity_ref=approval_id,
                    payload={
                        "outbox_id": outbox_id,
                        "execution_key": execution_key,
                        "action_hash": row["action_hash"],
                    },
                    source="approval_manager",
                    ts_utc=now_iso,
                )

            updated = conn.execute(
                "SELECT * FROM owner_approvals WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
            assert updated is not None
            return self._row_to_approval_dict(updated)

    def _consume_for_outbox_tx(
        self,
        conn: sqlite3.Connection,
        *,
        outbox_id: str,
        execution_key: str,
        now_iso: str,
        event_type: str = "approval.consumed",
    ) -> dict[str, Any] | None:
        row = conn.execute(
            """
            SELECT * FROM owner_approvals
            WHERE bound_outbox_id = ? AND bound_execution_key = ?
            """,
            (outbox_id, execution_key),
        ).fetchone()
        if row is None:
            return None
        if row["status"] == "consumed":
            return self._row_to_approval_dict(row)
        if row["status"] != "reserved":
            raise ApprovalConflictError(
                f"Cannot consume approval {row['approval_id']!r} from status {row['status']!r}."
            )
        conn.execute(
            """
            UPDATE owner_approvals
            SET status = 'consumed', consumed_at = ?, updated_at = ?
            WHERE approval_id = ?
            """,
            (now_iso, now_iso, row["approval_id"]),
        )
        self.memory_store._append_ledger_tx(
            conn,
            session_id=row["session_id"],
            scope="work",
            event_type=event_type,
            entity_ref=row["approval_id"],
            payload={"outbox_id": outbox_id, "execution_key": execution_key},
            source="approval_manager",
            ts_utc=now_iso,
        )
        done = conn.execute(
            "SELECT * FROM owner_approvals WHERE approval_id = ?",
            (row["approval_id"],),
        ).fetchone()
        assert done is not None
        return self._row_to_approval_dict(done)

    def consume_for_outbox(
        self,
        *,
        outbox_id: str,
        execution_key: str,
    ) -> dict[str, Any] | None:
        """Finalize single-use approval as 'consumed' after bound outbox finishes."""
        now_iso = _to_iso(_utc_now(self._now_fn))
        with self.memory_store._connect(immediate=True) as conn:
            return self._consume_for_outbox_tx(
                conn,
                outbox_id=outbox_id,
                execution_key=execution_key,
                now_iso=now_iso,
            )

    def reconcile_after_restart(
        self,
        session_id: str,
        *,
        source: str = "recovery",
    ) -> dict[str, Any]:
        """Atomically reconcile outbox crashes AND reserved approvals whose outbox already completed."""
        now_iso = _to_iso(_utc_now(self._now_fn))
        consumed_approvals: list[dict[str, Any]] = []
        with self.memory_store._connect(immediate=True) as conn:
            recovery = self.memory_store._recover_after_restart_tx(
                conn,
                session_id,
                source=source,
                now=now_iso,
            )
            reserved_rows = conn.execute(
                """
                SELECT * FROM owner_approvals
                WHERE session_id = ? AND status = 'reserved' AND bound_outbox_id IS NOT NULL
                """,
                (session_id,),
            ).fetchall()
            for apr in reserved_rows:
                out_row = conn.execute(
                    "SELECT outbox_id, idempotency_key, status, completed_at FROM outbox_actions WHERE outbox_id = ?",
                    (apr["bound_outbox_id"],),
                ).fetchone()
                if out_row is not None and out_row["status"] == "completed":
                    consumed = self._consume_for_outbox_tx(
                        conn,
                        outbox_id=out_row["outbox_id"],
                        execution_key=out_row["idempotency_key"],
                        now_iso=out_row["completed_at"] or now_iso,
                        event_type="approval.consumed_reconciled",
                    )
                    if consumed is not None:
                        consumed_approvals.append(consumed)
        return {**recovery, "reconciled_consumed_approvals": consumed_approvals}

    def reconcile_outbox_action(
        self,
        outbox_id: str,
        *,
        decision: str,
        result: Mapping[str, Any] | None = None,
        error: str | None = None,
        downstream_idempotent: bool = False,
        verified_not_executed: bool = False,
        step_name: str | None = None,
        source: str = "reconciliation",
        secrets: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Atomically resolve an interrupted outbox action and synchronize its bound approval state."""
        now_iso = _to_iso(_utc_now(self._now_fn))
        with self.memory_store._connect(immediate=True) as conn:
            reconciled = self.memory_store._reconcile_outbox_action_tx(
                conn,
                outbox_id,
                decision=decision,
                result=result,
                error=error,
                downstream_idempotent=downstream_idempotent,
                verified_not_executed=verified_not_executed,
                step_name=step_name,
                source=source,
                now=now_iso,
                secrets=secrets,
            )
            if decision == "mark_completed":
                self._consume_for_outbox_tx(
                    conn,
                    outbox_id=outbox_id,
                    execution_key=reconciled["idempotency_key"],
                    now_iso=now_iso,
                    event_type="approval.consumed_reconciled",
                )
        return reconciled

    # -----------------------------------------------------------------------
    # Reusable Template Approvals (Exact ID + Version + Content SHA-256)
    # -----------------------------------------------------------------------

    def register_template(
        self,
        *,
        session_id: str,
        template_id: str,
        template_version: str,
        subject_template: str,
        body_template: str,
        product_id: str,
        claim_ids: Sequence[str] = (),
        requested_by: str,
        template_record_id: str | None = None,
    ) -> dict[str, Any]:
        """Register a new or edited outreach template in pending_approval state."""
        now_iso = _to_iso(_utc_now(self._now_fn))
        bundle = self.business_config.get_active_bundle()
        product = bundle.get_product(product_id, allow_draft=True)
        content_sha256 = compute_template_content_hash(
            template_id=template_id,
            subject_template=subject_template,
            body_template=body_template,
            claim_ids=claim_ids,
        )
        rec_id = template_record_id or _new_id("tpl")
        clean_subject = self.memory_store._scrub_str(subject_template)
        clean_body = self.memory_store._scrub_str(body_template)

        with self.memory_store._connect(immediate=True) as conn:
            dup = conn.execute(
                "SELECT * FROM approved_templates WHERE template_id = ? AND template_version = ?",
                (template_id, template_version),
            ).fetchone()
            if dup is not None:
                if dup["content_sha256"] == content_sha256:
                    return self._row_to_template_dict(dup)
                raise ApprovalConflictError(
                    f"Template {template_id!r}@{template_version} already exists with different content; bump template_version."
                )

            conn.execute(
                """
                INSERT INTO approved_templates (
                    template_record_id, template_id, template_version, content_sha256,
                    subject_template, body_template, product_id, product_version,
                    owner_version, bundle_hash, claim_ids_json, status,
                    requested_by, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending_approval', ?, ?, ?)
                """,
                (
                    rec_id,
                    template_id,
                    template_version,
                    content_sha256,
                    clean_subject,
                    clean_body,
                    product_id,
                    product.version,
                    bundle.owner.lineage.version,
                    bundle.version_info.bundle_hash,
                    json.dumps(list(claim_ids)),
                    requested_by,
                    now_iso,
                    now_iso,
                ),
            )
            self.memory_store._append_ledger_tx(
                conn,
                session_id=session_id,
                scope="work",
                event_type="template.registered",
                entity_ref=rec_id,
                payload={
                    "template_id": template_id,
                    "template_version": template_version,
                    "content_sha256": content_sha256,
                    "product_id": product_id,
                    "product_version": product.version,
                    "requested_by": requested_by,
                },
                source=requested_by,
                ts_utc=now_iso,
            )
            row = conn.execute(
                "SELECT * FROM approved_templates WHERE template_record_id = ?",
                (rec_id,),
            ).fetchone()
            assert row is not None
            return self._row_to_template_dict(row)

    def approve_template(
        self,
        template_record_id: str,
        *,
        proof: OwnerDecisionProof,
        decision_note: str = "",
        session_id: str = "business-governance",
    ) -> dict[str, Any]:
        """Verify HMAC owner proof and mark an outreach template reusable under Tier 2."""
        now_iso = _to_iso(_utc_now(self._now_fn))
        bundle = self.business_config.get_active_bundle()

        with self.memory_store._connect(immediate=True) as conn:
            row = conn.execute(
                "SELECT * FROM approved_templates WHERE template_record_id = ?",
                (template_record_id,),
            ).fetchone()
            if row is None:
                raise ApprovalNotFoundError(f"Unknown template_record_id: {template_record_id!r}")
            if row["status"] != "pending_approval":
                raise ApprovalConflictError(
                    f"Template {template_record_id!r} cannot be approved from status {row['status']!r}."
                )
            if row["bundle_hash"] != bundle.version_info.bundle_hash:
                conn.execute(
                    "UPDATE approved_templates SET status = 'superseded', updated_at = ? WHERE template_record_id = ?",
                    (now_iso, template_record_id),
                )
                raise ApprovalStaleError(
                    f"Template {template_record_id!r} is stale relative to active business version."
                )

            principal = self.authenticator.verify_proof(
                proof,
                owner=bundle.owner,
                expected_action="template.approve",
                expected_target_ref=template_record_id,
                expected_details={
                    "template_record_id": template_record_id,
                    "template_id": row["template_id"],
                    "template_version": row["template_version"],
                    "content_sha256": row["content_sha256"],
                    "bundle_hash": row["bundle_hash"],
                    "decision": "approve",
                },
                allow_delegate=True,
            )
            self.business_config._claim_nonce_tx(
                conn,
                principal,
                action="template.approve",
                target_ref=template_record_id,
                now_iso=now_iso,
            )
            # Supersede earlier approved versions of the same template_id.
            conn.execute(
                """
                UPDATE approved_templates
                SET status = 'superseded', updated_at = ?
                WHERE template_id = ? AND template_record_id != ? AND status = 'approved'
                """,
                (now_iso, row["template_id"], template_record_id),
            )
            conn.execute(
                """
                UPDATE approved_templates
                SET status = 'approved',
                    decided_by = ?,
                    auth_method = ?,
                    auth_nonce = ?,
                    decision_note = ?,
                    updated_at = ?
                WHERE template_record_id = ?
                """,
                (
                    principal.principal_id,
                    principal.auth_method,
                    principal.nonce,
                    self.memory_store._scrub_str(decision_note),
                    now_iso,
                    template_record_id,
                ),
            )
            self.memory_store._append_ledger_tx(
                conn,
                session_id=session_id,
                scope="work",
                event_type="template.approved",
                entity_ref=template_record_id,
                payload={
                    "template_id": row["template_id"],
                    "template_version": row["template_version"],
                    "content_sha256": row["content_sha256"],
                    "decided_by": principal.principal_id,
                    "auth_nonce": principal.nonce,
                },
                source=principal.principal_id,
                ts_utc=now_iso,
            )
            updated = conn.execute(
                "SELECT * FROM approved_templates WHERE template_record_id = ?",
                (template_record_id,),
            ).fetchone()
            assert updated is not None
            return self._row_to_template_dict(updated)

    def revoke_template(
        self,
        template_record_id: str,
        *,
        proof: OwnerDecisionProof,
        decision_note: str = "",
        session_id: str = "business-governance",
    ) -> dict[str, Any]:
        """Verify HMAC owner proof and revoke a reusable template immediately."""
        now_iso = _to_iso(_utc_now(self._now_fn))
        bundle = self.business_config.get_active_bundle()

        with self.memory_store._connect(immediate=True) as conn:
            row = conn.execute(
                "SELECT * FROM approved_templates WHERE template_record_id = ?",
                (template_record_id,),
            ).fetchone()
            if row is None:
                raise ApprovalNotFoundError(f"Unknown template_record_id: {template_record_id!r}")
            if row["status"] not in {"approved", "pending_approval"}:
                raise ApprovalConflictError(
                    f"Template {template_record_id!r} cannot be revoked from status {row['status']!r}."
                )
            principal = self.authenticator.verify_proof(
                proof,
                owner=bundle.owner,
                expected_action="template.revoke",
                expected_target_ref=template_record_id,
                expected_details={
                    "template_record_id": template_record_id,
                    "template_id": row["template_id"],
                    "template_version": row["template_version"],
                    "decision": "revoke",
                },
                allow_delegate=True,
            )
            self.business_config._claim_nonce_tx(
                conn,
                principal,
                action="template.revoke",
                target_ref=template_record_id,
                now_iso=now_iso,
            )
            conn.execute(
                """
                UPDATE approved_templates
                SET status = 'revoked',
                    revoked_at = ?,
                    decision_note = ?,
                    updated_at = ?
                WHERE template_record_id = ?
                """,
                (now_iso, self.memory_store._scrub_str(decision_note), now_iso, template_record_id),
            )
            self.memory_store._append_ledger_tx(
                conn,
                session_id=session_id,
                scope="work",
                event_type="template.revoked",
                entity_ref=template_record_id,
                payload={
                    "template_id": row["template_id"],
                    "template_version": row["template_version"],
                    "revoked_by": principal.principal_id,
                    "auth_nonce": principal.nonce,
                },
                source=principal.principal_id,
                ts_utc=now_iso,
            )
            updated = conn.execute(
                "SELECT * FROM approved_templates WHERE template_record_id = ?",
                (template_record_id,),
            ).fetchone()
            assert updated is not None
            return self._row_to_template_dict(updated)

    def match_approved_template(
        self,
        *,
        template_id: str,
        template_version: str,
        subject_template: str,
        body_template: str,
        product_id: str,
        claim_ids: Sequence[str],
        active_bundle: RegistryBundle,
    ) -> dict[str, Any] | None:
        """Return active approved template ONLY if ID, version, content SHA-256, and bundle pins match."""
        expected_sha = compute_template_content_hash(
            template_id=template_id,
            subject_template=subject_template,
            body_template=body_template,
            claim_ids=claim_ids,
        )
        prod = active_bundle.get_product(product_id, allow_draft=True)
        with self.memory_store._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM approved_templates
                WHERE template_id = ? AND template_version = ? AND status = 'approved'
                """,
                (template_id, template_version),
            ).fetchone()
            if row is None:
                return None
            if row["content_sha256"] != expected_sha:
                return None
            if row["product_id"] != product_id or row["product_version"] != prod.version:
                return None
            if row["owner_version"] != active_bundle.owner.lineage.version:
                return None
            if row["bundle_hash"] != active_bundle.version_info.bundle_hash:
                return None
            return self._row_to_template_dict(row)
