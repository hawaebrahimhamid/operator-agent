"""Phase 7 isolated subprocess adapter for Week 2 Factory Contract v1 (``factory@1.0.0``).

Bridges Week 3 ``PilotDeliveryToolKit`` (`FactoryChannelTransport`) to the external
Week 2 verified delivery harness (`app.handlers`: ``describe``, ``submit_order``,
``order_status``, ``deliver``) in isolated test mode:
- Uses Week 2's own virtual environment Python interpreter (never cross-polluting
  Week 3's environment or modifying Week 2 files).
- Executes each Factory call in an isolated subprocess against an explicit,
  caller-supplied SQLite ``week2_db_path`` outside Week 2's ``data/`` directory.
- Explicitly sets ``load_dotenv_file=False`` and builds a minimal child process
  environment excluding Sim Hours relay, model API, owner auth, and webhook secrets.
- Passes arguments via stdin JSON (never CLI arguments) with strict input/output
  validation, bounded timeouts, secret redaction, and fail-closed semantics.
- Never retries ``submit_order`` automatically after an uncertain subprocess outcome.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Literal

from operator_agent.config import apply_text_scrubber, is_sensitive_key, redact_secrets

TextScrubber = Callable[[str], str]

FACTORY_CONTRACT_VERSION = "1"
SUPPORTED_FACTORY_TOOLS = frozenset({"describe", "submit_order", "order_status", "deliver"})
VALID_ORDER_KINDS = frozenset({"new_product", "change"})
VALID_DELIVERY_STATUSES = frozenset({"handled", "deferred", "rejected"})

_MINIMAL_OS_ENV_KEYS = (
    "PATH",
    "SYSTEMROOT",
    "COMSPEC",
    "WINDIR",
    "PATHEXT",
    "TEMP",
    "TMP",
    "TMPDIR",
    "HOME",
    "USERPROFILE",
    "LANG",
    "LC_ALL",
)

# Fixed helper script executed inside the Week 2 Python interpreter.
# All arguments arrive over stdin JSON; nothing is interpolated into Python source.
_SUBPROCESS_DISPATCH_SCRIPT = r"""
import json
import os
import sys

def _emit(payload):
    sys.stdout.write(json.dumps(payload, allow_nan=False, ensure_ascii=False))
    sys.stdout.flush()

try:
    req = json.loads(sys.stdin.read())
    if not isinstance(req, dict):
        raise ValueError("Invalid request envelope.")
    tool = req.get("tool")
    args = req.get("args")
    db_path = req.get("db_path")
    if tool not in {"describe", "submit_order", "order_status", "deliver"}:
        raise ValueError(f"Unsupported tool: {tool!r}")
    if not isinstance(args, dict):
        raise ValueError("Tool args must be a JSON object.")
    if not isinstance(db_path, str) or not db_path.strip():
        raise ValueError("Missing explicit db_path.")

    os.environ["DATABASE_PATH"] = db_path
    from app.order_store import configure_default_order_store
    from app import handlers as factory_handlers

    configure_default_order_store(db_path=db_path, load_dotenv_file=False)
    fn = getattr(factory_handlers, tool)
    res = fn(**args)
    _emit({"ok": True, "result": res})
except Exception as exc:
    _emit({"ok": False, "error": str(exc), "error_type": type(exc).__name__})
    sys.exit(2)
""".strip()


class Week2FactoryError(RuntimeError):
    """Base fail-closed error for the Week 2 Factory v1 subprocess adapter."""


class Week2FactoryConfigError(Week2FactoryError, ValueError):
    """Raised when Week 2 harness path, Python interpreter, or isolated DB path is invalid."""


class Week2FactoryValidationError(Week2FactoryError, ValueError):
    """Raised when Factory v1 request arguments or response payloads violate contract rules."""


class Week2FactoryTimeoutError(Week2FactoryError, TimeoutError):
    """Raised when a Week 2 subprocess invocation exceeds the configured timeout."""


class Week2FactorySubprocessError(Week2FactoryError):
    """Raised when the isolated Week 2 subprocess exits non-zero or returns invalid JSON."""


def derive_pilot_order_keys(
    *,
    session_id: str,
    company_id: str,
    product_id: str,
    prospect_id: str,
) -> tuple[str, str]:
    """Derive deterministic Week 2 ``order_id`` and Week 3 ``idempotency_key`` for one pilot."""
    for field_name, val in (
        ("session_id", session_id),
        ("company_id", company_id),
        ("product_id", product_id),
        ("prospect_id", prospect_id),
    ):
        if not isinstance(val, str) or not val.strip():
            raise Week2FactoryValidationError(f"{field_name} must be a non-empty string.")
    canonical = json.dumps(
        {
            "session_id": session_id.strip(),
            "company_id": company_id.strip(),
            "product_id": product_id.strip(),
            "prospect_id": prospect_id.strip(),
        },
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()[:16]
    order_id = f"ord-{digest}"
    idempotency_key = f"pilot-sub-{digest}"
    return order_id, idempotency_key


def _require_clean_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise Week2FactoryValidationError(f"{field_name} must be a non-empty string.")
    if any(ch in value for ch in ("\r", "\n", "\x00")):
        raise Week2FactoryValidationError(f"{field_name} must not contain control characters.")
    return value


def _validate_json_object(value: Any, field_name: str, *, allow_empty: bool = False) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise Week2FactoryValidationError(f"{field_name} must be a JSON object/mapping.")
    if not allow_empty and not value:
        raise Week2FactoryValidationError(f"{field_name} must not be empty.")
    try:
        serialized = json.dumps(dict(value), allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        raise Week2FactoryValidationError(f"{field_name} must be strictly JSON serializable: {exc}") from None
    if "\x00" in serialized:
        raise Week2FactoryValidationError(f"{field_name} must not contain NUL bytes.")
    decoded = json.loads(serialized)
    if not isinstance(decoded, dict):
        raise Week2FactoryValidationError(f"{field_name} must decode to a JSON object.")
    return decoded


def _collect_mapping_secrets(value: Any) -> tuple[str, ...]:
    found: list[str] = []

    def _walk(node: Any, parent_key: str | None = None) -> None:
        if isinstance(node, Mapping):
            for k, v in node.items():
                key_str = str(k) if k is not None else None
                if (
                    key_str is not None
                    and is_sensitive_key(key_str)
                    and isinstance(v, str)
                    and v.strip()
                ):
                    found.append(v)
                _walk(v, key_str)
        elif isinstance(node, (list, tuple)):
            for item in node:
                _walk(item, parent_key)
        elif isinstance(node, str) and parent_key is not None and is_sensitive_key(parent_key) and node.strip():
            found.append(node)

    _walk(value)
    return tuple(dict.fromkeys(found))


def _resolve_week2_python(harness_root: Path, python_executable: Path | str | None) -> Path:
    if python_executable is not None:
        candidate = Path(python_executable)
    else:
        win_py = harness_root / ".venv" / "Scripts" / "python.exe"
        posix_py = harness_root / ".venv" / "bin" / "python"
        candidate = win_py if win_py.exists() else posix_py
    resolved = candidate.resolve(strict=False)
    if not resolved.is_file():
        raise Week2FactoryConfigError(
            f"Week 2 Python interpreter not found at {resolved}; refusing system Python fallback."
        )
    return resolved


def _resolve_isolated_db_path(harness_root: Path, week2_db_path: Path | str) -> Path:
    if not isinstance(week2_db_path, (Path, str)) or (
        isinstance(week2_db_path, str) and not week2_db_path.strip()
    ):
        raise Week2FactoryConfigError("week2_db_path must be an explicit non-empty SQLite file path.")
    raw_str = str(week2_db_path).strip()
    if raw_str == ":memory:" or raw_str.startswith("file::memory:") or "mode=memory" in raw_str.lower():
        raise Week2FactoryConfigError("week2_db_path must be a durable file path, not an in-memory SQLite URI.")
    candidate = Path(raw_str)
    if candidate.exists() and candidate.is_dir():
        raise Week2FactoryConfigError(f"week2_db_path {candidate} points to a directory, expected a SQLite file.")
    resolved_db = candidate.resolve(strict=False)
    if resolved_db.parent == resolved_db:
        raise Week2FactoryConfigError(f"week2_db_path {resolved_db} must include a parent directory.")

    harness_data_dir = (harness_root / "data").resolve(strict=False)
    default_db = (harness_data_dir / "orders.sqlite3").resolve(strict=False)
    if resolved_db == default_db or resolved_db.is_relative_to(harness_data_dir):
        raise Week2FactoryConfigError(
            f"Refusing week2_db_path {resolved_db}: must stay isolated outside Week 2 repository data directory."
        )
    return resolved_db


class Week2FactoryAdapter:
    """Isolated subprocess implementation of Week 3's ``FactoryChannelTransport``.

    Executes the real Week 2 ``app.handlers`` contract (``describe``, ``submit_order``,
    ``order_status``, ``deliver``) against an isolated SQLite database without
    loading Week 2 ``.env`` files or exposing relay/production credentials.
    """

    def __init__(
        self,
        *,
        week2_harness_path: Path | str,
        week2_db_path: Path | str,
        python_executable: Path | str | None = None,
        timeout_seconds: float = 15.0,
        secret_provider: Callable[[], Sequence[str]] | None = None,
        text_scrubber: TextScrubber | None = None,
    ) -> None:
        if not isinstance(week2_harness_path, (Path, str)) or (
            isinstance(week2_harness_path, str) and not week2_harness_path.strip()
        ):
            raise Week2FactoryConfigError("week2_harness_path must be a non-empty directory path.")

        harness_root = Path(week2_harness_path).resolve(strict=False)
        if not harness_root.is_dir():
            raise Week2FactoryConfigError(f"Week 2 harness directory does not exist: {harness_root}.")
        if not (harness_root / "app" / "contract.py").is_file() or not (harness_root / "app" / "handlers.py").is_file():
            raise Week2FactoryConfigError(
                f"Directory {harness_root} does not contain Week 2 app/contract.py and app/handlers.py."
            )

        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(float(timeout_seconds))
            or float(timeout_seconds) <= 0.0
        ):
            raise Week2FactoryConfigError("timeout_seconds must be a finite number > 0.")

        self.week2_harness_path = harness_root
        self.python_executable = _resolve_week2_python(harness_root, python_executable)
        self.week2_db_path = _resolve_isolated_db_path(harness_root, week2_db_path)
        self.timeout_seconds = float(timeout_seconds)
        self._secret_provider = secret_provider
        self._text_scrubber = text_scrubber

    def _collect_secrets(self, extra_secrets: Sequence[str] = ()) -> tuple[str, ...]:
        collected: list[str] = []
        if self._secret_provider is not None:
            try:
                for sec in self._secret_provider():
                    if isinstance(sec, str) and sec:
                        collected.append(sec)
            except Exception:
                pass
        for sec in extra_secrets:
            if isinstance(sec, str) and sec:
                collected.append(sec)
        return tuple(sorted(set(collected), key=len, reverse=True))

    def _scrub_text(self, text: str, *, extra_secrets: Sequence[str] = ()) -> str:
        secrets = self._collect_secrets(extra_secrets)
        cleaned = str(redact_secrets(str(text), secrets=secrets))
        return apply_text_scrubber(cleaned, self._text_scrubber)

    def _scrub_obj(self, value: Any, *, extra_secrets: Sequence[str] = ()) -> Any:
        secrets = self._collect_secrets(extra_secrets)
        cleaned = redact_secrets(value, secrets=secrets)
        if self._text_scrubber is None:
            return cleaned
        if isinstance(cleaned, str):
            return self._text_scrubber(cleaned)
        if isinstance(cleaned, Mapping):
            return {k: self._scrub_obj(v, extra_secrets=extra_secrets) for k, v in cleaned.items()}
        if isinstance(cleaned, list):
            return [self._scrub_obj(v, extra_secrets=extra_secrets) for v in cleaned]
        return cleaned

    def _build_sanitized_env(self) -> dict[str, str]:
        child_env: dict[str, str] = {}
        for key in _MINIMAL_OS_ENV_KEYS:
            val = os.environ.get(key)
            if isinstance(val, str) and val:
                child_env[key] = val
        child_env["PYTHONPATH"] = str(self.week2_harness_path)
        child_env["DATABASE_PATH"] = str(self.week2_db_path)
        child_env["PYTHONUTF8"] = "1"
        child_env["PYTHONDONTWRITEBYTECODE"] = "1"
        return child_env

    def _invoke_subprocess(
        self,
        *,
        tool: str,
        args: Mapping[str, Any],
        extra_secrets: Sequence[str] = (),
    ) -> dict[str, Any]:
        if tool not in SUPPORTED_FACTORY_TOOLS:
            raise Week2FactoryValidationError(f"Unsupported Factory v1 tool: {tool!r}.")

        self.week2_db_path.parent.mkdir(parents=True, exist_ok=True)
        request_payload = json.dumps(
            {
                "tool": tool,
                "args": dict(args),
                "db_path": str(self.week2_db_path),
            },
            allow_nan=False,
            ensure_ascii=False,
        )
        child_env = self._build_sanitized_env()

        # Run inside an empty temporary directory so Week 2 never implicitly resolves .env from CWD.
        with tempfile.TemporaryDirectory(prefix="week2-factory-cwd-") as iso_cwd:
            try:
                proc = subprocess.run(
                    [str(self.python_executable), "-c", _SUBPROCESS_DISPATCH_SCRIPT],
                    input=request_payload,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    cwd=iso_cwd,
                    env=child_env,
                    timeout=self.timeout_seconds,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                raise Week2FactoryTimeoutError(
                    f"Week 2 Factory tool {tool!r} timed out after {self.timeout_seconds}s."
                ) from None
            except OSError as exc:
                safe_err = self._scrub_text(str(exc), extra_secrets=extra_secrets)
                raise Week2FactorySubprocessError(
                    f"Failed to launch Week 2 Python subprocess for {tool!r}: {safe_err}"
                ) from None

        raw_stdout = (proc.stdout or "").strip()
        raw_stderr = (proc.stderr or "").strip()
        if proc.returncode != 0:
            # If the harness emitted structured JSON error details, prefer its redacted message.
            err_detail = raw_stderr or raw_stdout or f"exit code {proc.returncode}"
            try:
                parsed_err = json.loads(raw_stdout) if raw_stdout else None
                if isinstance(parsed_err, Mapping) and parsed_err.get("error"):
                    err_detail = f"{parsed_err.get('error_type') or 'Error'}: {parsed_err['error']}"
            except Exception:
                pass
            safe_detail = self._scrub_text(err_detail, extra_secrets=extra_secrets)
            raise Week2FactorySubprocessError(
                f"Week 2 Factory tool {tool!r} failed (exit={proc.returncode}): {safe_detail}"
            )

        if not raw_stdout:
            raise Week2FactoryValidationError(
                f"Week 2 Factory tool {tool!r} returned empty stdout."
            )

        try:
            envelope = json.loads(raw_stdout)
        except json.JSONDecodeError as exc:
            safe_out = self._scrub_text(raw_stdout[:300], extra_secrets=extra_secrets)
            raise Week2FactoryValidationError(
                f"Week 2 Factory tool {tool!r} returned malformed JSON ({exc.msg}): {safe_out}"
            ) from None

        if not isinstance(envelope, dict) or envelope.get("ok") is not True:
            safe_err = self._scrub_text(
                str(envelope.get("error") if isinstance(envelope, Mapping) else envelope),
                extra_secrets=extra_secrets,
            )
            raise Week2FactorySubprocessError(
                f"Week 2 Factory tool {tool!r} did not succeed: {safe_err}"
            )

        result = envelope.get("result")
        if not isinstance(result, dict):
            raise Week2FactoryValidationError(
                f"Week 2 Factory tool {tool!r} must return a JSON object."
            )
        return self._scrub_obj(result, extra_secrets=extra_secrets)

    def describe(self) -> dict[str, Any]:
        """Call Week 2 ``app.handlers.describe()`` and validate Factory v1 identity."""
        res = self._invoke_subprocess(tool="describe", args={})
        if (
            str(res.get("contract_version", "")) != FACTORY_CONTRACT_VERSION
            or not isinstance(res.get("name"), str)
            or not res["name"].strip()
            or not isinstance(res.get("version"), str)
            or not res["version"].strip()
        ):
            raise Week2FactoryValidationError(
                f"Invalid Factory v1 describe() response: {res!r}"
            )
        return res

    def submit_order(
        self,
        *,
        order_id: str,
        run_id: str,
        kind: Literal["new_product", "change"],
        client_name: str,
        request_text: str,
        world: Mapping[str, Any],
        virtual_now: str,
        product_id: str | None = None,
    ) -> dict[str, Any]:
        """Call Week 2 ``app.handlers.submit_order(...)`` once with exact Factory v1 args.

        Never retries automatically after an uncertain subprocess failure or timeout.
        """
        clean_order_id = _require_clean_str(order_id, "order_id")
        clean_run_id = _require_clean_str(run_id, "run_id")
        clean_client = _require_clean_str(client_name, "client_name")
        clean_request = _require_clean_str(request_text, "request_text")
        clean_vnow = _require_clean_str(virtual_now, "virtual_now")

        if not isinstance(kind, str) or kind not in VALID_ORDER_KINDS:
            raise Week2FactoryValidationError(f"Unsupported Factory v1 order kind: {kind!r}.")

        clean_world = _validate_json_object(world, "world", allow_empty=False)
        extra_secrets = _collect_mapping_secrets(clean_world)

        clean_product_id: str | None = None
        if product_id is not None:
            clean_product_id = _require_clean_str(product_id, "product_id")
        if kind == "change" and clean_product_id is None:
            raise Week2FactoryValidationError("product_id is required when kind='change'.")

        args: dict[str, Any] = {
            "order_id": clean_order_id,
            "run_id": clean_run_id,
            "kind": kind,
            "client_name": clean_client,
            "request_text": clean_request,
            "world": clean_world,
            "virtual_now": clean_vnow,
        }
        if clean_product_id is not None:
            args["product_id"] = clean_product_id

        res = self._invoke_subprocess(
            tool="submit_order",
            args=args,
            extra_secrets=extra_secrets,
        )
        accepted = res.get("accepted")
        message = res.get("message")
        if not isinstance(accepted, bool) or not isinstance(message, str):
            raise Week2FactoryValidationError(
                f"Invalid Factory v1 submit_order() response: {res!r}"
            )
        if accepted and (not isinstance(res.get("product_id"), str) or not res["product_id"].strip()):
            raise Week2FactoryValidationError(
                f"Accepted submit_order() response lacks non-empty product_id: {res!r}"
            )
        return res

    def order_status(self, *, order_id: str) -> dict[str, Any]:
        """Call Week 2 ``app.handlers.order_status(order_id=...)`` and validate response."""
        clean_order_id = _require_clean_str(order_id, "order_id")
        res = self._invoke_subprocess(tool="order_status", args={"order_id": clean_order_id})
        if (
            res.get("order_id") != clean_order_id
            or not isinstance(res.get("state"), str)
            or not res["state"].strip()
        ):
            raise Week2FactoryValidationError(
                f"Invalid Factory v1 order_status() response: {res!r}"
            )
        return res

    def deliver(
        self,
        *,
        product_id: str,
        request_id: str,
        kind: str,
        virtual_now: str,
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Call Week 2 ``app.handlers.deliver(...)`` and validate response shape."""
        clean_pid = _require_clean_str(product_id, "product_id")
        clean_rid = _require_clean_str(request_id, "request_id")
        clean_kind = _require_clean_str(kind, "kind")
        clean_vnow = _require_clean_str(virtual_now, "virtual_now")
        clean_payload = _validate_json_object(payload, "payload", allow_empty=True)
        extra_secrets = _collect_mapping_secrets(clean_payload)

        res = self._invoke_subprocess(
            tool="deliver",
            args={
                "product_id": clean_pid,
                "request_id": clean_rid,
                "kind": clean_kind,
                "virtual_now": clean_vnow,
                "payload": clean_payload,
            },
            extra_secrets=extra_secrets,
        )
        status = res.get("status")
        if not isinstance(status, str) or status not in VALID_DELIVERY_STATUSES:
            raise Week2FactoryValidationError(
                f"Invalid Factory v1 deliver() status in response: {res!r}"
            )
        if "summary" in res and not isinstance(res["summary"], str):
            raise Week2FactoryValidationError(
                f"Invalid Factory v1 deliver() summary type: {res!r}"
            )
        return res
