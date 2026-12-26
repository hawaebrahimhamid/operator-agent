"""Dedicated explicit opt-in Relay worker runner for the Operator Agent.

Importing this module never loads ``.env``, reads credentials, connects to any
network endpoint, or starts a background Relay worker. The runner only executes
when explicitly invoked and ``OPERATOR_ENABLE_RELAY=true`` is configured.
"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import os
from pathlib import Path
import signal
import sys
from typing import Any

from operator_agent.config import OperatorConfig, _parse_strict_bool_env
try:
    from dotenv import dotenv_values
except ImportError:  # pragma: no cover - optional fallback before venv install
    dotenv_values = None  # type: ignore[assignment]
from operator_agent.contract_core import (
    OPERATOR_REGISTERED_CONTRACT_VERSION,
    ContractSchemaSpec,
)
from operator_agent.relay import (
    DEFAULT_RELAY_WAIT_S,
    ENV_RELAY_KEY,
    ENV_RELAY_URL,
    RelayClient,
    RelayConfig,
    RelayConfigError,
    RelayError,
    RelayWorker,
    scrub_relay_secrets,
)
from operator_agent.server import (
    OperatorRuntime,
    build_relay_worker_for_runtime,
    create_operator_runtime,
)


@dataclass(frozen=True)
class RelayRunnerContext:
    """Explicit opt-in container holding runtime, client, and worker instances."""

    config: OperatorConfig
    runtime: OperatorRuntime = field(repr=False)
    client: RelayClient = field(repr=False)
    worker: RelayWorker = field(repr=False)


def _resolve_relative_path(root: Path, raw: str) -> Path:
    candidate = Path(raw)
    return candidate if candidate.is_absolute() else (root / candidate)


def _build_config_from_mapping(
    env: Mapping[str, str],
    *,
    project_root: Path | None = None,
) -> OperatorConfig:
    """Build an ``OperatorConfig`` purely from an explicit mapping without reading ``os.environ``."""
    root = project_root or Path(__file__).resolve().parent.parent
    enable_relay = _parse_strict_bool_env(
        env.get("OPERATOR_ENABLE_RELAY"),
        "OPERATOR_ENABLE_RELAY",
        default=False,
    )
    model_provider = str(env.get("OPERATOR_MODEL_PROVIDER", "offline")).strip().lower() or "offline"
    if model_provider not in {"offline", "openrouter"}:
        raise ValueError("OPERATOR_MODEL_PROVIDER must be 'offline' or 'openrouter'")

    budget_raw = str(env.get("OPERATOR_DAILY_BUDGET_USD", "5.00")).strip()
    daily_budget = float(budget_raw) if budget_raw else 5.00
    if daily_budget < 0:
        raise ValueError("OPERATOR_DAILY_BUDGET_USD must be non-negative")

    return OperatorConfig(
        env=str(env.get("OPERATOR_ENV", "test")).strip() or "test",
        log_level=str(env.get("OPERATOR_LOG_LEVEL", "INFO")).strip().upper() or "INFO",
        data_dir=_resolve_relative_path(root, str(env.get("OPERATOR_DATA_DIR", "data"))),
        log_dir=_resolve_relative_path(root, str(env.get("OPERATOR_LOG_DIR", "data/logs"))),
        trace_dir=_resolve_relative_path(root, str(env.get("OPERATOR_TRACE_DIR", "traces/local"))),
        model_base_url=str(env.get("OPERATOR_MODEL_BASE_URL", "https://openrouter.ai/api/v1")).strip(),
        model_id=str(env.get("OPERATOR_MODEL_ID", "openai/gpt-4o-mini")).strip(),
        daily_budget_usd=daily_budget,
        week2_harness_path=Path(str(env.get("WEEK2_HARNESS_PATH", str(root / "unused_week2")))),
        relay_url=str(env.get(ENV_RELAY_URL, "https://swan.10academy.org/api/mcp/relay")).strip(),
        model_provider=model_provider,
        enable_relay=enable_relay,
    )


def _load_runner_settings(
    *,
    project_root: Path | None = None,
    env_file: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[OperatorConfig, RelayConfig]:
    """Load non-secret settings + Relay config without mutating ``os.environ`` or leaking secrets."""
    root = project_root or Path(__file__).resolve().parent.parent
    if env is None:
        dotenv_path = env_file or (root / ".env")
        parsed_dotenv: dict[str, str] = {}
        if dotenv_values is not None and dotenv_path.is_file():
            for k, v in dotenv_values(dotenv_path=dotenv_path).items():
                if isinstance(k, str) and isinstance(v, str):
                    parsed_dotenv[k] = v
        # Process environment overrides .env without mutating global os.environ.
        source: Mapping[str, str] = {**parsed_dotenv, **os.environ}
    else:
        source = env

    cfg = _build_config_from_mapping(source, project_root=root)

    if not cfg.enable_relay:
        raise RelayConfigError(
            "Relay runner is disabled: set OPERATOR_ENABLE_RELAY=true to opt in."
        )

    raw_key = source.get(ENV_RELAY_KEY)
    if not isinstance(raw_key, str) or not raw_key.strip():
        raise RelayConfigError(f"Missing required Relay environment variable {ENV_RELAY_KEY!r}.")

    raw_url = source.get(ENV_RELAY_URL)
    resolved_url = raw_url.strip() if isinstance(raw_url, str) and raw_url.strip() else cfg.relay_url
    try:
        relay_cfg = RelayConfig(relay_url=resolved_url, relay_key=raw_key)
    except RelayConfigError as exc:
        raise RelayConfigError(scrub_relay_secrets(str(exc), (raw_key,))) from None
    return cfg, relay_cfg


def build_relay_runner(
    *,
    project_root: Path | None = None,
    env_file: Path | None = None,
    env: Mapping[str, str] | None = None,
    contract_version: str = OPERATOR_REGISTERED_CONTRACT_VERSION,
    wait_s: int = DEFAULT_RELAY_WAIT_S,
    max_reply_retries: int = 2,
    client_factory: Callable[[RelayConfig], RelayClient] | None = None,
) -> RelayRunnerContext:
    """Construct an offline-safe Relay runtime, client, and worker after explicit opt-in."""
    cfg, relay_cfg = _load_runner_settings(
        project_root=project_root,
        env_file=env_file,
        env=env,
    )
    runtime = create_operator_runtime(
        config=cfg,
        project_root=project_root,
        schema_spec=ContractSchemaSpec(contract_version=contract_version),
    )
    if runtime._register_internal_secret is not None:
        runtime._register_internal_secret(relay_cfg.relay_key)

    client = client_factory(relay_cfg) if client_factory is not None else RelayClient(relay_cfg)
    worker = build_relay_worker_for_runtime(
        runtime,
        client=client,
        wait_s=wait_s,
        max_reply_retries=max_reply_retries,
    )
    return RelayRunnerContext(config=cfg, runtime=runtime, client=client, worker=worker)


async def run_relay_runner(
    context: RelayRunnerContext | None = None,
    *,
    project_root: Path | None = None,
    env_file: Path | None = None,
    env: Mapping[str, str] | None = None,
    contract_version: str = OPERATOR_REGISTERED_CONTRACT_VERSION,
    wait_s: int = DEFAULT_RELAY_WAIT_S,
    max_reply_retries: int = 2,
    max_iterations: int | None = None,
    max_consecutive_errors: int | None = None,
    reconnect_delay_s: float = 1.0,
    max_reconnect_delay_s: float = 30.0,
    stop_event: asyncio.Event | None = None,
    install_signal_handlers: bool = True,
    client_factory: Callable[[RelayConfig], RelayClient] | None = None,
) -> dict[str, int]:
    """Start the explicit opt-in Relay worker loop and shut down cleanly on signal or stop."""
    active = context or build_relay_runner(
        project_root=project_root,
        env_file=env_file,
        env=env,
        contract_version=contract_version,
        wait_s=wait_s,
        max_reply_retries=max_reply_retries,
        client_factory=client_factory,
    )
    effective_stop = stop_event or asyncio.Event()
    loop = asyncio.get_running_loop()
    installed_sync_handlers: list[tuple[signal.Signals, Any]] = []
    installed_loop_signals: list[signal.Signals] = []

    def _trigger_stop() -> None:
        if not effective_stop.is_set():
            effective_stop.set()

    if install_signal_handlers:
        for sig_name in ("SIGINT", "SIGTERM"):
            sig = getattr(signal, sig_name, None)
            if sig is None:
                continue
            try:
                loop.add_signal_handler(sig, _trigger_stop)
                installed_loop_signals.append(sig)
            except (NotImplementedError, RuntimeError, ValueError):
                try:
                    prev = signal.getsignal(sig)
                    signal.signal(sig, lambda _signum, _frame: loop.call_soon_threadsafe(_trigger_stop))
                    installed_sync_handlers.append((sig, prev))
                except (OSError, RuntimeError, ValueError):
                    pass

    active.runtime.logger.info(
        "Starting RelayWorker relay_url=%s contract_version=%s wait_s=%d",
        active.client.config.relay_url,
        active.runtime.contract_core.adapter.schema_spec.contract_version,
        active.worker.wait_s,
    )
    try:
        stats = await active.worker.run(
            stop_event=effective_stop,
            max_iterations=max_iterations,
            max_consecutive_errors=max_consecutive_errors,
            reconnect_delay_s=reconnect_delay_s,
            max_reconnect_delay_s=max_reconnect_delay_s,
        )
    except asyncio.CancelledError:
        _trigger_stop()
        active.runtime.logger.info("RelayWorker cancelled; shutting down cleanly.")
        raise
    except BaseException as exc:
        safe_err = scrub_relay_secrets(str(exc), (active.client.config.relay_key,))
        if active.runtime._internal_text_scrubber is not None:
            safe_err = active.runtime._internal_text_scrubber(safe_err)
        active.runtime.logger.error(
            "RelayWorker stopped with error error_type=%s detail=%s",
            type(exc).__name__,
            safe_err,
        )
        if safe_err != str(exc):
            raise type(exc)(safe_err) from None
        raise
    finally:
        for sig in installed_loop_signals:
            try:
                loop.remove_signal_handler(sig)
            except (NotImplementedError, RuntimeError, ValueError):
                pass
        for sig, prev in installed_sync_handlers:
            try:
                signal.signal(sig, prev)
            except (OSError, RuntimeError, ValueError):
                pass

    active.runtime.logger.info(
        "RelayWorker stopped cleanly iterations=%d handled=%d skipped_unacked=%d",
        stats["iterations"],
        stats["handled"],
        stats["skipped_unacked"],
    )
    return stats


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m operator_agent.relay_runner",
        description="Explicit opt-in Relay worker runner for the Operator Agent.",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=None,
        help="Optional project root directory containing .env and data directories.",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Optional explicit .env file path.",
    )
    parser.add_argument(
        "--contract-version",
        default=OPERATOR_REGISTERED_CONTRACT_VERSION,
        help="Operator contract version for runtime initialization (default: 1.1.0).",
    )
    parser.add_argument(
        "--wait-s",
        type=int,
        default=DEFAULT_RELAY_WAIT_S,
        help="Long-poll timeout per Relay inbox poll in seconds (0..25).",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate configuration and build runtime/worker without opening a Relay session.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint requiring ``OPERATOR_ENABLE_RELAY=true`` before starting the worker."""
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        context = build_relay_runner(
            project_root=args.project_root,
            env_file=args.env_file,
            contract_version=args.contract_version,
            wait_s=args.wait_s,
        )
        if args.check_only:
            context.runtime.logger.info(
                "Relay runner configuration valid (check-only) relay_url=%s contract_version=%s",
                context.client.config.relay_url,
                context.runtime.contract_core.adapter.schema_spec.contract_version,
            )
            return 0
        asyncio.run(run_relay_runner(context=context))
        return 0
    except KeyboardInterrupt:
        return 0
    except (RelayError, ValueError, RuntimeError) as exc:
        safe_detail = scrub_relay_secrets(str(exc), ())
        sys.stderr.write(f"Relay runner failed ({type(exc).__name__}): {safe_detail}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
