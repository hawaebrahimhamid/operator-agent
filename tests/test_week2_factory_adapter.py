"""Phase 7 Step 2 tests: Isolated Week2FactoryAdapter against real Week 2 Factory v1."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sqlite3
import sys

import pytest

from operator_agent.config import load_config
from operator_agent.pilot_delivery import FactoryChannelTransport
from operator_agent.week2_factory_adapter import (
    Week2FactoryAdapter,
    Week2FactoryConfigError,
    Week2FactorySubprocessError,
    Week2FactoryTimeoutError,
    Week2FactoryValidationError,
    derive_pilot_order_keys,
)


def _get_real_week2_root() -> Path:
    cfg = load_config()
    root = cfg.week2_harness_path
    if not (root / "app" / "handlers.py").is_file():
        pytest.skip(f"Week 2 reference harness not present at {root}")
    return root


def _snapshot_file(path: Path) -> tuple[bool, int | None, int | None, str | None]:
    if not path.exists():
        return False, None, None, None
    st = path.stat()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return True, st.st_size, st.st_mtime_ns, digest


def test_adapter_conforms_to_protocol_and_derives_deterministic_keys(tmp_path: Path) -> None:
    root = _get_real_week2_root()
    adapter = Week2FactoryAdapter(
        week2_harness_path=root,
        week2_db_path=tmp_path / "iso_orders.sqlite3",
    )
    assert isinstance(adapter, FactoryChannelTransport)

    oid1, idem1 = derive_pilot_order_keys(
        session_id="sess-7",
        company_id="harbor-systems",
        product_id="verified-delivery-harness",
        prospect_id="p-omar",
    )
    oid2, idem2 = derive_pilot_order_keys(
        session_id="sess-7",
        company_id="harbor-systems",
        product_id="verified-delivery-harness",
        prospect_id="p-omar",
    )
    oid3, idem3 = derive_pilot_order_keys(
        session_id="sess-7",
        company_id="harbor-systems",
        product_id="verified-delivery-harness",
        prospect_id="p-other",
    )
    assert oid1 == oid2 and oid1.startswith("ord-")
    assert idem1 == idem2 and idem1.startswith("pilot-sub-")
    assert oid1 != oid3 and idem1 != idem3


def test_real_week2_describe_submit_idempotency_status_deliver_and_db_isolation(
    tmp_path: Path,
) -> None:
    root = _get_real_week2_root()
    normal_db = root / "data" / "orders.sqlite3"
    normal_before = _snapshot_file(normal_db)

    iso_db = tmp_path / "week2_isolated.sqlite3"
    adapter = Week2FactoryAdapter(
        week2_harness_path=root,
        week2_db_path=iso_db,
    )

    # Construction alone must NOT create DB or submit orders
    assert not iso_db.exists()

    # 1. describe()
    desc = adapter.describe()
    assert desc == {
        "contract_version": "1",
        "name": "verified-delivery-harness",
        "version": "0.1.0",
    }

    # 2. submit_order() persists into isolated DB ONLY and strips world secrets
    opaque_factory_tok = "opaque_week2_factory_tok_7788"
    order_kwargs = {
        "order_id": "ord-phase7-001",
        "run_id": "sess-phase7-1",
        "kind": "new_product",
        "client_name": "harbor-systems",
        "request_text": "Verify isolated git worktree pytest gate for Python repo.",
        "world": {
            "repo_name": "harbor-ci",
            "target_stack": "Python",
            "factory_token": opaque_factory_tok,
        },
        "virtual_now": "2026-12-25T10:00:00Z",
    }
    first = adapter.submit_order(**order_kwargs)
    assert first == {
        "accepted": True,
        "product_id": "ord-phase7-001",
        "message": "Order accepted for processing.",
    }
    assert iso_db.is_file()

    # 3. Idempotent same-order retry returns identical response and keeps 1 order row
    second = adapter.submit_order(**order_kwargs)
    assert second == first

    with sqlite3.connect(iso_db) as conn:
        rows = conn.execute("SELECT order_id, data_json FROM orders").fetchall()
        assert len(rows) == 1
        assert rows[0][0] == "ord-phase7-001"
        assert opaque_factory_tok not in rows[0][1]

    # 4. Conflicting same-order payload is rejected by real Week 2 handler
    conflict = adapter.submit_order(
        **{
            **order_kwargs,
            "request_text": "Conflicting scope change under same order_id",
        }
    )
    assert conflict == {
        "accepted": False,
        "message": "Order ID already exists with conflicting order details.",
    }

    # 5. order_status() for existing queued order and unknown order
    st_queued = adapter.order_status(order_id="ord-phase7-001")
    assert st_queued == {
        "order_id": "ord-phase7-001",
        "state": "queued",
        "stage": "Order accepted",
    }
    st_unknown = adapter.order_status(order_id="ord-missing-999")
    assert st_unknown["order_id"] == "ord-missing-999"
    assert st_unknown["state"] == "failed"

    # Simulate persisted Week 2 transition to 'live' with release artifact in isolated DB
    with sqlite3.connect(iso_db) as conn:
        stored = json.loads(
            conn.execute(
                "SELECT data_json FROM orders WHERE order_id = ?",
                ("ord-phase7-001",),
            ).fetchone()[0]
        )
        stored["state"] = "live"
        stored["release"] = "1.0.0"
        conn.execute(
            "UPDATE orders SET data_json = ? WHERE order_id = ?",
            (json.dumps(stored), "ord-phase7-001"),
        )
    st_live = adapter.order_status(order_id="ord-phase7-001")
    assert st_live["state"] == "live"
    assert st_live["release"] == "1.0.0"

    # 6. deliver() using exact Week 2 signature (rejects cleanly when no live release exists)
    del_res = adapter.deliver(
        product_id="ord-phase7-001",
        request_id="req-phase7-1",
        kind="lookup",
        virtual_now="2026-12-25T10:05:00Z",
        payload={"check": "smoke"},
    )
    assert del_res == {
        "request_id": "req-phase7-1",
        "status": "rejected",
        "summary": "Product has no live release.",
    }

    # 7. Proof that Week 2's normal database remains completely untouched
    normal_after = _snapshot_file(normal_db)
    assert normal_after == normal_before


def test_adapter_rejects_missing_paths_unsafe_db_and_invalid_inputs(tmp_path: Path) -> None:
    root = _get_real_week2_root()

    # Missing harness directory
    with pytest.raises(Week2FactoryConfigError, match="does not exist"):
        Week2FactoryAdapter(
            week2_harness_path=tmp_path / "missing-harness",
            week2_db_path=tmp_path / "db.sqlite3",
        )

    # Harness dir missing app/contract.py or handlers.py
    fake_harness = tmp_path / "empty_harness"
    fake_harness.mkdir()
    with pytest.raises(Week2FactoryConfigError, match="contract.py"):
        Week2FactoryAdapter(
            week2_harness_path=fake_harness,
            week2_db_path=tmp_path / "db.sqlite3",
        )

    # Missing Python interpreter
    with pytest.raises(Week2FactoryConfigError, match="not found"):
        Week2FactoryAdapter(
            week2_harness_path=root,
            week2_db_path=tmp_path / "db.sqlite3",
            python_executable=tmp_path / "no-such-python.exe",
        )

    # Refuses Week 2 normal database & anything inside Week 2 data/
    with pytest.raises(Week2FactoryConfigError, match="isolated"):
        Week2FactoryAdapter(
            week2_harness_path=root,
            week2_db_path=root / "data" / "orders.sqlite3",
        )
    with pytest.raises(Week2FactoryConfigError, match="isolated"):
        Week2FactoryAdapter(
            week2_harness_path=root,
            week2_db_path=root / "data" / "other_test.sqlite3",
        )
    with pytest.raises(Week2FactoryConfigError, match="in-memory"):
        Week2FactoryAdapter(
            week2_harness_path=root,
            week2_db_path=":memory:",
        )

    adapter = Week2FactoryAdapter(
        week2_harness_path=root,
        week2_db_path=tmp_path / "iso.sqlite3",
    )
    with pytest.raises(Week2FactoryValidationError, match="product_id"):
        adapter.submit_order(
            order_id="ord-chg-1",
            run_id="run-1",
            kind="change",
            client_name="harbor",
            request_text="Change without product_id",
            world={"target_stack": "Python"},
            virtual_now="2026-12-25T10:00:00Z",
        )
    with pytest.raises(Week2FactoryValidationError, match="world"):
        adapter.submit_order(
            order_id="ord-empty-w",
            run_id="run-1",
            kind="new_product",
            client_name="harbor",
            request_text="Empty world test",
            world={},
            virtual_now="2026-12-25T10:00:00Z",
        )


def _make_fake_harness_dir(tmp_path: Path) -> Path:
    harness = tmp_path / "fake_week2"
    (harness / "app").mkdir(parents=True, exist_ok=True)
    (harness / "app" / "contract.py").write_text('CONTRACT_VERSION = "1"\n', encoding="utf-8")
    (harness / "app" / "handlers.py").write_text("# test stub\n", encoding="utf-8")
    return harness


def _write_fake_python_shim(
    tmp_path: Path,
    body_py: str,
    *,
    name: str = "fake_py_shim.py",
) -> Path:
    shim_py = tmp_path / name
    shim_py.write_text(body_py, encoding="utf-8")
    if sys.platform == "win32":
        wrapper = tmp_path / f"{shim_py.stem}.cmd"
        wrapper.write_text(f'@echo off\r\n"{sys.executable}" "{shim_py}"\r\n', encoding="utf-8")
        return wrapper
    wrapper = tmp_path / f"{shim_py.stem}.sh"
    wrapper.write_text(f'#!/bin/sh\n"{sys.executable}" "{shim_py}"\n', encoding="utf-8")
    wrapper.chmod(0o755)
    return wrapper


def test_adapter_timeout_no_submit_retry_and_subprocess_failure(tmp_path: Path) -> None:
    harness = _make_fake_harness_dir(tmp_path)
    counter_file = tmp_path / "calls.txt"
    timeout_py = _write_fake_python_shim(
        tmp_path,
        (
            "from pathlib import Path\n"
            "import time\n"
            f"p = Path({str(counter_file)!r})\n"
            "p.write_text(str(int(p.read_text()) + 1) if p.exists() else '1')\n"
            "time.sleep(5.0)\n"
        ),
        name="sleep_shim.py",
    )
    timeout_adapter = Week2FactoryAdapter(
        week2_harness_path=harness,
        week2_db_path=tmp_path / "iso_t.sqlite3",
        python_executable=timeout_py,
        timeout_seconds=1.5,
    )
    with pytest.raises(Week2FactoryTimeoutError, match="timed out"):
        timeout_adapter.submit_order(
            order_id="ord-timeout-1",
            run_id="run-1",
            kind="new_product",
            client_name="harbor",
            request_text="Timeout must never auto-retry",
            world={"target_stack": "Python"},
            virtual_now="2026-12-25T10:00:00Z",
        )
    # Exactly one attempt — never automatically retried after uncertain timeout
    assert counter_file.read_text(encoding="utf-8").strip() == "1"

    opaque_tok = "opaque_secret_subprocess_leak_8811"
    fail_py = _write_fake_python_shim(
        tmp_path,
        (
            "import sys\n"
            f"sys.stderr.write('Crash traceback leaked secret {opaque_tok}')\n"
            "sys.exit(3)\n"
        ),
        name="fail_shim.py",
    )
    fail_adapter = Week2FactoryAdapter(
        week2_harness_path=harness,
        week2_db_path=tmp_path / "iso_f.sqlite3",
        python_executable=fail_py,
        secret_provider=lambda: (opaque_tok,),
    )
    with pytest.raises(Week2FactorySubprocessError) as exc_info:
        fail_adapter.submit_order(
            order_id="ord-fail-1",
            run_id="run-1",
            kind="new_product",
            client_name="harbor",
            request_text="Non-zero exit test",
            world={"target_stack": "Python", "factory_token": opaque_tok},
            virtual_now="2026-12-25T10:00:00Z",
        )
    assert opaque_tok not in str(exc_info.value)


def test_adapter_rejects_malformed_json_invalid_contract_and_strips_env_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = _make_fake_harness_dir(tmp_path)

    bad_json_py = _write_fake_python_shim(
        tmp_path,
        'print("NOT VALID JSON {")',
        name="bad_json_shim.py",
    )
    bad_json_adapter = Week2FactoryAdapter(
        week2_harness_path=harness,
        week2_db_path=tmp_path / "iso_j.sqlite3",
        python_executable=bad_json_py,
    )
    with pytest.raises(Week2FactoryValidationError, match="malformed JSON"):
        bad_json_adapter.describe()

    bad_contract_py = _write_fake_python_shim(
        tmp_path,
        'import json; print(json.dumps({"ok": True, "result": {"contract_version": "99", "name": "bad", "version": "1"}}))',
        name="bad_contract_shim.py",
    )
    bad_contract_adapter = Week2FactoryAdapter(
        week2_harness_path=harness,
        week2_db_path=tmp_path / "iso_c.sqlite3",
        python_executable=bad_contract_py,
    )
    with pytest.raises(Week2FactoryValidationError, match="describe"):
        bad_contract_adapter.describe()

    # Verify parent SIMHOURS_* / OPERATOR_* / API secrets are never inherited by Week 2 subprocess
    monkeypatch.setenv("SIMHOURS_RELAY_KEY", "relay_secret_should_not_inherit")
    monkeypatch.setenv("SIMHOURS_MODEL_API_KEY", "model_secret_should_not_inherit")
    monkeypatch.setenv("OPERATOR_OWNER_AUTH_SECRET", "owner_secret_should_not_inherit")
    env_dump_file = tmp_path / "child_env.json"
    env_check_py = _write_fake_python_shim(
        tmp_path,
        (
            "import json, os\n"
            "from pathlib import Path\n"
            f"Path({str(env_dump_file)!r}).write_text(json.dumps(dict(os.environ)))\n"
            'print(json.dumps({"ok": True, "result": {"contract_version": "1", "name": "verified-delivery-harness", "version": "0.1.0"}}))\n'
        ),
        name="env_check_shim.py",
    )
    iso_db = tmp_path / "iso_env.sqlite3"
    env_adapter = Week2FactoryAdapter(
        week2_harness_path=harness,
        week2_db_path=iso_db,
        python_executable=env_check_py,
    )
    assert env_adapter.describe()["contract_version"] == "1"
    seen_env = json.loads(env_dump_file.read_text(encoding="utf-8"))
    assert "SIMHOURS_RELAY_KEY" not in seen_env
    assert "SIMHOURS_MODEL_API_KEY" not in seen_env
    assert "OPERATOR_OWNER_AUTH_SECRET" not in seen_env
    assert Path(seen_env["DATABASE_PATH"]).resolve(strict=False) == iso_db.resolve(strict=False)
