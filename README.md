# TRP2 Week 3: The Operator Agent

Persistent, multi-agent sales and pilot delivery system built to turn a developer's Week 2 delivery harness (`verified-delivery-harness`) into an autonomous, policy-governed business in test mode.

## Repository Structure

```text
Operator_Agent/
├── interim/                  # Preserved Sim Hours Interim World v3 & scenarios (Week 3 Interim)
├── operator_agent/           # Final Operator Agent Python package
│   ├── __init__.py
│   ├── config.py             # Environment loading & secret redaction
│   ├── logging_setup.py      # Structured JSON logging with redaction
│   └── tracing.py            # JSONL execution trace writer & reader
├── tests/                    # Automated unit, smoke, and evaluation tests
│   └── test_smoke.py
├── .env.example              # Safe environment variable template (copy to .env locally)
├── .gitignore                # Excludes secrets, .env, .venv, SQLite DBs, and private data
└── pyproject.toml            # Python 3.11+ package configuration
```

## Setup (Local Development)

1. Activate the project virtual environment:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. Copy `.env.example` to `.env` if configuring API keys or Sim Hours Relay credentials (never commit `.env`).
3. Run the smoke test suite:
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -q
   ```

## Week 2 Integration & Attribution

- Product 1 (`verified-delivery-harness`) remains an independent Week 2 repository referenced via `WEEK2_HARNESS_PATH` and will be connected later via its Factory contract v1 interface (`describe`, `submit_order`, `order_status`, `deliver`).
- Current phase: **Phase 1 — Project, Git, Logging, and JSONL Trace Foundation** (no agent loops or business logic yet).
