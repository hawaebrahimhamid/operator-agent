# TRP2 Week 3: The Operator Agent

Persistent, policy-governed multi-agent sales and pilot-delivery operator built around schema-validated registries, SQLite WAL persistence, deterministic Tier 1–4 policy enforcement, isolated Week 2 Factory v1 integration (`verified-delivery-harness`), a compressed 28-day offline market simulation, and an offline-by-default Sim Hours `operator@1.1.0` Relay/HTTP surface.

---

## Repository Structure

```text
Operator_Agent/
├── operator_agent/               # Runtime package (zero LangGraph; offline defaults)
│   ├── config.py                 # Env config, explicit opt-ins, secret redaction
│   ├── logging_setup.py          # JSON logging with automatic secret scrubbing
│   ├── tracing.py                # TraceEvent & JsonlTracer (prompt/completion tokens + cost)
│   ├── runtime_state.py          # RAM-only session tokens/secrets + hard daily budget tracker
│   ├── store.py                  # SQLite WAL sessions, inbox queue, idempotency, webhook auth
│   ├── memory.py                 # Three-scope memory (prospect, work, business), outbox, checkpoints
│   ├── registries.py             # Owner, Product, Agent YAML loaders & Draft-2020-12 schema checks
│   ├── owner_auth.py             # HMAC-SHA256 OwnerAuthenticator & nonce replay protection
│   ├── approvals.py              # Owner approvals, reusable templates, versioned business overlays
│   ├── policy.py                 # Deterministic 4-tier PolicyEngine + OutboxDispatcher pre/post guards
│   ├── agents_base.py            # ContextAssembler, budget enforcement, ToolDispatcher, BasicAgentRunner
│   ├── lead_agent.py             # Goal planning, task dispatch, forecasts, owner escalations
│   ├── research_agent.py         # Fit & authority research (writes prospect memory only)
│   ├── outreach_agent.py         # Approved-template outreach & cadence scheduling
│   ├── conversation_agent.py     # Untrusted inbound handling, opt-outs, Q&A, Tier-3 booking
│   ├── pilot_delivery.py         # Approved pilot delivery, restart reconciliation, kill-switch gate
│   ├── handoffs.py               # Lead-owned structured HandoffCoordinator
│   ├── week2_factory_adapter.py  # Isolated Factory contract v1 adapter for verified-delivery-harness
│   ├── model_client.py           # Fail-closed OpenRouter ModelClient (explicit dual opt-in; offline tests)
│   ├── world_mcp.py              # World MCP client with SQLite/RAM kill-switch checks
│   ├── contract_core.py          # Operator contract dispatcher (describe, start_session, deliver, status, stop)
│   ├── relay.py                  # RelayWorker polling, deadline enforcement, ack/reply protocol
│   ├── relay_runner.py           # Local Relay runner entrypoint
│   ├── server.py                 # FastAPI/ASGI app & Relay lifecycle wiring
│   └── market_sim/               # Deterministic 28-day offline simulator (31 synthetic teams, mail sandbox, owner script)
├── registries/                   # Single-source-of-truth owner, product, and agent YAML definitions
├── schemas/                      # JSON Schemas (owner.v1, product.v1, agent.v1)
├── docs/POLICY_AND_MEMORY_DESIGN.md
├── market/                       # Exported 28-day offline simulation artifacts
├── memory/                       # Exported SQLite WAL snapshots, checkpoints & lifecycle recovery proof
├── evals/                        # Structured evaluation cases (EVAL_CASES.md) & 26-file suite results
├── traces/                       # Redacted simulation traces, summary & context assembly samples
├── tests/                        # 26 automated offline test suites (301 tests)
├── interim/                      # Preserved Week 3 Interim World v3 & scenarios (unmodified)
├── OFFER.md / RULES.md / MEMORY.md / ARCHITECTURE.md / CONTEXT.md / AUTONOMY.md / FAILURES.md / RESULTS.md / CLAIMS.md / OWNER_DECISION_NOTE.md / BUSINESS_GOAL.md
├── .env.example
├── .gitignore
└── pyproject.toml
```

---

## Setup & Offline Verification

```powershell
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m pytest tests -q
```

- **Offline-by-default:** `enable_live_model=False`, `model_provider="offline"`, `enable_relay=False`, `enable_week2_factory=False`. Starting the server or running `pytest` makes zero external LLM, email, calendar, Factory, or Relay network calls.
- **Current platform & live status:** Verified offline (`301` pytest tests + deterministic 28-day synthetic market simulation). Sim Hours `my_operator_agents` (`operator@1.1.0`, Relay) passes `Check health` and `9/10` on `Check contract` (`output_schema/status` fails because Sim Hours' expected schema is unavailable); `market-week-practice` (`0` runs) and `market-week-final` (`0` runs) have not been executed. See [RESULTS.md](file:///d:/TRP/Operator_Agent/RESULTS.md) and [CLAIMS.md](file:///d:/TRP/Operator_Agent/CLAIMS.md).
