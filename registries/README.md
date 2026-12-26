# Schemas & Registries Directory Layout

Strict JSON Schemas (`schemas/`) validate all owner, product, and agent configuration entries under `registries/`. Every fact shared across agents is loaded at runtime through `RegistryLoader` ([operator_agent/registries.py](file:///d:/TRP/Operator_Agent/operator_agent/registries.py)) and `BusinessConfigManager` ([operator_agent/approvals.py](file:///d:/TRP/Operator_Agent/operator_agent/approvals.py)) so business rules, capabilities, and pricing are never duplicated inside prompts.

## Authoritative Structure

```text
schemas/
├── owner.schema.json                    # Owner identity, goal, approval thresholds, numbered rules
├── product.schema.json                  # Product offer, pricing status, evidence-backed claims, limits, delivery channel
└── agent.schema.json                    # Unified schema for Lead and Specialist agents (context recipe, tools, policy tiers)

registries/
├── owner.yaml                           # Owner identity (owner-dev), goal target (4 / 28d), 11 explicit rules
├── products/
│   ├── verified-delivery-harness.yaml   # Product 1 (live, pricing pending_owner_confirmation in base YAML)
│   └── spec-readiness-audit.yaml        # Product 2 (draft registry-only swappable product; 0 agent code edits needed)
└── agents/
    ├── lead-agent.yaml                  # Goal planning, task dispatch, forecasts, owner escalations
    ├── research-agent.yaml              # Technical stack fit & authority verification (read-only on work/business)
    ├── outreach-agent.yaml              # Template-gated & opt-out-checked outbound outreach
    ├── conversation-agent.yaml          # Untrusted inbound reply handling, Q&A, opt-out capture, Tier-3 call booking
    └── pilot-delivery-agent.yaml        # Tier-3 approved Factory contract v1 pilot execution & status polling
```
