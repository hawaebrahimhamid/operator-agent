# Schemas & Registries Directory Layout

Phase 1 defines strict JSON Schemas (`schemas/`) for all business, product, and agent configuration. Validated YAML/JSON registry entries (`registries/`) will be authored in Phase 2 after owner review of the schemas and Product 2 pricing/terms.

## Planned Structure

```text
schemas/
├── owner.schema.json       # Owner identity, goal, approval thresholds, numbered rules
├── product.schema.json     # Product offer, approved pricing, evidence-backed claims, limits, delivery channel
└── agent.schema.json       # Unified schema for Lead and Specialist agents (context recipe, tools, policy tiers)

registries/                 # Planned for Phase 2 (after owner approval of Phase 1 design)
├── owner.yaml              # Single source of truth for owner-dev rules & goal
├── products/
│   ├── verified-delivery-harness.yaml   # Product 1 (Week 2 delivery harness)
│   └── spec-readiness-audit.yaml        # Product 2 (registry-only addition)
└── agents/
    ├── lead-agent.yaml
    ├── research-agent.yaml
    ├── outreach-agent.yaml
    ├── conversation-agent.yaml
    └── pilot-delivery-agent.yaml
```
