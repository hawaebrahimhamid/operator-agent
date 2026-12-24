"""Operator Agent package initialization."""

from operator_agent.config import OperatorConfig, load_config, redact_secrets
from operator_agent.logging_setup import configure_logging
from operator_agent.tracing import JsonlTracer, TraceEvent

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "JsonlTracer",
    "OperatorConfig",
    "TraceEvent",
    "configure_logging",
    "load_config",
    "redact_secrets",
]
