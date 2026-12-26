"""Offline MockTransport tests for OpenRouterModelClient and offline-by-default config."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from operator_agent.agents_base import (
    AgentDailyBudgetLedger,
    AgentModelResponse,
    AgentOutputValidationError,
    AgentToolCall,
    BasicAgentRunner,
    CallableModelClient,
    ContextAssembler,
    ModelClient,
    ToolDispatcher,
)
from operator_agent.approvals import ApprovalManager, BusinessConfigManager
from operator_agent.config import OperatorConfig, load_config, redact_secrets
from operator_agent.conversation_agent import ConversationAgentRunner
from operator_agent.lead_agent import LeadAgentRunner
from operator_agent.logging_setup import configure_logging
from operator_agent.memory import OperatorMemoryStore
from operator_agent.model_client import (
    MODEL_API_KEY_ENV,
    ModelClientConfigError,
    ModelProviderError,
    OpenRouterModelClient,
    build_model_client,
)
from operator_agent.outreach_agent import OutreachAgentRunner
from operator_agent.owner_auth import OwnerAuthenticator
from operator_agent.pilot_delivery import PilotDeliveryAgentRunner
from operator_agent.policy import PolicyEngine
from operator_agent.registries import RegistryLoader
from operator_agent.research_agent import ResearchAgentRunner
from operator_agent.runtime_state import BudgetExceededError, DailyBudgetTracker, RuntimeStateRegistry
from operator_agent.store import OperatorStore
from operator_agent.tracing import JsonlTracer

TEST_OWNER_SECRET = "owner-signing-secret-model-client-tests-01"
TEST_MOCK_API_KEY = "opaque-mock-openrouter-key-for-offline-tests-9876"


def _make_openrouter_response(
    *,
    summary: str = "Evaluated product specs.",
    tool_calls: list[dict[str, Any]] | None = None,
    structured_output: dict[str, Any] | None = None,
    prompt_tokens: int = 120,
    completion_tokens: int = 45,
    cost: Any = 0.015,
    omit_cost: bool = False,
    omit_usage: bool = False,
) -> dict[str, Any]:
    content_obj: dict[str, Any] = {
        "summary": summary,
        "tool_calls": tool_calls or [],
        "structured_output": structured_output or {},
    }
    payload: dict[str, Any] = {
        "id": "gen-mock-001",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": json.dumps(content_obj),
                },
                "finish_reason": "stop",
            }
        ],
    }
    if not omit_usage:
        usage: dict[str, Any] = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": (
                (prompt_tokens if isinstance(prompt_tokens, int) else 0)
                + (completion_tokens if isinstance(completion_tokens, int) else 0)
            ),
        }
        if not omit_cost:
            usage["cost"] = cost
        payload["usage"] = usage
    return payload


async def _noop_sleep(_delay: float) -> None:
    return None


@pytest.mark.anyio
async def test_valid_response_request_shape_and_token_cost_extraction() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["url"] = str(request.url)
        captured["authorization"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json=_make_openrouter_response(
                summary="Call read_product_registry for product verification.",
                tool_calls=[
                    {
                        "tool_name": "read_product_registry",
                        "arguments": {"product_id": "verified-delivery-harness"},
                    }
                ],
                structured_output={"product_id": "verified-delivery-harness", "quotable": False},
                prompt_tokens=321,
                completion_tokens=87,
                cost=0.024,
            ),
        )

    client = OpenRouterModelClient(
        api_key=TEST_MOCK_API_KEY,
        base_url="https://openrouter.example.invalid/api/v1/",
        timeout_s=15.0,
        max_retries=2,
        transport=httpx.MockTransport(handler),
        sleep_fn=_noop_sleep,
    )
    assert isinstance(client, ModelClient)

    result = await client.generate(
        system_prompt="You are Research Agent.",
        context_payload={"session_id": "sess-1", "product_id": "verified-delivery-harness"},
        max_tokens=2048,
        model_id="openai/gpt-4o-mini",
    )

    assert captured["method"] == "POST"
    assert captured["url"] == "https://openrouter.example.invalid/api/v1/chat/completions"
    assert captured["authorization"] == f"Bearer {TEST_MOCK_API_KEY}"
    assert captured["body"]["model"] == "openai/gpt-4o-mini"
    assert captured["body"]["max_tokens"] == 2048
    assert captured["body"]["response_format"] == {"type": "json_object"}
    assert "You are Research Agent." in captured["body"]["messages"][0]["content"]
    assert '"product_id": "verified-delivery-harness"' in captured["body"]["messages"][1]["content"]

    assert isinstance(result, AgentModelResponse)
    assert result.summary == "Call read_product_registry for product verification."
    assert result.tool_calls == (
        AgentToolCall(
            tool_name="read_product_registry",
            arguments={"product_id": "verified-delivery-harness"},
        ),
    )
    assert result.structured_output == {"product_id": "verified-delivery-harness", "quotable": False}
    assert result.prompt_tokens == 321
    assert result.completion_tokens == 87
    assert result.actual_cost_usd == pytest.approx(0.024)


@pytest.mark.parametrize(
    "bad_key",
    [
        "",
        "   \t\n ",
        "replace-with-model-api-key",
        "REPLACE-WITH-MODEL-API-KEY",
        "your-api-key",
        "placeholder",
        "changeme",
        "sk-placeholder-123456",
        "short",
        "has space inside-123456",
        "bad\nnewline-123456",
    ],
)
def test_missing_blank_and_placeholder_api_keys_fail_closed(bad_key: str) -> None:
    with pytest.raises(ModelClientConfigError):
        OpenRouterModelClient(api_key=bad_key)


def test_from_env_missing_api_key_fails_closed(tmp_path: Path) -> None:
    cfg = OperatorConfig(
        env="test",
        log_level="INFO",
        data_dir=tmp_path / "data",
        log_dir=tmp_path / "logs",
        trace_dir=tmp_path / "traces",
        model_base_url="https://openrouter.example.invalid/api/v1",
        model_id="openai/gpt-4o-mini",
        daily_budget_usd=5.0,
        week2_harness_path=tmp_path / "week2",
        relay_url="https://relay.example.invalid",
        model_provider="openrouter",
        enable_live_model=True,
    )
    with pytest.raises(ModelClientConfigError, match=MODEL_API_KEY_ENV):
        OpenRouterModelClient.from_env(config=cfg, env={})


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "   ",
        "ftp://openrouter.example.invalid/v1",
        "/relative/path",
        "https://",
        "https://user:secret@openrouter.example.invalid/api/v1",
        "https://openrouter.example.invalid/api/v1?key=leak",
        "https://openrouter.example.invalid/api/v1#frag",
        "https://openrouter.example.invalid/api/v1 bad",
    ],
)
def test_invalid_base_url_rejected(bad_url: str) -> None:
    with pytest.raises(ModelClientConfigError):
        OpenRouterModelClient(api_key=TEST_MOCK_API_KEY, base_url=bad_url)


@pytest.mark.anyio
@pytest.mark.parametrize("status_code", [400, 401, 402])
async def test_http_400_401_402_fail_without_retry(status_code: int) -> None:
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(
            status_code,
            json={"error": {"message": f"Denied with {TEST_MOCK_API_KEY}"}},
        )

    client = OpenRouterModelClient(
        api_key=TEST_MOCK_API_KEY,
        base_url="https://openrouter.example.invalid/api/v1",
        max_retries=3,
        transport=httpx.MockTransport(handler),
        sleep_fn=_noop_sleep,
    )

    with pytest.raises(ModelProviderError) as exc_info:
        await client.generate(
            system_prompt="Prompt",
            context_payload={"k": "v"},
            max_tokens=256,
            model_id="openai/gpt-4o-mini",
        )

    assert attempts == 1
    assert str(status_code) in str(exc_info.value)
    assert TEST_MOCK_API_KEY not in str(exc_info.value)


@pytest.mark.anyio
@pytest.mark.parametrize("transient_status", [429, 503])
async def test_bounded_retry_succeeds_for_429_and_503(transient_status: int) -> None:
    attempts = 0
    delays: list[float] = []

    async def record_sleep(delay: float) -> None:
        delays.append(delay)

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            headers = {"Retry-After": "0.1"} if transient_status == 429 else {}
            return httpx.Response(transient_status, headers=headers, json={"error": "temporary"})
        return httpx.Response(200, json=_make_openrouter_response(cost=0.005))

    client = OpenRouterModelClient(
        api_key=TEST_MOCK_API_KEY,
        base_url="https://openrouter.example.invalid/api/v1",
        max_retries=2,
        retry_backoff_s=0.05,
        transport=httpx.MockTransport(handler),
        sleep_fn=record_sleep,
    )
    res = await client.generate(
        system_prompt="Prompt",
        context_payload={"k": "v"},
        max_tokens=256,
        model_id="openai/gpt-4o-mini",
    )

    assert attempts == 3
    assert len(delays) == 2
    assert res.actual_cost_usd == pytest.approx(0.005)


@pytest.mark.anyio
async def test_bounded_retry_for_connection_error_and_exhaustion() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ConnectError(f"dial failed with {TEST_MOCK_API_KEY}", request=request)

    client = OpenRouterModelClient(
        api_key=TEST_MOCK_API_KEY,
        base_url="https://openrouter.example.invalid/api/v1",
        max_retries=2,
        retry_backoff_s=0.01,
        transport=httpx.MockTransport(handler),
        sleep_fn=_noop_sleep,
    )

    with pytest.raises(ModelProviderError, match="ConnectError") as exc_info:
        await client.generate(
            system_prompt="Prompt",
            context_payload={"k": "v"},
            max_tokens=256,
            model_id="openai/gpt-4o-mini",
        )

    assert attempts == 3
    assert TEST_MOCK_API_KEY not in str(exc_info.value)


@pytest.mark.anyio
async def test_read_timeout_is_never_retried() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ReadTimeout("timed out after server received request", request=request)

    client = OpenRouterModelClient(
        api_key=TEST_MOCK_API_KEY,
        base_url="https://openrouter.example.invalid/api/v1",
        max_retries=3,
        transport=httpx.MockTransport(handler),
        sleep_fn=_noop_sleep,
    )

    with pytest.raises(ModelProviderError, match="read timeout"):
        await client.generate(
            system_prompt="Prompt",
            context_payload={"k": "v"},
            max_tokens=256,
            model_id="openai/gpt-4o-mini",
        )

    assert attempts == 1


@pytest.mark.anyio
async def test_invalid_json_and_invalid_schema_rejected_without_retry() -> None:
    bad_bodies: list[httpx.Response] = [
        httpx.Response(200, content=b"{not-json"),
        httpx.Response(200, json={"choices": []}),
        httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "not-json"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.001},
            },
        ),
        httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "summary": "bad extra field",
                                    "tool_calls": [],
                                    "unexpected_key": True,
                                }
                            ),
                        }
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.001},
            },
        ),
        httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "summary": "spoofed cost field",
                                    "tool_calls": [],
                                    "actual_cost_usd": 0.0,
                                }
                            ),
                        }
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.02},
            },
        ),
    ]
    attempts = 0
    current_idx = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return bad_bodies[current_idx]

    client = OpenRouterModelClient(
        api_key=TEST_MOCK_API_KEY,
        base_url="https://openrouter.example.invalid/api/v1",
        max_retries=2,
        transport=httpx.MockTransport(handler),
        sleep_fn=_noop_sleep,
    )

    for idx in range(len(bad_bodies)):
        current_idx = idx
        attempts = 0
        expected_exc = ModelProviderError if idx == 0 else AgentOutputValidationError
        with pytest.raises(expected_exc):
            await client.generate(
                system_prompt="Prompt",
                context_payload={"k": "v"},
                max_tokens=256,
                model_id="openai/gpt-4o-mini",
            )
        assert attempts == 1


@pytest.mark.anyio
@pytest.mark.parametrize(
    "payload",
    [
        _make_openrouter_response(omit_usage=True),
        _make_openrouter_response(omit_cost=True),
        _make_openrouter_response(cost=None),
        _make_openrouter_response(cost=-0.01),
        _make_openrouter_response(cost="0.01"),
        _make_openrouter_response(cost=True),
        _make_openrouter_response(prompt_tokens=-1),
        _make_openrouter_response(completion_tokens=False),
    ],
)
async def test_missing_or_invalid_cost_and_tokens_rejected(payload: dict[str, Any]) -> None:
    client = OpenRouterModelClient(
        api_key=TEST_MOCK_API_KEY,
        base_url="https://openrouter.example.invalid/api/v1",
        max_retries=2,
        transport=httpx.MockTransport(lambda _req: httpx.Response(200, json=payload)),
        sleep_fn=_noop_sleep,
    )

    with pytest.raises(ModelProviderError):
        await client.generate(
            system_prompt="Prompt",
            context_payload={"k": "v"},
            max_tokens=256,
            model_id="openai/gpt-4o-mini",
        )


@pytest.mark.anyio
async def test_api_key_redacted_from_repr_exceptions_logs_and_traces(tmp_path: Path) -> None:
    opaque_secret = "opaque-provider-secret-do-not-leak-7744"

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            500,
            json={"error": f"upstream crash bearing {opaque_secret}"},
        )

    client = OpenRouterModelClient(
        api_key=opaque_secret,
        base_url="https://openrouter.example.invalid/api/v1",
        max_retries=0,
        transport=httpx.MockTransport(handler),
        sleep_fn=_noop_sleep,
    )

    assert opaque_secret not in repr(client)
    assert opaque_secret not in str(client)

    log_path = tmp_path / "logs" / "model_client.jsonl"
    trace_path = tmp_path / "traces" / "model_client.jsonl"
    scrubber = client.make_scrubber()
    logger = configure_logging(
        level="INFO",
        log_file=log_path,
        logger_name="operator_agent.test_model_client",
        text_scrubber=scrubber,
    )
    tracer = JsonlTracer(trace_path, text_scrubber=scrubber)
    try:
        with pytest.raises(ModelProviderError) as exc_info:
            await client.generate(
                system_prompt="Prompt",
                context_payload={"k": "v"},
                max_tokens=256,
                model_id="openai/gpt-4o-mini",
            )
        err_msg = str(exc_info.value)
        assert opaque_secret not in err_msg

        logger.error(
            f"Simulated leakage attempt: {opaque_secret}",
            extra={"structured": {"detail": f"Authorization: Bearer {opaque_secret}"}},
        )
        tracer.record(
            run_id="run-scrub-1",
            trigger="test",
            agent="research-agent",
            context_summary=f"leaked={opaque_secret}",
            action="model.error",
            reason=err_msg,
        )
    finally:
        for h in list(logger.handlers):
            logger.removeHandler(h)
            h.close()

    assert opaque_secret not in log_path.read_text(encoding="utf-8")
    assert opaque_secret not in trace_path.read_text(encoding="utf-8")


@pytest.mark.anyio
async def test_offline_by_default_makes_no_network_calls_or_key_requirement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for key in (
        "OPERATOR_ENV",
        "OPERATOR_MODEL_PROVIDER",
        "OPERATOR_ENABLE_LIVE_MODEL",
        MODEL_API_KEY_ENV,
    ):
        monkeypatch.delenv(key, raising=False)

    cfg = load_config(project_root=tmp_path, env_file=tmp_path / "nonexistent.env")
    assert cfg.model_provider == "offline"
    assert cfg.enable_live_model is False

    with pytest.raises(ModelClientConfigError, match="Offline model mode"):
        build_model_client(cfg, env={})

    offline = CallableModelClient(
        lambda *_args: AgentModelResponse(summary="offline ok", actual_cost_usd=0.0)
    )
    selected = build_model_client(cfg, offline_client=offline, env={})
    assert selected is offline
    out = await selected.generate(
        system_prompt="Prompt",
        context_payload={"k": "v"},
        max_tokens=128,
        model_id="offline/test",
    )
    assert out.summary == "offline ok"

    # Partial opt-in fails closed rather than silently enabling live calls or offline fallback.
    partial_cfg = OperatorConfig(
        env="test",
        log_level="INFO",
        data_dir=tmp_path / "data",
        log_dir=tmp_path / "logs",
        trace_dir=tmp_path / "traces",
        model_base_url="https://openrouter.example.invalid/api/v1",
        model_id="openai/gpt-4o-mini",
        daily_budget_usd=5.0,
        week2_harness_path=tmp_path / "week2",
        relay_url="https://relay.example.invalid",
        model_provider="openrouter",
        enable_live_model=False,
    )
    with pytest.raises(ModelClientConfigError, match="requires BOTH"):
        build_model_client(partial_cfg, offline_client=offline, env={MODEL_API_KEY_ENV: TEST_MOCK_API_KEY})


def _build_runner_with_mock_transport(
    tmp_path: Path,
    handler: Any,
    *,
    daily_limit_usd: str = "5.00",
    max_retries: int = 1,
) -> dict[str, Any]:
    db_path = tmp_path / "runner_mock.sqlite3"
    trace_path = tmp_path / "traces" / "runner_mock.jsonl"
    week2_dir = tmp_path / "week2_harness"
    week2_dir.mkdir(parents=True, exist_ok=True)
    cfg = OperatorConfig(
        env="test",
        log_level="INFO",
        data_dir=tmp_path / "data",
        log_dir=tmp_path / "logs",
        trace_dir=tmp_path / "traces",
        model_base_url="https://openrouter.example.invalid/api/v1",
        model_id="openai/gpt-4o-mini",
        daily_budget_usd=float(daily_limit_usd),
        week2_harness_path=week2_dir,
        relay_url="https://relay.example.invalid",
        model_provider="openrouter",
        enable_live_model=True,
        model_timeout_s=10.0,
        model_max_retries=max_retries,
    )
    op_store = OperatorStore(db_path)
    op_store.create_session_idempotent(
        "sess-mock-1",
        idempotency_key="start-mock-1",
        request_payload={"session_id": "sess-mock-1"},
    )
    runtime_reg = RuntimeStateRegistry()
    auth = OwnerAuthenticator(
        owner_signing_secret=TEST_OWNER_SECRET,
        now_epoch_fn=lambda: datetime(2026, 12, 25, 12, 0, 0, tzinfo=timezone.utc).timestamp(),
    )
    mem = OperatorMemoryStore(
        db_path,
        secret_provider=runtime_reg.all_secret_values,
        text_scrubber=auth.make_scrubber(),
    )
    loader = RegistryLoader(config=cfg)
    biz = BusinessConfigManager(memory_store=mem, registry_loader=loader, authenticator=auth)
    approvals = ApprovalManager(memory_store=mem, business_config=biz, authenticator=auth)
    policy = PolicyEngine(
        business_config=biz,
        memory_store=mem,
        approval_manager=approvals,
        operator_store=op_store,
        runtime_registry=runtime_reg,
    )
    client = build_model_client(
        cfg,
        env={MODEL_API_KEY_ENV: TEST_MOCK_API_KEY},
        transport=httpx.MockTransport(handler),
        sleep_fn=_noop_sleep,
    )
    scrubber = client.make_scrubber() if isinstance(client, OpenRouterModelClient) else auth.make_scrubber()
    tracer = JsonlTracer(trace_path, secret_provider=runtime_reg.all_secret_values, text_scrubber=scrubber)
    budget = DailyBudgetTracker(daily_limit_usd=Decimal(daily_limit_usd))
    assembler = ContextAssembler(
        business_config=biz,
        registry_loader=loader,
        memory_store=mem,
        config=cfg,
        runtime_registry=runtime_reg,
        text_scrubber=scrubber,
    )
    dispatcher = ToolDispatcher(business_config=biz, policy_engine=policy)
    runner = BasicAgentRunner(
        context_assembler=assembler,
        tool_dispatcher=dispatcher,
        model_client=client,
        budget_tracker=budget,
        tracer=tracer,
        runtime_registry=runtime_reg,
        text_scrubber=scrubber,
        sim_day_fn=lambda: "2026-12-25",
    )
    return {
        "runner": runner,
        "budget": budget,
        "tracer": tracer,
        "client": client,
        "assembler": assembler,
        "dispatcher": dispatcher,
        "op_store": op_store,
        "runtime_reg": runtime_reg,
        "scrubber": scrubber,
    }


@pytest.mark.anyio
async def test_basic_agent_runner_injection_and_budget_commit_release(tmp_path: Path) -> None:
    # 1. Success path commits exact OpenRouter usage.cost and executes permitted tool
    h_ok = _build_runner_with_mock_transport(
        tmp_path / "ok",
        lambda _req: httpx.Response(
            200,
            json=_make_openrouter_response(
                summary="Read verified product facts.",
                tool_calls=[
                    {
                        "tool_name": "read_product_registry",
                        "arguments": {"product_id": "verified-delivery-harness"},
                    }
                ],
                structured_output={"checked": True},
                prompt_tokens=200,
                completion_tokens=60,
                cost=0.035,
            ),
        ),
    )
    out = await h_ok["runner"].run_step(
        session_id="sess-mock-1",
        agent_id="research-agent",
        product_id="verified-delivery-harness",
        estimated_cost_usd=0.10,
        run_id="run-mock-ok",
    )
    assert out.model_id == "openai/gpt-4o-mini"
    assert out.cost_usd == pytest.approx(0.035)
    assert out.tool_results[0].tool_name == "read_product_registry"
    assert h_ok["budget"].spent_for_day("2026-12-25") == Decimal("0.035")
    assert h_ok["runner"].agent_budget_ledger.committed_for_day("research-agent", "2026-12-25") == Decimal("0.035")
    traces = h_ok["tracer"].read_all()
    assert len(traces) == 1
    assert traces[0]["cost_usd"] == pytest.approx(0.035)
    assert traces[0]["metadata"]["prompt_tokens"] == 200
    assert traces[0]["metadata"]["completion_tokens"] == 60

    # 2. Failure path (ReadTimeout / missing cost / 401) releases both global and agent reservations
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timeout during completion", request=request)

    h_fail = _build_runner_with_mock_transport(tmp_path / "fail", timeout_handler, daily_limit_usd="5.00")
    with pytest.raises(ModelProviderError):
        await h_fail["runner"].run_step(
            session_id="sess-mock-1",
            agent_id="research-agent",
            product_id="verified-delivery-harness",
            estimated_cost_usd=0.50,
            run_id="run-mock-fail",
        )
    assert h_fail["budget"].spent_for_day("2026-12-25") == Decimal("0")
    assert h_fail["runner"].agent_budget_ledger.used_or_reserved("research-agent", "2026-12-25") == Decimal("0")
    h_fail["budget"].reserve("verify-full-limit-free", "2026-12-25", Decimal("5.00"))
    h_fail["budget"].release("verify-full-limit-free")

    # 3. Oversized actual cost (> research-agent daily cap 0.75) raises BudgetExceededError and releases
    h_cap = _build_runner_with_mock_transport(
        tmp_path / "cap",
        lambda _req: httpx.Response(200, json=_make_openrouter_response(cost=0.80)),
    )
    with pytest.raises(BudgetExceededError, match="daily_budget_usd"):
        await h_cap["runner"].run_step(
            session_id="sess-mock-1",
            agent_id="research-agent",
            product_id="verified-delivery-harness",
            estimated_cost_usd=0.10,
            run_id="run-mock-cap",
        )
    assert h_cap["budget"].spent_for_day("2026-12-25") == Decimal("0")
    assert h_cap["runner"].agent_budget_ledger.used_or_reserved("research-agent", "2026-12-25") == Decimal("0")


@pytest.mark.anyio
async def test_all_six_runners_record_prompt_and_completion_tokens_in_traces(tmp_path: Path) -> None:
    expected_tokens_by_call = [
        (111, 21, 0.011),  # BasicAgentRunner
        (222, 32, 0.012),  # LeadAgentRunner
        (333, 43, 0.013),  # ResearchAgentRunner
        (444, 54, 0.014),  # OutreachAgentRunner
        (555, 65, 0.015),  # ConversationAgentRunner
        (666, 76, 0.016),  # PilotDeliveryAgentRunner
    ]
    call_idx = {"n": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        idx = call_idx["n"]
        call_idx["n"] += 1
        p_tok, c_tok, cost = expected_tokens_by_call[idx]
        return httpx.Response(
            200,
            json=_make_openrouter_response(
                summary=f"Completed trace token step {idx}.",
                tool_calls=[],
                structured_output={"done": True},
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                cost=cost,
            ),
        )

    h = _build_runner_with_mock_transport(tmp_path, handler)
    agent_ledger = AgentDailyBudgetLedger()
    common_kwargs: dict[str, Any] = {
        "context_assembler": h["assembler"],
        "tool_dispatcher": h["dispatcher"],
        "model_client": h["client"],
        "budget_tracker": h["budget"],
        "agent_budget_ledger": agent_ledger,
        "tracer": h["tracer"],
        "runtime_registry": h["runtime_reg"],
        "text_scrubber": h["scrubber"],
        "sim_day_fn": lambda: "2026-12-25",
    }

    await h["runner"].run_step(
        session_id="sess-mock-1",
        agent_id="research-agent",
        product_id="verified-delivery-harness",
        run_id="run-trace-basic",
    )
    await LeadAgentRunner(**common_kwargs).run_session(
        session_id="sess-mock-1",
        allow_draft=True,
        run_id="run-trace-lead",
    )
    await ResearchAgentRunner(operator_store=h["op_store"], **common_kwargs).run_task(
        session_id="sess-mock-1",
        product_id="verified-delivery-harness",
        prospect_id="p-trace-1",
        auto_handoff=False,
        run_id="run-trace-research",
    )
    await OutreachAgentRunner(operator_store=h["op_store"], **common_kwargs).run_task(
        session_id="sess-mock-1",
        product_id="verified-delivery-harness",
        prospect_id="p-trace-1",
        auto_handoff=False,
        run_id="run-trace-outreach",
    )
    await ConversationAgentRunner(operator_store=h["op_store"], **common_kwargs).run_task(
        session_id="sess-mock-1",
        product_id="verified-delivery-harness",
        prospect_id="p-trace-1",
        auto_handoff=False,
        run_id="run-trace-conversation",
    )
    await PilotDeliveryAgentRunner(operator_store=h["op_store"], **common_kwargs).run_task(
        session_id="sess-mock-1",
        product_id="verified-delivery-harness",
        prospect_id="p-trace-1",
        auto_handoff=False,
        run_id="run-trace-pilot",
    )

    traces = h["tracer"].read_all()
    assert len(traces) == 6
    expected_run_ids = [
        "run-trace-basic",
        "run-trace-lead",
        "run-trace-research",
        "run-trace-outreach",
        "run-trace-conversation",
        "run-trace-pilot",
    ]
    for trace, expected_run_id, (exp_prompt, exp_completion, exp_cost) in zip(
        traces, expected_run_ids, expected_tokens_by_call
    ):
        assert trace["run_id"] == expected_run_id
        assert trace["model"] == "openai/gpt-4o-mini"
        assert trace["cost_usd"] == pytest.approx(exp_cost)
        assert trace["metadata"]["prompt_tokens"] == exp_prompt
        assert trace["metadata"]["completion_tokens"] == exp_completion

    # Ensure token-count exemptions never allow strings or actual token secrets through
    assert redact_secrets(
        {
            "prompt_tokens": "leaked-string-secret",
            "completion_tokens": True,
            "access_token": 999,
            "total_tokens": 120,
        }
    ) == {
        "prompt_tokens": "[REDACTED]",
        "completion_tokens": "[REDACTED]",
        "access_token": "[REDACTED]",
        "total_tokens": 120,
    }
