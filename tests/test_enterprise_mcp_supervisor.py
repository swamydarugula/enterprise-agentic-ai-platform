import sys
import asyncio

from pathlib import Path
from uuid import uuid4
from unittest.mock import AsyncMock

import pytest

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver


PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT / "src"))


import enterprise_mcp_supervisor as supervisor
import agent_workflow
import intelligent_supervisor

from idempotency_registry import IdempotencyRegistry


SAMPLE_PDF = PROJECT_ROOT / "data" / "sample_invoice.pdf"


# Mock successful autonomous MCP response
def make_mcp_result():

    return {
        "status": "COMPLETED",
        "final_answer": (
            "Invoice INV-1001 exists for USD 270. "
            "A hypothetical USD 15000 invoice "
            "requires finance director approval."
        ),
        "model_calls": 3,
        "total_tool_calls": 2,
        "total_tokens": 1954,
        "tool_history": [
            {
                "tool_name": "lookup_invoice",
                "execution_status": "SUCCESS",
                "result": {
                    "status": "FOUND",
                    "invoice": {
                        "invoice_number": "INV-1001",
                        "total_amount": "270",
                        "currency": "USD"
                    },
                    "payment_authorized": False
                }
            },
            {
                "tool_name": (
                    "check_approval_requirements"
                ),
                "execution_status": "SUCCESS",
                "result": {
                    "status": "ROUTE_DETERMINED",
                    "approval_route": (
                        "FINANCE_DIRECTOR_APPROVAL"
                    ),
                    "payment_authorized": False
                }
            }
        ],
        "payment_authorized": False
    }


# Mock autonomous MCP specialist
class MockMCPAgent:

    async def run(self, query):

        return make_mcp_result()

    async def close(self):

        pass


# Mock RAG engine
class MockRAGEngine:

    def generate_answer(self, question):

        return (
            "Standard invoice payment terms are "
            "30 calendar days. "
            "Source: invoice_policy.txt | Chunk: 5."
        )


# Mock intelligent invoice routing
def mock_llm_decision(state, allowed_actions):

    return {
        "next_action": "compliance",
        "reason": "Simulated compliance delegation."
    }


# Replace live AI services and isolate databases
@pytest.fixture(autouse=True)
def isolated_environment(
    monkeypatch,
    tmp_path
):

    monkeypatch.setattr(
        supervisor,
        "EnterpriseMCPAgent",
        MockMCPAgent
    )

    monkeypatch.setattr(
        supervisor,
        "RAGEngine",
        MockRAGEngine
    )

    monkeypatch.setattr(
        agent_workflow,
        "RAGEngine",
        MockRAGEngine
    )

    monkeypatch.setattr(
        intelligent_supervisor,
        "select_action_with_llm",
        mock_llm_decision
    )

    monkeypatch.setattr(
        supervisor,
        "CHECKPOINT_DATABASE",
        tmp_path / "parent_checkpoints.db"
    )

    monkeypatch.setattr(
        supervisor,
        "INVOICE_CHECKPOINT_DATABASE",
        tmp_path / "child_checkpoints.db"
    )

    monkeypatch.setattr(
        supervisor,
        "REGISTRY_DATABASE",
        tmp_path / "invoice_registry.db"
    )


# Generate isolated workflow configuration
def make_config():

    return {
        "configurable": {
            "thread_id": str(uuid4())
        },
        "recursion_limit": 30
    }


# Generate valid reviewer input
def make_review(decision="INVESTIGATE"):

    return {
        "reviewer": "Test Reviewer",
        "decision": decision,
        "comments": (
            "Automated enterprise supervisor test."
        )
    }


# Start a workflow using temporary checkpoints
async def start_request(
    app,
    config,
    request_type="AUTO",
    query="Find invoice INV-1001.",
    pdf_path=""
):

    return await supervisor.start_enterprise_request(
        app,
        config,
        request_type,
        query,
        pdf_path
    )


# Test 1: Valid request normalization
def test_valid_request():

    result = supervisor.validate_request(
        " auto ",
        " Find invoice INV-1001. "
    )

    assert result["request_type"] == "AUTO"

    assert result["user_query"] == (
        "Find invoice INV-1001."
    )


# Test 2: Invalid request type and query
def test_invalid_request():

    with pytest.raises(
        ValueError,
        match="Unsupported enterprise request type"
    ):

        supervisor.validate_request(
            "INVALID",
            "Test query"
        )

    with pytest.raises(
        ValueError,
        match="user query is required"
    ):

        supervisor.validate_request(
            "AUTO",
            "   "
        )

    with pytest.raises(
        ValueError,
        match="exceeds the permitted length"
    ):

        supervisor.validate_request(
            "AUTO",
            "X" * 2001
        )


# Test 3: Invoice path validation
def test_invoice_path_validation(tmp_path):

    with pytest.raises(
        ValueError,
        match="PDF path is required"
    ):

        supervisor.validate_request(
            "INVOICE"
        )

    with pytest.raises(
        FileNotFoundError,
        match="Invoice PDF was not found"
    ):

        supervisor.validate_request(
            "INVOICE",
            pdf_path=str(
                tmp_path / "missing.pdf"
            )
        )

    valid_request = (
        supervisor.validate_request(
            "INVOICE",
            pdf_path=str(SAMPLE_PDF)
        )
    )

    assert valid_request["request_type"] == (
        "INVOICE"
    )


# Test 4: Automatic MCP routing
def test_automatic_mcp_routing():

    agent, reason = (
        supervisor.classify_request(
            {
                "request_type": "AUTO",
                "user_query": (
                    "Find invoice INV-1001 "
                    "in the database."
                )
            }
        )
    )

    assert agent == "mcp_agent"

    assert reason


# Test 5: Automatic policy routing
def test_automatic_policy_routing():

    agent, reason = (
        supervisor.classify_request(
            {
                "request_type": "AUTO",
                "user_query": (
                    "What are the standard "
                    "payment terms?"
                )
            }
        )
    )

    assert agent == "rag_agent"

    assert reason


# Test 6: Explicit specialist routing
def test_explicit_specialist_routing():

    expected_routes = {
        "MCP": "mcp_agent",
        "POLICY": "rag_agent",
        "INVOICE": "invoice_agent"
    }

    for mode, expected in (
        expected_routes.items()
    ):

        agent, reason = (
            supervisor.classify_request(
                {
                    "request_type": mode,
                    "user_query": "Test query"
                }
            )
        )

        assert agent == expected

        assert reason


# Test 7: Default read-only routing
def test_default_routing():

    agent, reason = (
        supervisor.classify_request(
            {
                "request_type": "AUTO",
                "user_query": "Hello"
            }
        )
    )

    assert agent == "mcp_agent"

    assert "Default read-only" in reason


# Test 8: Successful MCP specialist integration
def test_mcp_specialist_success():

    async def scenario():

        async with AsyncSqliteSaver.from_conn_string(
            str(supervisor.CHECKPOINT_DATABASE)
        ) as checkpointer:

            app = (
                supervisor.build_enterprise_mcp_workflow(
                    checkpointer
                )
            )

            config = make_config()

            result = await start_request(
                app,
                config
            )

            assert result["selected_agent"] == (
                "mcp_agent"
            )

            assert result["status"] == "COMPLETED"

            assert result["model_calls"] == 3

            assert result["tool_calls"] == 2

            assert result["total_tokens"] == 1954

            assert result["review_required"] is False

            assert "USD 270" in (
                result["final_answer"]
            )

            assert result[
                "payment_authorized"
            ] is False

            snapshot = await app.aget_state(
                config
            )

            assert not snapshot.next

    asyncio.run(scenario())


# Test 9: MCP exception-status escalation
def test_mcp_exception_escalation(
    monkeypatch
):

    class ExceptionMCPAgent(MockMCPAgent):

        async def run(self, query):

            result = make_mcp_result()

            result["tool_history"][0][
                "result"
            ]["status"] = (
                "REGISTRY_UNAVAILABLE"
            )

            return result

    monkeypatch.setattr(
        supervisor,
        "EnterpriseMCPAgent",
        ExceptionMCPAgent
    )

    async def scenario():

        async with AsyncSqliteSaver.from_conn_string(
            str(supervisor.CHECKPOINT_DATABASE)
        ) as checkpointer:

            app = (
                supervisor.build_enterprise_mcp_workflow(
                    checkpointer
                )
            )

            config = make_config()

            result = await start_request(
                app,
                config
            )

            assert result["review_required"] is True

            pending = (
                await supervisor.get_enterprise_pending_review(
                    app,
                    config
                )
            )

            assert pending is not None

            assert "APPROVE" not in (
                pending["allowed_decisions"]
            )

    asyncio.run(scenario())


# Test 10: MCP specialist failure protection
def test_mcp_specialist_failure(
    monkeypatch
):

    class FailingMCPAgent(MockMCPAgent):

        async def run(self, query):

            raise RuntimeError(
                "Simulated MCP connection failure."
            )

    monkeypatch.setattr(
        supervisor,
        "EnterpriseMCPAgent",
        FailingMCPAgent
    )

    async def scenario():

        async with AsyncSqliteSaver.from_conn_string(
            str(supervisor.CHECKPOINT_DATABASE)
        ) as checkpointer:

            app = (
                supervisor.build_enterprise_mcp_workflow(
                    checkpointer
                )
            )

            config = make_config()

            result = await start_request(
                app,
                config
            )

            assert result["status"] == (
                "REQUIRES_REVIEW"
            )

            assert result["review_required"] is True

            assert result["agent_result"][
                "error_type"
            ] == "RuntimeError"

            assert result[
                "payment_authorized"
            ] is False

    asyncio.run(scenario())


# Test 11: Successful Hybrid RAG integration
def test_rag_specialist_success():

    async def scenario():

        async with AsyncSqliteSaver.from_conn_string(
            str(supervisor.CHECKPOINT_DATABASE)
        ) as checkpointer:

            app = (
                supervisor.build_enterprise_mcp_workflow(
                    checkpointer
                )
            )

            config = make_config()

            result = await start_request(
                app,
                config,
                request_type="POLICY",
                query="What are the payment terms?"
            )

            assert result["selected_agent"] == (
                "rag_agent"
            )

            assert result["status"] == "COMPLETED"

            assert "30 calendar days" in (
                result["final_answer"]
            )

            assert result["model_calls"] == 1

            assert result["review_required"] is False

            assert result[
                "payment_authorized"
            ] is False

    asyncio.run(scenario())


# Test 12: Hybrid RAG failure escalation
def test_rag_specialist_failure(
    monkeypatch
):

    class FailingRAGEngine:

        def generate_answer(self, question):

            raise RuntimeError(
                "Simulated RAG failure."
            )

    monkeypatch.setattr(
        supervisor,
        "RAGEngine",
        FailingRAGEngine
    )

    async def scenario():

        async with AsyncSqliteSaver.from_conn_string(
            str(supervisor.CHECKPOINT_DATABASE)
        ) as checkpointer:

            app = (
                supervisor.build_enterprise_mcp_workflow(
                    checkpointer
                )
            )

            config = make_config()

            result = await start_request(
                app,
                config,
                request_type="POLICY",
                query="Explain payment terms."
            )

            assert result["status"] == (
                "REQUIRES_REVIEW"
            )

            assert result["review_required"] is True

            pending = (
                await supervisor.get_enterprise_pending_review(
                    app,
                    config
                )
            )

            assert pending is not None

            assert pending["selected_agent"] == (
                "rag_agent"
            )

    asyncio.run(scenario())


# Test 13: Nested invoice workflow and approval
def test_nested_invoice_approval():

    async def scenario():

        async with AsyncSqliteSaver.from_conn_string(
            str(supervisor.CHECKPOINT_DATABASE)
        ) as checkpointer:

            app = (
                supervisor.build_enterprise_mcp_workflow(
                    checkpointer
                )
            )

            config = make_config()

            result = await start_request(
                app,
                config,
                request_type="INVOICE",
                query="",
                pdf_path=str(SAMPLE_PDF)
            )

            assert result["selected_agent"] == (
                "invoice_agent"
            )

            pending = (
                await supervisor.get_enterprise_pending_review(
                    app,
                    config
                )
            )

            assert pending is not None

            assert "APPROVE" in (
                pending["allowed_decisions"]
            )

            assert pending["invoice_review"][
                "approval_permitted"
            ] is True

            final_result = (
                await supervisor.submit_enterprise_review(
                    app,
                    config,
                    make_review("APPROVE")
                )
            )

            assert final_result["status"] == (
                "HUMAN_REVIEW_APPROVED"
            )

            child_state = final_result[
                "agent_result"
            ]["invoice_state"]

            assert child_state["status"] == (
                "HUMAN_REVIEW_APPROVED"
            )

            assert child_state[
                "payment_authorized"
            ] is False

            registry = IdempotencyRegistry(
                supervisor.REGISTRY_DATABASE
            )

            assert registry.count_invoices() == 1

            assert registry.count_operations() == 1

    asyncio.run(scenario())


# Test 14: Nested duplicate invoice protection
def test_nested_duplicate_invoice():

    async def scenario():

        async with AsyncSqliteSaver.from_conn_string(
            str(supervisor.CHECKPOINT_DATABASE)
        ) as checkpointer:

            app = (
                supervisor.build_enterprise_mcp_workflow(
                    checkpointer
                )
            )

            first_config = make_config()

            await start_request(
                app,
                first_config,
                request_type="INVOICE",
                query="",
                pdf_path=str(SAMPLE_PDF)
            )

            await supervisor.submit_enterprise_review(
                app,
                first_config,
                make_review("APPROVE")
            )

            second_config = make_config()

            await start_request(
                app,
                second_config,
                request_type="INVOICE",
                query="",
                pdf_path=str(SAMPLE_PDF)
            )

            pending = (
                await supervisor.get_enterprise_pending_review(
                    app,
                    second_config
                )
            )

            assert pending is not None

            assert "APPROVE" not in (
                pending["allowed_decisions"]
            )

            result = (
                await supervisor.submit_enterprise_review(
                    app,
                    second_config,
                    make_review("APPROVE")
                )
            )

            assert result["status"] == (
                "HUMAN_INVESTIGATION_REQUIRED"
            )

            assert result["human_review"][
                "effective_decision"
            ] == "INVESTIGATE"

            child_state = result[
                "agent_result"
            ]["invoice_state"]

            assert child_state[
                "duplicate_detected"
            ] is True

            registry = IdempotencyRegistry(
                supervisor.REGISTRY_DATABASE
            )

            assert registry.count_invoices() == 1

            assert registry.count_operations() == 2

    asyncio.run(scenario())


# Test 15: Human review input validation
def test_human_review_validation():

    valid = supervisor.validate_review_response(
        make_review("APPROVE")
    )

    assert valid["decision"] == "APPROVE"

    with pytest.raises(
        ValueError,
        match="Invalid human review decision"
    ):

        supervisor.validate_review_response(
            make_review("AUTHORIZE_PAYMENT")
        )

    with pytest.raises(
        ValueError,
        match="All review fields are required"
    ):

        supervisor.validate_review_response(
            {
                **make_review(),
                "reviewer": ""
            }
        )

    with pytest.raises(
        ValueError,
        match="Review fields must be strings"
    ):

        supervisor.validate_review_response(
            {
                **make_review(),
                "comments": None
            }
        )


# Test 16: Prohibited exception approval
def test_prohibited_exception_approval(
    monkeypatch
):

    class FailingMCPAgent(MockMCPAgent):

        async def run(self, query):

            raise RuntimeError(
                "Simulated specialist failure."
            )

    monkeypatch.setattr(
        supervisor,
        "EnterpriseMCPAgent",
        FailingMCPAgent
    )

    async def scenario():

        async with AsyncSqliteSaver.from_conn_string(
            str(supervisor.CHECKPOINT_DATABASE)
        ) as checkpointer:

            app = (
                supervisor.build_enterprise_mcp_workflow(
                    checkpointer
                )
            )

            config = make_config()

            await start_request(
                app,
                config
            )

            result = (
                await supervisor.submit_enterprise_review(
                    app,
                    config,
                    make_review("APPROVE")
                )
            )

            assert result["human_review"][
                "requested_decision"
            ] == "APPROVE"

            assert result["human_review"][
                "effective_decision"
            ] == "INVESTIGATE"

            assert result["status"] == (
                "HUMAN_INVESTIGATION_REQUIRED"
            )

            assert result["review_required"] is True

            assert result[
                "payment_authorized"
            ] is False

    asyncio.run(scenario())


# Test 17: Repeated human review protection
def test_repeated_review_protection(
    monkeypatch
):

    class FailingMCPAgent(MockMCPAgent):

        async def run(self, query):

            raise RuntimeError(
                "Simulated analysis failure."
            )

    monkeypatch.setattr(
        supervisor,
        "EnterpriseMCPAgent",
        FailingMCPAgent
    )

    async def scenario():

        async with AsyncSqliteSaver.from_conn_string(
            str(supervisor.CHECKPOINT_DATABASE)
        ) as checkpointer:

            app = (
                supervisor.build_enterprise_mcp_workflow(
                    checkpointer
                )
            )

            config = make_config()

            await start_request(
                app,
                config
            )

            result = (
                await supervisor.submit_enterprise_review(
                    app,
                    config,
                    make_review("REJECT")
                )
            )

            assert result["status"] == (
                "HUMAN_REVIEW_REJECTED"
            )

            with pytest.raises(
                ValueError,
                match="No pending enterprise review"
            ):

                await supervisor.submit_enterprise_review(
                    app,
                    config,
                    make_review("REJECT")
                )

    asyncio.run(scenario())


# Test 18: Persistent state restoration
def test_persistent_state_restoration():

    async def scenario():

        config = make_config()

        async with AsyncSqliteSaver.from_conn_string(
            str(supervisor.CHECKPOINT_DATABASE)
        ) as checkpointer:

            app = (
                supervisor.build_enterprise_mcp_workflow(
                    checkpointer
                )
            )

            original_result = await start_request(
                app,
                config
            )

        async with AsyncSqliteSaver.from_conn_string(
            str(supervisor.CHECKPOINT_DATABASE)
        ) as checkpointer:

            restored_app = (
                supervisor.build_enterprise_mcp_workflow(
                    checkpointer
                )
            )

            snapshot = (
                await restored_app.aget_state(
                    config
                )
            )

            assert snapshot.values == original_result

            assert not snapshot.next

            history = []

            async for checkpoint in (
                restored_app.aget_state_history(
                    config
                )
            ):

                history.append(checkpoint)

            assert len(history) > 1

            with pytest.raises(
                ValueError,
                match="Workflow thread already exists"
            ):

                await start_request(
                    restored_app,
                    config
                )

    asyncio.run(scenario())


# Test 19: Restore pending nested human review
def test_restore_pending_nested_review(
    monkeypatch
):

    async def scenario():

        config = make_config()

        async with AsyncSqliteSaver.from_conn_string(
            str(supervisor.CHECKPOINT_DATABASE)
        ) as checkpointer:

            app = (
                supervisor.build_enterprise_mcp_workflow(
                    checkpointer
                )
            )

            await start_request(
                app,
                config,
                request_type="INVOICE",
                query="",
                pdf_path=str(SAMPLE_PDF)
            )

            original_review = (
                await supervisor.get_enterprise_pending_review(
                    app,
                    config
                )
            )

            assert original_review is not None

        # Ensure completed AI analysis is not repeated
        class UnexpectedRAGEngine:

            def __init__(self):

                pytest.fail(
                    "Review resumption repeated RAG."
                )

        def unexpected_llm_call(*args, **kwargs):

            pytest.fail(
                "Review resumption repeated LLM routing."
            )

        monkeypatch.setattr(
            agent_workflow,
            "RAGEngine",
            UnexpectedRAGEngine
        )

        monkeypatch.setattr(
            intelligent_supervisor,
            "select_action_with_llm",
            unexpected_llm_call
        )

        async with AsyncSqliteSaver.from_conn_string(
            str(supervisor.CHECKPOINT_DATABASE)
        ) as checkpointer:

            restored_app = (
                supervisor.build_enterprise_mcp_workflow(
                    checkpointer
                )
            )

            restored_review = (
                await supervisor.get_enterprise_pending_review(
                    restored_app,
                    config
                )
            )

            assert restored_review == original_review

            result = (
                await supervisor.submit_enterprise_review(
                    restored_app,
                    config,
                    make_review("APPROVE")
                )
            )

            assert result["status"] == (
                "HUMAN_REVIEW_APPROVED"
            )

            assert result[
                "payment_authorized"
            ] is False

            registry = IdempotencyRegistry(
                supervisor.REGISTRY_DATABASE
            )

            assert registry.count_invoices() == 1

            assert registry.count_operations() == 1

    asyncio.run(scenario())


# Test 20: Financial authorization safety
def test_payment_authorization_safety(
    monkeypatch
):

    class UnsafeMCPAgent(MockMCPAgent):

        async def run(self, query):

            result = make_mcp_result()

            result["payment_authorized"] = True

            return result

    monkeypatch.setattr(
        supervisor,
        "EnterpriseMCPAgent",
        UnsafeMCPAgent
    )

    async def scenario():

        async with AsyncSqliteSaver.from_conn_string(
            str(supervisor.CHECKPOINT_DATABASE)
        ) as checkpointer:

            app = (
                supervisor.build_enterprise_mcp_workflow(
                    checkpointer
                )
            )

            config = make_config()

            result = await start_request(
                app,
                config
            )

            assert result["review_required"] is True

            assert result[
                "payment_authorized"
            ] is False

            pending = (
                await supervisor.get_enterprise_pending_review(
                    app,
                    config
                )
            )

            assert pending is not None

            assert pending[
                "payment_authorized"
            ] is False

            final_result = (
                await supervisor.submit_enterprise_review(
                    app,
                    config,
                    make_review("APPROVE")
                )
            )

            assert final_result[
                "payment_authorized"
            ] is False

            assert final_result["status"] == (
                "HUMAN_INVESTIGATION_REQUIRED"
            )

            assert final_result["human_review"][
                "reviewer_authenticated"
            ] is False

            async for checkpoint in (
                app.aget_state_history(config)
            ):

                assert checkpoint.values.get(
                    "payment_authorized",
                    False
                ) is False

            assert "No payment has been authorized" in (
                final_result["final_answer"]
            )

    asyncio.run(scenario())