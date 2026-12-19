import sys
import json
import asyncio

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest


PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT / "src"))


import enterprise_security as security
import secure_enterprise_supervisor as secure


from enterprise_security import (
    Role,
    IdentityStore,
    SecurityAuditLog,
    EnterpriseSecurityGateway
)


# =========================================================
# Synthetic MCP tool definitions
# =========================================================

SAMPLE_TOOLS = [
    {
        "name": "lookup_invoice",
        "description": "Retrieve invoice information.",
        "input_schema": {
            "type": "object",
            "properties": {
                "invoice_number": {
                    "type": "string"
                }
            },
            "required": ["invoice_number"]
        }
    },
    {
        "name": "get_invoice_policy",
        "description": "Retrieve invoice policy.",
        "input_schema": {
            "type": "object",
            "properties": {}
        }
    },
    {
        "name": "check_approval_requirements",
        "description": "Determine approval routing.",
        "input_schema": {
            "type": "object",
            "properties": {
                "total_amount": {
                    "type": "string"
                },
                "currency": {
                    "type": "string"
                }
            },
            "required": ["total_amount"]
        }
    }
]


# =========================================================
# Mock MCP connection
# =========================================================

class MockMCPClient:

    def __init__(self, *args, **kwargs):

        pass

    async def __aenter__(self):

        return self

    async def __aexit__(
        self,
        exc_type,
        exc_value,
        traceback
    ):

        return False


# =========================================================
# Mock function call and model response
# =========================================================

def make_function_call(
    name="lookup_invoice",
    arguments=None
):

    if arguments is None:

        arguments = {
            "invoice_number": "INV-1001"
        }

    return SimpleNamespace(
        type="function_call",
        name=name,
        arguments=json.dumps(arguments),
        call_id="test_call_001"
    )


def make_response(
    calls=None,
    answer=""
):

    return SimpleNamespace(
        output=calls or [],
        output_text=answer,
        status="completed",
        usage=SimpleNamespace(
            input_tokens=100,
            output_tokens=20
        )
    )


# =========================================================
# Mock MCP execution
# =========================================================

async def mock_invoke_tool(
    client,
    tool_name,
    arguments=None
):

    return {
        "tool_name": tool_name,
        "arguments": arguments or {},
        "result": {
            "status": "FOUND",
            "invoice": {
                "invoice_number": "INV-1001",
                "total_amount": "270",
                "currency": "USD"
            },
            "payment_authorized": False
        },
        "latency_ms": 1.0
    }


# =========================================================
# Mock successful specialist result
# =========================================================

def make_agent_result():

    return {
        "status": "COMPLETED",
        "final_answer": (
            "Invoice INV-1001 exists for USD 270."
        ),
        "model_calls": 2,
        "total_tool_calls": 1,
        "total_tokens": 240,
        "tool_history": [
            {
                "tool_name": "lookup_invoice",
                "execution_status": "SUCCESS",
                "result": {
                    "status": "FOUND",
                    "payment_authorized": False
                }
            }
        ],
        "payment_authorized": False
    }


class MockSecureAgent:

    def __init__(
        self,
        gateway,
        session_token
    ):

        self.gateway = gateway

        self.session_token = session_token

    async def run(self, query):

        return make_agent_result()

    async def close(self):

        pass


class FailingSecureAgent(MockSecureAgent):

    async def run(self, query):

        raise RuntimeError(
            "Simulated specialist failure."
        )


# =========================================================
# Isolated test environment
# =========================================================

@pytest.fixture
def environment(tmp_path, monkeypatch):

    store = IdentityStore()

    audit = SecurityAuditLog(
        tmp_path / "security_audit.db"
    )

    gateway = EnterpriseSecurityGateway(
        store,
        audit
    )

    sessions = {}

    for role in Role:

        user_id = (
            f"test_{role.value.lower()}"
        )

        credential = store.provision_user(
            user_id,
            role
        )

        sessions[role] = gateway.authenticate(
            user_id,
            credential
        )

    supervisor = secure.SecureEnterpriseSupervisor(
        gateway,
        checkpoint_database=(
            tmp_path / "secure_checkpoints.db"
        )
    )

    monkeypatch.setattr(
        secure,
        "Client",
        MockMCPClient
    )

    monkeypatch.setattr(
        secure,
        "create_server_parameters",
        lambda: None
    )

    monkeypatch.setattr(
        secure,
        "discover_tools",
        AsyncMock(
            return_value=SAMPLE_TOOLS
        )
    )

    monkeypatch.setattr(
        secure,
        "invoke_tool",
        mock_invoke_tool
    )

    # Prevent accidental live OpenAI initialization.
    def prevent_live_api(*args, **kwargs):

        pytest.fail(
            "Live OpenAI API initialization "
            "is prohibited during testing."
        )

    monkeypatch.setattr(
        secure.EnterpriseMCPAgent,
        "__init__",
        prevent_live_api
    )

    return {
        "store": store,
        "audit": audit,
        "gateway": gateway,
        "sessions": sessions,
        "supervisor": supervisor
    }


# =========================================================
# Construct real secure agent with mocked LLM
# =========================================================

def make_secure_agent(
    environment,
    role=Role.ANALYST,
    responses=None
):

    agent = object.__new__(
        secure.SecureMCPAgent
    )

    agent.gateway = environment["gateway"]

    agent.session_token = (
        environment["sessions"][role]
    )

    model_create = AsyncMock(
        side_effect=responses or [
            make_response(
                answer="Test response."
            )
        ]
    )

    agent.openai_client = SimpleNamespace(
        responses=SimpleNamespace(
            create=model_create
        ),
        close=AsyncMock()
    )

    return agent, model_create


# =========================================================
# Authenticated application access
# =========================================================

# Test 1
def test_invalid_session_denied(environment):

    supervisor = environment["supervisor"]

    with pytest.raises(PermissionError):

        asyncio.run(
            supervisor.start_request(
                "invalid-session",
                user_query="Read invoice policy."
            )
        )


# Test 2
def test_revoked_session_denied(environment):

    session = environment["sessions"][
        Role.ANALYST
    ]

    environment["store"].revoke_session(
        session
    )

    with pytest.raises(PermissionError):

        asyncio.run(
            environment["supervisor"].start_request(
                session,
                user_query="Find invoice INV-1001."
            )
        )


# Test 3
def test_authenticated_request(
    environment,
    monkeypatch
):

    monkeypatch.setattr(
        secure,
        "SecureMCPAgent",
        MockSecureAgent
    )

    result = asyncio.run(
        environment["supervisor"].start_request(
            environment["sessions"][Role.ANALYST],
            user_query="Find invoice INV-1001."
        )
    )

    state = result["state"]

    assert state["owner_id"] == "test_analyst"

    assert state["owner_role"] == "ANALYST"

    assert state["security_status"] == "AUTHORIZED"

    assert state["status"] == "COMPLETED"


# =========================================================
# Permission-aware specialist routing
# =========================================================

# Test 4
def test_viewer_invoice_processing_denied(
    environment
):

    with pytest.raises(PermissionError):

        asyncio.run(
            environment["supervisor"].start_request(
                environment["sessions"][Role.VIEWER],
                request_type="INVOICE",
                pdf_path=str(secure.SAMPLE_PDF)
            )
        )


# Test 5
def test_viewer_policy_route_allowed(
    environment,
    monkeypatch
):

    async def mock_rag(state):

        return {
            "final_answer": (
                "Payment terms are 30 calendar days."
            ),
            "status": "ANALYSIS_COMPLETED",
            "review_required": False,
            "payment_authorized": False
        }

    monkeypatch.setattr(
        secure,
        "rag_specialist_node",
        mock_rag
    )

    result = asyncio.run(
        environment["supervisor"].start_request(
            environment["sessions"][Role.VIEWER],
            request_type="POLICY",
            user_query="What are the payment terms?"
        )
    )

    assert result["state"][
        "selected_agent"
    ] == "rag_agent"

    assert result["state"]["status"] == "COMPLETED"

    assert "30 calendar days" in (
        result["state"]["final_answer"]
    )


# Test 6
def test_non_sample_invoice_denied(
    environment,
    tmp_path
):

    other_pdf = tmp_path / "other_invoice.pdf"

    other_pdf.write_bytes(
        b"Synthetic test file"
    )

    with pytest.raises(
        PermissionError,
        match="synthetic invoice"
    ):

        asyncio.run(
            environment["supervisor"].start_request(
                environment["sessions"][Role.ANALYST],
                request_type="INVOICE",
                pdf_path=str(other_pdf)
            )
        )


# =========================================================
# Role-filtered MCP tool discovery
# =========================================================

# Test 7
def test_viewer_model_tool_filtering(
    environment
):

    agent, model_create = make_secure_agent(
        environment,
        role=Role.VIEWER
    )

    result = asyncio.run(
        agent.run("Read the invoice policy.")
    )

    assert result["discovered_tools"] == [
        "get_invoice_policy"
    ]

    request = model_create.await_args.kwargs

    names = {
        item["name"]
        for item in request["tools"]
    }

    assert names == {
        "get_invoice_policy"
    }


# Test 8
def test_analyst_model_tool_filtering(
    environment
):

    agent, model_create = make_secure_agent(
        environment,
        role=Role.ANALYST
    )

    result = asyncio.run(
        agent.run("Find invoice INV-1001.")
    )

    assert set(
        result["discovered_tools"]
    ) == {
        "lookup_invoice",
        "get_invoice_policy",
        "check_approval_requirements"
    }

    assert len(
        model_create.await_args.kwargs["tools"]
    ) == 3


# Test 9
def test_unknown_discovered_tool_excluded(
    environment,
    monkeypatch
):

    unsafe_tool = {
        "name": "authorize_payment",
        "description": "Prohibited payment action.",
        "input_schema": {
            "type": "object",
            "properties": {}
        }
    }

    monkeypatch.setattr(
        secure,
        "discover_tools",
        AsyncMock(
            return_value=(
                SAMPLE_TOOLS + [unsafe_tool]
            )
        )
    )

    agent, _ = make_secure_agent(
        environment,
        role=Role.ADMIN
    )

    result = asyncio.run(
        agent.run("Read invoice policy.")
    )

    assert "authorize_payment" not in (
        result["discovered_tools"]
    )


# =========================================================
# Runtime tool authorization
# =========================================================

# Test 10
def test_authorized_tool_execution(
    environment,
    monkeypatch
):

    invocation = AsyncMock(
        side_effect=mock_invoke_tool
    )

    monkeypatch.setattr(
        secure,
        "invoke_tool",
        invocation
    )

    agent, _ = make_secure_agent(
        environment
    )

    result = asyncio.run(
        agent.execute_authorized_tool(
            None,
            make_function_call(),
            {"lookup_invoice"}
        )
    )

    assert result[
        "execution_status"
    ] == "SUCCESS"

    assert result["audit_event_id"]

    assert result["result"]["status"] == "FOUND"

    invocation.assert_awaited_once()


# Test 11
def test_viewer_runtime_lookup_denied(
    environment,
    monkeypatch
):

    invocation = AsyncMock()

    monkeypatch.setattr(
        secure,
        "invoke_tool",
        invocation
    )

    agent, _ = make_secure_agent(
        environment,
        role=Role.VIEWER
    )

    result = asyncio.run(
        agent.execute_authorized_tool(
            None,
            make_function_call(),
            {"lookup_invoice"}
        )
    )

    assert result[
        "execution_status"
    ] == "BLOCKED"

    invocation.assert_not_awaited()


# Test 12
def test_undiscovered_tool_denied(
    environment,
    monkeypatch
):

    invocation = AsyncMock()

    monkeypatch.setattr(
        secure,
        "invoke_tool",
        invocation
    )

    agent, _ = make_secure_agent(
        environment
    )

    result = asyncio.run(
        agent.execute_authorized_tool(
            None,
            make_function_call(),
            {"get_invoice_policy"}
        )
    )

    assert result[
        "execution_status"
    ] == "BLOCKED"

    invocation.assert_not_awaited()


# Test 13
def test_invalid_runtime_arguments_denied(
    environment,
    monkeypatch
):

    invocation = AsyncMock()

    monkeypatch.setattr(
        secure,
        "invoke_tool",
        invocation
    )

    agent, _ = make_secure_agent(
        environment
    )

    function_call = make_function_call(
        arguments={
            "invoice_number": 1001
        }
    )

    result = asyncio.run(
        agent.execute_authorized_tool(
            None,
            function_call,
            {"lookup_invoice"}
        )
    )

    assert result[
        "execution_status"
    ] == "BLOCKED"

    invocation.assert_not_awaited()


# =========================================================
# Session expiration and revocation
# =========================================================

# Test 14
def test_session_expiration_before_request(
    environment,
    monkeypatch
):

    original_clock = security.monotonic

    monkeypatch.setattr(
        security,
        "monotonic",
        lambda: (
            original_clock()
            + security.SESSION_LIFETIME_SECONDS
            + 1
        )
    )

    with pytest.raises(PermissionError):

        asyncio.run(
            environment["supervisor"].start_request(
                environment["sessions"][Role.ANALYST],
                user_query="Find invoice INV-1001."
            )
        )


# Test 15
def test_runtime_revocation_blocks_dispatch(
    environment,
    monkeypatch
):

    invocation = AsyncMock()

    monkeypatch.setattr(
        secure,
        "invoke_tool",
        invocation
    )

    agent, _ = make_secure_agent(
        environment
    )

    environment["store"].revoke_session(
        agent.session_token
    )

    # Current implementation raises when the
    # revoked session is rechecked for auditing.
    with pytest.raises(PermissionError):

        asyncio.run(
            agent.execute_authorized_tool(
                None,
                make_function_call(),
                {"lookup_invoice"}
            )
        )

    invocation.assert_not_awaited()


# =========================================================
# Human review authorization
# =========================================================

async def create_pending_request(
    environment,
    role=Role.ANALYST
):

    result = await (
        environment["supervisor"].start_request(
            environment["sessions"][role],
            user_query="Find invoice INV-1001."
        )
    )

    assert result["pending_review"] is not None

    return result


# Test 16
def test_analyst_review_denied(
    environment,
    monkeypatch
):

    monkeypatch.setattr(
        secure,
        "SecureMCPAgent",
        FailingSecureAgent
    )

    async def scenario():

        pending = await create_pending_request(
            environment
        )

        with pytest.raises(PermissionError):

            await environment["supervisor"].submit_review(
                environment["sessions"][Role.ANALYST],
                pending["thread_id"],
                "INVESTIGATE",
                "Synthetic review."
            )

    asyncio.run(scenario())


# Test 17
def test_authenticated_manager_review(
    environment,
    monkeypatch
):

    monkeypatch.setattr(
        secure,
        "SecureMCPAgent",
        FailingSecureAgent
    )

    async def scenario():

        pending = await create_pending_request(
            environment
        )

        result = (
            await environment["supervisor"].submit_review(
                environment["sessions"][Role.MANAGER],
                pending["thread_id"],
                "INVESTIGATE",
                "Investigate simulated failure."
            )
        )

        review = result["human_review"]

        assert review["reviewer"] == "test_manager"

        assert review["reviewer_role"] == "MANAGER"

        assert review[
            "reviewer_authenticated"
        ] is True

        assert result["status"] == (
            "HUMAN_INVESTIGATION_REQUIRED"
        )

    asyncio.run(scenario())


# Test 18
def test_manager_cannot_approve_exception(
    environment,
    monkeypatch
):

    monkeypatch.setattr(
        secure,
        "SecureMCPAgent",
        FailingSecureAgent
    )

    async def scenario():

        pending = await create_pending_request(
            environment
        )

        result = (
            await environment["supervisor"].submit_review(
                environment["sessions"][Role.MANAGER],
                pending["thread_id"],
                "APPROVE",
                "Synthetic exception review."
            )
        )

        assert result["human_review"][
            "requested_decision"
        ] == "APPROVE"

        assert result["human_review"][
            "effective_decision"
        ] == "INVESTIGATE"

        assert result["payment_authorized"] is False

    asyncio.run(scenario())


# =========================================================
# Separation of duties
# =========================================================

# Test 19
def test_manager_self_review_denied(
    environment,
    monkeypatch
):

    monkeypatch.setattr(
        secure,
        "SecureMCPAgent",
        FailingSecureAgent
    )

    async def scenario():

        pending = await create_pending_request(
            environment,
            role=Role.MANAGER
        )

        with pytest.raises(
            PermissionError,
            match="Self-review is prohibited"
        ):

            await environment["supervisor"].submit_review(
                environment["sessions"][Role.MANAGER],
                pending["thread_id"],
                "INVESTIGATE",
                "Self-review test."
            )

    asyncio.run(scenario())


# Test 20
def test_repeated_review_denied(
    environment,
    monkeypatch
):

    monkeypatch.setattr(
        secure,
        "SecureMCPAgent",
        FailingSecureAgent
    )

    async def scenario():

        pending = await create_pending_request(
            environment
        )

        manager_session = (
            environment["sessions"][Role.MANAGER]
        )

        await environment["supervisor"].submit_review(
            manager_session,
            pending["thread_id"],
            "REJECT",
            "Reject synthetic request."
        )

        with pytest.raises(
            ValueError,
            match="No pending human review"
        ):

            await environment["supervisor"].submit_review(
                manager_session,
                pending["thread_id"],
                "REJECT",
                "Repeated review."
            )

    asyncio.run(scenario())


# =========================================================
# Sensitive data protection
# =========================================================

# Test 21
def test_sensitive_tool_argument_blocked(
    environment,
    monkeypatch
):

    invocation = AsyncMock()

    monkeypatch.setattr(
        secure,
        "invoke_tool",
        invocation
    )

    agent, _ = make_secure_agent(
        environment
    )

    function_call = make_function_call(
        arguments={
            "invoice_number": "demo@example.com"
        }
    )

    result = asyncio.run(
        agent.execute_authorized_tool(
            None,
            function_call,
            {"lookup_invoice"}
        )
    )

    assert result[
        "execution_status"
    ] == "BLOCKED"

    invocation.assert_not_awaited()


# Test 22
def test_sensitive_tool_result_redaction(
    environment,
    monkeypatch
):

    synthetic_email = "demo@example.com"

    invocation = AsyncMock(
        return_value={
            "result": {
                "status": "FOUND",
                "invoice": {
                    "invoice_number": "INV-1001",
                    "contact": synthetic_email
                },
                "payment_authorized": False
            }
        }
    )

    monkeypatch.setattr(
        secure,
        "invoke_tool",
        invocation
    )

    agent, _ = make_secure_agent(
        environment
    )

    result = asyncio.run(
        agent.execute_authorized_tool(
            None,
            make_function_call(),
            {"lookup_invoice"}
        )
    )

    assert result[
        "execution_status"
    ] == "SUCCESS"

    assert synthetic_email not in (
        json.dumps(result)
    )

    assert result["result"]["invoice"][
        "contact"
    ] == "[REDACTED_EMAIL_ADDRESS]"


# =========================================================
# Security audit and checkpoint protection
# =========================================================

# Test 23
def test_runtime_authorization_audit(
    environment
):

    agent, _ = make_secure_agent(
        environment
    )

    result = asyncio.run(
        agent.execute_authorized_tool(
            None,
            make_function_call(),
            {"lookup_invoice"}
        )
    )

    events = environment["audit"].read_events(
        limit=100
    )

    matching = [
        event
        for event in events
        if event["event_id"] == (
            result["audit_event_id"]
        )
    ]

    assert len(matching) == 1

    assert matching[0]["action"] == "lookup_invoice"

    assert matching[0]["decision"] == "ALLOWED"

    assert matching[0]["user_id"] == "test_analyst"


# Test 24
def test_session_not_persisted_in_checkpoints(
    environment,
    monkeypatch
):

    from langgraph.checkpoint.sqlite.aio import (
        AsyncSqliteSaver
    )

    monkeypatch.setattr(
        secure,
        "SecureMCPAgent",
        MockSecureAgent
    )

    async def scenario():

        session = environment["sessions"][
            Role.ANALYST
        ]

        result = (
            await environment["supervisor"].start_request(
                session,
                user_query="Find invoice INV-1001."
            )
        )

        config = {
            "configurable": {
                "thread_id": result["thread_id"]
            }
        }

        async with AsyncSqliteSaver.from_conn_string(
            str(
                environment[
                    "supervisor"
                ].checkpoint_database
            )
        ) as checkpointer:

            app = secure.build_secure_workflow(
                checkpointer,
                environment["gateway"],
                session
            )

            count = 0

            async for checkpoint in (
                app.aget_state_history(config)
            ):

                count += 1

                serialized = json.dumps(
                    checkpoint.values,
                    default=str
                )

                for token in (
                    environment["sessions"].values()
                ):

                    assert token not in serialized

                assert checkpoint.values.get(
                    "payment_authorized",
                    False
                ) is False

            assert count > 1

    asyncio.run(scenario())


# =========================================================
# Financial safety
# =========================================================

# Test 25
def test_payment_tools_blocked_for_all_roles(
    environment,
    monkeypatch
):

    invocation = AsyncMock()

    monkeypatch.setattr(
        secure,
        "invoke_tool",
        invocation
    )

    async def scenario():

        for role in Role:

            agent, _ = make_secure_agent(
                environment,
                role=role
            )

            function_call = make_function_call(
                name="authorize_payment",
                arguments={
                    "invoice_number": "INV-1001"
                }
            )

            result = (
                await agent.execute_authorized_tool(
                    None,
                    function_call,
                    {"authorize_payment"}
                )
            )

            assert result[
                "execution_status"
            ] == "BLOCKED"

            assert result[
                "payment_authorized"
            ] is False

            assert result["result"][
                "payment_authorized"
            ] is False

        invocation.assert_not_awaited()

    asyncio.run(scenario())