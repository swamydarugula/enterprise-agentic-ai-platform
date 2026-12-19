import sys
import json
import asyncio

from pathlib import Path
from types import SimpleNamespace

import pytest


PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT / "src"))


from mcp import Client

from mcp_client import (
    create_server_parameters,
    discover_tools,
    invoke_tool,
    read_policy_resource,
    retrieve_review_prompt,
)

from enterprise_security import (
    Role,
    IdentityStore,
    SecurityAuditLog,
)

from enterprise_security_v2 import (
    EnterpriseSecurityGatewayV2,
    SECURITY_VERSION,
)

from secure_enterprise_supervisor_v2 import (
    SecureMCPAgentV2,
)


# =========================================================
# Test configuration
# =========================================================

EXPECTED_TOOLS = {
    "validate_invoice",
    "check_approval_requirements",
    "lookup_invoice",
    "get_invoice_policy",
}

POLICY_URI = "enterprise://policies/invoice"

TEST_TIMEOUT = 60


VALID_INVOICE = {
    "invoice_number": "INV-TRANSPORT-001",
    "vendor_name": "Synthetic Office Supplies",
    "invoice_date": "2026-12-02",
    "due_date": "2027-01-01",
    "currency": "USD",
    "subtotal": "250",
    "tax": "20",
    "total_amount": "270",
}


# =========================================================
# Actual MCP transport execution helpers
# =========================================================

def run_async(operation):

    return asyncio.run(
        asyncio.wait_for(
            operation,
            timeout=TEST_TIMEOUT
        )
    )


async def call_real_tool(
    tool_name,
    arguments=None
):

    async with Client(
        create_server_parameters()
    ) as client:

        response = await invoke_tool(
            client,
            tool_name,
            arguments or {}
        )

        assert response["result"][
            "payment_authorized"
        ] is False

        return response["result"]


def execute_tool(
    tool_name,
    arguments=None
):

    return run_async(
        call_real_tool(
            tool_name,
            arguments
        )
    )


# =========================================================
# Synthetic authenticated security environment
# =========================================================

@pytest.fixture
def security_environment(tmp_path):

    store = IdentityStore()

    audit = SecurityAuditLog(
        tmp_path / "transport_security_audit.db"
    )

    gateway = EnterpriseSecurityGatewayV2(
        store,
        audit
    )

    sessions = {}

    for role in Role:

        user_id = (
            f"transport_test_{role.value.lower()}"
        )

        credential = store.provision_user(
            user_id,
            role
        )

        sessions[role] = gateway.authenticate(
            user_id,
            credential
        )

    yield {
        "store": store,
        "audit": audit,
        "gateway": gateway,
        "sessions": sessions
    }

    for token in sessions.values():

        store.revoke_session(token)


# =========================================================
# Secure agent without OpenAI initialization
# =========================================================

def create_secure_agent(
    environment,
    role
):

    agent = object.__new__(
        SecureMCPAgentV2
    )

    agent.gateway = environment["gateway"]

    agent.session_token = (
        environment["sessions"][role]
    )

    return agent


def create_function_call(
    tool_name,
    arguments
):

    return SimpleNamespace(
        type="function_call",
        name=tool_name,
        arguments=json.dumps(arguments),
        call_id="transport_test_call"
    )


# =========================================================
# MCP connection and protocol negotiation
# =========================================================

# Test 1
def test_actual_mcp_server_connection():

    async def scenario():

        async with Client(
            create_server_parameters()
        ) as client:

            tools = await discover_tools(
                client
            )

            assert len(tools) > 0

    run_async(scenario())


# Test 2
def test_stdio_server_configuration():

    parameters = create_server_parameters()

    assert Path(
        parameters.command
    ).resolve() == Path(
        sys.executable
    ).resolve()

    assert any(
        str(argument).endswith(
            "mcp_server.py"
        )
        for argument in parameters.args
    )


# Test 3
def test_independent_mcp_reconnection():

    async def scenario():

        first_result = await call_real_tool(
            "get_invoice_policy"
        )

        second_result = await call_real_tool(
            "get_invoice_policy"
        )

        assert first_result == second_result

        assert first_result[
            "payment_authorized"
        ] is False

    run_async(scenario())


# =========================================================
# Dynamic tool discovery and schemas
# =========================================================

# Test 4
def test_actual_mcp_tool_discovery():

    async def scenario():

        async with Client(
            create_server_parameters()
        ) as client:

            tools = await discover_tools(
                client
            )

            names = {
                tool["name"]
                for tool in tools
            }

            assert names == EXPECTED_TOOLS

    run_async(scenario())


# Test 5
def test_invoice_validation_tool_schema():

    async def scenario():

        async with Client(
            create_server_parameters()
        ) as client:

            tools = await discover_tools(
                client
            )

            indexed = {
                tool["name"]: tool
                for tool in tools
            }

            schema = indexed[
                "validate_invoice"
            ]["input_schema"]

            assert schema["type"] == "object"

            assert set(
                VALID_INVOICE
            ).issubset(
                schema["properties"]
            )

            assert set(
                VALID_INVOICE
            ).issubset(
                schema["required"]
            )

    run_async(scenario())


# Test 6
def test_lookup_and_approval_tool_schemas():

    async def scenario():

        async with Client(
            create_server_parameters()
        ) as client:

            tools = await discover_tools(
                client
            )

            indexed = {
                tool["name"]: tool
                for tool in tools
            }

            lookup_schema = indexed[
                "lookup_invoice"
            ]["input_schema"]

            approval_schema = indexed[
                "check_approval_requirements"
            ]["input_schema"]

            assert "invoice_number" in (
                lookup_schema["required"]
            )

            assert "total_amount" in (
                approval_schema["required"]
            )

            assert "currency" in (
                approval_schema["properties"]
            )

    run_async(scenario())


# =========================================================
# Actual invoice validation
# =========================================================

# Test 7
def test_actual_valid_invoice():

    result = execute_tool(
        "validate_invoice",
        VALID_INVOICE.copy()
    )

    assert result["status"] == "PASSED"

    assert result["payment_authorized"] is False


# Test 8
def test_actual_invalid_invoice_total():

    invoice = {
        **VALID_INVOICE,
        "total_amount": "999"
    }

    result = execute_tool(
        "validate_invoice",
        invoice
    )

    assert result["status"] == (
        "REQUIRES_REVIEW"
    )

    assert result["payment_authorized"] is False


# Test 9
def test_actual_invalid_invoice_due_date():

    invoice = {
        **VALID_INVOICE,
        "due_date": "2026-12-01"
    }

    result = execute_tool(
        "validate_invoice",
        invoice
    )

    assert result["status"] == (
        "REQUIRES_REVIEW"
    )

    assert result["payment_authorized"] is False


# =========================================================
# Actual financial approval thresholds
# =========================================================

# Test 10
def test_conditional_approval_threshold():

    result = execute_tool(
        "check_approval_requirements",
        {
            "total_amount": "1000",
            "currency": "USD"
        }
    )

    assert result["approval_route"] == (
        "CONDITIONAL_AUTO_APPROVAL"
    )

    assert result["payment_authorized"] is False


# Test 11
def test_manager_approval_threshold():

    result = execute_tool(
        "check_approval_requirements",
        {
            "total_amount": "10000",
            "currency": "USD"
        }
    )

    assert result["approval_route"] == (
        "MANAGER_APPROVAL"
    )

    assert result["payment_authorized"] is False


# Test 12
def test_finance_director_approval_threshold():

    result = execute_tool(
        "check_approval_requirements",
        {
            "total_amount": "10000.01",
            "currency": "USD"
        }
    )

    assert result["approval_route"] == (
        "FINANCE_DIRECTOR_APPROVAL"
    )

    assert result["payment_authorized"] is False


# =========================================================
# Actual database lookup and input safety
# =========================================================

# Test 13
def test_actual_registered_invoice_lookup():

    result = execute_tool(
        "lookup_invoice",
        {
            "invoice_number": "INV-1001"
        }
    )

    assert result["status"] == "FOUND"

    invoice = result["invoice"]

    assert invoice["invoice_number"] == (
        "INV-1001"
    )

    assert invoice["currency"] == "USD"

    from decimal import Decimal

    assert Decimal(
        str(invoice["total_amount"])
    ) == Decimal("270")

    assert result["payment_authorized"] is False


# Test 14
def test_actual_missing_invoice_lookup():

    result = execute_tool(
        "lookup_invoice",
        {
            "invoice_number": (
                "INV-TRANSPORT-NONEXISTENT"
            )
        }
    )

    assert result["status"] == "NOT_FOUND"

    assert result["payment_authorized"] is False


# Test 15
def test_lookup_normalization():

    result = execute_tool(
        "lookup_invoice",
        {
            "invoice_number": "  inv-1001  "
        }
    )

    assert result["status"] == "FOUND"

    assert result["invoice"][
        "invoice_number"
    ] == "INV-1001"

    assert result["payment_authorized"] is False


# =========================================================
# Actual MCP resources and prompts
# =========================================================

# Test 16
def test_actual_invoice_policy_resource():

    async def scenario():

        async with Client(
            create_server_parameters()
        ) as client:

            resource = await read_policy_resource(
                client,
                POLICY_URI
            )

            serialized = json.dumps(
                resource,
                default=str
            ).lower()

            assert "invoice" in serialized

            assert "policy" in serialized

            assert "1000" in serialized or (
                "1,000" in serialized
            )

    run_async(scenario())


# Test 17
def test_actual_invoice_review_prompt():

    async def scenario():

        async with Client(
            create_server_parameters()
        ) as client:

            prompt = await retrieve_review_prompt(
                client,
                "INV-1001"
            )

            serialized = json.dumps(
                prompt,
                default=str
            )

            assert "INV-1001" in serialized

            assert "review" in (
                serialized.lower()
            )

    run_async(scenario())


# =========================================================
# Security gateway and actual MCP transport
# =========================================================

# Test 18
def test_secure_analyst_real_mcp_execution(
    security_environment
):

    async def scenario():

        agent = create_secure_agent(
            security_environment,
            Role.ANALYST
        )

        async with Client(
            create_server_parameters()
        ) as client:

            discovered = await discover_tools(
                client
            )

            actual_names = {
                item["name"]
                for item in discovered
            }

            permitted_names = set(
                agent.gateway.discover_permitted_tools(
                    agent.session_token
                )
            )

            function_call = create_function_call(
                "lookup_invoice",
                {
                    "invoice_number": "INV-1001"
                }
            )

            result = await (
                agent.execute_authorized_tool(
                    client,
                    function_call,
                    actual_names & permitted_names
                )
            )

            assert result[
                "execution_status"
            ] == "SUCCESS"

            assert result[
                "security_version"
            ] == SECURITY_VERSION

            assert result["result"][
                "status"
            ] == "FOUND"

            assert result["audit_event_id"]

            assert result[
                "payment_authorized"
            ] is False

    run_async(scenario())


# Test 19
def test_secure_viewer_runtime_denial(
    security_environment,
    monkeypatch
):

    import secure_enterprise_supervisor_v2 as secure

    original_invoke = secure.invoke_tool

    actual_dispatches = []

    async def monitored_invoke(
        client,
        tool_name,
        arguments=None
    ):

        actual_dispatches.append(
            tool_name
        )

        return await original_invoke(
            client,
            tool_name,
            arguments
        )

    monkeypatch.setattr(
        secure,
        "invoke_tool",
        monitored_invoke
    )

    async def scenario():

        agent = create_secure_agent(
            security_environment,
            Role.VIEWER
        )

        async with Client(
            create_server_parameters()
        ) as client:

            tools = await discover_tools(
                client
            )

            names = {
                item["name"]
                for item in tools
            }

            # Verify a legitimate viewer operation
            # actually reaches the real MCP server.
            allowed_call = create_function_call(
                "get_invoice_policy",
                {}
            )

            allowed = await (
                agent.execute_authorized_tool(
                    client,
                    allowed_call,
                    names
                )
            )

            assert allowed[
                "execution_status"
            ] == "SUCCESS"

            # Verify the prohibited operation
            # never reaches the MCP transport.
            denied_call = create_function_call(
                "lookup_invoice",
                {
                    "invoice_number": "INV-1001"
                }
            )

            denied = await (
                agent.execute_authorized_tool(
                    client,
                    denied_call,
                    names
                )
            )

            assert denied[
                "execution_status"
            ] == "BLOCKED"

            assert actual_dispatches == [
                "get_invoice_policy"
            ]

            assert denied[
                "payment_authorized"
            ] is False

    run_async(scenario())


# =========================================================
# Financial safety
# =========================================================

# Test 20
def test_payment_execution_not_exposed(
    security_environment
):

    async def scenario():

        async with Client(
            create_server_parameters()
        ) as client:

            discovered = await discover_tools(
                client
            )

            names = {
                item["name"]
                for item in discovered
            }

            prohibited = {
                "authorize_payment",
                "execute_payment",
                "transfer_funds"
            }

            assert names.isdisjoint(
                prohibited
            )

            for role in Role:

                session = (
                    security_environment[
                        "sessions"
                    ][role]
                )

                gateway = (
                    security_environment[
                        "gateway"
                    ]
                )

                for tool_name in prohibited:

                    decision = (
                        gateway.authorize_tool(
                            session,
                            tool_name
                        )
                    )

                    assert decision[
                        "allowed"
                    ] is False

                    assert decision[
                        "payment_authorized"
                    ] is False

    run_async(scenario())