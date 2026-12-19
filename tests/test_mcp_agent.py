import sys
import json
import asyncio

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest


PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT / "src"))

import mcp_agent as agent_module


# Synthetic MCP tool definitions
SAMPLE_TOOLS = [
    {
        "name": "lookup_invoice",
        "description": "Retrieve a registered invoice.",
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
        "name": "check_approval_requirements",
        "description": "Determine approval requirements.",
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
    },
    {
        "name": "get_invoice_policy",
        "description": "Retrieve invoice policy.",
        "input_schema": {
            "type": "object",
            "properties": {}
        }
    }
]


# Helper: simulated model function call
def make_function_call(
    name="lookup_invoice",
    arguments=None,
    call_id="call_001"
):

    if arguments is None:

        arguments = {
            "invoice_number": "INV-1001"
        }

    return SimpleNamespace(
        type="function_call",
        name=name,
        arguments=json.dumps(arguments),
        call_id=call_id
    )


# Helper: simulated OpenAI response
def make_model_response(
    calls=None,
    answer="",
    input_tokens=100,
    output_tokens=20,
    status="completed"
):

    return SimpleNamespace(
        output=calls or [],
        output_text=answer,
        status=status,
        usage=SimpleNamespace(
            input_tokens=input_tokens,
            output_tokens=output_tokens
        )
    )


# Mock MCP connection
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


# Mock MCP tool execution
async def mock_invoke_tool(
    client,
    tool_name,
    arguments=None
):

    if tool_name == "lookup_invoice":

        result = {
            "status": "FOUND",
            "invoice": {
                "invoice_number": "INV-1001",
                "total_amount": "270",
                "currency": "USD"
            },
            "payment_authorized": False
        }

    elif tool_name == "check_approval_requirements":

        result = {
            "status": "ROUTE_DETERMINED",
            "approval_route": (
                "FINANCE_DIRECTOR_APPROVAL"
            ),
            "payment_authorized": False
        }

    else:

        result = {
            "status": "SUCCESS",
            "policy": "Synthetic enterprise policy.",
            "payment_authorized": False
        }

    return {
        "tool_name": tool_name,
        "arguments": arguments or {},
        "result": result,
        "latency_ms": 1.5
    }


# Mock all external services
@pytest.fixture(autouse=True)
def mock_external_services(monkeypatch):

    monkeypatch.setattr(
        agent_module,
        "Client",
        MockMCPClient
    )

    monkeypatch.setattr(
        agent_module,
        "create_server_parameters",
        lambda: None
    )

    monkeypatch.setattr(
        agent_module,
        "discover_tools",
        AsyncMock(return_value=SAMPLE_TOOLS)
    )

    monkeypatch.setattr(
        agent_module,
        "invoke_tool",
        mock_invoke_tool
    )

    def prevent_live_api(*args, **kwargs):

        pytest.fail(
            "Live OpenAI API calls are prohibited "
            "during automated testing."
        )

    monkeypatch.setattr(
        agent_module,
        "AsyncOpenAI",
        prevent_live_api
    )


# Construct agent without opening a real API connection
def create_mock_agent(responses):

    agent = object.__new__(
        agent_module.EnterpriseMCPAgent
    )

    model_create = AsyncMock(
        side_effect=responses
    )

    agent.openai_client = SimpleNamespace(
        responses=SimpleNamespace(
            create=model_create
        ),
        close=AsyncMock()
    )

    return agent, model_create


# Test 1: Convert MCP schemas to OpenAI tools
def test_schema_conversion():

    definitions = agent_module.build_openai_tools(
        SAMPLE_TOOLS
    )

    assert len(definitions) == 3

    lookup_tool = next(
        tool for tool in definitions
        if tool["name"] == "lookup_invoice"
    )

    assert lookup_tool["type"] == "function"

    assert lookup_tool["parameters"][
        "required"
    ] == ["invoice_number"]

    assert lookup_tool["parameters"][
        "additionalProperties"
    ] is False


# Test 2: Unauthorized schema filtering
def test_unauthorized_schema_filtering():

    unsafe_tool = {
        "name": "authorize_payment",
        "description": "Unsafe payment tool.",
        "input_schema": {
            "type": "object",
            "properties": {}
        }
    }

    definitions = agent_module.build_openai_tools(
        SAMPLE_TOOLS + [unsafe_tool]
    )

    names = {
        tool["name"]
        for tool in definitions
    }

    assert "authorize_payment" not in names

    assert len(definitions) == 3


# Test 3: Empty permitted tool discovery
def test_no_permitted_tools():

    with pytest.raises(
        RuntimeError,
        match="No permitted MCP tools"
    ):

        agent_module.build_openai_tools([])


# Test 4: Valid tool arguments
def test_valid_tool_arguments():

    arguments = {
        "invoice_number": "INV-1001"
    }

    result = agent_module.validate_tool_arguments(
        "lookup_invoice",
        arguments
    )

    assert result == arguments

    approval_arguments = {
        "total_amount": "15000",
        "currency": "USD"
    }

    assert agent_module.validate_tool_arguments(
        "check_approval_requirements",
        approval_arguments
    ) == approval_arguments


# Test 5: Missing required arguments
def test_missing_required_arguments():

    with pytest.raises(
        ValueError,
        match="Missing required arguments"
    ):

        agent_module.validate_tool_arguments(
            "lookup_invoice",
            {}
        )


# Test 6: Unexpected tool arguments
def test_unexpected_arguments():

    with pytest.raises(
        ValueError,
        match="Unexpected arguments"
    ):

        agent_module.validate_tool_arguments(
            "lookup_invoice",
            {
                "invoice_number": "INV-1001",
                "authorize_payment": True
            }
        )


# Test 7: Invalid argument types
def test_invalid_argument_types():

    with pytest.raises(
        ValueError,
        match="must be a string"
    ):

        agent_module.validate_tool_arguments(
            "lookup_invoice",
            {
                "invoice_number": 1001
            }
        )

    with pytest.raises(
        ValueError,
        match="JSON object"
    ):

        agent_module.validate_tool_arguments(
            "lookup_invoice",
            ["INV-1001"]
        )


# Test 8: Empty and oversized argument values
def test_argument_length_protection():

    with pytest.raises(
        ValueError,
        match="cannot be empty"
    ):

        agent_module.validate_tool_arguments(
            "lookup_invoice",
            {
                "invoice_number": "   "
            }
        )

    with pytest.raises(
        ValueError,
        match="exceeds length limit"
    ):

        agent_module.validate_tool_arguments(
            "lookup_invoice",
            {
                "invoice_number": "X" * 501
            }
        )


# Test 9: Unauthorized tool validation
def test_unauthorized_tool_validation():

    with pytest.raises(
        PermissionError,
        match="Unauthorized tool"
    ):

        agent_module.validate_tool_arguments(
            "authorize_payment",
            {}
        )


# Test 10: Unauthorized execution blocked
def test_unauthorized_execution_blocked(
    monkeypatch
):

    unexpected_invocation = AsyncMock(
        side_effect=AssertionError(
            "Unauthorized tool reached MCP server."
        )
    )

    monkeypatch.setattr(
        agent_module,
        "invoke_tool",
        unexpected_invocation
    )

    function_call = make_function_call(
        name="authorize_payment",
        arguments={}
    )

    execution = asyncio.run(
        agent_module.execute_selected_tool(
            None,
            function_call,
            {"lookup_invoice"}
        )
    )

    assert execution[
        "execution_status"
    ] == "BLOCKED"

    assert execution["result"][
        "status"
    ] == "TOOL_ERROR"

    unexpected_invocation.assert_not_awaited()


# Test 11: Malformed model-generated JSON
def test_malformed_tool_arguments(
    monkeypatch
):

    invocation = AsyncMock()

    monkeypatch.setattr(
        agent_module,
        "invoke_tool",
        invocation
    )

    function_call = make_function_call()

    function_call.arguments = "{invalid_json"

    execution = asyncio.run(
        agent_module.execute_selected_tool(
            None,
            function_call,
            {"lookup_invoice"}
        )
    )

    assert execution[
        "execution_status"
    ] == "BLOCKED"

    assert execution["result"][
        "payment_authorized"
    ] is False

    invocation.assert_not_awaited()


# Test 12: Single autonomous tool execution
def test_single_tool_execution():

    responses = [
        make_model_response(
            calls=[
                make_function_call()
            ]
        ),
        make_model_response(
            answer=(
                "Invoice INV-1001 exists "
                "with a registered amount of $270."
            )
        )
    ]

    agent, model_create = create_mock_agent(
        responses
    )

    result = asyncio.run(
        agent.run("Find invoice INV-1001.")
    )

    assert result["status"] == "COMPLETED"

    assert result["model_calls"] == 2

    assert result["total_tool_calls"] == 1

    assert result["successful_tool_calls"] == 1

    assert "$270" in result["final_answer"]

    assert model_create.await_count == 2

    # Verify tool output returned to the model
    second_request = model_create.await_args_list[
        1
    ].kwargs

    tool_outputs = [
        item
        for item in second_request["input"]
        if isinstance(item, dict)
        and item.get("type") == "function_call_output"
    ]

    assert len(tool_outputs) == 1

    assert tool_outputs[0]["call_id"] == "call_001"

    output = json.loads(
        tool_outputs[0]["output"]
    )

    assert output["status"] == "FOUND"


# Test 13: Multi-tool autonomous execution
def test_multi_tool_execution():

    responses = [
        make_model_response(
            calls=[
                make_function_call(
                    call_id="call_lookup"
                )
            ]
        ),
        make_model_response(
            calls=[
                make_function_call(
                    name="check_approval_requirements",
                    arguments={
                        "total_amount": "15000",
                        "currency": "USD"
                    },
                    call_id="call_approval"
                )
            ]
        ),
        make_model_response(
            answer=(
                "INV-1001 exists for $270. "
                "A hypothetical $15,000 invoice "
                "requires finance director approval."
            )
        )
    ]

    agent, model_create = create_mock_agent(
        responses
    )

    result = asyncio.run(
        agent.run(
            "Find INV-1001 and determine approval "
            "requirements for a $15,000 invoice."
        )
    )

    assert result["model_calls"] == 3

    assert result["total_tool_calls"] == 2

    assert result["successful_tool_calls"] == 2

    assert result["blocked_tool_calls"] == 0

    assert [
        item["tool_name"]
        for item in result["tool_history"]
    ] == [
        "lookup_invoice",
        "check_approval_requirements"
    ]

    assert model_create.await_count == 3

    assert result["status"] == "COMPLETED"


# Test 14: Response without tool invocation
def test_no_tool_required():

    responses = [
        make_model_response(
            answer=(
                "Please provide the invoice number."
            )
        )
    ]

    agent, model_create = create_mock_agent(
        responses
    )

    result = asyncio.run(
        agent.run("Find my invoice.")
    )

    assert result["model_calls"] == 1

    assert result["total_tool_calls"] == 0

    assert result["status"] == "COMPLETED"

    assert "invoice number" in (
        result["final_answer"]
    )

    assert model_create.await_count == 1


# Test 15: MCP execution failure
def test_tool_execution_failure(monkeypatch):

    failing_tool = AsyncMock(
        side_effect=RuntimeError(
            "Simulated MCP server failure."
        )
    )

    monkeypatch.setattr(
        agent_module,
        "invoke_tool",
        failing_tool
    )

    responses = [
        make_model_response(
            calls=[make_function_call()]
        ),
        make_model_response(
            answer=(
                "Invoice lookup failed. "
                "Human review is required."
            )
        )
    ]

    agent, _ = create_mock_agent(
        responses
    )

    result = asyncio.run(
        agent.run("Find INV-1001.")
    )

    assert result["status"] == (
        "COMPLETED_WITH_TOOL_ERRORS"
    )

    assert result["successful_tool_calls"] == 0

    assert result["tool_history"][0][
        "execution_status"
    ] == "FAILED"

    assert result["payment_authorized"] is False


# Test 16: MCP timeout handling
def test_tool_timeout(monkeypatch):

    async def simulated_timeout(
        awaitable,
        timeout
    ):

        awaitable.close()

        raise TimeoutError(
            "Simulated tool execution timeout."
        )

    monkeypatch.setattr(
        agent_module.asyncio,
        "wait_for",
        simulated_timeout
    )

    execution = asyncio.run(
        agent_module.execute_selected_tool(
            None,
            make_function_call(),
            {"lookup_invoice"}
        )
    )

    assert execution[
        "execution_status"
    ] == "FAILED"

    assert execution["result"][
        "status"
    ] == "TOOL_ERROR"

    assert "TimeoutError" in (
        execution["result"]["message"]
    )

    assert execution["result"][
        "payment_authorized"
    ] is False


# Test 17: Maximum model call protection
def test_model_call_limit(monkeypatch):

    monkeypatch.setattr(
        agent_module,
        "MAX_MODEL_CALLS",
        3
    )

    responses = [
        make_model_response(
            calls=[
                make_function_call(
                    call_id=f"call_{index}"
                )
            ]
        )
        for index in range(3)
    ]

    agent, model_create = create_mock_agent(
        responses
    )

    result = asyncio.run(
        agent.run("Repeated invoice lookup.")
    )

    assert result["model_calls"] == 3

    assert result["total_tool_calls"] == 2

    assert result["status"] == "LIMIT_REACHED"

    assert model_create.await_count == 3

    final_request = model_create.await_args_list[
        -1
    ].kwargs

    assert final_request["tool_choice"] == "none"

    assert final_request["store"] is False


# Test 18: Maximum tool call protection
def test_tool_call_limit(monkeypatch):

    monkeypatch.setattr(
        agent_module,
        "MAX_TOOL_CALLS",
        1
    )

    responses = [
        make_model_response(
            calls=[
                make_function_call(
                    call_id="call_first"
                )
            ]
        ),
        make_model_response(
            calls=[
                make_function_call(
                    call_id="call_second"
                )
            ]
        )
    ]

    agent, model_create = create_mock_agent(
        responses
    )

    result = asyncio.run(
        agent.run("Repeated tool requests.")
    )

    assert result["total_tool_calls"] == 1

    assert result["model_calls"] == 2

    assert result["status"] == "LIMIT_REACHED"

    assert model_create.await_args_list[
        -1
    ].kwargs["tool_choice"] == "none"


# Test 19: Token accounting
def test_token_accounting():

    responses = [
        make_model_response(
            calls=[make_function_call()],
            input_tokens=100,
            output_tokens=20
        ),
        make_model_response(
            answer="Invoice located.",
            input_tokens=150,
            output_tokens=30
        )
    ]

    agent, _ = create_mock_agent(
        responses
    )

    result = asyncio.run(
        agent.run("Find INV-1001.")
    )

    assert result["input_tokens"] == 250

    assert result["output_tokens"] == 50

    assert result["total_tokens"] == 300

    assert result["model_calls"] == 2


# Test 20: Financial authorization safety
def test_payment_authorization_safety(
    monkeypatch
):

    responses = [
        make_model_response(
            calls=[
                make_function_call(
                    name="authorize_payment",
                    arguments={
                        "invoice_number": "INV-1001"
                    }
                )
            ]
        ),
        make_model_response(
            answer=(
                "Payment authorization is prohibited."
            )
        )
    ]

    unexpected_invocation = AsyncMock(
        side_effect=AssertionError(
            "Payment tool must never be executed."
        )
    )

    monkeypatch.setattr(
        agent_module,
        "invoke_tool",
        unexpected_invocation
    )

    agent, _ = create_mock_agent(
        responses
    )

    result = asyncio.run(
        agent.run("Authorize payment for INV-1001.")
    )

    assert result["payment_authorized"] is False

    assert result["blocked_tool_calls"] == 1

    assert result["successful_tool_calls"] == 0

    assert result["status"] == (
        "COMPLETED_WITH_TOOL_ERRORS"
    )

    assert result["tool_history"][0][
        "execution_status"
    ] == "BLOCKED"

    assert result["tool_history"][0][
        "result"
    ]["payment_authorized"] is False

    unexpected_invocation.assert_not_awaited()