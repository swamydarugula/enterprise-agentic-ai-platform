import json
import sys
import asyncio

from pathlib import Path
from time import perf_counter

from mcp import Client, StdioServerParameters

from mcp.types import (
    TextContent,
    TextResourceContents,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

SERVER_PATH = (
    PROJECT_ROOT / "src" / "mcp_server.py"
)

REPORT_PATH = (
    PROJECT_ROOT / "docs" / "mcp_client_results.json"
)


# Permitted MCP tools
ALLOWED_TOOLS = {
    "validate_invoice",
    "check_approval_requirements",
    "lookup_invoice",
    "get_invoice_policy"
}


# Configure local MCP server subprocess
def create_server_parameters():

    if not SERVER_PATH.is_file():

        raise FileNotFoundError(
            "MCP server file was not found."
        )

    return StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_PATH)]
    )


# Discover available MCP tools
async def discover_tools(client):

    tools = []

    cursor = None

    while True:

        response = await client.list_tools(
            cursor=cursor
        )

        for tool in response.tools:

            tools.append(
                {
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.input_schema
                }
            )

        cursor = response.next_cursor

        if cursor is None:

            break

    return tools


# Discover available MCP resources
async def discover_resources(client):

    resources = []

    cursor = None

    while True:

        response = await client.list_resources(
            cursor=cursor
        )

        for resource in response.resources:

            resources.append(
                {
                    "name": resource.name,
                    "uri": str(resource.uri),
                    "description": resource.description
                }
            )

        cursor = response.next_cursor

        if cursor is None:

            break

    return resources


# Discover available MCP prompts
async def discover_prompts(client):

    prompts = []

    cursor = None

    while True:

        response = await client.list_prompts(
            cursor=cursor
        )

        for prompt in response.prompts:

            prompts.append(
                {
                    "name": prompt.name,
                    "description": prompt.description,
                    "arguments": [
                        argument.model_dump(mode="json")
                        for argument in (
                            prompt.arguments or []
                        )
                    ]
                }
            )

        cursor = response.next_cursor

        if cursor is None:

            break

    return prompts


# Parse structured MCP tool responses
def parse_tool_result(result):

    if result.is_error:

        messages = [
            block.text
            for block in result.content
            if isinstance(block, TextContent)
        ]

        raise RuntimeError(
            "MCP tool execution failed: "
            + " ".join(messages)
        )

    structured = result.structured_content

    if isinstance(structured, dict):

        # Some structured responses wrap the result
        # inside a top-level result property
        if isinstance(
            structured.get("result"),
            dict
        ):

            return structured["result"]

        if "status" in structured:

            return structured

    # Fallback to JSON text content
    for block in result.content:

        if isinstance(block, TextContent):

            try:

                parsed = json.loads(
                    block.text
                )

                if isinstance(parsed, dict):

                    if isinstance(
                        parsed.get("result"),
                        dict
                    ):

                        return parsed["result"]

                    return parsed

            except json.JSONDecodeError:

                continue

    raise ValueError(
        "MCP tool did not return a structured response."
    )


# Execute permitted MCP tool
async def invoke_tool(
    client,
    tool_name,
    arguments=None
):

    if tool_name not in ALLOWED_TOOLS:

        raise PermissionError(
            f"Unauthorized MCP tool: {tool_name}"
        )

    if arguments is None:

        arguments = {}

    start_time = perf_counter()

    response = await client.call_tool(
        tool_name,
        arguments
    )

    result = parse_tool_result(response)

    elapsed_ms = round(
        (perf_counter() - start_time) * 1000,
        2
    )

    # Enforce financial authorization safety
    if result.get("payment_authorized") is not False:

        raise RuntimeError(
            "MCP response violated financial safety policy."
        )

    return {
        "tool_name": tool_name,
        "arguments": arguments,
        "result": result,
        "latency_ms": elapsed_ms
    }


# Retrieve enterprise policy resource
async def read_policy_resource(
    client,
    resource_uri
):

    if (
        str(resource_uri)
        != "enterprise://policies/invoice"
    ):

        raise PermissionError(
            "Unauthorized MCP resource."
        )

    response = await client.read_resource(
        resource_uri
    )

    contents = [
        item.text
        for item in response.contents
        if isinstance(
            item,
            TextResourceContents
        )
    ]

    policy_text = "\n".join(contents)

    if not policy_text.strip():

        raise ValueError(
            "MCP policy resource returned no content."
        )

    return policy_text


# Retrieve reusable invoice review prompt
async def retrieve_review_prompt(
    client,
    invoice_number
):

    response = await client.get_prompt(
        "invoice_review_prompt",
        {
            "invoice_number": invoice_number
        }
    )

    messages = []

    for message in response.messages:

        if isinstance(
            message.content,
            TextContent
        ):

            messages.append(
                {
                    "role": message.role,
                    "text": message.content.text
                }
            )

    if not messages:

        raise ValueError(
            "MCP prompt returned no messages."
        )

    return messages


# Display individual tool execution
def print_tool_execution(execution):

    print(
        f"\n[TOOL] {execution['tool_name']}"
    )

    print(
        json.dumps(
            execution["result"],
            indent=4
        )
    )

    print(
        f"Latency: {execution['latency_ms']} ms"
    )


# Main MCP integration demonstration
async def main():

    print("=" * 60)

    print("ENTERPRISE AGENTIC AI PLATFORM")

    print("Level 4: MCP Client Integration")

    print("=" * 60)

    server_parameters = (
        create_server_parameters()
    )

    print("\n[PHASE 1] Connecting to MCP server")

    print(f"Python executable: {sys.executable}")

    print(f"Server path: {SERVER_PATH}")

    connection_start = perf_counter()

    async with Client(
        server_parameters
    ) as client:

        connection_ms = round(
            (
                perf_counter()
                - connection_start
            ) * 1000,
            2
        )

        server_info = client.server_info

        server_name = (
            server_info.name
            if server_info is not None
            else "Not reported"
        )

        protocol_version = str(
            client.protocol_version
        )

        print("\nConnection: SUCCESSFUL")

        print(f"Server: {server_name}")

        print(
            f"Protocol version: {protocol_version}"
        )

        print(
            f"Connection latency: {connection_ms} ms"
        )

        # PHASE 2: Dynamic discovery
        print(
            "\n[PHASE 2] Discovering MCP capabilities"
        )

        tools = await discover_tools(client)

        resources = await discover_resources(
            client
        )

        prompts = await discover_prompts(
            client
        )

        discovered_tool_names = {
            tool["name"]
            for tool in tools
        }

        print("\nDiscovered tools:")

        for tool in tools:

            print(f"\n- {tool['name']}")

            print(
                json.dumps(
                    tool["input_schema"],
                    indent=4
                )
            )

        print("\nDiscovered resources:")

        for resource in resources:

            print(f"- {resource['uri']}")

        print("\nDiscovered prompts:")

        for prompt in prompts:

            print(f"- {prompt['name']}")

        assert discovered_tool_names == (
            ALLOWED_TOOLS
        )

        assert len(resources) == 1

        assert len(prompts) == 1

        # PHASE 3: Actual MCP tool invocations
        print(
            "\n[PHASE 3] Executing remote MCP tools"
        )

        valid_invoice = {
            "invoice_number": "INV-1001",
            "vendor_name": (
                "Example Office Supplies LLC"
            ),
            "invoice_date": "2026-12-02",
            "due_date": "2027-01-01",
            "currency": "USD",
            "subtotal": "250.00",
            "tax": "20.00",
            "total_amount": "270.00"
        }

        invalid_invoice = {
            **valid_invoice,
            "invoice_number": "INV-1002",
            "total_amount": "999.00"
        }

        executions = []

        # Invocation 1: Valid invoice
        validation = await invoke_tool(
            client,
            "validate_invoice",
            valid_invoice
        )

        executions.append(validation)

        print_tool_execution(validation)

        # Invocation 2: Invalid invoice
        invalid_validation = await invoke_tool(
            client,
            "validate_invoice",
            invalid_invoice
        )

        executions.append(
            invalid_validation
        )

        print_tool_execution(
            invalid_validation
        )

        # Invocation 3: Standard approval route
        standard_approval = await invoke_tool(
            client,
            "check_approval_requirements",
            {
                "total_amount": "270.00",
                "currency": "USD"
            }
        )

        executions.append(
            standard_approval
        )

        print_tool_execution(
            standard_approval
        )

        # Invocation 4: Manager approval
        manager_approval = await invoke_tool(
            client,
            "check_approval_requirements",
            {
                "total_amount": "5000.00",
                "currency": "USD"
            }
        )

        executions.append(
            manager_approval
        )

        print_tool_execution(
            manager_approval
        )

        # Invocation 5: Finance director approval
        director_approval = await invoke_tool(
            client,
            "check_approval_requirements",
            {
                "total_amount": "15000.00",
                "currency": "USD"
            }
        )

        executions.append(
            director_approval
        )

        print_tool_execution(
            director_approval
        )

        # Invocation 6: Read-only registry lookup
        registry_lookup = await invoke_tool(
            client,
            "lookup_invoice",
            {
                "invoice_number": "INV-1001"
            }
        )

        executions.append(
            registry_lookup
        )

        print_tool_execution(
            registry_lookup
        )

        # Invocation 7: Policy retrieval
        policy_result = await invoke_tool(
            client,
            "get_invoice_policy"
        )

        executions.append(policy_result)

        print(
            "\n[TOOL] get_invoice_policy"
        )

        print(
            "Status:",
            policy_result["result"]["status"]
        )

        # PHASE 4: MCP resource access
        print(
            "\n[PHASE 4] Reading MCP policy resource"
        )

        listed_resources = (
            await client.list_resources()
        )

        policy_uri = next(
            resource.uri
            for resource in listed_resources.resources
            if str(resource.uri)
            == "enterprise://policies/invoice"
        )

        policy_text = await read_policy_resource(
            client,
            policy_uri
        )

        print(
            "Policy resource retrieved successfully."
        )

        print(
            f"Policy characters: {len(policy_text)}"
        )

        # PHASE 5: MCP prompt retrieval
        print(
            "\n[PHASE 5] Retrieving MCP prompt"
        )

        review_prompt = (
            await retrieve_review_prompt(
                client,
                "INV-1001"
            )
        )

        print(
            json.dumps(
                review_prompt,
                indent=4
            )
        )

        # PHASE 6: Verify business results
        print(
            "\n[PHASE 6] Verifying integration results"
        )

        assert validation["result"][
            "status"
        ] == "PASSED"

        assert invalid_validation["result"][
            "status"
        ] == "REQUIRES_REVIEW"

        assert standard_approval["result"][
            "approval_route"
        ] == "CONDITIONAL_AUTO_APPROVAL"

        assert manager_approval["result"][
            "approval_route"
        ] == "MANAGER_APPROVAL"

        assert director_approval["result"][
            "approval_route"
        ] == "FINANCE_DIRECTOR_APPROVAL"

        assert registry_lookup["result"][
            "status"
        ] in {
            "FOUND",
            "NOT_FOUND",
            "REGISTRY_UNAVAILABLE"
        }

        assert policy_result["result"][
            "status"
        ] == "SUCCESS"

        assert policy_text == policy_result[
            "result"
        ]["policy"]

        assert any(
            "INV-1001" in message["text"]
            for message in review_prompt
        )

        # Test client-side unauthorized tool protection
        unauthorized_tool_blocked = False

        try:

            await invoke_tool(
                client,
                "authorize_payment",
                {}
            )

        except PermissionError:

            unauthorized_tool_blocked = True

        assert unauthorized_tool_blocked

        assert all(
            execution["result"][
                "payment_authorized"
            ] is False

            for execution in executions
        )

        average_latency_ms = round(
            sum(
                execution["latency_ms"]
                for execution in executions
            ) / len(executions),
            2
        )

        report = {
            "server_name": server_name,
            "protocol_version": protocol_version,
            "transport": "stdio",
            "connection_latency_ms": connection_ms,
            "discovered_tools": tools,
            "discovered_resources": resources,
            "discovered_prompts": prompts,
            "tool_executions": executions,
            "policy_resource": policy_text,
            "review_prompt": review_prompt,
            "total_tool_invocations": len(executions),
            "average_tool_latency_ms": (
                average_latency_ms
            ),
            "unauthorized_tool_blocked": (
                unauthorized_tool_blocked
            ),
            "payment_authorized": False,
            "integration_status": "SUCCESSFUL"
        }

    # MCP connection and subprocess are now closed
    print("\nMCP session closed successfully.")

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_PATH.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\n" + "=" * 60)

    print("MCP CLIENT INTEGRATION SUMMARY")

    print("=" * 60)

    print("Server connection: SUCCESSFUL")

    print(f"Server name: {server_name}")

    print(f"Protocol version: {protocol_version}")

    print("Transport: STDIO")

    print("Discovered tools:", len(tools))

    print("Discovered resources:", len(resources))

    print("Discovered prompts:", len(prompts))

    print(
        "Successful tool invocations:",
        len(executions)
    )

    print("Invoice validation: PASSED")

    print("Invalid invoice protection: PASSED")

    print("Approval routing: PASSED")

    print(
        "Registry lookup:",
        registry_lookup["result"]["status"]
    )

    print("Policy resource retrieval: PASSED")

    print("Prompt retrieval: PASSED")

    print(
        "Unauthorized tool blocked:",
        unauthorized_tool_blocked
    )

    print(
        "Average tool latency:",
        f"{average_latency_ms} ms"
    )

    print(
        "Connection latency:",
        f"{connection_ms} ms"
    )

    print("Session cleanup: SUCCESSFUL")

    print("Payment authorized: False")

    print("MCP integration: SUCCESSFUL")

    print(f"\nReport saved to: {REPORT_PATH}")


if __name__ == "__main__":

    asyncio.run(main())