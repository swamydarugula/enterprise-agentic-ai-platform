import json
import asyncio

from pathlib import Path
from typing import TypedDict
from uuid import uuid4
from time import perf_counter
from datetime import datetime, timezone

from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.checkpoint.sqlite import SqliteSaver

from mcp_agent import EnterpriseMCPAgent
from rag_engine import RAGEngine

from resilient_supervisor import (
    build_resilient_workflow,
    recover_workflow
)

from persistent_supervisor import (
    create_thread_config,
    start_workflow
)

from human_review_workflow import (
    get_pending_review,
    submit_human_review
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHECKPOINT_DATABASE = (
    PROJECT_ROOT / "data" / "enterprise_mcp_checkpoints.db"
)

INVOICE_CHECKPOINT_DATABASE = (
    PROJECT_ROOT / "data" / "enterprise_invoice_checkpoints.db"
)

REGISTRY_DATABASE = (
    PROJECT_ROOT / "data" / "resilient_registry.db"
)

REPORT_PATH = (
    PROJECT_ROOT / "docs" / "enterprise_mcp_supervisor_results.json"
)

MAX_QUERY_LENGTH = 2000


# Unified enterprise workflow state
class EnterpriseMCPState(TypedDict, total=False):

    request_id: str
    request_type: str
    user_query: str
    pdf_path: str

    selected_agent: str
    routing_reason: str

    agent_result: dict
    final_answer: str

    status: str
    review_required: bool
    human_review: dict

    model_calls: int
    tool_calls: int
    total_tokens: int

    execution_trace: list[str]
    payment_authorized: bool


# Validate incoming request
def validate_request(
    request_type,
    user_query="",
    pdf_path=""
):

    request_type = request_type.strip().upper()

    if request_type not in {
        "AUTO",
        "MCP",
        "POLICY",
        "INVOICE"
    }:

        raise ValueError(
            "Unsupported enterprise request type."
        )

    user_query = user_query.strip()

    if len(user_query) > MAX_QUERY_LENGTH:

        raise ValueError(
            "Query exceeds the permitted length."
        )

    if request_type == "INVOICE":

        if not pdf_path:

            raise ValueError(
                "Invoice PDF path is required."
            )

        if not Path(pdf_path).is_file():

            raise FileNotFoundError(
                "Invoice PDF was not found."
            )

    elif not user_query:

        raise ValueError(
            "A user query is required."
        )

    return {
        "request_type": request_type,
        "user_query": user_query,
        "pdf_path": str(pdf_path)
    }


# Deterministic enterprise request routing
def classify_request(state):

    request_type = state["request_type"]

    query = state.get(
        "user_query", ""
    ).lower()

    if request_type == "INVOICE":

        return (
            "invoice_agent",
            "Explicit invoice processing request."
        )

    if request_type == "MCP":

        return (
            "mcp_agent",
            "Explicit enterprise tool request."
        )

    if request_type == "POLICY":

        return (
            "rag_agent",
            "Explicit financial policy request."
        )

    # Automatic routing for read-only questions
    tool_indicators = (
        "inv-",
        "lookup",
        "look up",
        "registered",
        "database",
        "does invoice",
        "validate",
        "approval",
        "amount",
        "duplicate",
        "$"
    )

    if any(
        indicator in query
        for indicator in tool_indicators
    ):

        return (
            "mcp_agent",
            "Query requires enterprise tool evidence."
        )

    policy_indicators = (
        "policy",
        "policies",
        "payment terms",
        "requirements",
        "supported currencies",
        "financial rules"
    )

    if any(
        indicator in query
        for indicator in policy_indicators
    ):

        return (
            "rag_agent",
            "Query requires financial policy knowledge."
        )

    return (
        "mcp_agent",
        "Default read-only enterprise analysis route."
    )


# Enterprise supervisor routing node
def supervisor_node(state):

    agent, reason = classify_request(state)

    return {
        "selected_agent": agent,
        "routing_reason": reason,
        "status": "ROUTED",
        "payment_authorized": False,
        "execution_trace": state.get(
            "execution_trace", []
        ) + [
            f"Supervisor delegated to {agent}"
        ]
    }


def route_supervisor(state):

    return state["selected_agent"]


# Standard specialist failure response
def specialist_failure(state, agent, error):

    return {
        "status": "REQUIRES_REVIEW",
        "review_required": True,
        "final_answer": (
            f"{agent} could not complete the request. "
            "Human investigation is required."
        ),
        "agent_result": {
            "error_type": type(error).__name__,
            "payment_authorized": False
        },
        "payment_authorized": False,
        "execution_trace": state.get(
            "execution_trace", []
        ) + [
            f"{agent} execution failed"
        ]
    }


# Autonomous MCP specialist
async def mcp_specialist_node(state):

    agent = None

    try:

        agent = EnterpriseMCPAgent()

        result = await agent.run(
            state["user_query"]
        )

        if result.get("payment_authorized") is not False:

            raise RuntimeError(
                "Financial safety invariant violated."
            )

        review_required = (
            result.get("status") != "COMPLETED"
        )

        # Detect unresolved enterprise tool results
        exception_statuses = {
            "TOOL_ERROR",
            "REQUIRES_REVIEW",
            "REGISTRY_UNAVAILABLE",
            "REGISTRY_ERROR",
            "POLICY_UNAVAILABLE",
            "INVALID_REQUEST"
        }

        for execution in result.get(
            "tool_history", []
        ):

            tool_result = execution.get(
                "result", {}
            )

            if (
                tool_result.get("status")
                in exception_statuses
                or tool_result.get("approval_route")
                == "HUMAN_REVIEW"
            ):

                review_required = True

        return {
            "agent_result": result,
            "final_answer": result["final_answer"],
            "model_calls": result["model_calls"],
            "tool_calls": result["total_tool_calls"],
            "total_tokens": result["total_tokens"],
            "review_required": review_required,
            "status": (
                "REQUIRES_REVIEW"
                if review_required
                else "ANALYSIS_COMPLETED"
            ),
            "payment_authorized": False,
            "execution_trace": state.get(
                "execution_trace", []
            ) + [
                "Autonomous MCP analysis completed"
            ]
        }

    except Exception as error:

        return specialist_failure(
            state,
            "MCP specialist",
            error
        )

    finally:

        if agent is not None:

            await agent.close()


# Hybrid RAG specialist
async def rag_specialist_node(state):

    def execute_rag():

        engine = RAGEngine()

        return engine.generate_answer(
            state["user_query"]
        )

    try:

        answer = await asyncio.to_thread(
            execute_rag
        )

        if not answer.strip():

            raise ValueError(
                "Empty policy response."
            )

        return {
            "agent_result": {
                "source": "Hybrid RAG Engine",
                "answer": answer,
                "payment_authorized": False
            },
            "final_answer": answer,
            "model_calls": 1,
            "review_required": False,
            "status": "ANALYSIS_COMPLETED",
            "payment_authorized": False,
            "execution_trace": state.get(
                "execution_trace", []
            ) + [
                "Hybrid RAG policy analysis completed"
            ]
        }

    except Exception as error:

        return specialist_failure(
            state,
            "Hybrid RAG specialist",
            error
        )


# Stable child invoice workflow identity
def create_invoice_config(request_id):

    return create_thread_config(
        f"invoice:{request_id}"
    )


# Run or restore existing resilient invoice workflow
def execute_invoice_workflow(state):

    config = create_invoice_config(
        state["request_id"]
    )

    INVOICE_CHECKPOINT_DATABASE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with SqliteSaver.from_conn_string(
        str(INVOICE_CHECKPOINT_DATABASE)
    ) as checkpointer:

        app = build_resilient_workflow(
            checkpointer,
            db_path=REGISTRY_DATABASE
        )

        snapshot = app.get_state(config)

        if snapshot.values:

            recover_workflow(
                app,
                config
            )

        else:

            start_workflow(
                app,
                state["pdf_path"],
                config
            )

        pending = get_pending_review(
            app,
            config
        )

        snapshot = app.get_state(config)

        return {
            "child_thread_id": config[
                "configurable"
            ]["thread_id"],
            "pending_review": pending,
            "invoice_state": snapshot.values,
            "payment_authorized": False
        }


# Resilient invoice specialist
async def invoice_specialist_node(state):

    try:

        result = await asyncio.to_thread(
            execute_invoice_workflow,
            state
        )

        pending_review = result[
            "pending_review"
        ]

        invoice_state = result[
            "invoice_state"
        ]

        if invoice_state.get(
            "payment_authorized"
        ) is not False:

            raise RuntimeError(
                "Financial safety invariant violated."
            )

        return {
            "agent_result": result,
            "final_answer": invoice_state.get(
                "authoritative_decision",
                "Invoice processing requires human review."
            ),
            "review_required": (
                pending_review is not None
                or invoice_state.get("status")
                != "HUMAN_REVIEW_APPROVED"
            ),
            "status": (
                "REQUIRES_REVIEW"
                if pending_review is not None
                else "ANALYSIS_COMPLETED"
            ),
            "payment_authorized": False,
            "execution_trace": state.get(
                "execution_trace", []
            ) + [
                "Resilient invoice specialist executed"
            ]
        }

    except Exception as error:

        return specialist_failure(
            state,
            "Invoice specialist",
            error
        )


# Route completed specialist execution
def route_specialist_result(state):

    if state.get("review_required"):

        return "human_review"

    return "final_report"


# Validate human oversight response
def validate_review_response(response):

    if not isinstance(response, dict):

        raise ValueError(
            "Human review must be a dictionary."
        )

    reviewer = response.get("reviewer")

    decision = response.get("decision")

    comments = response.get("comments")

    for value in (
        reviewer,
        decision,
        comments
    ):

        if not isinstance(value, str):

            raise ValueError(
                "Review fields must be strings."
            )

        if not value.strip():

            raise ValueError(
                "All review fields are required."
            )

    decision = decision.strip().upper()

    if decision not in {
        "APPROVE",
        "REJECT",
        "INVESTIGATE"
    }:

        raise ValueError(
            "Invalid human review decision."
        )

    return {
        "reviewer": reviewer.strip()[:200],
        "decision": decision,
        "comments": comments.strip()[:2000]
    }


# Resume nested invoice workflow
def complete_invoice_review(state, review):

    config = create_invoice_config(
        state["request_id"]
    )

    with SqliteSaver.from_conn_string(
        str(INVOICE_CHECKPOINT_DATABASE)
    ) as checkpointer:

        app = build_resilient_workflow(
            checkpointer,
            db_path=REGISTRY_DATABASE
        )

        snapshot = app.get_state(config)

        pending = get_pending_review(
            app,
            config
        )

        if pending is not None:

            return submit_human_review(
                app,
                config,
                review
            )

        # Return a previously completed review
        # without submitting the human decision again.
        if not snapshot.next:

            existing = snapshot.values.get(
                "human_review", {}
            )

            if (
                existing.get("requested_decision")
                == review["decision"]
                and existing.get("reviewer")
                == review["reviewer"]
                and existing.get("comments")
                == review["comments"]
            ):

                return snapshot.values

            raise RuntimeError(
                "Existing invoice review does not "
                "match the submitted decision."
            )

        raise RuntimeError(
            "Invoice workflow has no pending review."
        )


# Persistent human oversight node
async def human_review_node(state):

    agent_result = state.get(
        "agent_result", {}
    )

    pending_invoice_review = (
        agent_result.get("pending_review")
    )

    allowed_decisions = [
        "REJECT",
        "INVESTIGATE"
    ]

    if (
        state.get("selected_agent")
        == "invoice_agent"
        and isinstance(
            pending_invoice_review,
            dict
        )
        and pending_invoice_review.get(
            "approval_permitted"
        ) is True
    ):

        allowed_decisions.insert(
            0,
            "APPROVE"
        )

    review_request = {
        "message": "Enterprise human review required.",
        "request_id": state["request_id"],
        "selected_agent": state["selected_agent"],
        "analysis": state.get("final_answer"),
        "invoice_review": pending_invoice_review,
        "allowed_decisions": allowed_decisions,
        "payment_authorized": False
    }

    response = interrupt(
        review_request
    )

    review = validate_review_response(
        response
    )

    effective_decision = review["decision"]

    if effective_decision not in allowed_decisions:

        effective_decision = "INVESTIGATE"

    if (
        state.get("selected_agent")
        == "invoice_agent"
        and pending_invoice_review is not None
    ):

        try:

            child_result = await asyncio.to_thread(
                complete_invoice_review,
                state,
                {
                    **review,
                    "decision": effective_decision
                }
            )

            if child_result.get(
                "payment_authorized"
            ) is not False:

                raise RuntimeError(
                    "Financial safety invariant violated."
                )

            effective_decision = child_result.get(
                "human_review", {}
            ).get(
                "effective_decision",
                "INVESTIGATE"
            )

            agent_result = {
                **agent_result,
                "pending_review": None,
                "invoice_state": child_result
            }

        except Exception:

            effective_decision = "INVESTIGATE"

    status_mapping = {
        "APPROVE": "HUMAN_REVIEW_APPROVED",
        "REJECT": "HUMAN_REVIEW_REJECTED",
        "INVESTIGATE": "HUMAN_INVESTIGATION_REQUIRED"
    }

    final_status = status_mapping.get(
        effective_decision,
        "HUMAN_INVESTIGATION_REQUIRED"
    )

    return {
        "human_review": {
            "requested_decision": review["decision"],
            "effective_decision": effective_decision,
            "reviewer": review["reviewer"],
            "comments": review["comments"],
            "reviewed_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "reviewer_authenticated": False,
            "payment_authorized": False
        },
        "agent_result": agent_result,
        "review_required": (
            effective_decision != "APPROVE"
        ),
        "status": final_status,
        "payment_authorized": False,
        "execution_trace": state.get(
            "execution_trace", []
        ) + [
            f"Human decision: {effective_decision}"
        ]
    }


# Unified final reporting
def final_report_node(state):

    status = state.get(
        "status",
        "REQUIRES_REVIEW"
    )

    if status == "ANALYSIS_COMPLETED":

        status = "COMPLETED"

    answer = state.get(
        "final_answer", ""
    )

    if state.get("human_review"):

        decision = state[
            "human_review"
        ]["effective_decision"]

        answer += (
            f"\nHuman review decision: {decision}."
        )

    answer += (
        "\nNo payment has been authorized."
    )

    return {
        "status": status,
        "final_answer": answer,
        "payment_authorized": False,
        "execution_trace": state.get(
            "execution_trace", []
        ) + [
            "Enterprise supervisor execution completed"
        ]
    }


# Construct unified LangGraph workflow
def build_enterprise_mcp_workflow(
    checkpointer
):

    workflow = StateGraph(
        EnterpriseMCPState
    )

    workflow.add_node(
        "supervisor",
        supervisor_node
    )

    workflow.add_node(
        "mcp_agent",
        mcp_specialist_node
    )

    workflow.add_node(
        "rag_agent",
        rag_specialist_node
    )

    workflow.add_node(
        "invoice_agent",
        invoice_specialist_node
    )

    workflow.add_node(
        "human_review",
        human_review_node
    )

    workflow.add_node(
        "final_report",
        final_report_node
    )

    workflow.add_edge(
        START,
        "supervisor"
    )

    workflow.add_conditional_edges(
        "supervisor",
        route_supervisor,
        {
            "mcp_agent": "mcp_agent",
            "rag_agent": "rag_agent",
            "invoice_agent": "invoice_agent"
        }
    )

    for node in (
        "mcp_agent",
        "rag_agent",
        "invoice_agent"
    ):

        workflow.add_conditional_edges(
            node,
            route_specialist_result,
            {
                "human_review": "human_review",
                "final_report": "final_report"
            }
        )

    workflow.add_edge(
        "human_review",
        "final_report"
    )

    workflow.add_edge(
        "final_report",
        END
    )

    return workflow.compile(
        checkpointer=checkpointer
    )


# Retrieve pending enterprise review
async def get_enterprise_pending_review(
    app,
    config
):

    snapshot = await app.aget_state(
        config
    )

    for task in snapshot.tasks:

        for pending in task.interrupts:

            return pending.value

    return None


# Start unified enterprise request
async def start_enterprise_request(
    app,
    config,
    request_type,
    user_query="",
    pdf_path=""
):

    snapshot = await app.aget_state(
        config
    )

    if snapshot.values:

        raise ValueError(
            "Workflow thread already exists."
        )

    request = validate_request(
        request_type,
        user_query,
        pdf_path
    )

    initial_state = {
        **request,
        "request_id": config[
            "configurable"
        ]["thread_id"],
        "execution_trace": [],
        "status": "INITIALIZED",
        "review_required": False,
        "payment_authorized": False
    }

    return await app.ainvoke(
        initial_state,
        config,
        durability="sync"
    )


# Resume enterprise human review
async def submit_enterprise_review(
    app,
    config,
    review
):

    pending = await get_enterprise_pending_review(
        app,
        config
    )

    if pending is None:

        raise ValueError(
            "No pending enterprise review."
        )

    review = validate_review_response(
        review
    )

    return await app.ainvoke(
        Command(resume=review),
        config,
        durability="sync"
    )


# Collect actual reviewer decision
def collect_review():

    while True:

        review = {
            "reviewer": input(
                "Reviewer name: "
            ),
            "decision": input(
                "Decision: "
            ),
            "comments": input(
                "Comments: "
            )
        }

        try:

            return validate_review_response(
                review
            )

        except ValueError as error:

            print(error)


# Main unified supervisor demonstration
async def main():

    print("=" * 60)

    print("ENTERPRISE AGENTIC AI PLATFORM")

    print("Level 4: Unified MCP Supervisor")

    print("=" * 60)

    print("\nAvailable request modes:")

    print("1. Autonomous enterprise analysis")

    print("2. Financial policy analysis")

    print("3. Invoice processing")

    choice = input(
        "\nSelect mode [1/2/3]: "
    ).strip() or "1"

    pdf_path = ""

    if choice == "1":

        request_type = "AUTO"

        default_query = (
            "Check whether invoice INV-1001 exists "
            "and report its registered amount. "
            "Separately determine the approval route "
            "for a hypothetical USD 15000 invoice."
        )

        user_query = input(
            "\nEnter question or press Enter for demo: "
        ).strip() or default_query

    elif choice == "2":

        request_type = "POLICY"

        user_query = input(
            "\nEnter policy question: "
        ).strip() or (
            "What are the standard invoice payment terms?"
        )

    elif choice == "3":

        request_type = "INVOICE"

        user_query = ""

        pdf_path = str(
            PROJECT_ROOT
            / "data"
            / "sample_invoice.pdf"
        )

    else:

        raise ValueError(
            "Invalid demonstration mode."
        )

    CHECKPOINT_DATABASE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    thread_id = str(uuid4())

    config = {
        "configurable": {
            "thread_id": thread_id
        },
        "recursion_limit": 30
    }

    start_time = perf_counter()

    # Start asynchronous persistent workflow
    async with AsyncSqliteSaver.from_conn_string(
        str(CHECKPOINT_DATABASE)
    ) as checkpointer:

        app = build_enterprise_mcp_workflow(
            checkpointer
        )

        result = await start_enterprise_request(
            app,
            config,
            request_type,
            user_query,
            pdf_path
        )

        pending = await get_enterprise_pending_review(
            app,
            config
        )

    # Restore workflow only when review is needed
    if pending is not None:

        print("\n[HUMAN REVIEW REQUIRED]")

        print(
            json.dumps(
                pending,
                indent=4,
                default=str
            )
        )

        print(
            "\nAllowed decisions:",
            pending["allowed_decisions"]
        )

        review = await asyncio.to_thread(
            collect_review
        )

        async with AsyncSqliteSaver.from_conn_string(
            str(CHECKPOINT_DATABASE)
        ) as checkpointer:

            app = build_enterprise_mcp_workflow(
                checkpointer
            )

            result = await submit_enterprise_review(
                app,
                config,
                review
            )

    # Retrieve final saved state and checkpoint history
    async with AsyncSqliteSaver.from_conn_string(
        str(CHECKPOINT_DATABASE)
    ) as checkpointer:

        app = build_enterprise_mcp_workflow(
            checkpointer
        )

        snapshot = await app.aget_state(
            config
        )

        result = snapshot.values

        history = []

        async for checkpoint in app.aget_state_history(
            config
        ):

            history.append(
                {
                    "checkpoint_id": checkpoint.config.get(
                        "configurable", {}
                    ).get("checkpoint_id"),
                    "status": checkpoint.values.get(
                        "status"
                    ),
                    "next_nodes": list(
                        checkpoint.next
                    ),
                    "created_at": checkpoint.created_at
                }
            )

        assert not snapshot.next

    assert result[
        "payment_authorized"
    ] is False

    elapsed_ms = round(
        (perf_counter() - start_time) * 1000,
        2
    )

    report = {
        "thread_id": thread_id,
        "execution_latency_ms": elapsed_ms,
        "final_result": result,
        "checkpoint_history": history
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_PATH.write_text(
        json.dumps(
            report,
            indent=4,
            default=str
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 60)

    print("ENTERPRISE SUPERVISOR RESPONSE")

    print("=" * 60)

    print(
        result.get("final_answer")
    )

    print("\n" + "=" * 60)

    print("ENTERPRISE MCP SUPERVISOR SUMMARY")

    print("=" * 60)

    print("Thread ID:", thread_id)

    print(
        "Request type:",
        result.get("request_type")
    )

    print(
        "Selected agent:",
        result.get("selected_agent")
    )

    print(
        "Routing reason:",
        result.get("routing_reason")
    )

    print(
        "Model calls:",
        result.get("model_calls", "Not tracked")
    )

    print(
        "Tool calls:",
        result.get("tool_calls", "Not tracked")
    )

    print(
        "Total tokens:",
        result.get("total_tokens", "Not tracked")
    )

    print(
        "Saved checkpoints:",
        len(history)
    )

    print(
        "Review required:",
        result.get("review_required")
    )

    print(
        "Final status:",
        result.get("status")
    )

    print(
        "Execution latency:",
        f"{elapsed_ms} ms"
    )

    print("Payment authorized: False")

    print(f"\nReport saved to: {REPORT_PATH}")


if __name__ == "__main__":

    asyncio.run(main())