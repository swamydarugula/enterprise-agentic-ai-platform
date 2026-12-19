import json
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from langgraph.graph import StateGraph, START, END

from supervisor_agent import (
    SupervisorState,
    extraction_agent,
    validation_agent,
    knowledge_agent,
    compliance_agent,
    human_review_agent,
)

from agent_workflow import report_node


PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")


# Extended intelligent supervisor state
class IntelligentState(SupervisorState, total=False):

    routing_history: list[dict]


# Determine permitted actions using safety rules
def get_allowed_actions(state):

    if state.get("status") in [
        "EXTRACTION_FAILED",
        "REQUIRES_REVIEW"
    ]:
        return ["human_review"]

    if not state.get("invoice"):
        return ["extract"]

    if not state.get("validation"):
        return ["validate"]

    if state["validation"].get("status") != "PASSED":
        return ["human_review"]

    if state.get("approval_route") == "HUMAN_REVIEW":
        return ["human_review"]

    if (
        not state.get("recommendation")
        and not state.get("approval_route")
    ):
        return [
            "knowledge",
            "compliance",
            "human_review"
        ]

    if not state.get("recommendation"):
        return ["knowledge"]

    if not state.get("approval_route"):
        return ["compliance"]

    return ["report"]


# LLM-driven task selection
def select_action_with_llm(state, allowed_actions):

    client = OpenAI()

    invoice = state.get("invoice", {})

    workflow_summary = {
        "invoice_amount": invoice.get("total_amount"),
        "currency": invoice.get("currency"),
        "validation_status": state.get(
            "validation", {}
        ).get("status"),
        "allowed_actions": allowed_actions
    }

    instructions = """
You are an enterprise invoice workflow supervisor.

Select the most appropriate next action from the
provided allowed_actions list.

Agent responsibilities:

knowledge:
Retrieve company policies and generate a grounded
recommendation.

compliance:
Evaluate deterministic approval thresholds.

human_review:
Escalate uncertainty or policy exceptions.

Prefer knowledge retrieval before compliance
when additional policy context is useful.

Never authorize or execute payments.

Return only a valid JSON object with these fields:

{
    "next_action": "selected action",
    "reason": "brief explanation"
}
"""

    response = client.responses.create(
        model="gpt-4.1-mini",
        instructions=instructions,
        input=json.dumps(workflow_summary),
        max_output_tokens=150,
        store=False
    )

    decision = json.loads(response.output_text)

    return decision


# Intelligent supervisor node
def intelligent_supervisor_node(state):

    print("\n[INTELLIGENT SUPERVISOR] Inspecting state...")

    allowed_actions = get_allowed_actions(state)

    fallback_action = allowed_actions[0]

    next_action = fallback_action
    reason = "Mandatory workflow action."
    decision_source = "DETERMINISTIC"

    # Use the LLM only when meaningful choices exist
    if len(allowed_actions) > 1:

        try:

            decision = select_action_with_llm(
                state,
                allowed_actions
            )

            proposed_action = decision.get("next_action")

            if proposed_action not in allowed_actions:
                raise ValueError(
                    "LLM proposed an unauthorized action."
                )

            next_action = proposed_action

            reason = str(
                decision.get("reason", "")
            )[:500]

            decision_source = "LLM"

        except Exception:

            next_action = fallback_action

            reason = (
                "LLM decision unavailable or invalid. "
                "Using deterministic fallback."
            )

            decision_source = "SAFE_FALLBACK"

    print(f"Allowed actions: {allowed_actions}")
    print(f"Selected action: {next_action}")
    print(f"Decision source: {decision_source}")
    print(f"Reason: {reason}")

    routing_event = {
        "allowed_actions": allowed_actions,
        "selected_action": next_action,
        "decision_source": decision_source,
        "reason": reason
    }

    return {
        "next_action": next_action,
        "payment_authorized": False,
        "routing_history": state.get(
            "routing_history", []
        ) + [routing_event],
        "execution_trace": state.get(
            "execution_trace", []
        ) + [
            f"Intelligent supervisor delegated to "
            f"{next_action} via {decision_source}"
        ]
    }


# Route to selected specialist
def route_intelligent_supervisor(state):

    return state["next_action"]


# Final report with payment safety enforcement
def final_report_node(state):

    result = report_node(state)

    status = "REQUIRES_REVIEW"

    if (
        state.get("validation", {}).get("status") == "PASSED"
        and state.get("recommendation")
        and state.get("approval_route")
        and state.get("approval_route") != "HUMAN_REVIEW"
        and state.get("status") != "REQUIRES_REVIEW"
    ):
        status = "APPROVAL_ROUTE_DETERMINED"

    return {
        **result,
        "status": status,
        "payment_authorized": False
    }


# Build intelligent supervisor workflow
def build_intelligent_workflow():

    workflow = StateGraph(IntelligentState)

    workflow.add_node(
        "supervisor",
        intelligent_supervisor_node
    )

    workflow.add_node("extract", extraction_agent)
    workflow.add_node("validate", validation_agent)
    workflow.add_node("knowledge", knowledge_agent)
    workflow.add_node("compliance", compliance_agent)

    workflow.add_node(
        "human_review",
        human_review_agent
    )

    workflow.add_node("report", final_report_node)

    workflow.add_edge(START, "supervisor")

    workflow.add_conditional_edges(
        "supervisor",
        route_intelligent_supervisor,
        {
            "extract": "extract",
            "validate": "validate",
            "knowledge": "knowledge",
            "compliance": "compliance",
            "human_review": "human_review",
            "report": "report"
        }
    )

    workflow.add_edge("extract", "supervisor")
    workflow.add_edge("validate", "supervisor")
    workflow.add_edge("knowledge", "supervisor")
    workflow.add_edge("compliance", "supervisor")

    workflow.add_edge("human_review", "report")
    workflow.add_edge("report", END)

    return workflow.compile()


def main():

    print("=" * 60)
    print("ENTERPRISE AGENTIC AI PLATFORM")
    print("Level 3: Intelligent Supervisor Architecture")
    print("=" * 60)

    app = build_intelligent_workflow()

    initial_state = {
        "pdf_path": str(
            PROJECT_ROOT / "data" / "sample_invoice.pdf"
        ),
        "execution_trace": [],
        "routing_history": [],
        "payment_authorized": False
    }

    result = app.invoke(
        initial_state,
        config={"recursion_limit": 25}
    )

    print("\nFINAL INTELLIGENT SUPERVISOR REPORT")
    print("=" * 60)

    print(json.dumps(result, indent=4))

    output_path = (
        PROJECT_ROOT
        / "docs"
        / "intelligent_supervisor_results.json"
    )

    output_path.write_text(
        json.dumps(result, indent=4),
        encoding="utf-8"
    )

    print(f"\nReport saved to: {output_path}")


if __name__ == "__main__":
    main()