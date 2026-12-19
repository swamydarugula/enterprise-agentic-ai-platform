import json
from pathlib import Path
from decimal import Decimal

from langgraph.graph import StateGraph, START, END

from agent_workflow import (
    InvoiceState,
    extraction_node,
    validation_node,
    knowledge_node,
    report_node,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


# Extended supervisor state
class SupervisorState(InvoiceState, total=False):

    next_action: str
    approval_route: str
    compliance_reason: str
    payment_authorized: bool


# Supervisor: inspect state and delegate tasks
def supervisor_node(state: SupervisorState):

    print("\n[SUPERVISOR] Inspecting workflow state...")

    status = state.get("status", "")

    if status in (
        "EXTRACTION_FAILED",
        "REQUIRES_REVIEW"
    ):
        next_action = "human_review"

    elif not state.get("invoice"):
        next_action = "extract"

    elif not state.get("validation"):
        next_action = "validate"

    elif not state.get("recommendation"):
        next_action = "knowledge"

    elif not state.get("approval_route"):
        next_action = "compliance"

    else:
        next_action = "report"

    print(f"[SUPERVISOR] Delegating to: {next_action}")

    return {
        "next_action": next_action,
        "execution_trace": state.get(
            "execution_trace", []
        ) + [
            f"Supervisor delegated to {next_action}"
        ]
    }


# Supervisor routing
def route_supervisor(state: SupervisorState):

    return state["next_action"]


# Extraction specialist
def extraction_agent(state: SupervisorState):

    result = extraction_node(state)

    return {
        **result,
        "execution_trace": state.get(
            "execution_trace", []
        ) + result["execution_trace"]
    }


# Validation specialist
def validation_agent(state: SupervisorState):

    return validation_node(state)


# Knowledge specialist
def knowledge_agent(state: SupervisorState):

    return knowledge_node(state)


# Compliance specialist
def compliance_agent(state: SupervisorState):

    print("\n[COMPLIANCE AGENT] Checking approval rules...")

    invoice = state["invoice"]

    amount = Decimal(invoice["total_amount"])
    currency = invoice["currency"]

    if currency != "USD":

        approval_route = "HUMAN_REVIEW"

        reason = (
            "Non-USD invoice requires currency "
            "conversion and approval verification."
        )

    elif amount > Decimal("10000"):

        approval_route = "FINANCE_DIRECTOR_APPROVAL"

        reason = (
            "Invoice exceeds the $10,000 "
            "approval threshold."
        )

    elif amount > Decimal("1000"):

        approval_route = "MANAGER_APPROVAL"

        reason = (
            "Invoice exceeds the $1,000 "
            "approval threshold."
        )

    else:

        approval_route = "CONDITIONAL_AUTO_APPROVAL"

        reason = (
            "Invoice is within the automated "
            "approval threshold. Duplicate checks "
            "and remaining policy requirements "
            "must still be verified."
        )

    print(f"[COMPLIANCE AGENT] Route: {approval_route}")

    return {
        "approval_route": approval_route,
        "compliance_reason": reason,
        "payment_authorized": False,
        "status": "APPROVAL_ROUTE_DETERMINED",
        "execution_trace": state["execution_trace"] + [
            f"Compliance route: {approval_route}"
        ]
    }


# Human review specialist
def human_review_agent(state: SupervisorState):

    print("\n[HUMAN REVIEW] Exception detected.")

    return {
        "status": "REQUIRES_REVIEW",
        "approval_route": "HUMAN_REVIEW",
        "compliance_reason": (
            "An extraction, validation or policy "
            "analysis exception requires human review."
        ),
        "payment_authorized": False,
        "execution_trace": state["execution_trace"] + [
            "Escalated for human review"
        ]
    }


# Build supervisor workflow
def build_supervisor_workflow():

    workflow = StateGraph(SupervisorState)

    workflow.add_node("supervisor", supervisor_node)

    workflow.add_node("extract", extraction_agent)

    workflow.add_node("validate", validation_agent)

    workflow.add_node("knowledge", knowledge_agent)

    workflow.add_node("compliance", compliance_agent)

    workflow.add_node(
        "human_review", human_review_agent
    )

    workflow.add_node("report", report_node)

    workflow.add_edge(START, "supervisor")

    workflow.add_conditional_edges(
        "supervisor",
        route_supervisor,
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
    print("Level 3: Supervisor Agent Architecture")
    print("=" * 60)

    app = build_supervisor_workflow()

    initial_state = {
        "pdf_path": str(
            PROJECT_ROOT / "data" / "sample_invoice.pdf"
        ),
        "execution_trace": [],
        "payment_authorized": False
    }

    result = app.invoke(
        initial_state,
        config={"recursion_limit": 25}
    )

    print("\nFINAL SUPERVISOR REPORT")
    print("=" * 60)

    print(json.dumps(result, indent=4))

    output_path = (
        PROJECT_ROOT
        / "docs"
        / "supervisor_workflow_results.json"
    )

    output_path.write_text(
        json.dumps(result, indent=4),
        encoding="utf-8"
    )

    print(f"\nReport saved to: {output_path}")


if __name__ == "__main__":
    main()