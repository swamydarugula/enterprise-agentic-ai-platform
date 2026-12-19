import json

from pathlib import Path

from langgraph.graph import StateGraph, START, END

from invoice_registry import InvoiceRegistry, DATABASE_PATH

from intelligent_supervisor import (
    IntelligentState,
    intelligent_supervisor_node,
    final_report_node,
)

from supervisor_agent import (
    extraction_agent,
    validation_agent,
    knowledge_agent,
    compliance_agent,
    human_review_agent,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


# Extended enterprise workflow state
class EnterpriseState(IntelligentState, total=False):

    registry_result: dict
    duplicate_detected: bool
    review_reason: str
    authoritative_decision: str


# Enterprise supervisor with mandatory database checkpoint
def enterprise_supervisor_node(state):

    validation = state.get("validation", {})

    if (
        validation.get("status") == "PASSED"
        and state.get("status") not in [
            "EXTRACTION_FAILED",
            "REQUIRES_REVIEW"
        ]
        and not state.get("registry_result")
    ):

        print(
            "\n[ENTERPRISE SUPERVISOR] "
            "Mandatory duplicate verification."
        )

        routing_event = {
            "allowed_actions": ["duplicate_check"],
            "selected_action": "duplicate_check",
            "decision_source": "DETERMINISTIC",
            "reason": (
                "Database registration is mandatory "
                "before policy and compliance analysis."
            )
        }

        return {
            "next_action": "duplicate_check",
            "payment_authorized": False,
            "routing_history": state.get(
                "routing_history", []
            ) + [routing_event],
            "execution_trace": state.get(
                "execution_trace", []
            ) + [
                "Enterprise supervisor delegated "
                "to duplicate_check"
            ]
        }

    return intelligent_supervisor_node(state)


# Duplicate detection agent
def duplicate_detection_agent(state, db_path):

    print(
        "\n[DUPLICATE DETECTION AGENT] "
        "Checking invoice registry..."
    )

    try:

        registry = InvoiceRegistry(db_path)

        result = registry.register_invoice(
            state["invoice"]
        )

        if result["status"] == "DUPLICATE_DETECTED":

            print(
                "[DUPLICATE DETECTION AGENT] "
                "Duplicate invoice detected."
            )

            return {
                "registry_result": result,
                "duplicate_detected": True,
                "review_reason": (
                    "Duplicate invoice number detected. "
                    "Human investigation required."
                ),
                "status": "REQUIRES_REVIEW",
                "payment_authorized": False,
                "execution_trace": state[
                    "execution_trace"
                ] + [
                    "Duplicate invoice detected",
                    "Automatic progression blocked"
                ]
            }

        if result["status"] != "REGISTERED":

            raise RuntimeError(
                "Unexpected invoice registration status."
            )

        print(
            "[DUPLICATE DETECTION AGENT] "
            "New invoice registered successfully."
        )

        return {
            "registry_result": result,
            "duplicate_detected": False,
            "status": "REGISTRY_VERIFIED",
            "payment_authorized": False,
            "execution_trace": state[
                "execution_trace"
            ] + [
                "Invoice registered successfully",
                "Duplicate checkpoint passed"
            ]
        }

    except Exception as error:

        print(
            "[DUPLICATE DETECTION AGENT] "
            "Database operation failed."
        )

        return {
            "registry_result": {
                "status": "REGISTRY_ERROR",
                "error_type": type(error).__name__
            },
            "review_reason": (
                "Database verification failed. "
                "Human investigation required."
            ),
            "status": "REQUIRES_REVIEW",
            "payment_authorized": False,
            "execution_trace": state[
                "execution_trace"
            ] + [
                "Invoice registry operation failed",
                "Automatic progression blocked"
            ]
        }


# Enterprise human review agent
def enterprise_human_review_agent(state):

    result = human_review_agent(state)

    reason = state.get("review_reason")

    if reason:

        result["compliance_reason"] = reason

    return {
        **result,
        "payment_authorized": False
    }


# Enterprise final report
def enterprise_report_node(state):

    result = final_report_node(state)

    registry_status = state.get(
        "registry_result", {}
    ).get("status")

    if (
        registry_status != "REGISTERED"
        or state.get("duplicate_detected") is True
        or result["status"] == "REQUIRES_REVIEW"
    ):

        return {
            **result,
            "status": "REQUIRES_REVIEW",
            "approval_route": "HUMAN_REVIEW",
            "payment_authorized": False,
            "authoritative_decision": (
                "Human review required. "
                "No payment authorized."
            )
        }

    return {
        **result,
        "payment_authorized": False,
        "authoritative_decision": (
            "Approval route determined only. "
            "Registration is not payment approval. "
            "No payment authorized."
        )
    }


# Route to selected agent
def route_enterprise_supervisor(state):

    return state["next_action"]


# Build database-integrated enterprise workflow
def build_enterprise_workflow(db_path=DATABASE_PATH):

    workflow = StateGraph(EnterpriseState)

    def registry_node(state):

        return duplicate_detection_agent(
            state,
            db_path
        )

    workflow.add_node(
        "supervisor",
        enterprise_supervisor_node
    )

    workflow.add_node(
        "extract",
        extraction_agent
    )

    workflow.add_node(
        "validate",
        validation_agent
    )

    workflow.add_node(
        "duplicate_check",
        registry_node
    )

    workflow.add_node(
        "knowledge",
        knowledge_agent
    )

    workflow.add_node(
        "compliance",
        compliance_agent
    )

    workflow.add_node(
        "human_review",
        enterprise_human_review_agent
    )

    workflow.add_node(
        "report",
        enterprise_report_node
    )

    workflow.add_edge(START, "supervisor")

    workflow.add_conditional_edges(
        "supervisor",
        route_enterprise_supervisor,
        {
            "extract": "extract",
            "validate": "validate",
            "duplicate_check": "duplicate_check",
            "knowledge": "knowledge",
            "compliance": "compliance",
            "human_review": "human_review",
            "report": "report"
        }
    )

    workflow.add_edge("extract", "supervisor")

    workflow.add_edge("validate", "supervisor")

    workflow.add_edge(
        "duplicate_check",
        "supervisor"
    )

    workflow.add_edge("knowledge", "supervisor")

    workflow.add_edge("compliance", "supervisor")

    workflow.add_edge("human_review", "report")

    workflow.add_edge("report", END)

    return workflow.compile()


# Execute invoice workflow
def process_invoice(app, pdf_path):

    return app.invoke(
        {
            "pdf_path": str(pdf_path),
            "execution_trace": [],
            "routing_history": [],
            "payment_authorized": False
        },
        config={"recursion_limit": 30}
    )


def main():

    print("=" * 60)
    print("ENTERPRISE AGENTIC AI PLATFORM")
    print("Level 3: Database-Integrated Supervisor")
    print("=" * 60)

    demo_database = (
        PROJECT_ROOT
        / "data"
        / "enterprise_supervisor_demo.db"
    )

    sample_pdf = (
        PROJECT_ROOT
        / "data"
        / "sample_invoice.pdf"
    )

    app = build_enterprise_workflow(
        demo_database
    )

    print("\n[SUBMISSION 1] Processing invoice...")

    first_result = process_invoice(
        app,
        sample_pdf
    )

    print("\nFIRST SUBMISSION REPORT")

    print(json.dumps(first_result, indent=4))

    print("\n[SUBMISSION 2] Resubmitting invoice...")

    second_result = process_invoice(
        app,
        sample_pdf
    )

    print("\nSECOND SUBMISSION REPORT")

    print(json.dumps(second_result, indent=4))

    combined_report = {
        "first_submission": first_result,
        "second_submission": second_result
    }

    output_path = (
        PROJECT_ROOT
        / "docs"
        / "enterprise_supervisor_results.json"
    )

    output_path.write_text(
        json.dumps(combined_report, indent=4),
        encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print("ENTERPRISE EXECUTION SUMMARY")
    print("=" * 60)

    print(
        "First submission status:",
        first_result.get("status")
    )

    print(
        "First submission approval route:",
        first_result.get("approval_route")
    )

    print(
        "Second submission status:",
        second_result.get("status")
    )

    print(
        "Second submission approval route:",
        second_result.get("approval_route")
    )

    print(
        "Duplicate detected:",
        second_result.get("duplicate_detected")
    )

    print(
        "Payment authorized:",
        second_result.get("payment_authorized")
    )

    print(f"\nReport saved to: {output_path}")

    print(f"Database saved to: {demo_database}")


if __name__ == "__main__":

    main()