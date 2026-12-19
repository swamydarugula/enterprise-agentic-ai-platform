import json

from pathlib import Path
from uuid import uuid4
from datetime import datetime, timezone

from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
from langgraph.checkpoint.sqlite import SqliteSaver

from enterprise_supervisor import (
    EnterpriseState,
    enterprise_supervisor_node,
    duplicate_detection_agent,
    enterprise_human_review_agent,
    enterprise_report_node,
    route_enterprise_supervisor,
)

from supervisor_agent import (
    extraction_agent,
    validation_agent,
    knowledge_agent,
    compliance_agent,
)

from persistent_supervisor import (
    create_thread_config,
    start_workflow,
    get_checkpoint_history,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

HITL_CHECKPOINT_DATABASE = (
    PROJECT_ROOT / "data" / "human_review_checkpoints.db"
)

HITL_REGISTRY_DATABASE = (
    PROJECT_ROOT / "data" / "human_review_registry.db"
)


# Extended human review state
class HumanReviewState(EnterpriseState, total=False):

    human_review: dict
    review_history: list[dict]
    human_review_status: str


# Permitted human decisions
ALLOWED_DECISIONS = {
    "APPROVE",
    "REJECT",
    "INVESTIGATE"
}


# Validate human reviewer input
def validate_review_input(review):

    if not isinstance(review, dict):

        raise ValueError(
            "Review input must be a dictionary."
        )

    decision = str(
        review.get("decision", "")
    ).strip().upper()

    reviewer = str(
        review.get("reviewer", "")
    ).strip()

    comments = str(
        review.get("comments", "")
    ).strip()

    if decision not in ALLOWED_DECISIONS:

        raise ValueError(
            "Decision must be APPROVE, REJECT "
            "or INVESTIGATE."
        )

    if not reviewer:

        raise ValueError(
            "Reviewer name is required."
        )

    if not comments:

        raise ValueError(
            "Reviewer comments are required."
        )

    return {
        "decision": decision,
        "reviewer": reviewer[:200],
        "comments": comments[:2000]
    }


# Check whether approval is permitted
def can_approve_invoice(state):

    validation_passed = (
        state.get("validation", {}).get("status")
        == "PASSED"
    )

    registry_verified = (
        state.get("registry_result", {}).get("status")
        == "REGISTERED"
    )

    duplicate_cleared = (
        state.get("duplicate_detected") is False
    )

    approval_route_valid = (
        state.get("approval_route") in {
            "CONDITIONAL_AUTO_APPROVAL",
            "MANAGER_APPROVAL",
            "FINANCE_DIRECTOR_APPROVAL"
        }
    )

    return (
        validation_passed
        and registry_verified
        and duplicate_cleared
        and approval_route_valid
        and state.get("status") != "REQUIRES_REVIEW"
        and bool(state.get("recommendation"))
    )


# Dynamic human review interrupt
def human_approval_node(state):

    approval_permitted = can_approve_invoice(state)

    review_request = {
        "message": "Human review decision required.",
        "invoice": state.get("invoice", {}),
        "validation": state.get("validation", {}),
        "registry_result": state.get("registry_result", {}),
        "approval_route": state.get("approval_route"),
        "recommendation": state.get("recommendation"),
        "review_reason": state.get("review_reason"),
        "compliance_reason": state.get("compliance_reason"),
        "approval_permitted": approval_permitted,
        "allowed_decisions": (
            ["APPROVE", "REJECT", "INVESTIGATE"]
            if approval_permitted
            else ["REJECT", "INVESTIGATE"]
        ),
        "payment_authorized": False
    }

    # Pause workflow and wait for human input
    response = interrupt(review_request)

    # Execution continues after Command(resume=...)
    review = validate_review_input(response)

    requested_decision = review["decision"]

    effective_decision = requested_decision

    # Deterministic safety enforcement
    if (
        requested_decision == "APPROVE"
        and not approval_permitted
    ):

        effective_decision = "INVESTIGATE"

    if effective_decision == "APPROVE":

        review_status = "HUMAN_REVIEW_APPROVED"

        authoritative_decision = (
            "Internal human review approved. "
            "Required organizational approval roles "
            "and remaining controls must still be verified. "
            "No payment authorized."
        )

    elif effective_decision == "REJECT":

        review_status = "HUMAN_REVIEW_REJECTED"

        authoritative_decision = (
            "Invoice rejected during human review. "
            "No payment authorized."
        )

    else:

        review_status = "HUMAN_INVESTIGATION_REQUIRED"

        authoritative_decision = (
            "Further human investigation required. "
            "No payment authorized."
        )

    review_record = {
        "requested_decision": requested_decision,
        "effective_decision": effective_decision,
        "reviewer": review["reviewer"],
        "comments": review["comments"],
        "reviewed_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "approval_permitted": approval_permitted,
        "reviewer_authenticated": False,
        "payment_authorized": False
    }

    return {
        "human_review": review_record,
        "human_review_status": review_status,
        "review_history": state.get(
            "review_history", []
        ) + [review_record],
        "authoritative_decision": authoritative_decision,
        "payment_authorized": False,
        "execution_trace": state.get(
            "execution_trace", []
        ) + [
            f"Human review decision: {effective_decision}"
        ]
    }


# Prepare enterprise report before human review
def prepare_review_node(state):

    result = enterprise_report_node(state)

    # The workflow is not yet complete.
    trace = result.get("execution_trace", [])

    if trace and trace[-1] == "Workflow completed":

        trace = trace[:-1]

    return {
        **result,
        "human_review_status": "AWAITING_HUMAN_REVIEW",
        "payment_authorized": False,
        "execution_trace": trace + [
            "Awaiting human review decision"
        ]
    }


# Final report after human review
def final_human_review_report(state):

    return {
        "status": state.get(
            "human_review_status",
            "HUMAN_INVESTIGATION_REQUIRED"
        ),
        "payment_authorized": False,
        "execution_trace": state.get(
            "execution_trace", []
        ) + [
            "Human review workflow completed"
        ]
    }


# Build human-in-the-loop workflow
def build_human_review_workflow(
    checkpointer,
    db_path=HITL_REGISTRY_DATABASE
):

    workflow = StateGraph(HumanReviewState)

    def registry_node(state):

        return duplicate_detection_agent(
            state,
            db_path
        )

    workflow.add_node(
        "supervisor",
        enterprise_supervisor_node
    )

    workflow.add_node("extract", extraction_agent)

    workflow.add_node("validate", validation_agent)

    workflow.add_node(
        "duplicate_check",
        registry_node
    )

    workflow.add_node("knowledge", knowledge_agent)

    workflow.add_node("compliance", compliance_agent)

    workflow.add_node(
        "human_review",
        enterprise_human_review_agent
    )

    workflow.add_node(
        "report",
        prepare_review_node
    )

    workflow.add_node(
        "human_approval",
        human_approval_node
    )

    workflow.add_node(
        "final_report",
        final_human_review_report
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

    workflow.add_edge("report", "human_approval")

    workflow.add_edge(
        "human_approval",
        "final_report"
    )

    workflow.add_edge("final_report", END)

    return workflow.compile(
        checkpointer=checkpointer
    )


# Retrieve pending human review request
def get_pending_review(app, config):

    snapshot = app.get_state(config)

    for task in snapshot.tasks:

        for pending_interrupt in task.interrupts:

            return pending_interrupt.value

    return None


# Submit a human review decision
def submit_human_review(app, config, review):

    pending_review = get_pending_review(
        app,
        config
    )

    if pending_review is None:

        raise ValueError(
            "No pending human review exists."
        )

    validated_review = validate_review_input(
        review
    )

    return app.invoke(
        Command(resume=validated_review),
        config,
        durability="sync"
    )


# Collect actual human input from terminal
def collect_review_input():

    print("\n" + "=" * 60)
    print("HUMAN REVIEW REQUIRED")
    print("=" * 60)

    while True:

        reviewer = input(
            "\nEnter reviewer name: "
        ).strip()

        decision = input(
            "Enter decision (APPROVE / REJECT / INVESTIGATE): "
        ).strip().upper()

        comments = input(
            "Enter review comments: "
        ).strip()

        try:

            return validate_review_input(
                {
                    "reviewer": reviewer,
                    "decision": decision,
                    "comments": comments
                }
            )

        except ValueError as error:

            print(f"\nInvalid input: {error}")

            print("Please enter the review again.")


def main():

    print("=" * 60)
    print("ENTERPRISE AGENTIC AI PLATFORM")
    print("Level 3: Human-in-the-Loop Approval")
    print("=" * 60)

    sample_pdf = (
        PROJECT_ROOT
        / "data"
        / "sample_invoice.pdf"
    )

    HITL_CHECKPOINT_DATABASE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    config = create_thread_config()

    thread_id = config[
        "configurable"
    ]["thread_id"]

    demo_registry = (
        PROJECT_ROOT
        / "data"
        / f"hitl_demo_{uuid4()}.db"
    )

    print(f"\nWorkflow thread ID: {thread_id}")

    # Phase 1: Process invoice and pause for review
    with SqliteSaver.from_conn_string(
        str(HITL_CHECKPOINT_DATABASE)
    ) as checkpointer:

        app = build_human_review_workflow(
            checkpointer,
            db_path=demo_registry
        )

        print("\n[PHASE 1] Processing invoice...")

        start_workflow(
            app,
            sample_pdf,
            config
        )

        pending_review = get_pending_review(
            app,
            config
        )

        if pending_review is None:

            raise RuntimeError(
                "Expected a pending human review."
            )

        print("\n[PENDING HUMAN REVIEW]")

        print(
            json.dumps(
                pending_review,
                indent=4
            )
        )

    # Phase 2: Collect actual human decision
    print(
        "\nWorkflow paused. "
        "Checkpoint connection closed."
    )

    review = collect_review_input()

    # Phase 3: Restore state and submit decision
    with SqliteSaver.from_conn_string(
        str(HITL_CHECKPOINT_DATABASE)
    ) as checkpointer:

        restored_app = build_human_review_workflow(
            checkpointer,
            db_path=demo_registry
        )

        print(
            "\n[PHASE 3] Resuming workflow "
            "with human decision..."
        )

        result = submit_human_review(
            restored_app,
            config,
            review
        )

        history = get_checkpoint_history(
            restored_app,
            config
        )

        final_snapshot = restored_app.get_state(
            config
        )

        assert not final_snapshot.next

        assert result["payment_authorized"] is False

    report = {
        "thread_id": thread_id,
        "pending_review": pending_review,
        "final_result": result,
        "checkpoint_history": history
    }

    output_path = (
        PROJECT_ROOT
        / "docs"
        / "human_review_results.json"
    )

    output_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\n[FINAL HUMAN REVIEW REPORT]")

    print(json.dumps(result, indent=4))

    print("\n" + "=" * 60)
    print("HUMAN-IN-THE-LOOP EXECUTION SUMMARY")
    print("=" * 60)

    print("Thread ID:", thread_id)

    print(
        "Reviewer:",
        result["human_review"]["reviewer"]
    )

    print(
        "Requested decision:",
        result["human_review"]["requested_decision"]
    )

    print(
        "Effective decision:",
        result["human_review"]["effective_decision"]
    )

    print(
        "Final status:",
        result["status"]
    )

    print(
        "Saved checkpoints:",
        len(history)
    )

    print(
        "Payment authorized:",
        result["payment_authorized"]
    )

    print(f"\nReport saved to: {output_path}")


if __name__ == "__main__":

    main()