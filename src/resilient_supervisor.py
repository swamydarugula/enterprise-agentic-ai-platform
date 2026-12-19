import json

from pathlib import Path
from uuid import uuid4

from langchain_core.runnables import RunnableConfig

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver

from idempotency_registry import IdempotencyRegistry

from enterprise_supervisor import (
    enterprise_supervisor_node,
    enterprise_human_review_agent,
    route_enterprise_supervisor,
)

from supervisor_agent import (
    extraction_agent,
    validation_agent,
    knowledge_agent,
    compliance_agent,
)

from human_review_workflow import (
    HumanReviewState,
    prepare_review_node,
    human_approval_node,
    final_human_review_report,
    get_pending_review,
    submit_human_review,
    collect_review_input,
)

from persistent_supervisor import (
    create_thread_config,
    start_workflow,
    get_checkpoint_history,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHECKPOINT_DATABASE = (
    PROJECT_ROOT / "data" / "resilient_checkpoints.db"
)

REGISTRY_DATABASE = (
    PROJECT_ROOT / "data" / "resilient_registry.db"
)


# Extended resilient workflow state
class ResilientState(HumanReviewState, total=False):

    operation_id: str
    operation_replayed: bool
    idempotency_conflict: bool


# Generate stable workflow-specific operation ID
def create_operation_id(config):

    thread_id = config.get(
        "configurable", {}
    ).get("thread_id")

    if not isinstance(thread_id, str) or not thread_id:

        raise ValueError(
            "A valid workflow thread ID is required."
        )

    return f"invoice-registration:{thread_id}"


# Idempotent invoice registration agent
def resilient_registry_agent(
    state,
    config,
    db_path,
    after_registration=None
):

    print(
        "\n[RESILIENT REGISTRY AGENT] "
        "Verifying invoice operation..."
    )

    operation_id = create_operation_id(config)

    try:

        registry = IdempotencyRegistry(db_path)

        result = registry.register_invoice(
            operation_id,
            state["invoice"]
        )

    except Exception as error:

        return {
            "operation_id": operation_id,
            "registry_result": {
                "status": "REGISTRY_ERROR",
                "error_type": type(error).__name__
            },
            "review_reason": (
                "Idempotent database verification failed."
            ),
            "status": "REQUIRES_REVIEW",
            "payment_authorized": False,
            "execution_trace": state.get(
                "execution_trace", []
            ) + [
                "Registry verification failed",
                "Automatic progression blocked"
            ]
        }

    # Optional fault injection after database commit
    # but before the node returns its state update
    if after_registration is not None:

        after_registration(result)

    registry_status = result["status"]

    replayed = result.get("replayed", False)

    print(f"Operation ID: {operation_id}")

    print(f"Registry status: {registry_status}")

    print(f"Operation replayed: {replayed}")

    trace = state.get("execution_trace", [])

    if registry_status == "REGISTERED":

        return {
            "operation_id": operation_id,
            "registry_result": result,
            "duplicate_detected": False,
            "idempotency_conflict": False,
            "operation_replayed": replayed,
            "status": "REGISTRY_VERIFIED",
            "payment_authorized": False,
            "execution_trace": trace + [
                (
                    "Committed operation safely replayed"
                    if replayed
                    else "New invoice registered"
                ),
                "Idempotent registry checkpoint passed"
            ]
        }

    if registry_status == "DUPLICATE_DETECTED":

        reason = (
            "Invoice already registered under "
            "a different workflow operation."
        )

    elif registry_status == "IDEMPOTENCY_CONFLICT":

        reason = (
            "Operation ID reused with conflicting "
            "invoice data."
        )

    else:

        reason = (
            "Unexpected registry result. "
            "Human investigation required."
        )

    return {
        "operation_id": operation_id,
        "registry_result": result,
        "duplicate_detected": (
            registry_status == "DUPLICATE_DETECTED"
        ),
        "idempotency_conflict": (
            registry_status == "IDEMPOTENCY_CONFLICT"
        ),
        "operation_replayed": replayed,
        "review_reason": reason,
        "status": "REQUIRES_REVIEW",
        "payment_authorized": False,
        "execution_trace": trace + [
            f"Registry status: {registry_status}",
            "Automatic progression blocked"
        ]
    }


# Prepare review with updated compliance explanation
def resilient_prepare_review_node(state):

    result = prepare_review_node(state)

    if (
        state.get("registry_result", {}).get("status")
        == "REGISTERED"
        and result.get("status") != "REQUIRES_REVIEW"
        and state.get("approval_route")
        == "CONDITIONAL_AUTO_APPROVAL"
    ):

        result["compliance_reason"] = (
            "Invoice is within the automated approval "
            "threshold. Idempotent duplicate verification "
            "has passed. Remaining policy requirements "
            "and human review must still be satisfied."
        )

    return {
        **result,
        "payment_authorized": False
    }


# Build unified resilient workflow
def build_resilient_workflow(
    checkpointer,
    db_path=REGISTRY_DATABASE,
    after_registration=None
):

    workflow = StateGraph(ResilientState)

    def registry_node(
        state,
        config: RunnableConfig
    ):

        return resilient_registry_agent(
            state,
            config,
            db_path,
            after_registration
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
        resilient_prepare_review_node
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

    for node in (
        "extract",
        "validate",
        "duplicate_check",
        "knowledge",
        "compliance"
    ):

        workflow.add_edge(node, "supervisor")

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


# Safely resume interrupted execution
def recover_workflow(app, config):

    snapshot = app.get_state(config)

    if not snapshot.values:

        raise ValueError(
            "No saved workflow exists."
        )

    if not snapshot.next:

        return snapshot.values

    if get_pending_review(app, config) is not None:

        print(
            "[RECOVERY] Human review input required."
        )

        return snapshot.values

    print(
        "\n[RECOVERY] Resuming saved workflow..."
    )

    return app.invoke(
        None,
        config,
        durability="sync"
    )


# Simulated interruption after database commit
class SimulatedInterruption(RuntimeError):

    pass


def interrupt_after_commit(result):

    if result["status"] == "REGISTERED":

        raise SimulatedInterruption(
            "Simulated interruption after database "
            "commit and before workflow checkpoint."
        )


def main():

    print("=" * 60)
    print("ENTERPRISE AGENTIC AI PLATFORM")
    print("Level 3: Unified Resilient Supervisor")
    print("=" * 60)

    sample_pdf = (
        PROJECT_ROOT
        / "data"
        / "sample_invoice.pdf"
    )

    CHECKPOINT_DATABASE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    config = create_thread_config()

    thread_id = config[
        "configurable"
    ]["thread_id"]

    operation_id = create_operation_id(config)

    demo_registry = (
        PROJECT_ROOT
        / "data"
        / f"resilient_demo_{uuid4()}.db"
    )

    print(f"\nWorkflow thread ID: {thread_id}")

    print(f"Operation ID: {operation_id}")

    # Phase 1: Simulate interruption after commit
    print("\n[PHASE 1] Simulating workflow interruption")

    interruption_observed = False

    with SqliteSaver.from_conn_string(
        str(CHECKPOINT_DATABASE)
    ) as checkpointer:

        app = build_resilient_workflow(
            checkpointer,
            db_path=demo_registry,
            after_registration=interrupt_after_commit
        )

        try:

            start_workflow(
                app,
                sample_pdf,
                config
            )

        except SimulatedInterruption as error:

            interruption_observed = True

            print(error)

        snapshot = app.get_state(config)

        print(
            "\nPending recovery nodes:",
            list(snapshot.next)
        )

    assert interruption_observed

    registry = IdempotencyRegistry(
        demo_registry
    )

    assert registry.count_invoices() == 1

    assert registry.count_operations() == 1

    assert registry.get_operation(operation_id) is not None

    print("\nDatabase commit verified.")

    # Phase 2: Restore and safely replay operation
    print("\n[PHASE 2] Recovering interrupted workflow")

    with SqliteSaver.from_conn_string(
        str(CHECKPOINT_DATABASE)
    ) as checkpointer:

        restored_app = build_resilient_workflow(
            checkpointer,
            db_path=demo_registry
        )

        recovered_result = recover_workflow(
            restored_app,
            config
        )

        assert recovered_result[
            "operation_replayed"
        ] is True

        assert recovered_result[
            "duplicate_detected"
        ] is False

        assert recovered_result[
            "operation_id"
        ] == operation_id

        pending_review = get_pending_review(
            restored_app,
            config
        )

        assert pending_review is not None

        print("\n[PENDING HUMAN REVIEW]")

        print(
            json.dumps(
                pending_review,
                indent=4
            )
        )

    # Phase 3: Collect actual human decision
    review = collect_review_input()

    # Phase 4: Resume with human decision
    print("\n[PHASE 4] Completing human review")

    with SqliteSaver.from_conn_string(
        str(CHECKPOINT_DATABASE)
    ) as checkpointer:

        restored_app = build_resilient_workflow(
            checkpointer,
            db_path=demo_registry
        )

        final_result = submit_human_review(
            restored_app,
            config,
            review
        )

        history = get_checkpoint_history(
            restored_app,
            config
        )

        assert not restored_app.get_state(config).next

    # Confirm no duplicate financial records
    registry = IdempotencyRegistry(
        demo_registry
    )

    assert registry.count_invoices() == 1

    assert registry.count_operations() == 1

    assert final_result["payment_authorized"] is False

    report = {
        "thread_id": thread_id,
        "operation_id": operation_id,
        "simulated_interruption": interruption_observed,
        "operation_replayed": final_result[
            "operation_replayed"
        ],
        "registered_invoices": registry.count_invoices(),
        "recorded_operations": registry.count_operations(),
        "final_result": final_result,
        "checkpoint_history": history
    }

    output_path = (
        PROJECT_ROOT
        / "docs"
        / "resilient_supervisor_results.json"
    )

    output_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print("RESILIENT WORKFLOW EXECUTION SUMMARY")
    print("=" * 60)

    print("Thread ID:", thread_id)

    print("Operation ID:", operation_id)

    print("Simulated interruption: SUCCESSFUL")

    print("Workflow recovery: SUCCESSFUL")

    print(
        "Safe operation replay:",
        final_result["operation_replayed"]
    )

    print(
        "Duplicate detected:",
        final_result["duplicate_detected"]
    )

    print(
        "Registered invoices:",
        registry.count_invoices()
    )

    print(
        "Recorded operations:",
        registry.count_operations()
    )

    print(
        "Human decision:",
        final_result["human_review"][
            "effective_decision"
        ]
    )

    print(
        "Final status:",
        final_result["status"]
    )

    print("Saved checkpoints:", len(history))

    print("Payment authorized: False")

    print(f"\nDatabase saved to: {demo_registry}")

    print(f"Report saved to: {output_path}")


if __name__ == "__main__":

    main()