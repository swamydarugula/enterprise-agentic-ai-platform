import json

from pathlib import Path
from uuid import uuid4

from langgraph.graph import StateGraph, START, END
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

from invoice_registry import InvoiceRegistry


PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHECKPOINT_DATABASE = (
    PROJECT_ROOT / "data" / "workflow_checkpoints.db"
)

REGISTRY_DATABASE = (
    PROJECT_ROOT / "data" / "persistent_invoice_registry.db"
)


# Build persistent enterprise workflow
def build_persistent_workflow(
    checkpointer,
    db_path=REGISTRY_DATABASE,
    pause_before=None
):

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

    return workflow.compile(
        checkpointer=checkpointer,
        interrupt_before=pause_before
    )


# Create unique workflow configuration
def create_thread_config(thread_id=None):

    return {
        "configurable": {
            "thread_id": thread_id or str(uuid4())
        },
        "recursion_limit": 30
    }


# Start a new invoice workflow
def start_workflow(app, pdf_path, config):

    existing_state = app.get_state(config)

    if existing_state.values:

        raise ValueError(
            "Workflow thread already exists. "
            "Use resume_workflow instead."
        )

    initial_state = {
        "pdf_path": str(pdf_path),
        "execution_trace": [],
        "routing_history": [],
        "payment_authorized": False
    }

    return app.invoke(
        initial_state,
        config,
        durability="sync"
    )


# Resume an existing workflow
def resume_workflow(app, config):

    snapshot = app.get_state(config)

    if not snapshot.values:

        raise ValueError(
            "No saved workflow exists for this thread."
        )

    if not snapshot.next:

        print(
            "[CHECKPOINTER] Workflow already completed."
        )

        return snapshot.values

    print(
        "[CHECKPOINTER] Resuming saved workflow..."
    )

    return app.invoke(
        None,
        config,
        durability="sync"
    )


# Inspect current workflow state
def inspect_workflow(app, config):

    snapshot = app.get_state(config)

    return {
        "thread_id": config[
            "configurable"
        ]["thread_id"],
        "status": snapshot.values.get("status"),
        "next_nodes": list(snapshot.next),
        "invoice": snapshot.values.get("invoice"),
        "validation": snapshot.values.get("validation"),
        "registry_result": snapshot.values.get(
            "registry_result"
        ),
        "execution_trace": snapshot.values.get(
            "execution_trace", []
        ),
        "payment_authorized": snapshot.values.get(
            "payment_authorized", False
        )
    }


# Retrieve saved checkpoint history
def get_checkpoint_history(app, config):

    history = []

    for snapshot in app.get_state_history(config):

        checkpoint = snapshot.config.get(
            "configurable", {}
        )

        history.append(
            {
                "checkpoint_id": checkpoint.get(
                    "checkpoint_id"
                ),
                "created_at": snapshot.created_at,
                "status": snapshot.values.get("status"),
                "next_nodes": list(snapshot.next),
                "metadata_step": (
                    snapshot.metadata or {}
                ).get("step")
            }
        )

    return history


def main():

    print("=" * 60)
    print("ENTERPRISE AGENTIC AI PLATFORM")
    print("Level 3: Persistent LangGraph Checkpointing")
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

    # Isolate each checkpoint demonstration
    demo_registry = (
        PROJECT_ROOT
        / "data"
        / f"checkpoint_demo_{thread_id}.db"
    )

    print(f"\nWorkflow thread ID: {thread_id}")

    # Phase 1: Start and pause workflow
    print("\n[PHASE 1] Starting persistent workflow")

    with SqliteSaver.from_conn_string(
        str(CHECKPOINT_DATABASE)
    ) as checkpointer:

        app = build_persistent_workflow(
            checkpointer,
            db_path=demo_registry,
            pause_before=["report"]
        )

        start_workflow(
            app,
            sample_pdf,
            config
        )

        paused_state = inspect_workflow(
            app,
            config
        )

        print("\n[SAVED WORKFLOW STATE]")

        print(
            json.dumps(
                paused_state,
                indent=4
            )
        )

        if paused_state["next_nodes"] != ["report"]:

            raise RuntimeError(
                "Workflow did not reach expected pause."
            )

        print(
            "\nWorkflow paused before final report."
        )

    # The first checkpoint connection is now closed
    print("\n[PHASE 2] Checkpoint connection closed")

    print(
        "Reopening database and restoring workflow..."
    )

    # Phase 3: Reopen and resume saved workflow
    with SqliteSaver.from_conn_string(
        str(CHECKPOINT_DATABASE)
    ) as checkpointer:

        restored_app = build_persistent_workflow(
            checkpointer,
            db_path=demo_registry,
            pause_before=["report"]
        )

        restored_state = inspect_workflow(
            restored_app,
            config
        )

        print("\n[RESTORED WORKFLOW STATE]")

        print(
            json.dumps(
                restored_state,
                indent=4
            )
        )

        assert restored_state == paused_state

        print(
            "\nSaved workflow state restored successfully."
        )

        # Resume without resubmitting invoice
        print("\n[PHASE 3] Resuming saved workflow")

        final_result = resume_workflow(
            restored_app,
            config
        )

        final_state = inspect_workflow(
            restored_app,
            config
        )

        checkpoint_history = get_checkpoint_history(
            restored_app,
            config
        )

        print("\n[FINAL WORKFLOW REPORT]")

        print(
            json.dumps(
                final_result,
                indent=4
            )
        )

        print("\n[CHECKPOINT HISTORY]")

        print(
            json.dumps(
                checkpoint_history,
                indent=4
            )
        )

        assert not final_state["next_nodes"]

        assert final_result["payment_authorized"] is False

        # Confirm completed workflows are not rerun
        repeated_resume = resume_workflow(
            restored_app,
            config
        )

        assert repeated_resume == final_result

    registry = InvoiceRegistry(demo_registry)

    invoice_count = registry.count_invoices()

    assert invoice_count == 1

    report = {
        "thread_id": thread_id,
        "paused_state": paused_state,
        "restored_state": restored_state,
        "final_result": final_result,
        "final_state": final_state,
        "checkpoint_history": checkpoint_history,
        "registered_invoice_count": invoice_count
    }

    output_path = (
        PROJECT_ROOT
        / "docs"
        / "persistent_supervisor_results.json"
    )

    output_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print("PERSISTENT WORKFLOW EXECUTION SUMMARY")
    print("=" * 60)

    print("Thread ID:", thread_id)

    print(
        "Checkpoint restoration:",
        "SUCCESSFUL"
    )

    print(
        "Workflow resumption:",
        "SUCCESSFUL"
    )

    print(
        "Saved checkpoints:",
        len(checkpoint_history)
    )

    print(
        "Registered invoices:",
        invoice_count
    )

    print(
        "Final status:",
        final_result.get("status")
    )

    print(
        "Payment authorized:",
        final_result.get("payment_authorized")
    )

    print(
        f"\nCheckpoint database: "
        f"{CHECKPOINT_DATABASE}"
    )

    print(
        f"Invoice registry: {demo_registry}"
    )

    print(
        f"Report saved to: {output_path}"
    )


if __name__ == "__main__":

    main()