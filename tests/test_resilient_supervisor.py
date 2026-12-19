import sys

from pathlib import Path
from uuid import uuid4

import pytest

from langgraph.checkpoint.sqlite import SqliteSaver


PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT / "src"))


import agent_workflow
import intelligent_supervisor
import resilient_supervisor as resilient

from idempotency_registry import IdempotencyRegistry

from persistent_supervisor import (
    create_thread_config,
    start_workflow,
    get_checkpoint_history,
)

from human_review_workflow import (
    get_pending_review,
    submit_human_review,
)


SAMPLE_PDF = PROJECT_ROOT / "data" / "sample_invoice.pdf"


# Mock RAG engine to avoid API charges
class MockRAGEngine:

    def generate_answer(self, question):

        return (
            "Invoice qualifies for conditional approval. "
            "Remaining policy requirements must be verified. "
            "Source: invoice_policy.txt | Chunk: 3"
        )


# Mock intelligent supervisor routing
def mock_llm_decision(state, allowed_actions):

    return {
        "next_action": "compliance",
        "reason": "Simulated compliance delegation"
    }


# Automatically replace external AI services
@pytest.fixture(autouse=True)
def mock_ai_services(monkeypatch):

    monkeypatch.setattr(
        agent_workflow,
        "RAGEngine",
        MockRAGEngine
    )

    monkeypatch.setattr(
        intelligent_supervisor,
        "select_action_with_llm",
        mock_llm_decision
    )


# Isolated checkpoint database
@pytest.fixture
def checkpoint_path(tmp_path):

    return tmp_path / "resilient_checkpoints.db"


# Isolated invoice registry
@pytest.fixture
def registry_path(tmp_path):

    return tmp_path / "resilient_registry.db"


# Standard resilient workflow
@pytest.fixture
def workflow(checkpoint_path, registry_path):

    with SqliteSaver.from_conn_string(
        str(checkpoint_path)
    ) as checkpointer:

        app = resilient.build_resilient_workflow(
            checkpointer,
            db_path=registry_path
        )

        yield app


# Helper: create human review input
def make_review(decision="APPROVE"):

    return {
        "decision": decision,
        "reviewer": "Test Reviewer",
        "comments": "Resilient workflow integration test."
    }


# Helper: start normal workflow
def start_review(workflow):

    config = create_thread_config()

    start_workflow(
        workflow,
        SAMPLE_PDF,
        config
    )

    return config


# Helper: simulate post-commit interruption
def create_interrupted_workflow(
    checkpoint_path,
    registry_path
):

    config = create_thread_config()

    with SqliteSaver.from_conn_string(
        str(checkpoint_path)
    ) as checkpointer:

        app = resilient.build_resilient_workflow(
            checkpointer,
            db_path=registry_path,
            after_registration=(
                resilient.interrupt_after_commit
            )
        )

        with pytest.raises(
            resilient.SimulatedInterruption
        ):

            start_workflow(
                app,
                SAMPLE_PDF,
                config
            )

        snapshot = app.get_state(config)

        assert "duplicate_check" in snapshot.next

    return config


# Test 1: Stable operation identifier
def test_stable_operation_id():

    config = create_thread_config()

    first_id = resilient.create_operation_id(
        config
    )

    second_id = resilient.create_operation_id(
        config
    )

    thread_id = config[
        "configurable"
    ]["thread_id"]

    assert first_id == second_id

    assert first_id == (
        f"invoice-registration:{thread_id}"
    )

    different_config = create_thread_config()

    assert resilient.create_operation_id(
        different_config
    ) != first_id


# Test 2: Missing thread identifier
def test_missing_thread_identifier():

    invalid_configs = [
        {},
        {"configurable": {}},
        {"configurable": {"thread_id": ""}},
        {"configurable": {"thread_id": None}},
    ]

    for config in invalid_configs:

        with pytest.raises(
            ValueError,
            match="valid workflow thread ID"
        ):

            resilient.create_operation_id(
                config
            )


# Test 3: New invoice registration
def test_new_invoice_registration(
    workflow,
    registry_path
):

    config = start_review(workflow)

    snapshot = workflow.get_state(config)

    state = snapshot.values

    assert state["registry_result"][
        "status"
    ] == "REGISTERED"

    assert state["operation_replayed"] is False

    assert state["duplicate_detected"] is False

    assert state["idempotency_conflict"] is False

    assert state["payment_authorized"] is False

    registry = IdempotencyRegistry(
        registry_path
    )

    assert registry.count_invoices() == 1

    assert registry.count_operations() == 1


# Test 4: Post-commit interruption
def test_post_commit_interruption(
    checkpoint_path,
    registry_path
):

    config = create_interrupted_workflow(
        checkpoint_path,
        registry_path
    )

    operation_id = resilient.create_operation_id(
        config
    )

    registry = IdempotencyRegistry(
        registry_path
    )

    assert registry.count_invoices() == 1

    assert registry.count_operations() == 1

    saved_operation = registry.get_operation(
        operation_id
    )

    assert saved_operation is not None

    assert saved_operation["status"] == (
        "REGISTERED"
    )

    assert saved_operation[
        "payment_authorized"
    ] is False


# Test 5: Persistent workflow recovery
def test_persistent_workflow_recovery(
    checkpoint_path,
    registry_path
):

    config = create_interrupted_workflow(
        checkpoint_path,
        registry_path
    )

    with SqliteSaver.from_conn_string(
        str(checkpoint_path)
    ) as checkpointer:

        restored_app = (
            resilient.build_resilient_workflow(
                checkpointer,
                db_path=registry_path
            )
        )

        result = resilient.recover_workflow(
            restored_app,
            config
        )

        assert result[
            "operation_replayed"
        ] is True

        assert result[
            "duplicate_detected"
        ] is False

        assert result["operation_id"] == (
            resilient.create_operation_id(config)
        )

        assert get_pending_review(
            restored_app,
            config
        ) is not None


# Test 6: Safe operation replay
def test_safe_operation_replay(
    checkpoint_path,
    registry_path
):

    config = create_interrupted_workflow(
        checkpoint_path,
        registry_path
    )

    registry = IdempotencyRegistry(
        registry_path
    )

    assert registry.count_invoices() == 1

    assert registry.count_operations() == 1

    with SqliteSaver.from_conn_string(
        str(checkpoint_path)
    ) as checkpointer:

        restored_app = (
            resilient.build_resilient_workflow(
                checkpointer,
                db_path=registry_path
            )
        )

        result = resilient.recover_workflow(
            restored_app,
            config
        )

        assert result[
            "operation_replayed"
        ] is True

        assert (
            "Committed operation safely replayed"
            in result["execution_trace"]
        )

    assert registry.count_invoices() == 1

    assert registry.count_operations() == 1


# Test 7: Different workflow duplicate detection
def test_different_workflow_duplicate(
    workflow,
    registry_path,
    monkeypatch
):

    first_config = start_review(workflow)

    submit_human_review(
        workflow,
        first_config,
        make_review("APPROVE")
    )

    # Duplicate submissions must skip AI analysis
    def unexpected_llm_call(*args, **kwargs):

        pytest.fail(
            "Duplicate invoice must not invoke LLM."
        )

    class UnexpectedRAGEngine:

        def __init__(self):

            pytest.fail(
                "Duplicate invoice must not invoke RAG."
            )

    monkeypatch.setattr(
        intelligent_supervisor,
        "select_action_with_llm",
        unexpected_llm_call
    )

    monkeypatch.setattr(
        agent_workflow,
        "RAGEngine",
        UnexpectedRAGEngine
    )

    second_config = start_review(workflow)

    snapshot = workflow.get_state(
        second_config
    )

    state = snapshot.values

    assert state["duplicate_detected"] is True

    assert state["registry_result"][
        "status"
    ] == "DUPLICATE_DETECTED"

    pending_review = get_pending_review(
        workflow,
        second_config
    )

    assert pending_review[
        "approval_permitted"
    ] is False

    result = submit_human_review(
        workflow,
        second_config,
        make_review("APPROVE")
    )

    assert result["human_review"][
        "effective_decision"
    ] == "INVESTIGATE"

    registry = IdempotencyRegistry(
        registry_path
    )

    assert registry.count_invoices() == 1

    assert registry.count_operations() == 2

    assert result["payment_authorized"] is False


# Test 8: Conflicting operation data
def test_conflicting_operation_data(
    workflow,
    registry_path
):

    config = create_thread_config()

    operation_id = resilient.create_operation_id(
        config
    )

    registry = IdempotencyRegistry(
        registry_path
    )

    conflicting_invoice = {
        "invoice_number": "INV-1001",
        "vendor_name": "Example Office Supplies LLC",
        "total_amount": "999.00",
        "currency": "USD"
    }

    registry.register_invoice(
        operation_id,
        conflicting_invoice
    )

    start_workflow(
        workflow,
        SAMPLE_PDF,
        config
    )

    snapshot = workflow.get_state(config)

    state = snapshot.values

    assert state[
        "idempotency_conflict"
    ] is True

    assert state["registry_result"][
        "status"
    ] == "IDEMPOTENCY_CONFLICT"

    pending_review = get_pending_review(
        workflow,
        config
    )

    assert pending_review[
        "approval_permitted"
    ] is False

    result = submit_human_review(
        workflow,
        config,
        make_review("APPROVE")
    )

    assert result["human_review"][
        "effective_decision"
    ] == "INVESTIGATE"

    assert registry.count_invoices() == 1

    assert registry.count_operations() == 1


# Test 9: Database failure protection
def test_database_failure_protection(
    workflow,
    monkeypatch
):

    class FailingRegistry:

        def __init__(self, *args, **kwargs):

            raise RuntimeError(
                "Simulated database failure."
            )

    monkeypatch.setattr(
        resilient,
        "IdempotencyRegistry",
        FailingRegistry
    )

    config = start_review(workflow)

    snapshot = workflow.get_state(config)

    assert snapshot.values[
        "registry_result"
    ]["status"] == "REGISTRY_ERROR"

    pending_review = get_pending_review(
        workflow,
        config
    )

    assert pending_review[
        "approval_permitted"
    ] is False

    result = submit_human_review(
        workflow,
        config,
        make_review("APPROVE")
    )

    assert result["human_review"][
        "effective_decision"
    ] == "INVESTIGATE"

    assert result["payment_authorized"] is False


# Test 10: Pending human review protection
def test_pending_human_review_protection(
    workflow
):

    config = start_review(workflow)

    original_review = get_pending_review(
        workflow,
        config
    )

    assert original_review is not None

    original_snapshot = workflow.get_state(
        config
    )

    recovered_state = resilient.recover_workflow(
        workflow,
        config
    )

    current_snapshot = workflow.get_state(
        config
    )

    assert get_pending_review(
        workflow,
        config
    ) == original_review

    assert recovered_state[
        "human_review_status"
    ] == "AWAITING_HUMAN_REVIEW"

    assert current_snapshot.next == (
        original_snapshot.next
    )

    assert not current_snapshot.values.get(
        "human_review"
    )


# Test 11: Human approval after recovery
def test_human_approval_after_recovery(
    checkpoint_path,
    registry_path
):

    config = create_interrupted_workflow(
        checkpoint_path,
        registry_path
    )

    with SqliteSaver.from_conn_string(
        str(checkpoint_path)
    ) as checkpointer:

        app = resilient.build_resilient_workflow(
            checkpointer,
            db_path=registry_path
        )

        resilient.recover_workflow(
            app,
            config
        )

        result = submit_human_review(
            app,
            config,
            make_review("APPROVE")
        )

        assert result["status"] == (
            "HUMAN_REVIEW_APPROVED"
        )

        assert result[
            "operation_replayed"
        ] is True

        assert result["human_review"][
            "effective_decision"
        ] == "APPROVE"

        assert result[
            "payment_authorized"
        ] is False

        assert not app.get_state(config).next


# Test 12: Human rejection after recovery
def test_human_rejection_after_recovery(
    checkpoint_path,
    registry_path
):

    config = create_interrupted_workflow(
        checkpoint_path,
        registry_path
    )

    with SqliteSaver.from_conn_string(
        str(checkpoint_path)
    ) as checkpointer:

        app = resilient.build_resilient_workflow(
            checkpointer,
            db_path=registry_path
        )

        resilient.recover_workflow(
            app,
            config
        )

        result = submit_human_review(
            app,
            config,
            make_review("REJECT")
        )

        assert result["status"] == (
            "HUMAN_REVIEW_REJECTED"
        )

        assert result[
            "operation_replayed"
        ] is True

        assert result["human_review"][
            "effective_decision"
        ] == "REJECT"

        assert result[
            "payment_authorized"
        ] is False

        assert not app.get_state(config).next


# Test 13: Completed workflow protection
def test_completed_workflow_recovery(
    workflow,
    registry_path
):

    config = start_review(workflow)

    original_result = submit_human_review(
        workflow,
        config,
        make_review("APPROVE")
    )

    original_history = get_checkpoint_history(
        workflow,
        config
    )

    recovered_result = (
        resilient.recover_workflow(
            workflow,
            config
        )
    )

    recovered_history = get_checkpoint_history(
        workflow,
        config
    )

    assert recovered_result == original_result

    assert recovered_history == original_history

    assert len(
        recovered_result["review_history"]
    ) == 1

    registry = IdempotencyRegistry(
        registry_path
    )

    assert registry.count_invoices() == 1

    assert registry.count_operations() == 1


# Test 14: Persistent audit history
def test_persistent_audit_history(
    checkpoint_path,
    registry_path
):

    config = create_interrupted_workflow(
        checkpoint_path,
        registry_path
    )

    with SqliteSaver.from_conn_string(
        str(checkpoint_path)
    ) as checkpointer:

        app = resilient.build_resilient_workflow(
            checkpointer,
            db_path=registry_path
        )

        resilient.recover_workflow(
            app,
            config
        )

        result = submit_human_review(
            app,
            config,
            make_review("APPROVE")
        )

        original_history = get_checkpoint_history(
            app,
            config
        )

        assert len(original_history) > 1

        assert len(result["review_history"]) == 1

    with SqliteSaver.from_conn_string(
        str(checkpoint_path)
    ) as checkpointer:

        restored_app = (
            resilient.build_resilient_workflow(
                checkpointer,
                db_path=registry_path
            )
        )

        restored_state = restored_app.get_state(
            config
        ).values

        restored_history = get_checkpoint_history(
            restored_app,
            config
        )

        assert restored_state[
            "operation_id"
        ] == result["operation_id"]

        assert restored_state[
            "review_history"
        ] == result["review_history"]

        assert restored_state[
            "operation_replayed"
        ] is True

        assert restored_history == original_history

        assert (
            "Committed operation safely replayed"
            in restored_state["execution_trace"]
        )


# Test 15: Financial authorization safety
def test_payment_authorization_safety(
    checkpoint_path,
    registry_path
):

    config = create_interrupted_workflow(
        checkpoint_path,
        registry_path
    )

    with SqliteSaver.from_conn_string(
        str(checkpoint_path)
    ) as checkpointer:

        app = resilient.build_resilient_workflow(
            checkpointer,
            db_path=registry_path
        )

        resilient.recover_workflow(
            app,
            config
        )

        pending_review = get_pending_review(
            app,
            config
        )

        assert pending_review[
            "payment_authorized"
        ] is False

        result = submit_human_review(
            app,
            config,
            make_review("APPROVE")
        )

        assert result[
            "payment_authorized"
        ] is False

        assert result["human_review"][
            "payment_authorized"
        ] is False

        assert result["registry_result"][
            "payment_authorized"
        ] is False

        for snapshot in app.get_state_history(
            config
        ):

            assert snapshot.values.get(
                "payment_authorized",
                False
            ) is False

        assert "No payment authorized" in (
            result["authoritative_decision"]
        )

    registry = IdempotencyRegistry(
        registry_path
    )

    operation_id = resilient.create_operation_id(
        config
    )

    saved_operation = registry.get_operation(
        operation_id
    )

    assert saved_operation[
        "payment_authorized"
    ] is False

    assert registry.count_invoices() == 1

    assert registry.count_operations() == 1