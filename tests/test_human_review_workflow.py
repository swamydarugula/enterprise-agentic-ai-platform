import sys

from pathlib import Path
from decimal import Decimal
from datetime import datetime

import pytest

from langgraph.checkpoint.sqlite import SqliteSaver


PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT / "src"))

import agent_workflow
import intelligent_supervisor
import human_review_workflow as hitl

from persistent_supervisor import (
    create_thread_config,
    start_workflow,
    get_checkpoint_history,
)

from invoice_registry import InvoiceRegistry


SAMPLE_PDF = PROJECT_ROOT / "data" / "sample_invoice.pdf"


# Mock RAG engine to avoid API charges
class MockRAGEngine:

    def generate_answer(self, question):

        return (
            "Invoice qualifies for conditional approval. "
            "Remaining policy requirements must be verified. "
            "Source: invoice_policy.txt | Chunk: 3"
        )


# Mock LLM routing
def mock_llm_decision(state, allowed_actions):

    return {
        "next_action": "compliance",
        "reason": "Simulated compliance delegation"
    }


# Automatically mock AI services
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

    return tmp_path / "hitl_checkpoints.db"


# Isolated invoice registry
@pytest.fixture
def registry_path(tmp_path):

    return tmp_path / "hitl_registry.db"


# Build human review workflow
@pytest.fixture
def workflow(checkpoint_path, registry_path):

    with SqliteSaver.from_conn_string(
        str(checkpoint_path)
    ) as checkpointer:

        app = hitl.build_human_review_workflow(
            checkpointer,
            db_path=registry_path
        )

        yield app


# Helper: start workflow and pause
def start_review(workflow):

    config = create_thread_config()

    start_workflow(
        workflow,
        SAMPLE_PDF,
        config
    )

    return config


# Helper: create human review input
def make_review(decision="APPROVE"):

    return {
        "decision": decision,
        "reviewer": "Test Reviewer",
        "comments": "Automated human review test."
    }


# Test 1: Dynamic workflow interruption
def test_dynamic_interruption(workflow):

    config = start_review(workflow)

    snapshot = workflow.get_state(config)

    assert "human_approval" in snapshot.next

    assert snapshot.values[
        "human_review_status"
    ] == "AWAITING_HUMAN_REVIEW"

    assert snapshot.values[
        "payment_authorized"
    ] is False


# Test 2: Pending human review retrieval
def test_pending_review_retrieval(workflow):

    config = start_review(workflow)

    pending_review = hitl.get_pending_review(
        workflow,
        config
    )

    assert pending_review is not None

    assert pending_review["invoice"][
        "invoice_number"
    ] == "INV-1001"

    assert pending_review["approval_permitted"] is True

    assert "APPROVE" in pending_review[
        "allowed_decisions"
    ]


# Test 3: Human approval
def test_human_approval(workflow):

    config = start_review(workflow)

    result = hitl.submit_human_review(
        workflow,
        config,
        make_review("APPROVE")
    )

    assert result["status"] == (
        "HUMAN_REVIEW_APPROVED"
    )

    assert result["human_review"][
        "effective_decision"
    ] == "APPROVE"

    assert result["payment_authorized"] is False


# Test 4: Human rejection
def test_human_rejection(workflow):

    config = start_review(workflow)

    result = hitl.submit_human_review(
        workflow,
        config,
        make_review("REJECT")
    )

    assert result["status"] == (
        "HUMAN_REVIEW_REJECTED"
    )

    assert result["human_review"][
        "effective_decision"
    ] == "REJECT"

    assert result["payment_authorized"] is False


# Test 5: Human investigation
def test_human_investigation(workflow):

    config = start_review(workflow)

    result = hitl.submit_human_review(
        workflow,
        config,
        make_review("INVESTIGATE")
    )

    assert result["status"] == (
        "HUMAN_INVESTIGATION_REQUIRED"
    )

    assert result["human_review"][
        "effective_decision"
    ] == "INVESTIGATE"

    assert result["payment_authorized"] is False


# Test 6: Duplicate invoice approval blocked
def test_duplicate_approval_blocked(workflow):

    first_config = start_review(workflow)

    hitl.submit_human_review(
        workflow,
        first_config,
        make_review("APPROVE")
    )

    second_config = start_review(workflow)

    pending_review = hitl.get_pending_review(
        workflow,
        second_config
    )

    assert pending_review[
        "approval_permitted"
    ] is False

    assert "APPROVE" not in pending_review[
        "allowed_decisions"
    ]

    result = hitl.submit_human_review(
        workflow,
        second_config,
        make_review("APPROVE")
    )

    assert result["duplicate_detected"] is True

    assert result["human_review"][
        "requested_decision"
    ] == "APPROVE"

    assert result["human_review"][
        "effective_decision"
    ] == "INVESTIGATE"

    assert result["status"] == (
        "HUMAN_INVESTIGATION_REQUIRED"
    )

    assert result["payment_authorized"] is False


# Test 7: Invalid invoice approval blocked
def test_invalid_invoice_approval_blocked(
    workflow,
    monkeypatch,
    registry_path
):

    original_parser = agent_workflow.parse_invoice

    def invalid_parser(text):

        invoice = original_parser(text)

        invoice.total_amount = Decimal("999.00")

        return invoice

    monkeypatch.setattr(
        agent_workflow,
        "parse_invoice",
        invalid_parser
    )

    config = start_review(workflow)

    pending_review = hitl.get_pending_review(
        workflow,
        config
    )

    assert pending_review[
        "approval_permitted"
    ] is False

    result = hitl.submit_human_review(
        workflow,
        config,
        make_review("APPROVE")
    )

    assert result["human_review"][
        "effective_decision"
    ] == "INVESTIGATE"

    assert result["validation"]["errors"]

    assert result["payment_authorized"] is False

    assert not registry_path.exists()


# Test 8: Invalid human decision
def test_invalid_decision_input(workflow):

    config = start_review(workflow)

    with pytest.raises(
        ValueError,
        match="Decision must be"
    ):

        hitl.submit_human_review(
            workflow,
            config,
            make_review("AUTHORIZE_PAYMENT")
        )

    assert hitl.get_pending_review(
        workflow,
        config
    ) is not None


# Test 9: Missing reviewer name
def test_missing_reviewer_name():

    review = {
        "decision": "APPROVE",
        "reviewer": "",
        "comments": "Invoice reviewed."
    }

    with pytest.raises(
        ValueError,
        match="Reviewer name is required"
    ):

        hitl.validate_review_input(review)


# Test 10: Missing reviewer comments
def test_missing_reviewer_comments():

    review = {
        "decision": "APPROVE",
        "reviewer": "Test Reviewer",
        "comments": ""
    }

    with pytest.raises(
        ValueError,
        match="Reviewer comments are required"
    ):

        hitl.validate_review_input(review)


# Test 11: Restore pending review after reopening database
def test_database_reopening(
    checkpoint_path,
    registry_path,
    monkeypatch
):

    config = create_thread_config()

    with SqliteSaver.from_conn_string(
        str(checkpoint_path)
    ) as checkpointer:

        app = hitl.build_human_review_workflow(
            checkpointer,
            db_path=registry_path
        )

        start_workflow(
            app,
            SAMPLE_PDF,
            config
        )

        original_review = hitl.get_pending_review(
            app,
            config
        )

        assert original_review is not None

    # Ensure resumption does not repeat AI inference
    def unexpected_llm_call(*args, **kwargs):

        pytest.fail(
            "Human review resumption must not invoke LLM"
        )

    class UnexpectedRAGEngine:

        def __init__(self):

            pytest.fail(
                "Human review resumption must not invoke RAG"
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

    with SqliteSaver.from_conn_string(
        str(checkpoint_path)
    ) as checkpointer:

        restored_app = hitl.build_human_review_workflow(
            checkpointer,
            db_path=registry_path
        )

        restored_review = hitl.get_pending_review(
            restored_app,
            config
        )

        assert restored_review == original_review

        result = hitl.submit_human_review(
            restored_app,
            config,
            make_review("APPROVE")
        )

        assert result["status"] == (
            "HUMAN_REVIEW_APPROVED"
        )

        assert not restored_app.get_state(config).next

    registry = InvoiceRegistry(registry_path)

    assert registry.count_invoices() == 1


# Test 12: Persistent review history
def test_persistent_review_history(
    checkpoint_path,
    registry_path
):

    config = create_thread_config()

    with SqliteSaver.from_conn_string(
        str(checkpoint_path)
    ) as checkpointer:

        app = hitl.build_human_review_workflow(
            checkpointer,
            db_path=registry_path
        )

        start_workflow(
            app,
            SAMPLE_PDF,
            config
        )

        result = hitl.submit_human_review(
            app,
            config,
            make_review("APPROVE")
        )

        assert len(result["review_history"]) == 1

        record = result["review_history"][0]

        assert record["reviewer"] == "Test Reviewer"

        assert record["comments"]

        reviewed_at = datetime.fromisoformat(
            record["reviewed_at"]
        )

        assert reviewed_at.tzinfo is not None

        history = get_checkpoint_history(
            app,
            config
        )

        assert len(history) > 1

    with SqliteSaver.from_conn_string(
        str(checkpoint_path)
    ) as checkpointer:

        restored_app = hitl.build_human_review_workflow(
            checkpointer,
            db_path=registry_path
        )

        saved_state = restored_app.get_state(
            config
        ).values

        assert saved_state["review_history"] == (
            result["review_history"]
        )

        assert saved_state["human_review"] == (
            result["human_review"]
        )


# Test 13: Repeated review submission rejected
def test_repeated_review_submission(workflow):

    config = start_review(workflow)

    hitl.submit_human_review(
        workflow,
        config,
        make_review("APPROVE")
    )

    with pytest.raises(
        ValueError,
        match="No pending human review exists"
    ):

        hitl.submit_human_review(
            workflow,
            config,
            make_review("APPROVE")
        )

    snapshot = workflow.get_state(config)

    assert len(snapshot.values["review_history"]) == 1


# Test 14: Reviewer authentication status
def test_reviewer_authentication_status(workflow):

    config = start_review(workflow)

    result = hitl.submit_human_review(
        workflow,
        config,
        make_review("APPROVE")
    )

    assert result["human_review"][
        "reviewer_authenticated"
    ] is False

    assert result["payment_authorized"] is False


# Test 15: Financial authorization safety
def test_payment_authorization_safety(workflow):

    config = start_review(workflow)

    pending_review = hitl.get_pending_review(
        workflow,
        config
    )

    assert pending_review[
        "payment_authorized"
    ] is False

    result = hitl.submit_human_review(
        workflow,
        config,
        make_review("APPROVE")
    )

    assert result["payment_authorized"] is False

    assert result["human_review"][
        "payment_authorized"
    ] is False

    for snapshot in workflow.get_state_history(config):

        assert snapshot.values.get(
            "payment_authorized",
            False
        ) is False

    assert "No payment authorized" in (
        result["authoritative_decision"]
    )