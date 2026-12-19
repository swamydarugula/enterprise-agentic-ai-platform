import sys

from pathlib import Path
from uuid import UUID

import pytest

from langgraph.checkpoint.sqlite import SqliteSaver


PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT / "src"))

import agent_workflow
import intelligent_supervisor
import persistent_supervisor as supervisor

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


# Automatically mock AI services for every test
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

    return tmp_path / "test_checkpoints.db"


# Isolated invoice registry
@pytest.fixture
def registry_path(tmp_path):

    return tmp_path / "test_registry.db"


# Build persistent workflow
@pytest.fixture
def workflow(checkpoint_path, registry_path):

    with SqliteSaver.from_conn_string(
        str(checkpoint_path)
    ) as checkpointer:

        app = supervisor.build_persistent_workflow(
            checkpointer,
            db_path=registry_path,
            pause_before=["report"]
        )

        yield app


# Helper: start a new workflow
def start_test_workflow(workflow):

    config = supervisor.create_thread_config()

    supervisor.start_workflow(
        workflow,
        SAMPLE_PDF,
        config
    )

    return config


# Test 1: Unique thread identifiers
def test_unique_thread_generation():

    first_config = supervisor.create_thread_config()

    second_config = supervisor.create_thread_config()

    first_id = first_config["configurable"]["thread_id"]

    second_id = second_config["configurable"]["thread_id"]

    assert first_id != second_id

    assert str(UUID(first_id)) == first_id

    assert str(UUID(second_id)) == second_id


# Test 2: Workflow initialization
def test_workflow_initialization(workflow):

    config = start_test_workflow(workflow)

    snapshot = workflow.get_state(config)

    assert snapshot.values["invoice"]["invoice_number"] == (
        "INV-1001"
    )

    assert snapshot.values["validation"]["status"] == (
        "PASSED"
    )

    assert snapshot.values["payment_authorized"] is False


# Test 3: Checkpoint creation
def test_checkpoint_creation(
    workflow,
    checkpoint_path
):

    config = start_test_workflow(workflow)

    assert checkpoint_path.exists()

    snapshot = workflow.get_state(config)

    checkpoint_id = snapshot.config[
        "configurable"
    ].get("checkpoint_id")

    assert checkpoint_id is not None


# Test 4: Controlled workflow interruption
def test_controlled_interruption(workflow):

    config = start_test_workflow(workflow)

    state = supervisor.inspect_workflow(
        workflow,
        config
    )

    assert state["next_nodes"] == ["report"]

    assert "Workflow completed" not in (
        state["execution_trace"]
    )

    assert state["payment_authorized"] is False


# Test 5: Restore state after database reopening
def test_database_reopening(
    checkpoint_path,
    registry_path
):

    config = supervisor.create_thread_config()

    with SqliteSaver.from_conn_string(
        str(checkpoint_path)
    ) as checkpointer:

        app = supervisor.build_persistent_workflow(
            checkpointer,
            db_path=registry_path,
            pause_before=["report"]
        )

        supervisor.start_workflow(
            app,
            SAMPLE_PDF,
            config
        )

        original_state = supervisor.inspect_workflow(
            app,
            config
        )

    with SqliteSaver.from_conn_string(
        str(checkpoint_path)
    ) as reopened_checkpointer:

        restored_app = supervisor.build_persistent_workflow(
            reopened_checkpointer,
            db_path=registry_path,
            pause_before=["report"]
        )

        restored_state = supervisor.inspect_workflow(
            restored_app,
            config
        )

        assert restored_state == original_state

        assert restored_state["next_nodes"] == ["report"]


# Test 6: Successful workflow resumption
def test_workflow_resumption(
    workflow,
    registry_path,
    monkeypatch
):

    config = start_test_workflow(workflow)

    def unexpected_llm_call(*args, **kwargs):

        pytest.fail(
            "Resuming final report must not invoke LLM"
        )

    class UnexpectedRAGEngine:

        def __init__(self):

            pytest.fail(
                "Resuming final report must not invoke RAG"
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

    result = supervisor.resume_workflow(
        workflow,
        config
    )

    assert result["status"] == (
        "APPROVAL_ROUTE_DETERMINED"
    )

    assert result["payment_authorized"] is False

    assert "Workflow completed" in (
        result["execution_trace"]
    )

    snapshot = workflow.get_state(config)

    assert not snapshot.next

    registry = InvoiceRegistry(registry_path)

    assert registry.count_invoices() == 1


# Test 7: Checkpoint history
def test_checkpoint_history(workflow):

    config = start_test_workflow(workflow)

    supervisor.resume_workflow(
        workflow,
        config
    )

    history = supervisor.get_checkpoint_history(
        workflow,
        config
    )

    assert len(history) > 1

    checkpoint_ids = [
        item["checkpoint_id"]
        for item in history
    ]

    assert all(checkpoint_ids)

    assert len(checkpoint_ids) == len(
        set(checkpoint_ids)
    )


# Test 8: Thread isolation
def test_thread_isolation(workflow):

    first_config = start_test_workflow(workflow)

    first_state_before = supervisor.inspect_workflow(
        workflow,
        first_config
    )

    second_config = start_test_workflow(workflow)

    second_state = supervisor.inspect_workflow(
        workflow,
        second_config
    )

    first_state_after = supervisor.inspect_workflow(
        workflow,
        first_config
    )

    assert first_state_before == first_state_after

    assert first_state_after["thread_id"] != (
        second_state["thread_id"]
    )

    assert first_state_after["registry_result"]["status"] == (
        "REGISTERED"
    )

    assert second_state["registry_result"]["status"] == (
        "DUPLICATE_DETECTED"
    )


# Test 9: Existing thread restart protection
def test_existing_thread_protection(workflow):

    config = start_test_workflow(workflow)

    with pytest.raises(
        ValueError,
        match="Workflow thread already exists"
    ):

        supervisor.start_workflow(
            workflow,
            SAMPLE_PDF,
            config
        )


# Test 10: Unknown thread handling
def test_unknown_thread_handling(workflow):

    unknown_config = supervisor.create_thread_config()

    with pytest.raises(
        ValueError,
        match="No saved workflow exists"
    ):

        supervisor.resume_workflow(
            workflow,
            unknown_config
        )


# Test 11: Completed workflow protection
def test_completed_workflow_protection(
    workflow,
    registry_path
):

    config = start_test_workflow(workflow)

    first_result = supervisor.resume_workflow(
        workflow,
        config
    )

    history_before = supervisor.get_checkpoint_history(
        workflow,
        config
    )

    second_result = supervisor.resume_workflow(
        workflow,
        config
    )

    history_after = supervisor.get_checkpoint_history(
        workflow,
        config
    )

    assert first_result == second_result

    assert history_before == history_after

    registry = InvoiceRegistry(registry_path)

    assert registry.count_invoices() == 1


# Test 12: Financial authorization safety
def test_payment_authorization_safety(workflow):

    config = start_test_workflow(workflow)

    paused_state = supervisor.inspect_workflow(
        workflow,
        config
    )

    assert paused_state["payment_authorized"] is False

    final_result = supervisor.resume_workflow(
        workflow,
        config
    )

    assert final_result["payment_authorized"] is False

    final_state = supervisor.inspect_workflow(
        workflow,
        config
    )

    assert final_state["payment_authorized"] is False

    for snapshot in workflow.get_state_history(config):

        assert snapshot.values.get(
            "payment_authorized",
            False
        ) is False