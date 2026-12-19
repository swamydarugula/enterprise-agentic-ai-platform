import sys

from pathlib import Path
from decimal import Decimal

import pytest


PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT / "src"))

import agent_workflow
import intelligent_supervisor
import enterprise_supervisor

from invoice_registry import InvoiceRegistry


SAMPLE_PDF = PROJECT_ROOT / "data" / "sample_invoice.pdf"


# Mock RAG engine to avoid API charges
class MockRAGEngine:

    def generate_answer(self, question):

        return (
            "Invoice qualifies for conditional approval "
            "subject to remaining policy requirements. "
            "Source: invoice_policy.txt | Chunk: 3"
        )


# Mock LLM routing decision
def mock_llm_decision(state, allowed_actions):

    return {
        "next_action": "compliance",
        "reason": "Simulated compliance delegation"
    }


# Isolated database for every test
@pytest.fixture
def database_path(tmp_path):

    return tmp_path / "enterprise_test.db"


@pytest.fixture
def workflow(monkeypatch, database_path):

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

    return enterprise_supervisor.build_enterprise_workflow(
        database_path
    )


def run_workflow(workflow, pdf_path=SAMPLE_PDF):

    return enterprise_supervisor.process_invoice(
        workflow,
        pdf_path
    )


# Test 1: Successful new invoice processing
def test_new_invoice_processing(
    workflow,
    database_path
):

    result = run_workflow(workflow)

    assert result["validation"]["status"] == "PASSED"

    assert result["registry_result"]["status"] == (
        "REGISTERED"
    )

    assert result["duplicate_detected"] is False

    assert result["approval_route"] == (
        "CONDITIONAL_AUTO_APPROVAL"
    )

    assert result["status"] == (
        "APPROVAL_ROUTE_DETERMINED"
    )

    assert result["payment_authorized"] is False

    registry = InvoiceRegistry(database_path)

    assert registry.count_invoices() == 1


# Test 2: Duplicate invoice processing
def test_duplicate_invoice_processing(
    workflow,
    database_path
):

    first_result = run_workflow(workflow)

    second_result = run_workflow(workflow)

    assert first_result["duplicate_detected"] is False

    assert second_result["duplicate_detected"] is True

    assert second_result["registry_result"]["status"] == (
        "DUPLICATE_DETECTED"
    )

    assert second_result["status"] == "REQUIRES_REVIEW"

    assert second_result["approval_route"] == "HUMAN_REVIEW"

    assert second_result["payment_authorized"] is False

    registry = InvoiceRegistry(database_path)

    assert registry.count_invoices() == 1


# Test 3: Mandatory database checkpoint
def test_mandatory_database_checkpoint(workflow):

    result = run_workflow(workflow)

    actions = [
        event["selected_action"]
        for event in result["routing_history"]
    ]

    assert actions[:3] == [
        "extract",
        "validate",
        "duplicate_check"
    ]

    assert actions.index("duplicate_check") < (
        actions.index("knowledge")
    )

    assert actions.index("duplicate_check") < (
        actions.index("compliance")
    )


# Test 4: Duplicate invoices must skip LLM calls
def test_duplicate_skips_llm(
    workflow,
    monkeypatch
):

    first_result = run_workflow(workflow)

    assert first_result["duplicate_detected"] is False

    def unexpected_llm_call(*args, **kwargs):

        pytest.fail(
            "Duplicate invoice must not invoke LLM routing"
        )

    class UnexpectedRAGEngine:

        def __init__(self):

            pytest.fail(
                "Duplicate invoice must not invoke RAG"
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

    result = run_workflow(workflow)

    assert result["duplicate_detected"] is True

    assert result["approval_route"] == "HUMAN_REVIEW"

    actions = [
        event["selected_action"]
        for event in result["routing_history"]
    ]

    assert "knowledge" not in actions

    assert "compliance" not in actions


# Test 5: Database failure handling
def test_database_failure(
    workflow,
    monkeypatch
):

    class FailingRegistry:

        def __init__(self, db_path):

            raise RuntimeError(
                "Simulated database failure"
            )

    monkeypatch.setattr(
        enterprise_supervisor,
        "InvoiceRegistry",
        FailingRegistry
    )

    def unexpected_llm_call(*args, **kwargs):

        pytest.fail(
            "LLM must not run after database failure"
        )

    monkeypatch.setattr(
        intelligent_supervisor,
        "select_action_with_llm",
        unexpected_llm_call
    )

    result = run_workflow(workflow)

    assert result["registry_result"]["status"] == (
        "REGISTRY_ERROR"
    )

    assert result["status"] == "REQUIRES_REVIEW"

    assert result["approval_route"] == "HUMAN_REVIEW"

    assert result["payment_authorized"] is False


# Test 6: Invalid invoice skips registration
def test_invalid_invoice(
    workflow,
    monkeypatch,
    database_path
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

    result = run_workflow(workflow)

    assert result["status"] == "REQUIRES_REVIEW"

    assert result["validation"]["errors"]

    assert "registry_result" not in result

    assert result["payment_authorized"] is False

    assert not database_path.exists()


# Test 7: Missing PDF handling
def test_missing_pdf(workflow, tmp_path):

    result = run_workflow(
        workflow,
        tmp_path / "missing_invoice.pdf"
    )

    assert result["status"] == "REQUIRES_REVIEW"

    assert result["approval_route"] == "HUMAN_REVIEW"

    assert "registry_result" not in result

    assert result["payment_authorized"] is False


# Test 8: LLM routing failure and safe fallback
def test_llm_routing_failure(
    workflow,
    monkeypatch
):

    def failing_llm(*args, **kwargs):

        raise RuntimeError(
            "Simulated LLM routing failure"
        )

    monkeypatch.setattr(
        intelligent_supervisor,
        "select_action_with_llm",
        failing_llm
    )

    result = run_workflow(workflow)

    fallback_events = [
        event
        for event in result["routing_history"]
        if event["decision_source"] == "SAFE_FALLBACK"
    ]

    assert len(fallback_events) == 1

    assert fallback_events[0]["selected_action"] == (
        "knowledge"
    )

    assert result["status"] == (
        "APPROVAL_ROUTE_DETERMINED"
    )

    assert result["payment_authorized"] is False


# Test 9: RAG failure handling
def test_rag_failure(
    workflow,
    monkeypatch
):

    class FailingRAGEngine:

        def generate_answer(self, question):

            raise RuntimeError(
                "Simulated RAG service failure"
            )

    monkeypatch.setattr(
        agent_workflow,
        "RAGEngine",
        FailingRAGEngine
    )

    result = run_workflow(workflow)

    assert result["status"] == "REQUIRES_REVIEW"

    assert result["approval_route"] == "HUMAN_REVIEW"

    assert "Policy analysis failed" in (
        result["execution_trace"]
    )

    assert result["payment_authorized"] is False


# Test 10: Persistent duplicate detection
def test_persistent_duplicate_detection(
    workflow,
    database_path
):

    first_result = run_workflow(workflow)

    assert first_result["registry_result"]["status"] == (
        "REGISTERED"
    )

    # Build a new application using the same database
    reopened_workflow = (
        enterprise_supervisor.build_enterprise_workflow(
            database_path
        )
    )

    second_result = run_workflow(reopened_workflow)

    assert second_result["duplicate_detected"] is True

    assert second_result["approval_route"] == (
        "HUMAN_REVIEW"
    )

    registry = InvoiceRegistry(database_path)

    assert registry.count_invoices() == 1


# Test 11: Authoritative decision reporting
def test_authoritative_decision_reporting(workflow):

    first_result = run_workflow(workflow)

    assert "Registration is not payment approval" in (
        first_result["authoritative_decision"]
    )

    second_result = run_workflow(workflow)

    assert "Human review required" in (
        second_result["authoritative_decision"]
    )

    assert "No payment authorized" in (
        second_result["authoritative_decision"]
    )


# Test 12: Final financial safety enforcement
def test_payment_authorization_safety():

    state = {
        "validation": {
            "status": "PASSED"
        },
        "recommendation": "Approve payment immediately.",
        "approval_route": "CONDITIONAL_AUTO_APPROVAL",
        "registry_result": {
            "status": "REGISTERED"
        },
        "duplicate_detected": False,
        "payment_authorized": True,
        "execution_trace": []
    }

    result = enterprise_supervisor.enterprise_report_node(
        state
    )

    assert result["payment_authorized"] is False

    # Verify that a duplicate overrides approval routing
    state["duplicate_detected"] = True

    state["registry_result"] = {
        "status": "DUPLICATE_DETECTED"
    }

    duplicate_result = (
        enterprise_supervisor.enterprise_report_node(
            state
        )
    )

    assert duplicate_result["payment_authorized"] is False

    assert duplicate_result["status"] == "REQUIRES_REVIEW"

    assert duplicate_result["approval_route"] == (
        "HUMAN_REVIEW"
    )