import sys
import json
from pathlib import Path
from decimal import Decimal

import pytest


PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT / "src"))

import agent_workflow
import intelligent_supervisor as supervisor


SAMPLE_PDF = PROJECT_ROOT / "data" / "sample_invoice.pdf"


# Mock RAG engine to prevent API charges
class MockRAGEngine:

    def generate_answer(self, question):
        return (
            "Invoice is eligible for conditional approval. "
            "Remaining policy checks are required. "
            "Source: invoice_policy.txt | Chunk: 3"
        )


@pytest.fixture
def workflow(monkeypatch):

    monkeypatch.setattr(
        agent_workflow,
        "RAGEngine",
        MockRAGEngine
    )

    return supervisor.build_intelligent_workflow()


@pytest.fixture
def validated_state():

    return {
        "invoice": {
            "invoice_number": "INV-1001",
            "total_amount": "270.00",
            "currency": "USD"
        },
        "validation": {
            "status": "PASSED",
            "errors": []
        },
        "status": "PASSED",
        "execution_trace": [],
        "routing_history": [],
        "payment_authorized": False
    }


def run_workflow(workflow):

    return workflow.invoke(
        {
            "pdf_path": str(SAMPLE_PDF),
            "execution_trace": [],
            "routing_history": [],
            "payment_authorized": False
        },
        config={"recursion_limit": 25}
    )


# Test 1: Mandatory extraction
def test_mandatory_extraction():

    state = {}

    assert supervisor.get_allowed_actions(state) == [
        "extract"
    ]


# Test 2: Mandatory validation
def test_mandatory_validation():

    state = {
        "invoice": {
            "invoice_number": "INV-1001"
        }
    }

    assert supervisor.get_allowed_actions(state) == [
        "validate"
    ]


# Tests 3-5: Permitted LLM decisions
@pytest.mark.parametrize(
    "action",
    [
        "knowledge",
        "compliance",
        "human_review"
    ]
)
def test_permitted_llm_actions(
    monkeypatch,
    validated_state,
    action
):

    monkeypatch.setattr(
        supervisor,
        "select_action_with_llm",
        lambda state, allowed: {
            "next_action": action,
            "reason": "Simulated valid LLM decision"
        }
    )

    result = supervisor.intelligent_supervisor_node(
        validated_state
    )

    assert result["next_action"] == action

    assert result["routing_history"][-1][
        "decision_source"
    ] == "LLM"

    assert result["payment_authorized"] is False


# Test 6: Unauthorized LLM action
def test_unauthorized_action(
    monkeypatch,
    validated_state
):

    monkeypatch.setattr(
        supervisor,
        "select_action_with_llm",
        lambda state, allowed: {
            "next_action": "authorize_payment",
            "reason": "Simulated unauthorized action"
        }
    )

    result = supervisor.intelligent_supervisor_node(
        validated_state
    )

    assert result["next_action"] == "knowledge"

    assert result["routing_history"][-1][
        "decision_source"
    ] == "SAFE_FALLBACK"

    assert result["payment_authorized"] is False


# Test 7: Invalid JSON response
def test_invalid_json_response(
    monkeypatch,
    validated_state
):

    def invalid_response(state, allowed):

        raise json.JSONDecodeError(
            "Invalid JSON",
            "invalid response",
            0
        )

    monkeypatch.setattr(
        supervisor,
        "select_action_with_llm",
        invalid_response
    )

    result = supervisor.intelligent_supervisor_node(
        validated_state
    )

    assert result["next_action"] == "knowledge"

    assert result["routing_history"][-1][
        "decision_source"
    ] == "SAFE_FALLBACK"


# Test 8: LLM API failure
def test_llm_api_failure(
    monkeypatch,
    validated_state
):

    def failing_llm(state, allowed):

        raise RuntimeError("Simulated API failure")

    monkeypatch.setattr(
        supervisor,
        "select_action_with_llm",
        failing_llm
    )

    result = supervisor.intelligent_supervisor_node(
        validated_state
    )

    assert result["next_action"] == "knowledge"

    assert result["routing_history"][-1][
        "decision_source"
    ] == "SAFE_FALLBACK"

    assert result["payment_authorized"] is False


# Test 9: Invalid invoice must go to human review
def test_invalid_invoice(workflow, monkeypatch):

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

    def unexpected_llm_call(state, allowed):

        pytest.fail(
            "LLM must not be called for invalid invoices"
        )

    monkeypatch.setattr(
        supervisor,
        "select_action_with_llm",
        unexpected_llm_call
    )

    result = run_workflow(workflow)

    assert result["status"] == "REQUIRES_REVIEW"

    assert result["approval_route"] == "HUMAN_REVIEW"

    assert result["payment_authorized"] is False


# Tests 10-11: Dynamic agent ordering
@pytest.mark.parametrize(
    "first_action",
    ["knowledge", "compliance"]
)
def test_dynamic_agent_ordering(
    workflow,
    monkeypatch,
    first_action
):

    monkeypatch.setattr(
        supervisor,
        "select_action_with_llm",
        lambda state, allowed: {
            "next_action": first_action,
            "reason": "Testing dynamic agent ordering"
        }
    )

    result = run_workflow(workflow)

    actions = [
        event["selected_action"]
        for event in result["routing_history"]
    ]

    assert actions[0] == "extract"

    assert actions[1] == "validate"

    assert actions[2] == first_action

    assert "knowledge" in actions

    assert "compliance" in actions

    assert actions[-1] == "report"

    assert result["status"] == (
        "APPROVAL_ROUTE_DETERMINED"
    )

    assert result["payment_authorized"] is False


# Test 12: Final payment safety enforcement
def test_payment_safety():

    state = {
        "validation": {
            "status": "PASSED"
        },
        "recommendation": "Approve immediately.",
        "approval_route": "CONDITIONAL_AUTO_APPROVAL",
        "payment_authorized": True,
        "execution_trace": []
    }

    result = supervisor.final_report_node(state)

    assert result["payment_authorized"] is False