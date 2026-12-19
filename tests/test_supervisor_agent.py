import sys
from pathlib import Path
from decimal import Decimal

import pytest


PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT / "src"))

import agent_workflow
import supervisor_agent


SAMPLE_PDF = PROJECT_ROOT / "data" / "sample_invoice.pdf"


# Mock LLM to avoid API charges
class MockRAGEngine:

    def generate_answer(self, question):
        return (
            "Invoice policy recommendation generated. "
            "Source: invoice_policy.txt | Chunk: 3"
        )


@pytest.fixture
def workflow(monkeypatch):

    monkeypatch.setattr(
        agent_workflow,
        "RAGEngine",
        MockRAGEngine
    )

    return supervisor_agent.build_supervisor_workflow()


# Helper function to simulate different invoices
def configure_invoice(
    monkeypatch,
    amount,
    currency="USD",
    invalid=False
):

    original_parser = agent_workflow.parse_invoice

    def modified_parser(text):

        invoice = original_parser(text)

        invoice.subtotal = Decimal(amount)
        invoice.tax = Decimal("0.00")
        invoice.total_amount = Decimal(amount)
        invoice.currency = currency

        if invalid:
            invoice.total_amount += Decimal("100.00")

        return invoice

    monkeypatch.setattr(
        agent_workflow,
        "parse_invoice",
        modified_parser
    )


# Helper function to execute workflow
def run_workflow(workflow, pdf_path=SAMPLE_PDF):

    return workflow.invoke(
        {
            "pdf_path": str(pdf_path),
            "execution_trace": [],
            "payment_authorized": False
        },
        config={"recursion_limit": 25}
    )


# Tests 1-5: Approval threshold boundaries
@pytest.mark.parametrize(
    "amount,expected_route",
    [
        ("270.00", "CONDITIONAL_AUTO_APPROVAL"),
        ("1000.00", "CONDITIONAL_AUTO_APPROVAL"),
        ("1001.00", "MANAGER_APPROVAL"),
        ("10000.00", "MANAGER_APPROVAL"),
        ("10001.00", "FINANCE_DIRECTOR_APPROVAL"),
    ]
)
def test_approval_thresholds(
    workflow,
    monkeypatch,
    amount,
    expected_route
):

    configure_invoice(monkeypatch, amount)

    result = run_workflow(workflow)

    assert result["validation"]["status"] == "PASSED"

    assert result["approval_route"] == expected_route

    assert result["status"] == "APPROVAL_ROUTE_DETERMINED"

    assert result["payment_authorized"] is False


# Test 6: Non-USD invoice
def test_non_usd_invoice(workflow, monkeypatch):

    configure_invoice(
        monkeypatch,
        "500.00",
        currency="EUR"
    )

    result = run_workflow(workflow)

    assert result["approval_route"] == "HUMAN_REVIEW"

    assert result["payment_authorized"] is False


# Test 7: Incorrect invoice amount
def test_invalid_invoice(workflow, monkeypatch):

    configure_invoice(
        monkeypatch,
        "500.00",
        invalid=True
    )

    result = run_workflow(workflow)

    assert result["status"] == "REQUIRES_REVIEW"

    assert result["approval_route"] == "HUMAN_REVIEW"

    assert result["validation"]["errors"]

    assert result["payment_authorized"] is False


# Test 8: Missing PDF
def test_missing_pdf(workflow, tmp_path):

    result = run_workflow(
        workflow,
        tmp_path / "missing_invoice.pdf"
    )

    assert result["status"] == "REQUIRES_REVIEW"

    assert result["approval_route"] == "HUMAN_REVIEW"

    assert result["payment_authorized"] is False


# Test 9: Simulated LLM failure
def test_llm_failure(workflow, monkeypatch):

    class FailingRAGEngine:

        def generate_answer(self, question):
            raise RuntimeError("Simulated API failure")

    monkeypatch.setattr(
        agent_workflow,
        "RAGEngine",
        FailingRAGEngine
    )

    result = run_workflow(workflow)

    assert result["status"] == "REQUIRES_REVIEW"

    assert result["approval_route"] == "HUMAN_REVIEW"

    assert result["payment_authorized"] is False

    assert "Policy analysis failed" in result["execution_trace"]


# Test 10: Payment safety and execution trace
def test_payment_safety(workflow):

    result = run_workflow(workflow)

    assert result["payment_authorized"] is False

    expected_trace = [
        "Supervisor delegated to extract",
        "Extraction completed",
        "Supervisor delegated to validate",
        "Validation: PASSED",
        "Supervisor delegated to knowledge",
        "Policy recommendation generated",
        "Supervisor delegated to compliance",
        "Compliance route: CONDITIONAL_AUTO_APPROVAL",
        "Supervisor delegated to report",
        "Workflow completed"
    ]

    assert result["execution_trace"] == expected_trace