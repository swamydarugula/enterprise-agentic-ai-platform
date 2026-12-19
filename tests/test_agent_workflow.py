import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT / "src"))

import agent_workflow


SAMPLE_PDF = PROJECT_ROOT / "data" / "sample_invoice.pdf"


class MockRAGEngine:

    def generate_answer(self, question):
        return (
            "Invoice qualifies for automated approval "
            "if all policy requirements are satisfied. "
            "Source: invoice_policy.txt | Chunk: 3"
        )


@pytest.fixture
def workflow(monkeypatch):

    monkeypatch.setattr(
        agent_workflow,
        "RAGEngine",
        MockRAGEngine
    )

    return agent_workflow.build_workflow()


# Test 1: Valid invoice
def test_valid_invoice(workflow):

    result = workflow.invoke({
        "pdf_path": str(SAMPLE_PDF),
        "execution_trace": []
    })

    assert result["validation"]["status"] == "PASSED"
    assert result["status"] == "RECOMMENDATION_GENERATED"
    assert "invoice_policy.txt" in result["recommendation"]


# Test 2: Missing PDF
def test_missing_pdf(workflow):

    result = workflow.invoke({
        "pdf_path": str(PROJECT_ROOT / "missing.pdf"),
        "execution_trace": []
    })

    assert result["status"] == "REQUIRES_REVIEW"
    assert "Extraction failed" in result["execution_trace"]
    assert "Routed for human review" in result["execution_trace"]


# Test 3: Incorrect invoice amount
def test_invalid_amount(workflow, monkeypatch):

    original_parser = agent_workflow.parse_invoice

    def invalid_parser(text):
        invoice = original_parser(text)
        from decimal import Decimal
        invoice.total_amount = Decimal("999.00")
        return invoice

    monkeypatch.setattr(
        agent_workflow,
        "parse_invoice",
        invalid_parser
    )

    result = workflow.invoke({
        "pdf_path": str(SAMPLE_PDF),
        "execution_trace": []
    })

    assert result["status"] == "REQUIRES_REVIEW"
    assert result["validation"]["errors"]
    assert "Routed for human review" in result["execution_trace"]


# Test 4: Unsupported currency
def test_unsupported_currency(workflow, monkeypatch):

    original_parser = agent_workflow.parse_invoice

    def invalid_currency_parser(text):
        invoice = original_parser(text)
        invoice.currency = "JPY"
        return invoice

    monkeypatch.setattr(
        agent_workflow,
        "parse_invoice",
        invalid_currency_parser
    )

    result = workflow.invoke({
        "pdf_path": str(SAMPLE_PDF),
        "execution_trace": []
    })

    assert result["status"] == "REQUIRES_REVIEW"
    assert "Unsupported currency." in result["validation"]["errors"]


# Test 5: LLM failure
def test_llm_failure(workflow, monkeypatch):

    class FailingRAGEngine:

        def generate_answer(self, question):
            raise RuntimeError("Simulated API failure")

    monkeypatch.setattr(
        agent_workflow,
        "RAGEngine",
        FailingRAGEngine
    )

    result = workflow.invoke({
        "pdf_path": str(SAMPLE_PDF),
        "execution_trace": []
    })

    assert result["status"] == "REQUIRES_REVIEW"
    assert "Policy analysis failed" in result["execution_trace"]


# Test 6: Execution trace
def test_execution_trace(workflow):

    result = workflow.invoke({
        "pdf_path": str(SAMPLE_PDF),
        "execution_trace": []
    })

    assert result["execution_trace"] == [
        "Extraction completed",
        "Validation: PASSED",
        "Policy recommendation generated",
        "Workflow completed"
    ]