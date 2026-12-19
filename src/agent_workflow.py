import json
from pathlib import Path
from typing import TypedDict

from langgraph.graph import StateGraph, START, END

from invoice_extractor import (
    extract_invoice_text,
    parse_invoice,
)

from invoice_validator import validate_invoice
from rag_engine import RAGEngine


PROJECT_ROOT = Path(__file__).resolve().parent.parent


# Shared workflow state
class InvoiceState(TypedDict, total=False):
    pdf_path: str
    invoice: dict
    validation: dict
    recommendation: str
    status: str
    execution_trace: list[str]


# Node 1: Extract invoice information
def extraction_node(state: InvoiceState):

    print("\n[EXTRACTION NODE] Processing invoice...")

    try:
        raw_text = extract_invoice_text(
            Path(state["pdf_path"])
        )

        invoice = parse_invoice(raw_text)

        return {
            "invoice": invoice.model_dump(mode="json"),
            "status": "EXTRACTED",
            "execution_trace": ["Extraction completed"]
        }

    except Exception as error:

        return {
            "status": "EXTRACTION_FAILED",
            "validation": {
                "errors": [str(error)]
            },
            "execution_trace": ["Extraction failed"]
        }


# Node 2: Validate invoice
def validation_node(state: InvoiceState):

    print("\n[VALIDATION NODE] Checking business rules...")

    from invoice_extractor import Invoice

    invoice = Invoice.model_validate(state["invoice"])

    result = validate_invoice(invoice)

    return {
        "validation": result.model_dump(mode="json"),
        "status": result.status,
        "execution_trace": state["execution_trace"] + [
            f"Validation: {result.status}"
        ]
    }


# Conditional routing
def route_extraction(state: InvoiceState):

    if state["status"] == "EXTRACTED":
        return "validate"

    return "human_review"


def route_validation(state: InvoiceState):

    if state["status"] == "PASSED":
        return "knowledge"

    return "human_review"


# Node 3: Retrieve policy and generate recommendation
def knowledge_node(state: InvoiceState):

    print("\n[KNOWLEDGE NODE] Consulting Hybrid RAG...")

    invoice = state["invoice"]

    question = (
        f"What approval is required for an invoice "
        f"worth {invoice['total_amount']} "
        f"{invoice['currency']}? "
        f"Explain the relevant policy requirements."
    )

    try:
        engine = RAGEngine()

        recommendation = engine.generate_answer(question)

        if not recommendation.strip():
            raise ValueError("Empty RAG response")

        return {
            "recommendation": recommendation,
            "status": "RECOMMENDATION_GENERATED",
            "execution_trace": state["execution_trace"] + [
                "Policy recommendation generated"
            ]
        }

    except Exception as error:

        return {
            "status": "REQUIRES_REVIEW",
            "recommendation": (
                f"Policy analysis failed: {error}"
            ),
            "execution_trace": state["execution_trace"] + [
                "Policy analysis failed"
            ]
        }


# Node 4: Human review routing
def human_review_node(state: InvoiceState):

    print("\n[HUMAN REVIEW NODE] Exception detected.")

    return {
        "status": "REQUIRES_REVIEW",
        "recommendation": (
            "Invoice requires human review. "
            "No payment has been authorized."
        ),
        "execution_trace": state["execution_trace"] + [
            "Routed for human review"
        ]
    }


# Node 5: Final report
def report_node(state: InvoiceState):

    print("\n[REPORT NODE] Finalizing workflow...")

    return {
        "execution_trace": state["execution_trace"] + [
            "Workflow completed"
        ]
    }


# Build LangGraph workflow
def build_workflow():

    workflow = StateGraph(InvoiceState)

    workflow.add_node("extract", extraction_node)
    workflow.add_node("validate", validation_node)
    workflow.add_node("knowledge", knowledge_node)
    workflow.add_node("human_review", human_review_node)
    workflow.add_node("report", report_node)

    workflow.add_edge(START, "extract")

    workflow.add_conditional_edges(
        "extract",
        route_extraction,
        {
            "validate": "validate",
            "human_review": "human_review"
        }
    )

    workflow.add_conditional_edges(
        "validate",
        route_validation,
        {
            "knowledge": "knowledge",
            "human_review": "human_review"
        }
    )

    workflow.add_edge("knowledge", "report")
    workflow.add_edge("human_review", "report")
    workflow.add_edge("report", END)

    return workflow.compile()


def main():

    print("=" * 60)
    print("ENTERPRISE AGENTIC AI PLATFORM")
    print("Level 3: LangGraph Invoice Workflow")
    print("=" * 60)

    app = build_workflow()

    initial_state = {
        "pdf_path": str(
            PROJECT_ROOT / "data" / "sample_invoice.pdf"
        ),
        "execution_trace": []
    }

    result = app.invoke(initial_state)

    print("\nFINAL WORKFLOW REPORT")
    print("=" * 60)

    print(json.dumps(result, indent=4))

    output_path = (
        PROJECT_ROOT / "docs" / "agent_workflow_results.json"
    )

    output_path.write_text(
        json.dumps(result, indent=4),
        encoding="utf-8"
    )

    print(f"\nReport saved to: {output_path}")


if __name__ == "__main__":
    main()