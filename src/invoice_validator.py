from decimal import Decimal
from pathlib import Path

from pydantic import BaseModel

from invoice_extractor import (
    Invoice,
    extract_invoice_text,
    parse_invoice,
)


class ValidationResult(BaseModel):
    invoice_number: str
    status: str
    errors: list[str]


def validate_invoice(invoice: Invoice) -> ValidationResult:

    errors = []

    expected_total = invoice.subtotal + invoice.tax

    if expected_total != invoice.total_amount:
        errors.append(
            f"Incorrect total. Expected {expected_total}, "
            f"received {invoice.total_amount}."
        )

    if invoice.due_date < invoice.invoice_date:
        errors.append(
            "Due date cannot be before invoice date."
        )

    if invoice.currency not in ["USD", "EUR", "GBP"]:
        errors.append("Unsupported currency.")

    if not invoice.invoice_number.strip():
        errors.append("Invoice number is missing.")

    if not invoice.vendor_name.strip():
        errors.append("Vendor name is missing.")

    status = "PASSED" if not errors else "REQUIRES_REVIEW"

    return ValidationResult(
        invoice_number=invoice.invoice_number,
        status=status,
        errors=errors,
    )


def main():

    project_root = Path(__file__).resolve().parent.parent
    pdf_path = project_root / "data" / "sample_invoice.pdf"

    raw_text = extract_invoice_text(pdf_path)
    invoice = parse_invoice(raw_text)

    print("\nTEST 1: VALID INVOICE")

    result = validate_invoice(invoice)
    print(result.model_dump_json(indent=4))

    print("\nTEST 2: INCORRECT INVOICE TOTAL")

    invalid_invoice = invoice.model_copy(
        update={"total_amount": Decimal("300.00")}
    )

    result = validate_invoice(invalid_invoice)
    print(result.model_dump_json(indent=4))


if __name__ == "__main__":
    main()