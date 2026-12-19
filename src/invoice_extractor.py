import re
from pathlib import Path
from datetime import date
from decimal import Decimal

from pypdf import PdfReader
from pydantic import BaseModel, Field


class Invoice(BaseModel):
    invoice_number: str
    vendor_name: str
    invoice_date: date
    due_date: date
    currency: str
    subtotal: Decimal = Field(ge=0)
    tax: Decimal = Field(ge=0)
    total_amount: Decimal = Field(ge=0)


def extract_invoice_text(pdf_path: Path) -> str:
    if not pdf_path.is_file():
        raise FileNotFoundError(
            f"Invoice not found: {pdf_path}"
        )

    reader = PdfReader(pdf_path)

    text = "\n".join(
        page.extract_text() or ""
        for page in reader.pages
    ).strip()

    if not text:
        raise ValueError("No readable PDF text found.")

    return text


def extract_field(text: str, label: str) -> str:
    pattern = rf"^[ \t]*{re.escape(label)}:[ \t]*([^\r\n]+)"

    match = re.search(
        pattern, text, re.IGNORECASE | re.MULTILINE
    )

    if not match:
        raise ValueError(f"Missing field: {label}")

    return match.group(1).strip()


def parse_amount(value: str) -> Decimal:
    return Decimal(
        value.replace("$", "").replace(",", "").strip()
    )


def parse_invoice(text: str) -> Invoice:
    return Invoice(
        invoice_number=extract_field(text, "Invoice Number"),
        vendor_name=extract_field(text, "Vendor"),
        invoice_date=extract_field(text, "Invoice Date"),
        due_date=extract_field(text, "Due Date"),
        currency=extract_field(text, "Currency"),
        subtotal=parse_amount(
            extract_field(text, "Subtotal")
        ),
        tax=parse_amount(
            extract_field(text, "Tax")
        ),
        total_amount=parse_amount(
            extract_field(text, "Total Amount")
        ),
    )


def main():
    print("=" * 50)
    print("ENTERPRISE AGENTIC AI PLATFORM")
    print("Level 1: Structured Invoice Extraction")
    print("=" * 50)

    project_root = Path(__file__).resolve().parent.parent
    pdf_path = project_root / "data" / "sample_invoice.pdf"

    try:
        raw_text = extract_invoice_text(pdf_path)
        invoice = parse_invoice(raw_text)

        print("\nStructured invoice extracted successfully!")
        print(invoice.model_dump_json(indent=4))

    except Exception as error:
        print(f"\nError: {error}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()