
import sys
from pathlib import Path
from datetime import date
from decimal import Decimal

import pytest

sys.path.insert(
    0,
    str(Path(__file__).resolve().parent.parent / "src")
)

from invoice_extractor import Invoice
from invoice_validator import validate_invoice


@pytest.fixture
def sample_invoice():
    return Invoice(
        invoice_number="INV-1001",
        vendor_name="Example Office Supplies LLC",
        invoice_date=date(2026, 12, 2),
        due_date=date(2027, 1, 1),
        currency="USD",
        subtotal=Decimal("250.00"),
        tax=Decimal("20.00"),
        total_amount=Decimal("270.00"),
    )


def test_valid_invoice(sample_invoice):
    result = validate_invoice(sample_invoice)
    assert result.status == "PASSED"
    assert result.errors == []


def test_incorrect_total(sample_invoice):
    sample_invoice.total_amount = Decimal("300.00")
    result = validate_invoice(sample_invoice)
    assert result.status == "REQUIRES_REVIEW"
    assert any("Incorrect total" in e for e in result.errors)


def test_invalid_due_date(sample_invoice):
    sample_invoice.due_date = date(2026, 12, 1)
    result = validate_invoice(sample_invoice)
    assert result.status == "REQUIRES_REVIEW"


def test_unsupported_currency(sample_invoice):
    sample_invoice.currency = "XYZ"
    result = validate_invoice(sample_invoice)
    assert result.status == "REQUIRES_REVIEW"


def test_missing_invoice_number(sample_invoice):
    sample_invoice.invoice_number = ""
    result = validate_invoice(sample_invoice)
    assert result.status == "REQUIRES_REVIEW"


def test_missing_vendor_name(sample_invoice):
    sample_invoice.vendor_name = ""
    result = validate_invoice(sample_invoice)
    assert result.status == "REQUIRES_REVIEW"
