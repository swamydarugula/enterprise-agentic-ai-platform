import sys

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest


PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT / "src"))

from invoice_registry import InvoiceRegistry


# Create an isolated database for each test
@pytest.fixture
def registry(tmp_path):

    database_path = tmp_path / "test_invoice_registry.db"

    return InvoiceRegistry(database_path)


# Sample invoice data
@pytest.fixture
def sample_invoice():

    return {
        "invoice_number": "INV-1001",
        "vendor_name": "Example Office Supplies LLC",
        "total_amount": "270.00",
        "currency": "USD"
    }


# Test 1: Database initialization
def test_database_initialization(registry):

    assert registry.db_path.exists()

    assert registry.count_invoices() == 0


# Test 2: New invoice registration
def test_new_invoice_registration(
    registry,
    sample_invoice
):

    result = registry.register_invoice(sample_invoice)

    assert result["status"] == "REGISTERED"

    assert result["is_duplicate"] is False

    assert registry.count_invoices() == 1


# Test 3: Duplicate invoice detection
def test_duplicate_invoice_detection(
    registry,
    sample_invoice
):

    registry.register_invoice(sample_invoice)

    result = registry.register_invoice(sample_invoice)

    assert result["status"] == "DUPLICATE_DETECTED"

    assert result["is_duplicate"] is True

    assert registry.count_invoices() == 1


# Test 4: Different invoices are accepted
def test_different_invoice_numbers(
    registry,
    sample_invoice
):

    registry.register_invoice(sample_invoice)

    second_invoice = {
        **sample_invoice,
        "invoice_number": "INV-1002"
    }

    result = registry.register_invoice(second_invoice)

    assert result["status"] == "REGISTERED"

    assert registry.count_invoices() == 2


# Test 5: Case-insensitive duplicate detection
def test_case_insensitive_duplicate(
    registry,
    sample_invoice
):

    registry.register_invoice(sample_invoice)

    duplicate_invoice = {
        **sample_invoice,
        "invoice_number": "inv-1001"
    }

    result = registry.register_invoice(duplicate_invoice)

    assert result["is_duplicate"] is True

    assert registry.count_invoices() == 1


# Test 6: Whitespace normalization
def test_whitespace_normalization(
    registry,
    sample_invoice
):

    registry.register_invoice(sample_invoice)

    duplicate_invoice = {
        **sample_invoice,
        "invoice_number": "  INV-1001  "
    }

    result = registry.register_invoice(duplicate_invoice)

    assert result["status"] == "DUPLICATE_DETECTED"

    assert registry.count_invoices() == 1


# Test 7: Empty invoice number rejection
def test_empty_invoice_number(
    registry,
    sample_invoice
):

    invalid_invoice = {
        **sample_invoice,
        "invoice_number": "   "
    }

    with pytest.raises(
        ValueError,
        match="Invoice number cannot be empty"
    ):

        registry.register_invoice(invalid_invoice)

    assert registry.count_invoices() == 0


# Test 8: Persistent database storage
def test_persistent_storage(
    registry,
    sample_invoice
):

    registry.register_invoice(sample_invoice)

    reopened_registry = InvoiceRegistry(
        registry.db_path
    )

    assert reopened_registry.count_invoices() == 1

    assert reopened_registry.is_duplicate(
        "INV-1001"
    ) is True

    result = reopened_registry.register_invoice(
        sample_invoice
    )

    assert result["status"] == "DUPLICATE_DETECTED"


# Test 9: Concurrent duplicate submissions
def test_concurrent_duplicate_submissions(
    registry,
    sample_invoice
):

    workers = 5

    barrier = Barrier(workers)

    def submit_invoice(_):

        barrier.wait(timeout=10)

        return registry.register_invoice(
            sample_invoice
        )

    with ThreadPoolExecutor(
        max_workers=workers
    ) as executor:

        results = list(
            executor.map(
                submit_invoice,
                range(workers)
            )
        )

    registered = [
        result for result in results
        if result["status"] == "REGISTERED"
    ]

    duplicates = [
        result for result in results
        if result["status"] == "DUPLICATE_DETECTED"
    ]

    assert len(registered) == 1

    assert len(duplicates) == 4

    assert registry.count_invoices() == 1


# Test 10: SQL injection protection
def test_sql_injection_protection(
    registry,
    sample_invoice
):

    suspicious_invoice = {
        **sample_invoice,
        "invoice_number": "INV-1001' OR '1'='1"
    }

    result = registry.register_invoice(
        suspicious_invoice
    )

    assert result["status"] == "REGISTERED"

    assert registry.count_invoices() == 1

    retrieved = registry.get_invoice(
        suspicious_invoice["invoice_number"]
    )

    assert retrieved is not None

    registry.register_invoice(sample_invoice)

    assert registry.count_invoices() == 2

    assert registry.get_invoice("INV-1001") is not None


# Test 11: Invoice retrieval
def test_invoice_retrieval(
    registry,
    sample_invoice
):

    registry.register_invoice(sample_invoice)

    record = registry.get_invoice("INV-1001")

    assert record is not None

    assert record["invoice_number"] == "INV-1001"

    assert record["vendor_name"] == (
        "Example Office Supplies LLC"
    )

    assert record["total_amount"] == "270.00"

    assert record["currency"] == "USD"

    assert record["status"] == "REGISTERED"

    assert record["registered_at"]

    assert registry.get_invoice("INV-9999") is None


# Test 12: Payment authorization safety
def test_payment_authorization_safety(
    registry,
    sample_invoice
):

    first_result = registry.register_invoice(
        sample_invoice
    )

    duplicate_result = registry.register_invoice(
        sample_invoice
    )

    assert first_result["payment_authorized"] is False

    assert duplicate_result["payment_authorized"] is False