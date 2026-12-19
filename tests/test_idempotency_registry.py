import sys
import sqlite3

from pathlib import Path
from uuid import uuid4
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from contextlib import closing

import pytest


PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT / "src"))

from idempotency_registry import (
    IdempotencyRegistry,
    simulate_interrupted_operation,
)


# Isolated database for each test
@pytest.fixture
def registry(tmp_path):

    return IdempotencyRegistry(
        tmp_path / "test_idempotency.db"
    )


# Sample invoice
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

    assert registry.count_operations() == 0


# Test 2: New operation registration
def test_new_operation_registration(
    registry,
    sample_invoice
):

    result = registry.register_invoice(
        "OP-001",
        sample_invoice
    )

    assert result["status"] == "REGISTERED"

    assert result["replayed"] is False

    assert result["is_duplicate"] is False

    assert registry.count_invoices() == 1

    assert registry.count_operations() == 1


# Test 3: Identical operation replay
def test_identical_operation_replay(
    registry,
    sample_invoice
):

    first_result = registry.register_invoice(
        "OP-001",
        sample_invoice
    )

    second_result = registry.register_invoice(
        "OP-001",
        sample_invoice
    )

    assert second_result["status"] == "REGISTERED"

    assert second_result["replayed"] is True

    assert second_result["request_hash"] == (
        first_result["request_hash"]
    )

    assert second_result == {
        **first_result,
        "replayed": True
    }

    assert registry.count_invoices() == 1

    assert registry.count_operations() == 1


# Test 4: Genuine duplicate submission
def test_duplicate_invoice_submission(
    registry,
    sample_invoice
):

    registry.register_invoice(
        "OP-001",
        sample_invoice
    )

    result = registry.register_invoice(
        "OP-002",
        sample_invoice
    )

    assert result["status"] == "DUPLICATE_DETECTED"

    assert result["is_duplicate"] is True

    assert result["replayed"] is False

    assert registry.count_invoices() == 1

    assert registry.count_operations() == 2

    # Duplicate operation results must also be replayable
    replay = registry.register_invoice(
        "OP-002",
        sample_invoice
    )

    assert replay["status"] == "DUPLICATE_DETECTED"

    assert replay["replayed"] is True

    assert registry.count_operations() == 2


# Test 5: Conflicting operation
def test_conflicting_operation(
    registry,
    sample_invoice
):

    first_result = registry.register_invoice(
        "OP-001",
        sample_invoice
    )

    modified_invoice = {
        **sample_invoice,
        "total_amount": "999.00"
    }

    result = registry.register_invoice(
        "OP-001",
        modified_invoice
    )

    assert result["status"] == (
        "IDEMPOTENCY_CONFLICT"
    )

    assert result["replayed"] is False

    assert registry.count_invoices() == 1

    assert registry.count_operations() == 1

    assert registry.get_operation("OP-001") == (
        first_result
    )


# Test 6: Request fingerprint consistency
def test_request_fingerprint_consistency(
    registry,
    sample_invoice
):

    equivalent_invoice = {
        "currency": "usd",
        "total_amount": "270.000",
        "vendor_name": "Example Office Supplies LLC ",
        "invoice_number": " inv-1001 "
    }

    first_normalized = registry.normalize_invoice(
        sample_invoice
    )

    second_normalized = registry.normalize_invoice(
        equivalent_invoice
    )

    first_hash = registry.generate_request_hash(
        first_normalized
    )

    second_hash = registry.generate_request_hash(
        second_normalized
    )

    assert first_normalized == second_normalized

    assert first_hash == second_hash

    assert len(first_hash) == 64


# Test 7: Modified request fingerprint
def test_modified_request_fingerprint(
    registry,
    sample_invoice
):

    modified_invoice = {
        **sample_invoice,
        "total_amount": "271.00"
    }

    first_hash = registry.generate_request_hash(
        registry.normalize_invoice(sample_invoice)
    )

    second_hash = registry.generate_request_hash(
        registry.normalize_invoice(modified_invoice)
    )

    assert first_hash != second_hash

    # Verify additional financial fields affect the hash
    first_invoice = {
        **sample_invoice,
        "invoice_date": "2026-12-02",
        "due_date": "2027-01-01"
    }

    second_invoice = {
        **first_invoice,
        "due_date": "2027-01-02"
    }

    assert registry.generate_request_hash(
        registry.normalize_invoice(first_invoice)
    ) != registry.generate_request_hash(
        registry.normalize_invoice(second_invoice)
    )


# Test 8: Empty operation ID
def test_empty_operation_id(
    registry,
    sample_invoice
):

    with pytest.raises(
        ValueError,
        match="Operation ID cannot be empty"
    ):

        registry.register_invoice(
            "   ",
            sample_invoice
        )

    assert registry.count_invoices() == 0

    assert registry.count_operations() == 0


# Test 9: Invalid invoice amounts
def test_invalid_invoice_amount(
    registry,
    sample_invoice
):

    for amount in ("-100.00", "NaN", "Infinity"):

        invalid_invoice = {
            **sample_invoice,
            "total_amount": amount
        }

        with pytest.raises(
            ValueError,
            match="Invoice amount must be finite"
        ):

            registry.register_invoice(
                str(uuid4()),
                invalid_invoice
            )

    assert registry.count_invoices() == 0

    assert registry.count_operations() == 0


# Test 10: Persistent operation recovery
def test_persistent_operation_recovery(
    registry,
    sample_invoice
):

    original_result = registry.register_invoice(
        "OP-001",
        sample_invoice
    )

    reopened_registry = IdempotencyRegistry(
        registry.db_path
    )

    stored_result = reopened_registry.get_operation(
        "OP-001"
    )

    assert stored_result == original_result

    replay_result = reopened_registry.register_invoice(
        "OP-001",
        sample_invoice
    )

    assert replay_result["replayed"] is True

    assert reopened_registry.count_invoices() == 1

    assert reopened_registry.count_operations() == 1


# Test 11: Concurrent identical operations
def test_concurrent_identical_operations(
    registry,
    sample_invoice
):

    workers = 5

    barrier = Barrier(workers)

    def submit_operation(_):

        barrier.wait(timeout=15)

        return registry.register_invoice(
            "OP-001",
            sample_invoice
        )

    with ThreadPoolExecutor(
        max_workers=workers
    ) as executor:

        results = list(
            executor.map(
                submit_operation,
                range(workers)
            )
        )

    assert all(
        result["status"] == "REGISTERED"
        for result in results
    )

    original_operations = [
        result for result in results
        if result["replayed"] is False
    ]

    replayed_operations = [
        result for result in results
        if result["replayed"] is True
    ]

    assert len(original_operations) == 1

    assert len(replayed_operations) == 4

    assert registry.count_invoices() == 1

    assert registry.count_operations() == 1


# Test 12: Concurrent conflicting operations
def test_concurrent_conflicting_operations(
    registry,
    sample_invoice
):

    barrier = Barrier(2)

    def submit_operation(amount):

        invoice = {
            **sample_invoice,
            "total_amount": amount
        }

        barrier.wait(timeout=15)

        return registry.register_invoice(
            "OP-001",
            invoice
        )

    with ThreadPoolExecutor(
        max_workers=2
    ) as executor:

        results = list(
            executor.map(
                submit_operation,
                ["270.00", "999.00"]
            )
        )

    statuses = sorted(
        result["status"]
        for result in results
    )

    assert statuses == [
        "IDEMPOTENCY_CONFLICT",
        "REGISTERED"
    ]

    assert registry.count_invoices() == 1

    assert registry.count_operations() == 1


# Test 13: Atomic transaction rollback
def test_transaction_rollback(
    registry,
    sample_invoice
):

    # Create a temporary fault-injection trigger
    # that prevents operation-result persistence
    with closing(
        sqlite3.connect(registry.db_path)
    ) as connection:

        with connection:

            connection.execute(
                """
                CREATE TRIGGER force_operation_failure
                BEFORE INSERT ON operations
                BEGIN
                    SELECT RAISE(
                        ABORT,
                        'Simulated operation persistence failure'
                    );
                END
                """
            )

    # Invoice insertion occurs before the
    # simulated operation persistence failure
    with pytest.raises(
        sqlite3.IntegrityError,
        match="Simulated operation persistence failure"
    ):

        registry.register_invoice(
            "OP-001",
            sample_invoice
        )

    # Both writes must be rolled back
    assert registry.count_invoices() == 0

    assert registry.count_operations() == 0

    # Remove fault-injection trigger
    with closing(
        sqlite3.connect(registry.db_path)
    ) as connection:

        with connection:

            connection.execute(
                "DROP TRIGGER force_operation_failure"
            )

    # Original operation should now succeed
    result = registry.register_invoice(
        "OP-001",
        sample_invoice
    )

    assert result["status"] == "REGISTERED"

    assert result["replayed"] is False

    assert registry.count_invoices() == 1

    assert registry.count_operations() == 1


# Test 14: Simulated post-commit interruption
def test_post_commit_interruption_recovery(
    registry,
    sample_invoice
):

    with pytest.raises(
        RuntimeError,
        match="Simulated interruption after database commit"
    ):

        simulate_interrupted_operation(
            registry,
            "OP-001",
            sample_invoice
        )

    assert registry.count_invoices() == 1

    assert registry.count_operations() == 1

    reopened_registry = IdempotencyRegistry(
        registry.db_path
    )

    result = reopened_registry.register_invoice(
        "OP-001",
        sample_invoice
    )

    assert result["status"] == "REGISTERED"

    assert result["replayed"] is True

    assert reopened_registry.count_invoices() == 1

    assert reopened_registry.count_operations() == 1


# Test 15: Financial authorization safety
def test_payment_authorization_safety(
    registry,
    sample_invoice
):

    new_result = registry.register_invoice(
        "OP-001",
        sample_invoice
    )

    replay_result = registry.register_invoice(
        "OP-001",
        sample_invoice
    )

    duplicate_result = registry.register_invoice(
        "OP-002",
        sample_invoice
    )

    modified_invoice = {
        **sample_invoice,
        "total_amount": "999.00"
    }

    conflict_result = registry.register_invoice(
        "OP-001",
        modified_invoice
    )

    for result in (
        new_result,
        replay_result,
        duplicate_result,
        conflict_result
    ):

        assert result["payment_authorized"] is False

    assert registry.count_invoices() == 1

    assert registry.count_operations() == 2