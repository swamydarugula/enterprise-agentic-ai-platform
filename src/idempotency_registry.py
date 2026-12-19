import json
import sqlite3
import hashlib

from pathlib import Path
from uuid import uuid4
from decimal import Decimal
from datetime import datetime, timezone
from contextlib import closing


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATABASE_PATH = (
    PROJECT_ROOT / "data" / "idempotency_registry.db"
)


class IdempotencyRegistry:

    def __init__(self, db_path=DATABASE_PATH):

        self.db_path = Path(db_path)

        self.db_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.initialize_database()


    # Initialize persistent database
    def initialize_database(self):

        with closing(
            sqlite3.connect(self.db_path, timeout=15)
        ) as connection:

            with connection:

                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS invoices (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        invoice_number TEXT NOT NULL UNIQUE,
                        vendor_name TEXT NOT NULL,
                        total_amount TEXT NOT NULL,
                        currency TEXT NOT NULL,
                        operation_id TEXT NOT NULL,
                        registered_at TEXT NOT NULL
                    )
                    """
                )

                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS operations (
                        operation_id TEXT PRIMARY KEY,
                        request_hash TEXT NOT NULL,
                        result_json TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    )
                    """
                )


    # Normalize invoice data
    @staticmethod
    def normalize_invoice(invoice):

        invoice_number = str(
            invoice["invoice_number"]
        ).strip().upper()

        vendor_name = str(
            invoice["vendor_name"]
        ).strip()

        currency = str(
            invoice["currency"]
        ).strip().upper()

        amount = Decimal(
            str(invoice["total_amount"])
        )

        if not invoice_number:

            raise ValueError(
                "Invoice number cannot be empty."
            )

        if not vendor_name:

            raise ValueError(
                "Vendor name cannot be empty."
            )

        if not amount.is_finite() or amount < 0:

            raise ValueError(
                "Invoice amount must be finite "
                "and non-negative."
            )

        if currency not in {"USD", "EUR", "GBP"}:

            raise ValueError(
                "Unsupported currency."
            )

        normalized_invoice = {
            "invoice_number": invoice_number,
            "vendor_name": vendor_name,
            "total_amount": format(
                amount.normalize(), "f"
            ),
            "currency": currency
        }

        # Include additional financial fields
        # when supplied by the invoice extractor
        for field in (
            "invoice_date",
            "due_date",
            "subtotal",
            "tax"
        ):

            if field in invoice:

                if field in {"subtotal", "tax"}:

                    value = Decimal(str(invoice[field]))

                    if not value.is_finite() or value < 0:

                        raise ValueError(
                            f"Invalid financial field: {field}"
                        )

                    normalized_invoice[field] = format(
                        value.normalize(), "f"
                    )

                else:

                    normalized_invoice[field] = str(
                        invoice[field]
                    ).strip()

        return normalized_invoice


    # Generate deterministic SHA-256 fingerprint
    @staticmethod
    def generate_request_hash(invoice):

        canonical_json = json.dumps(
            invoice,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False
        )

        return hashlib.sha256(
            canonical_json.encode("utf-8")
        ).hexdigest()


    # Register invoice with idempotency protection
    def register_invoice(self, operation_id, invoice):

        if not isinstance(operation_id, str):

            raise ValueError(
                "Operation ID must be a string."
            )

        operation_id = operation_id.strip()

        if not operation_id:

            raise ValueError(
                "Operation ID cannot be empty."
            )

        normalized = self.normalize_invoice(invoice)

        request_hash = self.generate_request_hash(
            normalized
        )

        invoice_number = normalized[
            "invoice_number"
        ]

        timestamp = datetime.now(
            timezone.utc
        ).isoformat()

        with closing(
            sqlite3.connect(
                self.db_path,
                timeout=15
            )
        ) as connection:

            connection.row_factory = sqlite3.Row

            with connection:

                # Acquire transaction write lock
                connection.execute("BEGIN IMMEDIATE")

                existing_operation = connection.execute(
                    """
                    SELECT request_hash, result_json
                    FROM operations
                    WHERE operation_id = ?
                    """,
                    (operation_id,)
                ).fetchone()

                # Previously executed operation
                if existing_operation is not None:

                    if (
                        existing_operation["request_hash"]
                        != request_hash
                    ):

                        return {
                            "operation_id": operation_id,
                            "invoice_number": invoice_number,
                            "status": "IDEMPOTENCY_CONFLICT",
                            "replayed": False,
                            "payment_authorized": False,
                            "message": (
                                "Operation ID was previously "
                                "used with different invoice data."
                            )
                        }

                    saved_result = json.loads(
                        existing_operation["result_json"]
                    )

                    return {
                        **saved_result,
                        "replayed": True
                    }

                # Register new invoice atomically
                cursor = connection.execute(
                    """
                    INSERT INTO invoices (
                        invoice_number,
                        vendor_name,
                        total_amount,
                        currency,
                        operation_id,
                        registered_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(invoice_number)
                    DO NOTHING
                    """,
                    (
                        invoice_number,
                        normalized["vendor_name"],
                        normalized["total_amount"],
                        normalized["currency"],
                        operation_id,
                        timestamp
                    )
                )

                if cursor.rowcount == 1:

                    result = {
                        "operation_id": operation_id,
                        "invoice_number": invoice_number,
                        "status": "REGISTERED",
                        "is_duplicate": False,
                        "replayed": False,
                        "request_hash": request_hash,
                        "payment_authorized": False,
                        "message": (
                            "Invoice registered successfully."
                        )
                    }

                else:

                    result = {
                        "operation_id": operation_id,
                        "invoice_number": invoice_number,
                        "status": "DUPLICATE_DETECTED",
                        "is_duplicate": True,
                        "replayed": False,
                        "request_hash": request_hash,
                        "payment_authorized": False,
                        "message": (
                            "Invoice already registered under "
                            "a different operation."
                        )
                    }

                # Persist operation result inside
                # the same database transaction
                connection.execute(
                    """
                    INSERT INTO operations (
                        operation_id,
                        request_hash,
                        result_json,
                        created_at
                    )
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        operation_id,
                        request_hash,
                        json.dumps(result),
                        timestamp
                    )
                )

                return result


    # Count registered invoices
    def count_invoices(self):

        with closing(
            sqlite3.connect(self.db_path, timeout=15)
        ) as connection:

            return connection.execute(
                "SELECT COUNT(*) FROM invoices"
            ).fetchone()[0]


    # Count recorded operations
    def count_operations(self):

        with closing(
            sqlite3.connect(self.db_path, timeout=15)
        ) as connection:

            return connection.execute(
                "SELECT COUNT(*) FROM operations"
            ).fetchone()[0]


    # Retrieve saved operation
    def get_operation(self, operation_id):

        with closing(
            sqlite3.connect(self.db_path, timeout=15)
        ) as connection:

            record = connection.execute(
                """
                SELECT result_json
                FROM operations
                WHERE operation_id = ?
                """,
                (operation_id,)
            ).fetchone()

            if record is None:

                return None

            return json.loads(record[0])


# Simulate interruption after transaction commit
def simulate_interrupted_operation(
    registry,
    operation_id,
    invoice
):

    registry.register_invoice(
        operation_id,
        invoice
    )

    raise RuntimeError(
        "Simulated interruption after database commit."
    )


def main():

    print("=" * 60)
    print("ENTERPRISE AGENTIC AI PLATFORM")
    print("Level 3: Idempotency and Recovery Engineering")
    print("=" * 60)

    demo_database = (
        PROJECT_ROOT
        / "data"
        / f"idempotency_demo_{uuid4()}.db"
    )

    registry = IdempotencyRegistry(
        demo_database
    )

    invoice = {
        "invoice_number": "INV-1001",
        "vendor_name": "Example Office Supplies LLC",
        "total_amount": "270.00",
        "currency": "USD"
    }

    operation_id = str(uuid4())

    # Scenario 1: Simulated interruption
    print("\n[SCENARIO 1] Simulating interruption")

    try:

        simulate_interrupted_operation(
            registry,
            operation_id,
            invoice
        )

    except RuntimeError as error:

        print(error)

    # Scenario 2: Reopen database and retry
    print("\n[SCENARIO 2] Recovering same operation")

    recovered_registry = IdempotencyRegistry(
        demo_database
    )

    replay_result = recovered_registry.register_invoice(
        operation_id,
        invoice
    )

    print(json.dumps(replay_result, indent=4))

    # Scenario 3: Genuine duplicate submission
    print("\n[SCENARIO 3] New duplicate submission")

    duplicate_result = recovered_registry.register_invoice(
        str(uuid4()),
        invoice
    )

    print(json.dumps(duplicate_result, indent=4))

    # Scenario 4: Same key with changed data
    print("\n[SCENARIO 4] Conflicting operation")

    modified_invoice = {
        **invoice,
        "total_amount": "999.00"
    }

    conflict_result = recovered_registry.register_invoice(
        operation_id,
        modified_invoice
    )

    print(json.dumps(conflict_result, indent=4))

    invoice_count = recovered_registry.count_invoices()

    operation_count = recovered_registry.count_operations()

    # Verify recovery and safety behavior
    assert replay_result["status"] == "REGISTERED"

    assert replay_result["replayed"] is True

    assert duplicate_result["status"] == (
        "DUPLICATE_DETECTED"
    )

    assert conflict_result["status"] == (
        "IDEMPOTENCY_CONFLICT"
    )

    assert invoice_count == 1

    assert operation_count == 2

    assert all(
        result["payment_authorized"] is False
        for result in (
            replay_result,
            duplicate_result,
            conflict_result
        )
    )

    report = {
        "recovery_result": replay_result,
        "duplicate_result": duplicate_result,
        "conflict_result": conflict_result,
        "registered_invoices": invoice_count,
        "recorded_operations": operation_count,
        "payment_authorized": False
    }

    output_path = (
        PROJECT_ROOT
        / "docs"
        / "idempotency_results.json"
    )

    output_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print("IDEMPOTENCY EXECUTION SUMMARY")
    print("=" * 60)

    print("Operation recovery: SUCCESSFUL")

    print("Safe replay:", replay_result["replayed"])

    print(
        "Duplicate detection:",
        duplicate_result["status"]
    )

    print(
        "Conflict detection:",
        conflict_result["status"]
    )

    print("Registered invoices:", invoice_count)

    print("Recorded operations:", operation_count)

    print("Payment authorized: False")

    print(f"\nDatabase saved to: {demo_database}")

    print(f"Report saved to: {output_path}")


if __name__ == "__main__":

    main()