import json
import sqlite3

from pathlib import Path
from contextlib import closing
from time import perf_counter

from idempotency_registry import IdempotencyRegistry

from invoice_extractor import (
    extract_invoice_text,
    parse_invoice
)

from invoice_validator import validate_invoice


PROJECT_ROOT = Path(__file__).resolve().parent.parent

REGISTRY_PATH = (
    PROJECT_ROOT / "data" / "resilient_registry.db"
)

SAMPLE_INVOICE_PATH = (
    PROJECT_ROOT / "data" / "sample_invoice.pdf"
)

REPORT_PATH = (
    PROJECT_ROOT / "docs" / "enterprise_database_results.json"
)

DEMO_OPERATION_ID = (
    "enterprise-database:sample-invoice:v1"
)


# Shared enterprise database interface
class EnterpriseDatabase:

    def __init__(self, db_path=REGISTRY_PATH):

        self.db_path = Path(db_path)


    # Initialize shared database
    def initialize(self):

        self.db_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        registry = IdempotencyRegistry(
            self.db_path
        )

        return {
            "status": "INITIALIZED",
            "database_path": str(self.db_path),
            "registered_invoices": (
                registry.count_invoices()
            ),
            "recorded_operations": (
                registry.count_operations()
            ),
            "payment_authorized": False
        }


    # Register a validated synthetic invoice
    def register_sample_invoice(self):

        if not SAMPLE_INVOICE_PATH.is_file():

            raise FileNotFoundError(
                "Sample invoice PDF was not found."
            )

        raw_text = extract_invoice_text(
            SAMPLE_INVOICE_PATH
        )

        invoice = parse_invoice(
            raw_text
        )

        validation = validate_invoice(
            invoice
        )

        if validation.status != "PASSED":

            return {
                "status": "REQUIRES_REVIEW",
                "validation": validation.model_dump(
                    mode="json"
                ),
                "payment_authorized": False
            }

        registry = IdempotencyRegistry(
            self.db_path
        )

        result = registry.register_invoice(
            DEMO_OPERATION_ID,
            invoice.model_dump(mode="json")
        )

        return {
            **result,
            "validation_status": validation.status,
            "payment_authorized": False
        }


    # Open database in read-only mode
    def read_only_connection(self):

        if not self.db_path.is_file():

            raise FileNotFoundError(
                "Enterprise database is unavailable."
            )

        database_uri = (
            self.db_path.resolve().as_uri()
            + "?mode=ro"
        )

        connection = sqlite3.connect(
            database_uri,
            uri=True,
            timeout=10
        )

        connection.row_factory = sqlite3.Row

        return connection


    # Read an invoice using parameterized SQL
    def lookup_invoice(self, invoice_number):

        if not isinstance(invoice_number, str):

            raise ValueError(
                "Invoice number must be a string."
            )

        invoice_number = (
            invoice_number.strip().upper()
        )

        if not invoice_number:

            return {
                "status": "INVALID_REQUEST",
                "payment_authorized": False
            }

        if not self.db_path.is_file():

            return {
                "status": "REGISTRY_UNAVAILABLE",
                "payment_authorized": False
            }

        start_time = perf_counter()

        try:

            with closing(
                self.read_only_connection()
            ) as connection:

                record = connection.execute(
                    """
                    SELECT
                        invoice_number,
                        vendor_name,
                        total_amount,
                        currency,
                        operation_id,
                        registered_at
                    FROM invoices
                    WHERE invoice_number = ?
                    """,
                    (invoice_number,)
                ).fetchone()

        except sqlite3.Error:

            return {
                "status": "REGISTRY_ERROR",
                "payment_authorized": False
            }

        latency_ms = round(
            (perf_counter() - start_time) * 1000,
            2
        )

        if record is None:

            return {
                "status": "NOT_FOUND",
                "invoice_number": invoice_number,
                "latency_ms": latency_ms,
                "payment_authorized": False
            }

        return {
            "status": "FOUND",
            "invoice": dict(record),
            "latency_ms": latency_ms,
            "payment_authorized": False
        }


    # Retrieve database statistics
    def get_statistics(self):

        with closing(
            self.read_only_connection()
        ) as connection:

            invoice_count = connection.execute(
                "SELECT COUNT(*) FROM invoices"
            ).fetchone()[0]

            operation_count = connection.execute(
                "SELECT COUNT(*) FROM operations"
            ).fetchone()[0]

        return {
            "registered_invoices": invoice_count,
            "recorded_operations": operation_count,
            "payment_authorized": False
        }


    # Check physical SQLite database integrity
    def verify_integrity(self):

        with closing(
            self.read_only_connection()
        ) as connection:

            results = connection.execute(
                "PRAGMA integrity_check"
            ).fetchall()

        messages = [
            row[0] for row in results
        ]

        integrity_passed = (
            messages == ["ok"]
        )

        return {
            "status": (
                "PASSED"
                if integrity_passed
                else "FAILED"
            ),
            "integrity_messages": messages,
            "payment_authorized": False
        }


    # Check invoice-operation relationships
    def verify_operation_consistency(self):

        with closing(
            self.read_only_connection()
        ) as connection:

            records = connection.execute(
                """
                SELECT
                    i.invoice_number,
                    i.operation_id,
                    o.result_json
                FROM invoices AS i
                LEFT JOIN operations AS o
                    ON i.operation_id = o.operation_id
                """
            ).fetchall()

        errors = []

        for record in records:

            invoice_number = record[
                "invoice_number"
            ]

            if record["result_json"] is None:

                errors.append(
                    f"Missing operation for {invoice_number}"
                )

                continue

            try:

                result = json.loads(
                    record["result_json"]
                )

            except json.JSONDecodeError:

                errors.append(
                    f"Invalid operation JSON for {invoice_number}"
                )

                continue

            if not isinstance(result, dict):

                errors.append(
                    f"Invalid operation result for {invoice_number}"
                )

                continue

            if result.get("status") != "REGISTERED":

                errors.append(
                    f"Invalid registration status for {invoice_number}"
                )

            if (
                result.get("invoice_number")
                != invoice_number
            ):

                errors.append(
                    f"Invoice reference mismatch for {invoice_number}"
                )

            if (
                result.get("operation_id")
                != record["operation_id"]
            ):

                errors.append(
                    f"Operation reference mismatch for {invoice_number}"
                )

            if result.get("payment_authorized") is not False:

                errors.append(
                    f"Financial safety violation for {invoice_number}"
                )

        return {
            "status": (
                "PASSED"
                if not errors
                else "FAILED"
            ),
            "verified_invoice_records": len(records),
            "errors": errors,
            "payment_authorized": False
        }


    # Verify read-only connection protection
    def verify_read_only_protection(self):

        write_blocked = False

        with closing(
            self.read_only_connection()
        ) as connection:

            try:

                # Non-destructive statement targeting
                # no records. SQLite should reject it
                # because the connection is read-only.
                connection.execute(
                    """
                    UPDATE invoices
                    SET vendor_name = vendor_name
                    WHERE 1 = 0
                    """
                )

            except sqlite3.OperationalError as error:

                error_code = getattr(
                    error,
                    "sqlite_errorcode",
                    None
                )

                if error_code is not None:

                    write_blocked = (
                        error_code & 0xFF
                    ) == sqlite3.SQLITE_READONLY

                else:

                    write_blocked = (
                        "readonly" in str(error).lower()
                        or "read-only" in str(error).lower()
                    )

            finally:

                connection.rollback()

        return {
            "status": (
                "PASSED"
                if write_blocked
                else "FAILED"
            ),
            "write_blocked": write_blocked,
            "payment_authorized": False
        }


# Main database integration demonstration
def main():

    print("=" * 60)

    print("ENTERPRISE AGENTIC AI PLATFORM")

    print("Level 4: Shared Enterprise Database")

    print("=" * 60)

    database = EnterpriseDatabase()

    # Phase 1: Initialize database
    print("\n[PHASE 1] Initializing shared database")

    initialization = database.initialize()

    print(
        json.dumps(
            initialization,
            indent=4
        )
    )

    # Phase 2: Register synthetic invoice
    print("\n[PHASE 2] Registering sample invoice")

    registration = (
        database.register_sample_invoice()
    )

    print(
        json.dumps(
            registration,
            indent=4
        )
    )

    assert registration["status"] == "REGISTERED"

    statistics_before_replay = (
        database.get_statistics()
    )

    # Phase 3: Replay original operation
    print("\n[PHASE 3] Verifying idempotent replay")

    replay_result = (
        database.register_sample_invoice()
    )

    print(
        json.dumps(
            replay_result,
            indent=4
        )
    )

    assert replay_result["status"] == "REGISTERED"

    assert replay_result["replayed"] is True

    # Phase 4: Retrieve existing invoice
    print("\n[PHASE 4] Retrieving existing invoice")

    lookup_result = database.lookup_invoice(
        "INV-1001"
    )

    print(
        json.dumps(
            lookup_result,
            indent=4
        )
    )

    assert lookup_result["status"] == "FOUND"

    assert lookup_result["invoice"][
        "invoice_number"
    ] == "INV-1001"

    # Phase 5: Missing invoice lookup
    print("\n[PHASE 5] Testing nonexistent invoice")

    missing_invoice = database.lookup_invoice(
        "INV-NONEXISTENT-TEST-999999"
    )

    print(
        json.dumps(
            missing_invoice,
            indent=4
        )
    )

    assert missing_invoice["status"] == "NOT_FOUND"

    # Phase 6: SQL injection protection
    print("\n[PHASE 6] Testing SQL injection protection")

    injection_result = database.lookup_invoice(
        "INV-1001' OR '1'='1"
    )

    print(
        json.dumps(
            injection_result,
            indent=4
        )
    )

    assert injection_result["status"] == "NOT_FOUND"

    # Phase 7: Database integrity
    print("\n[PHASE 7] Verifying database integrity")

    integrity_result = (
        database.verify_integrity()
    )

    print(
        json.dumps(
            integrity_result,
            indent=4
        )
    )

    assert integrity_result["status"] == "PASSED"

    # Phase 8: Operation consistency
    print("\n[PHASE 8] Verifying operation consistency")

    consistency_result = (
        database.verify_operation_consistency()
    )

    print(
        json.dumps(
            consistency_result,
            indent=4
        )
    )

    assert consistency_result["status"] == "PASSED"

    # Phase 9: Read-only connection protection
    print("\n[PHASE 9] Verifying read-only protection")

    read_only_result = (
        database.verify_read_only_protection()
    )

    print(
        json.dumps(
            read_only_result,
            indent=4
        )
    )

    assert read_only_result["write_blocked"] is True

    # Phase 10: Reopen database
    print("\n[PHASE 10] Verifying persistent retrieval")

    reopened_database = EnterpriseDatabase()

    reopened_lookup = (
        reopened_database.lookup_invoice(
            "INV-1001"
        )
    )

    assert reopened_lookup["status"] == "FOUND"

    assert reopened_lookup["invoice"] == (
        lookup_result["invoice"]
    )

    final_statistics = (
        reopened_database.get_statistics()
    )

    # Ensure replay and read-only tests
    # did not create additional records
    assert final_statistics == (
        statistics_before_replay
    )

    results = (
        initialization,
        registration,
        replay_result,
        lookup_result,
        missing_invoice,
        injection_result,
        integrity_result,
        consistency_result,
        read_only_result,
        reopened_lookup,
        final_statistics
    )

    assert all(
        result["payment_authorized"] is False
        for result in results
    )

    report = {
        "database_path": str(REGISTRY_PATH),
        "initialization": initialization,
        "registration": registration,
        "idempotent_replay": replay_result,
        "invoice_lookup": lookup_result,
        "missing_invoice_lookup": missing_invoice,
        "sql_injection_test": injection_result,
        "database_integrity": integrity_result,
        "operation_consistency": consistency_result,
        "read_only_protection": read_only_result,
        "persistent_lookup": reopened_lookup,
        "database_statistics": final_statistics,
        "payment_authorized": False,
        "integration_status": "SUCCESSFUL"
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_PATH.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\n" + "=" * 60)

    print("ENTERPRISE DATABASE INTEGRATION SUMMARY")

    print("=" * 60)

    print("Database initialization: SUCCESSFUL")

    print("Sample invoice validation: PASSED")

    print("Invoice registration: SUCCESSFUL")

    print(
        "Safe operation replay:",
        replay_result["replayed"]
    )

    print(
        "Existing invoice lookup:",
        lookup_result["status"]
    )

    print(
        "Missing invoice lookup:",
        missing_invoice["status"]
    )

    print("SQL injection protection: PASSED")

    print("Database integrity: PASSED")

    print("Operation consistency: PASSED")

    print(
        "Read-only write protection:",
        read_only_result["write_blocked"]
    )

    print("Persistent invoice retrieval: PASSED")

    print(
        "Registered invoices:",
        final_statistics["registered_invoices"]
    )

    print(
        "Recorded operations:",
        final_statistics["recorded_operations"]
    )

    print(
        "Database lookup latency:",
        f"{lookup_result['latency_ms']} ms"
    )

    print("Payment authorized: False")

    print("Database integration: SUCCESSFUL")

    print(f"\nDatabase saved to: {REGISTRY_PATH}")

    print(f"Report saved to: {REPORT_PATH}")


if __name__ == "__main__":

    main()