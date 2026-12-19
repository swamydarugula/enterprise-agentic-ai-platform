import json
import sqlite3

from pathlib import Path
from datetime import datetime, timezone
from contextlib import closing


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATABASE_PATH = (
    PROJECT_ROOT / "data" / "invoice_registry.db"
)


class InvoiceRegistry:

    def __init__(self, db_path=DATABASE_PATH):

        self.db_path = Path(db_path)

        self.db_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.initialize_database()


    # Create persistent SQLite database
    def initialize_database(self):

        with closing(
            sqlite3.connect(self.db_path, timeout=10)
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
                        registered_at TEXT NOT NULL,
                        status TEXT NOT NULL
                    )
                    """
                )


    # Normalize invoice number
    @staticmethod
    def normalize_invoice_number(invoice_number):

        normalized = str(
            invoice_number
        ).strip().upper()

        if not normalized:

            raise ValueError(
                "Invoice number cannot be empty."
            )

        return normalized


    # Retrieve an existing invoice
    def get_invoice(self, invoice_number):

        invoice_number = self.normalize_invoice_number(
            invoice_number
        )

        with closing(
            sqlite3.connect(self.db_path, timeout=10)
        ) as connection:

            connection.row_factory = sqlite3.Row

            cursor = connection.execute(
                """
                SELECT *
                FROM invoices
                WHERE invoice_number = ?
                """,
                (invoice_number,)
            )

            record = cursor.fetchone()

            if record is None:

                return None

            return dict(record)


    # Check whether invoice already exists
    def is_duplicate(self, invoice_number):

        return self.get_invoice(
            invoice_number
        ) is not None


    # Atomic registration and duplicate protection
    def register_invoice(self, invoice):

        invoice_number = self.normalize_invoice_number(
            invoice["invoice_number"]
        )

        vendor_name = str(
            invoice["vendor_name"]
        ).strip()

        total_amount = str(
            invoice["total_amount"]
        )

        currency = str(
            invoice["currency"]
        ).strip().upper()

        registered_at = datetime.now(
            timezone.utc
        ).isoformat()

        with closing(
            sqlite3.connect(self.db_path, timeout=10)
        ) as connection:

            with connection:

                cursor = connection.execute(
                    """
                    INSERT INTO invoices (
                        invoice_number,
                        vendor_name,
                        total_amount,
                        currency,
                        registered_at,
                        status
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(invoice_number)
                    DO NOTHING
                    """,
                    (
                        invoice_number,
                        vendor_name,
                        total_amount,
                        currency,
                        registered_at,
                        "REGISTERED"
                    )
                )

                if cursor.rowcount == 0:

                    return {
                        "invoice_number": invoice_number,
                        "status": "DUPLICATE_DETECTED",
                        "is_duplicate": True,
                        "payment_authorized": False,
                        "message": (
                            "Invoice number already exists. "
                            "Human investigation required."
                        )
                    }

        return {
            "invoice_number": invoice_number,
            "status": "REGISTERED",
            "is_duplicate": False,
            "payment_authorized": False,
            "message": (
                "Invoice registered successfully. "
                "Additional compliance checks required."
            )
        }


    # Retrieve all registered invoices
    def list_invoices(self):

        with closing(
            sqlite3.connect(self.db_path, timeout=10)
        ) as connection:

            connection.row_factory = sqlite3.Row

            cursor = connection.execute(
                """
                SELECT *
                FROM invoices
                ORDER BY id
                """
            )

            return [
                dict(record)
                for record in cursor.fetchall()
            ]


    # Count registered invoices
    def count_invoices(self):

        with closing(
            sqlite3.connect(self.db_path, timeout=10)
        ) as connection:

            cursor = connection.execute(
                "SELECT COUNT(*) FROM invoices"
            )

            return cursor.fetchone()[0]


def main():

    print("=" * 60)
    print("ENTERPRISE AGENTIC AI PLATFORM")
    print("Level 3: Persistent Invoice Registry")
    print("=" * 60)

    registry = InvoiceRegistry(
        PROJECT_ROOT / "data" / "invoice_registry_demo.db"
    )

    sample_invoice = {
        "invoice_number": "INV-1001",
        "vendor_name": "Example Office Supplies LLC",
        "total_amount": "270.00",
        "currency": "USD"
    }

    print("\n[ATTEMPT 1] Registering invoice...")

    first_result = registry.register_invoice(
        sample_invoice
    )

    print(json.dumps(first_result, indent=4))

    print("\n[ATTEMPT 2] Submitting same invoice...")

    second_result = registry.register_invoice(
        sample_invoice
    )

    print(json.dumps(second_result, indent=4))

    print("\n[DATABASE] Registered invoice records")

    print(
        json.dumps(
            registry.list_invoices(),
            indent=4
        )
    )

    print(
        f"\nTotal registered invoices: "
        f"{registry.count_invoices()}"
    )

    print(f"\nDatabase location: {registry.db_path}")

    print("\nInvoice registry execution completed.")


if __name__ == "__main__":

    main()