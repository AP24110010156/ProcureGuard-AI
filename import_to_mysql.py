"""Phase 4: safely import all 23 CSV fields into MySQL.

Run: python import_to_mysql.py
Re-running does NOT duplicate orders or overwrite existing orders.
If an existing record disagrees with the CSV, the import rolls back.
"""
import csv
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path

from mysql.connector import Error
from database_connection import get_connection

ROOT = Path(__file__).resolve().parent
CSV_FILE = ROOT / "dataset" / "procurement_features.csv"

# The names and order match the Phase 3 CSV and database/database.sql.
COLUMNS = [
    "PO_ID", "Supplier", "Order_Date", "Delivery_Date",
    "Item_Category", "Order_Status", "Quantity", "Unit_Price",
    "Negotiated_Price", "Defective_Units", "Compliance",
    "Delivery_Date_Missing", "Defective_Units_Missing",
    "Delivery_Before_Order", "Delivery_Status_Review",
    "Numeric_Value_Review", "Duplicate_PO_ID", "Needs_Data_Review",
    "Total_Amount", "Delivery_Days", "Discount",
    "Discount_Percentage", "Defect_Rate",
]

DATE_FIELDS = {"Order_Date", "Delivery_Date"}
INTEGER_FIELDS = {
    "Quantity", "Defective_Units", "Delivery_Date_Missing",
    "Defective_Units_Missing", "Delivery_Before_Order",
    "Delivery_Status_Review", "Numeric_Value_Review",
    "Duplicate_PO_ID", "Needs_Data_Review", "Delivery_Days",
}
DECIMAL_FIELDS = {
    "Unit_Price", "Negotiated_Price", "Total_Amount", "Discount",
    "Discount_Percentage", "Defect_Rate",
}
NULLABLE_FIELDS = {
    "Delivery_Date", "Defective_Units", "Delivery_Days", "Defect_Rate",
}


def convert_field(column, value):
    """Convert one CSV string to its proper Python/MySQL type."""
    value = "" if value is None else str(value).strip()
    if not value:
        if column in NULLABLE_FIELDS:
            return None  # MySQL stores this as SQL NULL, never numeric zero.
        raise ValueError(f"Required value missing: {column}")

    if column in DATE_FIELDS:
        return date.fromisoformat(value)
    if column in INTEGER_FIELDS:
        number = Decimal(value)
        if not number.is_finite() or number != number.to_integral_value():
            raise ValueError(f"Not a whole number: {column}={value}")
        return int(number)
    if column in DECIMAL_FIELDS:
        number = Decimal(value)
        if not number.is_finite():
            raise ValueError(f"Invalid decimal: {column}={value}")
        return number
    return value


def load_csv_rows():
    """Read and check all CSV rows BEFORE connecting to MySQL."""
    if not CSV_FILE.exists():
        raise FileNotFoundError(
            f"File not found: {CSV_FILE}. Run Phase 3 first."
        )

    rows = []
    seen_ids = set()
    with CSV_FILE.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != COLUMNS:
            raise ValueError(
                "CSV columns differ from expected Phase 3 columns. "
                f"Found: {reader.fieldnames}"
            )

        for line_number, raw in enumerate(reader, start=2):
            try:
                record = {col: convert_field(col, raw[col]) for col in COLUMNS}
            except (ValueError, InvalidOperation, TypeError) as exc:
                raise ValueError(f"CSV line {line_number}: {exc}") from exc

            po_id = record["PO_ID"]
            if po_id in seen_ids:
                raise ValueError(f"Duplicate PO_ID in CSV: {po_id}")
            seen_ids.add(po_id)
            rows.append(record)

    if not rows:
        raise ValueError("The CSV contains no procurement transactions.")
    return rows


def sql_columns():
    """Safe SQL identifiers from the fixed COLUMNS list (not CSV values)."""
    return ", ".join(f"`{col}`" for col in COLUMNS)


def main():
    connection = None
    cursor = None
    try:
        records = load_csv_rows()
        print(f"CSV checked: {len(records)} transactions, {len(COLUMNS)} columns")

        connection = get_connection()
        cursor = connection.cursor()
        cursor.execute("SHOW COLUMNS FROM procurement_transactions")
        actual_columns = [row[0] for row in cursor.fetchall()]
        if actual_columns != COLUMNS:
            raise ValueError(
                "Database columns do not match the CSV. "
                "Run database/database.sql in MySQL Workbench and inspect the table."
            )

        cursor.execute("SELECT `PO_ID` FROM procurement_transactions")
        existing_ids = {row[0] for row in cursor.fetchall()}
        incoming_ids = {row["PO_ID"] for row in records}
        extra_ids = existing_ids - incoming_ids
        if extra_ids:
            raise ValueError(
                f"Database contains {len(extra_ids)} PO_ID(s) not in this CSV. "
                "Stopped rather than deleting or changing existing data."
            )

        placeholders = ", ".join(["%s"] * len(COLUMNS))
        insert_sql = (
            f"INSERT INTO procurement_transactions ({sql_columns()}) "
            f"VALUES ({placeholders}) "
            "ON DUPLICATE KEY UPDATE `PO_ID` = `PO_ID`"
        )
        values = [tuple(row[col] for col in COLUMNS) for row in records]
        cursor.executemany(insert_sql, values)

        # Check all stored values before committing, not just row counts.
        cursor.execute(
            f"SELECT {sql_columns()} FROM procurement_transactions"
        )
        db_rows = {
            row[0]: dict(zip(COLUMNS, row))
            for row in cursor.fetchall()
        }
        for expected in records:
            stored = db_rows.get(expected["PO_ID"])
            if stored != expected:
                mismatched = [
                    col for col in COLUMNS
                    if stored is None or stored[col] != expected[col]
                ]
                raise ValueError(
                    f"CSV/MySQL mismatch at {expected['PO_ID']}: {mismatched}. "
                    "No changes committed."
                )
        if len(db_rows) != len(records):
            raise ValueError("Stored row count differs from CSV row count.")

        connection.commit()
        new_count = len(incoming_ids - existing_ids)
        print("Import committed successfully.")
        print("New orders inserted:", new_count)
        print("Existing identical orders kept:", len(records) - new_count)
        print("Total database orders:", len(db_rows))
        print("All 23 values checked for every PO_ID.")
    except (Error, ValueError, OSError) as exc:
        if connection is not None:
            connection.rollback()
        print("IMPORT STOPPED (no transaction committed):", exc)
        raise SystemExit(1)
    finally:
        if cursor is not None:
            cursor.close()
        if connection is not None and connection.is_connected():
            connection.close()


if __name__ == "__main__":
    main()
