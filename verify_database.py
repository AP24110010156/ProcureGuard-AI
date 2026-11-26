"""Phase 4: independently verify all MySQL records against the Phase 3 CSV.

Run: python verify_database.py
"""
from mysql.connector import Error

from database_connection import get_connection
from import_to_mysql import COLUMNS, load_csv_rows, sql_columns


def main():
    connection = None
    cursor = None
    try:
        csv_records = load_csv_rows()
        expected = {record["PO_ID"]: record for record in csv_records}

        connection = get_connection()
        cursor = connection.cursor()
        cursor.execute(
            f"SELECT {sql_columns()} FROM procurement_transactions"
        )
        stored = {
            values[0]: dict(zip(COLUMNS, values))
            for values in cursor.fetchall()
        }

        if expected.keys() != stored.keys():
            missing = expected.keys() - stored.keys()
            unexpected = stored.keys() - expected.keys()
            raise ValueError(
                f"PO_ID mismatch: {len(missing)} missing, "
                f"{len(unexpected)} unexpected"
            )

        for po_id, record in expected.items():
            if stored[po_id] != record:
                differences = [
                    col for col in COLUMNS
                    if stored[po_id][col] != record[col]
                ]
                raise ValueError(f"Mismatch for {po_id}: {differences}")

        rows = list(stored.values())
        print("PHASE 4 - DATABASE VERIFICATION")
        print("Database transactions:", len(rows))
        print("Database columns:", len(COLUMNS))
        print("Missing Delivery_Date:", sum(r["Delivery_Date"] is None for r in rows))
        print("Missing Defective_Units:", sum(r["Defective_Units"] is None for r in rows))
        print("Missing Delivery_Days:", sum(r["Delivery_Days"] is None for r in rows))
        print("Rows marked Needs_Data_Review:", sum(r["Needs_Data_Review"] == 1 for r in rows))

        sample = stored["PO-00002"]
        print(
            "Example PO-00002:", sample["Supplier"],
            "Quantity:", sample["Quantity"],
            "Total_Amount:", sample["Total_Amount"]
        )
        print("SUCCESS: Every field of every imported PO matches the CSV.")
    except (Error, ValueError, OSError, KeyError) as exc:
        print("VERIFICATION FAILED:", exc)
        raise SystemExit(1)
    finally:
        if cursor is not None:
            cursor.close()
        if connection is not None and connection.is_connected():
            connection.close()


if __name__ == "__main__":
    main()
