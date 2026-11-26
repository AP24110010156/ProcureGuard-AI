"""ProcureGuard AI - Phase 2: clean and validate without inventing missing values.

Run from VS Code: python clean_dataset.py
The original CSV is never modified.
"""

from pathlib import Path
import pandas as pd

# Paths work even if the terminal is opened from a different folder.
PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR / "dataset"
REPORTS_DIR = PROJECT_DIR / "reports"
INPUT_FILE = DATASET_DIR / "Procurement KPI Analysis Dataset.csv"
OUTPUT_FILE = DATASET_DIR / "procurement_cleaned.csv"
REVIEW_FILE = REPORTS_DIR / "phase2_rows_for_review.csv"
REPORT_FILE = REPORTS_DIR / "phase2_cleaning_report.txt"

REQUIRED_COLUMNS = [
    "PO_ID", "Supplier", "Order_Date", "Delivery_Date", "Item_Category",
    "Order_Status", "Quantity", "Unit_Price", "Negotiated_Price",
    "Defective_Units", "Compliance",
]
TEXT_COLUMNS = [
    "PO_ID", "Supplier", "Order_Date", "Delivery_Date", "Item_Category",
    "Order_Status", "Compliance",
]
NUMERIC_COLUMNS = ["Quantity", "Unit_Price", "Negotiated_Price", "Defective_Units"]


def clean_data(df):
    """Return a cleaned COPY of the original data; never edit it in place."""
    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Required columns are missing: {missing_columns}")

    data = df.copy(deep=True)

    # A) Standardize spacing, but do not rename suppliers or categories.
    for col in TEXT_COLUMNS:
        data[col] = data[col].astype("string").str.strip()
        data.loc[data[col] == "", col] = pd.NA

    # Every transaction needs an ID and an order date.
    for col in ["PO_ID", "Supplier", "Order_Date", "Order_Status", "Item_Category", "Compliance"]:
        if data[col].isna().any():
            raise ValueError(f"Missing required value in column {col}; review the source CSV.")

    # B) Normalize expected status and compliance text.
    status_map = {
        "delivered": "Delivered",
        "cancelled": "Cancelled",
        "pending": "Pending",
        "partially delivered": "Partially Delivered",
    }
    normalized_status = data["Order_Status"].str.casefold().map(status_map)
    if normalized_status.isna().any():
        bad = data.loc[normalized_status.isna(), "Order_Status"].unique().tolist()
        raise ValueError(f"Unexpected Order_Status value(s): {bad}")
    data["Order_Status"] = normalized_status

    compliance_map = {"yes": "Yes", "no": "No"}
    normalized_compliance = data["Compliance"].str.casefold().map(compliance_map)
    if normalized_compliance.isna().any():
        bad = data.loc[normalized_compliance.isna(), "Compliance"].unique().tolist()
        raise ValueError(f"Unexpected Compliance value(s): {bad}")
    data["Compliance"] = normalized_compliance

    # C) Convert date strings to real dates. Invalid nonempty dates stop the run.
    for col in ["Order_Date", "Delivery_Date"]:
        parsed = pd.to_datetime(data[col], format="%Y-%m-%d", errors="coerce")
        invalid = data[col].notna() & parsed.isna()
        if invalid.any():
            examples = data.loc[invalid, ["PO_ID", col]].head(5).to_dict("records")
            raise ValueError(f"Invalid date(s) in {col}: {examples}")
        data[col] = parsed

    # D) Convert numeric text to numbers. Do not make invalid text disappear.
    for col in NUMERIC_COLUMNS:
        converted = pd.to_numeric(data[col], errors="coerce")
        invalid = data[col].notna() & converted.isna()
        if invalid.any():
            examples = data.loc[invalid, ["PO_ID", col]].head(5).to_dict("records")
            raise ValueError(f"Invalid numeric value(s) in {col}: {examples}")
        data[col] = converted

    # Counts must be whole numbers (missing defective counts are allowed).
    for col in ["Quantity", "Defective_Units"]:
        fractional = data[col].notna() & (data[col] % 1 != 0)
        if fractional.any():
            raise ValueError(f"Fractional count(s) found in {col}; manual review required.")
        data[col] = data[col].astype("Int64")

    # E) Add informational flags; do not impute unknown values as zero.
    data["Delivery_Date_Missing"] = data["Delivery_Date"].isna().astype(int)
    data["Defective_Units_Missing"] = data["Defective_Units"].isna().astype(int)

    days_between = (data["Delivery_Date"] - data["Order_Date"]).dt.days
    data["Delivery_Before_Order"] = (days_between < 0).fillna(False).astype(int)

    delivered_without_date = (
        data["Order_Status"].eq("Delivered") & data["Delivery_Date"].isna()
    )
    cancelled_with_date = (
        data["Order_Status"].eq("Cancelled") & data["Delivery_Date"].notna()
    )
    pending_with_date = (
        data["Order_Status"].eq("Pending") & data["Delivery_Date"].notna()
    )
    data["Delivery_Status_Review"] = (
        delivered_without_date | cancelled_with_date | pending_with_date
    ).astype(int)

    # F) Flag suspicious data quality, not suspected corruption.
    bad_numbers = (
        data["Quantity"].isna()
        | data["Quantity"].le(0).fillna(True)
        | data["Unit_Price"].isna()
        | data["Unit_Price"].le(0).fillna(True)
        | data["Negotiated_Price"].isna()
        | data["Negotiated_Price"].le(0).fillna(True)
        | data["Defective_Units"].lt(0).fillna(False)
        | data["Defective_Units"].gt(data["Quantity"]).fillna(False)
    )
    data["Numeric_Value_Review"] = bad_numbers.astype(int)
    data["Duplicate_PO_ID"] = data["PO_ID"].duplicated(keep=False).astype(int)
    data["Needs_Data_Review"] = (
        data["Delivery_Before_Order"].eq(1)
        | data["Delivery_Status_Review"].eq(1)
        | data["Numeric_Value_Review"].eq(1)
        | data["Duplicate_PO_ID"].eq(1)
    ).astype(int)

    # G) Write dates as consistent YYYY-MM-DD strings to the output CSV.
    for col in ["Order_Date", "Delivery_Date"]:
        data[col] = data[col].dt.strftime("%Y-%m-%d")

    summary = {
        "Original rows": len(df),
        "Cleaned rows": len(data),
        "Delivery dates still missing": int(data["Delivery_Date_Missing"].sum()),
        "Defective counts still missing": int(data["Defective_Units_Missing"].sum()),
        "Delivery before order": int(data["Delivery_Before_Order"].sum()),
        "Delivered without delivery date": int(delivered_without_date.sum()),
        "Cancelled with delivery date": int(cancelled_with_date.sum()),
        "Pending with delivery date": int(pending_with_date.sum()),
        "Status/date review flags": int(data["Delivery_Status_Review"].sum()),
        "Numeric review flags": int(data["Numeric_Value_Review"].sum()),
        "Repeated PO ID rows": int(data["Duplicate_PO_ID"].sum()),
        "Total rows needing manual review": int(data["Needs_Data_Review"].sum()),
    }
    return data, summary


def main():
    if not INPUT_FILE.is_file():
        print(f"ERROR: Cannot find dataset: {INPUT_FILE}")
        return

    print("PHASE 2 - PROCUREMENT DATA CLEANING")
    print("Reading:", INPUT_FILE.name)
    try:
        original = pd.read_csv(INPUT_FILE, encoding="utf-8-sig")
        cleaned, summary = clean_data(original)
    except (ValueError, OSError) as exc:
        print("CLEANING STOPPED:", exc)
        print("Original file remains unchanged. Correct the source issue before retrying.")
        return

    assert len(cleaned) == len(original), "Unexpected row loss."
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    cleaned.to_csv(OUTPUT_FILE, index=False, na_rep="")
    cleaned.loc[cleaned["Needs_Data_Review"].eq(1)].to_csv(
        REVIEW_FILE, index=False, na_rep=""
    )

    report_lines = [
        "PROCUREGUARD AI - PHASE 2 CLEANING REPORT",
        "=" * 48,
        *[f"{name}: {value}" for name, value in summary.items()],
        "",
        "Missing delivery dates and defective-unit counts were NOT filled with 0.",
        "Original dates were retained, including PO-00101 for manual review.",
        "Status/date review flags are data-quality questions, not confirmed errors.",
        "No source rows were deleted or assigned anomaly labels.",
        "Original CSV was not overwritten.",
    ]
    REPORT_FILE.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    for line in report_lines:
        print(line)
    print("\nSaved cleaned CSV:", OUTPUT_FILE)
    print("Saved review CSV:", REVIEW_FILE)
    print("Saved text report:", REPORT_FILE)
    print("\nPHASE 2 COMPLETED. Do not start Phase 3 until results are checked.")


if __name__ == "__main__":
    main()
