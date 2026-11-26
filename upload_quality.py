"""Read-only, factual summary of cleaning for a ProcureGuard CSV upload.

No database writes, model scoring, or API calls. It inspects original CSV bytes
and the already-prepared/scored DataFrame produced by upload_inference.py.
Missing values are reported, not silently treated as repaired.
"""
from __future__ import annotations

import io
from dataclasses import dataclass

import pandas as pd

ORIGINAL_COLUMNS = (
    "PO_ID", "Supplier", "Order_Date", "Delivery_Date", "Item_Category",
    "Order_Status", "Quantity", "Unit_Price", "Negotiated_Price",
    "Defective_Units", "Compliance",
)
DATE_COLUMNS = ("Order_Date", "Delivery_Date")
QUALITY_FLAGS = (
    ("Delivery_Date_Missing", "Missing delivery date"),
    ("Defective_Units_Missing", "Missing defective-unit count"),
    ("Delivery_Before_Order", "Delivery date earlier than order date"),
    ("Delivery_Status_Review", "Order status and delivery need review"),
    ("Numeric_Value_Review", "Numeric values need review"),
    ("Duplicate_PO_ID", "Duplicate purchase-order ID"),
)


def _missing(series: pd.Series) -> pd.Series:
    """Treat null, empty, and whitespace-only input as missing."""
    return series.isna() | series.astype("string").str.strip().eq("").fillna(False)


@dataclass(frozen=True)
class CleaningSummary:
    rows_received: int
    rows_analyzed: int
    missing_input_cells: int
    missing_processed_cells: int
    rows_needing_review: int
    invalid_date_values: int
    duplicate_id_rows: int
    missing_by_column: pd.DataFrame
    review_indicators: pd.DataFrame
    orders_with_attention: int
    attention_details: pd.DataFrame


# These are requests for a human to verify data, not automatic corrections.
FIELD_CHECKS = {
    "PO_ID": "Enter or verify the purchase-order identifier",
    "Supplier": "Confirm the supplier from the purchase order",
    "Order_Date": "Confirm the order date from the purchase order",
    "Delivery_Date": "Confirm delivery status and whether a delivery date is expected",
    "Item_Category": "Confirm the item category from the purchase order",
    "Order_Status": "Verify the current order status",
    "Quantity": "Check the ordered quantity against the purchase order",
    "Unit_Price": "Confirm the unit price from the source document",
    "Negotiated_Price": "Confirm the negotiated unit price from the contract",
    "Defective_Units": "Verify the defect/inspection record; blank is not zero",
    "Compliance": "Check compliance supporting documentation",
}
NUMERIC_COLUMNS = ("Quantity", "Unit_Price", "Negotiated_Price", "Defective_Units")
EXTRA_FLAG_CHECKS = (
    ("Delivery_Before_Order", "Delivery date precedes order date", "Verify the order and delivery dates"),
    ("Delivery_Status_Review", "Order status/delivery inconsistency", "Check the order status and delivery record"),
    ("Numeric_Value_Review", "Unusual or invalid numeric values", "Check quantity, prices and defective units"),
)


def _purchase_order_attention(raw: pd.DataFrame, processed: pd.DataFrame) -> pd.DataFrame:
    """List uploaded purchase orders with input quality concerns, without editing any data.

    Counts missing cells even if the original strict `Needs_Data_Review` flag is zero.
    Flags describe the uploaded data, *not* whether fraud or a model anomaly exists.
    """
    output = []
    missing_masks = {column: _missing(raw[column]) for column in ORIGINAL_COLUMNS}
    processed_missing = {column: _missing(processed[column]) for column in DATE_COLUMNS}
    for index in range(len(raw)):
        issues = []
        checks = []

        def add(issue: str, check: str) -> None:
            if issue not in issues:
                issues.append(issue)
            if check not in checks:
                checks.append(check)

        for column in ORIGINAL_COLUMNS:
            if bool(missing_masks[column].iloc[index]):
                add(f"Missing {column}", FIELD_CHECKS[column])
            elif column in DATE_COLUMNS and bool(processed_missing[column].iloc[index]):
                add(f"Invalid {column}", FIELD_CHECKS[column])
            elif column in NUMERIC_COLUMNS:
                original = raw[column].iloc[index]
                if pd.isna(pd.to_numeric(pd.Series([original]), errors="coerce").iloc[0]):
                    add(f"Invalid {column}", FIELD_CHECKS[column])

        for flag, label, check in EXTRA_FLAG_CHECKS:
            if flag in processed.columns and processed[flag].iloc[index] == 1:
                add(label, check)

        if (
            "Needs_Data_Review" in processed.columns
            and processed["Needs_Data_Review"].iloc[index] == 1
            and not issues
        ):
            add("Other data-quality review flag", "Inspect original source documents")

        if issues:
            original_po_id = raw["PO_ID"].iloc[index]
            po_id = str(original_po_id).strip() if not bool(missing_masks["PO_ID"].iloc[index]) else f"Row {index + 1} (missing ID)"
            output.append({
                "PO ID": po_id,
                "Issue(s)": "; ".join(issues),
                "Suggested check": "; ".join(checks),
            })
    return pd.DataFrame(output, columns=["PO ID", "Issue(s)", "Suggested check"])


def summarize_upload_cleaning(csv_bytes: bytes, scored: pd.DataFrame) -> CleaningSummary:
    """Inspect a *successful* upload; counts refer to this upload, not MySQL.

    `scored` is the output of the existing validation + feature-engineering +
    model-scoring pipeline. It must correspond to the same CSV row-for-row.
    """
    raw = pd.read_csv(io.BytesIO(csv_bytes), encoding="utf-8-sig", dtype="string")
    if len(raw) != len(scored):
        raise ValueError("Cannot summarize: uploaded and processed row counts differ.")
    absent = [column for column in ORIGINAL_COLUMNS if column not in raw or column not in scored]
    if absent:
        raise ValueError("Cannot summarize: missing expected columns: " + ", ".join(absent))

    raw = raw.reset_index(drop=True)
    processed = scored.reset_index(drop=True)
    rows = []
    invalid_dates = 0
    for column in ORIGINAL_COLUMNS:
        before = _missing(raw[column])
        after = _missing(processed[column])
        if column in DATE_COLUMNS:
            # A present original date that ended up blank after parsing / cleaning.
            invalid_dates += int((~before & after).sum())
        rows.append({
            "Column": column,
            "Missing in uploaded CSV": int(before.sum()),
            "Missing after processing": int(after.sum()),
        })

    missing_df = pd.DataFrame(rows)
    id_series = raw["PO_ID"].astype("string").str.strip()
    dup_rows = int((~_missing(raw["PO_ID"]) & id_series.duplicated(keep=False)).sum())
    indicators = []
    for flag, label in QUALITY_FLAGS:
        if flag in processed.columns:
            indicators.append({"Review indicator": label, "Rows": int(processed[flag].eq(1).sum())})
    review_count = int(processed["Needs_Data_Review"].eq(1).sum()) if "Needs_Data_Review" in processed else 0
    attention_details = _purchase_order_attention(raw, processed)
    return CleaningSummary(
        rows_received=len(raw),
        rows_analyzed=len(processed),
        missing_input_cells=int(missing_df["Missing in uploaded CSV"].sum()),
        missing_processed_cells=int(missing_df["Missing after processing"].sum()),
        rows_needing_review=review_count,
        invalid_date_values=invalid_dates,
        duplicate_id_rows=dup_rows,
        missing_by_column=missing_df,
        review_indicators=pd.DataFrame(indicators, columns=["Review indicator", "Rows"]),
        orders_with_attention=len(attention_details),
        attention_details=attention_details,
    )
