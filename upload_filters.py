"""Read-only filters for newly uploaded ProcureGuard procurement results.

This module only filters a DataFrame returned by upload_inference.py.
It never changes saved ML models, MySQL rows, or the original upload results.
"""
from __future__ import annotations

import pandas as pd


FILTER_ALERT_OPTIONS = (
    "All orders",
    "Flagged for review",
    "Flagged by both models",
    "Autoencoder only",
    "Isolation Forest only",
    "Not flagged",
)
FILTER_QUALITY_OPTIONS = ("All", "Needs data review", "No data issues")


def uploaded_filter_values(data: pd.DataFrame, column: str) -> list[str]:
    """Return stable, human-friendly options including missing values."""
    if column not in data.columns:
        raise KeyError(f"Upload results do not contain the expected {column} column.")
    return sorted(data[column].fillna("Not recorded").astype(str).unique().tolist())


def filter_uploaded_orders(
    scored: pd.DataFrame,
    *,
    search: str = "",
    suppliers: list[str] | None = None,
    categories: list[str] | None = None,
    order_statuses: list[str] | None = None,
    anomaly_status: str = "All orders",
    data_quality: str = "All",
) -> pd.DataFrame:
    """Filter a scored upload. Never mutate `scored` or modify database records.

    Filters compose as AND; searching matches PO_ID or Supplier, case-insensitively.
    Uses existing flags, not new model predictions.
    """
    if anomaly_status not in FILTER_ALERT_OPTIONS:
        raise ValueError(f"Unsupported anomaly filter: {anomaly_status}")
    if data_quality not in FILTER_QUALITY_OPTIONS:
        raise ValueError(f"Unsupported data-quality filter: {data_quality}")

    rows = scored.copy()
    if search and search.strip():
        term = search.strip()
        po_match = rows["PO_ID"].astype(str).str.contains(term, case=False, regex=False, na=False)
        supplier_match = rows["Supplier"].astype(str).str.contains(term, case=False, regex=False, na=False)
        rows = rows.loc[po_match | supplier_match]

    for column, selections in (
        ("Supplier", suppliers),
        ("Item_Category", categories),
        ("Order_Status", order_statuses),
    ):
        if selections:
            rows = rows.loc[rows[column].fillna("Not recorded").astype(str).isin(selections)]

    ae_flag = rows["ae_flag"].eq(1)
    if_flag = rows["if_flag"].eq(1)
    if anomaly_status == "Flagged for review":
        rows = rows.loc[ae_flag | if_flag]
    elif anomaly_status == "Flagged by both models":
        rows = rows.loc[ae_flag & if_flag]
    elif anomaly_status == "Autoencoder only":
        rows = rows.loc[ae_flag & ~if_flag]
    elif anomaly_status == "Isolation Forest only":
        rows = rows.loc[~ae_flag & if_flag]
    elif anomaly_status == "Not flagged":
        rows = rows.loc[~ae_flag & ~if_flag]

    if data_quality == "Needs data review":
        rows = rows.loc[rows["Needs_Data_Review"].eq(1)]
    elif data_quality == "No data issues":
        rows = rows.loc[rows["Needs_Data_Review"].eq(0)]
    return rows
