"""Phase 1: Inspect procurement data without modifying it."""
from pathlib import Path
import pandas as pd

# The CSV stays inside the dataset folder, next to this script's folder.
DATA_FILE = Path(__file__).parent / "dataset" / "Procurement KPI Analysis Dataset.csv"
EXPECTED_COLUMNS = [
    "PO_ID", "Supplier", "Order_Date", "Delivery_Date",
    "Item_Category", "Order_Status", "Quantity", "Unit_Price",
    "Negotiated_Price", "Defective_Units", "Compliance",
]
NUMERIC_COLUMNS = ["Quantity", "Unit_Price", "Negotiated_Price", "Defective_Units"]


def heading(title):
    print(f"\n{'=' * 65}\n{title}\n{'=' * 65}")


def main():
    if not DATA_FILE.exists():
        print(f"ERROR: Dataset not found at: {DATA_FILE}")
        print("Put your CSV inside the dataset folder and run this script again.")
        return

    # Reading the CSV is safe: no source-file changes are made.
    df = pd.read_csv(DATA_FILE, encoding="utf-8-sig")

    heading("1. DATASET OVERVIEW")
    print("File:", DATA_FILE.name)
    print("Rows:", len(df))
    print("Columns:", len(df.columns))
    print("Column names:", list(df.columns))
    print("\nFirst five records:\n", df.head().to_string(index=False))

    heading("2. COLUMN TYPES")
    print(df.dtypes.to_string())
    missing_columns = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    unexpected_columns = [col for col in df.columns if col not in EXPECTED_COLUMNS]
    print("\nRequired columns missing:", missing_columns)
    print("Additional columns:", unexpected_columns)
    if missing_columns:
        print("STOP: Required columns are missing. Review the CSV headings.")
        return

    heading("3. MISSING VALUES")
    missing_count = df.isna().sum()
    missing_percent = (df.isna().mean() * 100).round(2)
    print(pd.DataFrame({
        "Missing_Count": missing_count,
        "Missing_Percent": missing_percent,
    }).to_string())
    print("Rows with at least one missing field:", int(df.isna().any(axis=1).sum()))
    print("IMPORTANT: A missing defect count or delivery date is NOT zero.")

    heading("4. DUPLICATE RECORDS")
    print("Fully duplicated rows:", int(df.duplicated().sum()))
    print("Repeated PO_ID values:", int(df["PO_ID"].duplicated().sum()))

    heading("5. SUPPLIERS, ORDER STATUSES, AND CATEGORIES")
    for col in ["Supplier", "Order_Status", "Item_Category", "Compliance"]:
        print(f"\n{col} - {df[col].nunique(dropna=True)} unique values")
        print(df[col].value_counts(dropna=False).to_string())

    heading("6. NUMERICAL DISTRIBUTIONS")
    # This displays count, average, standard deviation, min, quartiles, max.
    print(df[NUMERIC_COLUMNS].describe().round(2).to_string())

    heading("7. DATE RANGE AND DATE CONSISTENCY")
    order_dates = pd.to_datetime(df["Order_Date"], errors="coerce")
    delivery_dates = pd.to_datetime(df["Delivery_Date"], errors="coerce")
    delivery_days = (delivery_dates - order_dates).dt.days
    print("Earliest order:", order_dates.min())
    print("Latest order:", order_dates.max())
    print("Earliest delivery date:", delivery_dates.min())
    print("Latest delivery date:", delivery_dates.max())
    print("Invalid nonempty order dates:", int((df["Order_Date"].notna() & order_dates.isna()).sum()))
    print("Invalid nonempty delivery dates:", int((df["Delivery_Date"].notna() & delivery_dates.isna()).sum()))
    negative_days = delivery_days < 0
    print("Delivery dates before order dates:", int(negative_days.sum()))
    if negative_days.any():
        print(df.loc[negative_days, ["PO_ID", "Order_Date", "Delivery_Date"]].to_string(index=False))

    heading("8. BUSINESS-RULE QUALITY CHECKS")
    checks = {
        "Quantity <= 0": (df["Quantity"] <= 0).sum(),
        "Unit_Price <= 0": (df["Unit_Price"] <= 0).sum(),
        "Negotiated_Price <= 0": (df["Negotiated_Price"] <= 0).sum(),
        "Negotiated_Price > Unit_Price": (df["Negotiated_Price"] > df["Unit_Price"]).sum(),
        "Defective_Units < 0": (df["Defective_Units"] < 0).sum(),
        "Defective_Units > Quantity": (df["Defective_Units"] > df["Quantity"]).sum(),
        "Delivered orders without delivery date": (
            (df["Order_Status"] == "Delivered") & df["Delivery_Date"].isna()
        ).sum(),
        "Cancelled orders with recorded delivery date": (
            (df["Order_Status"] == "Cancelled") & df["Delivery_Date"].notna()
        ).sum(),
        "Pending orders with recorded delivery date": (
            (df["Order_Status"] == "Pending") & df["Delivery_Date"].notna()
        ).sum(),
    }
    for description, count in checks.items():
        print(f"{description}: {int(count)}")
    print("\nNOTE: Status/date combinations require business interpretation;")
    print("a recorded delivery date may be planned rather than actual.")

    heading("9. MISSING VALUES BY ORDER STATUS")
    counts = df.groupby("Order_Status")[["Delivery_Date", "Defective_Units"]].agg(
        lambda series: series.isna().sum()
    )
    print(counts.to_string())

    heading("10. PHASE 1 CONCLUSION")
    print("Dataset inspection complete; original CSV has not been changed.")
    print("Ready to PLAN Phase 2 cleaning after reviewing these findings.")
    print("No model training or anomaly classification has been performed.")


if __name__ == "__main__":
    main()
