"""ProcureGuard AI - Phase 3: feature engineering and exploratory analysis.

Run: python eda_feature_engineering.py
Reads the Phase 2 CSV; never overwrites the source dataset.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")  # Save plots even without a graphical display.
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "dataset" / "procurement_cleaned.csv"
OUTPUT = ROOT / "dataset" / "procurement_features.csv"
REPORTS = ROOT / "reports"
CHARTS = ROOT / "charts"

REQUIRED = [
    "PO_ID", "Supplier", "Order_Date", "Delivery_Date", "Item_Category",
    "Order_Status", "Quantity", "Unit_Price", "Negotiated_Price",
    "Defective_Units", "Compliance", "Delivery_Before_Order",
    "Delivery_Date_Missing", "Defective_Units_Missing",
]
COMPLETED = ["Delivered", "Partially Delivered"]


def load_data():
    if not INPUT.is_file():
        raise FileNotFoundError(
            f"Cannot find {INPUT}. Run Phase 2 first: python clean_dataset.py"
        )
    data = pd.read_csv(INPUT)
    absent = [col for col in REQUIRED if col not in data.columns]
    if absent:
        raise ValueError(f"Missing Phase 2 columns: {absent}")

    for col in ["Order_Date", "Delivery_Date"]:
        original = data[col].copy()
        data[col] = pd.to_datetime(original, format="%Y-%m-%d", errors="coerce")
        invalid = original.notna() & data[col].isna()
        if invalid.any():
            raise ValueError(f"Invalid non-empty dates in {col}; review Phase 2 output.")

    for col in ["Quantity", "Unit_Price", "Negotiated_Price", "Defective_Units"]:
        original = data[col].copy()
        data[col] = pd.to_numeric(original, errors="coerce")
        if (original.notna() & data[col].isna()).any():
            raise ValueError(f"Non-numeric values detected in {col}.")

    if data["Quantity"].isna().any() or (data["Quantity"] <= 0).any():
        raise ValueError("Quantity must be present and greater than zero.")
    if data["Unit_Price"].isna().any() or (data["Unit_Price"] <= 0).any():
        raise ValueError("Unit_Price must be present and greater than zero.")
    if data["Negotiated_Price"].isna().any():
        raise ValueError("Negotiated_Price must be present.")
    return data


def engineer_features(data):
    data = data.copy()
    # The total is ORDERED value, not necessarily paid or delivered value.
    data["Total_Amount"] = (
        data["Quantity"] * data["Negotiated_Price"]
    ).round(2)

    raw_days = (data["Delivery_Date"] - data["Order_Date"]).dt.days
    # Keep original dates and the Phase 2 error flag. An impossible negative
    # duration becomes missing in the feature rather than being treated as valid.
    data["Delivery_Days"] = raw_days.mask(raw_days < 0).astype("Int64")

    data["Discount"] = (
        data["Unit_Price"] - data["Negotiated_Price"]
    ).round(2)
    data["Discount_Percentage"] = (
        100 * data["Discount"] / data["Unit_Price"]
    ).round(2)

    # Missing defective counts stay NaN; missing does NOT mean zero defects.
    data["Defect_Rate"] = (
        100 * data["Defective_Units"] / data["Quantity"]
    ).round(2)
    return data


def save_png(filename, title, ylabel=None):
    plt.title(title)
    if ylabel:
        plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(CHARTS / filename, dpi=150, bbox_inches="tight")
    plt.close()


def create_charts(data):
    CHARTS.mkdir(parents=True, exist_ok=True)

    status = data["Order_Status"].value_counts()
    plt.figure(figsize=(8, 4))
    plt.bar(status.index, status.values)
    save_png("01_order_status.png", "Purchase orders by status", "Orders")

    suppliers = data["Supplier"].value_counts()
    plt.figure(figsize=(9, 4))
    plt.bar(suppliers.index, suppliers.values)
    plt.xticks(rotation=15)
    save_png("02_supplier_orders.png", "Purchase orders by supplier", "Orders")

    plt.figure(figsize=(8, 4))
    plt.hist(data["Quantity"].dropna(), bins=25)
    plt.xlabel("Units per purchase order")
    save_png("03_quantity_histogram.png", "Distribution of order quantities", "Orders")

    price_medians = data.groupby("Item_Category")[["Unit_Price", "Negotiated_Price"]].median()
    ax = price_medians.plot(kind="bar", figsize=(9, 4))
    ax.set_ylabel("Median unit price (currency unspecified)")
    ax.set_xlabel("Item category")
    plt.xticks(rotation=20, ha="right")
    save_png("04_category_prices.png", "Median listed vs negotiated price")

    # Duration and defect charts focus on delivered / partially delivered orders.
    completed = data[data["Order_Status"].isin(COMPLETED)]
    valid_duration = completed["Delivery_Days"].dropna()
    plt.figure(figsize=(8, 4))
    plt.hist(valid_duration, bins=25)
    plt.xlabel("Recorded days between order and delivery")
    save_png("05_delivery_duration.png", "Recorded delivery durations (completed orders)", "Orders")

    valid_defects = completed["Defect_Rate"].dropna()
    plt.figure(figsize=(8, 4))
    plt.hist(valid_defects, bins=25)
    plt.xlabel("Defective units / quantity (%)")
    save_png("06_defect_rate.png", "Recorded defect-rate distribution (completed orders)", "Orders")

    compliance = data["Compliance"].value_counts()
    plt.figure(figsize=(6, 4))
    plt.bar(compliance.index, compliance.values)
    save_png("07_compliance.png", "Recorded compliance status", "Orders")

    monthly = data.groupby(data["Order_Date"].dt.to_period("M")).size().sort_index()
    plt.figure(figsize=(10, 4))
    plt.plot(monthly.index.astype(str), monthly.values, marker="o", markersize=3)
    plt.xticks(rotation=60, ha="right")
    plt.xlabel("Order month")
    save_png("08_monthly_orders.png", "Purchase orders by month", "Orders")

    # Interactive Plotly charts work offline: the first run stores plotly.min.js
    # alongside the HTML files in charts/. Keep that JS file with the HTML.
    fig = px.box(
        data, x="Item_Category", y="Negotiated_Price", points="outliers",
        title="Negotiated unit-price variation by category",
        labels={"Item_Category": "Category", "Negotiated_Price": "Negotiated unit price"},
    )
    fig.write_html(CHARTS / "09_price_by_category.html", include_plotlyjs="directory")

    supplier_values = (
        data.groupby("Supplier", as_index=False)["Total_Amount"]
        .sum().sort_values("Total_Amount", ascending=False)
    )
    fig = px.bar(
        supplier_values, x="Supplier", y="Total_Amount",
        title="Total purchase-order value by supplier (not payments)",
        labels={"Total_Amount": "Ordered value (currency unspecified)"},
    )
    fig.write_html(CHARTS / "10_supplier_order_value.html", include_plotlyjs="directory")


def save_reports(data):
    REPORTS.mkdir(parents=True, exist_ok=True)
    summary = data.groupby("Item_Category").agg(
        Orders=("PO_ID", "size"),
        Total_Ordered_Value=("Total_Amount", "sum"),
        Median_Negotiated_Price=("Negotiated_Price", "median"),
        Median_Discount_Percent=("Discount_Percentage", "median"),
    ).round(2)
    summary.to_csv(REPORTS / "phase3_category_summary.csv")

    completed = data[data["Order_Status"].isin(COMPLETED)]
    lines = [
        "PROCUREGUARD AI - PHASE 3 EDA AND FEATURE ENGINEERING",
        "=" * 58,
        f"Transactions: {len(data)}",
        f"Columns in feature file: {len(data.columns)}",
        f"Unique suppliers: {data['Supplier'].nunique()}",
        f"Item categories: {data['Item_Category'].nunique()}",
        f"Missing Delivery_Date: {data['Delivery_Date'].isna().sum()}",
        f"Missing Defective_Units: {data['Defective_Units'].isna().sum()}",
        f"Missing Delivery_Days (includes invalid negative dates): {data['Delivery_Days'].isna().sum()}",
        f"Missing Defect_Rate: {data['Defect_Rate'].isna().sum()}",
        f"Nonnegative delivery durations for completed orders: {completed['Delivery_Days'].notna().sum()}",
        f"Recorded defect rates for completed orders: {completed['Defect_Rate'].notna().sum()}",
        f"Total ordered value (ALL order statuses): {data['Total_Amount'].sum():,.2f}",
        f"Median order quantity: {data['Quantity'].median():,.0f}",
        f"Median negotiated unit price: {data['Negotiated_Price'].median():.2f}",
        f"Median discount percentage: {data['Discount_Percentage'].median():.2f}%",
        f"Negative raw delivery durations flagged in Phase 2: {data['Delivery_Before_Order'].sum()}",
        "",
        "FEATURE DEFINITIONS",
        "Total_Amount = Quantity * Negotiated_Price",
        "Delivery_Days = Delivery_Date - Order_Date (negative differences set missing)",
        "Discount = Unit_Price - Negotiated_Price",
        "Discount_Percentage = 100 * Discount / Unit_Price",
        "Defect_Rate = 100 * Defective_Units / Quantity",
        "",
        "INTERPRETATION NOTES",
        "- Total_Amount is ORDERED value, not actual money paid; cancelled orders are included.",
        "- Delivery_Days measures recorded elapsed days, not lateness versus a deadline.",
        "- Some pending/cancelled order dates might be planned, not actual delivery dates.",
        "- Missing defects and delivery dates remain missing; neither is filled with zero.",
        "- Item categories contain different products; price differences are not proof of overpricing.",
        "- No machine learning, anomaly labels, or corruption conclusions in Phase 3.",
    ]
    (REPORTS / "phase3_eda_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines


def main():
    print("PHASE 3 - EDA AND FEATURE ENGINEERING")
    print("Reading:", INPUT.name)
    data = engineer_features(load_data())
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    # File includes the 18 Phase 2 fields plus 5 new calculated features.
    data.to_csv(OUTPUT, index=False, date_format="%Y-%m-%d")
    create_charts(data)
    lines = save_reports(data)
    print("\n".join(lines))
    print("\nSaved:", OUTPUT)
    print("Saved: reports/phase3_eda_report.txt")
    print("Saved: reports/phase3_category_summary.csv")
    print("Saved: 8 PNG charts, 2 interactive HTML charts, and plotly.min.js")
    print("PHASE 3 COMPLETED - ready for your verification. No models trained.")


if __name__ == "__main__":
    main()
