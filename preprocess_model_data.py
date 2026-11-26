"""ProcureGuard AI - Phase 5: prepare model inputs without fitting anomaly models.

Run from the ProcureGuard_AI project folder:
    python preprocess_model_data.py                  # MySQL (recommended)
    python preprocess_model_data.py --source csv     # Offline CSV option

The model preprocessor is fitted on TRAINING ROWS ONLY.
Validation/test rows are never used to learn imputation, encoding or scaling.
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "dataset" / "procurement_features.csv"
MODELS = ROOT / "models"
MODEL_DATA = ROOT / "model_data"
REPORTS = ROOT / "reports"

# These are precisely the 23 fields from Phase 3, in database order.
EXPECTED_COLUMNS = [
    "PO_ID", "Supplier", "Order_Date", "Delivery_Date",
    "Item_Category", "Order_Status", "Quantity", "Unit_Price",
    "Negotiated_Price", "Defective_Units", "Compliance",
    "Delivery_Date_Missing", "Defective_Units_Missing",
    "Delivery_Before_Order", "Delivery_Status_Review",
    "Numeric_Value_Review", "Duplicate_PO_ID", "Needs_Data_Review",
    "Total_Amount", "Delivery_Days", "Discount",
    "Discount_Percentage", "Defect_Rate",
]

# Useful independent numeric features, plus two explicit availability signals.
# Discount is excluded because it is redundant with price and discount %.
NUMERIC_FEATURES = [
    "Quantity", "Unit_Price", "Negotiated_Price", "Total_Amount",
    "Delivery_Days", "Discount_Percentage", "Defect_Rate",
    "Delivery_Days_Unavailable", "Defect_Rate_Unavailable",
]
CATEGORICAL_FEATURES = [
    "Supplier", "Item_Category", "Order_Status", "Compliance",
]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# These are for records with an actual/partially completed delivery.
# Pending/cancelled dates might be expected dates, so cannot safely be treated
# as measured delivery durations or observed defect rates.
COMPLETED_STATUSES = {"Delivered", "Partially Delivered"}


def load_csv():
    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"Missing {CSV_PATH}; run Phase 3 first."
        )
    return pd.read_csv(CSV_PATH, encoding="utf-8-sig")


def load_mysql():
    """Use the existing, password-prompting Phase 4 connection helper."""
    from database_connection import get_connection

    connection = None
    cursor = None
    try:
        connection = get_connection()
        cursor = connection.cursor(dictionary=True)
        columns_sql = ", ".join(f"`{name}`" for name in EXPECTED_COLUMNS)
        cursor.execute(
            f"SELECT {columns_sql} "
            "FROM procurement_transactions ORDER BY `PO_ID`"
        )
        records = cursor.fetchall()
        if not records:
            raise ValueError("The MySQL procurement table is empty.")
        return pd.DataFrame.from_records(records, columns=EXPECTED_COLUMNS)
    finally:
        if cursor is not None:
            cursor.close()
        if connection is not None and connection.is_connected():
            connection.close()


def normalize_and_validate(data):
    """Normalize data types; do not fill unknown values here."""
    if set(data.columns) != set(EXPECTED_COLUMNS):
        extra = sorted(set(data.columns) - set(EXPECTED_COLUMNS))
        missing = sorted(set(EXPECTED_COLUMNS) - set(data.columns))
        raise ValueError(f"Unexpected columns. Missing={missing}; extra={extra}")

    data = data[EXPECTED_COLUMNS].copy()
    for col in ["Order_Date", "Delivery_Date"]:
        before = data[col].notna()
        converted = pd.to_datetime(data[col], errors="coerce")
        if (before & converted.isna()).any():
            raise ValueError(f"Invalid nonempty dates in {col}")
        data[col] = converted

    text_cols = [
        "PO_ID", "Supplier", "Item_Category", "Order_Status", "Compliance"
    ]
    for col in text_cols:
        data[col] = data[col].astype("string").str.strip()
        if data[col].isna().any() or data[col].eq("").any():
            raise ValueError(f"Missing/blank values in {col}")

    numeric_cols = [
        name for name in EXPECTED_COLUMNS
        if name not in text_cols + ["Order_Date", "Delivery_Date"]
    ]
    for col in numeric_cols:
        before = data[col].notna()
        converted = pd.to_numeric(data[col], errors="coerce")
        if (before & converted.isna()).any():
            raise ValueError(f"Invalid nonempty numerical values in {col}")
        data[col] = converted

    if data["PO_ID"].duplicated().any():
        raise ValueError("Duplicated PO_ID values: cannot safely split data.")
    if data["Order_Date"].isna().any():
        raise ValueError("Missing Order_Date values: cannot sort chronologically.")
    if (data["Quantity"].isna() | (data["Quantity"] <= 0)).any():
        raise ValueError("Quantity must be present and positive.")
    if (data["Unit_Price"].isna() | (data["Unit_Price"] <= 0)).any():
        raise ValueError("Unit_Price must be present and positive.")
    if data["Negotiated_Price"].isna().any():
        raise ValueError("Missing Negotiated_Price values.")
    return data


def compare_mysql_with_csv(db_data, csv_data):
    """Compare all 23 columns, not just row counts, before modeling."""
    left = db_data.sort_values("PO_ID").reset_index(drop=True)
    right = csv_data.sort_values("PO_ID").reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(
            left, right, check_dtype=False,
            check_exact=False, rtol=1e-8, atol=1e-6
        )
    except AssertionError as exc:
        raise ValueError(
            "MySQL and procurement_features.csv do not match. "
            "Re-run Phase 4 verification before continuing."
        ) from exc
    print("MySQL vs CSV check: all 23 columns match.")


def build_model_view(data):
    """Protect uncertain date/defect interpretations without changing the source."""
    data = data.copy()
    completed = data["Order_Status"].isin(COMPLETED_STATUSES)

    # A date on a pending/cancelled order might be planned, not actual.
    data.loc[~completed, "Delivery_Days"] = np.nan
    data.loc[~completed, "Defect_Rate"] = np.nan

    # Never treat a negative delivery duration as a real duration.
    data.loc[data["Delivery_Days"] < 0, "Delivery_Days"] = np.nan
    data["Delivery_Days_Unavailable"] = (
        data["Delivery_Days"].isna().astype(int)
    )
    data["Defect_Rate_Unavailable"] = (
        data["Defect_Rate"].isna().astype(int)
    )
    return data


def make_preprocessor():
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(
            handle_unknown="ignore", sparse_output=False
        )),
    ])

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("category", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        sparse_threshold=0,
    )


def select_reference_candidates(train):
    """Training-only HEURISTIC reference, NOT confirmed normal labels."""
    condition = (
        train["Compliance"].eq("Yes")
        & train["Order_Status"].isin(COMPLETED_STATUSES)
        & train["Needs_Data_Review"].eq(0)
        & train["Delivery_Days"].notna()
        & train["Defect_Rate"].notna()
    )
    return condition.to_numpy(dtype=bool)


def main(source):
    print("PHASE 5 - MODEL DATA PREPROCESSING")
    print("Requested source:", source)
    csv_data = normalize_and_validate(load_csv())

    if source == "mysql":
        db_data = normalize_and_validate(load_mysql())
        compare_mysql_with_csv(db_data, csv_data)
        data = db_data
    else:
        print("Offline CSV mode: MySQL was not queried.")
        data = csv_data

    data = build_model_view(data)
    data = data.sort_values(
        ["Order_Date", "PO_ID"], kind="mergesort"
    ).reset_index(drop=True)
    n = len(data)
    if n < 50:
        raise ValueError("Too few records for this demo split (<50).")

    # Approx. 70/15/15 chronological split; no shuffling.
    n_train = int(n * 0.70)
    n_val = (n - n_train) // 2
    train = data.iloc[:n_train].copy()
    val = data.iloc[n_train:n_train + n_val].copy()
    test = data.iloc[n_train + n_val:].copy()
    assert len(train) + len(val) + len(test) == n
    assert train["Order_Date"].max() <= val["Order_Date"].min()
    assert val["Order_Date"].max() <= test["Order_Date"].min()

    # Fit on TRAIN ONLY. Transform validation/test using the SAME values.
    processor = make_preprocessor()
    x_train = processor.fit_transform(train[MODEL_FEATURES]).astype("float32")
    x_val = processor.transform(val[MODEL_FEATURES]).astype("float32")
    x_test = processor.transform(test[MODEL_FEATURES]).astype("float32")
    features = processor.get_feature_names_out().tolist()

    candidate_mask = select_reference_candidates(train)
    x_reference = x_train[candidate_mask]
    if len(x_reference) < 30:
        raise ValueError("Fewer than 30 training reference candidates found.")

    for label, x in [
        ("train", x_train), ("validation", x_val),
        ("test", x_test), ("reference", x_reference)
    ]:
        if not np.isfinite(x).all():
            raise ValueError(f"NaN or Infinity remains in {label} matrix")
        if x.shape[1] != len(features):
            raise ValueError(f"Inconsistent feature count in {label}")

    for folder in [MODELS, MODEL_DATA, REPORTS]:
        folder.mkdir(parents=True, exist_ok=True)

    # Saved settings must be reused unchanged in Phases 6/7 and inference.
    joblib.dump(processor, MODELS / "preprocessor.joblib")
    np.save(MODEL_DATA / "X_train.npy", x_train)
    np.save(MODEL_DATA / "X_validation.npy", x_val)
    np.save(MODEL_DATA / "X_test.npy", x_test)
    np.save(MODEL_DATA / "X_reference_train.npy", x_reference)

    # Keep identities separately, never in the model feature matrix.
    split_files = []
    for name, frame, ref_flags in [
        ("train", train, candidate_mask),
        ("validation", val, np.zeros(len(val), dtype=bool)),
        ("test", test, np.zeros(len(test), dtype=bool)),
    ]:
        table = frame[["PO_ID", "Order_Date"]].copy()
        table["Split"] = name
        table["Reference_Candidate"] = ref_flags.astype(int)
        split_files.append(table)
    split_table = pd.concat(split_files, ignore_index=True)
    split_table.to_csv(MODEL_DATA / "split_assignments.csv", index=False)

    metadata = {
        "data_source": source,
        "record_count": n,
        "training_rows": len(train),
        "validation_rows": len(val),
        "test_rows": len(test),
        "reference_candidate_rows": len(x_reference),
        "numeric_inputs": NUMERIC_FEATURES,
        "categorical_inputs": CATEGORICAL_FEATURES,
        "transformed_feature_names": features,
        "scikit_learn_version": sklearn.__version__,
        "reference_policy": (
            "Training rows only: compliant, delivered/partially delivered, "
            "no data-review flags, delivery duration and defect rate observed. "
            "These are NOT verified normal labels."
        ),
        "temporal_leakage_caveat": (
            "Order_Status, Compliance, Delivery_Days and Defect_Rate may "
            "be known only after ordering. Intended for retrospective auditing."
        ),
    }
    (MODELS / "preprocessing_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    report = [
        "PROCUREGUARD AI - PHASE 5 PREPROCESSING REPORT",
        "=" * 52,
        f"Data source: {source}",
        f"Original rows: {n}",
        "Original columns: 23",
        f"Train rows: {len(train)}",
        f"Validation rows: {len(val)}",
        f"Test rows: {len(test)}",
        f"Candidate reference rows (train only): {len(x_reference)}",
        f"Model input fields: {len(MODEL_FEATURES)}",
        f"Encoded feature columns: {len(features)}",
        f"X_train shape: {x_train.shape}",
        f"X_validation shape: {x_val.shape}",
        f"X_test shape: {x_test.shape}",
        f"X_reference_train shape: {x_reference.shape}",
        f"Train dates: {train['Order_Date'].min().date()} to {train['Order_Date'].max().date()}",
        f"Validation dates: {val['Order_Date'].min().date()} to {val['Order_Date'].max().date()}",
        f"Test dates: {test['Order_Date'].min().date()} to {test['Order_Date'].max().date()}",
        "Missing numerical values: training medians in model matrix only",
        "Categories: one-hot encoded from training rows only",
        "Scaling: RobustScaler fitted on training rows only",
        "Raw files and MySQL table: not modified",
        "Reference candidates: heuristic, not ground-truth normal labels",
        "Model training: NOT performed",
    ]
    (REPORTS / "phase5_preprocessing_report.txt").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print("\n".join(report))
    print("\nSaved models/preprocessor.joblib and preprocessing_metadata.json")
    print("Saved 4 model_data/*.npy arrays and split_assignments.csv")
    print("Saved reports/phase5_preprocessing_report.txt")
    print("PHASE 5 PREPROCESSING COMPLETED - no anomaly models trained.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", choices=["mysql", "csv"], default="mysql",
        help="Read MySQL and cross-check CSV, or use CSV without MySQL.",
    )
    args = parser.parse_args()
    try:
        main(args.source)
    except Exception as exc:
        print("PHASE 5 FAILED:", exc)
        raise SystemExit(1) from exc
