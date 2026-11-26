"""Analyze uploaded procurement CSVs with the EXISTING ProcureGuard models.

Input: UTF-8 CSV with exactly the 11 original Kaggle procurement fields.
Output: scored DataFrame in memory. No MySQL writes, Groq calls, or retraining.

Load joblib and keras artifacts ONLY from your own trusted project models/ folder.
NEVER load model files or Python code from a user upload.
"""
from __future__ import annotations

import io
import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from clean_dataset import REQUIRED_COLUMNS, clean_data
from eda_feature_engineering import engineer_features
from preprocess_model_data import (
    CATEGORICAL_FEATURES,
    MODEL_FEATURES,
    build_model_view,
    normalize_and_validate,
)

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
MAX_CSV_BYTES = 5 * 1024 * 1024  # Local demo limit; prevents huge files from exhausting RAM.
MAX_ROWS = 2000


class UploadValidationError(ValueError):
    """Input file has problems that should be shown to the uploading user."""


def prepare_uploaded_csv(csv_bytes: bytes) -> tuple[pd.DataFrame, dict]:
    """Use the same Phase 2 -> Phase 3 -> Phase 5 feature logic as training."""
    if not isinstance(csv_bytes, bytes) or not csv_bytes:
        raise UploadValidationError("Select a nonempty CSV file.")
    if len(csv_bytes) > MAX_CSV_BYTES:
        raise UploadValidationError("CSV is too large. Maximum size is 5 MB.")
    try:
        source = pd.read_csv(io.BytesIO(csv_bytes), encoding="utf-8-sig")
    except (UnicodeError, pd.errors.ParserError, ValueError) as exc:
        raise UploadValidationError("Could not read the file as a UTF-8 CSV.") from exc
    if source.empty:
        raise UploadValidationError("CSV contains no purchase-order records.")
    if len(source) > MAX_ROWS:
        raise UploadValidationError(f"Use at most {MAX_ROWS} orders per upload.")

    missing = sorted(set(REQUIRED_COLUMNS) - set(source.columns))
    extra = sorted(set(source.columns) - set(REQUIRED_COLUMNS))
    if missing or extra:
        raise UploadValidationError(
            f"Column mismatch. Missing: {missing or 'none'}. "
            f"Unexpected: {extra or 'none'}. "
            "Use the original 11-column procurement CSV format."
        )
    source = source[REQUIRED_COLUMNS].copy()
    try:
        clean, summary = clean_data(source)
        # The trained Phase 5 pipeline requires unique purchase-order IDs.
        if clean["Duplicate_PO_ID"].eq(1).any():
            raise UploadValidationError("Duplicate PO_ID values detected. Use one row per PO_ID.")

        # clean_data serializes dates as YYYY-MM-DD. Restore timestamps before
        # using the EXACT Phase 3 feature computation function.
        for col in ("Order_Date", "Delivery_Date"):
            clean[col] = pd.to_datetime(clean[col], format="%Y-%m-%d", errors="coerce")
        features = engineer_features(clean)
        checked = normalize_and_validate(features)
        if len(checked) != len(source):
            raise UploadValidationError("Row count changed unexpectedly during processing.")
        if not np.isfinite(checked["Total_Amount"].astype(float).to_numpy()).all():
            raise UploadValidationError("Nonfinite ordered values; check prices and quantities.")
        return checked, summary
    except UploadValidationError:
        raise
    except (TypeError, ValueError, OverflowError, KeyError) as exc:
        raise UploadValidationError(f"CSV validation failed: {exc}") from exc


@lru_cache(maxsize=1)
def load_trusted_models():
    """Load locally trained artifacts once per app process; never from uploads."""
    required = {
        "preprocessor": MODELS / "preprocessor.joblib",
        "autoencoder": MODELS / "autoencoder.keras",
        "isolation_forest": MODELS / "isolation_forest.joblib",
        "ae_threshold": MODELS / "autoencoder_threshold.json",
        "if_threshold": MODELS / "isolation_forest_threshold.json",
    }
    absent = [str(path) for path in required.values() if not path.is_file()]
    if absent:
        raise FileNotFoundError(
            "Missing saved Phase 5-7 model artifacts: " + ", ".join(absent) +
            ". Copy your existing models/ folder; do NOT retrain automatically."
        )
    # Use only trusted files created by your training scripts. joblib is pickle-based.
    from tensorflow import keras

    preprocessor = joblib.load(required["preprocessor"])
    autoencoder = keras.models.load_model(required["autoencoder"], compile=False)
    isolation_forest = joblib.load(required["isolation_forest"])
    with required["ae_threshold"].open("r", encoding="utf-8") as f:
        ae_threshold = float(json.load(f)["threshold"])
    with required["if_threshold"].open("r", encoding="utf-8") as f:
        if_threshold = float(json.load(f)["threshold"])
    if not np.isfinite([ae_threshold, if_threshold]).all():
        raise ValueError("Saved anomaly thresholds are invalid.")
    return preprocessor, autoencoder, isolation_forest, ae_threshold, if_threshold


def find_unknown_categories(checked: pd.DataFrame, preprocessor) -> dict[str, list[str]]:
    """Warn about new categories that were unseen in the training encoder."""
    try:
        fitted_ohe = preprocessor.named_transformers_["category"].named_steps["onehot"]
        trained = dict(zip(CATEGORICAL_FEATURES, fitted_ohe.categories_))
        return {
            col: sorted(set(checked[col].dropna().astype(str)) - set(map(str, trained[col])))
            for col in CATEGORICAL_FEATURES
            if set(checked[col].dropna().astype(str)) - set(map(str, trained[col]))
        }
    except (AttributeError, KeyError, TypeError):
        # Model checking/scoring should still work if sklearn internals differ.
        return {}


def score_prepared_rows(
    checked: pd.DataFrame,
    *,
    preprocessor,
    autoencoder,
    isolation_forest,
    ae_threshold: float,
    if_threshold: float,
) -> pd.DataFrame:
    """Reuse fixed training preprocessor and original calibration thresholds."""
    view = build_model_view(checked)
    x = np.asarray(preprocessor.transform(view[MODEL_FEATURES]), dtype="float32")
    if x.ndim != 2 or x.shape[0] != len(checked) or not np.isfinite(x).all():
        raise ValueError("Preprocessed upload has invalid dimensions or nonfinite values.")
    predicted = np.asarray(autoencoder.predict(x, batch_size=64, verbose=0))
    if predicted.shape != x.shape or not np.isfinite(predicted).all():
        raise ValueError("Autoencoder output shape is invalid. Verify the saved model.")
    ae_score = np.mean((x.astype("float64") - predicted.astype("float64")) ** 2, axis=1)
    if_score = -np.asarray(isolation_forest.score_samples(x), dtype="float64")
    if if_score.shape != (len(checked),) or not np.isfinite(if_score).all():
        raise ValueError("Isolation Forest returned invalid scores.")

    ae_flag = ae_score > ae_threshold
    if_flag = if_score > if_threshold
    agreement = np.select(
        [ae_flag & if_flag, ae_flag & ~if_flag, ~ae_flag & if_flag],
        ["Both", "Autoencoder only", "Isolation Forest only"],
        default="Neither",
    )
    result = checked.copy()
    result["ae_score"] = ae_score
    result["ae_threshold"] = ae_threshold
    result["ae_flag"] = ae_flag.astype(int)
    result["if_score"] = if_score
    result["if_threshold"] = if_threshold
    result["if_flag"] = if_flag.astype(int)
    result["agreement_type"] = agreement
    return result


def score_uploaded_csv(csv_bytes: bytes) -> tuple[pd.DataFrame, dict, dict]:
    checked, summary = prepare_uploaded_csv(csv_bytes)
    preprocessor, ae, forest, ae_t, if_t = load_trusted_models()
    unseen = find_unknown_categories(checked, preprocessor)
    scored = score_prepared_rows(
        checked,
        preprocessor=preprocessor,
        autoencoder=ae,
        isolation_forest=forest,
        ae_threshold=ae_t,
        if_threshold=if_t,
    )
    return scored, summary, unseen


def make_safe_csv(results: pd.DataFrame) -> bytes:
    """Escape spreadsheet formulas in untrusted text fields in downloaded CSV."""
    data = results.copy()
    for column in data.select_dtypes(include=["object", "string"]).columns:
        data[column] = data[column].map(
            lambda v: "'" + v if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@"))
            else v
        )
    return data.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
