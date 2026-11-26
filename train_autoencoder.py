"""ProcureGuard AI - Phase 6: Train and calibrate a Keras Autoencoder.

Run in VS Code from the existing ProcureGuard_AI project:
    python train_autoencoder.py

Input: saved Phase 5 arrays, preprocessor, split assignments, and source CSV.
Output: trained .keras model, validation-calibrated threshold, scores,
        figures, and a readable report. Does not alter Phase 5 inputs or MySQL.

The reference screening policy is a proxy, NOT a verified normal label.
"""

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # Save charts without needing a separate chart window.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import tensorflow as tf
except ImportError as exc:
    raise SystemExit(
        "TensorFlow is not installed in this Python environment. "
        "Install it with: python -m pip install tensorflow"
    ) from exc

from preprocess_model_data import (
    MODEL_FEATURES,
    build_model_view,
    normalize_and_validate,
)

ROOT = Path(__file__).resolve().parent
MODEL_DATA = ROOT / "model_data"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
CHARTS = ROOT / "charts"
DATASET = ROOT / "dataset" / "procurement_features.csv"

SEED = 42
MAX_EPOCHS = 150
BATCH_SIZE = 16
PATIENCE = 15
CALIBRATION_PERCENTILE = 95.0  # Set before inspecting the test results.
COMPLETED_STATUSES = {"Delivered", "Partially Delivered"}


def load_phase5():
    """Load saved matrices; confirm they still match their PO IDs and source data."""
    required_paths = [
        DATASET,
        MODEL_DATA / "split_assignments.csv",
        MODELS / "preprocessor.joblib",
        MODELS / "preprocessing_metadata.json",
    ] + [MODEL_DATA / f"{name}.npy" for name in (
        "X_train", "X_validation", "X_test", "X_reference_train"
    )]
    missing = [str(p) for p in required_paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing Phase 5 files. Run preprocess_model_data.py first:\n"
            + "\n".join(missing)
        )

    arrays = {
        name: np.load(MODEL_DATA / f"X_{name}.npy", allow_pickle=False)
        for name in ("train", "validation", "test", "reference_train")
    }
    metadata = json.loads(
        (MODELS / "preprocessing_metadata.json").read_text(encoding="utf-8")
    )
    processor = joblib.load(MODELS / "preprocessor.joblib")
    splits = pd.read_csv(MODEL_DATA / "split_assignments.csv")
    source = normalize_and_validate(pd.read_csv(DATASET, encoding="utf-8-sig"))
    view = build_model_view(source)

    if splits["PO_ID"].duplicated().any() or source["PO_ID"].duplicated().any():
        raise ValueError("PO_ID values must be unique in both source and split files.")
    if set(splits["PO_ID"]) != set(source["PO_ID"]):
        raise ValueError("PO IDs in split_assignments.csv do not match the CSV.")
    if len(splits) != metadata["record_count"]:
        raise ValueError("Split assignments and Phase 5 metadata row counts differ.")

    expected_rows = {
        "train": metadata["training_rows"],
        "validation": metadata["validation_rows"],
        "test": metadata["test_rows"],
        "reference_train": metadata["reference_candidate_rows"],
    }
    feature_names = metadata["transformed_feature_names"]
    if processor.get_feature_names_out().tolist() != feature_names:
        raise ValueError("Saved preprocessor columns do not match metadata.")
    expected_features = len(feature_names)

    for name, arr in arrays.items():
        if arr.ndim != 2 or arr.shape != (expected_rows[name], expected_features):
            raise ValueError(f"Unexpected shape for X_{name}: {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values in X_{name}.")

    indexed_view = view.set_index("PO_ID")
    by_split = {}
    for split_name in ("train", "validation", "test"):
        assignment = splits.loc[splits["Split"] == split_name].reset_index(drop=True)
        if len(assignment) != expected_rows[split_name]:
            raise ValueError(f"Wrong assignment count for {split_name}.")
        selected = indexed_view.loc[assignment["PO_ID"].tolist()].reset_index()
        reconstructed_matrix = processor.transform(selected[MODEL_FEATURES]).astype("float32")
        if not np.allclose(
            reconstructed_matrix, arrays[split_name], rtol=1e-5, atol=1e-5
        ):
            raise ValueError(
                f"X_{split_name} does not correspond to current CSV and "
                "saved preprocessor. Rerun Phase 5 and retry."
            )
        by_split[split_name] = (assignment, selected)

    train_assignments = by_split["train"][0]
    ref_mask = train_assignments["Reference_Candidate"].astype(bool).to_numpy()
    if not np.array_equal(arrays["train"][ref_mask], arrays["reference_train"]):
        raise ValueError("X_reference_train differs from reference assignments in X_train.")

    return arrays, by_split, metadata


def validation_reference_mask(val_rows):
    """Reuse Phase 5 candidate-reference policy on validation rows ONLY."""
    return (
        val_rows["Compliance"].eq("Yes")
        & val_rows["Order_Status"].isin(COMPLETED_STATUSES)
        & val_rows["Needs_Data_Review"].eq(0)
        & val_rows["Delivery_Days"].notna()
        & val_rows["Defect_Rate"].notna()
    ).to_numpy(dtype=bool)


def make_autoencoder(feature_count):
    """Small network to reduce overfitting on a 280-row reference dataset."""
    inputs = tf.keras.Input(shape=(feature_count,), name="procurement_features")
    x = tf.keras.layers.Dense(16, activation="relu", name="encoder_1")(inputs)
    x = tf.keras.layers.Dense(8, activation="relu", name="encoder_2")(x)
    x = tf.keras.layers.Dense(4, activation="linear", name="bottleneck")(x)
    x = tf.keras.layers.Dense(8, activation="relu", name="decoder_1")(x)
    x = tf.keras.layers.Dense(16, activation="relu", name="decoder_2")(x)
    outputs = tf.keras.layers.Dense(
        feature_count, activation="linear", name="reconstruction"
    )(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="procureguard_autoencoder")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="mse",
    )
    return model


def reconstruction_mse(model, matrix):
    """One MSE anomaly score per transaction; greater means less familiar."""
    predicted = model.predict(matrix, batch_size=64, verbose=0)
    if predicted.shape != matrix.shape:
        raise ValueError("Autoencoder reconstructed an unexpected feature shape.")
    error = np.mean((matrix.astype("float64") - predicted.astype("float64")) ** 2, axis=1)
    if not np.isfinite(error).all():
        raise ValueError("Non-finite reconstruction errors.")
    return error


def plot_training(history):
    plt.figure(figsize=(8, 4.5))
    plt.plot(history.history["loss"], label="Reference training loss")
    plt.plot(history.history["val_loss"], label="Internal early-stopping loss")
    plt.xlabel("Epoch")
    plt.ylabel("Mean squared reconstruction error")
    plt.title("Autoencoder training history")
    plt.legend()
    plt.tight_layout()
    plt.savefig(CHARTS / "phase6_training_loss.png", dpi=150)
    plt.close()


def plot_scores(calibration_scores, test_scores, threshold):
    plt.figure(figsize=(8, 4.5))
    plt.hist(calibration_scores, bins=15, alpha=0.65, label="Validation reference")
    plt.hist(test_scores, bins=25, alpha=0.5, label="All test orders")
    plt.axvline(threshold, color="red", linestyle="--", label="95th percentile threshold")
    plt.xlabel("Per-transaction reconstruction MSE")
    plt.ylabel("Number of orders")
    plt.title("Reconstruction errors and fixed anomaly threshold")
    plt.legend()
    plt.tight_layout()
    plt.savefig(CHARTS / "phase6_reconstruction_errors.png", dpi=150)
    plt.close()


def plot_threshold_analysis(sensitivity):
    plt.figure(figsize=(8, 4.5))
    plt.plot(
        sensitivity["Percentile"], sensitivity["All_Validation_Flagged"],
        marker="o"
    )
    plt.xlabel("Validation reference percentile")
    plt.ylabel("Total validation transactions flagged")
    plt.title("Threshold sensitivity (validation only)")
    plt.xticks(sensitivity["Percentile"].tolist())
    plt.tight_layout()
    plt.savefig(CHARTS / "phase6_threshold_sensitivity.png", dpi=150)
    plt.close()


def save_scores(by_split, scores, threshold, calibration_mask):
    result_frames = []
    for split_name in ("train", "validation", "test"):
        assignment, _ = by_split[split_name]
        one = assignment[["PO_ID", "Order_Date", "Split"]].copy()
        one["Reconstruction_MSE"] = scores[split_name]
        one["Is_Anomaly"] = (scores[split_name] > threshold).astype(int)
        one["Threshold"] = float(threshold)
        one["Calibration_Reference"] = 0
        if split_name == "validation":
            one["Calibration_Reference"] = calibration_mask.astype(int)
        result_frames.append(one)
    scores_frame = pd.concat(result_frames, ignore_index=True)
    scores_frame.to_csv(REPORTS / "phase6_anomaly_scores.csv", index=False)
    return scores_frame


def main():
    print("PROCUREGUARD AI - PHASE 6 AUTOENCODER")
    print("Reading existing Phase 5 files; MySQL and raw data stay unchanged.")
    arrays, by_split, metadata = load_phase5()
    feature_count = arrays["train"].shape[1]
    val_mask = validation_reference_mask(by_split["validation"][1])
    n_calibration = int(val_mask.sum())
    if n_calibration < 20:
        raise ValueError(
            f"Only {n_calibration} validation reference candidates; "
            "too few to calibrate the threshold responsibly."
        )

    reference = arrays["reference_train"].astype("float32")
    tf.keras.utils.set_random_seed(SEED)
    permutation = np.random.default_rng(SEED).permutation(len(reference))
    count_fit = int(0.8 * len(reference))
    x_fit = reference[permutation[:count_fit]]
    x_early = reference[permutation[count_fit:]]

    print(f"Training reference candidates: {len(reference)}")
    print(f"Fit rows: {len(x_fit)} | Internal early-stop rows: {len(x_early)}")
    print(f"Validation reference candidates for calibration: {n_calibration}")
    print(f"Input/Output features: {feature_count}")
    print("Model: 25 -> 16 -> 8 -> 4 -> 8 -> 16 -> 25 (when 25 inputs)")

    model = make_autoencoder(feature_count)
    model.summary()
    stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=PATIENCE, min_delta=0.0001,
        restore_best_weights=True
    )
    history = model.fit(
        x_fit, x_fit,
        validation_data=(x_early, x_early),
        epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[stop],
        shuffle=True,
        verbose=2,
    )

    for path in (MODELS, REPORTS, CHARTS):
        path.mkdir(parents=True, exist_ok=True)
    model_path = MODELS / "autoencoder.keras"
    model.save(model_path)
    reloaded = tf.keras.models.load_model(model_path, compile=False)

    scores = {
        split: reconstruction_mse(reloaded, arrays[split])
        for split in ("train", "validation", "test")
    }
    reference_validation_errors = scores["validation"][val_mask]
    threshold = float(np.percentile(reference_validation_errors, CALIBRATION_PERCENTILE))
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("Invalid threshold; inspect reconstruction errors.")

    sensitivity = pd.DataFrame([
        {
            "Percentile": p,
            "Threshold": float(np.percentile(reference_validation_errors, p)),
            "Validation_Reference_Flagged": int((reference_validation_errors > np.percentile(reference_validation_errors, p)).sum()),
            "All_Validation_Flagged": int((scores["validation"] > np.percentile(reference_validation_errors, p)).sum()),
        }
        for p in (90.0, 95.0, 97.5, 99.0)
    ])
    sensitivity.to_csv(REPORTS / "phase6_threshold_analysis.csv", index=False)

    scored = save_scores(by_split, scores, threshold, val_mask)
    plot_training(history)
    plot_scores(reference_validation_errors, scores["test"], threshold)
    plot_threshold_analysis(sensitivity)

    threshold_info = {
        "model_filename": "autoencoder.keras",
        "score": "Mean squared error across all transformed input columns",
        "higher_is_more_unusual": True,
        "flag_rule": "Reconstruction_MSE > threshold",
        "percentile": CALIBRATION_PERCENTILE,
        "threshold": threshold,
        "calibration_source": "Screened validation transactions, not test data",
        "validation_reference_count": n_calibration,
        "reference_is_ground_truth_normal": False,
        "seed": SEED,
        "training_reference_count": len(reference),
        "fit_count": len(x_fit),
        "early_stopping_count": len(x_early),
        "feature_count": feature_count,
        "phase5_model_feature_names": metadata["transformed_feature_names"],
        "caution": (
            "Proxy-normal screening is based on compliance, status and data "
            "completeness. Flags are investigation indicators, not corruption proof. "
            "A 95th-percentile threshold is not a measured 5% false-positive rate."
        ),
    }
    (MODELS / "autoencoder_threshold.json").write_text(
        json.dumps(threshold_info, indent=2), encoding="utf-8"
    )
    summary_lines = [
        "PROCUREGUARD AI - PHASE 6 AUTOENCODER TRAINING REPORT",
        "=" * 58,
        f"TensorFlow version: {tf.__version__}",
        f"Training reference rows: {len(reference)}",
        f"Rows fitted: {len(x_fit)}",
        f"Rows used for internal early stopping: {len(x_early)}",
        f"Validation reference rows for threshold: {n_calibration}",
        f"Number of model input features: {feature_count}",
        f"Epochs completed: {len(history.history['loss'])}",
        f"Lowest internal validation loss: {min(history.history['val_loss']):.6f}",
        f"Selected threshold: {threshold:.8f}",
        f"Calibration rule: {CALIBRATION_PERCENTILE:g}th percentile of validation reference MSE",
        f"Training orders flagged: {int((scores['train'] > threshold).sum())} / {len(scores['train'])}",
        f"Validation orders flagged: {int((scores['validation'] > threshold).sum())} / {len(scores['validation'])}",
        f"Test orders flagged: {int((scores['test'] > threshold).sum())} / {len(scores['test'])}",
        f"Saved score rows: {len(scored)}",
        "No test data used in training, early stopping or threshold calibration.",
        "Threshold selected before examining test scores.",
        "Candidate-normal screening is heuristic; it is NOT ground-truth normality.",
        "Flags are review indicators, not verified corruption or measured false positives.",
        "No Isolation Forest or LLM trained in Phase 6.",
    ]
    (REPORTS / "phase6_autoencoder_report.txt").write_text(
        "\n".join(summary_lines) + "\n", encoding="utf-8"
    )
    print("\n" + "\n".join(summary_lines))
    print("\nSaved models/autoencoder.keras and autoencoder_threshold.json")
    print("Saved reports/phase6_autoencoder_report.txt")
    print("Saved reports/phase6_anomaly_scores.csv and phase6_threshold_analysis.csv")
    print("Saved three Phase 6 charts in charts/")
    print("PHASE 6 COMPLETED - please verify outputs before Phase 7.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("PHASE 6 FAILED:", exc)
        raise SystemExit(1) from exc
