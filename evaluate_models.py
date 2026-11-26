"""ProcureGuard AI - Phase 8: controlled benchmark of LOCKED anomaly models.

Run inside your existing Python 3.12 environment:
    python evaluate_models.py

No model fitting or threshold tuning. Only pre-existing test rows are used.
Original test records are UNLABELED controls; injected counterfactuals are
known *manipulations*, not proven fraud. Consequently reported classification
metrics are valid only for this artificial benchmark, NOT real-world accuracy.
"""

from pathlib import Path
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (confusion_matrix, precision_score, recall_score,
                             f1_score, roc_auc_score)

from preprocess_model_data import (
    MODEL_FEATURES, build_model_view, normalize_and_validate,
)

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "dataset" / "procurement_features.csv"
MODEL_DATA = ROOT / "model_data"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
CHARTS = ROOT / "charts"

SEED = 42
PERCENTILES = (90.0, 95.0, 97.5, 99.0)
SCENARIOS = (
    "High_Quantity", "High_Negotiated_Price",
    "Long_Delivery", "High_Defect_Rate",
)


def required_files():
    names = [
        SOURCE, MODEL_DATA / "X_test.npy", MODEL_DATA / "split_assignments.csv",
        MODELS / "preprocessor.joblib", MODELS / "preprocessing_metadata.json",
        MODELS / "autoencoder.keras", MODELS / "autoencoder_threshold.json",
        MODELS / "isolation_forest.joblib",
        MODELS / "isolation_forest_threshold.json",
        REPORTS / "phase6_anomaly_scores.csv",
        REPORTS / "phase7_isolation_forest_scores.csv",
    ]
    absent = [str(p) for p in names if not p.is_file()]
    if absent:
        raise FileNotFoundError(
            "These previous-phase files are missing:\n" + "\n".join(absent)
        )


def load_and_check():
    """Verify original test PO order and saved predictions before evaluation."""
    required_files()
    meta = json.loads((MODELS / "preprocessing_metadata.json").read_text("utf-8"))
    version = meta.get("scikit_learn_version")
    if version and version != sklearn.__version__:
        raise ValueError(
            f"Saved preprocessor uses sklearn {version}, but this environment uses "
            f"{sklearn.__version__}. Use the SAME version before loading joblib."
        )
    processor = joblib.load(MODELS / "preprocessor.joblib")  # Trusted local project files ONLY
    if processor.get_feature_names_out().tolist() != meta["transformed_feature_names"]:
        raise ValueError("Preprocessor feature names differ from Phase 5 metadata.")

    source = normalize_and_validate(pd.read_csv(SOURCE, encoding="utf-8-sig"))
    if source["PO_ID"].duplicated().any():
        raise ValueError("Duplicate PO_ID values in the source.")
    assignments = pd.read_csv(MODEL_DATA / "split_assignments.csv")
    test_assignments = assignments.loc[assignments["Split"] == "test"].reset_index(drop=True)
    if len(source) != 777 or len(test_assignments) != 117:
        raise ValueError("Expected 777 source rows and 117 assigned test rows.")
    if test_assignments["PO_ID"].duplicated().any():
        raise ValueError("Duplicate PO_ID in test assignments.")
    indexed = source.set_index("PO_ID")
    if not set(test_assignments["PO_ID"]).issubset(set(indexed.index)):
        raise ValueError("A test PO_ID is not in the source CSV.")
    raw_test = indexed.loc[test_assignments["PO_ID"].tolist()].reset_index()
    if (pd.to_datetime(raw_test["Order_Date"]).dt.strftime("%Y-%m-%d")
            != test_assignments["Order_Date"].astype(str)).any():
        raise ValueError("Test PO_ID and Order_Date assignments are not aligned.")
    test_view = build_model_view(raw_test)
    x_from_csv = processor.transform(test_view[MODEL_FEATURES]).astype("float32")
    x_saved = np.load(MODEL_DATA / "X_test.npy", allow_pickle=False)
    if x_saved.shape != (117, len(meta["transformed_feature_names"])):
        raise ValueError(f"Unexpected saved X_test shape: {x_saved.shape}")
    if not np.allclose(x_from_csv, x_saved, rtol=1e-5, atol=1e-5):
        raise ValueError("CSV/test assignments and saved X_test do not match. STOP.")

    # Import TensorFlow only AFTER sanity-checking the model inputs.
    import tensorflow as tf
    ae = tf.keras.models.load_model(MODELS / "autoencoder.keras", compile=False)
    isolation = joblib.load(MODELS / "isolation_forest.joblib")
    if ae.input_shape[-1] != x_saved.shape[1] or ae.output_shape[-1] != x_saved.shape[1]:
        raise ValueError("Autoencoder input/output width differs from X_test.")
    if isolation.n_features_in_ != x_saved.shape[1]:
        raise ValueError("Isolation Forest feature width differs from X_test.")
    ae_info = json.loads((MODELS / "autoencoder_threshold.json").read_text("utf-8"))
    if_info = json.loads((MODELS / "isolation_forest_threshold.json").read_text("utf-8"))
    ae_threshold = float(ae_info["threshold"])
    if_threshold = float(if_info["threshold"])
    if (not np.isfinite(ae_threshold) or not np.isfinite(if_threshold)):
        raise ValueError("Nonfinite saved threshold.")
    return (processor, ae, isolation, raw_test, test_view, x_saved,
            test_assignments, ae_threshold, if_threshold)


def model_scores(ae, isolation, x):
    """Higher means more unusual for BOTH models."""
    reconstructed = ae.predict(x, batch_size=64, verbose=0)
    if reconstructed.shape != x.shape:
        raise ValueError("Autoencoder reconstruction shape differs from input.")
    ae_score = np.mean(
        (x.astype("float64") - reconstructed.astype("float64")) ** 2, axis=1
    )
    if_score = -isolation.score_samples(x)
    if not (np.isfinite(ae_score).all() and np.isfinite(if_score).all()):
        raise ValueError("Model returned NaN or infinity scores.")
    return ae_score, if_score


def verify_original_scores(test_assignments, ae_score, if_score, thresholds):
    """Avoid mixing model artifacts from different runs."""
    specs = [
        ("phase6_anomaly_scores.csv", "Reconstruction_MSE", "Is_Anomaly",
         ae_score, thresholds[0]),
        ("phase7_isolation_forest_scores.csv", "IsolationForest_Score",
         "IsolationForest_Flag", if_score, thresholds[1]),
    ]
    test_ids = test_assignments["PO_ID"].tolist()
    for filename, score_col, flag_col, computed, threshold in specs:
        saved = pd.read_csv(REPORTS / filename)
        saved = saved.loc[saved["Split"] == "test"]
        if saved["PO_ID"].duplicated().any() or set(saved["PO_ID"]) != set(test_ids):
            raise ValueError(f"Test PO IDs differ in {filename}")
        saved = saved.set_index("PO_ID").loc[test_ids]
        if not np.allclose(saved[score_col].to_numpy(float), computed,
                           rtol=1e-4, atol=1e-6):
            raise ValueError(f"Saved scores in {filename} do not match loaded model.")
        if not np.array_equal(saved[flag_col].to_numpy(int), (computed > threshold).astype(int)):
            raise ValueError(f"Saved flags in {filename} do not match saved threshold.")


def make_counterfactuals(original, scenario):
    """Make physically consistent, deliberately extreme COPIES of test rows."""
    changed = original.copy(deep=True)
    if scenario == "High_Quantity":
        changed["Quantity"] = np.maximum(
            np.ceil(changed["Quantity"].to_numpy(float) * 4), 5000
        ).astype(int)
    elif scenario == "High_Negotiated_Price":
        changed["Negotiated_Price"] = np.maximum(
            changed["Unit_Price"] * 3,
            changed["Negotiated_Price"] * 3
        ).round(2)
    elif scenario == "Long_Delivery":
        changed["Delivery_Date"] = (
            pd.to_datetime(changed["Delivery_Date"]) + pd.Timedelta(days=120)
        )
        changed["Delivery_Days"] = (
            pd.to_numeric(changed["Delivery_Days"]) + 120
        )
    elif scenario == "High_Defect_Rate":
        changed["Defective_Units"] = np.maximum(
            changed["Defective_Units"].to_numpy(float),
            np.ceil(changed["Quantity"].to_numpy(float) * 0.8),
        ).astype(int)
    else:
        raise ValueError(f"Unknown scenario {scenario}")

    # Recalculate dependent features so one synthetic row remains internally coherent.
    changed["Total_Amount"] = (
        changed["Quantity"] * changed["Negotiated_Price"]
    ).round(2)
    changed["Discount"] = (
        changed["Unit_Price"] - changed["Negotiated_Price"]
    ).round(2)
    changed["Discount_Percentage"] = (
        100 * changed["Discount"] / changed["Unit_Price"]
    ).round(2)
    changed["Defect_Rate"] = (
        100 * changed["Defective_Units"] / changed["Quantity"]
    ).round(2)
    return changed


def evaluate_binary(scores_control, scores_injected, threshold):
    """0 = unchanged/unlabeled control, 1 = deliberately changed example."""
    score = np.concatenate([scores_control, scores_injected])
    y_true = np.concatenate([
        np.zeros(len(scores_control), dtype=int),
        np.ones(len(scores_injected), dtype=int),
    ])
    y_pred = (score > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "Controls": len(scores_control),
        "Injected": len(scores_injected),
        "TN_proxy": int(tn), "FP_proxy": int(fp),
        "FN_injection": int(fn), "TP_injection": int(tp),
        "Precision_benchmark": precision_score(y_true, y_pred, zero_division=0),
        "Recall_injection": recall_score(y_true, y_pred, zero_division=0),
        "F1_benchmark": f1_score(y_true, y_pred, zero_division=0),
        "ROC_AUC_benchmark": roc_auc_score(y_true, score),
        "Control_Alarm_Rate": float(fp / (fp + tn)),
        "Threshold": float(threshold),
    }


def make_charts(metrics, original_flags, sensitivity):
    CHARTS.mkdir(parents=True, exist_ok=True)

    # Chart 1: per-scenario synthetic benchmark metrics, no pooled class inflation.
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, model in zip(axes, ("Autoencoder", "Isolation Forest")):
        frame = metrics.loc[metrics["Model"] == model].set_index("Scenario").loc[list(SCENARIOS)]
        x = np.arange(len(frame))
        for offset, col, label in [(-0.26, "Precision_benchmark", "Precision"),
                                   (0, "Recall_injection", "Recall"),
                                   (0.26, "F1_benchmark", "F1")]:
            ax.bar(x + offset, frame[col], width=0.25, label=label)
        ax.set_xticks(x, [s.replace("_", "\n") for s in frame.index])
        ax.set_ylim(0, 1.05)
        ax.set_title(model)
        ax.tick_params(axis="x", labelsize=8)
        ax.set_ylabel("Score (synthetic benchmark)")
        ax.legend(fontsize=8)
    fig.suptitle("Phase 8: Controlled injection benchmark; NOT real-world fraud accuracy")
    fig.tight_layout()
    fig.savefig(CHARTS / "phase8_benchmark_metrics.png", dpi=150)
    plt.close(fig)

    # Chart 2: confusion matrices, explicitly proxy controls.
    fig, axes = plt.subplots(2, len(SCENARIOS), figsize=(15, 7))
    for row_idx, model in enumerate(("Autoencoder", "Isolation Forest")):
        for col_idx, scenario in enumerate(SCENARIOS):
            record = metrics.loc[(metrics["Model"] == model) &
                                 (metrics["Scenario"] == scenario)].iloc[0]
            matrix = np.array([[record["TN_proxy"], record["FP_proxy"]],
                               [record["FN_injection"], record["TP_injection"]]])
            ax = axes[row_idx, col_idx]
            ax.imshow(matrix, cmap="Blues", vmin=0, vmax=metrics["Controls"].max())
            for (i, j), value in np.ndenumerate(matrix):
                ax.text(j, i, str(int(value)), ha="center", va="center")
            ax.set_xticks([0, 1], ["Not flagged", "Flagged"], rotation=20, fontsize=8)
            ax.set_yticks([0, 1], ["Control*", "Injected"], fontsize=8)
            ax.set_title(f"{model}\n{scenario.replace('_', ' ')}", fontsize=9)
            ax.set_xlabel("Model decision")
    fig.suptitle("Phase 8: Confusion matrices (*controls are NOT verified normal)")
    fig.tight_layout()
    fig.savefig(CHARTS / "phase8_confusion_matrices.png", dpi=150)
    plt.close(fig)

    # Chart 3: original untouched TEST flags, descriptive agreement.
    labels = ["Both", "AE only", "IF only", "Neither"]
    counts = [
        int((original_flags["AE_Flag"].eq(1) & original_flags["IF_Flag"].eq(1)).sum()),
        int((original_flags["AE_Flag"].eq(1) & original_flags["IF_Flag"].eq(0)).sum()),
        int((original_flags["AE_Flag"].eq(0) & original_flags["IF_Flag"].eq(1)).sum()),
        int((original_flags["AE_Flag"].eq(0) & original_flags["IF_Flag"].eq(0)).sum()),
    ]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(labels, counts)
    ax.bar_label(bars)
    ax.set_ylabel("Unlabeled test orders")
    ax.set_title("Phase 8: Agreement on original test records (not accuracy)")
    fig.tight_layout()
    fig.savefig(CHARTS / "phase8_test_agreement.png", dpi=150)
    plt.close(fig)

    # Chart 4: alternative thresholds are sensitivity analysis ONLY.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for model in ("Autoencoder", "Isolation Forest"):
        frame = sensitivity.loc[sensitivity["Model"] == model]
        ax.plot(frame["Percentile"], frame["Original_Test_Flagged"],
                marker="o", label=model)
    ax.set_xticks(PERCENTILES)
    ax.set_xlabel("Previously calibrated validation percentile")
    ax.set_ylabel("Original test records flagged")
    ax.set_title("Threshold sensitivity (DO NOT select a new threshold on test)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHARTS / "phase8_threshold_sensitivity.png", dpi=150)
    plt.close(fig)


def main():
    print("PROCUREGUARD AI - PHASE 8: CONTROLLED MODEL EVALUATION")
    print("No retraining; original MySQL data and thresholds remain unchanged.")

    (processor, ae, isolation, raw_test, test_view, x_test,
     assigned, ae_threshold, if_threshold) = load_and_check()
    ae_test, if_test = model_scores(ae, isolation, x_test)
    verify_original_scores(assigned, ae_test, if_test, (ae_threshold, if_threshold))
    print("Original test data: 117 rows; saved Phase 6/7 scores verified.")

    originals = assigned[["PO_ID", "Order_Date"]].copy()
    originals["AE_Score"] = ae_test
    originals["IF_Score"] = if_test
    originals["AE_Flag"] = (ae_test > ae_threshold).astype(int)
    originals["IF_Flag"] = (if_test > if_threshold).astype(int)

    # Select the SAME existing test purchase orders for every scenario.
    # Require actual completed orders, known defects, and valid delivery dates.
    eligible = (
        test_view["Order_Status"].isin(["Delivered", "Partially Delivered"])
        & test_view["Delivery_Days"].notna()
        & test_view["Defect_Rate"].notna()
    ).to_numpy(dtype=bool)
    controls = raw_test.loc[eligible].copy().reset_index(drop=True)
    if len(controls) < 20:
        raise ValueError("Fewer than 20 complete held-out controls; benchmark not viable.")
    control_view = build_model_view(controls)
    x_control = processor.transform(control_view[MODEL_FEATURES]).astype("float32")
    control_ae, control_if = model_scores(ae, isolation, x_control)
    if not np.allclose(control_ae, ae_test[eligible], atol=1e-5, rtol=1e-5):
        raise ValueError("Counterfactual control scores differ from original test scores.")

    metrics_rows = []
    injected_rows = []
    sensitivity_rows = []

    # Reuse existing validation calibration scores (not test data) to define sensitivity cutoffs.
    saved_ae = pd.read_csv(REPORTS / "phase6_anomaly_scores.csv")
    saved_if = pd.read_csv(REPORTS / "phase7_isolation_forest_scores.csv")
    for model, saved, field, base_scores, fixed_threshold in [
        ("Autoencoder", saved_ae, "Reconstruction_MSE", ae_test, ae_threshold),
        ("Isolation Forest", saved_if, "IsolationForest_Score", if_test, if_threshold),
    ]:
        calibration = saved.loc[
            (saved["Split"] == "validation") & (saved["Calibration_Reference"] == 1), field
        ].to_numpy(float)
        if len(calibration) != 53:
            raise ValueError(f"Expected 53 calibration scores for {model}, got {len(calibration)}")
        if not np.isclose(np.percentile(calibration, 95), fixed_threshold, rtol=1e-5, atol=1e-7):
            raise ValueError(f"Saved 95th percentile threshold mismatch for {model}")
        for p in PERCENTILES:
            alt = float(np.percentile(calibration, p))
            sensitivity_rows.append({
                "Model": model, "Percentile": p, "Threshold": alt,
                "Original_Test_Flagged": int((base_scores > alt).sum()),
                "Threshold_Selection": "Sensitivity only; locked model uses 95th percentile",
            })

    for scenario in SCENARIOS:
        injected = make_counterfactuals(controls, scenario)
        model_view = build_model_view(injected)
        x_injected = processor.transform(model_view[MODEL_FEATURES]).astype("float32")
        if not np.isfinite(x_injected).all():
            raise ValueError(f"Nonfinite transformed values in {scenario}")
        changed_count = int(np.any(~np.isclose(x_control, x_injected), axis=1).sum())
        if changed_count != len(controls):
            raise ValueError(f"Only {changed_count}/{len(controls)} examples changed in {scenario}")
        ae_injected, if_injected = model_scores(ae, isolation, x_injected)
        for model, control_scores, injected_scores, threshold in [
            ("Autoencoder", control_ae, ae_injected, ae_threshold),
            ("Isolation Forest", control_if, if_injected, if_threshold),
        ]:
            metrics_rows.append({
                "Model": model, "Scenario": scenario,
                **evaluate_binary(control_scores, injected_scores, threshold),
            })
        for i, po_id in enumerate(controls["PO_ID"].tolist()):
            injected_rows.append({
                "Original_PO_ID": po_id, "Scenario": scenario,
                "Synthetic_Label": 1,
                "AE_Before": control_ae[i], "AE_After": ae_injected[i],
                "AE_After_Flag": int(ae_injected[i] > ae_threshold),
                "IF_Before": control_if[i], "IF_After": if_injected[i],
                "IF_After_Flag": int(if_injected[i] > if_threshold),
            })

    metrics = pd.DataFrame(metrics_rows)
    sensitivity = pd.DataFrame(sensitivity_rows)
    (REPORTS).mkdir(parents=True, exist_ok=True)
    metrics.to_csv(REPORTS / "phase8_synthetic_benchmark_metrics.csv", index=False)
    pd.DataFrame(injected_rows).to_csv(
        REPORTS / "phase8_injected_test_scores.csv", index=False
    )
    originals.to_csv(REPORTS / "phase8_original_test_scores.csv", index=False)
    sensitivity.to_csv(REPORTS / "phase8_threshold_sensitivity.csv", index=False)

    # An independently usable, blind review template; keep model flags OUT of it.
    review = raw_test[["PO_ID", "Supplier", "Order_Date", "Delivery_Date",
                       "Item_Category", "Order_Status", "Quantity", "Unit_Price",
                       "Negotiated_Price", "Defective_Units", "Compliance"]].copy()
    review = review.sample(frac=1, random_state=SEED).reset_index(drop=True)
    review["Independent_Reviewer_Label"] = ""  # 0/1 only after documented review
    review["Evidence_Notes"] = ""
    review["Reviewer_ID"] = ""
    review["Reviewed_On"] = ""
    review.to_csv(REPORTS / "phase8_expert_review_template.csv", index=False)

    make_charts(metrics, originals, sensitivity)
    agreement = {
        "Both": int((originals.AE_Flag.eq(1) & originals.IF_Flag.eq(1)).sum()),
        "Autoencoder only": int((originals.AE_Flag.eq(1) & originals.IF_Flag.eq(0)).sum()),
        "Isolation Forest only": int((originals.AE_Flag.eq(0) & originals.IF_Flag.eq(1)).sum()),
        "Neither": int((originals.AE_Flag.eq(0) & originals.IF_Flag.eq(0)).sum()),
    }
    lines = [
        "PROCUREGUARD AI - PHASE 8: CONTROLLED INJECTION BENCHMARK",
        "=" * 64,
        "Models: saved Phase 6 Autoencoder and Phase 7 Isolation Forest",
        "Models retrained: NO | Thresholds changed: NO | MySQL modified: NO",
        "Test-set transaction count: 117 (chronologically held out)",
        f"Eligible matched controls per scenario: {len(controls)}",
        f"Controlled injections per scenario: {len(controls)}",
        f"Total injected variants (4 scenarios): {len(controls) * 4}",
        f"Autoencoder fixed threshold: {ae_threshold:.8f}",
        f"Isolation Forest fixed threshold: {if_threshold:.8f}",
        f"Original test AE flagged: {int(originals.AE_Flag.sum())}/117",
        f"Original test IF flagged: {int(originals.IF_Flag.sum())}/117",
        f"Test agreement: {agreement}",
        "",
        "CONTROLLED BENCHMARK METRICS (NOT REAL-WORLD FRAUD METRICS)",
    ]
    for r in metrics.itertuples(index=False):
        lines.append(
            f"{r.Model:17s} {r.Scenario:23s} "
            f"Precision={r.Precision_benchmark:.3f} "
            f"Recall={r.Recall_injection:.3f} F1={r.F1_benchmark:.3f} "
            f"ROC-AUC={r.ROC_AUC_benchmark:.3f} "
            f"ControlAlarmRate={r.Control_Alarm_Rate:.3f} "
            f"TN/FP/FN/TP={r.TN_proxy}/{r.FP_proxy}/{r.FN_injection}/{r.TP_injection}"
        )
    lines += [
        "", "INTERPRETATION AND LIMITATIONS",
        "- Control labels (0) mean UNMODIFIED original test orders, not verified normal.",
        "- Positive labels (1) mean DELIBERATELY CHANGED orders, not confirmed corruption.",
        "- Therefore precision/F1/AUC/confusion/FPR are BENCHMARK/PROXY metrics only.",
        "- The 'Control_Alarm_Rate' must NOT be called a verified real-world FPR.",
        "- Per-scenario benchmarks use one unchanged control per injected transaction.",
        "- The same controls recur across scenarios; scenarios are not independent samples.",
        "- The cohort excludes orders with missing defects/dates or incomplete status.",
        "- Artificially large changes make detection easier than real-world anomalies.",
        "- Training reference used heuristics, not independently verified normal labels.",
        "- The test split is held out from model training and threshold calibration.",
        "- Threshold sensitivity is diagnostic; retain the original 95th percentile thresholds.",
        "- Source audit flags, is_anomaly and PO_ID are NOT model features.",
        "- An independent, evidence-backed audit review is needed before real accuracy claims.",
        "- Do not select a final deployment model using this benchmark alone.",
    ]
    (REPORTS / "phase8_evaluation_report.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("\n".join(lines))
    print("\nSaved six Phase 8 reports/CSVs and four PNG charts.")
    print("PHASE 8 SCRIPT COMPLETED - please verify before starting Phase 9.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("PHASE 8 FAILED:", exc)
        raise SystemExit(1) from exc
