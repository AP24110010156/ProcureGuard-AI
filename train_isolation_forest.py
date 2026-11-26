"""ProcureGuard AI - Phase 7: Isolation Forest anomaly detection.

Run from your existing ProcureGuard_AI project (Python 3.12 virtualenv):
    python train_isolation_forest.py

Requires the Phase 5 preprocessing artifacts and Phase 6 Autoencoder scores.
Trains Isolation Forest only on the 280 Phase 5 candidate-normal reference
transactions. Calibrates its separate threshold only on screened validation
transactions. Neither model trains on or calibrates with the test split.

The saved flags are audit review indicators, not proven fraud or measured
false positives. No ground-truth fraud labels are used in this phase.
"""

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # PNG output works without a chart window.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest

from preprocess_model_data import build_model_view, normalize_and_validate

ROOT = Path(__file__).resolve().parent
MODEL_DATA = ROOT / "model_data"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
CHARTS = ROOT / "charts"
SOURCE = ROOT / "dataset" / "procurement_features.csv"
AE_SCORES = REPORTS / "phase6_anomaly_scores.csv"

SEED = 42
N_TREES = 300
CALIBRATION_PERCENTILE = 95.0  # Decided in advance; do NOT tune using test.
COMPLETED_STATUSES = {"Delivered", "Partially Delivered"}
SPLITS = ("train", "validation", "test")


def load_inputs():
    """Load Phase 5 matrices, verify split IDs, and identify calibration rows."""
    needed = [
        SOURCE, AE_SCORES,
        MODEL_DATA / "split_assignments.csv",
        MODELS / "preprocessing_metadata.json",
        *[MODEL_DATA / f"X_{name}.npy" for name in (*SPLITS, "reference_train")],
    ]
    missing = [p for p in needed if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Required Phase 5/6 file(s) missing:\n" +
            "\n".join(str(p) for p in missing) +
            "\nComplete Phases 5 and 6 before running Phase 7."
        )

    metadata = json.loads(
        (MODELS / "preprocessing_metadata.json").read_text(encoding="utf-8")
    )
    arrays = {
        name: np.load(MODEL_DATA / f"X_{name}.npy", allow_pickle=False)
        for name in (*SPLITS, "reference_train")
    }
    assignments = pd.read_csv(MODEL_DATA / "split_assignments.csv")
    source = normalize_and_validate(pd.read_csv(SOURCE, encoding="utf-8-sig"))
    model_view = build_model_view(source).set_index("PO_ID")

    expected = {
        "train": metadata["training_rows"],
        "validation": metadata["validation_rows"],
        "test": metadata["test_rows"],
        "reference_train": metadata["reference_candidate_rows"],
    }
    features = metadata["transformed_feature_names"]
    if len(features) != 25:
        raise ValueError(f"Expected 25 encoded features; found {len(features)}.")
    if len(source) != metadata["record_count"] or len(assignments) != len(source):
        raise ValueError("Phase 5 record counts do not match procurement_features.csv.")
    if (source["PO_ID"].duplicated().any() or
            assignments["PO_ID"].duplicated().any() or
            set(source["PO_ID"]) != set(assignments["PO_ID"])):
        raise ValueError("Purchase-order IDs are missing or repeated in Phase 5 files.")
    if set(assignments["Split"]) != set(SPLITS):
        raise ValueError("Unexpected split names in split_assignments.csv.")

    assigned = {}
    for name in (*SPLITS, "reference_train"):
        matrix = arrays[name]
        if matrix.shape != (expected[name], len(features)):
            raise ValueError(f"Wrong X_{name} shape: {matrix.shape}.")
        if not np.isfinite(matrix).all():
            raise ValueError(f"NaN or infinity remains in X_{name}.")

    for name in SPLITS:
        frame = assignments.loc[assignments["Split"] == name].reset_index(drop=True)
        if len(frame) != expected[name]:
            raise ValueError(f"Unexpected number of {name} assignments.")
        assigned[name] = frame
        # Validate date/ID alignment; the row order must match the saved matrices.
        expected_dates = (
            model_view.loc[frame["PO_ID"], "Order_Date"]
            .dt.strftime("%Y-%m-%d").tolist()
        )
        if expected_dates != frame["Order_Date"].astype(str).tolist():
            raise ValueError(f"PO_ID/date mismatch in the {name} assignments.")

    ref_mask = assigned["train"]["Reference_Candidate"].astype(bool).to_numpy()
    if not np.array_equal(arrays["train"][ref_mask], arrays["reference_train"]):
        raise ValueError("Reference matrix does not match X_train reference rows.")

    validation_rows = model_view.loc[assigned["validation"]["PO_ID"]]
    calibration_mask = (
        validation_rows["Compliance"].eq("Yes")
        & validation_rows["Order_Status"].isin(COMPLETED_STATUSES)
        & validation_rows["Needs_Data_Review"].eq(0)
        & validation_rows["Delivery_Days"].notna()
        & validation_rows["Defect_Rate"].notna()
    ).to_numpy(dtype=bool)
    if calibration_mask.sum() < 20:
        raise ValueError("Fewer than 20 validation reference candidates for threshold calibration.")

    return arrays, assigned, metadata, calibration_mask


def load_and_validate_autoencoder_scores(assignments):
    """Read saved Phase 6 flags; NEVER refit or rescore the Autoencoder."""
    ae = pd.read_csv(AE_SCORES)
    required = {"PO_ID", "Order_Date", "Split", "Reconstruction_MSE", "Is_Anomaly"}
    if not required.issubset(ae.columns):
        raise ValueError(f"Phase 6 score CSV missing fields: {sorted(required - set(ae.columns))}")
    if ae["PO_ID"].duplicated().any() or ae["PO_ID"].isna().any():
        raise ValueError("Duplicate/empty PO IDs found in Phase 6 scores.")
    if not ae["Is_Anomaly"].isin([0, 1]).all():
        raise ValueError("Phase 6 Is_Anomaly must contain only 0 or 1.")
    if not np.isfinite(pd.to_numeric(ae["Reconstruction_MSE"], errors="coerce")).all():
        raise ValueError("Invalid Autoencoder reconstruction errors.")
    original = pd.concat([assignments[name] for name in SPLITS], ignore_index=True)
    check = original[["PO_ID", "Order_Date", "Split"]].merge(
        ae[["PO_ID", "Order_Date", "Split"]],
        on="PO_ID", how="outer", validate="one_to_one", indicator=True,
        suffixes=("_assign", "_ae"),
    )
    if (not check["_merge"].eq("both").all()
            or not check["Split_assign"].eq(check["Split_ae"]).all()
            or not check["Order_Date_assign"].astype(str).eq(
                check["Order_Date_ae"].astype(str)
            ).all()):
        raise ValueError(
            "Phase 6 scores do not match Phase 5 PO_ID/split/date assignments. "
            "Do not compare until they are aligned."
        )
    return ae


def isolation_anomaly_score(model, x):
    """Higher means more unusual; sklearn score_samples has reverse direction."""
    scores = -model.score_samples(x)
    if not np.isfinite(scores).all():
        raise ValueError("Isolation Forest returned nonfinite anomaly scores.")
    return scores


def make_plots(calibration_scores, test_scores, threshold, sensitivity, agreement):
    CHARTS.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 4.5))
    plt.hist(calibration_scores, bins=15, alpha=0.7, label="Validation reference")
    plt.hist(test_scores, bins=20, alpha=0.5, label="All test transactions")
    plt.axvline(threshold, linestyle="--", color="red", label="Validation threshold")
    plt.xlabel("Isolation Forest anomaly score (higher = more unusual)")
    plt.ylabel("Number of transactions")
    plt.title("Phase 7: Isolation Forest scores")
    plt.legend()
    plt.tight_layout()
    plt.savefig(CHARTS / "phase7_isolation_scores.png", dpi=150)
    plt.close()

    columns = ["Both", "Autoencoder only", "Isolation Forest only", "Neither"]
    counts = (
        agreement.groupby(["Split", "Agreement_Type"]).size()
        .unstack(fill_value=0)
        .reindex(index=list(SPLITS), columns=columns, fill_value=0)
    )
    ax = counts.plot(kind="bar", stacked=True, figsize=(9, 5))
    ax.set_title("Phase 7: Model agreement (descriptive, not accuracy)")
    ax.set_xlabel("Dataset split")
    ax.set_ylabel("Number of transactions")
    ax.legend(title="Agreement")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(CHARTS / "phase7_model_agreement.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 4.5))
    plt.plot(sensitivity["Percentile"], sensitivity["All_Validation_Flagged"], marker="o")
    plt.xticks(sensitivity["Percentile"].tolist())
    plt.xlabel("Screened validation reference percentile")
    plt.ylabel("Total validation transactions flagged")
    plt.title("Phase 7: Threshold sensitivity (validation only)")
    plt.tight_layout()
    plt.savefig(CHARTS / "phase7_threshold_sensitivity.png", dpi=150)
    plt.close()


def main():
    print("PROCUREGUARD AI - PHASE 7 ISOLATION FOREST")
    print("Using saved Phase 5 arrays; no changes to MySQL or raw CSV.")
    arrays, assignments, metadata, calibration_mask = load_inputs()
    ae = load_and_validate_autoencoder_scores(assignments)

    # Fit only on the same screened TRAINING reference as the Autoencoder.
    # The test set and validation set are NEVER passed to fit().
    x_reference = arrays["reference_train"]
    model = IsolationForest(
        n_estimators=N_TREES,
        max_samples="auto",  # min(256, n_reference)
        contamination="auto",  # We use our own validation threshold below.
        max_features=1.0,
        random_state=SEED,
        n_jobs=-1,
    )
    model.fit(x_reference)

    # Higher score indicates greater atypicality.
    scores = {split: isolation_anomaly_score(model, arrays[split]) for split in SPLITS}
    calibration_scores = scores["validation"][calibration_mask]
    threshold = float(np.percentile(calibration_scores, CALIBRATION_PERCENTILE))
    if not np.isfinite(threshold):
        raise ValueError("Could not calculate a finite validation threshold.")

    print(f"Reference training rows: {len(x_reference)}")
    print(f"Validation reference rows for threshold: {int(calibration_mask.sum())}")
    print(f"Feature columns: {arrays['train'].shape[1]}")
    print(f"Isolation Forest trees: {N_TREES}")
    print(f"Threshold (95th percentile of validation reference scores): {threshold:.8f}")

    outputs = []
    for split in SPLITS:
        frame = assignments[split][["PO_ID", "Order_Date", "Split"]].copy()
        frame["IsolationForest_Score"] = scores[split]
        frame["IsolationForest_Flag"] = (scores[split] > threshold).astype(int)
        frame["IsolationForest_Threshold"] = threshold
        frame["Calibration_Reference"] = 0
        if split == "validation":
            frame["Calibration_Reference"] = calibration_mask.astype(int)
        outputs.append(frame)
    scored = pd.concat(outputs, ignore_index=True)
    if len(scored) != metadata["record_count"]:
        raise ValueError("Incorrect number of Isolation Forest score rows.")

    # Align by PO_ID and Split; never by row number from two separate CSV files.
    agreement = scored.merge(
        ae[["PO_ID", "Split", "Reconstruction_MSE", "Is_Anomaly"]],
        on=["PO_ID", "Split"], how="left", validate="one_to_one"
    ).rename(columns={
        "Reconstruction_MSE": "Autoencoder_MSE",
        "Is_Anomaly": "Autoencoder_Flag",
    })
    if agreement["Autoencoder_Flag"].isna().any():
        raise ValueError("Some Phase 6 Autoencoder flags did not join to Phase 7 transactions.")
    both = agreement["IsolationForest_Flag"].eq(1) & agreement["Autoencoder_Flag"].eq(1)
    ae_only = agreement["IsolationForest_Flag"].eq(0) & agreement["Autoencoder_Flag"].eq(1)
    if_only = agreement["IsolationForest_Flag"].eq(1) & agreement["Autoencoder_Flag"].eq(0)
    agreement["Agreement_Type"] = np.select(
        [both, ae_only, if_only],
        ["Both", "Autoencoder only", "Isolation Forest only"],
        default="Neither",
    )

    sensitivity = pd.DataFrame([
        {
            "Percentile": float(p),
            "Threshold": float(np.percentile(calibration_scores, p)),
            "Validation_Reference_Flagged": int((
                calibration_scores > np.percentile(calibration_scores, p)
            ).sum()),
            "All_Validation_Flagged": int((
                scores["validation"] > np.percentile(calibration_scores, p)
            ).sum()),
        }
        for p in (90.0, 95.0, 97.5, 99.0)
    ])

    # Save the model and verify that a reload reproduces reference scores.
    MODELS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = MODELS / "isolation_forest.joblib"
    joblib.dump(model, path)
    reloaded = joblib.load(path)  # Load only our own trusted file.
    if not np.allclose(
        isolation_anomaly_score(reloaded, arrays["validation"]), scores["validation"],
        rtol=1e-12, atol=1e-12
    ):
        raise RuntimeError("Saved and reloaded Isolation Forest scores differ.")

    threshold_record = {
        "model_filename": path.name,
        "training_rows": int(len(x_reference)),
        "validation_reference_rows": int(calibration_mask.sum()),
        "feature_count": int(arrays["train"].shape[1]),
        "transformed_feature_names": metadata["transformed_feature_names"],
        "n_estimators": N_TREES,
        "seed": SEED,
        "scikit_learn_version": sklearn.__version__,
        "score_definition": "-model.score_samples(X)",
        "higher_score_more_unusual": True,
        "calibration_percentile": CALIBRATION_PERCENTILE,
        "threshold": threshold,
        "flag_rule": "IsolationForest_Score > threshold",
        "calibration_source": "Screened validation transactions, never test",
        "contamination_parameter": "auto; native predict() threshold NOT used",
        "reference_is_ground_truth_normal": False,
        "warning": "Model flags indicate patterns for review, not proven fraud or precision/recall.",
    }
    (MODELS / "isolation_forest_threshold.json").write_text(
        json.dumps(threshold_record, indent=2), encoding="utf-8"
    )
    scored.to_csv(REPORTS / "phase7_isolation_forest_scores.csv", index=False)
    agreement.to_csv(REPORTS / "phase7_model_agreement.csv", index=False)
    sensitivity.to_csv(REPORTS / "phase7_threshold_analysis.csv", index=False)
    make_plots(calibration_scores, scores["test"], threshold, sensitivity, agreement)

    summary = [
        "PROCUREGUARD AI - PHASE 7 ISOLATION FOREST REPORT",
        "=" * 60,
        f"Scikit-learn version: {sklearn.__version__}",
        f"Reference train rows: {len(x_reference)}",
        f"Screened validation reference rows: {calibration_mask.sum()}",
        f"Feature count: {arrays['train'].shape[1]}",
        f"Number of trees: {N_TREES}",
        f"Selected score threshold: {threshold:.8f}",
        f"Calibration: {CALIBRATION_PERCENTILE:g}th percentile of screened validation reference scores",
    ]
    for split in SPLITS:
        x = agreement.loc[agreement["Split"] == split]
        summary.append(
            f"{split.title()}: Isolation Forest {x['IsolationForest_Flag'].sum()} / {len(x)} "
            f"flagged; Autoencoder {x['Autoencoder_Flag'].sum()} / {len(x)}; "
            f"Both {x['Agreement_Type'].eq('Both').sum()}"
        )
    summary.extend([
        f"All transactions scored: {len(agreement)}",
        f"Flagged by both models: {agreement['Agreement_Type'].eq('Both').sum()}",
        f"Autoencoder only: {agreement['Agreement_Type'].eq('Autoencoder only').sum()}",
        f"Isolation Forest only: {agreement['Agreement_Type'].eq('Isolation Forest only').sum()}",
        f"Flagged by neither: {agreement['Agreement_Type'].eq('Neither').sum()}",
        "",
        "METHOD NOTES:",
        "- Isolation Forest fits on the same 280 candidate-normal TRAIN rows as the Autoencoder.",
        "- Threshold uses screened validation records; test scores do not influence it.",
        "- Scikit-learn score_samples is NEGATED so larger scores indicate more unusual orders.",
        "- Native IsolationForest.predict() is not used; it has a DIFFERENT threshold.",
        "- Counts and agreement are descriptive, NOT precision, recall or fraud prevalence.",
        "- Candidate-normal screening uses heuristics, not independently verified labels.",
        "- Models may disproportionately flag orders excluded by that screening policy.",
        "- Raw CSV, saved Phase 5 matrices, Phase 6 files and MySQL remain unchanged.",
        "- Formal evaluation and model choice are reserved for Phase 8.",
    ])
    (REPORTS / "phase7_isolation_forest_report.txt").write_text(
        "\n".join(summary) + "\n", encoding="utf-8"
    )
    print("\n" + "\n".join(summary))
    print("\nSaved models/isolation_forest.joblib and isolation_forest_threshold.json")
    print("Saved 3 CSV reports, 1 text report and 3 PNG charts.")
    print("PHASE 7 COMPLETED - verify outputs before Phase 8.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("PHASE 7 FAILED:", exc)
        raise SystemExit(1) from exc
