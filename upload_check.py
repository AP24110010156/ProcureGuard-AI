"""Verify uploaded-CSV inference using saved models, without MySQL or API calls.

Run in your local project root: python upload_check.py
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from upload_inference import ROOT, score_uploaded_csv

DATA_CANDIDATES = [
    ROOT / "dataset" / "Procurement KPI Analysis Dataset.csv",
    ROOT / "Procurement KPI Analysis Dataset.csv",
]


def compare_saved_flags(result: pd.DataFrame) -> None:
    scores = [
        (ROOT / "reports" / "phase6_anomaly_scores.csv", "Is_Anomaly", "ae_flag"),
        (ROOT / "reports" / "phase7_isolation_forest_scores.csv", "IsolationForest_Flag", "if_flag"),
    ]
    for path, source_col, current_col in scores:
        if not path.is_file():
            print(f"Saved comparison absent (skipped): {path.name}")
            continue
        reference = pd.read_csv(path, usecols=["PO_ID", source_col])
        matched = result[["PO_ID", current_col]].merge(
            reference, on="PO_ID", validate="one_to_one", how="outer", indicator=True
        )
        if len(matched) != len(result) or not matched["_merge"].eq("both").all():
            raise RuntimeError(f"PO_IDs do not match the stored {path.name}; review source file.")
        diff_count = int((matched[current_col].astype(int) != matched[source_col].astype(int)).sum())
        print(f"Flag mismatches vs {path.name}: {diff_count}")
        if diff_count:
            raise RuntimeError(
                "Uploaded-data prediction differs from stored model results. "
                "Check models/ files and preprocessor before using new uploads."
            )


def main():
    print("PROCUREGUARD - CSV UPLOAD MODEL CHECK")
    data_path = next((path for path in DATA_CANDIDATES if path.is_file()), None)
    if data_path is None:
        raise FileNotFoundError(
            "Original procurement CSV not found. Copy 'Procurement KPI Analysis Dataset.csv' "
            "into the dataset/ folder; this check uses the original Phase 1 CSV."
        )
    scored, quality, unseen = score_uploaded_csv(data_path.read_bytes())
    ae = int(scored["ae_flag"].sum())
    forest = int(scored["if_flag"].sum())
    both = int((scored["ae_flag"].eq(1) & scored["if_flag"].eq(1)).sum())
    print(f"Orders analyzed: {len(scored)}")
    print(f"Autoencoder flagged: {ae}")
    print(f"Isolation Forest flagged: {forest}")
    print(f"Both flagged: {both}")
    print(f"Data-quality review rows: {quality['Total rows needing manual review']}")
    if unseen:
        print(f"Unseen training categories: {unseen}")
    compare_saved_flags(scored)
    if len(scored) == 777:
        expected = (228, 21, 13)
        if (ae, forest, both) != expected:
            raise RuntimeError(
                f"Expected original model counts {expected}, got {(ae, forest, both)}. "
                "Check that your models/preprocessor files are the Phase 5-7 originals."
            )
    print("UPLOAD INFERENCE CHECK PASSED")
    print("MySQL, stored records and external AI services were not accessed.")


if __name__ == "__main__":
    main()
