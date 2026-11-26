"""ProcureGuard AI Phase 9: generate a LOCAL, draft auditor report.

Safe offline test:  python generate_audit_report.py --mode dry-run --limit 3
Groq-hosted Qwen:    python generate_audit_report.py --mode live --limit 1

The local report is a draft. No writing to MySQL; that is reserved for Phase 10.
"""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from genai_explanation import (
    DEFAULT_MODELS, OUTPUT_DIR, ROOT, load_transactions, make_explanation,
)


def generate_report(mode: str, limit: int, model: str, fallback: bool,
                    include_supplier: bool) -> Path:
    data = load_transactions()
    chosen = data.loc[
        (data["Is_Anomaly"] == 1) | (data["IsolationForest_Flag"] == 1)
    ].copy()
    if chosen.empty:
        raise ValueError("Neither model flagged any transactions; no anomaly report to draft.")

    # Prioritize agreement for audit queue (does not prove elevated fraud likelihood).
    chosen["Model_Flag_Count"] = (
        chosen["Is_Anomaly"].astype(int) + chosen["IsolationForest_Flag"].astype(int)
    )
    chosen = chosen.sort_values(
        ["Model_Flag_Count", "Reconstruction_MSE", "PO_ID"],
        ascending=[False, False, True],
    ).head(limit)

    both = int(((data["Is_Anomaly"] == 1) & (data["IsolationForest_Flag"] == 1)).sum())
    only_ae = int(((data["Is_Anomaly"] == 1) & (data["IsolationForest_Flag"] == 0)).sum())
    only_if = int(((data["Is_Anomaly"] == 0) & (data["IsolationForest_Flag"] == 1)).sum())
    neither = len(data) - both - only_ae - only_if

    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    heading = "OFFLINE TEMPLATE (NOT AI-GENERATED)" if mode == "dry-run" else "AI-GENERATED DRAFT"
    lines = [
        f"# ProcureGuard AI – Procurement audit review report ({heading})",
        "",
        f"**Generated:** {generated}  ",
        "**Evidence source:** Existing procurement_features.csv and Phase 6/7 saved scores  ",
        f"**Transactions selected for narrative:** {len(chosen)} of {len(data)}  ",
        "**Status:** For human review only; not a finding of corruption.",
        "",
        "## Dataset-wide summary (computed locally, not by an LLM)",
        "",
        f"- Total transactions: **{len(data)}**",
        f"- Autoencoder flagged: **{int(data['Is_Anomaly'].sum())}**",
        f"- Isolation Forest flagged: **{int(data['IsolationForest_Flag'].sum())}**",
        f"- Both flagged: **{both}**",
        f"- Autoencoder only: **{only_ae}**",
        f"- Isolation Forest only: **{only_if}**",
        f"- Neither: **{neither}**",
        "- The flags represent model disagreement/agreement, not confirmed fraud or calibrated risk probability.",
        "",
        "## Priority order review drafts",
    ]
    metadata = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "hosted_provider": "GroqCloud" if mode == "live" else None,
        "source_rows": len(data),
        "flag_counts": {"both": both, "autoencoder_only": only_ae,
                        "isolation_forest_only": only_if, "neither": neither},
        "selected_po_ids": chosen["PO_ID"].astype(str).tolist(),
        "model_identifiers": [],
        "warning": "Draft audit guidance. No corruption conclusion. No database writes.",
    }
    for _, row in chosen.iterrows():
        explanation, item_meta = make_explanation(
            row, mode=mode, model=model, fallback=fallback,
            include_supplier=include_supplier
        )
        lines.extend(["", "---", "", explanation])
        metadata["model_identifiers"].append(item_meta["model_used"])
    lines.extend([
        "", "## Recommended evidence collection (general checklist)",
        "", "- Retrieve the purchase order and approved purchasing request.",
        "- Check supplier quotation, item specification, and tender evaluation where available.",
        "- Reconcile goods-received and inspection records with quantities and defects.",
        "- Confirm expected versus actual delivery dates and relevant contract terms.",
        "- Verify compliance findings against their original assessment records.",
        "", "## Limitations and review requirement",
        "", "This dataset contains no verified corruption outcomes or validated market-price comparisons. "
        "The LLM narrative may contain mistakes; verify every claim against source documents. "
        "Do not publish or act on this draft without human review.",
    ])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    name = f"phase9_audit_report_{mode}"
    path = OUTPUT_DIR / f"{name}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUTPUT_DIR / f"{name}.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return path


def main():
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description="Generate local Phase 9 auditor draft")
    parser.add_argument("--mode", choices=["dry-run", "live"], default="dry-run")
    parser.add_argument("--limit", type=int, default=3, help="How many flagged transactions, 1-5")
    parser.add_argument("--model", default=os.getenv("GROQ_MODEL", DEFAULT_MODELS[0]))
    parser.add_argument("--no-fallback", action="store_true")
    parser.add_argument("--include-supplier", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.limit <= 5:
        parser.error("--limit must be between 1 and 5 to prevent accidental mass API calls")
    if args.mode == "live":
        print("LIVE MODE: one Groq API call per PO. Free-plan limits apply; verify plan status.")
    result = generate_report(
        mode=args.mode, limit=args.limit, model=args.model,
        fallback=not args.no_fallback, include_supplier=args.include_supplier
    )
    print("Phase 9 draft report saved:", result)
    print("Note: Markdown report requires human review; no MySQL modifications.")


if __name__ == "__main__":
    main()
