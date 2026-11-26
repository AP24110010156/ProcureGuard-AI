"""On-demand AI explanations and audit drafts for newly uploaded CSV rows.

The saved Phase 9 Groq code is reused. Uploaded rows are NEVER joined to the
old 777-order dataset or written to MySQL. The application is responsible for
keeping returned documents only in Streamlit session state.

Groq is contacted ONLY when explain_uploaded_order() is called from a user click.
No supplier names, PO IDs, or raw dates are sent in prompt facts by default.
"""
from __future__ import annotations

from datetime import datetime, timezone
import os
from typing import Mapping, Sequence

import pandas as pd
from dotenv import load_dotenv


class UploadAIError(ValueError):
    """Validation error suitable for showing in the Streamlit interface."""


def select_priority_orders(scored: pd.DataFrame, limit: int = 3) -> list[str]:
    """Suggest flagged orders for review; rank is NOT a fraud probability."""
    if not 1 <= limit <= 3:
        raise UploadAIError("Select 1 to 3 orders for the audit report.")
    flagged = scored.loc[scored["ae_flag"].eq(1) | scored["if_flag"].eq(1)].copy()
    if flagged.empty:
        return []
    flagged["flag_count"] = flagged["ae_flag"].astype(int) + flagged["if_flag"].astype(int)
    flagged = flagged.sort_values(
        ["flag_count", "ae_score", "PO_ID"], ascending=[False, False, True]
    )
    return flagged["PO_ID"].astype(str).head(limit).tolist()


def _one_uploaded_row(scored: pd.DataFrame, po_id: str) -> pd.Series:
    if not isinstance(po_id, str) or not po_id:
        raise UploadAIError("Choose a purchase order from the uploaded CSV.")
    found = scored.loc[scored["PO_ID"].astype(str) == po_id]
    if len(found) != 1:
        raise UploadAIError("The selected purchase order was not found uniquely in this upload.")
    return found.iloc[0].copy()


def adapt_upload_row(scored: pd.DataFrame, po_id: str) -> pd.Series:
    """Translate new-upload score field names into the existing Phase 9 interface."""
    row = _one_uploaded_row(scored, po_id)
    for col in ("Item_Category", "Order_Status", "Compliance"):
        value = row[col]
        if pd.notna(value) and (len(str(value)) > 150 or any(c in str(value) for c in "\n\r\x00")):
            raise UploadAIError(f"The {col} field is too long or contains multiline text.")
    row["Reconstruction_MSE"] = row["ae_score"]
    row["AE_Threshold"] = row["ae_threshold"]
    row["Is_Anomaly"] = int(row["ae_flag"])
    row["IsolationForest_Score"] = row["if_score"]
    row["IF_Threshold"] = row["if_threshold"]
    row["IsolationForest_Flag"] = int(row["if_flag"])
    return row


def explain_uploaded_order(scored: pd.DataFrame, po_id: str) -> str:
    """One actual Groq request, for this uploaded order only.

    Invoked only after an explicit user click. Returns a draft Markdown string;
    NEVER writes old CSV files, MySQL, or reports/phase9.
    """
    row = adapt_upload_row(scored, po_id)
    from genai_explanation import DEFAULT_MODELS, make_explanation

    load_dotenv()
    model = os.getenv("GROQ_MODEL", DEFAULT_MODELS[0])
    draft, _meta = make_explanation(
        row, mode="live", model=model, fallback=False, include_supplier=False,
    )
    # The source is the current upload, NOT the original Phase 3 saved CSV.
    return draft.replace(
        "### Verified transaction evidence (from local CSVs)",
        "### Transaction evidence from uploaded CSV",
    )


def build_uploaded_audit_report(
    scored: pd.DataFrame,
    selected_po_ids: Sequence[str],
    explanations: Mapping[str, str],
) -> str:
    """Compile already-generated narratives into a report; NO API request.

    The UI generates missing narratives first, with one explicit Groq call per
    selected order. A reused narrative does not consume another call.
    """
    selected = list(selected_po_ids)
    if not 1 <= len(selected) <= 3 or len(selected) != len(set(selected)):
        raise UploadAIError("Choose 1 to 3 distinct purchase orders for the audit report.")
    flagged = set(scored.loc[
        scored["ae_flag"].eq(1) | scored["if_flag"].eq(1), "PO_ID"
    ].astype(str))
    for po_id in selected:
        if po_id not in flagged:
            raise UploadAIError("Audit report selections must be flagged orders from this CSV.")
        if po_id not in explanations or not explanations[po_id].strip():
            raise UploadAIError("Generate an explanation for every selected order first.")

    ae = scored["ae_flag"].astype(int)
    iso = scored["if_flag"].astype(int)
    both = int((ae.eq(1) & iso.eq(1)).sum())
    ae_only = int((ae.eq(1) & iso.eq(0)).sum())
    iso_only = int((ae.eq(0) & iso.eq(1)).sum())
    neither = len(scored) - both - ae_only - iso_only
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    content = [
        "# Procurement audit review report — AI-generated draft",
        "",
        f"**Generated:** {date_str}  ",
        "**Data source:** New CSV uploaded to the dashboard  ",
        f"**Orders analyzed:** {len(scored)}  ",
        f"**Orders selected for explanations:** {len(selected)}  ",
        "**Status:** For human review; not a finding of misconduct.",
        "",
        "## Uploaded dataset summary",
        "",
        f"- Total orders: **{len(scored)}**",
        f"- Autoencoder flagged: **{int(ae.sum())}**",
        f"- Isolation Forest flagged: **{int(iso.sum())}**",
        f"- Both models flagged: **{both}**",
        f"- Autoencoder only: **{ae_only}**",
        f"- Isolation Forest only: **{iso_only}**",
        f"- Neither flagged: **{neither}**",
        f"- Data-quality review indicators: **{int(scored['Needs_Data_Review'].sum())}**",
        "",
        "Model flags are statistical review indicators, not evidence of fraud.",
        "",
        "## Purchase order review drafts",
    ]
    for po_id in selected:
        content.extend(["", "---", "", explanations[po_id]])
    content.extend([
        "", "## Suggested evidence to collect", "",
        "- Original purchase orders and approved purchasing requests",
        "- Supplier quotations, tender records and item specifications where available",
        "- Goods received, inspection logs, defect returns and credit notes",
        "- Contractual delivery terms and actual delivery evidence",
        "- Compliance assessment records and approval evidence",
        "", "## Limitations", "",
        "The uploaded data has no independently verified fraud labels. "
        "Ordered values are not confirmed payments. Recorded delivery days "
        "are not proven delays. This draft may contain mistakes. "
        "An auditor must verify all statements against source documents.",
        "",
    ])
    return "\n".join(content)
