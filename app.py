"""ProcureGuard AI - upload-first dashboard with session-only Recents.

Run from the existing ProcureGuard_Ai project root:
    python -m streamlit run app.py --server.address 127.0.0.1

Uses existing phase11_db.py unchanged. Saved MySQL data is read-only and optional.
No retraining or record modifications. An external AI call occurs only when the
user explicitly clicks Generate AI explanation or Generate audit report.
"""
from __future__ import annotations

import re
import hashlib

import pandas as pd
import plotly.express as px
import streamlit as st
from mysql.connector import Error

from phase11_db import get_password_from_environment, read_document, read_overview
from report_pdf import markdown_to_pdf

st.set_page_config(
    page_title="ProcureGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

MAX_RECENT_FILES = 5  # Bounded session history; no disk or MySQL writes.


AGREEMENT_ORDER = ["Both", "Autoencoder only", "Isolation Forest only", "Neither"]
AGREEMENT_COLORS = {
    "Both": "#b91c1c",
    "Autoencoder only": "#d97706",
    "Isolation Forest only": "#0369a1",
    "Neither": "#64748b",
}


def clean_saved_report(markdown_text: str) -> str:
    """Present saved AI documents without provider/model IDs or cluttered brackets.

    DISPLAY-ONLY: does not change MySQL rows, existing Markdown files, or
    the content hashes used to identify immutable Phase 10 reports.

    Important parenthetical qualifications are kept as plain text rather than
    deleted (e.g. "ordered value (not actual payment)" still warns the reader).
    """
    if not isinstance(markdown_text, str):
        return ""

    cleaned = []
    for line in markdown_text.replace("\r\n", "\n").split("\n"):
        # Hide implementation metadata, but do not hide the Autoencoder and
        # Isolation Forest evidence or the review-status warning.
        if re.match(
            r"^\s*(?:[-*]\s+)?(?:\*\*)?"
            r"(?:Model|Model name|Mode|Provider|Hosted provider)\s*:\s*(?:\*\*)?",
            line,
            flags=re.IGNORECASE,
        ):
            continue

        # A few verbose headings are cleaner without their parenthetical notes.
        if re.match(r"^\s*#{1,6}\s", line):
            line = re.sub(
                r"\s*\((?:from local CSVs|unverified narrative|"
                r"AI-GENERATED DRAFT|computed locally, not by an LLM)\)",
                "", line, flags=re.IGNORECASE,
            )

        # Remove any mentions of the generative model family or its exact ID.
        # This is purely cosmetic; detection-model names and scores stay visible.
        line = re.sub(
            r"(?i)\bqwen(?:/[A-Za-z0-9_.-]+|[-_.][A-Za-z0-9_.-]+)?\b",
            "AI assistant", line,
        )

        line = re.sub(r"(?i)\bAI assistant model\b", "AI assistant", line)

        # Use words instead of (%) in field labels.
        line = re.sub(r"\s*\(\s*%\s*\)", " percentage", line)

        # Replace parentheses with unbracketed qualifications, preserving
        # factual caveats such as 'not actual payment' and 'not proven delay'.
        line = re.sub(
            r"\s*\(([^()\n]*)\)",
            lambda m: " — " + m.group(1).strip() if m.group(1).strip() else "",
            line,
        )
        cleaned.append(line.rstrip())

    # Avoid huge gaps left by removed metadata lines.
    result = "\n".join(cleaned)
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result.strip()


def format_number(value, digits=0):
    if pd.isna(value):
        return "Not recorded"
    return f"{float(value):,.{digits}f}"


def filtered_orders(orders):
    """Sidebar filters apply to the active uploaded dataset or saved-data view."""
    st.sidebar.header("Filter orders")
    search = st.sidebar.text_input(
        "Search PO ID or supplier", placeholder="e.g. NEW-PO-0001",
        key="active_filter_search",
    )
    alert = st.sidebar.selectbox(
        "Anomaly status",
        ["All orders", "Flagged for review", "Flagged by both models",
         "Autoencoder only", "Isolation Forest only", "Not flagged"],
        key="active_filter_alert",
    )
    suppliers = st.sidebar.multiselect(
        "Suppliers", sorted(orders["Supplier"].dropna().astype(str).unique().tolist()),
        key="active_filter_suppliers",
    )
    categories = st.sidebar.multiselect(
        "Categories", sorted(orders["Item_Category"].dropna().astype(str).unique().tolist()),
        key="active_filter_categories",
    )
    statuses = st.sidebar.multiselect(
        "Order status", sorted(orders["Order_Status"].dropna().astype(str).unique().tolist()),
        key="active_filter_statuses",
    )

    data = orders.copy()
    if search and search.strip():
        term = search.strip()
        mask_po = data["PO_ID"].astype(str).str.contains(term, case=False, regex=False, na=False)
        mask_supplier = data["Supplier"].astype(str).str.contains(term, case=False, regex=False, na=False)
        data = data.loc[mask_po | mask_supplier]
    for col, selections in (("Supplier", suppliers), ("Item_Category", categories),
                            ("Order_Status", statuses)):
        if selections:
            data = data.loc[data[col].isin(selections)]

    ae = data["ae_flag"].eq(1)
    isolation = data["if_flag"].eq(1)
    if alert == "Flagged for review":
        data = data.loc[ae | isolation]
    elif alert == "Flagged by both models":
        data = data.loc[ae & isolation]
    elif alert == "Autoencoder only":
        data = data.loc[ae & ~isolation]
    elif alert == "Isolation Forest only":
        data = data.loc[~ae & isolation]
    elif alert == "Not flagged":
        data = data.loc[~ae & ~isolation]

    return data


def reset_active_filters():
    """Clear filters when switching datasets, to prevent stale supplier selections."""
    for key in (
        "active_filter_search", "active_filter_alert", "active_filter_suppliers",
        "active_filter_categories", "active_filter_statuses",
    ):
        st.session_state.pop(key, None)


def reset_upload_results():
    """Clear transient upload widgets/results, but never touch saved MySQL data."""
    for key in (
        "upload_result", "upload_digest", "upload_explanations", "upload_audit_report",
        "upload_report_po_ids", "upload_explanation_po", "uploaded_report_selection",
        "upload_attempt_digest", "upload_error",
    ):
        st.session_state.pop(key, None)


def clear_document_widgets():
    """Avoid retaining a PO selector from a different CSV."""
    for key in ("upload_explanation_po", "uploaded_report_selection", "upload_gen_explanation", "upload_gen_report"):
        st.session_state.pop(key, None)


def get_recent_uploads():
    return st.session_state.setdefault("recent_uploads", [])


def find_recent(digest):
    return next((entry for entry in get_recent_uploads() if entry["digest"] == digest), None)


def get_active_recent():
    return find_recent(st.session_state.get("active_upload_digest"))


def open_recent(digest):
    """Reopen an already-scored CSV without rerunning models or Groq."""
    recent = get_recent_uploads()
    item = find_recent(digest)
    if item is None:
        return
    st.session_state["recent_uploads"] = [item] + [e for e in recent if e["digest"] != digest]
    st.session_state["active_upload_digest"] = digest
    st.session_state["dashboard_source"] = "Uploaded CSV"
    st.session_state.pop("upload_error", None)
    reset_active_filters()
    clear_document_widgets()


def view_saved_database():
    """Original MySQL view is an optional separate source, never uploaded data."""
    st.session_state["dashboard_source"] = "Saved database"
    reset_active_filters()


def clear_recents():
    """Start a fresh upload session, including resetting the file uploader."""
    st.session_state["recent_uploads"] = []
    st.session_state["active_upload_digest"] = None
    st.session_state["last_widget_upload_digest"] = None
    st.session_state["dashboard_source"] = "Uploaded CSV"
    st.session_state["upload_widget_generation"] = st.session_state.get("upload_widget_generation", 0) + 1
    reset_active_filters()
    reset_upload_results()


def remember_upload(name, contents, digest, result):
    """Keep at most five successful analyses in this Streamlit session's RAM."""
    recent = get_recent_uploads()
    previous = find_recent(digest)
    if previous is None:
        previous = {
            "digest": digest, "name": name, "contents": contents,
            "result": result,
            "documents": {"explanations": {}, "audit_report": None, "report_po_ids": []},
        }
    st.session_state["recent_uploads"] = ([previous] + [
        entry for entry in recent if entry["digest"] != digest
    ])[:MAX_RECENT_FILES]
    open_recent(digest)


def show_recents_sidebar():
    """Recent CSV history replaces the old Data source selector."""
    st.sidebar.header("Recents")
    st.sidebar.caption("CSV files analyzed in this session")
    recent = get_recent_uploads()
    if not recent:
        st.sidebar.caption("No recent CSV analyses yet.")
    for entry in recent:
        rows = len(entry["result"][0])
        label = f"📄 {entry['name']}  ·  {rows} orders"
        st.sidebar.button(
            label, key=f"recent_open_{entry['digest'][:20]}",
            on_click=open_recent, args=(entry["digest"],), use_container_width=True,
            type="primary" if (st.session_state.get("dashboard_source") == "Uploaded CSV"
                               and st.session_state.get("active_upload_digest") == entry["digest"]) else "secondary",
        )
    if recent:
        st.sidebar.divider()
        st.sidebar.button("Clear recents", key="clear_recent_uploads",
                          on_click=clear_recents, use_container_width=True)


def show_overview(orders):
    if orders.empty:
        st.info("No purchase orders match the current filters.")
        return

    left, right = st.columns(2)
    with left:
        st.subheader("Anomaly detection results")
        counts = (
            orders["agreement_type"].value_counts()
            .reindex(AGREEMENT_ORDER, fill_value=0)
            .rename_axis("Detection group")
            .reset_index(name="Orders")
        )
        fig = px.bar(
            counts,
            x="Detection group", y="Orders", color="Detection group",
            text="Orders", category_orders={"Detection group": AGREEMENT_ORDER},
            color_discrete_map=AGREEMENT_COLORS,
        )
        fig.update_layout(showlegend=False, height=360, margin=dict(l=0, r=0, t=10, b=10))
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, width="stretch")

    with right:
        st.subheader("Orders by category")
        by_category = (
            orders["Item_Category"].fillna("Not recorded")
            .value_counts().rename_axis("Category")
            .reset_index(name="Orders")
        )
        fig = px.bar(
            by_category.sort_values("Orders"), x="Orders", y="Category",
            orientation="h", text="Orders",
        )
        fig.update_layout(height=360, margin=dict(l=0, r=0, t=10, b=10))
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, width="stretch")


def get_saved_explanation(password, explanations, po_id):
    matching = [item for item in explanations if str(item["po_id"]) == po_id]
    if not matching:
        return None
    return read_document(password, "explanation", matching[0]["explanation_sha256"])


def show_orders(orders, explanations=None, password=None, *, uploaded=False):
    st.subheader("Purchase orders")
    if orders.empty:
        st.info("No orders match your filters.")
        return

    fields = {
        "PO_ID": "Purchase order",
        "Supplier": "Supplier",
        "Item_Category": "Category",
        "Order_Status": "Status",
        "Total_Amount": "Ordered value",
        "agreement_type": "Model result",
    }
    st.dataframe(
        orders[list(fields)].rename(columns=fields),
        hide_index=True, width="stretch", height=320,
    )
    st.download_button(
        "Download filtered orders (.csv)",
        orders.to_csv(index=False).encode("utf-8-sig"),
        file_name="procureguard_orders.csv", mime="text/csv",
    )

    st.subheader("Inspect a purchase order")
    ids = orders["PO_ID"].astype(str).tolist()
    default_index = ids.index("PO-00002") if "PO-00002" in ids else 0
    selected = st.selectbox("Purchase order ID", ids, index=default_index)
    row = orders.loc[orders["PO_ID"].astype(str) == selected].iloc[0]

    c1, c2, c3 = st.columns(3)
    with c1:
        st.write(f"**Supplier:** {row['Supplier']}")
        st.write(f"**Category:** {row['Item_Category']}")
        st.write(f"**Order status:** {row['Order_Status']}")
        st.write(f"**Recorded compliance:** {row['Compliance']}")
    with c2:
        st.write(f"**Quantity:** {format_number(row['Quantity'])}")
        st.write(f"**Ordered value:** {format_number(row['Total_Amount'], 2)}")
        st.write(f"**Defect rate:** {format_number(row['Defect_Rate'], 2)}%" if pd.notna(row["Defect_Rate"]) else "**Defect rate:** Not recorded")
        st.write(f"**Recorded delivery days:** {format_number(row['Delivery_Days'])}")
    with c3:
        st.write(f"**Model result:** {row['agreement_type']}")
        st.write(f"**Autoencoder flagged:** {'Yes' if row['ae_flag'] == 1 else 'No'}")
        st.write(f"**Isolation Forest flagged:** {'Yes' if row['if_flag'] == 1 else 'No'}")
        st.write(f"**Data quality review:** {'Yes' if row['Needs_Data_Review'] == 1 else 'No'}")

    with st.expander("View model scores and thresholds"):
        st.write(f"Autoencoder: {format_number(row['ae_score'], 5)} — threshold {format_number(row['ae_threshold'], 5)}")
        st.write(f"Isolation Forest: {format_number(row['if_score'], 5)} — threshold {format_number(row['if_threshold'], 5)}")
        st.caption("These model scores are not probabilities and should not be compared directly.")

    if uploaded:
        draft = get_active_recent()["documents"]["explanations"].get(selected)
        if draft:
            with st.expander("View AI explanation for this uploaded order"):
                st.warning("AI-generated draft; verify claims against original documents.")
                st.markdown(clean_saved_report(draft))
        else:
            st.caption("Generate an explanation for this order in the AI reports tab.")
    else:
        try:
            explanation = get_saved_explanation(password, explanations, selected)
        except (Error, ValueError):
            st.error("Could not retrieve the saved explanation.")
            return
        if explanation:
            with st.expander("View saved AI explanation"):
                st.warning("AI-generated draft; verify claims against original documents.")
                st.markdown(clean_saved_report(explanation["markdown_text"]))
        else:
            st.caption("No saved AI explanation for this purchase order.")


def render_saved_document(password, kind, items):
    if not items:
        st.info("No saved documents of this type yet.")
        return

    if kind == "explanation":
        id_key, title_key = "explanation_sha256", "po_id"
    else:
        id_key, title_key = "report_sha256", "report_name"

    descriptions = [
        ("Procurement audit report" if len(items) == 1 else f"Procurement audit report {i + 1}")
        if kind == "report" else str(item[title_key])
        for i, item in enumerate(items)
    ]
    position = st.selectbox("Choose a saved document", range(len(items)),
                            format_func=lambda i: descriptions[i], key=f"{kind}_picker")
    chosen = items[position]
    try:
        doc = read_document(password, kind, chosen[id_key])
    except (Error, ValueError):
        st.error("Could not read this document from MySQL.")
        return
    if not doc:
        st.warning("The selected document could not be found.")
        return

    st.warning("AI-generated draft. Verify the content before using it in an audit.")
    display_text = clean_saved_report(doc["markdown_text"])
    with st.expander("Read saved document", expanded=True):
        st.markdown(display_text)
    download_title = "AI Explanation" if kind == "explanation" else "Procurement Audit Report"
    safe_name = re.sub(r"[^A-Za-z0-9_-]", "_", str(chosen[title_key]))[:70]
    st.download_button(
        "Download explanation (PDF)" if kind == "explanation" else "Download audit report (PDF)",
        markdown_to_pdf(display_text, download_title),
        file_name=f"{kind}_{safe_name}.pdf",
        mime="application/pdf", key=f"{kind}_download",
    )


def show_ai_reports(password, explanations, reports):
    st.subheader("Saved AI documents")
    st.caption("Existing draft reports only. No new AI request is made.")
    explanations_tab, reports_tab = st.tabs(["Explanations", "Audit reports"])
    with explanations_tab:
        render_saved_document(password, "explanation", explanations)
    with reports_tab:
        render_saved_document(password, "report", reports)



def show_upload_analyzer(contents: bytes, scored: pd.DataFrame, visible_rows: pd.DataFrame,
                         unknown_categories: dict):
    """Data quality and detailed results for the CURRENT upload only."""
    from upload_inference import make_safe_csv
    st.subheader("Uploaded CSV analysis")
    st.caption("Results are generated from the current upload using your saved trained models.")

    if unknown_categories:
        st.warning("Some suppliers or categories were not seen during training. "
                   "Anomaly flags may be less reliable for these records.")
    issues = int(scored["Needs_Data_Review"].eq(1).sum())
    if issues:
        st.warning(f"{issues} uploaded rows have data-quality review indicators.")

    # Summary of the actual upload, before the user applies any result filters.
    # Does not re-run cleaning, call Groq, or modify existing MySQL records.
    from upload_quality import summarize_upload_cleaning

    try:
        cleaning = summarize_upload_cleaning(contents, scored)
    except (ValueError, UnicodeError, pd.errors.ParserError) as exc:
        st.warning(f"Could not display cleaning details: {exc}")
    else:
        st.subheader("Data Cleaning Summary")
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Rows processed", f"{cleaning.rows_analyzed:,}")
        q2.metric("Missing values in CSV", f"{cleaning.missing_input_cells:,}")
        q3.metric("Invalid date values", f"{cleaning.invalid_date_values:,}")
        q4.metric("Orders needing attention", f"{cleaning.orders_with_attention:,}")
        if cleaning.rows_received == cleaning.rows_analyzed:
            st.caption("All uploaded rows were retained. Missing values are not automatically invented or corrected.")
        st.markdown("**Orders needing data attention**")
        if cleaning.attention_details.empty:
            st.success("No missing or invalid input fields were found in the uploaded records.")
        else:
            st.caption(
                "These are input-quality concerns, not fraud findings. "
                "Missing information has not been guessed or filled in. "
                "For pending or cancelled orders, a blank delivery date may be expected."
            )
            st.dataframe(
                cleaning.attention_details, hide_index=True, width="stretch",
            )
        with st.expander("View cleaning details"):
            st.markdown("**Missing values by column — before and after processing**")
            st.dataframe(
                cleaning.missing_by_column, hide_index=True, width="stretch",
            )
            st.markdown("**Data-quality checks**")
            st.caption(
                "The existing model-data review flag uses narrower validation rules. "
                "Orders needing attention above also include missing input values, "
                "so these counts can be different."
            )
            if not cleaning.review_indicators.empty:
                st.dataframe(cleaning.review_indicators, hide_index=True, width="stretch")
            st.write(f"**Duplicate PO ID rows:** {cleaning.duplicate_id_rows:,} "
                     "— duplicate IDs are rejected during upload validation")
            st.caption(
                "Dates were parsed, procurement features were calculated, and the saved model "
                "preprocessor handled model inputs. Review indicators are not confirmed anomalies "
                "or proof that an issue was fixed."
            )

    st.subheader("Purchase orders in this upload")
    st.caption(f"Showing {len(visible_rows):,} of {len(scored):,} orders after sidebar filters.")
    table_columns = {
        "PO_ID": "Purchase order", "Supplier": "Supplier", "Item_Category": "Category",
        "Order_Status": "Order status", "Quantity": "Quantity", "Total_Amount": "Ordered value",
        "ae_score": "Autoencoder score", "ae_flag": "AE flag",
        "if_score": "Isolation Forest score", "if_flag": "IF flag",
        "agreement_type": "Model result", "Needs_Data_Review": "Data review",
    }
    if visible_rows.empty:
        st.info("No uploaded orders match these filters. Adjust the sidebar filters.")
    else:
        st.dataframe(visible_rows[list(table_columns)].rename(columns=table_columns),
                     hide_index=True, width="stretch")

    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "Download all anomaly results (CSV)", make_safe_csv(scored),
            file_name="procureguard_uploaded_orders_scored.csv", mime="text/csv",
            key="download_upload_scores",
        )
    with d2:
        st.download_button(
            "Download filtered results (CSV)", make_safe_csv(visible_rows),
            file_name="procureguard_uploaded_orders_filtered.csv", mime="text/csv",
            key="download_upload_scores_filtered", disabled=visible_rows.empty,
        )
    st.caption("Model flags indicate statistical review needs, not proven fraud or corruption.")


def show_uploaded_ai_reports(scored: pd.DataFrame):
    """Generate and download AI documents only for the current uploaded dataset."""
    from upload_ai import (
        UploadAIError, build_uploaded_audit_report, explain_uploaded_order,
        select_priority_orders,
    )
    st.subheader("AI reports for uploaded orders")
    any_flag = scored["ae_flag"].eq(1) | scored["if_flag"].eq(1)

    st.subheader("AI explanations")
    ids = scored["PO_ID"].astype(str).tolist()
    suggestions = select_priority_orders(scored, limit=3)
    default_id = suggestions[0] if suggestions else ids[0]
    selected_id = st.selectbox("Choose an uploaded purchase order", ids,
                               index=ids.index(default_id), key="upload_explanation_po")
    documents = get_active_recent()["documents"]
    explanations = documents["explanations"]

    if st.button("Generate AI explanation", key="upload_gen_explanation"):
        if selected_id in explanations:
            st.info("This order's explanation is already in the current session; reusing it.")
        else:
            try:
                with st.spinner("Generating a draft explanation for the selected order..."):
                    explanations[selected_id] = explain_uploaded_order(scored, selected_id)
            except (UploadAIError, RuntimeError, ValueError, OSError) as exc:
                st.error(f"Could not generate an AI explanation: {exc}")

    if selected_id in explanations:
        st.warning("AI-generated draft — verify all claims and source documents.")
        visible_explanation = clean_saved_report(explanations[selected_id])
        st.markdown(visible_explanation)
        safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", selected_id)[:70]
        st.download_button(
            "Download explanation (PDF)",
            markdown_to_pdf(visible_explanation, "AI Explanation"),
            file_name=f"uploaded_explanation_{safe_id}.pdf", mime="application/pdf",
            key="upload_explanation_download",
        )

    st.divider()
    st.subheader("Audit report for uploaded orders")
    if not suggestions:
        st.info("No orders were flagged by either model. An anomaly-focused audit report is not available for this upload.")
    else:
        flagged_ids = select_priority_orders(scored, limit=3)
        selected_report_ids = st.multiselect(
            "Select flagged orders for the report — up to 3",
            options=scored.loc[any_flag, "PO_ID"].astype(str).tolist(),
            default=flagged_ids[:1], max_selections=3,
            key="uploaded_report_selection",
        )
        if st.button("Generate audit report", key="upload_gen_report"):
            if not selected_report_ids:
                st.warning("Select at least one flagged purchase order.")
            else:
                try:
                    with st.spinner("Drafting review notes for selected orders..."):
                        for po_id in selected_report_ids:
                            if po_id not in explanations:
                                explanations[po_id] = explain_uploaded_order(scored, po_id)
                        report_text = build_uploaded_audit_report(
                            scored, selected_report_ids, explanations,
                        )
                    documents["audit_report"] = report_text
                    documents["report_po_ids"] = list(selected_report_ids)
                except (UploadAIError, RuntimeError, ValueError, OSError) as exc:
                    st.error(f"Could not complete the audit report: {exc}")

    if documents.get("audit_report") and (
        documents.get("report_po_ids") == (
            list(selected_report_ids) if suggestions else []
        )
    ):
        report = clean_saved_report(documents["audit_report"])
        st.warning("Draft audit report only. Confirm all evidence before use.")
        with st.expander("Read generated audit report", expanded=True):
            st.markdown(report)
        st.download_button(
            "Download audit report (PDF)",
            markdown_to_pdf(report, "Procurement Audit Report"),
            file_name="uploaded_audit_report.pdf", mime="application/pdf",
            key="download_uploaded_audit_report",
        )

    st.caption("AI explanations and reports for uploads remain in this Streamlit session only. "
               "They do not change earlier saved reports, original transactions or trained models.")

# ---------- Upload-first application with Recents ----------
# Recents are ephemeral Streamlit session entries, never MySQL rows or local files.
st.session_state.setdefault("dashboard_source", "Uploaded CSV")
st.session_state.setdefault("upload_widget_generation", 0)

header, upload_panel = st.columns([3, 2], vertical_alignment="bottom")
with header:
    st.title("🛡️ ProcureGuard AI")
    st.caption("Procurement anomaly review")
with upload_panel:
    uploaded_file = st.file_uploader(
        "Upload a procurement CSV", type=["csv"],
        key=f"proc_upload_{st.session_state['upload_widget_generation']}",
        help="CSV with the same eleven fields as your original dataset (5 MB maximum).",
    )

from upload_inference import MAX_CSV_BYTES, score_uploaded_csv

widget_bytes = uploaded_file.getvalue() if uploaded_file is not None else None
widget_digest = hashlib.sha256(widget_bytes).hexdigest() if widget_bytes is not None else None
last_widget_digest = st.session_state.get("last_widget_upload_digest")

# A new/changed upload takes precedence once. Selecting an older recent file
# does NOT trigger a new prediction merely because the uploader still shows
# the most recently selected file.
if widget_digest != last_widget_digest:
    st.session_state["last_widget_upload_digest"] = widget_digest
    if widget_bytes is not None:
        st.session_state.pop("upload_error", None)
        known = find_recent(widget_digest)
        if known is not None:
            open_recent(widget_digest)
        elif len(widget_bytes) > MAX_CSV_BYTES:
            st.session_state["active_upload_digest"] = None
            st.session_state["dashboard_source"] = "Uploaded CSV"
            st.session_state["upload_error"] = "This CSV exceeds the 5 MB limit."
        else:
            try:
                with st.spinner("Cleaning, preparing and analyzing uploaded orders..."):
                    result = score_uploaded_csv(widget_bytes)
                remember_upload(uploaded_file.name, widget_bytes, widget_digest, result)
            except (ValueError, FileNotFoundError, RuntimeError, OSError, UnicodeError,
                    pd.errors.ParserError) as exc:
                st.session_state["active_upload_digest"] = None
                st.session_state["dashboard_source"] = "Uploaded CSV"
                st.session_state["upload_error"] = f"Unable to analyze the uploaded CSV: {exc}"

show_recents_sidebar()

if st.session_state.get("upload_error"):
    st.error(st.session_state["upload_error"])

source = st.session_state.get("dashboard_source", "Uploaded CSV")
if source == "Uploaded CSV":
    active_entry = get_active_recent()
    if active_entry is None:
        st.info("Upload a procurement CSV using the box at the top-right to see its analysis here.")
        st.stop()
    contents = active_entry["contents"]
    all_orders, _quality_summary, unknown_categories = active_entry["result"]
    st.caption(f"Current data: {active_entry['name']} · {len(all_orders):,} uploaded purchase orders")
    explanations, reports, password = [], [], None
else:
    # Load the original saved database only if the user chooses it explicitly.
    contents = None
    password = get_password_from_environment()
    if not password:
        password = st.sidebar.text_input("MySQL password", type="password")
        if not password:
            st.info("Enter your MySQL password in the sidebar to view saved records.")
            st.stop()
    try:
        all_orders, totals, explanations, reports = read_overview(password)
    except (Error, ValueError, KeyError):
        st.error("Unable to load MySQL data. Check your database connection and Phase 10 import.")
        st.stop()
    if (totals["transactions"] != 777 or totals["anomaly_results"] != 777
            or len(all_orders) != 777):
        st.error("Saved database counts differ from the verified Phase 10 dataset. Run phase11_check.py.")
        st.stop()
    unknown_categories = {}
    st.caption("Current data: Original saved procurement dataset · 777 purchase orders")

st.sidebar.divider()
orders = filtered_orders(all_orders)
flagged_any = int((orders["ae_flag"].eq(1) | orders["if_flag"].eq(1)).sum())
flagged_both = int((orders["ae_flag"].eq(1) & orders["if_flag"].eq(1)).sum())

k1, k2, k3, k4 = st.columns(4)
k1.metric("Purchase orders", f"{len(orders):,}")
k2.metric("Flagged for review", f"{flagged_any:,}")
k3.metric("Flagged by both models", f"{flagged_both:,}")
k4.metric("Ordered value", format_number(orders["Total_Amount"].sum(), 2))
st.caption(f"Showing {len(orders):,} of {len(all_orders):,} orders after filters")

if source == "Uploaded CSV":
    home, investigate, ai_reports_tab, details_tab = st.tabs(
        ["📊 Overview", "🔎 Investigate", "📄 AI reports", "🧹 CSV details"]
    )
    with home:
        show_overview(orders)
    with investigate:
        show_orders(orders, uploaded=True)
    with ai_reports_tab:
        show_uploaded_ai_reports(all_orders)
    with details_tab:
        show_upload_analyzer(contents, all_orders, orders, unknown_categories)
else:
    home, investigate, ai_reports_tab = st.tabs(
        ["📊 Overview", "🔎 Investigate", "📄 AI reports"]
    )
    with home:
        show_overview(orders)
    with investigate:
        show_orders(orders, explanations, password)
    with ai_reports_tab:
        show_ai_reports(password, explanations, reports)

st.caption("Anomaly flags are statistical review indicators, not confirmed fraud. "
           "AI-generated reports require verification against source documents.")
