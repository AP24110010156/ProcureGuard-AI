"""ProcureGuard AI Phase 11: read-only access to the EXISTING MySQL tables.

Never performs INSERT, UPDATE, DELETE, DROP, or AI API requests.
Uses the original Phase 4 MySQL account by default.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import mysql.connector
import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / '.env')

# Exact column names and tables created in Phases 4 and 10.
ORDERS_SQL = """
SELECT t.PO_ID, t.Supplier, t.Order_Date, t.Delivery_Date,
       t.Item_Category, t.Order_Status, t.Quantity, t.Unit_Price,
       t.Negotiated_Price, t.Defective_Units, t.Compliance,
       t.Needs_Data_Review, t.Total_Amount, t.Delivery_Days,
       t.Discount_Percentage, t.Defect_Rate,
       a.split_name, a.ae_score, a.ae_threshold, a.ae_flag,
       a.if_score, a.if_threshold, a.if_flag, a.agreement_type
FROM procurement_transactions AS t
JOIN anomaly_results AS a ON a.po_id = t.PO_ID
ORDER BY t.Order_Date, t.PO_ID
"""
COUNTS_SQL = """
SELECT (SELECT COUNT(*) FROM procurement_transactions) AS transactions,
       (SELECT COUNT(*) FROM anomaly_results) AS anomaly_results,
       (SELECT COUNT(*) FROM ai_explanations) AS ai_explanations,
       (SELECT COUNT(*) FROM ai_audit_reports) AS ai_audit_reports
"""
EXPLANATIONS_SQL = """
SELECT explanation_sha256, po_id, mode, model_name, provider,
       generated_utc, review_status
FROM ai_explanations
ORDER BY generated_utc DESC, explanation_sha256 DESC
"""
REPORTS_SQL = """
SELECT report_sha256, report_name, mode, model_name, provider,
       generated_utc, selected_order_count, review_status
FROM ai_audit_reports
ORDER BY generated_utc DESC, report_sha256 DESC
"""
EXPLANATION_DETAIL_SQL = """
SELECT explanation_sha256, po_id, mode, model_name, provider,
       generated_utc, markdown_text, metadata_json, review_status
FROM ai_explanations WHERE explanation_sha256 = %s
"""
REPORT_DETAIL_SQL = """
SELECT report_sha256, report_name, mode, model_name, provider,
       generated_utc, selected_order_count, markdown_text, metadata_json, review_status
FROM ai_audit_reports WHERE report_sha256 = %s
"""


def get_password_from_environment() -> str | None:
    """Optional local .env configuration, not required for the UI."""
    return os.getenv('PROCUREGUARD_DB_PASSWORD')


def connect(password: str):
    if not password:
        raise ValueError('A MySQL password is required. Enter it in the sidebar.')
    return mysql.connector.connect(
        host=os.getenv('PROCUREGUARD_DB_HOST', '127.0.0.1'),
        port=int(os.getenv('PROCUREGUARD_DB_PORT', '3306')),
        user=os.getenv('PROCUREGUARD_DB_USER', 'procureguard_app'),
        password=password,
        database='procureguard',
        connection_timeout=10,
        autocommit=True,
    )


def _fetch(cursor, sql: str, params=()):
    cursor.execute(sql, params)
    return cursor.fetchall()


def read_overview(password: str):
    """Fetch transaction, model, and document metadata; close connection every time."""
    connection = connect(password)
    cursor = None
    try:
        cursor = connection.cursor(dictionary=True)
        counts = _fetch(cursor, COUNTS_SQL)[0]
        orders = _fetch(cursor, ORDERS_SQL)
        explanations = _fetch(cursor, EXPLANATIONS_SQL)
        reports = _fetch(cursor, REPORTS_SQL)
    finally:
        if cursor is not None:
            cursor.close()
        connection.close()

    frame = pd.DataFrame(orders)
    for col in ('Order_Date', 'Delivery_Date'):
        if col in frame.columns:
            frame[col] = pd.to_datetime(frame[col], errors='coerce')
    for col in ('Total_Amount', 'Unit_Price', 'Negotiated_Price',
                'Discount_Percentage', 'Defect_Rate', 'ae_score',
                'ae_threshold', 'if_score', 'if_threshold'):
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors='coerce')
    for col in ('ae_flag', 'if_flag', 'Needs_Data_Review', 'Quantity',
                'Defective_Units', 'Delivery_Days'):
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors='coerce')
    return frame, counts, explanations, reports


def read_document(password: str, kind: str, digest: str):
    """Read a single document by its immutable Phase 10 SHA256 identifier."""
    if kind not in {'explanation', 'report'}:
        raise ValueError('Unknown document type.')
    if not (len(digest) == 64 and all(ch in '0123456789abcdef' for ch in digest.lower())):
        raise ValueError('Invalid document fingerprint.')
    sql = EXPLANATION_DETAIL_SQL if kind == 'explanation' else REPORT_DETAIL_SQL
    connection = connect(password)
    cursor = None
    try:
        cursor = connection.cursor(dictionary=True)
        rows = _fetch(cursor, sql, (digest,))  # parameterized, never interpolated
        return rows[0] if rows else None
    finally:
        if cursor is not None:
            cursor.close()
        connection.close()


def parse_metadata(value):
    if value is None:
        return {}
    if isinstance(value, (bytes, bytearray)):
        value = value.decode('utf-8')
    if isinstance(value, str):
        return json.loads(value)
    return value
