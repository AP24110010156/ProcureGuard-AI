"""ProcureGuard AI Phase 10 - safely persist saved Phase 6/7/9 results in MySQL.

From the project root with .venv activated:
    python phase10_mysql.py --check-files  # local validation; no DB writes
    python phase10_mysql.py --save         # transactionally insert missing rows
    python phase10_mysql.py --verify       # independently read and compare DB rows

Uses database_connection.get_connection() from Phase 4. Database tables must be
created first by running database/phase10_results.sql in MySQL Workbench.
No Groq API requests, model retraining, or changes to original transactions.
"""

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

from database_connection import get_connection
from genai_explanation import load_transactions

ROOT = Path(__file__).resolve().parent
PHASE9 = ROOT / "reports" / "phase9"
REPORT_BASE = "phase9_audit_report_live"

SCORE_COLUMNS = (
    "po_id", "split_name", "ae_score", "ae_threshold", "ae_flag",
    "if_score", "if_threshold", "if_flag", "agreement_type",
)


def agreement(ae: int, iso: int) -> str:
    if ae and iso:
        return "Both"
    if ae:
        return "Autoencoder only"
    if iso:
        return "Isolation Forest only"
    return "Neither"


def make_scores(frame):
    """Use Phase 9's validated joins/thresholds; do not rescore any model."""
    if len(frame) != 777:
        raise ValueError(f"Expected the original 777 orders, found {len(frame)}. Stopping.")
    scores = []
    for _, row in frame.iterrows():
        ae, iso = int(row["Is_Anomaly"]), int(row["IsolationForest_Flag"])
        scores.append((
            str(row["PO_ID"]), str(row["Split_AE"]),
            float(row["Reconstruction_MSE"]), float(row["AE_Threshold"]), ae,
            float(row["IsolationForest_Score"]), float(row["IF_Threshold"]), iso,
            agreement(ae, iso),
        ))
    if len({one[0] for one in scores}) != len(scores):
        raise ValueError("Duplicate purchase order in joined scores.")
    return scores


def get_json_and_markdown(stem: Path):
    json_path = stem.with_suffix(".json")
    md_path = stem.with_suffix(".md")
    if not json_path.is_file() or not md_path.is_file():
        raise FileNotFoundError(f"Both {json_path.name} and {md_path.name} are required.")
    meta = json.loads(json_path.read_text(encoding="utf-8-sig"))
    if not isinstance(meta, dict):
        raise ValueError(f"{json_path.name} must contain one JSON object.")
    markdown = md_path.read_text(encoding="utf-8-sig")
    if not markdown.strip():
        raise ValueError(f"{md_path.name} is empty.")
    return meta, markdown


def source_hash(markdown: str, metadata: dict) -> str:
    """Fingerprint the report text and canonical metadata, not just its file name."""
    normalized_json = json.dumps(
        metadata, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(
        (markdown + "\n--PHASE10-JSON--\n" + normalized_json).encode("utf-8")
    ).hexdigest()


def utc_datetime(value: str) -> datetime:
    """Convert explicit timezone-aware ISO timestamps to naive UTC for MySQL DATETIME."""
    if not isinstance(value, str):
        raise ValueError("Missing valid generated UTC timestamp in metadata.")
    date = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if date.tzinfo is None:
        raise ValueError(f"Timezone missing from generated timestamp: {value!r}")
    return date.astimezone(timezone.utc).replace(tzinfo=None)


def make_explanations(valid_ids, flags_by_id):
    """Import only the saved LIVE explanation files; do not call Groq."""
    results = []
    json_files = sorted(PHASE9.glob("explanation_*_live.json"))
    for path in json_files:
        metadata, markdown = get_json_and_markdown(path.with_suffix(""))
        po_id = str(metadata.get("PO_ID", ""))
        if po_id not in valid_ids:
            raise ValueError(f"{path.name} contains unknown PO_ID {po_id!r}.")
        if metadata.get("mode") != "live" or metadata.get("hosted_provider") != "GroqCloud":
            raise ValueError(f"{path.name} is not a GroqCloud live explanation.")
        name = str(metadata.get("model_used", ""))
        if not name.startswith("qwen/"):
            raise ValueError(f"{path.name} does not identify a hosted Qwen model.")
        if po_id not in markdown:
            raise ValueError(f"{path.name} and its Markdown disagree on PO_ID.")
        expected_ae, expected_if = flags_by_id[po_id]
        observed = metadata.get("model_flags", {})
        if (not isinstance(observed, dict)
            or int(observed.get("Autoencoder", -1)) != expected_ae
            or int(observed.get("IsolationForest", -1)) != expected_if):
            raise ValueError(f"{path.name} flags disagree with Phase 6/7 results.")
        digest = source_hash(markdown, metadata)
        results.append((
            digest, po_id, "live", name, "GroqCloud",
            utc_datetime(metadata.get("created_utc")), markdown,
            json.dumps(metadata, ensure_ascii=False, allow_nan=False),
        ))
    return results


def make_report(scores):
    stem = PHASE9 / REPORT_BASE
    meta, markdown = get_json_and_markdown(stem)
    if meta.get("mode") != "live" or meta.get("hosted_provider") != "GroqCloud":
        raise ValueError("Audit report is not the saved GroqCloud LIVE report.")
    if int(meta.get("source_rows", -1)) != len(scores):
        raise ValueError("Audit report row count differs from saved anomaly scores.")

    ids = meta.get("selected_po_ids")
    models = meta.get("model_identifiers")
    if (not isinstance(ids, list) or not ids or len(ids) != len(set(ids))
        or not isinstance(models, list) or len(models) != len(ids)):
        raise ValueError("Audit report metadata has invalid selected IDs/model identifiers.")
    known = {r[0]: (r[4], r[7]) for r in scores}
    if any(po not in known or not any(known[po]) or po not in markdown for po in ids):
        raise ValueError("Audit report must reference known, model-flagged POs in Markdown.")
    if any(not isinstance(m, str) or not m.startswith("qwen/") for m in models):
        raise ValueError("Audit report contains an unexpected non-Qwen model identifier.")
    expected_counts = {
        "both": sum(r[4] == 1 and r[7] == 1 for r in scores),
        "autoencoder_only": sum(r[4] == 1 and r[7] == 0 for r in scores),
        "isolation_forest_only": sum(r[4] == 0 and r[7] == 1 for r in scores),
        "neither": sum(r[4] == 0 and r[7] == 0 for r in scores),
    }
    if meta.get("flag_counts") != expected_counts:
        raise ValueError("Audit report summary differs from the current Phase 6/7 results.")
    digest = source_hash(markdown, meta)
    model_name = models[0] if len(set(models)) == 1 else "MULTIPLE_QWEN_MODELS"
    return (
        digest, REPORT_BASE, "live", model_name, "GroqCloud",
        utc_datetime(meta.get("generated_utc")), len(ids), markdown,
        json.dumps(meta, ensure_ascii=False, allow_nan=False),
    )


def load_local():
    frame = load_transactions()  # validates splits, thresholds, and both score files
    scores = make_scores(frame)
    ids = {r[0] for r in scores}
    flags = {r[0]: (r[4], r[7]) for r in scores}
    if not PHASE9.is_dir():
        raise FileNotFoundError(f"Missing Phase 9 reports directory: {PHASE9}")
    explanations = make_explanations(ids, flags)
    report = make_report(scores)
    return scores, explanations, report


def fetch_one(cursor, sql, params=()):
    cursor.execute(sql, params)
    return cursor.fetchone()


def check_original_transactions(cursor, scores):
    cursor.execute("SELECT PO_ID FROM procurement_transactions")
    original_ids = {row[0] for row in cursor.fetchall()}
    score_ids = {row[0] for row in scores}
    if original_ids != score_ids:
        raise ValueError(
            "Original MySQL orders and saved scores do not match: "
            f"{len(score_ids - original_ids)} missing in MySQL, "
            f"{len(original_ids - score_ids)} extra in MySQL. NO WRITES COMMITTED."
        )
    print(f"Original procurement_transactions unchanged: {len(original_ids)} PO IDs found.")


def scores_equal(stored, expected):
    if stored is None or len(stored) != len(expected):
        return False
    for i, (actual, wanted) in enumerate(zip(stored, expected)):
        if i in (2, 3, 5, 6):
            if not math.isclose(float(actual), wanted, rel_tol=1e-12, abs_tol=1e-12):
                return False
        elif actual != wanted:
            return False
    return True


def check_scores(cursor, scores, *, insert_missing):
    cursor.execute("SELECT " + ", ".join(SCORE_COLUMNS) + " FROM anomaly_results")
    existing = {row[0]: row for row in cursor.fetchall()}
    expected_ids = {row[0] for row in scores}
    extra = existing.keys() - expected_ids
    if extra:
        raise ValueError(f"Unexpected old anomaly_result PO IDs: {sorted(extra)[:5]}")
    missing = []
    for row in scores:
        if row[0] not in existing:
            missing.append(row)
        elif not scores_equal(existing[row[0]], row):
            raise ValueError(
                f"Stored score changed for {row[0]}. Refusing silent overwrite. "
                "Review your model versions before editing database rows."
            )
    if missing and not insert_missing:
        raise ValueError(f"MySQL missing {len(missing)} anomaly results. Run --save first.")
    if missing:
        placeholders = ", ".join(["%s"] * len(SCORE_COLUMNS))
        sql = ("INSERT INTO anomaly_results (" + ", ".join(SCORE_COLUMNS) +
               ") VALUES (" + placeholders + ")")
        cursor.executemany(sql, missing)
    return len(missing)


def check_document(cursor, table, key_col, columns, values, *, insert_missing):
    """Store an immutable document once; verify exact text/metadata if already stored."""
    digest = values[0]
    sql = f"SELECT {', '.join(columns)} FROM {table} WHERE {key_col} = %s"
    found = fetch_one(cursor, sql, (digest,))
    if found is None:
        if not insert_missing:
            raise ValueError(f"Missing {table} document {digest[:12]}. Run --save first.")
        placeholders = ", ".join(["%s"] * len(columns))
        cursor.execute(
            f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({placeholders})",
            values,
        )
        return 1

    # Compare expected scalar fields and JSON semantically (MySQL reformats JSON).
    for index, (a, b) in enumerate(zip(found, values)):
        if columns[index] == "metadata_json":
            if (json.loads(a) if isinstance(a, (str, bytes, bytearray)) else a) != json.loads(b):
                raise ValueError(f"Stored metadata changed for {table}:{digest[:12]}")
        elif a != b:
            raise ValueError(f"Stored {columns[index]} changed for {table}:{digest[:12]}")
    return 0


EXPLANATION_COLUMNS = (
    "explanation_sha256", "po_id", "mode", "model_name", "provider",
    "generated_utc", "markdown_text", "metadata_json",
)
REPORT_COLUMNS = (
    "report_sha256", "report_name", "mode", "model_name", "provider",
    "generated_utc", "selected_order_count", "markdown_text", "metadata_json",
)


def do_db_operation(mode, scores, explanations, report):
    conn = get_connection()  # existing Phase 4 connection; password prompted privately
    cursor = None
    try:
        cursor = conn.cursor()
        check_original_transactions(cursor, scores)
        new_scores = check_scores(cursor, scores, insert_missing=(mode == "save"))
        new_explanations = sum(
            check_document(cursor, "ai_explanations", "explanation_sha256",
                           EXPLANATION_COLUMNS, x, insert_missing=(mode == "save"))
            for x in explanations
        )
        new_reports = check_document(
            cursor, "ai_audit_reports", "report_sha256",
            REPORT_COLUMNS, report, insert_missing=(mode == "save"),
        )
        if mode == "save":
            # Verify all score rows inside the transaction before committing.
            check_scores(cursor, scores, insert_missing=False)
            conn.commit()
            print("COMMITTED: all Phase 10 tables updated atomically.")
            print(f"New rows: anomaly_results={new_scores}, "
                  f"ai_explanations={new_explanations}, ai_audit_reports={new_reports}")
        else:
            conn.rollback()  # Explicit read-only end; no changes were made.
            print("VERIFIED: every local score and saved document matches MySQL.")
        print(f"Expected score rows: {len(scores)}; "
              f"local live explanations: {len(explanations)}; "
              "local live audit reports: 1")
        cursor.execute("SELECT COUNT(*) FROM procurement_transactions")
        original_count = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(*) FROM anomaly_results")
        scored_count = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(*) FROM ai_explanations")
        explanation_count = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(*) FROM ai_audit_reports")
        report_count = cursor.fetchone()[0]
        print(f"MySQL totals: original={original_count}, scores={scored_count}, "
              f"explanations={explanation_count}, audit_reports={report_count}")
        if original_count != 777 or scored_count != 777:
            raise ValueError("MySQL record count is not 777. Investigate before continuing.")
    except Exception:
        conn.rollback()
        raise
    finally:
        if cursor is not None:
            cursor.close()
        if conn.is_connected():
            conn.close()


def main():
    parser = argparse.ArgumentParser(description="Phase 10 saved results -> MySQL")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check-files", action="store_true", help="Validate local files only")
    group.add_argument("--save", action="store_true", help="Safely insert results into MySQL")
    group.add_argument("--verify", action="store_true", help="Compare saved rows to local files")
    args = parser.parse_args()

    try:
        scores, explanations, report = load_local()
        counts = {label: sum(r[8] == label for r in scores) for label in
                  ("Both", "Autoencoder only", "Isolation Forest only", "Neither")}
        print("PHASE 10 – MYSQL ANOMALY RESULTS AND AUDIT REPORTS")
        print("Local records validated:", len(scores))
        print("Model agreement:", counts)
        print("Existing live PO explanations:", len(explanations))
        print("Live audit report: 1; selected PO count:", report[6])
        print("No new Groq request or model training will occur.")
        if args.check_files:
            print("CHECK-FILES PASSED. No MySQL connection or writes were made.")
            return
        do_db_operation("save" if args.save else "verify", scores, explanations, report)
    except Exception as exc:
        # Never print credential contents or the full DB connection object.
        print(f"PHASE 10 FAILED: {type(exc).__name__}: {exc}")
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
