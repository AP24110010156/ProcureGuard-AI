-- ProcureGuard AI Phase 10 - read-only MySQL Workbench checks.
USE procureguard;

-- Expected: 777 original orders; 777 anomaly results; explanation(s) >=1;
-- audit reports >=1. These last 2 totals may grow if new drafts are imported.
SELECT 'procurement_transactions' AS table_name, COUNT(*) AS row_count FROM procurement_transactions
UNION ALL SELECT 'anomaly_results', COUNT(*) FROM anomaly_results
UNION ALL SELECT 'ai_explanations', COUNT(*) FROM ai_explanations
UNION ALL SELECT 'ai_audit_reports', COUNT(*) FROM ai_audit_reports;

-- Expected Phase 6/7 model flags: Autoencoder 228, Isolation Forest 21,
-- Both 13, Autoencoder-only 215, IF-only 8, Neither 541.
SELECT
    SUM(ae_flag) AS autoencoder_flagged,
    SUM(if_flag) AS isolation_forest_flagged,
    SUM(ae_flag = 1 AND if_flag = 1) AS both_flagged,
    SUM(ae_flag = 1 AND if_flag = 0) AS autoencoder_only,
    SUM(ae_flag = 0 AND if_flag = 1) AS isolation_forest_only,
    SUM(ae_flag = 0 AND if_flag = 0) AS neither_flagged
FROM anomaly_results;

-- Show results from the successfully explained PO-00002 (neither model flagged).
SELECT t.PO_ID, t.Supplier, t.Item_Category,
       a.ae_score, a.ae_threshold, a.ae_flag,
       a.if_score, a.if_threshold, a.if_flag, a.agreement_type
FROM procurement_transactions AS t
JOIN anomaly_results AS a ON t.PO_ID = a.po_id
WHERE t.PO_ID = 'PO-00002';

-- Show latest saved Qwen audit report draft metadata (no full narrative spill).
SELECT report_name, model_name, provider, selected_order_count,
       generated_utc, review_status, LEFT(markdown_text, 200) AS report_preview
FROM ai_audit_reports
ORDER BY imported_at DESC
LIMIT 3;

-- Show latest saved individual Qwen explanations.
SELECT po_id, model_name, provider, generated_utc, review_status,
       LEFT(markdown_text, 150) AS explanation_preview
FROM ai_explanations
ORDER BY imported_at DESC
LIMIT 5;
