-- ProcureGuard AI - Phase 10
-- Execute ONCE in MySQL Workbench as your database administrator.
-- Safe to rerun: CREATE TABLE IF NOT EXISTS. No DROP, DELETE or TRUNCATE.
-- The original procurement_transactions table is NOT changed.

USE procureguard;

CREATE TABLE IF NOT EXISTS anomaly_results (
    po_id VARCHAR(30) NOT NULL,
    split_name VARCHAR(12) NOT NULL,
    ae_score DOUBLE NOT NULL,
    ae_threshold DOUBLE NOT NULL,
    ae_flag TINYINT NOT NULL,
    if_score DOUBLE NOT NULL,
    if_threshold DOUBLE NOT NULL,
    if_flag TINYINT NOT NULL,
    agreement_type VARCHAR(30) NOT NULL,
    saved_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (po_id),
    INDEX idx_agreement_type (agreement_type),
    CONSTRAINT fk_phase10_anomaly_po FOREIGN KEY (po_id)
        REFERENCES procurement_transactions (PO_ID),
    CONSTRAINT ck_phase10_ae_flag CHECK (ae_flag IN (0, 1)),
    CONSTRAINT ck_phase10_if_flag CHECK (if_flag IN (0, 1)),
    CONSTRAINT ck_phase10_split CHECK (split_name IN ('train', 'validation', 'test')),
    CONSTRAINT ck_phase10_agreement CHECK (
        agreement_type IN (
            'Both', 'Autoencoder only', 'Isolation Forest only', 'Neither'
        )
    )
) ENGINE = InnoDB;

-- Each saved explanation is an immutable snapshot identified by its content hash.
-- Multiple versions of an explanation can coexist without overwriting history.
CREATE TABLE IF NOT EXISTS ai_explanations (
    explanation_sha256 CHAR(64) NOT NULL,
    po_id VARCHAR(30) NOT NULL,
    mode VARCHAR(10) NOT NULL,
    model_name VARCHAR(128) NOT NULL,
    provider VARCHAR(64) NOT NULL,
    generated_utc DATETIME(6) NOT NULL,
    markdown_text MEDIUMTEXT NOT NULL,
    metadata_json JSON NOT NULL,
    review_status VARCHAR(16) NOT NULL DEFAULT 'DRAFT',
    imported_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (explanation_sha256),
    INDEX idx_explanation_po (po_id),
    CONSTRAINT fk_phase10_explanation_po FOREIGN KEY (po_id)
        REFERENCES anomaly_results (po_id),
    CONSTRAINT ck_phase10_explanation_mode CHECK (mode = 'live'),
    CONSTRAINT ck_phase10_explanation_review CHECK (
        review_status IN ('DRAFT', 'REVIEWED', 'APPROVED', 'REJECTED')
    )
) ENGINE = InnoDB;

-- Whole audit reports are stored separately from individual PO explanations.
-- Selected PO IDs remain in metadata_json as produced by Phase 9.
CREATE TABLE IF NOT EXISTS ai_audit_reports (
    report_sha256 CHAR(64) NOT NULL,
    report_name VARCHAR(150) NOT NULL,
    mode VARCHAR(10) NOT NULL,
    model_name VARCHAR(128) NOT NULL,
    provider VARCHAR(64) NOT NULL,
    generated_utc DATETIME(6) NOT NULL,
    selected_order_count INT NOT NULL,
    markdown_text MEDIUMTEXT NOT NULL,
    metadata_json JSON NOT NULL,
    review_status VARCHAR(16) NOT NULL DEFAULT 'DRAFT',
    imported_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (report_sha256),
    INDEX idx_audit_generated (generated_utc),
    CONSTRAINT ck_phase10_report_mode CHECK (mode = 'live'),
    CONSTRAINT ck_phase10_report_review CHECK (
        review_status IN ('DRAFT', 'REVIEWED', 'APPROVED', 'REJECTED')
    ),
    CONSTRAINT ck_phase10_report_count CHECK (selected_order_count >= 1)
) ENGINE = InnoDB;

SELECT 'procurement_transactions' AS table_name, COUNT(*) AS row_count
FROM procurement_transactions
UNION ALL
SELECT 'anomaly_results', COUNT(*) FROM anomaly_results
UNION ALL
SELECT 'ai_explanations', COUNT(*) FROM ai_explanations
UNION ALL
SELECT 'ai_audit_reports', COUNT(*) FROM ai_audit_reports;
