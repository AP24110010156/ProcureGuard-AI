-- ProcureGuard AI - Phase 4
-- Run this script in MySQL Workbench while connected as your MySQL administrator.
-- No passwords are stored in this file.
-- This schema uses 23 columns matching dataset/procurement_features.csv.

CREATE DATABASE IF NOT EXISTS procureguard
    CHARACTER SET utf8mb4
    COLLATE utf8mb4_unicode_ci;

USE procureguard;

CREATE TABLE IF NOT EXISTS procurement_transactions (
    PO_ID VARCHAR(30) NOT NULL,
    Supplier VARCHAR(150) NOT NULL,
    Order_Date DATE NOT NULL,
    Delivery_Date DATE NULL,
    Item_Category VARCHAR(100) NOT NULL,
    Order_Status VARCHAR(50) NOT NULL,
    Quantity INT NOT NULL,
    Unit_Price DECIMAL(12, 2) NOT NULL,
    Negotiated_Price DECIMAL(12, 2) NOT NULL,
    Defective_Units INT NULL,
    Compliance VARCHAR(10) NOT NULL,

    Delivery_Date_Missing TINYINT NOT NULL DEFAULT 0,
    Defective_Units_Missing TINYINT NOT NULL DEFAULT 0,
    Delivery_Before_Order TINYINT NOT NULL DEFAULT 0,
    Delivery_Status_Review TINYINT NOT NULL DEFAULT 0,
    Numeric_Value_Review TINYINT NOT NULL DEFAULT 0,
    Duplicate_PO_ID TINYINT NOT NULL DEFAULT 0,
    Needs_Data_Review TINYINT NOT NULL DEFAULT 0,

    Total_Amount DECIMAL(18, 2) NOT NULL,
    Delivery_Days INT NULL,
    Discount DECIMAL(12, 2) NOT NULL,
    Discount_Percentage DECIMAL(9, 2) NOT NULL,
    Defect_Rate DECIMAL(9, 2) NULL,

    PRIMARY KEY (PO_ID),
    INDEX idx_supplier (Supplier),
    INDEX idx_order_date (Order_Date),
    INDEX idx_status (Order_Status),
    INDEX idx_category (Item_Category),
    CONSTRAINT ck_quantity_positive CHECK (Quantity > 0),
    CONSTRAINT ck_unit_price_positive CHECK (Unit_Price > 0),
    CONSTRAINT ck_negotiated_price_positive CHECK (Negotiated_Price > 0),
    CONSTRAINT ck_defect_count CHECK (
        Defective_Units IS NULL OR
        (Defective_Units >= 0 AND Defective_Units <= Quantity)
    ),
    CONSTRAINT ck_delivery_days CHECK (
        Delivery_Days IS NULL OR Delivery_Days >= 0
    )
) ENGINE = InnoDB;

-- Verify that the table exists; returns 0 rows until you import the CSV.
SELECT DATABASE() AS selected_database;
SHOW TABLES;
SELECT COUNT(*) AS imported_transactions FROM procurement_transactions;
