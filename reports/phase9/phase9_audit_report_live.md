# ProcureGuard AI – Procurement audit review report (AI-GENERATED DRAFT)

**Generated:** 2026-11-14 15:42 UTC  
**Evidence source:** Existing procurement_features.csv and Phase 6/7 saved scores  
**Transactions selected for narrative:** 1 of 777  
**Status:** For human review only; not a finding of corruption.

## Dataset-wide summary (computed locally, not by an LLM)

- Total transactions: **777**
- Autoencoder flagged: **228**
- Isolation Forest flagged: **21**
- Both flagged: **13**
- Autoencoder only: **215**
- Isolation Forest only: **8**
- Neither: **541**
- The flags represent model disagreement/agreement, not confirmed fraud or calibrated risk probability.

## Priority order review drafts

---

## ProcureGuard AI – AI-GENERATED DRAFT – REQUIRES HUMAN FACT CHECKING

**Purchase order:** PO-00015  

**Mode:** live  

**Model:** qwen/qwen3.8-27b  

**Status:** Review indicator only; not a corruption finding.

### Verified transaction evidence (from local CSVs)

- **PO ID:** PO-00015
- **Supplier (local record):** Delta_Logistics
- **Category:** Electronics
- **Status:** Pending
- **Quantity:** 5000
- **Unit price:** 54.5
- **Negotiated unit price:** 48.45
- **Ordered value (not actual payment):** 242250
- **Discount (%):** 11.1
- **Recorded delivery days (not proven delay):** 18
- **Recorded defective units:** 22
- **Recorded defect rate (%):** 0.44
- **Compliance recorded:** Yes
- **Data-quality review flag:** 1
- **Autoencoder score:** 0.81265
- **Autoencoder threshold:** 0.20049
- **Autoencoder flagged:** True
- **Isolation Forest score:** 0.61308
- **Isolation Forest threshold:** 0.58946
- **Isolation Forest flagged:** True

### Draft interpretation (unverified narrative)
Observations
*   **Model Flags:** Both the Autoencoder (Reconstruction MSE 0.81265 vs. Threshold 0.20049) and Isolation Forest (Anomaly Score 0.61308 vs. Threshold 0.58946) have flagged this record.
*   **Pricing Discrepancy:** The `Total_Amount` (242,250) is calculated based on the `Unit_Price` (54.5) and `Quantity` (5,000). However, a `Negotiated_Price` of 48.45 is recorded, which would result in a different total (242,250 vs. 242,250 is incorrect; 5000 * 48.45 = 242,250 is actually the same? No. 5000 * 54.5 = 272,500. 5000 * 48.45 = 242,250. The `Total_Amount` matches the `Negotiated_Price` calculation, not the `Unit_Price` calculation. Wait, let's re-read. `Unit_Price`: 54.5. `Negotiated_Price`: 48.45. `Total_Amount`: 242,250. 5000 * 48.45 = 242,250. 5000 * 54.5 = 272,500. The `Total_Amount` aligns with the `Negotiated_Price`. The `Discount_Percentage` is 11.1%. (54.5 - 48.45) / 54.5 = 6.05 / 54.5 = 11.1%. The math is internally consistent regarding the discount.
*   **Status:** The `Order_Status` is "Pending".
*   **Delivery:** `Delivery_Days` is recorded as 18.
*   **Quality:** `Defective_Units` is 22, resulting in a `Defect_Rate` of 0.44%.
*   **Compliance:** Recorded as "Yes".

Possible non-accusatory explanations
*   **Statistical Outlier:** The record may be flagged due to legitimate business variations, such as a bulk purchase of a specific electronic component that deviates from the typical mean of the dataset.
*   **Data Entry or Calculation Variance:** The presence of both `Unit_Price` and `Negotiated_Price` might confuse automated models if they are not weighted correctly, even though the `Total_Amount` correctly reflects the negotiated rate.
*   **Pending Status:** Since the order is "Pending," the `Delivery_Days` and `Defective_Units` data points may be preliminary, estimated, or from a previous similar order, causing the statistical profile to appear anomalous compared to completed orders.
*   **High-Value Transaction:** Large quantity orders (5,000 units) in the Electronics category may naturally have higher reconstruction errors in autoencoders due to lower frequency in the training data.

Recommended auditor checks
*   **Verify Pricing Logic:** Confirm that the `Total_Amount` (242,250) correctly reflects the `Negotiated_Price` (48.45) and that the `Unit_Price` (54.5) is the list price. Ensure the discount approval is documented.
*   **Review Order Status:** Investigate why `Delivery_Days` (18) and `Defective_Units` (22) are recorded while the `Order_Status` is still "Pending." Determine if these fields are pre-filled estimates or if the status is outdated.
*   **Source Document Verification:** Obtain the original Purchase Order, contract, and any correspondence regarding the negotiated price to verify the terms.
*   **Model Context:** Review the specific features contributing to the Isolation Forest and Autoencoder scores to determine if the anomaly is driven by the quantity, price, or the combination of pending status

**Important:** Confirm every statement and requested document before use in an audit.

## Recommended evidence collection (general checklist)

- Retrieve the purchase order and approved purchasing request.
- Check supplier quotation, item specification, and tender evaluation where available.
- Reconcile goods-received and inspection records with quantities and defects.
- Confirm expected versus actual delivery dates and relevant contract terms.
- Verify compliance findings against their original assessment records.

## Limitations and review requirement

This dataset contains no verified corruption outcomes or validated market-price comparisons. The LLM narrative may contain mistakes; verify every claim against source documents. Do not publish or act on this draft without human review.
