"""Offline logic tests; no TensorFlow model artifacts or database required."""
import unittest
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from upload_inference import (
    UploadValidationError,
    prepare_uploaded_csv,
    score_prepared_rows,
    make_safe_csv,
)


BASE = pd.DataFrame([
    {"PO_ID": "PO-X1", "Supplier": "Alpha_Inc", "Order_Date": "2023-05-01",
     "Delivery_Date": "2023-05-04", "Item_Category": "MRO", "Order_Status": "Delivered",
     "Quantity": 10, "Unit_Price": 20.0, "Negotiated_Price": 18.0,
     "Defective_Units": 1, "Compliance": "Yes"},
    {"PO_ID": "PO-X2", "Supplier": "Alpha_Inc", "Order_Date": "2023-05-02",
     "Delivery_Date": None, "Item_Category": "MRO", "Order_Status": "Pending",
     "Quantity": 50, "Unit_Price": 100.0, "Negotiated_Price": 95.0,
     "Defective_Units": None, "Compliance": "No"},
])


def to_bytes(frame):
    return frame.to_csv(index=False).encode("utf-8")


class FakePreprocessor:
    def transform(self, frame):
        # 25 features is the trained model's actual transformed column count.
        return np.ones((len(frame), 25), dtype="float32")


class FakeAutoencoder:
    def predict(self, x, **_kwargs):
        return np.zeros_like(x)


class FakeForest:
    def score_samples(self, x):
        return np.full(len(x), -0.60)


class UploadTests(unittest.TestCase):
    def test_cleaning_and_feature_engineering(self):
        checked, summary = prepare_uploaded_csv(to_bytes(BASE))
        self.assertEqual(checked.shape, (2, 23))
        self.assertEqual(summary["Original rows"], 2)
        self.assertAlmostEqual(checked.loc[0, "Total_Amount"], 180)
        self.assertAlmostEqual(checked.loc[0, "Discount_Percentage"], 10)
        self.assertAlmostEqual(checked.loc[0, "Defect_Rate"], 10)
        self.assertEqual(checked.loc[0, "Delivery_Days"], 3)
        self.assertTrue(pd.isna(checked.loc[1, "Defective_Units"]))

    def test_bad_columns_are_rejected(self):
        wrong = BASE.drop(columns=["Quantity"])
        with self.assertRaisesRegex(UploadValidationError, "Column mismatch"):
            prepare_uploaded_csv(to_bytes(wrong))

    def test_duplicate_po_ids_are_rejected(self):
        wrong = BASE.copy()
        wrong.loc[1, "PO_ID"] = "PO-X1"
        with self.assertRaisesRegex(UploadValidationError, "Duplicate PO_ID"):
            prepare_uploaded_csv(to_bytes(wrong))

    def test_invalid_quantity_is_rejected(self):
        wrong = BASE.copy()
        wrong.loc[0, "Quantity"] = -5
        with self.assertRaisesRegex(UploadValidationError, "validation failed"):
            prepare_uploaded_csv(to_bytes(wrong))

    def test_correct_score_direction_and_thresholds(self):
        checked, _ = prepare_uploaded_csv(to_bytes(BASE))
        scored = score_prepared_rows(
            checked,
            preprocessor=FakePreprocessor(),
            autoencoder=FakeAutoencoder(),
            isolation_forest=FakeForest(),
            ae_threshold=0.2,
            if_threshold=0.58,
        )
        self.assertTrue((scored["ae_score"] == 1).all())
        self.assertTrue((np.isclose(scored["if_score"], 0.60)).all())
        self.assertEqual(scored["agreement_type"].tolist(), ["Both", "Both"])

    def test_no_formula_injection_in_download(self):
        test = pd.DataFrame([{"PO_ID": "=2+2", "Supplier": "@SUM(A1)", "score": 0.3}])
        data = make_safe_csv(test).decode("utf-8-sig")
        self.assertIn("'=2+2", data)
        self.assertIn("'@SUM(A1)", data)


if __name__ == "__main__":
    unittest.main()
