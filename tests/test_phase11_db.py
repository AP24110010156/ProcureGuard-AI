"""Mocked read-only tests; no MySQL server, Groq API, or credentials required.

From the project root:
    python -m unittest discover -s tests -p 'test_phase11_db.py' -v
"""
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

# This allows the offline test itself to run in environments where MySQL's
# Python connector is not yet installed. On the user's project it is installed.
try:
    import mysql.connector
except ImportError:
    mysql_stub = types.ModuleType('mysql')
    connector_stub = types.ModuleType('mysql.connector')
    mysql_stub.connector = connector_stub
    sys.modules['mysql'] = mysql_stub
    sys.modules['mysql.connector'] = connector_stub

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import phase11_db as db


class FakeCursor:
    def __init__(self):
        self.statements = []
        self.most_recent = ''
        self.params = ()
        self.closed = False

    def execute(self, sql, params=()):
        assert sql.lstrip().upper().startswith('SELECT'), 'NOT READ-ONLY SQL!'
        self.most_recent = sql
        self.params = params
        self.statements.append((sql, params))

    def fetchall(self):
        sql = self.most_recent
        if ' AS transactions' in sql:
            return [{'transactions': 777, 'anomaly_results': 777,
                     'ai_explanations': 1, 'ai_audit_reports': 1}]
        if 'FROM procurement_transactions' in sql:
            return [{
                'PO_ID': 'PO-00002', 'Supplier': 'Example',
                'Order_Date': '2024-01-01', 'Delivery_Date': None,
                'Item_Category': 'Office Supplies', 'Order_Status': 'Delivered',
                'Quantity': 1509, 'Total_Amount': '56346.06',
                'Defect_Rate': '15.57', 'ae_score': 0.06839,
                'ae_threshold': 0.20049, 'ae_flag': 0,
                'if_score': 0.483, 'if_threshold': 0.58946,
                'if_flag': 0, 'agreement_type': 'Neither',
                'split_name': 'train', 'Needs_Data_Review': 0,
            }]
        if 'FROM ai_explanations WHERE' in sql:
            return [{'po_id': 'PO-00002', 'markdown_text': '# Saved explanation',
                     'metadata_json': '{"mode":"live"}'}]
        if 'FROM ai_audit_reports WHERE' in sql:
            return [{'report_name': 'phase9_audit_report_live',
                     'markdown_text': '# Saved report',
                     'metadata_json': '{"selected_po_ids":["PO-00002"]}'}]
        if 'FROM ai_explanations' in sql:
            return [{'po_id': 'PO-00002', 'explanation_sha256': 'a'*64}]
        if 'FROM ai_audit_reports' in sql:
            return [{'report_sha256': 'b'*64, 'selected_order_count': 1}]
        raise AssertionError('Unexpected SQL: ' + sql)

    def close(self):
        self.closed = True


class FakeConnection:
    def __init__(self):
        self.cursor_instance = FakeCursor()
        self.closed = False

    def cursor(self, **kwargs):
        assert kwargs == {'dictionary': True}
        return self.cursor_instance

    def close(self):
        self.closed = True


class Phase11ReadOnlyTest(unittest.TestCase):
    def test_read_overview(self):
        conn = FakeConnection()
        with patch.object(db, 'connect', return_value=conn):
            df, counts, explanations, reports = db.read_overview('private-password')
        self.assertEqual(counts['transactions'], 777)
        self.assertEqual(df.loc[0, 'PO_ID'], 'PO-00002')
        self.assertAlmostEqual(df.loc[0, 'Total_Amount'], 56346.06)
        self.assertEqual(len(explanations), 1)
        self.assertEqual(len(reports), 1)
        self.assertEqual(len(conn.cursor_instance.statements), 4)
        self.assertTrue(conn.closed and conn.cursor_instance.closed)

    def test_document_lookup_is_parameterized(self):
        conn = FakeConnection()
        digest = 'a' * 64
        with patch.object(db, 'connect', return_value=conn):
            explanation = db.read_document('private-password', 'explanation', digest)
        self.assertIn('Saved explanation', explanation['markdown_text'])
        self.assertEqual(conn.cursor_instance.params, (digest,))
        self.assertIn('WHERE explanation_sha256 = %s', conn.cursor_instance.most_recent)
        self.assertTrue(conn.closed)

    def test_reject_bad_document_id(self):
        with self.assertRaises(ValueError):
            db.read_document('private-password', 'report', 'not-a-hash')

    def test_metadata_json(self):
        self.assertEqual(db.parse_metadata(b'{"a":1}'), {'a': 1})
        self.assertEqual(db.parse_metadata(None), {})


if __name__ == '__main__':
    unittest.main()
