"""Phase 11 read-only MySQL health check. Run: python phase11_check.py"""
from getpass import getpass

from mysql.connector import Error
from phase11_db import get_password_from_environment, read_overview

EXPECTED = {'Both': 13, 'Autoencoder only': 215,
            'Isolation Forest only': 8, 'Neither': 541}


def main():
    print('PHASE 11 - STREAMLIT DATABASE PRECHECK (READ ONLY)')
    password = get_password_from_environment()
    if not password:
        password = getpass('MySQL password for procureguard_app: ')
    try:
        df, counts, explanations, reports = read_overview(password)
    except (Error, ValueError, KeyError) as exc:
        # No password or full connection string is printed.
        print(f'PRECHECK FAILED: {type(exc).__name__}. Verify MySQL is running, '
              'the username/password and the Phase 10 tables.')
        return 1

    print('MySQL table counts:', counts)
    print('Joined procurement rows:', len(df))
    by_type = df['agreement_type'].value_counts().to_dict() if not df.empty else {}
    print('Model agreement:', by_type)
    print('Saved explanation metadata rows:', len(explanations))
    print('Saved audit report metadata rows:', len(reports))

    problems = []
    if counts['transactions'] != 777 or counts['anomaly_results'] != 777:
        problems.append('Expected 777 transactions and 777 anomaly score rows.')
    if len(df) != 777 or df['PO_ID'].nunique() != 777:
        problems.append('The orders and scores must join to exactly 777 unique PO IDs.')
    if by_type != EXPECTED:
        problems.append('Model agreement counts differ from your verified Phase 10 totals.')
    if counts['ai_explanations'] < 1 or counts['ai_audit_reports'] < 1:
        problems.append('At least one saved explanation and audit report must exist.')
    if len(explanations) != counts['ai_explanations'] or len(reports) != counts['ai_audit_reports']:
        problems.append('Saved document metadata counts do not match table counts.')
    if problems:
        print('PRECHECK FAILED:')
        for problem in problems:
            print(' -', problem)
        return 1
    print('PHASE 11 PRECHECK PASSED. No MySQL rows were modified, and no Groq calls were made.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
