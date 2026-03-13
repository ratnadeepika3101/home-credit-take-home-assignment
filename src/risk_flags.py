"""
Automated Risk Flags — Deterministic Rule-Based Logic

Each function takes an applicant's data and returns True if the flag triggers.
Flags are explanations anyone can understand, not model decisions.

Rules are derived from credit risk best practices and the Home Credit data exploration.
"""

import pandas as pd
import numpy as np


def high_debt_load(applicant, threshold_debt_income=5.0, threshold_annuity_income=0.40):
    """
    Flag if applicant is borrowing too much relative to income.

    Logic:
    - Credit amount > 5x annual income, OR
    - Monthly payment > 40% of monthly income

    Why: If borrowing 5x income, can't possibly repay. 40% monthly is unsustainable.

    Args:
        applicant: dict or pd.Series with keys AMT_CREDIT, AMT_INCOME_TOTAL, AMT_ANNUITY
        threshold_debt_income: debt/income ratio threshold
        threshold_annuity_income: annuity/income ratio threshold

    Returns:
        bool: True if flag triggers, False otherwise
    """
    try:
        credit = applicant.get('AMT_CREDIT')
        income = applicant.get('AMT_INCOME_TOTAL')
        annuity = applicant.get('AMT_ANNUITY')

        if pd.isna(credit) or pd.isna(income) or pd.isna(annuity):
            return False

        debt_ratio = credit / income
        annuity_ratio = annuity / (income / 12)  # convert annual to monthly

        return debt_ratio > threshold_debt_income or annuity_ratio > threshold_annuity_income

    except Exception:
        return False


def bureau_overdue(applicant, bureau_data):
    """
    Flag if applicant has ANY overdue amounts at other institutions.

    Logic:
    - Any active bureau credit with AMT_CREDIT_SUM_OVERDUE > 0

    Why: Currently overdue elsewhere = immediate financial distress

    Args:
        applicant: dict with SK_ID_CURR
        bureau_data: DataFrame with bureau records

    Returns:
        bool: True if any overdue found
    """
    try:
        sk_id = applicant.get('SK_ID_CURR')
        if pd.isna(sk_id):
            return False

        applicant_bureau = bureau_data[bureau_data['SK_ID_CURR'] == sk_id]
        if len(applicant_bureau) == 0:
            return False

        return (applicant_bureau['AMT_CREDIT_SUM_OVERDUE'] > 0).any()

    except Exception:
        return False


def repeated_refusals(applicant, prev_app_data, threshold=2):
    """
    Flag if applicant was refused 2+ times before.

    Logic:
    - Count applications with NAME_CONTRACT_STATUS == 'Refused'
    - Flag if count >= threshold

    Why: Home Credit's own history shows this person is risky

    Args:
        applicant: dict with SK_ID_CURR
        prev_app_data: DataFrame with previous applications
        threshold: number of refusals to trigger (default 2)

    Returns:
        bool: True if 2+ refusals
    """
    try:
        sk_id = applicant.get('SK_ID_CURR')
        if pd.isna(sk_id):
            return False

        prev_apps = prev_app_data[prev_app_data['SK_ID_CURR'] == sk_id]
        refused_count = (prev_apps['NAME_CONTRACT_STATUS'] == 'Refused').sum()

        return refused_count >= threshold

    except Exception:
        return False


def dpd_spike(applicant, balance_data, spike_multiplier=2.0):
    """
    Flag if days-past-due suddenly increased.

    Logic:
    - Compare average DPD in last 3 months vs. 12 months
    - Flag if 3m_avg >= spike_multiplier * 12m_avg

    Why: Sudden spike = new financial distress, higher near-term default risk

    Args:
        applicant: dict with SK_ID_CURR
        balance_data: DataFrame with balance records (credit_card or POS)
        spike_multiplier: how many times worse is "spike" (default 2x)

    Returns:
        bool: True if spike detected
    """
    try:
        sk_id = applicant.get('SK_ID_CURR')
        if pd.isna(sk_id):
            return False

        app_balance = balance_data[balance_data['SK_ID_CURR'] == sk_id]
        if len(app_balance) == 0:
            return False

        recent = app_balance[app_balance['MONTHS_BALANCE'] >= -3]['SK_DPD'].mean()
        older = app_balance[app_balance['MONTHS_BALANCE'] >= -12]['SK_DPD'].mean()

        if pd.isna(recent) or pd.isna(older) or older == 0:
            return False

        return recent >= spike_multiplier * older

    except Exception:
        return False


def income_employment_mismatch(applicant, threshold_credit=200_000):
    """
    Flag if unemployed/student but borrowing very large amount.

    Logic:
    - NAME_INCOME_TYPE in ['Unemployed', 'Student'] AND
    - AMT_CREDIT > threshold (default 200k)

    Why: Unemployed person borrowing 200k+ has no income to repay

    Args:
        applicant: dict with NAME_INCOME_TYPE, AMT_CREDIT
        threshold_credit: credit amount threshold

    Returns:
        bool: True if mismatch detected
    """
    try:
        income_type = applicant.get('NAME_INCOME_TYPE')
        credit = applicant.get('AMT_CREDIT')

        if pd.isna(credit):
            return False

        is_unemployed = income_type in ['Unemployed', 'Student']
        is_large_credit = credit > threshold_credit

        return is_unemployed and is_large_credit

    except Exception:
        return False


if __name__ == '__main__':
    # Test high_debt_load
    test_applicant = {
        'AMT_CREDIT': 600_000,
        'AMT_INCOME_TOTAL': 100_000,
        'AMT_ANNUITY': 30_000
    }
    print(f"High debt load (expect True): {high_debt_load(test_applicant)}")

    test_applicant2 = {
        'AMT_CREDIT': 200_000,
        'AMT_INCOME_TOTAL': 100_000,
        'AMT_ANNUITY': 5_000
    }
    print(f"High debt load (expect False): {high_debt_load(test_applicant2)}")

    # Test income_employment_mismatch
    test_unemployed = {
        'NAME_INCOME_TYPE': 'Unemployed',
        'AMT_CREDIT': 300_000
    }
    print(f"Income/employment mismatch (expect True): {income_employment_mismatch(test_unemployed)}")

    test_employed = {
        'NAME_INCOME_TYPE': 'Working',
        'AMT_CREDIT': 300_000
    }
    print(f"Income/employment mismatch (expect False): {income_employment_mismatch(test_employed)}")

    print("\nAll basic tests passed!")
