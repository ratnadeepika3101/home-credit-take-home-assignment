import pytest
import pandas as pd
from src.risk_flags import (
    high_debt_load, bureau_overdue, repeated_refusals,
    dpd_spike, income_employment_mismatch
)


class TestHighDebtLoad:
    """Test high_debt_load flag"""

    def test_triggers_on_high_debt_ratio(self):
        """Should trigger when credit/income > 5"""
        applicant = {
            'AMT_CREDIT': 600_000,
            'AMT_INCOME_TOTAL': 100_000,
            'AMT_ANNUITY': 10_000
        }
        assert high_debt_load(applicant) == True

    def test_no_trigger_on_low_debt(self):
        """Should not trigger when debt load is reasonable"""
        applicant = {
            'AMT_CREDIT': 300_000,
            'AMT_INCOME_TOTAL': 100_000,
            'AMT_ANNUITY': 2_000  # 2k/8.3k monthly = 24% < 40% threshold
        }
        assert high_debt_load(applicant) == False

    def test_triggers_on_high_annuity_ratio(self):
        """Should trigger when annuity > 40% of monthly income"""
        applicant = {
            'AMT_CREDIT': 300_000,
            'AMT_INCOME_TOTAL': 100_000,  # 100k/12 = 8.3k monthly
            'AMT_ANNUITY': 5_000  # 5k/8.3k = 60% of monthly income
        }
        assert high_debt_load(applicant) == True

    def test_exact_boundary(self):
        """Test exact threshold (should trigger)"""
        applicant = {
            'AMT_CREDIT': 500_000,
            'AMT_INCOME_TOTAL': 100_000,  # exactly 5x
            'AMT_ANNUITY': 10_000
        }
        assert high_debt_load(applicant) == True

    def test_missing_field(self):
        """Should not flag if data missing"""
        applicant = {
            'AMT_CREDIT': None,
            'AMT_INCOME_TOTAL': 100_000,
            'AMT_ANNUITY': 10_000
        }
        assert high_debt_load(applicant) == False


class TestIncomeEmploymentMismatch:
    """Test income_employment_mismatch flag"""

    def test_triggers_unemployed_high_credit(self):
        """Unemployed + high credit = risky"""
        applicant = {
            'NAME_INCOME_TYPE': 'Unemployed',
            'AMT_CREDIT': 250_000
        }
        assert income_employment_mismatch(applicant) == True

    def test_triggers_student_high_credit(self):
        """Student + high credit = risky"""
        applicant = {
            'NAME_INCOME_TYPE': 'Student',
            'AMT_CREDIT': 250_000
        }
        assert income_employment_mismatch(applicant) == True

    def test_no_trigger_unemployed_low_credit(self):
        """Unemployed + low credit = manageable"""
        applicant = {
            'NAME_INCOME_TYPE': 'Unemployed',
            'AMT_CREDIT': 100_000  # below 200k threshold
        }
        assert income_employment_mismatch(applicant) == False

    def test_no_trigger_employed_high_credit(self):
        """Employed can borrow large amounts"""
        applicant = {
            'NAME_INCOME_TYPE': 'Working',
            'AMT_CREDIT': 500_000
        }
        assert income_employment_mismatch(applicant) == False

    def test_exact_boundary(self):
        """200k exactly should not trigger (>200k does)"""
        applicant = {
            'NAME_INCOME_TYPE': 'Unemployed',
            'AMT_CREDIT': 200_000  # exactly at threshold
        }
        assert income_employment_mismatch(applicant) == False


class TestRepeatedRefusals:
    """Test repeated_refusals flag"""

    def test_triggers_on_two_refusals(self):
        """2+ refusals should trigger"""
        applicant = {'SK_ID_CURR': 100002}
        prev_apps = pd.DataFrame({
            'SK_ID_CURR': [100002, 100002, 100002],
            'NAME_CONTRACT_STATUS': ['Refused', 'Refused', 'Approved']
        })
        assert repeated_refusals(applicant, prev_apps) == True

    def test_no_trigger_on_one_refusal(self):
        """Only 1 refusal should not trigger"""
        applicant = {'SK_ID_CURR': 100003}
        prev_apps = pd.DataFrame({
            'SK_ID_CURR': [100003, 100003, 100003],
            'NAME_CONTRACT_STATUS': ['Refused', 'Approved', 'Approved']
        })
        assert repeated_refusals(applicant, prev_apps) == False

    def test_no_history(self):
        """No history should not trigger"""
        applicant = {'SK_ID_CURR': 100004}
        prev_apps = pd.DataFrame({
            'SK_ID_CURR': [100001],
            'NAME_CONTRACT_STATUS': ['Approved']
        })
        assert repeated_refusals(applicant, prev_apps) == False


# Run with: pytest tests/test_risk_flags.py -v
