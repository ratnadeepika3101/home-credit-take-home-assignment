import pandas as pd
import numpy as np

RANDOM_SEED = 42

def engineer_base_features(df):
    """
    Engineer features from application_train.csv alone.

    Features created:
    1. age_years: Applicant age (convert DAYS_BIRTH to years)
    2. credit_income_ratio: Total debt / annual income (key leverage indicator)
    3. annuity_income_ratio: Monthly payment / monthly income
    4. loan_term_months: How many months to repay (credit / annuity)
    5. days_employed_years: Employment tenure
    6. employed_pct_of_life: Years employed / age
    7. is_employed: Whether DAYS_EMPLOYED != 365243 (sentinel for unemployed)
    8. ext_source_mean: Average of external credit scores

    Returns:
        df_features: Original df plus 8 new engineered columns

    IMPORTANT NULL HANDLING:
    - DAYS_EMPLOYED == 365243 is a SENTINEL (not actually -365243 days).
      This means the person is unemployed, pensioner, or student.
      We convert to NaN and create a flag is_employed instead.
    - EXT_SOURCE_1/2/3 have 20-56% nulls. These are external credit scores.
      We impute with median (safer than 0, which implies bad credit).
    """
    df = df.copy()

    # === Age ===
    # DAYS_BIRTH is negative (days before application date)
    # Convert to positive years
    df['age_years'] = abs(df['DAYS_BIRTH']) / 365.25
    print(f"age_years range: {df['age_years'].min():.1f} - {df['age_years'].max():.1f}")

    # === Income and Credit Ratios ===
    # These measure debt load — critical for default risk
    df['credit_income_ratio'] = df['AMT_CREDIT'] / df['AMT_INCOME_TOTAL']
    df['annuity_income_ratio'] = df['AMT_ANNUITY'] / df['AMT_INCOME_TOTAL']
    df['loan_term_months'] = df['AMT_CREDIT'] / df['AMT_ANNUITY']

    print(f"credit_income_ratio range: {df['credit_income_ratio'].min():.2f} - {df['credit_income_ratio'].max():.2f}")
    print(f"  (median: {df['credit_income_ratio'].median():.2f})")

    # === Employment ===
    # DAYS_EMPLOYED is negative (days since started job)
    # But 365243 is a sentinel meaning NOT employed
    df['days_employed_years'] = abs(df['DAYS_EMPLOYED']) / 365.25

    # Flag unemployed (sentinel value)
    df['is_employed'] = (df['DAYS_EMPLOYED'] != 365243).astype(int)

    # Replace sentinel with NaN so it's not used as literal value
    df.loc[df['DAYS_EMPLOYED'] == 365243, 'days_employed_years'] = np.nan

    print(f"is_employed: {df['is_employed'].value_counts()}")

    # Employment tenure as % of life (worked a long time?)
    df['employed_pct_of_life'] = (
        (abs(df['DAYS_EMPLOYED']) / 365.25) / df['age_years']
    ).fillna(0)

    # === External Credit Scores ===
    # Three external scores: EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3
    # These are strong predictors. Null means no external credit history.
    # Impute with median (more conservative than 0).
    ext_cols = ['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']
    for col in ext_cols:
        median_val = df[col].median()
        df[f'{col}_imputed'] = df[col].fillna(median_val)
        print(f"{col}: {df[col].isnull().sum():,} nulls ({df[col].isnull().sum()/len(df)*100:.1f}%)")

    # Mean of three sources
    df['ext_source_mean'] = df[['EXT_SOURCE_1_imputed', 'EXT_SOURCE_2_imputed', 'EXT_SOURCE_3_imputed']].mean(axis=1)

    # === Summary ===
    feature_cols = [
        'age_years', 'credit_income_ratio', 'annuity_income_ratio',
        'loan_term_months', 'days_employed_years', 'is_employed',
        'employed_pct_of_life', 'ext_source_mean'
    ]

    print(f"\nEngineered {len(feature_cols)} base features")
    print(df[feature_cols].describe())

    return df

def aggregate_installments(df, installments_df):
    """
    Aggregate repayment history into features.

    Key idea: installments_payments has MANY rows per person (one per payment).
    We summarize into single numbers per person (SK_ID_CURR).

    Features:
    - instalment_late_pct: % of payments made after due date
    - instalment_underpaid_pct: % of payments less than required amount
    - instalment_avg_days_late: How many days late on average?
    - instalment_late_3m_avg: Days late in RECENT 3 months (trend)
    - instalment_late_12m_avg: Days late in 12 months (baseline)
    - instalment_late_trend: 3m minus 12m (positive = getting worse)

    WHY trends matter:
    - Someone 6 months late but now on time: LOW RISK
    - Someone getting progressively later: HIGH RISK
    Single-month snapshots miss this deterioration.
    """
    print("Processing installments_payments...")
    install = installments_df.copy()

    # Calculate days late: DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT
    # Negative = early, positive = late
    install['days_late'] = (install['DAYS_ENTRY_PAYMENT'] - install['DAYS_INSTALMENT']).fillna(0)
    install['is_late'] = (install['days_late'] > 0).astype(int)
    install['is_underpaid'] = (install['AMT_PAYMENT'] < install['AMT_INSTALMENT']).astype(int)

    # Aggregate per person
    agg_dict = {
        'is_late': ['sum', 'count'],  # number late, total payments
        'is_underpaid': 'sum',
        'days_late': 'mean',  # average days late
    }

    install_agg = install.groupby('SK_ID_CURR').agg(agg_dict).reset_index()
    install_agg.columns = ['SK_ID_CURR', 'late_payments_count', 'total_payments', 'underpaid_count', 'avg_days_late']

    # Calculate percentages
    install_agg['instalment_late_pct'] = (
        install_agg['late_payments_count'] / install_agg['total_payments'] * 100
    ).fillna(0)
    install_agg['instalment_underpaid_pct'] = (
        install_agg['underpaid_count'] / install_agg['total_payments'] * 100
    ).fillna(0)
    install_agg['instalment_avg_days_late'] = install_agg['avg_days_late'].fillna(0)

    # Trend: last 3 months (~90 days) vs last 12 months (~365 days)
    # DAYS_INSTALMENT is negative (days before application). More recent = closer to 0.
    install_3m = install[install['DAYS_INSTALMENT'] >= -90].groupby('SK_ID_CURR')['days_late'].mean()
    install_12m = install[install['DAYS_INSTALMENT'] >= -365].groupby('SK_ID_CURR')['days_late'].mean()

    install_agg['instalment_late_3m_avg'] = install_agg['SK_ID_CURR'].map(install_3m).fillna(0)
    install_agg['instalment_late_12m_avg'] = install_agg['SK_ID_CURR'].map(install_12m).fillna(0)
    install_agg['instalment_late_trend'] = (
        install_agg['instalment_late_3m_avg'] - install_agg['instalment_late_12m_avg']
    )

    # Keep only these features
    features = [
        'SK_ID_CURR',
        'instalment_late_pct',
        'instalment_underpaid_pct',
        'instalment_avg_days_late',
        'instalment_late_3m_avg',
        'instalment_late_12m_avg',
        'instalment_late_trend'
    ]

    install_agg = install_agg[features]

    # Merge back to main df
    df = df.merge(install_agg, on='SK_ID_CURR', how='left')

    print(f"Merged installment features: {len(features) - 1} new columns")
    print(df[features[1:]].describe())

    return df


def aggregate_bureau(df, bureau_df, bureau_balance_df):
    """
    Aggregate credit bureau history into features.

    Key idea: bureau_df has info on OTHER credits (non-Home Credit).
    bureau_balance_df has MONTHLY STATUS for each bureau credit.

    We want:
    - How many active credits?
    - Total debt owed elsewhere?
    - Any overdue amounts?
    - Status history (any months with days-past-due)?
    """
    print("Processing bureau.csv and bureau_balance.csv...")
    bureau = bureau_df.copy()
    bureau_balance = bureau_balance_df.copy()

    # === From bureau.csv ===
    # Count active credits, sum of debt, sum of overdue
    bureau_agg = bureau.groupby('SK_ID_CURR').agg({
        'CREDIT_ACTIVE': lambda x: (x == 'Active').sum(),  # active_count
        'AMT_CREDIT_SUM': 'sum',                           # total debt
        'AMT_CREDIT_SUM_OVERDUE': 'sum',                   # total overdue
        'SK_ID_BUREAU': 'count'                            # total credits
    }).reset_index()

    bureau_agg.columns = ['SK_ID_CURR', 'bureau_active_count', 'bureau_total_debt',
                          'bureau_total_overdue', 'bureau_total_credits']

    # Any overdue?
    bureau_agg['bureau_any_overdue'] = (bureau_agg['bureau_total_overdue'] > 0).astype(int)

    # === From bureau_balance.csv ===
    # STATUS codes: C=closed, X=unknown, 0=no DPD, 1-5=DPD (Days Past Due)
    bureau_balance['has_dpd'] = bureau_balance['STATUS'].isin(['1', '2', '3', '4', '5']).astype(int)

    balance_agg = bureau_balance.groupby('SK_ID_BUREAU').agg(
        dpd_months=('has_dpd', 'sum'),
        total_status_months=('has_dpd', 'count')
    ).reset_index()
    balance_agg['status_bad_pct'] = (
        balance_agg['dpd_months'] / balance_agg['total_status_months'] * 100
    ).fillna(0)

    # Merge back to bureau
    bureau = bureau.merge(balance_agg[['SK_ID_BUREAU', 'status_bad_pct']],
                          on='SK_ID_BUREAU', how='left')

    # Summarize per person
    bureau_final = bureau.groupby('SK_ID_CURR').agg(
        bureau_status_bad_pct=('status_bad_pct', 'mean')
    ).reset_index()

    # === Merge everything ===
    bureau_agg = bureau_agg.merge(bureau_final, on='SK_ID_CURR', how='left')

    # Fill NaN (person with no bureau history)
    for col in bureau_agg.columns:
        if col != 'SK_ID_CURR':
            bureau_agg[col] = bureau_agg[col].fillna(0)

    # Merge to main df
    df = df.merge(bureau_agg, on='SK_ID_CURR', how='left')

    print(f"Merged bureau features:")
    print(bureau_agg.describe())

    return df


def aggregate_previous_applications(df, prev_app_df):
    """
    Aggregate previous Home Credit applications.

    Features:
    - prev_app_count: How many times applied before?
    - prev_app_approved_count: How many approved?
    - prev_app_refused_count: How many refused?
    - prev_app_approval_rate: Approved / total
    - prev_app_credit_avg: Average credit amount requested
    """
    print("Processing previous_application.csv...")
    prev_app = prev_app_df.copy()

    # Count by status
    prev_agg = prev_app.groupby('SK_ID_CURR').agg({
        'SK_ID_PREV': 'count',                                        # total applications
        'NAME_CONTRACT_STATUS': lambda x: (x == 'Approved').sum(),   # approved count
    }).reset_index()
    prev_agg.columns = ['SK_ID_CURR', 'prev_app_count', 'prev_app_approved_count']

    # Refused count
    refused = (prev_app[prev_app['NAME_CONTRACT_STATUS'] == 'Refused']
               .groupby('SK_ID_CURR').size()
               .reset_index(name='prev_app_refused_count'))
    prev_agg = prev_agg.merge(refused, on='SK_ID_CURR', how='left')
    prev_agg['prev_app_refused_count'] = prev_agg['prev_app_refused_count'].fillna(0)

    # Approval rate
    prev_agg['prev_app_approval_rate'] = (
        prev_agg['prev_app_approved_count'] / prev_agg['prev_app_count']
    )

    # Average credit requested
    avg_credit = prev_app.groupby('SK_ID_CURR')['AMT_CREDIT'].mean().reset_index()
    avg_credit.columns = ['SK_ID_CURR', 'prev_app_credit_avg']
    prev_agg = prev_agg.merge(avg_credit, on='SK_ID_CURR', how='left')

    # Merge to main
    df = df.merge(prev_agg, on='SK_ID_CURR', how='left')

    # Fill NaN (no previous applications)
    for col in prev_agg.columns:
        if col != 'SK_ID_CURR':
            df[col] = df[col].fillna(0)

    print(f"Merged previous application features:")
    print(prev_agg.describe())

    return df


def aggregate_balance(df, cc_balance_df, pos_balance_df):
    """
    Aggregate recent balance trends.

    For credit cards:
    - Utilization: balance / credit limit
    - Trend: recent vs older

    For POS/cash:
    - Days past due trends
    """
    print("Processing credit_card_balance.csv and POS_CASH_balance.csv...")
    cc = cc_balance_df.copy()
    pos = pos_balance_df.copy()

    # === Credit Card ===
    cc['utilization'] = cc['AMT_BALANCE'] / cc['AMT_CREDIT_LIMIT_ACTUAL']
    cc['utilization'] = cc['utilization'].replace([np.inf, -np.inf], np.nan).fillna(0)

    # Average utilization
    cc_agg = cc.groupby('SK_ID_CURR').agg({
        'utilization': 'mean'
    }).reset_index()
    cc_agg.columns = ['SK_ID_CURR', 'cc_utilization_avg']

    # Recent (3m) vs older (12m) utilization
    cc_3m = cc[cc['MONTHS_BALANCE'] >= -3].groupby('SK_ID_CURR')['utilization'].mean().reset_index()
    cc_3m.columns = ['SK_ID_CURR', 'cc_utilization_3m']
    cc_12m = cc[cc['MONTHS_BALANCE'] >= -12].groupby('SK_ID_CURR')['utilization'].mean().reset_index()
    cc_12m.columns = ['SK_ID_CURR', 'cc_utilization_12m']

    cc_agg = cc_agg.merge(cc_3m, on='SK_ID_CURR', how='left')
    cc_agg = cc_agg.merge(cc_12m, on='SK_ID_CURR', how='left')
    cc_agg['cc_utilization_trend'] = cc_agg['cc_utilization_3m'] - cc_agg['cc_utilization_12m']

    # DPD for credit card
    cc_dpd = cc.groupby('SK_ID_CURR')['SK_DPD'].mean().reset_index()
    cc_dpd.columns = ['SK_ID_CURR', 'cc_dpd_avg']
    cc_agg = cc_agg.merge(cc_dpd, on='SK_ID_CURR', how='left')

    # === POS Cash ===
    pos_agg = pos.groupby('SK_ID_CURR').agg({
        'SK_DPD': 'mean'
    }).reset_index()
    pos_agg.columns = ['SK_ID_CURR', 'pos_dpd_avg']

    # Recent trends
    pos_3m = pos[pos['MONTHS_BALANCE'] >= -3].groupby('SK_ID_CURR')['SK_DPD'].mean().reset_index()
    pos_3m.columns = ['SK_ID_CURR', 'pos_dpd_3m']
    pos_12m = pos[pos['MONTHS_BALANCE'] >= -12].groupby('SK_ID_CURR')['SK_DPD'].mean().reset_index()
    pos_12m.columns = ['SK_ID_CURR', 'pos_dpd_12m']

    pos_agg = pos_agg.merge(pos_3m, on='SK_ID_CURR', how='left')
    pos_agg = pos_agg.merge(pos_12m, on='SK_ID_CURR', how='left')
    pos_agg['pos_dpd_trend'] = pos_agg['pos_dpd_3m'] - pos_agg['pos_dpd_12m']

    # === Merge both ===
    balance_agg = cc_agg.merge(pos_agg, on='SK_ID_CURR', how='outer')
    balance_agg = balance_agg.fillna(0)

    # Merge to main
    df = df.merge(balance_agg, on='SK_ID_CURR', how='left')

    print(f"Merged balance features:")
    print(balance_agg.describe())

    return df


def build_feature_matrix(app_sample_df, installments_df, bureau_df, bureau_balance_df,
                         prev_app_df, cc_balance_df, pos_balance_df):
    """
    Master function: creates full feature matrix.

    Input: Raw sampled application data + supplementary tables
    Output: One row per applicant, with all engineered features
    """
    print("="*60)
    print("BUILDING FEATURE MATRIX")
    print("="*60)

    df = app_sample_df.copy()

    print(f"\n[1] Base features...")
    df = engineer_base_features(df)

    print(f"\n[2] Installment (repayment) features...")
    df = aggregate_installments(df, installments_df)

    print(f"\n[3] Bureau (credit history) features...")
    df = aggregate_bureau(df, bureau_df, bureau_balance_df)

    print(f"\n[4] Previous application features...")
    df = aggregate_previous_applications(df, prev_app_df)

    print(f"\n[5] Balance (credit card + POS) features...")
    df = aggregate_balance(df, cc_balance_df, pos_balance_df)

    print(f"\n" + "="*60)
    print(f"FINAL FEATURE MATRIX")
    print(f"Shape: {df.shape}")
    print(f"="*60)

    feature_cols = [col for col in df.columns if col not in ['SK_ID_CURR', 'TARGET', 'DAYS_BIRTH', 'DAYS_EMPLOYED']]

    print(f"\nFeatures created: {len(feature_cols)}")
    print(f"Columns: {feature_cols[:20]}...")  # first 20

    return df


if __name__ == '__main__':
    print("Loading all data...")
    app = pd.read_csv('data/application_train.csv').sample(n=100_000, random_state=42)
    install = pd.read_csv('data/installments_payments.csv')
    bureau = pd.read_csv('data/bureau.csv')
    bureau_bal = pd.read_csv('data/bureau_balance.csv')
    prev_app = pd.read_csv('data/previous_application.csv')
    cc_bal = pd.read_csv('data/credit_card_balance.csv')
    pos_bal = pd.read_csv('data/POS_CASH_balance.csv')

    df_features = build_feature_matrix(app, install, bureau, bureau_bal, prev_app, cc_bal, pos_bal)
    print("\nSuccess! Feature matrix ready for modeling.")
    print(df_features[['SK_ID_CURR', 'TARGET', 'age_years', 'credit_income_ratio']].head())
