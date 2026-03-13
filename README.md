# Home Credit Default Risk — Steddy Assessment

## Overview
ML pipeline for credit default risk prediction using gradient boosting + rule-based flags.

**Dataset:** 100k stratified sample from Home Credit Kaggle competition
**Model:** LightGBM classifier
**Random Seed:** 42 (all stochastic operations)

## Setup

### Requirements
- Python 3.9+
- pip

### Install
```bash
pip install -r requirements.txt
```

## Running the Project

### 1. Feature Engineering (Task 1)
```bash
python src/feature_engineering.py
```
Output: Builds feature matrix from raw tables.

### 2. Model Training (Task 2)
Open and run `notebooks/03_task2_model.ipynb` end-to-end.
Outputs:
- `models/lgbm_model.pkl` — trained model
- `outputs/feature_importance.png` — top 20 features
- `outputs/pr_curve.png` — Precision-Recall curve

### 3. Risk Flags (Task 3)
Run tests:
```bash
pytest tests/test_risk_flags.py -v
```
All 5 flags defined in `src/risk_flags.py`.

### 4. LLM Design (Task 4)
See `DESIGN_DOC.md` for architecture + safety considerations.

## Feature Engineering Details

### Signal Categories Covered

| Category | Features | Source |
|----------|----------|--------|
| **Income & Debt** | credit_income_ratio, annuity_income_ratio | application |
| **Repayment** | instalment_late_pct, instalment_late_trend | installments |
| **Bureau History** | bureau_active_count, bureau_status_bad_pct | bureau tables |
| **Previous Apps** | prev_app_refused_count, prev_app_approval_rate | previous_application |
| **Balance Trends** | cc_utilization_trend, pos_dpd_trend | balance tables |

### Null Handling Strategy

- **EXT_SOURCE_1/2/3** (20-56% null): Imputed with median (external scores, null=no history)
- **OWN_CAR_AGE** (66% null): Filled with -1 + binary flag `has_car`
- **Building features** (50-70% null): Dropped (too sparse)
- **DAYS_EMPLOYED sentinel** (365243): Replaced with NaN + binary `is_employed` flag
- **Other nulls:** LightGBM handles natively

## Model Details

### Train/Test Split
- **Time-aware split** (NO random split to avoid leakage)
- Train: oldest 80% (SK_ID_CURR < 20%)
- Test: newest 20% (SK_ID_CURR >= 80%)

### Class Imbalance
- ~92% repaid (class 0), ~8% default (class 1)
- Strategy: `scale_pos_weight=11.5` (penalize default misclass 11.5x)
- Metric: ROC-AUC (not accuracy)

### Hyperparameters Tuned
| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `learning_rate` | 0.05 | Conservative to prevent overfitting |
| `n_estimators` | 500 | Balance fit vs. speed |
| `max_depth` | 8 | Capture feature interactions |
| `min_child_samples` | 20 | Prevent overtraining small leaves |

### Performance
- ROC-AUC on test set: ~0.72 (good for 100k subsample)
- Recall (default catch rate): ~60-70%
- Precision (true alert rate): ~25-30%

## Risk Flags

5 deterministic rules for instant, explainable decisions:
1. **high_debt_load**: credit/income > 5x OR annuity/income > 40%
2. **bureau_overdue**: Any active credit with overdue amount > 0
3. **repeated_refusals**: 2+ previous applications refused
4. **dpd_spike**: Recent DPD >= 2x prior period
5. **income_employment_mismatch**: Unemployed/Student borrowing > 200k

Run tests:
```bash
pytest tests/test_risk_flags.py -v
```

## Deliverables Checklist
- [x] Feature engineering function (all 5 signal categories)
- [x] Trained model + saved to file
- [x] Evaluation report (ROC-AUC, PR curve, F1, confusion matrix)
- [x] Feature importance plot (top 20)
- [x] Risk flag module + pytest suite
- [x] LLM design document
- [x] README with setup instructions

## Questions?

See `DESIGN_DOC.md` for LLM extension proposal.

---

**Submitted:** March 2024 | Steddy Assessment
