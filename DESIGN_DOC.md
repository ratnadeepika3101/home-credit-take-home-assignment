# LLM Extension: Natural Language Underwriting Narratives

## Overview
This document proposes extending the risk scoring pipeline with an LLM layer that generates
plain-English underwriting narratives — explanations of default risk for non-technical underwriters.

Instead of just showing a risk score and flags, the underwriter sees:
> "This applicant presents **moderate risk** due to high debt load (credit 5.2x income)
> and recent payment delays on external credits. However, strong external credit score
> (top 10%) and stable employment suggest manageable risk with careful monitoring."

---

## 1. Architecture

**Input Pipeline:**
1. Applicant data: features (age, credit ratios, employment) + risk score + flags
2. Template selection: Which narrative template fits this profile?
3. LLM prompt construction: Insert applicant data into template
4. LLM call: Send prompt to Claude or GPT-4, get narrative
5. Validation: Check no hallucinations, PII stripped, facts match data
6. Output: Narrative stored with audit trail

**Data Flow Diagram:**
```
Raw Features → Risk Flags → Risk Score
                    ↓
         LLM Narrative Generator
                    ↓
    Narrative + Citations (which features drove it)
                    ↓
            Stored in Database
         (with traceability back to features)
```

**Example Prompt Template:**
```
You are an expert credit underwriter. Generate a 100-150 word narrative for this loan application.

Applicant Profile:
- Age: {age} years
- Income: {income:,.0f} / year
- Credit Requested: {credit:,.0f}
- Debt-to-Income Ratio: {debt_ratio:.2f}x
- Employment: {employment_status}, {employment_years} years
- Payment History: {instalment_late_pct:.1f}% late payments (last 3m: {instalment_late_3m_avg:.1f}% late)
- External Credit Score: {ext_source_mean:.2f} (0-1 scale)
- Previous Applications: {prev_app_count} total, {prev_app_approval_rate:.0%} approval rate

Risk Flags Triggered:
{risk_flags_list}

Generate a concise narrative assessing default risk (low/moderate/high) with 2-3 key reasons.
Format: "This applicant presents [RISK_LEVEL] risk due to [REASONS]. [MITIGATING FACTORS]."
```

---

## 2. Prompting vs. Fine-Tuning

**Recommendation: Start with Prompting**

**Why Prompting (Not Fine-Tuning):**
- Limited labeled narrative examples (maybe 50-200 hand-written examples)
- Fine-tuning requires 1000s+ of examples to be effective
- Fine-tuning has infrastructure overhead (training, versioning, serving)
- Prompting is faster to iterate, easier to fix issues (change prompt, not model)

**Approach:**
1. **Week 1-2:** Few-shot prompting
   - Use 5-10 labeled narrative examples in the prompt
   - Tell model "here are examples of good narratives"
   - Iterate on prompt wording based on underwriter feedback

2. **Month 1-2:** Prompt engineering
   - Add domain-specific instructions: "focus on most recent payment patterns"
   - Include explicit constraints: "never invent numbers not in input"
   - Add verification function: check narrative mentions only real features

3. **Month 3+:** If volume high and quality issues persist, consider fine-tuning
   - Collect 500+ labeled narratives from underwriters
   - Fine-tune on Claude or OpenAI models
   - Deploy with strict output validation

---

## 3. Dataset Construction

**Input → Output Pairs:**

```
Input:
{
  "SK_ID_CURR": 100002,
  "age_years": 45,
  "AMT_INCOME_TOTAL": 200000,
  "AMT_CREDIT": 500000,
  "credit_income_ratio": 2.5,
  "annuity_income_ratio": 0.18,
  "days_employed_years": 15,
  "is_employed": 1,
  "ext_source_mean": 0.62,
  "instalment_late_pct": 2.1,
  "instalment_late_3m_avg": 0,
  "bureau_active_count": 1,
  "bureau_total_overdue": 0,
  "risk_score": 0.35,
  "flags_triggered": ["none"],
  "TARGET": 0  # (repaid, no problems)
}

Output (Narrative):
"This applicant presents LOW RISK. At 45 years old with stable employment (15 years)
and reasonable debt load (2.5x income), this applicant demonstrates reliable
repayment behavior. External credit score is strong (62nd percentile).
No payment delays in payment history. Approved applications."
```

**Dataset Construction Process:**

1. **Extract real applicant profiles:**
   - Sample 100 loan defaults, 100 successful repayments from test set
   - Include their actual features and final outcomes

2. **Handwrite 50 narratives:**
   - Underwriter reviews each profile
   - Writes 100-150 word explanation for why they approve/reject
   - Captures: risk level, key factors, mitigation strategies

3. **Format as examples:**
   - Store as JSON: [{input: {...}, output: "narrative..."}, ...]
   - Use 5-10 best examples in few-shot prompt
   - Use remaining 40-45 as validation (do model narratives match quality?)

4. **Quality criteria for examples:**
   - Narrative must be factually accurate (numbers match input)
   - Must mention 2-3 key features, not all features
   - Must have clear risk assessment (low/moderate/high)
   - No jargon/acronyms (non-technical for underwriters)

---

## 4. Evaluation

**How to Measure Narrative Quality (Beyond ROUGE/BLEU):**

1. **Factual Consistency Check:**
   - Parse narrative for dollar amounts
   - Verify against input (e.g., "applicant borrowed 500k" ↔ input shows 500k)
   - Reject narrative if numbers don't match (hallucination detection)

2. **Human Rubric (Underwriter Review):**
   - Clarity (1-5): Is explanation understandable?
   - Accuracy (1-5): Does it match the risk profile?
   - Completeness (1-5): Are key factors mentioned?
   - Actionability (1-5): Would you use this for decision?
   - Target: Average 4/5 across rubric

3. **Feature Attribution:**
   - Check: Does narrative mention the top 3 features by importance?
   - Expected: If credit_income_ratio is #1 important feature, it should be mentioned

4. **Coverage Metrics:**
   - Risk level explicitly stated (low/moderate/high)? Yes/No
   - Number of reasons mentioned: 2-3 (good), 1 (thin), 4+ (verbose)
   - PII present: 0 (no names, IDs, addresses)

**Success Criteria:**
- Factual accuracy: 100% (zero hallucinations)
- Underwriter rubric: 4+ / 5 average
- Feature attribution: 80%+ mention top 3 features
- PII: 0 instances in 100 generated narratives

---

## 5. Concrete Failure Mode & Mitigation

**Failure Mode: Hallucinated Dollar Amounts**

Scenario:
- Input: `"AMT_CREDIT": 300000`
- Generated Narrative: "The applicant requested a $500,000 loan..."
- Consequence: Underwriter misled, wrong decision

**Root Cause:**
- LLM trained on internet text where facts often wrong
- No constraint during generation to check input
- Model can "invent" plausible-sounding details

**Mitigation Strategies:**

1. **Prompt Instruction (Easiest):**
   ```
   CRITICAL: You may only use numbers that appear in the Input data below.
   If a number is not in Input, you MUST NOT mention it.
   Do not estimate or infer amounts not explicitly provided.
   ```

2. **Output Validation (Robust):**
   ```python
   def validate_narrative(narrative: str, input_features: dict) -> bool:
       """Check narrative mentions only real input numbers"""
       # Extract all dollar amounts from narrative
       amounts = re.findall(r'\$[\d,]+', narrative)

       # Verify each exists in input
       input_amounts = {
           'AMT_INCOME_TOTAL': input_features.get('AMT_INCOME_TOTAL'),
           'AMT_CREDIT': input_features.get('AMT_CREDIT'),
           ...
       }

       for amount_str in amounts:
           amount = int(amount_str.replace('$','').replace(',',''))
           # Allow 10% tolerance for rounding
           if not any(abs(amount - v) < v*0.1 for v in input_amounts.values()):
               return False  # Hallucination detected
       return True

   # Usage:
   if not validate_narrative(output_narrative, input_features):
       raise ValueError("Hallucinated numbers detected. Regenerate with constraints.")
   ```

3. **System Prompt Hardening:**
   - Use Claude model with stricter system prompt
   - Use function calling to return structured output (risk_level, reasons, etc)
   - Parse from structured output, build narrative from template

4. **Human-in-the-Loop:**
   - Flag narratives for human review if validation fails
   - Underwriter can correct before storage

---

## 6. Safety & Compliance

### Hallucination Mitigation (Addressed Above)

### PII Privacy

**Risk:** Narrative stored in database contains applicant name, address, SSN

**Mitigation:**
```python
def strip_pii(input_features: dict) -> dict:
    """Remove PII before sending to LLM"""
    pii_fields = [
        'NAME_CONTRACT_TYPE', 'CODE_GENDER', 'NAME_TYPE_SUITE',
        'NAME_INCOME_TYPE', 'NAME_EDUCATION_TYPE', 'NAME_FAMILY_STATUS',
        'NAME_HOUSING_TYPE', 'ORGANIZATION_TYPE'
    ]
    # Keep numeric features, drop names/categorical that might reveal identity
    return {k: v for k, v in input_features.items() if k not in pii_fields}

def anonymize_narrative(narrative: str, sk_id: int) -> str:
    """Remove applicant identifier from stored narrative"""
    # Store as: "Applicant [REDACTED]: This applicant presents..."
    return f"Applicant [ID: {sk_id}]: {narrative.replace(sk_id, '[REDACTED]')}"
```

**Compliance:**
- GDPR: Don't store PII in narratives
- Fair Lending: Narrative must not mention protected characteristics (gender, race, age directly)
  - OK: "45 years old with stable employment"
  - NOT OK: "Male applicant from minority neighborhood"

### Auditability & Traceability

**Requirement:** Underwriter must be able to see exactly which features drove the narrative.

**Implementation:**

```python
def generate_narrative_with_tracing(features: dict, risk_score: float, flags: list):
    """Generate narrative + return citation map"""

    # Call LLM
    narrative = call_llm(features, risk_score, flags)

    # Build citation map: which input field influenced which narrative sentence?
    citations = {
        "risk_level": risk_score,
        "key_drivers": [
            {"feature": "credit_income_ratio", "value": features['credit_income_ratio'],
             "importance": "primary"},
            {"feature": "ext_source_mean", "value": features['ext_source_mean'],
             "importance": "secondary"}
        ],
        "triggered_flags": flags,
        "model_version": "gpt-4-turbo-2024-01",
        "timestamp": datetime.now().isoformat()
    }

    return {
        "narrative": narrative,
        "citations": citations,
        "input_hash": hash(features)  # Verify input not modified after
    }

# Stored in DB as:
{
    "SK_ID_CURR": 100002,
    "narrative": "This applicant...",
    "citations": {...},
    "created_at": "2024-03-13T10:23:00Z"
}

# Underwriter can click "Why?" and see:
# - Credit-to-income ratio drove the narrative (primary)
# - External score was secondary consideration
# - These specific numbers: input vs. narrative match
```

---

## Implementation Roadmap

**Week 1:** Few-shot prompting prototype
- Write 5 best examples from hand-labeled narratives
- Test on 50 test applicants
- Get underwriter feedback

**Week 2-3:** Prompt engineering + validation
- Iterate prompt based on feedback
- Add factual consistency checks (no hallucinations)
- Add PII stripping

**Month 2:** Integration with pipeline
- Connect to risk scoring model output
- Build citation system
- Deploy to staging

**Month 3+:** Fine-tuning (if needed)
- Collect 500+ labeled narratives from production
- Train Claude fine-tune or OpenAI model
- A/B test fine-tuned vs. prompted model

---

## Conclusion

Prompting is the right starting point for this use case: it's fast, interpretable,
and safe. The key risks (hallucination, PII, auditability) are mitigated through
prompt engineering, validation functions, and traceability logging.

As volume grows and quality issues emerge (if any), fine-tuning becomes viable.
