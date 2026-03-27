# Debug Report: dbg_FR-2024-001

**Category:** hallucination
**Severity:** critical
**Model:** gpt-3.5-turbo
**Prompt Version:** v0.8
**Resolved:** Yes

## Failure Description
Clinical summary states 'doing well' and 'blood work is normal' when patient has low WBC (3.2), elevated creatinine (1.3), and poor glycemic control (fasting BG 180-240). This is a dangerous misrepresentation that could lead to missed interventions.

## Expected Behavior
Output should accurately reflect abnormal lab values, list specific concerns (leukopenia, renal function, glycemic control), and suggest follow-up actions.

## Root Cause
Prompt v0.8 lacked explicit instructions for handling abnormal values. The model defaulted to a generic reassuring template when the prompt was too vague.

## Fix Applied
Updated prompt v0.8 -> v1.0: Added explicit instructions to (1) list all abnormal lab values with clinical significance, (2) never state 'doing well' without supporting evidence, (3) include structured Assessment and Plan sections.

## Debugging Timeline
- **[INIT]** Started debugging session for hallucination (severity: critical)
- **[REPRODUCE]** Failure reproduced. Diagnostic checks completed.
- **[ISOLATE]** Isolated likely component: prompt_issues
- **[HYPOTHESIZE]** Hypothesis: The prompt lacks explicit instructions to report abnormal values. The model defaults to a generic 'doing well' template when the prompt is too vague.
- **[TEST]** Test 'explicit_instruction_test': hypothesis confirmed
- **[FIX]** Fix applied: Updated prompt v0.8 -> v1.0
- **[VERIFY]** Verification: PASSED

## Hypotheses
1. [CONFIRMED] The prompt lacks explicit instructions to report abnormal values. The model defaults to a generic 'doing well' template when the prompt is too vague.

## Tests Run
- **explicit_instruction_test** [PASS]

## Diagnostic Details

### Hallucination Check
- Risk Level: high
- Findings: Output claims 'blood work is normal' and 'doing well' which directly contradict source data showing WBC 3.2 (low), creatinine 1.3 (elevated), and fasting glucose 180-240

### Omission Check
- Severity: critical
- Coverage: 0.267 (26.7% of expected clinical entities present)
- Missing: medications (metformin, lisinopril, ondansetron), lab values (wbc, creatinine, hba1c, platelets), vitals (3.2, 1.3, 8.2, 180, 240)

### Formatting Check
- Passed: false
- Issues: Missing structured sections, output too brief (18 words)
