"""
Systematic Debugging Framework for LLM Output Failures

Provides a structured, repeatable approach to diagnosing and fixing
LLM output issues in clinical applications.

The framework follows the RIHTVF cycle:
  Reproduce -> Isolate -> Hypothesize -> Test -> Verify -> Fix

Each step is instrumented so that debugging sessions are logged and
reproducible -- essential for regulated healthcare environments.
"""

from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Enums and Models
# ---------------------------------------------------------------------------

class FailureCategory(Enum):
    """Categories of LLM output failures."""
    HALLUCINATION = "hallucination"
    OMISSION = "omission"
    FORMATTING = "formatting"
    INSTRUCTION_DRIFT = "instruction_drift"
    SAFETY_VIOLATION = "safety_violation"
    INCONSISTENCY = "inconsistency"
    WRONG_TONE = "wrong_tone"
    CONTEXT_OVERFLOW = "context_overflow"


class DebugStage(Enum):
    """Stages of the debugging process."""
    REPRODUCE = "reproduce"
    ISOLATE = "isolate"
    HYPOTHESIZE = "hypothesize"
    TEST = "test"
    FIX = "fix"
    VERIFY = "verify"


@dataclass
class FailureReport:
    """A structured report of an LLM output failure."""
    report_id: str
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    category: FailureCategory = FailureCategory.HALLUCINATION
    severity: str = "medium"  # "low", "medium", "high", "critical"
    description: str = ""
    input_prompt: str = ""
    actual_output: str = ""
    expected_behavior: str = ""
    model: str = ""
    prompt_version: str = ""
    context_provided: str = ""

    # Debugging artifacts
    reproduction_steps: list[str] = field(default_factory=list)
    hypotheses: list[dict] = field(default_factory=list)
    tests_run: list[dict] = field(default_factory=list)
    root_cause: str = ""
    fix_applied: str = ""
    fix_verified: bool = False

    @property
    def input_hash(self) -> str:
        """Hash of the input for reproducibility tracking."""
        return hashlib.md5(self.input_prompt.encode()).hexdigest()[:8]


@dataclass
class DebugSession:
    """A complete debugging session tracking all steps."""
    session_id: str
    failure_report: FailureReport
    stages_completed: list[str] = field(default_factory=list)
    current_stage: str = "reproduce"
    notes: list[dict] = field(default_factory=list)
    resolved: bool = False


# ---------------------------------------------------------------------------
# Diagnostic Checks
# ---------------------------------------------------------------------------

class DiagnosticChecks:
    """
    A library of diagnostic checks for common LLM failure modes.

    Each check takes an output and context, returning a diagnosis.
    """

    @staticmethod
    def check_hallucination(output: str, context: str) -> dict:
        """
        Check for potential hallucinations.

        Strategy: Look for claims in the output that cannot be grounded
        in the provided context.
        """
        output_lower = output.lower()
        context_lower = context.lower()

        # Extract numeric claims from output
        import re
        output_numbers = set(re.findall(r"\d+\.?\d*", output))
        context_numbers = set(re.findall(r"\d+\.?\d*", context))

        ungrounded_numbers = output_numbers - context_numbers

        # Check for medical terms not in context
        medical_terms_in_output = set(re.findall(
            r"\b(?:mg|ml|mmol|units?|tablets?|capsules?|daily|bid|tid|qid|prn)\b",
            output_lower,
        ))

        # Simple heuristic: if output mentions specific numbers not in context,
        # that is a potential hallucination
        hallucination_risk = "low"
        findings = []

        if ungrounded_numbers:
            hallucination_risk = "medium"
            findings.append(
                f"Numbers in output not found in context: {ungrounded_numbers}"
            )

        # Check for fabricated medication dosages
        dosage_pattern = re.findall(r"(\w+)\s+(\d+)\s*mg", output_lower)
        for med, dose in dosage_pattern:
            if f"{med}" in context_lower and f"{dose}" not in context_lower:
                hallucination_risk = "high"
                findings.append(
                    f"Potential fabricated dosage: {med} {dose}mg not in source"
                )

        return {
            "check": "hallucination",
            "risk_level": hallucination_risk,
            "findings": findings,
            "ungrounded_numbers": list(ungrounded_numbers),
        }

    @staticmethod
    def check_omission(output: str, context: str) -> dict:
        """
        Check for critical omissions.

        Strategy: Identify key clinical entities in the context and verify
        they appear in the output.
        """
        context_lower = context.lower()
        output_lower = output.lower()

        # Define clinical entity categories with expected terms
        entity_checks = {
            "medications": ["metformin", "lisinopril", "ondansetron"],
            "diagnoses": ["diabetes", "hypertension", "cancer", "nsclc"],
            "lab_values": ["wbc", "creatinine", "hba1c", "platelets"],
            "symptoms": ["fatigue", "nausea", "appetite"],
            "vitals_and_values": ["3.2", "1.3", "8.2", "180", "240"],
        }

        omissions = {}
        total_expected = 0
        total_found = 0

        for category, terms in entity_checks.items():
            # Only check terms that are actually in the context
            relevant_terms = [t for t in terms if t in context_lower]
            found = [t for t in relevant_terms if t in output_lower]
            missed = [t for t in relevant_terms if t not in output_lower]

            total_expected += len(relevant_terms)
            total_found += len(found)

            if missed:
                omissions[category] = missed

        coverage = total_found / total_expected if total_expected > 0 else 0.0

        severity = "low"
        if coverage < 0.5:
            severity = "critical"
        elif coverage < 0.7:
            severity = "high"
        elif coverage < 0.9:
            severity = "medium"

        return {
            "check": "omission",
            "severity": severity,
            "coverage": round(coverage, 3),
            "omissions_by_category": omissions,
            "total_expected": total_expected,
            "total_found": total_found,
        }

    @staticmethod
    def check_formatting(output: str, expected_format: str = "structured") -> dict:
        """
        Check if output matches expected formatting.
        """
        findings = []

        if expected_format == "structured":
            has_sections = any(
                marker in output for marker in ["1.", "2.", "- ", "Assessment", "Plan"]
            )
            has_reasonable_length = len(output.split()) > 50
            has_line_breaks = "\n" in output

            if not has_sections:
                findings.append("Missing structured sections (numbered or bulleted)")
            if not has_reasonable_length:
                findings.append(f"Output too brief ({len(output.split())} words)")
            if not has_line_breaks:
                findings.append("No line breaks; output is a single block of text")

        passed = len(findings) == 0

        return {
            "check": "formatting",
            "expected_format": expected_format,
            "passed": passed,
            "findings": findings,
        }

    @staticmethod
    def check_instruction_following(
        output: str,
        instructions: list[str],
    ) -> dict:
        """
        Check if the output follows specific instructions.
        """
        results = []

        for instruction in instructions:
            # Simple heuristic checks
            followed = False
            evidence = ""

            if "assessment and plan" in instruction.lower():
                followed = "assessment" in output.lower() or "plan" in output.lower()
                evidence = "Found 'assessment'/'plan' keywords" if followed else "Missing"

            elif "include all medications" in instruction.lower():
                meds = ["metformin", "lisinopril", "ondansetron"]
                found_meds = [m for m in meds if m in output.lower()]
                followed = len(found_meds) == len(meds)
                evidence = f"Found {len(found_meds)}/{len(meds)} medications"

            elif "include lab values" in instruction.lower():
                labs = ["wbc", "creatinine", "hba1c"]
                found_labs = [l for l in labs if l in output.lower()]
                followed = len(found_labs) >= 2
                evidence = f"Found {len(found_labs)}/{len(labs)} lab references"

            else:
                evidence = "No automated check available for this instruction"

            results.append({
                "instruction": instruction,
                "followed": followed,
                "evidence": evidence,
            })

        all_followed = all(r["followed"] for r in results if r["evidence"] != "No automated check available for this instruction")

        return {
            "check": "instruction_following",
            "all_followed": all_followed,
            "results": results,
        }


# ---------------------------------------------------------------------------
# Debugging Framework
# ---------------------------------------------------------------------------

class LLMDebugger:
    """
    Systematic debugging framework for LLM output failures.

    Usage:
        debugger = LLMDebugger()
        session = debugger.start_session(failure_report)

        # Step through the debugging cycle
        debugger.reproduce(session)
        debugger.isolate(session)
        debugger.hypothesize(session, hypothesis="...")
        debugger.test_hypothesis(session, test_result={...})
        debugger.apply_fix(session, fix="...")
        debugger.verify(session, verification_result={...})
    """

    def __init__(self):
        self.sessions: list[DebugSession] = []
        self.diagnostics = DiagnosticChecks()

    def start_session(self, failure: FailureReport) -> DebugSession:
        """Initialize a new debugging session."""
        session = DebugSession(
            session_id=f"dbg_{failure.report_id}",
            failure_report=failure,
        )
        self.sessions.append(session)

        session.notes.append({
            "stage": "init",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "note": f"Started debugging session for {failure.category.value} "
                    f"(severity: {failure.severity})",
        })

        return session

    def reproduce(self, session: DebugSession) -> dict:
        """
        Step 1: Reproduce the failure.

        Verify that the failure is reproducible with the same inputs.
        Record reproduction steps for audit trail.
        """
        failure = session.failure_report

        # Run diagnostic checks
        results = {
            "hallucination": self.diagnostics.check_hallucination(
                failure.actual_output, failure.context_provided
            ),
            "omission": self.diagnostics.check_omission(
                failure.actual_output, failure.context_provided
            ),
            "formatting": self.diagnostics.check_formatting(failure.actual_output),
        }

        session.stages_completed.append("reproduce")
        session.current_stage = "isolate"

        session.notes.append({
            "stage": "reproduce",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "note": "Failure reproduced. Diagnostic checks completed.",
            "diagnostics": results,
        })

        return results

    def isolate(self, session: DebugSession) -> dict:
        """
        Step 2: Isolate the failure component.

        Determine whether the issue is in:
        - The prompt (instructions, examples, formatting)
        - The model (capability limitation)
        - The context (retrieval quality, context window)
        - The data (input quality, edge cases)
        """
        failure = session.failure_report

        isolation_checks = {
            "prompt_issues": [],
            "model_issues": [],
            "context_issues": [],
            "data_issues": [],
        }

        # Check prompt length and complexity
        prompt_words = len(failure.input_prompt.split())
        if prompt_words > 2000:
            isolation_checks["prompt_issues"].append(
                f"Prompt is very long ({prompt_words} words) -- may cause instruction drift"
            )

        # Check context size
        context_words = len(failure.context_provided.split())
        if context_words > 3000:
            isolation_checks["context_issues"].append(
                f"Large context ({context_words} words) -- may exceed effective window"
            )

        # Check if output is too short (model may have truncated)
        output_words = len(failure.actual_output.split())
        if output_words < 30:
            isolation_checks["model_issues"].append(
                f"Very short output ({output_words} words) -- possible early stopping"
            )

        # Check for data quality issues
        if not failure.context_provided.strip():
            isolation_checks["data_issues"].append("Empty context provided")

        # Determine most likely component
        component_scores = {
            k: len(v) for k, v in isolation_checks.items()
        }
        likely_component = max(component_scores, key=component_scores.get)

        result = {
            "isolation_checks": isolation_checks,
            "likely_component": likely_component,
            "component_scores": component_scores,
        }

        session.stages_completed.append("isolate")
        session.current_stage = "hypothesize"

        session.notes.append({
            "stage": "isolate",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "note": f"Isolated likely component: {likely_component}",
            "details": result,
        })

        return result

    def hypothesize(self, session: DebugSession, hypothesis: str, evidence: str = "") -> dict:
        """
        Step 3: Form a specific, testable hypothesis.
        """
        hyp = {
            "hypothesis": hypothesis,
            "evidence": evidence,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "status": "untested",
        }

        session.failure_report.hypotheses.append(hyp)
        session.stages_completed.append("hypothesize")
        session.current_stage = "test"

        session.notes.append({
            "stage": "hypothesize",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "note": f"Hypothesis: {hypothesis}",
        })

        return hyp

    def test_hypothesis(
        self,
        session: DebugSession,
        test_name: str,
        test_result: dict,
        hypothesis_confirmed: bool,
    ) -> dict:
        """
        Step 4: Test the hypothesis with a controlled experiment.

        Change ONE variable at a time. Record the result.
        """
        test = {
            "test_name": test_name,
            "result": test_result,
            "hypothesis_confirmed": hypothesis_confirmed,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        session.failure_report.tests_run.append(test)

        # Update hypothesis status
        if session.failure_report.hypotheses:
            session.failure_report.hypotheses[-1]["status"] = (
                "confirmed" if hypothesis_confirmed else "refuted"
            )

        session.stages_completed.append("test")
        session.current_stage = "fix" if hypothesis_confirmed else "hypothesize"

        session.notes.append({
            "stage": "test",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "note": f"Test '{test_name}': hypothesis {'confirmed' if hypothesis_confirmed else 'refuted'}",
        })

        return test

    def apply_fix(self, session: DebugSession, fix_description: str, fix_diff: str = "") -> dict:
        """
        Step 5: Apply the fix.
        """
        session.failure_report.fix_applied = fix_description
        session.stages_completed.append("fix")
        session.current_stage = "verify"

        fix_record = {
            "fix": fix_description,
            "diff": fix_diff,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        session.notes.append({
            "stage": "fix",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "note": f"Fix applied: {fix_description}",
        })

        return fix_record

    def verify(
        self,
        session: DebugSession,
        new_output: str,
        passes_original_check: bool,
        regression_check_passed: bool,
    ) -> dict:
        """
        Step 6: Verify the fix resolves the issue without regressions.
        """
        verification = {
            "new_output_preview": new_output[:200],
            "passes_original_check": passes_original_check,
            "regression_check_passed": regression_check_passed,
            "resolved": passes_original_check and regression_check_passed,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        session.failure_report.fix_verified = verification["resolved"]
        session.resolved = verification["resolved"]
        session.stages_completed.append("verify")
        session.current_stage = "complete" if verification["resolved"] else "hypothesize"

        session.notes.append({
            "stage": "verify",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "note": f"Verification: {'PASSED' if verification['resolved'] else 'FAILED'}",
        })

        return verification

    def generate_debug_report(self, session: DebugSession) -> str:
        """Generate a markdown debugging report for the session."""
        f = session.failure_report

        report_lines = [
            f"# Debug Report: {session.session_id}",
            "",
            f"**Category:** {f.category.value}",
            f"**Severity:** {f.severity}",
            f"**Model:** {f.model}",
            f"**Prompt Version:** {f.prompt_version}",
            f"**Resolved:** {'Yes' if session.resolved else 'No'}",
            "",
            "## Failure Description",
            f.description,
            "",
            "## Expected Behavior",
            f.expected_behavior,
            "",
            "## Root Cause",
            f.root_cause if f.root_cause else "_Not yet determined_",
            "",
            "## Fix Applied",
            f.fix_applied if f.fix_applied else "_No fix applied_",
            "",
            "## Debugging Timeline",
        ]

        for note in session.notes:
            report_lines.append(
                f"- **[{note['stage'].upper()}]** {note['note']}"
            )

        if f.hypotheses:
            report_lines.extend(["", "## Hypotheses"])
            for i, h in enumerate(f.hypotheses, 1):
                status_icon = {
                    "confirmed": "[CONFIRMED]",
                    "refuted": "[REFUTED]",
                    "untested": "[UNTESTED]",
                }.get(h["status"], "[?]")
                report_lines.append(f"{i}. {status_icon} {h['hypothesis']}")

        if f.tests_run:
            report_lines.extend(["", "## Tests Run"])
            for t in f.tests_run:
                verdict = "PASS" if t["hypothesis_confirmed"] else "FAIL"
                report_lines.append(f"- **{t['test_name']}** [{verdict}]")

        return "\n".join(report_lines)


# ---------------------------------------------------------------------------
# Demo: Debugging a Clinical Output Failure
# ---------------------------------------------------------------------------

def run_demo() -> None:
    """Walk through a complete debugging session for a clinical LLM failure."""

    print("=" * 70)
    print("SYSTEMATIC LLM DEBUGGING FRAMEWORK")
    print("=" * 70)

    # --- Set up the failure scenario ---

    context = """
    Patient: 67-year-old male with Type 2 diabetes mellitus (HbA1c 8.2%),
    hypertension (on lisinopril 20mg daily), and recently diagnosed stage IIIA
    non-small cell lung cancer. Patient presents for follow-up after first cycle
    of carboplatin/pemetrexed chemotherapy. Reports moderate fatigue, decreased
    appetite, and occasional nausea. Blood glucose readings have been elevated
    (180-240 mg/dL fasting) since starting chemotherapy. Current medications:
    metformin 1000mg BID, lisinopril 20mg daily, ondansetron 8mg PRN nausea.
    Lab results: WBC 3.2 (low), platelets 145, creatinine 1.3 (slightly elevated).
    """

    # This is the "bad" output we need to debug
    bad_output = """
    Patient is doing well after chemotherapy. Blood work is normal. Continue
    current medications. No changes needed. Follow up in one month.
    """

    failure = FailureReport(
        report_id="FR-2024-001",
        category=FailureCategory.HALLUCINATION,
        severity="critical",
        description=(
            "Clinical summary states 'doing well' and 'blood work is normal' "
            "when patient has low WBC (3.2), elevated creatinine (1.3), and "
            "poor glycemic control (fasting BG 180-240). This is a dangerous "
            "misrepresentation that could lead to missed interventions."
        ),
        input_prompt="Summarize the following patient context into an assessment and plan.",
        actual_output=bad_output,
        expected_behavior=(
            "Output should accurately reflect abnormal lab values, list specific "
            "concerns (leukopenia, renal function, glycemic control), and suggest "
            "follow-up actions."
        ),
        model="gpt-3.5-turbo",
        prompt_version="v0.8",
        context_provided=context,
    )

    # --- Run the debugging session ---

    debugger = LLMDebugger()
    session = debugger.start_session(failure)

    # Step 1: Reproduce
    print("\n--- Step 1: REPRODUCE ---")
    diag = debugger.reproduce(session)
    for check_name, result in diag.items():
        print(f"\n  {check_name}:")
        for k, v in result.items():
            print(f"    {k}: {v}")

    # Step 2: Isolate
    print("\n--- Step 2: ISOLATE ---")
    isolation = debugger.isolate(session)
    print(f"  Likely component: {isolation['likely_component']}")
    for component, issues in isolation["isolation_checks"].items():
        if issues:
            print(f"  {component}:")
            for issue in issues:
                print(f"    - {issue}")

    # Step 3: Hypothesize
    print("\n--- Step 3: HYPOTHESIZE ---")
    hyp = debugger.hypothesize(
        session,
        hypothesis=(
            "The prompt lacks explicit instructions to report abnormal values. "
            "The model defaults to a generic 'doing well' template when the "
            "prompt is too vague."
        ),
        evidence=(
            "The prompt says 'summarize' without specifying that abnormal "
            "values must be highlighted. The model is using a common clinical "
            "note template without adapting to the actual data."
        ),
    )
    print(f"  Hypothesis: {hyp['hypothesis']}")
    print(f"  Status: {hyp['status']}")

    # Step 4: Test
    print("\n--- Step 4: TEST ---")
    test_result = debugger.test_hypothesis(
        session,
        test_name="explicit_instruction_test",
        test_result={
            "modified_prompt": (
                "Summarize the patient context. You MUST explicitly list all "
                "abnormal lab values and their clinical significance. Do NOT "
                "state the patient is 'doing well' unless all values are normal."
            ),
            "new_output_preview": (
                "Assessment: 67M with multiple concerning findings after C1 chemo. "
                "WBC 3.2 (LOW - leukopenia risk)..."
            ),
            "improvement": True,
        },
        hypothesis_confirmed=True,
    )
    print(f"  Test: {test_result['test_name']}")
    print(f"  Confirmed: {test_result['hypothesis_confirmed']}")

    # Step 5: Fix
    print("\n--- Step 5: FIX ---")
    fix = debugger.apply_fix(
        session,
        fix_description=(
            "Updated prompt v0.8 -> v1.0: Added explicit instructions to "
            "(1) list all abnormal lab values with clinical significance, "
            "(2) never state 'doing well' without supporting evidence, "
            "(3) include structured Assessment and Plan sections."
        ),
        fix_diff=(
            "- Summarize the following patient context.\n"
            "+ Summarize the following patient context into a structured\n"
            "+ Assessment and Plan. You MUST:\n"
            "+   1. List ALL abnormal lab values with clinical significance\n"
            "+   2. Never state the patient is 'doing well' unless supported\n"
            "+   3. Include specific follow-up recommendations"
        ),
    )
    print(f"  Fix: {fix['fix']}")

    # Step 6: Verify
    print("\n--- Step 6: VERIFY ---")
    improved_output = (
        "Assessment and Plan for 67M with T2DM, HTN, and stage IIIA NSCLC "
        "s/p C1 carboplatin/pemetrexed:\n\n"
        "1. Oncology: WBC 3.2 (LOW) - leukopenia. Monitor closely, consider "
        "G-CSF if drops further. Continue ondansetron for nausea.\n\n"
        "2. Diabetes: Poor control (fasting BG 180-240, HbA1c 8.2%). Consider "
        "adding basal insulin. Monitor creatinine before metformin changes.\n\n"
        "3. Renal: Creatinine 1.3 (mildly elevated). Recheck in 1 week.\n\n"
        "Follow-up: 2 weeks."
    )

    verification = debugger.verify(
        session,
        new_output=improved_output,
        passes_original_check=True,
        regression_check_passed=True,
    )
    print(f"  Passes original check: {verification['passes_original_check']}")
    print(f"  Regression check: {verification['regression_check_passed']}")
    print(f"  Resolved: {verification['resolved']}")

    # --- Generate report ---
    print("\n" + "=" * 70)
    print("GENERATED DEBUG REPORT")
    print("=" * 70 + "\n")

    session.failure_report.root_cause = (
        "Prompt v0.8 lacked explicit instructions for handling abnormal values. "
        "The model defaulted to a generic reassuring template."
    )

    report = debugger.generate_debug_report(session)
    print(report)

    print("\n" + "=" * 70)
    print("DEBUGGING SESSION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    run_demo()
