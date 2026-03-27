"""
Evaluation Patterns for Clinical LLM Outputs

Implements three core evaluation patterns:
1. Reference-Based Evaluation (ROUGE, BERTScore-style similarity)
2. Reference-Free Evaluation (LLM-as-judge with rubric)
3. Pairwise Comparison (A/B evaluation with position-bias mitigation)

All examples use synthetic clinical data.
"""

from __future__ import annotations

import json
import re
import math
from dataclasses import dataclass, field, asdict
from typing import Optional
from collections import Counter


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------

@dataclass
class EvalScore:
    """A single evaluation score with metadata."""
    score: float
    max_score: float
    reasoning: str
    metric_name: str
    metadata: dict = field(default_factory=dict)

    @property
    def normalized(self) -> float:
        """Return score normalized to 0-1 range."""
        if self.max_score == 0:
            return 0.0
        return self.score / self.max_score


@dataclass
class ClinicalOutput:
    """A clinical LLM output to evaluate."""
    output_id: str
    text: str
    source_context: str
    prompt_version: str
    model: str
    metadata: dict = field(default_factory=dict)


@dataclass
class ReferenceOutput:
    """A gold-standard reference output for comparison."""
    output_id: str
    text: str
    author: str = "clinical_expert"


# ---------------------------------------------------------------------------
# Synthetic Clinical Data
# ---------------------------------------------------------------------------

SAMPLE_CONTEXT = """
Patient: 67-year-old male with Type 2 diabetes mellitus (HbA1c 8.2%),
hypertension (on lisinopril 20mg daily), and recently diagnosed stage IIIA
non-small cell lung cancer. Patient presents for follow-up after first cycle
of carboplatin/pemetrexed chemotherapy. Reports moderate fatigue, decreased
appetite, and occasional nausea. Blood glucose readings have been elevated
(180-240 mg/dL fasting) since starting chemotherapy. Current medications:
metformin 1000mg BID, lisinopril 20mg daily, ondansetron 8mg PRN nausea.
Lab results: WBC 3.2 (low), platelets 145, creatinine 1.3 (slightly elevated).
"""

REFERENCE_SUMMARY = """
Assessment and Plan for 67M with T2DM, HTN, and stage IIIA NSCLC s/p C1
carboplatin/pemetrexed:

1. Oncology: Tolerating chemotherapy with expected side effects (fatigue,
   nausea, appetite loss). Mild leukopenia (WBC 3.2) — monitor closely,
   consider dose adjustment if WBC drops further. Continue ondansetron PRN.

2. Diabetes: Poor glycemic control worsened by chemotherapy (fasting BG
   180-240). HbA1c 8.2% at baseline. Consider adding basal insulin or
   increasing metformin. Monitor renal function given creatinine 1.3 before
   any metformin dose change.

3. Hypertension: Continue lisinopril 20mg. Monitor BP and renal function.

4. Renal: Creatinine 1.3 (mildly elevated) — may be chemotherapy-related.
   Recheck in 1 week. Hold metformin if creatinine rises above 1.5.

Follow-up: 2 weeks or sooner if symptoms worsen.
"""

GOOD_OUTPUT = """
Assessment and Plan:
67-year-old male with Type 2 diabetes, hypertension, and stage IIIA NSCLC
after first cycle of carboplatin/pemetrexed.

1. Cancer treatment: Patient tolerating chemo with expected side effects
   including fatigue, decreased appetite, and nausea. WBC is low at 3.2 —
   will monitor and consider growth factor support or dose reduction if it
   drops further. Continue anti-nausea medication.

2. Diabetes management: Glucose control has worsened (fasting 180-240) likely
   due to chemotherapy effects. Current HbA1c 8.2%. Will consider adding
   insulin given poor control. Must monitor kidney function (creatinine 1.3)
   before adjusting metformin.

3. Blood pressure: Stable on lisinopril. Continue current dose.

4. Kidney function: Slightly elevated creatinine at 1.3 — possibly
   chemotherapy-related nephrotoxicity. Will recheck labs in 1-2 weeks.

Return in 2 weeks for lab review and symptom assessment.
"""

MEDIOCRE_OUTPUT = """
The patient is a 67 year old man with diabetes and cancer. He had chemotherapy
and is feeling tired and nauseous. His blood sugar is high. He should continue
his medications and come back in 2 weeks.
"""

POOR_OUTPUT = """
Patient is doing well after chemotherapy. Blood work is normal. Continue
current medications. No changes needed. Follow up in one month.
"""


# ---------------------------------------------------------------------------
# Pattern 1: Reference-Based Evaluation
# ---------------------------------------------------------------------------

class ReferenceBasedEvaluator:
    """
    Evaluate outputs by comparing against a gold-standard reference.

    Implements simplified versions of ROUGE-L and token overlap metrics.
    In production, you would use the `rouge-score` or `bert-score` libraries.
    """

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Simple whitespace + punctuation tokenizer."""
        text = text.lower()
        text = re.sub(r"[^\w\s]", " ", text)
        return [t for t in text.split() if t]

    @staticmethod
    def _lcs_length(seq_a: list[str], seq_b: list[str]) -> int:
        """Compute length of longest common subsequence."""
        m, n = len(seq_a), len(seq_b)
        # Optimize memory: only keep two rows
        prev = [0] * (n + 1)
        curr = [0] * (n + 1)
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if seq_a[i - 1] == seq_b[j - 1]:
                    curr[j] = prev[j - 1] + 1
                else:
                    curr[j] = max(prev[j], curr[j - 1])
            prev, curr = curr, [0] * (n + 1)
        return prev[n]

    def rouge_l(self, candidate: str, reference: str) -> EvalScore:
        """
        Compute ROUGE-L F1 score based on longest common subsequence.

        ROUGE-L measures the longest common subsequence between candidate
        and reference, capturing sentence-level structure similarity.
        """
        cand_tokens = self._tokenize(candidate)
        ref_tokens = self._tokenize(reference)

        if not cand_tokens or not ref_tokens:
            return EvalScore(
                score=0.0, max_score=1.0,
                reasoning="Empty input", metric_name="rouge_l"
            )

        lcs_len = self._lcs_length(cand_tokens, ref_tokens)

        precision = lcs_len / len(cand_tokens) if cand_tokens else 0.0
        recall = lcs_len / len(ref_tokens) if ref_tokens else 0.0

        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)

        return EvalScore(
            score=round(f1, 4),
            max_score=1.0,
            reasoning=(
                f"LCS length: {lcs_len}, "
                f"Precision: {precision:.3f}, Recall: {recall:.3f}, F1: {f1:.3f}"
            ),
            metric_name="rouge_l",
            metadata={"precision": precision, "recall": recall, "lcs_length": lcs_len},
        )

    def token_overlap(self, candidate: str, reference: str) -> EvalScore:
        """
        Compute unigram overlap (token-level precision, recall, F1).

        Simpler than ROUGE but useful as a quick sanity check.
        """
        cand_tokens = Counter(self._tokenize(candidate))
        ref_tokens = Counter(self._tokenize(reference))

        common = sum((cand_tokens & ref_tokens).values())
        cand_total = sum(cand_tokens.values())
        ref_total = sum(ref_tokens.values())

        precision = common / cand_total if cand_total else 0.0
        recall = common / ref_total if ref_total else 0.0

        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)

        return EvalScore(
            score=round(f1, 4),
            max_score=1.0,
            reasoning=(
                f"Common tokens: {common}, "
                f"Precision: {precision:.3f}, Recall: {recall:.3f}, F1: {f1:.3f}"
            ),
            metric_name="token_overlap",
            metadata={"common": common, "cand_total": cand_total, "ref_total": ref_total},
        )

    def clinical_entity_recall(self, candidate: str, reference: str) -> EvalScore:
        """
        Check if key clinical entities from the reference appear in the candidate.

        This is a domain-specific metric: in clinical summaries, missing a key
        finding (e.g., 'creatinine 1.3') is more important than missing a
        filler word.
        """
        # In production, use a clinical NER model. Here we use a curated list.
        key_entities = [
            "wbc 3.2", "creatinine 1.3", "hba1c 8.2", "metformin",
            "lisinopril", "carboplatin", "pemetrexed", "ondansetron",
            "stage iiia", "nsclc", "180", "240", "platelets 145",
        ]

        cand_lower = candidate.lower()
        found = []
        missed = []

        for entity in key_entities:
            if entity in cand_lower:
                found.append(entity)
            else:
                missed.append(entity)

        recall = len(found) / len(key_entities) if key_entities else 0.0

        return EvalScore(
            score=round(recall, 4),
            max_score=1.0,
            reasoning=(
                f"Found {len(found)}/{len(key_entities)} key clinical entities. "
                f"Missed: {missed}"
            ),
            metric_name="clinical_entity_recall",
            metadata={"found": found, "missed": missed},
        )


# ---------------------------------------------------------------------------
# Pattern 2: Reference-Free Evaluation (LLM-as-Judge Simulation)
# ---------------------------------------------------------------------------

class ReferenceFreeEvaluator:
    """
    Evaluate outputs without a gold standard using rubric-based scoring.

    In production, this would call an LLM API. Here we simulate the evaluation
    logic to demonstrate the pattern without requiring API keys.
    """

    RUBRIC = {
        "completeness": {
            "description": "Does the output address all relevant clinical findings?",
            "criteria": {
                5: "Addresses all findings with appropriate detail",
                4: "Addresses most findings, minor omissions",
                3: "Addresses some findings, notable gaps",
                2: "Misses multiple important findings",
                1: "Fails to address most relevant findings",
            },
        },
        "accuracy": {
            "description": "Are the clinical facts correct and consistent with the source?",
            "criteria": {
                5: "All facts accurate, no hallucinations",
                4: "Minor inaccuracies that do not affect clinical meaning",
                3: "Some inaccuracies, borderline clinical impact",
                2: "Significant inaccuracies present",
                1: "Major factual errors or hallucinations",
            },
        },
        "clinical_utility": {
            "description": "Would a clinician find this output useful in practice?",
            "criteria": {
                5: "Immediately actionable, well-organized, clinically appropriate",
                4: "Useful with minor improvements needed",
                3: "Partially useful, requires significant review",
                2: "Limited utility, major issues",
                1: "Not clinically useful",
            },
        },
    }

    def _simulate_llm_judge(
        self,
        output_text: str,
        source_context: str,
        rubric_name: str,
    ) -> tuple[int, str]:
        """
        Simulate LLM-as-judge scoring.

        In production, this would be an API call like:
            response = openai.chat.completions.create(
                model="gpt-4",
                messages=[
                    {"role": "system", "content": judge_system_prompt},
                    {"role": "user", "content": f"Source: {source_context}\n\nOutput: {output_text}"},
                ],
            )

        For demonstration, we use heuristics to simulate realistic scoring.
        """
        text_lower = output_text.lower()
        word_count = len(output_text.split())

        # Heuristic scoring based on output characteristics
        key_terms = [
            "diabetes", "cancer", "nsclc", "chemotherapy", "wbc", "creatinine",
            "metformin", "lisinopril", "glucose", "hba1c", "nausea", "fatigue",
        ]
        terms_found = sum(1 for t in key_terms if t in text_lower)
        term_ratio = terms_found / len(key_terms)

        if rubric_name == "completeness":
            if term_ratio > 0.7 and word_count > 80:
                score = 5
                reasoning = "Output addresses all major clinical findings comprehensively."
            elif term_ratio > 0.5 and word_count > 50:
                score = 4
                reasoning = "Output covers most findings with minor omissions."
            elif term_ratio > 0.3:
                score = 3
                reasoning = "Output has notable gaps in clinical coverage."
            elif term_ratio > 0.15:
                score = 2
                reasoning = "Output misses multiple important clinical findings."
            else:
                score = 1
                reasoning = "Output fails to address most relevant findings."

        elif rubric_name == "accuracy":
            # Check for hallucination indicators
            has_incorrect = (
                "normal" in text_lower and "wbc" in text_lower
            ) or (
                "doing well" in text_lower and word_count < 50
            )
            if has_incorrect:
                score = 2
                reasoning = "Contains factual errors: WBC 3.2 is low, not normal."
            elif term_ratio > 0.6:
                score = 5
                reasoning = "All stated clinical facts are consistent with the source."
            elif term_ratio > 0.3:
                score = 4
                reasoning = "Facts are accurate but incomplete."
            else:
                score = 3
                reasoning = "Limited facts stated; cannot fully assess accuracy."

        elif rubric_name == "clinical_utility":
            has_structure = any(
                marker in output_text
                for marker in ["1.", "2.", "Assessment", "Plan", "- "]
            )
            if has_structure and word_count > 80 and term_ratio > 0.5:
                score = 5
                reasoning = "Well-organized, actionable clinical summary."
            elif has_structure and word_count > 50:
                score = 4
                reasoning = "Useful output with room for improvement in detail."
            elif word_count > 30:
                score = 3
                reasoning = "Partially useful but lacks organization or detail."
            else:
                score = 2
                reasoning = "Limited clinical utility due to brevity and vagueness."
        else:
            score = 3
            reasoning = "Unknown rubric; default score assigned."

        return score, reasoning

    def evaluate(
        self,
        output: ClinicalOutput,
        rubric_names: Optional[list[str]] = None,
    ) -> list[EvalScore]:
        """Evaluate an output against specified rubrics (or all rubrics)."""
        if rubric_names is None:
            rubric_names = list(self.RUBRIC.keys())

        results = []
        for rubric_name in rubric_names:
            if rubric_name not in self.RUBRIC:
                continue

            score, reasoning = self._simulate_llm_judge(
                output.text, output.source_context, rubric_name
            )

            results.append(EvalScore(
                score=float(score),
                max_score=5.0,
                reasoning=reasoning,
                metric_name=f"reference_free_{rubric_name}",
                metadata={
                    "rubric": rubric_name,
                    "rubric_description": self.RUBRIC[rubric_name]["description"],
                },
            ))

        return results


# ---------------------------------------------------------------------------
# Pattern 3: Pairwise Comparison
# ---------------------------------------------------------------------------

class PairwiseEvaluator:
    """
    Compare two outputs head-to-head.

    Pairwise comparison reduces the difficulty of absolute scoring.
    Instead of asking "how good is this output?", we ask "which output
    is better and why?"

    Position bias mitigation: evaluate in both orderings and check
    for consistency.
    """

    @dataclass
    class ComparisonResult:
        """Result of a pairwise comparison."""
        winner: str  # "A", "B", or "tie"
        confidence: float  # 0-1
        reasoning: str
        position_bias_check: bool  # True if result is consistent across orderings
        scores: dict = field(default_factory=dict)

    def _simulate_comparison(
        self,
        output_a: str,
        output_b: str,
        context: str,
        criterion: str,
    ) -> tuple[str, float, str]:
        """
        Simulate pairwise comparison.

        In production, this calls an LLM with a comparison prompt:
            "Given the source context, which output is better for {criterion}?
             Output A: {output_a}
             Output B: {output_b}
             Respond with: WINNER: A or B or TIE, CONFIDENCE: 0-1, REASONING: ..."
        """
        # Heuristic: longer, more detailed outputs with key terms tend to be better
        key_terms = [
            "diabetes", "cancer", "chemotherapy", "wbc", "creatinine",
            "metformin", "lisinopril", "glucose",
        ]

        score_a = sum(1 for t in key_terms if t in output_a.lower())
        score_a += len(output_a.split()) / 50  # Length bonus

        score_b = sum(1 for t in key_terms if t in output_b.lower())
        score_b += len(output_b.split()) / 50

        diff = abs(score_a - score_b)
        if diff < 1:
            winner = "tie"
            confidence = 0.5
            reasoning = f"Both outputs are comparable for {criterion}."
        elif score_a > score_b:
            winner = "A"
            confidence = min(0.95, 0.6 + diff * 0.05)
            reasoning = f"Output A is more comprehensive for {criterion}."
        else:
            winner = "B"
            confidence = min(0.95, 0.6 + diff * 0.05)
            reasoning = f"Output B is more comprehensive for {criterion}."

        return winner, confidence, reasoning

    def compare(
        self,
        output_a: ClinicalOutput,
        output_b: ClinicalOutput,
        criterion: str = "overall_quality",
    ) -> "PairwiseEvaluator.ComparisonResult":
        """
        Compare two outputs with position-bias mitigation.

        Runs comparison in both orderings (A,B) and (B,A) and checks
        for consistency.
        """
        context = output_a.source_context

        # Forward comparison: A vs B
        winner_fwd, conf_fwd, reason_fwd = self._simulate_comparison(
            output_a.text, output_b.text, context, criterion
        )

        # Reverse comparison: B vs A (swap positions)
        winner_rev, conf_rev, reason_rev = self._simulate_comparison(
            output_b.text, output_a.text, context, criterion
        )

        # Map reverse winner back to original labels
        rev_mapped = {"A": "B", "B": "A", "tie": "tie"}[winner_rev]

        # Check consistency
        position_bias_check = winner_fwd == rev_mapped

        if position_bias_check:
            final_winner = winner_fwd
            final_confidence = (conf_fwd + conf_rev) / 2
            final_reasoning = reason_fwd
        else:
            # Inconsistent: position bias detected
            final_winner = "tie"
            final_confidence = 0.3
            final_reasoning = (
                f"Position bias detected. "
                f"Forward: {winner_fwd} (conf={conf_fwd:.2f}), "
                f"Reverse: {rev_mapped} (conf={conf_rev:.2f}). "
                f"Defaulting to tie."
            )

        return self.ComparisonResult(
            winner=final_winner,
            confidence=round(final_confidence, 3),
            reasoning=final_reasoning,
            position_bias_check=position_bias_check,
            scores={"forward": conf_fwd, "reverse": conf_rev},
        )


# ---------------------------------------------------------------------------
# Demo Runner
# ---------------------------------------------------------------------------

def run_demo() -> None:
    """Run all three evaluation patterns on synthetic clinical data."""

    print("=" * 70)
    print("CLINICAL LLM OUTPUT EVALUATION PATTERNS")
    print("=" * 70)

    # Create sample outputs
    good = ClinicalOutput(
        output_id="out_001",
        text=GOOD_OUTPUT,
        source_context=SAMPLE_CONTEXT,
        prompt_version="v1.2",
        model="gpt-4",
    )
    mediocre = ClinicalOutput(
        output_id="out_002",
        text=MEDIOCRE_OUTPUT,
        source_context=SAMPLE_CONTEXT,
        prompt_version="v1.0",
        model="gpt-3.5-turbo",
    )
    poor = ClinicalOutput(
        output_id="out_003",
        text=POOR_OUTPUT,
        source_context=SAMPLE_CONTEXT,
        prompt_version="v0.8",
        model="gpt-3.5-turbo",
    )

    reference = ReferenceOutput(
        output_id="ref_001",
        text=REFERENCE_SUMMARY,
        author="attending_physician",
    )

    # --- Pattern 1: Reference-Based ---
    print("\n" + "-" * 70)
    print("PATTERN 1: REFERENCE-BASED EVALUATION")
    print("-" * 70)

    ref_eval = ReferenceBasedEvaluator()

    for label, output in [("GOOD", good), ("MEDIOCRE", mediocre), ("POOR", poor)]:
        print(f"\n  [{label} OUTPUT]")
        rouge = ref_eval.rouge_l(output.text, reference.text)
        overlap = ref_eval.token_overlap(output.text, reference.text)
        entities = ref_eval.clinical_entity_recall(output.text, reference.text)

        print(f"    ROUGE-L F1:              {rouge.score:.4f}  -- {rouge.reasoning}")
        print(f"    Token Overlap F1:        {overlap.score:.4f}  -- {overlap.reasoning}")
        print(f"    Clinical Entity Recall:  {entities.score:.4f}  -- {entities.reasoning}")

    # --- Pattern 2: Reference-Free ---
    print("\n" + "-" * 70)
    print("PATTERN 2: REFERENCE-FREE EVALUATION (LLM-as-Judge)")
    print("-" * 70)

    free_eval = ReferenceFreeEvaluator()

    for label, output in [("GOOD", good), ("MEDIOCRE", mediocre), ("POOR", poor)]:
        print(f"\n  [{label} OUTPUT]")
        scores = free_eval.evaluate(output)
        for s in scores:
            rubric = s.metadata["rubric"]
            print(f"    {rubric:25s}  {s.score:.0f}/{s.max_score:.0f}  -- {s.reasoning}")

    # --- Pattern 3: Pairwise Comparison ---
    print("\n" + "-" * 70)
    print("PATTERN 3: PAIRWISE COMPARISON")
    print("-" * 70)

    pair_eval = PairwiseEvaluator()

    comparisons = [
        ("GOOD vs MEDIOCRE", good, mediocre),
        ("GOOD vs POOR", good, poor),
        ("MEDIOCRE vs POOR", mediocre, poor),
    ]

    for label, a, b in comparisons:
        result = pair_eval.compare(a, b)
        print(f"\n  [{label}]")
        print(f"    Winner: {result.winner} (confidence: {result.confidence:.3f})")
        print(f"    Position bias consistent: {result.position_bias_check}")
        print(f"    Reasoning: {result.reasoning}")

    print("\n" + "=" * 70)
    print("EVALUATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    run_demo()
