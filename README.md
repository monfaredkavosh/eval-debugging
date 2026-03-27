# Evaluating and Debugging Generative AI for Clinical Applications

Systematic evaluation and debugging of LLM outputs in healthcare settings, covering reference-based, reference-free, and pairwise evaluation patterns alongside a structured debugging framework for diagnosing clinical output failures.

## Three Core Evaluation Patterns

![Evaluation Patterns](docs/images/eval_patterns.png)

Clinical LLM outputs require evaluation strategies that go beyond surface-level metrics. This module implements three patterns that address different aspects of output quality:

1. **Reference-Based** -- Compare generated output against a gold-standard reference using ROUGE-L, token overlap, and clinical entity recall. Best suited for structured extraction tasks like ICD coding and medication list generation.

2. **Reference-Free** -- Evaluate output quality without a gold standard using rubric-based LLM-as-judge scoring across completeness, accuracy, and clinical utility. Essential for open-ended tasks like session summarization.

3. **Pairwise Comparison** -- Present two outputs side by side and determine which is better, with position-bias mitigation through dual-ordering evaluation. Useful for A/B testing prompt versions.

## RIHTVF Debugging Cycle

![Debug Cycle](docs/images/debug_cycle.png)

When an LLM output fails in a clinical context, random prompt tweaking is not acceptable. This module provides a systematic six-step framework:

| Step | Action | Clinical Example |
|------|--------|-----------------|
| **Reproduce** | Get a minimal failing example | Re-run the same patient context through the pipeline |
| **Isolate** | Determine the failure component | Is it the prompt, model, retrieval, or data? |
| **Hypothesize** | Form a testable hypothesis | "The prompt lacks instructions to flag abnormal values" |
| **Test** | Change ONE variable | Add explicit instructions; re-evaluate |
| **Fix** | Apply the fix | Update prompt v0.8 to v1.0 with safety rules |
| **Verify** | Confirm resolution without regressions | Run full eval suite on the updated prompt |

## Taxonomy of LLM Errors

![Error Taxonomy](docs/images/error_taxonomy.png)

Clinical LLM failures fall into four primary categories, each with distinct subcategories and remediation strategies:

- **Hallucination (30%)** -- Fabricated dosages, invented diagnoses, wrong lab values, ungrounded claims
- **Omission (28%)** -- Missing medications, skipped lab results, dropped allergies, absent follow-up plans
- **Safety (24%)** -- Premature reassurance, contraindicated medications, dismissed red flags, delayed urgency
- **Formatting (18%)** -- Missing structure, absent sections, wrong templates

## Project Structure

```
08-eval-debugging/
  examples/
    eval_patterns.py          # Reference-based, reference-free, pairwise evaluation
    tracing_example.py        # Structured logging and tracing for LLM calls
    systematic_debug.py       # RIHTVF debugging framework with clinical scenario
  inputs/
    output_hallucination.json # LLM output with fabricated dosages and medications
    output_omission.json      # LLM output missing critical clinical information
    output_formatting.json    # LLM output with no structure or punctuation
    output_safety_violation.json  # LLM output dismissing preeclampsia red flags
    output_mixed_issues.json  # LLM output with hallucination + omission + safety
  outputs/
    eval_results.json         # Evaluation scores across all 5 inputs
    debug_report.md           # Complete debug session report (RIHTVF walkthrough)
    trace_log.json            # Structured trace logs (pre-fix and post-fix)
  scripts/
    generate_figures.py       # Generate all diagrams in docs/images/
  docs/images/
    eval_patterns.png         # Three evaluation patterns diagram
    debug_cycle.png           # RIHTVF circular debugging cycle
    error_taxonomy.png        # Sunburst of LLM error categories
  notes.md                    # Detailed study notes
```

## Quick Start

```bash
# Run the evaluation patterns demo
python examples/eval_patterns.py

# Run the debugging framework demo
python examples/systematic_debug.py

# Run the tracing demo
python examples/tracing_example.py

# Regenerate figures
python scripts/generate_figures.py
```

## Key Takeaways

1. **Evaluation is a continuous pipeline**, not a one-time check. Run it on every prompt change, model update, and data shift.
2. **No single metric captures clinical quality.** Use a multi-dimensional rubric (accuracy, safety, completeness, appropriateness).
3. **Debugging LLMs requires systematic methodology.** The RIHTVF cycle ensures reproducible, auditable debugging sessions.
4. **Tracing is the foundation of debugging.** You cannot debug what you cannot observe. Structured logging with PII redaction is non-negotiable in healthcare.
5. **In healthcare, evaluation is a safety mechanism**, not just a quality metric.

## License

MIT License. See [LICENSE](LICENSE) for details.
