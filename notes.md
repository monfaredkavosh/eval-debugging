# Evaluation and Debugging: Detailed Study Notes

## 1. Evaluation Methodologies

### 1.1 Reference-Based Evaluation
- Compare generated output against a known "gold standard" reference
- Traditional metrics: BLEU, ROUGE, BERTScore
- Limitations: multiple valid outputs exist for most generative tasks
- Clinical context: reference-based works well for structured extraction (ICD codes,
  medication lists) but poorly for narrative generation (summaries, notes)

### 1.2 Reference-Free Evaluation
- Evaluate output quality without a gold standard
- LLM-as-judge: use a stronger model to evaluate a weaker model's output
- Rubric-based: define explicit criteria and score against them
- Clinical context: essential for open-ended tasks like session summarization
  where no single "correct" output exists

### 1.3 Pairwise Comparison
- Present two outputs side by side; judge which is better
- Reduces absolute scoring bias (humans and LLMs are bad at absolute scores)
- Position bias: models prefer the first option; mitigate by swapping order
- Clinical context: useful for A/B testing prompt versions

### 1.4 Human-in-the-Loop Evaluation
- Gold standard for clinical applications
- Inter-annotator agreement (Cohen's kappa) matters
- Expensive but necessary for safety-critical domains
- Can be used to calibrate automated evaluators

## 2. Debugging Strategies

### 2.1 Common Failure Modes
- **Hallucination**: model generates plausible but factually incorrect information
- **Omission**: model leaves out critical information from the source
- **Formatting failures**: output does not match expected structure
- **Instruction drift**: model ignores parts of the system prompt
- **Context window overflow**: relevant information falls outside the window

### 2.2 Systematic Debugging Framework
1. **Reproduce**: get a minimal failing example
2. **Isolate**: is it the prompt, the model, the context, or the data?
3. **Hypothesize**: form a specific hypothesis about the failure cause
4. **Test**: modify one variable at a time to test the hypothesis
5. **Fix**: apply the fix (prompt edit, retrieval change, guardrail)
6. **Verify**: confirm the fix resolves the issue without regressions

### 2.3 Prompt-Level Debugging
- Token-by-token analysis of where the model diverges
- Temperature sensitivity testing
- Few-shot example ablation (which examples help, which hurt)
- System prompt section isolation

### 2.4 Retrieval-Level Debugging (for RAG)
- Check what context was actually retrieved
- Verify relevance of retrieved chunks
- Test with perfect context (oracle retrieval) to isolate retrieval vs generation
- Chunk boundary analysis

## 3. Tracing Patterns

### 3.1 What to Trace
- Input prompt (full, including system prompt)
- Model parameters (model name, temperature, max_tokens)
- Raw output
- Latency
- Token usage (input, output, total)
- Any post-processing applied
- Evaluation scores (if available)

### 3.2 Structured Logging
- Use JSON-structured logs, not free-text
- Include trace IDs for correlating multi-step chains
- Log at appropriate granularity (per-call, per-chain, per-request)
- Sensitive data handling: redact PII before logging

### 3.3 Observability Tools
- **W&B (Weights & Biases)**: experiment tracking, prompt tracing, evaluation dashboards
- **LangSmith**: LangChain's tracing and evaluation platform
- **Phoenix (Arize)**: open-source LLM observability
- **OpenTelemetry**: vendor-neutral tracing standard, increasingly adopted for LLM ops

### 3.4 Clinical-Specific Tracing Concerns
- HIPAA compliance: never log real patient data in traces
- Audit trails: maintain immutable logs for regulatory compliance
- Latency budgets: clinical workflows have strict time requirements
- Error escalation: automated alerts for safety-critical failures

## 4. Key Takeaways

1. Evaluation is not a one-time task; it is a continuous pipeline that runs on every
   prompt change, model update, and data shift.
2. No single metric captures "quality" for clinical outputs. Use a rubric with
   multiple dimensions (accuracy, safety, completeness, appropriateness).
3. Debugging LLMs requires systematic methodology, not random prompt tweaking.
4. Tracing is the foundation of debugging -- you cannot debug what you cannot observe.
5. In healthcare, evaluation is a safety mechanism, not just a quality metric.
