"""
pag_judge_eval.py — Final LLM-as-judge evaluation prompt, applied uniformly
across ALL generation methods.

This file is intentionally separate from pag_prompts.py and pag_prompts_v2.py
so that the final evaluation step is decoupled from any particular generation
pipeline. Every method's predictions — No Profile, Randomize, LongLaMP RAG,
PAG 1-step, PAG full, PAG judge-regenerate, PAG iterative judge v2 — are
scored by this single prompt using the same judge model and rubric.

The judge model is a SEPARATE Azure deployment from the generation model.
Configure it via Colab Secrets:
    JUDGE_OPENAI_KEY      Azure API key for the judge deployment
    JUDGE_ENDPOINT        e.g. "https://my-judge-resource.openai.azure.com/"
    JUDGE_API_VERSION     e.g. "2024-08-01-preview"
    JUDGE_DEPLOYMENT      deployment name of the judge model

Rubric dimensions:
    Dimension A — Stylistic Fidelity (scored vs ground truth as style anchor)
        A1. Lexical Match
        A2. Syntactic Match
        A3. Tone & Formality
        A4. Discourse & Structure
        A5. Formatting

    Dimension B — Task Quality (scored vs ground truth)
        B1. Content Coverage
        B2. Factual Consistency
        B3. Fluency & Coherence
        B4. Length Appropriateness

Both dimensions are scored against the ground truth as the single evaluation
anchor, making scores directly comparable across all methods and also directly
comparable to ROUGE / METEOR (which are also ground-truth-anchored).

Scores are saved to:
    predictions/<task>/final_eval_scores.json
    {
        "<record_id>": {
            "<method_name>": {
                "dimension_a": { "A1_lexical_match": 4, ..., "style_fidelity_score": 3.8 },
                "dimension_b": { "B1_content_coverage": 3, ..., "task_quality_score": 3.5 },
                "weakest_criteria": ["...", "..."],
                "evaluation_notes": "..."
            }
        }
    }
"""

from __future__ import annotations
from typing import List, Dict


# ── FINAL EVALUATION PROMPT ──────────────────────────────────────────────────
# Applied to every method's predicted output.
# Both Dimension A and B are scored against the ground truth.
# No generation or revision happens here — evaluation only.

FINAL_EVAL_PROMPT = """You are an expert writing evaluator performing a final blind evaluation of a generated text output.

═══════════════════════
TASK REMINDER
═══════════════════════
Task type: {task_type}
Task input:
{task_input}

═══════════════════════
GENERATED OUTPUT
(the text to evaluate)
═══════════════════════
{generated_output}

═══════════════════════
GROUND TRUTH
(what the author actually wrote for this task — evaluation anchor for both dimensions)
═══════════════════════
{ground_truth}

═══════════════════════
EVALUATION INSTRUCTIONS
═══════════════════════
Score the generated output on all criteria below using a 1–5 scale.
Both dimensions use the ground truth as the evaluation anchor.

Scoring scale:
  1 = Poor  |  2 = Below average  |  3 = Adequate  |  4 = Good  |  5 = Excellent

DIMENSION A — STYLISTIC FIDELITY (compare generated output to the ground truth as style reference):
  A1. Lexical Match         — vocabulary is entirely generic with no overlap with ground truth (1) → word choices indistinguishable from ground truth (5)
  A2. Syntactic Match       — sentence length and voice are opposite to ground truth (1) → length, complexity, and voice indistinguishable from ground truth (5)
  A3. Tone & Formality      — register is completely wrong relative to ground truth (1) → formality, hedging, and certainty stance indistinguishable from ground truth (5)
  A4. Discourse & Structure — no recognizable transitions or paragraph density relative to ground truth (1) → discourse organization indistinguishable from ground truth (5)
  A5. Formatting            — formatting is opposite to the ground truth (1) → bullets, headers, and prose structure indistinguishable from ground truth (5)

DIMENSION B — TASK QUALITY (compare generated output to the ground truth):
  B1. Content Coverage      — most key information from the ground truth is missing (1) → all key information present and well-represented (5)
  B2. Factual Consistency   — multiple facts invented or contradicting the task input (1) → every factual claim grounded in and verifiable from the task input (5)
  B3. Fluency & Coherence   — incoherent or very hard to follow (1) → fully fluent, internally consistent, logically well-structured (5)
  B4. Length Appropriateness — deviates from ground truth length by more than 50% (1) → within ~10% of ground truth length with no padding or truncation (5)

Return ONLY the following JSON. No preamble, no commentary outside the JSON block.

```json
{{
  "dimension_a": {{
    "A1_lexical_match": 0,
    "A2_syntactic_match": 0,
    "A3_tone_formality": 0,
    "A4_discourse_structure": 0,
    "A5_formatting": 0,
    "style_fidelity_score": 0.0
  }},
  "dimension_b": {{
    "B1_content_coverage": 0,
    "B2_factual_consistency": 0,
    "B3_fluency_coherence": 0,
    "B4_length_appropriateness": 0,
    "task_quality_score": 0.0
  }},
  "weakest_criteria": ["...", "..."],
  "evaluation_notes": "..."
}}
```
"""


# ── Helpers ──────────────────────────────────────────────────────────────────

TASK_TYPE_DESCRIPTIONS = {
    "generation_abstract":    "abstract for a research paper given the title and key items",
    "topic_writing":          "a Reddit-style topic post given a summary",
    "product_review_writing": "a product review given the rating, summary, and product description",
}


def build_final_eval_prompt(
    task_input: str,
    task: str,
    generated_output: str,
    ground_truth: str,
) -> str:
    """Build the final evaluation prompt for a single prediction.

    Args:
        task_input:       The original task input (title + keywords, summary, etc.)
        task:             Task key e.g. 'generation_abstract'
        generated_output: The prediction to evaluate (from any method)
        ground_truth:     The author's actual output for this record

    Returns:
        Formatted prompt string ready to send to the judge LLM.
    """
    task_type = TASK_TYPE_DESCRIPTIONS[task]
    return FINAL_EVAL_PROMPT.format(
        task_type=task_type,
        task_input=task_input,
        generated_output=generated_output,
        ground_truth=ground_truth,
    )


def parse_final_eval_response(response: str) -> tuple[dict | None, dict | None]:
    """Parse the final eval response into (dimension_a_dict, dimension_b_dict).

    Returns (None, None) if parsing fails — caller should log and skip.
    """
    import json, re
    try:
        match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response, re.DOTALL)
        if match:
            parsed = json.loads(match.group(1))
            return parsed.get('dimension_a'), parsed.get('dimension_b')
    except Exception:
        pass
    return None, None
