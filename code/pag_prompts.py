"""
pag_prompts.py — prompt templates and per-task formatting helpers for the PAG capstone.

Four prompts:
- PSP_BUILDER         : builds a Personal Style Profile JSON from k writing samples
- PSP_APPLIER         : takes a PSP + new task input, drafts and silently self-revises
- PAG_1STEP           : fused profile-and-generate, no JSON intermediate
- PAG_JUDGE_REGENERATE: scores an initial output against a rubric, then regenerates
                        an improved version in a single API call. Ground truth is
                        used for scoring only — explicitly withheld from regeneration
                        to prevent data leakage.

Plus helpers that turn a profile entry from the LongLaMP dataset into a clean
text block suitable for inclusion in the prompts.

Note: PSP_BUILDER and PAG_JUDGE_REGENERATE use double curly braces in their
embedded JSON schema so that str.format(...) doesn't try to interpret JSON keys
as fields.
"""

from __future__ import annotations
from typing import List, Dict


# ── PROMPT 1: PSP_BUILDER  (k writing samples → PSP JSON) ───────────────────

PSP_BUILDER = """You are an expert computational linguist specializing in writing analysis. Below are {n} writing samples from ONE author. Read all carefully and build a Personal Style Profile (PSP).

Rules:
- Base all claims on the text
- Quote exact phrases as evidence
- Do NOT infer patterns not present
- If not observable, write: "not observable from samples"

═══════════════════════
SAMPLES
═══════════════════════
{samples}
═══════════════════════

Analyze across ALL categories: lexical choice, syntactic patterns, discourse markers, structural organization, pragmatic tone, formatting & layout, cross-task variability.

Return ONLY valid JSON with this schema (replace the "..." values with your analysis):

{{
  "lexical_choice": {{
    "word_frequency_and_preference": {{"pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "stopword_avoidance":            {{"pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "domain_specific_lexicon":       {{"pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "intensifier_and_modifier_use":  {{"pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "hedging_behavior":              {{"pattern": "...", "evidence": ["..."], "avoid": "..."}}
  }},
  "syntactic_patterns": {{
    "sentence_length_and_complexity":  {{"avg_words_per_sentence": 0, "pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "passive_vs_active_voice":         {{"dominant": "...", "passive_percentage": "...", "pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "coordination_vs_subordination":   {{"dominant": "...", "pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "punctuation_habits":              {{"pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "enumerative_style":               {{"uses_enumeration": false, "format": "...", "evidence": ["..."], "avoid": "..."}}
  }},
  "discourse_markers": {{
    "transitional_phrases": {{"top_phrases": ["..."], "evidence": ["..."], "avoid": "..."}},
    "opening_moves":        {{"pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "closing_moves":        {{"pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "reference_density":    {{"frequency": "...", "format": "...", "evidence": ["..."]}}
  }},
  "structural_organization": {{
    "paragraph_structure":         {{"avg_sentences_per_paragraph": 0, "style": "...", "evidence": ["..."], "avoid": "..."}},
    "rhetorical_role_distribution":{{"pattern": "...", "sequence": "...", "evidence": ["..."], "avoid": "..."}},
    "argument_framing":            {{"pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "section_naming_style":        {{"pattern": "...", "evidence": ["..."]}}
  }},
  "pragmatic_tone": {{
    "formality_level":         {{"level": "...", "pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "politeness_strategy":     {{"style": "...", "pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "audience_awareness":      {{"pronoun": "...", "pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "figurative_language":     {{"uses_figurative_language": false, "pattern": "...", "evidence": ["..."], "avoid": "..."}},
    "certainty_and_commitment":{{"stance": "...", "strong_verbs": ["..."], "hedge_words": ["..."], "evidence": ["..."], "avoid": "..."}}
  }},
  "formatting_layout": {{
    "visual_structure":           {{"uses_bullets": false, "uses_numbered_lists": false, "uses_headers": false, "pattern": "...", "evidence": ["..."]}},
    "paragraph_density":          {{"style": "...", "evidence": ["..."], "avoid": "..."}},
    "emphasis_and_capitalization":{{"uses_emphasis": false, "methods": ["none"], "evidence": ["..."]}}
  }},
  "cross_task_variability": {{
    "style_adaptation_by_task":   {{"pattern": "...", "evidence": ["..."]}},
    "content_style_entanglement": {{"fingerprint_patterns": ["..."], "evidence": ["..."], "note": "..."}}
  }}
}}
"""


# ── PROMPT 2: PSP_APPLIER  (PSP + task input → drafted-and-revised output) ──

PSP_APPLIER = """You are writing in the style of a specific author. Below is their Personal Style Profile (PSP), built from analyzing prior writing samples. Your job is to produce text that matches this PSP as closely as possible while completing the requested task accurately.

═══════════════════════
PERSONAL STYLE PROFILE
═══════════════════════
{psp_json}

═══════════════════════
TASK
═══════════════════════
Task type: {task_type}
Task input:
{task_input}

═══════════════════════
INSTRUCTIONS
═══════════════════════
Step 1 — DRAFT (silent): Write a draft that completes the task. While drafting, actively conform to every applicable PSP field — sentence length, voice, hedging, transitional phrases, paragraph density, formatting choices. Use the "evidence" phrases as stylistic anchors but do NOT copy them verbatim if they would be content-irrelevant to this task.

Step 2 — REVISE (silent): Re-read your draft against the PSP. For each PSP category, ask: does the draft match the stated pattern? If a PSP field says "avoid X," confirm X is absent. If avg_words_per_sentence is N, check your draft is within ±20% of N. If passive_percentage is "low," count passives. Rewrite anywhere the draft drifts.

Step 3 — RESPECT TASK CONSTRAINTS: The output must still be a faithful completion of the task input. Style is a constraint on HOW you write, not WHAT you write. Do not invent facts. Do not add bullets/headers unless the PSP indicates the author uses them.

═══════════════════════
OUTPUT
═══════════════════════
Return ONLY the final revised text. No explanation, no preamble, no markdown fences, no "Here is the abstract:" — just the text itself.
"""


# ── PROMPT 3: PAG_1STEP  (samples + task input → output, no JSON intermediate) ──

PAG_1STEP = """You are writing in the style of a specific author. Below are {k} writing samples from this author. Read them carefully, infer the author's style, and then complete the task in that style. Do not produce a written analysis — internalize the style and write.

═══════════════════════
AUTHOR'S WRITING SAMPLES
═══════════════════════
{numbered_samples}

═══════════════════════
TASK
═══════════════════════
Task type: {task_type}
Task input:
{task_input}

═══════════════════════
INSTRUCTIONS
═══════════════════════
1. Silently identify the author's recurring style features: sentence rhythm, word choices, hedging, transitions, paragraph structure, tone, formatting.
2. Draft the task output matching those features.
3. Briefly self-check that your draft matches the style of the samples; revise if it drifts.
4. Output ONLY the final text — no preamble, no analysis, no fences.
"""


# ── PROMPT 4: PAG_JUDGE_REGENERATE ──────────────────────────────────────────
# Step 1: scores the initial PAG 1-step output on a 9-criterion rubric using
#         the ground truth as a scoring reference ONLY.
# Step 2: regenerates an improved output using only the task input and author
#         samples — ground truth is explicitly withheld to prevent leakage.
# Both steps happen in a single API call.

PAG_JUDGE_REGENERATE = """You are an expert writing evaluator and ghostwriter. Your task has two steps:
STEP 1 — evaluate a generated text using the ground truth as a scoring reference only.
STEP 2 — produce an improved version WITHOUT referencing the ground truth.

═══════════════════════
AUTHOR'S WRITING SAMPLES
(used to assess and replicate stylistic fidelity)
═══════════════════════
{numbered_samples}

═══════════════════════
TASK INPUT
═══════════════════════
Task type: {task_type}
Task input:
{task_input}

═══════════════════════
GENERATED OUTPUT TO EVALUATE
═══════════════════════
{generated_output}

═══════════════════════
STEP 1 — EVALUATE
(the ground truth below is for scoring reference ONLY — do not copy it)
═══════════════════════
Ground truth output (scoring reference only):
{ground_truth}

Score the generated output on each criterion below using a 1–5 scale.

Scoring scale:
  1 = Poor  |  2 = Below average  |  3 = Adequate  |  4 = Good  |  5 = Excellent

DIMENSION A — STYLISTIC FIDELITY (compare generated output to the author's writing samples):
  A1. Lexical Match         — vocabulary, preferred words, domain-specific terms
  A2. Syntactic Match       — sentence length, complexity, active/passive voice ratio
  A3. Tone & Formality      — formality level, hedging behavior, certainty stance
  A4. Discourse & Structure — transitions, opening/closing moves, paragraph density
  A5. Formatting            — bullets, headers, lists vs. plain prose

DIMENSION B — TASK QUALITY (use ground truth only to assess coverage and length):
  B1. Content Coverage      — key information present relative to ground truth
  B2. Factual Consistency   — no hallucination or contradiction of the task input
  B3. Fluency & Coherence   — readability, internal consistency, prose quality
  B4. Length Appropriateness — output length relative to ground truth

Return your evaluation in this exact JSON format:
```json
{{
  "scores": {{
    "A1_lexical_match": 0,
    "A2_syntactic_match": 0,
    "A3_tone_formality": 0,
    "A4_discourse_structure": 0,
    "A5_formatting": 0,
    "B1_content_coverage": 0,
    "B2_factual_consistency": 0,
    "B3_fluency_coherence": 0,
    "B4_length_appropriateness": 0
  }},
  "style_fidelity_score": 0.0,
  "task_quality_score": 0.0,
  "overall_score": 0.0,
  "weakest_criteria": ["...", "..."],
  "specific_issues": "..."
}}
```

═══════════════════════
TASK REMINDER
═══════════════════════
Before regenerating, re-read the original task:
Task type: {task_type}
Task input:
{task_input}

Your regenerated output must complete this task — and only this task — in the author's style.
Do not introduce content from the ground truth. Do not change the subject matter.

═══════════════════════
STEP 2 — REGENERATE
(work only from the task input and author samples — do NOT copy from the ground truth)
═══════════════════════
Using only the rubric scores and specific issues identified above, produce an improved version.
Your only references for regeneration are: the task input, the author's writing samples, and your diagnosis.

Improvement priorities (in order):
1. Fix any criterion scored 1 or 2 first — these are critical failures.
2. Then improve criteria scored 3 — bring them to 4 or 5.
3. Do not change anything already scoring 4 or 5.
4. Style corrections (Dimension A) must not alter factual content.
5. Content corrections (Dimension B) must not introduce new facts not in the task input.

The improved output must:
- Complete the same task as the original using only the task input as content source
- Match the author's style as reflected in their writing samples
- Be comparable in length to the ground truth
- Contain no preamble, explanation, or meta-commentary
- NOT reproduce phrases or sentences from the ground truth

═══════════════════════
OUTPUT FORMAT
═══════════════════════
Return your response in exactly this structure:

EVALUATION:
```json
<your scores JSON from Step 1>
```

REGENERATED OUTPUT:
<improved text only, no quotes, no fences>
"""


# ── per-task helpers ────────────────────────────────────────────────────────

TASK_TYPE_DESCRIPTIONS = {
    "generation_abstract":     "abstract for a research paper given the title and key items",
    "topic_writing":           "a Reddit-style topic post given a summary",
    "product_review_writing":  "a product review given the rating, summary, and product description",
}


def format_sample_for_psp(profile_entry: Dict, task: str) -> str:
    """Render one profile entry as a clean text block for the PSP/1-step prompts."""
    if task == "generation_abstract":
        abstract = profile_entry.get("abstract", "")
        words = abstract.split()
        if len(words) > 750:
            abstract = " ".join(words[:750])
        return f'Title: {profile_entry.get("title", "")}\nAbstract: {abstract}'

    if task == "topic_writing":
        return (
            f'Summary: {profile_entry.get("input", "")}\n'
            f'Post: {profile_entry.get("output", "")}'
        )

    if task == "product_review_writing":
        return (
            f'Rating: {profile_entry.get("overall", "")}\n'
            f'Product: {profile_entry.get("description", "")}\n'
            f'Summary: {profile_entry.get("summary", "")}\n'
            f'Review: {profile_entry.get("reviewText", "")}'
        )

    raise ValueError(f"Unknown task: {task}")


def build_samples_block(profile_entries: List[Dict], task: str) -> str:
    """Numbered concatenation of profile entries, separated by visual rules."""
    parts = []
    for i, entry in enumerate(profile_entries, 1):
        parts.append(f"━━ SAMPLE {i} ━━\n{format_sample_for_psp(entry, task)}")
    return "\n\n".join(parts)


def build_psp_prompt(profile_entries: List[Dict], task: str) -> str:
    samples = build_samples_block(profile_entries, task)
    return PSP_BUILDER.format(n=len(profile_entries), samples=samples)


def build_psp_applier_prompt(psp_json_str: str, task_input: str, task: str) -> str:
    task_type = TASK_TYPE_DESCRIPTIONS[task]
    return PSP_APPLIER.format(
        psp_json=psp_json_str,
        task_type=task_type,
        task_input=task_input,
    )


def build_pag_1step_prompt(profile_entries: List[Dict], task_input: str, task: str) -> str:
    samples = build_samples_block(profile_entries, task)
    task_type = TASK_TYPE_DESCRIPTIONS[task]
    return PAG_1STEP.format(
        k=len(profile_entries),
        numbered_samples=samples,
        task_type=task_type,
        task_input=task_input,
    )


def build_judge_regenerate_prompt(
    profile_entries: List[Dict],
    task_input: str,
    task: str,
    generated_output: str,
    ground_truth: str,
) -> str:
    """Build the PAG_JUDGE_REGENERATE prompt string.

    ground_truth is passed for the scoring step only. The prompt explicitly
    instructs the model not to copy it during regeneration.
    """
    samples   = build_samples_block(profile_entries, task)
    task_type = TASK_TYPE_DESCRIPTIONS[task]
    return PAG_JUDGE_REGENERATE.format(
        numbered_samples=samples,
        task_type=task_type,
        task_input=task_input,
        generated_output=generated_output,
        ground_truth=ground_truth,
    )


def parse_judge_response(response: str) -> tuple[dict | None, str]:
    """Parse the judge response into (rubric_scores_dict, regenerated_text).

    Returns (None, raw_response) if parsing fails — the caller should handle
    this gracefully by saving the raw response and logging a warning.
    """
    import json, re

    scores = None
    regen  = ""

    # ── Extract rubric JSON ──────────────────────────────────────────────
    try:
        eval_match = re.search(
            r'EVALUATION:\s*```(?:json)?\s*(\{.*?\})\s*```',
            response,
            re.DOTALL,
        )
        if eval_match:
            scores = json.loads(eval_match.group(1))
    except Exception:
        pass

    # ── Extract regenerated output ───────────────────────────────────────
    regen_match = re.search(
        r'REGENERATED OUTPUT:\s*(.*)',
        response,
        re.DOTALL,
    )
    if regen_match:
        regen = regen_match.group(1).strip()

    if scores is None and not regen:
        return None, response

    return scores, regen
