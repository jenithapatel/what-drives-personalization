"""
pag_prompts_v2.py — prompt templates for the PAG capstone, Version 2.

Prompts 1-3 are identical to pag_prompts.py.
Prompt 4 is replaced with a two-call iterative style refinement pipeline:

  JUDGE_CALL_1 : PSP-conditioned regeneration of the PAG 1-step draft
                 + Dimension A scoring against k=4 retrieved profile entries.
                 Ground truth NOT visible.

  JUDGE_CALL_2 : Second revision using Call 1 Dimension A scores
                 + Dimension A rescore against k=4 retrieved profile entries.
                 Ground truth NOT visible.

The final evaluation step (Dimension A and B vs ground truth) is handled
separately by pag_judge_eval.py and is applied uniformly across ALL methods —
not just pag_judge_v2. See pag_judge_eval.py for the FINAL_EVAL_PROMPT and
its builder/parser.

Ground truth is never visible in this file. Both calls are leakage-free.
Every call includes a TASK REMINDER to prevent context drift.

Helper functions:
  build_judge_call1_prompt()
  build_judge_call2_prompt()
  parse_judge_call1_response()  -> (draft_str, scores_dict)
  parse_judge_call2_response()  -> (draft_str, scores_dict)
"""


from __future__ import annotations
from typing import List, Dict


# ── PROMPT 1: PSP_BUILDER ────────────────────────────────────────────────────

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


# ── PROMPT 2: PSP_APPLIER ────────────────────────────────────────────────────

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


# ── PROMPT 3: PAG_1STEP ──────────────────────────────────────────────────────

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


# ── PROMPT 4a: JUDGE_CALL_1 ──────────────────────────────────────────────────
# Receives: PSP JSON, k=4 profile entries, PAG 1-step draft, task input.
# Does:     PSP-conditioned regeneration of the draft, then Dimension A scoring
#           against the k=4 retrieved profile entries.
# Ground truth: NOT present — zero leakage risk.

JUDGE_CALL_1 = """You are an expert writing evaluator and ghostwriter. You will complete two steps in this call.

═══════════════════════
AUTHOR'S WRITING SAMPLES
(k=4 retrieved profile entries — your style reference for this call)
═══════════════════════
{numbered_samples}

═══════════════════════
PERSONAL STYLE PROFILE (PSP)
(structured style specification extracted from the author's writing history)
═══════════════════════
{psp_json}

═══════════════════════
TASK REMINDER
═══════════════════════
Task type: {task_type}
Task input:
{task_input}

Your output must complete this task and only this task. Do not change the subject matter.

═══════════════════════
INITIAL DRAFT TO IMPROVE
(generated by PAG 1-step)
═══════════════════════
{initial_draft}

═══════════════════════
STEP 1 — PSP-CONDITIONED REVISION
═══════════════════════
Using the PSP and writing samples as style anchors, revise the initial draft to better match the author's style. Apply every applicable PSP field: sentence length, voice, hedging, transitional phrases, paragraph density, and formatting. Do not alter factual content. Do not introduce new facts not present in the task input.

Produce a revised draft. This is your Round 1 draft.

═══════════════════════
STEP 2 — DIMENSION A SCORING
(score your Round 1 draft against the author's writing samples above)
═══════════════════════
Score the Round 1 draft on each Dimension A criterion below using a 1–5 scale.

Scoring scale:
  1 = Poor  |  2 = Below average  |  3 = Adequate  |  4 = Good  |  5 = Excellent

DIMENSION A — STYLISTIC FIDELITY (compare Round 1 draft to the author's writing samples):
  A1. Lexical Match         — vocabulary is entirely generic with no overlap (1) → word choices indistinguishable from the author (5)
  A2. Syntactic Match       — sentence length and voice are opposite to the author (1) → length, complexity, and voice indistinguishable from the author (5)
  A3. Tone & Formality      — register is completely wrong (1) → formality, hedging, and certainty stance indistinguishable from the author (5)
  A4. Discourse & Structure — no recognizable transitions or paragraph density (1) → discourse organization indistinguishable from the author (5)
  A5. Formatting            — formatting is opposite to the author's (1) → bullets, headers, and prose structure indistinguishable from the author (5)

Return your Dimension A scores in this exact JSON format:
```json
{{
  "round": 1,
  "dimension_a_scores": {{
    "A1_lexical_match": 0,
    "A2_syntactic_match": 0,
    "A3_tone_formality": 0,
    "A4_discourse_structure": 0,
    "A5_formatting": 0
  }},
  "style_fidelity_score": 0.0,
  "weakest_criteria": ["...", "..."],
  "specific_issues": "..."
}}
```

═══════════════════════
OUTPUT FORMAT
═══════════════════════
Return your response in exactly this structure:

ROUND 1 DRAFT:
<your revised draft text only, no preamble, no fences>

DIMENSION A SCORES (ROUND 1):
```json
<your scores JSON from Step 2>
```
"""


# ── PROMPT 4b: JUDGE_CALL_2 ──────────────────────────────────────────────────
# Receives: PSP JSON, k=4 profile entries, Round 1 draft, Round 1 Dimension A
#           scores, task input.
# Does:     Second style-focused revision using Round 1 scores, then Dimension A
#           rescore of the Round 2 draft.
# Ground truth: NOT present — zero leakage risk.

JUDGE_CALL_2 = """You are an expert writing evaluator and ghostwriter continuing an iterative style refinement pipeline.

═══════════════════════
AUTHOR'S WRITING SAMPLES
(k=4 retrieved profile entries — your style reference for this call)
═══════════════════════
{numbered_samples}

═══════════════════════
PERSONAL STYLE PROFILE (PSP)
═══════════════════════
{psp_json}

═══════════════════════
TASK REMINDER
═══════════════════════
Task type: {task_type}
Task input:
{task_input}

Your output must complete this task and only this task. Do not change the subject matter.

═══════════════════════
ROUND 1 DRAFT
(produced in the previous call)
═══════════════════════
{round1_draft}

═══════════════════════
ROUND 1 DIMENSION A SCORES
(from the previous call — use these to guide your revision)
═══════════════════════
{round1_scores_json}

═══════════════════════
STEP 1 — TARGETED REVISION
═══════════════════════
Using the Round 1 Dimension A scores and specific issues above, revise the Round 1 draft.

Revision priorities:
1. Fix criteria scored 1 or 2 first — these are critical style failures.
2. Then improve criteria scored 3 — bring them to 4 or 5.
3. Do not change criteria already scoring 4 or 5.
4. Style corrections must not alter factual content.
5. Do not introduce new facts not present in the task input.

Produce a revised draft. This is your Round 2 draft.

═══════════════════════
STEP 2 — DIMENSION A RESCORE
(score your Round 2 draft against the author's writing samples above)
═══════════════════════
Score the Round 2 draft on each Dimension A criterion below using a 1–5 scale.

Scoring scale:
  1 = Poor  |  2 = Below average  |  3 = Adequate  |  4 = Good  |  5 = Excellent

DIMENSION A — STYLISTIC FIDELITY (compare Round 2 draft to the author's writing samples):
  A1. Lexical Match         — vocabulary is entirely generic with no overlap (1) → word choices indistinguishable from the author (5)
  A2. Syntactic Match       — sentence length and voice are opposite to the author (1) → length, complexity, and voice indistinguishable from the author (5)
  A3. Tone & Formality      — register is completely wrong (1) → formality, hedging, and certainty stance indistinguishable from the author (5)
  A4. Discourse & Structure — no recognizable transitions or paragraph density (1) → discourse organization indistinguishable from the author (5)
  A5. Formatting            — formatting is opposite to the author's (1) → bullets, headers, and prose structure indistinguishable from the author (5)

Return your Dimension A scores in this exact JSON format:
```json
{{
  "round": 2,
  "dimension_a_scores": {{
    "A1_lexical_match": 0,
    "A2_syntactic_match": 0,
    "A3_tone_formality": 0,
    "A4_discourse_structure": 0,
    "A5_formatting": 0
  }},
  "style_fidelity_score": 0.0,
  "weakest_criteria": ["...", "..."],
  "specific_issues": "..."
}}
```

═══════════════════════
OUTPUT FORMAT
═══════════════════════
Return your response in exactly this structure:

ROUND 2 DRAFT:
<your revised draft text only, no preamble, no fences>

DIMENSION A SCORES (ROUND 2):
```json
<your scores JSON from Step 2>
```
"""
# ── per-task helpers ─────────────────────────────────────────────────────────

TASK_TYPE_DESCRIPTIONS = {
    "generation_abstract":    "abstract for a research paper given the title and key items",
    "topic_writing":          "a Reddit-style topic post given a summary",
    "product_review_writing": "a product review given the rating, summary, and product description",
}


def format_sample_for_psp(profile_entry: Dict, task: str) -> str:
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


def build_judge_call1_prompt(
    profile_entries: List[Dict],
    psp_json_str: str,
    task_input: str,
    task: str,
    initial_draft: str,
) -> str:
    samples   = build_samples_block(profile_entries, task)
    task_type = TASK_TYPE_DESCRIPTIONS[task]
    return JUDGE_CALL_1.format(
        numbered_samples=samples,
        psp_json=psp_json_str,
        task_type=task_type,
        task_input=task_input,
        initial_draft=initial_draft,
    )


def build_judge_call2_prompt(
    profile_entries: List[Dict],
    psp_json_str: str,
    task_input: str,
    task: str,
    round1_draft: str,
    round1_scores_json: str,
) -> str:
    samples   = build_samples_block(profile_entries, task)
    task_type = TASK_TYPE_DESCRIPTIONS[task]
    return JUDGE_CALL_2.format(
        numbered_samples=samples,
        psp_json=psp_json_str,
        task_type=task_type,
        task_input=task_input,
        round1_draft=round1_draft,
        round1_scores_json=round1_scores_json,
    )


def _extract_section(text: str, marker: str) -> str:
    import re
    match = re.search(
        re.escape(marker) + r'\s*(.*?)(?=\n[A-Z][A-Z ]+(?:\([^)]*\))?:\n|$)',
        text, re.DOTALL
    )
    if match:
        return match.group(1).strip()
    return ""


def _extract_json_block(text: str, marker: str) -> dict | None:
    import json, re
    try:
        pattern = re.escape(marker) + r'\s*```(?:json)?\s*(\{.*?\})\s*```'
        match = re.search(pattern, text, re.DOTALL)
        if match:
            return json.loads(match.group(1))
    except Exception:
        pass
    return None


def parse_judge_call1_response(response: str) -> tuple[str, dict | None]:
    draft  = _extract_section(response, "ROUND 1 DRAFT:")
    scores = _extract_json_block(response, "DIMENSION A SCORES (ROUND 1):")
    if not draft and scores is None:
        return response, None
    return draft, scores


def parse_judge_call2_response(response: str) -> tuple[str, dict | None]:
    draft  = _extract_section(response, "ROUND 2 DRAFT:")
    scores = _extract_json_block(response, "DIMENSION A SCORES (ROUND 2):")
    if not draft and scores is None:
        return response, None
    return draft, scores

