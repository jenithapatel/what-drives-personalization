"""
experiment_utils.py — shared helpers for the ARR follow-up experiments (notebooks 11–15).

Lives in code/ next to pag_prompts.py, pag_prompts_v2.py and pag_judge_eval.py.
Nothing here writes into data/, retrieved/ or predictions/. Every new file goes under
PROJECT_ROOT/experiments/.

Contents
  - paths and JSON helpers (atomic save, same as notebooks 04c and 07)
  - nested_subsets(): one fixed seed, 100 ⊂ 300 ⊂ 500 records per task. The subset depends only
    on data/ and retrieved/, which are identical on every machine, so all three generator projects
    get the same records without sharing a file. Compare the printed fingerprint across machines.
  - LoggedClient: the same call as FoundryClient in notebook 02 (one user message,
    max_completion_tokens=2048, no temperature), plus retries, a requests-per-minute limit, and a
    call log with prompt/completion tokens and latency for the cost table.
  - RubricJudge: the paper's GPT-5.4-nano judge, exactly as in notebook 04c.
  - Prompt variants of SP-Refine's two revision calls (JUDGE_CALL_1 / JUDGE_CALL_2 in
    pag_prompts_v2.py), made by exact text substitution so every other word stays identical:
      * no-profile control: the PSP block is removed and the two sentences that mention the PSP are
        reworded to point at the samples
      * free-form profile: the PSP block is relabelled as a free-form style description
  - FREEFORM_BUILDER prompt and profile-length helpers
  - LongLaMP baseline formatters (copied from notebook 02) for the timing run
  - metrics and paired statistics
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import threading
import time
from collections import deque
from pathlib import Path
from typing import Dict, List

import numpy as np

import pag_prompts_v2 as P2
from pag_judge_eval import build_final_eval_prompt

TASKS = ['generation_abstract', 'product_review_writing', 'topic_writing']
TASK_SHORT = {'generation_abstract': 'abstract', 'product_review_writing': 'review', 'topic_writing': 'topic'}
TASK_DISPLAY = {'generation_abstract': 'Abstract', 'product_review_writing': 'Review', 'topic_writing': 'Topic'}
DEFAULT_BASE_URL = os.environ.get('FOUNDRY_BASE_URL') or None   # e.g. https://<resource>.services.ai.azure.com/openai/v1/


# ── JSON helpers ────────────────────────────────────────────────────────────

def load_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + '.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def find_data_file(data_dir, task):
    short = TASK_SHORT[task]
    for p in [Path(data_dir) / f'{short}_test_full.json', Path(data_dir) / f'{short}_test.json']:
        if p.exists():
            return p
    raise FileNotFoundError(f'no full test file for {task} in {data_dir}')


def load_preds(pred_dir, task, method):
    """Return {id: text} for a prediction file, or None if it does not exist.
    Handles both {task, golds:[{id, output}]} and plain {id: text} files."""
    p = Path(pred_dir) / task / f'{method}.json'
    if not p.exists():
        return None
    d = load_json(p)
    if isinstance(d, dict) and 'golds' in d:
        return {g['id']: (g.get('output') or '') for g in d['golds']}
    return d


def load_task(project_root, task, k=4):
    """Records, retrieved profile entries and gold outputs for one task, keyed by record id."""
    root = Path(project_root)
    records = load_json(find_data_file(root / 'data', task))
    rets = load_json(root / 'retrieved' / f'{TASK_SHORT[task]}_contriever_k{k}.json')
    return {
        'records': {r['id']: r for r in records},
        'profiles': {r['id']: r.get('profile_entries', []) for r in rets},
        'indices': {r['id']: r.get('indices', []) for r in rets},
    }


# ── Nested subsets ──────────────────────────────────────────────────────────

def nested_subsets(project_root, task, td, seed=42, sizes=(100, 300, 500)):
    """Draw max(sizes) records once with `seed`; smaller subsets are prefixes, so 100 ⊂ 300 ⊂ 500.

    Eligible = has a gold output and at least one retrieved profile entry. That depends only on
    data/ and retrieved/, so every generator project draws the same ids. The draw is saved to
    experiments/subsets/<task>_seed<seed>.json and reused on later runs.
    """
    path = Path(project_root) / 'experiments' / 'subsets' / f'{task}_seed{seed}.json'
    n_max = max(sizes)
    if path.exists():
        ids = load_json(path)['ids']
    else:
        eligible = sorted(i for i, r in td['records'].items() if r.get('output') and td['profiles'].get(i))
        ids = random.Random(seed).sample(eligible, min(n_max, len(eligible)))
        save_json({'task': task, 'seed': seed, 'n_eligible': len(eligible), 'ids': ids}, path)
    fp = hashlib.sha1(','.join(map(str, ids)).encode()).hexdigest()[:10]
    return {n: ids[:n] for n in sizes}, fp


# ── Rate limiter ────────────────────────────────────────────────────────────

class _Throttle:
    def __init__(self, rpm):
        self.rpm, self.ts, self.lock = rpm, deque(), threading.Lock()

    def wait(self):
        while True:
            with self.lock:
                now = time.time()
                while self.ts and now - self.ts[0] > 60:
                    self.ts.popleft()
                if len(self.ts) < self.rpm:
                    self.ts.append(now)
                    return
                pause = 60 - (now - self.ts[0]) + 0.05
            time.sleep(pause)


# ── Generator / reviser client with a call log ──────────────────────────────

class LoggedClient:
    """Same request as FoundryClient in notebook 02, plus retries, an RPM limit and a call log.

    Every call appends one line to `log_path` (JSONL):
      {time, role, deployment, tag, task, id, prompt_tokens, completion_tokens, latency_s, ok}
    The cost table in notebook 15 is computed from these logs.
    """

    def __init__(self, api_key, base_url, deployment, log_path, role='generator', rpm=250,
                 max_output_tokens=2048, max_retries=4):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key, base_url=base_url or DEFAULT_BASE_URL)
        self.deployment, self.role = deployment, role
        self.max_output_tokens, self.max_retries = max_output_tokens, max_retries
        self.throttle = _Throttle(rpm)
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_lock = threading.Lock()

    def _log(self, row):
        with self._log_lock:
            with open(self.log_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps(row) + '\n')

    def generate(self, prompt, tag='', task='', rec_id='', json_mode=False):
        kwargs = {'model': self.deployment,
                  'messages': [{'role': 'user', 'content': prompt}],
                  'max_completion_tokens': self.max_output_tokens}
        if json_mode:
            kwargs['response_format'] = {'type': 'json_object'}
        last = None
        for attempt in range(self.max_retries):
            self.throttle.wait()
            t0 = time.time()
            try:
                resp = self.client.chat.completions.create(**kwargs)
            except Exception as e:
                last = e
                time.sleep(min(60, 5 * 2 ** attempt))
                continue
            text = resp.choices[0].message.content or ''
            u = getattr(resp, 'usage', None)
            self._log({'time': time.time(), 'role': self.role, 'deployment': self.deployment, 'tag': tag,
                       'task': task, 'id': rec_id, 'latency_s': round(time.time() - t0, 3),
                       'prompt_tokens': getattr(u, 'prompt_tokens', None),
                       'completion_tokens': getattr(u, 'completion_tokens', None),
                       'finish_reason': resp.choices[0].finish_reason, 'ok': bool(text.strip())})
            return text
        raise RuntimeError(f'{self.deployment}: {tag} {task}/{rec_id} failed after {self.max_retries} tries: {last}')


# ── The paper's judge (GPT-5.4-nano), exactly as notebook 04c ───────────────

A_KEYS = ['A1_lexical_match', 'A2_syntactic_match', 'A3_tone_formality', 'A4_discourse_structure', 'A5_formatting']
B_KEYS = ['B1_content_coverage', 'B2_factual_consistency', 'B3_fluency_coherence', 'B4_length_appropriateness']


def parse_rubric(text):
    """Notebook 04c's parser: both dimensions must be complete; means are recomputed from the criteria."""
    obj = None
    for cand in [re.search(r'```(?:json)?\s*(\{.*\})\s*```', text, re.S), re.search(r'(\{.*\})', text, re.S)]:
        if cand:
            try:
                obj = json.loads(cand.group(1))
                break
            except Exception:
                continue
    if not isinstance(obj, dict):
        return None
    a, b = obj.get('dimension_a') or {}, obj.get('dimension_b') or {}

    def ok(v):
        return isinstance(v, (int, float)) and 1 <= v <= 5
    if not all(ok(a.get(k)) for k in A_KEYS) or not all(ok(b.get(k)) for k in B_KEYS):
        return None
    a = {k: a[k] for k in A_KEYS}
    b = {k: b[k] for k in B_KEYS}
    a['style_fidelity_score'] = round(float(np.mean([a[k] for k in A_KEYS])), 3)
    b['task_quality_score'] = round(float(np.mean([b[k] for k in B_KEYS])), 3)
    return {'dimension_a': a, 'dimension_b': b}


def empty_rubric(score=1):
    a = {k: score for k in A_KEYS}
    b = {k: score for k in B_KEYS}
    a['style_fidelity_score'] = float(score)
    b['task_quality_score'] = float(score)
    return {'dimension_a': a, 'dimension_b': b, 'empty_prediction': True}


class RubricJudge:
    """Notebook 04c's judge call: system message, JSON mode, reasoning_effort='low', 4,000 tokens, retries."""

    SYSTEM = 'You are an expert writing evaluator. Return ONLY the requested JSON.'

    def __init__(self, api_key, base_url, deployment, log_path=None, rpm=300, reasoning_effort='low',
                 max_output_tokens=4000, max_retries=4):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key, base_url=base_url or DEFAULT_BASE_URL)
        self.deployment = deployment
        self.reasoning_effort, self.use_json = reasoning_effort, True
        self.max_output_tokens, self.max_retries = max_output_tokens, max_retries
        self.throttle = _Throttle(rpm)
        self.log_path = Path(log_path) if log_path else None
        self._lock = threading.Lock()

    def _call(self, prompt):
        self.throttle.wait()
        kw = {'model': self.deployment, 'max_completion_tokens': self.max_output_tokens,
              'messages': [{'role': 'system', 'content': self.SYSTEM}, {'role': 'user', 'content': prompt}]}
        if self.reasoning_effort:
            kw['reasoning_effort'] = self.reasoning_effort
        if self.use_json:
            kw['response_format'] = {'type': 'json_object'}
        try:
            r = self.client.chat.completions.create(**kw)
        except Exception as e:
            msg = str(e).lower()
            if 'reasoning_effort' in msg and self.reasoning_effort:
                self.reasoning_effort = None
                return self._call(prompt)
            if 'response_format' in msg and self.use_json:
                self.use_json = False
                return self._call(prompt)
            raise
        return r

    def score(self, task, task_input, generated, gold, tag='', rec_id=''):
        if not (generated or '').strip():
            return empty_rubric()
        prompt = build_final_eval_prompt(task_input, task, generated, gold)
        last = ''
        for attempt in range(self.max_retries):
            t0 = time.time()
            try:
                r = self._call(prompt)
            except Exception as e:
                last = f'API error: {e}'
                time.sleep(min(60, 5 * 2 ** attempt))
                continue
            text = r.choices[0].message.content or ''
            if self.log_path:
                u = getattr(r, 'usage', None)
                with self._lock, open(self.log_path, 'a', encoding='utf-8') as f:
                    f.write(json.dumps({'time': time.time(), 'role': 'judge', 'deployment': self.deployment,
                                        'tag': tag, 'task': task, 'id': rec_id,
                                        'latency_s': round(time.time() - t0, 3),
                                        'prompt_tokens': getattr(u, 'prompt_tokens', None),
                                        'completion_tokens': getattr(u, 'completion_tokens', None)}) + '\n')
            s = parse_rubric(text)
            if s:
                return s
            last = f'unparseable (finish_reason={r.choices[0].finish_reason}): {text[:200]!r}'
        raise RuntimeError(f'judge {task}/{tag}/{rec_id}: failed after {self.max_retries} tries — {last}')


# ── Prompt variants of SP-Refine's revision calls ───────────────────────────

_PSP_BLOCK_1 = ("═══════════════════════\n"
                "PERSONAL STYLE PROFILE (PSP)\n"
                "(structured style specification extracted from the author's writing history)\n"
                "═══════════════════════\n"
                "{psp_json}\n\n")
_PSP_BLOCK_2 = ("═══════════════════════\n"
                "PERSONAL STYLE PROFILE (PSP)\n"
                "═══════════════════════\n"
                "{psp_json}\n\n")
_STEP1_HEAD = 'STEP 1 — PSP-CONDITIONED REVISION'
_STEP1_TEXT = ('Using the PSP and writing samples as style anchors, revise the initial draft to better match '
               "the author's style. Apply every applicable PSP field: sentence length, voice, hedging, "
               'transitional phrases, paragraph density, and formatting.')


def _sub(text, old, new):
    assert text.count(old) == 1, f'expected exactly one occurrence of {old[:60]!r}'
    return text.replace(old, new)


# Control: no profile anywhere. Only the PSP block and the two PSP sentences change.
CONTROL_CALL_1 = _sub(_sub(_sub(P2.JUDGE_CALL_1, _PSP_BLOCK_1, ''),
                           _STEP1_HEAD, 'STEP 1 — STYLE REVISION'),
                      _STEP1_TEXT,
                      'Using the writing samples as style anchors, revise the initial draft to better match '
                      "the author's style: sentence length, voice, hedging, transitional phrases, paragraph "
                      'density, and formatting.')
CONTROL_CALL_2 = _sub(P2.JUDGE_CALL_2, _PSP_BLOCK_2, '')
for _p in (CONTROL_CALL_1, CONTROL_CALL_2):
    assert 'PSP' not in _p and '{psp_json}' not in _p and 'STYLE PROFILE' not in _p

# Free-form profile: same slot, relabelled; the description replaces the PSP JSON.
_FF_BLOCK_1 = ("═══════════════════════\n"
               "AUTHOR STYLE DESCRIPTION\n"
               "(free-form description of the author's style, written from the author's writing history)\n"
               "═══════════════════════\n"
               "{psp_json}\n\n")
_FF_BLOCK_2 = ("═══════════════════════\n"
               "AUTHOR STYLE DESCRIPTION\n"
               "═══════════════════════\n"
               "{psp_json}\n\n")
FREEFORM_CALL_1 = _sub(_sub(_sub(P2.JUDGE_CALL_1, _PSP_BLOCK_1, _FF_BLOCK_1),
                            _STEP1_HEAD, 'STEP 1 — STYLE-DESCRIPTION-CONDITIONED REVISION'),
                       _STEP1_TEXT,
                       'Using the style description and writing samples as style anchors, revise the initial '
                       "draft to better match the author's style. Apply everything in the style description that "
                       'applies here: sentence length, voice, hedging, transitional phrases, paragraph density, '
                       'and formatting.')
FREEFORM_CALL_2 = _sub(P2.JUDGE_CALL_2, _PSP_BLOCK_2, _FF_BLOCK_2)
for _p in (FREEFORM_CALL_1, FREEFORM_CALL_2):
    assert 'PSP' not in _p and 'STYLE PROFILE' not in _p


def _fill(template, profile_entries, task, task_input, profile_text=None, **kw):
    fields = dict(numbered_samples=P2.build_samples_block(profile_entries, task),
                  task_type=P2.TASK_TYPE_DESCRIPTIONS[task], task_input=task_input, **kw)
    if '{psp_json}' in template:
        fields['psp_json'] = profile_text
    return template.format(**fields)


def build_revision_prompts(arm):
    """Return (round1_builder, round2_builder) for an arm: 'styleprism', 'control' or 'freeform'.

    round1_builder(profile_entries, task, task_input, initial_draft, profile_text=None)
    round2_builder(profile_entries, task, task_input, round1_draft, round1_scores_json, profile_text=None)
    """
    t1, t2 = {'styleprism': (P2.JUDGE_CALL_1, P2.JUDGE_CALL_2),
              'control': (CONTROL_CALL_1, CONTROL_CALL_2),
              'freeform': (FREEFORM_CALL_1, FREEFORM_CALL_2)}[arm]

    def r1(profile_entries, task, task_input, initial_draft, profile_text=None):
        return _fill(t1, profile_entries, task, task_input, profile_text, initial_draft=initial_draft)

    def r2(profile_entries, task, task_input, round1_draft, round1_scores_json, profile_text=None):
        return _fill(t2, profile_entries, task, task_input, profile_text,
                     round1_draft=round1_draft, round1_scores_json=round1_scores_json)
    return r1, r2


# ── Round parsers ───────────────────────────────────────────────────────────
# pag_prompts_v2's parsers (used in notebook 02 and the October runs) fail in two ways:
#   (a) the model writes the header differently ("**ROUND 2 DRAFT**", "Round 2 draft:") → empty draft → the
#       notebook falls back to the previous round's text, silently skipping a revision;
#   (b) the model omits the "DIMENSION A SCORES (ROUND n):" header → the scores JSON is kept inside the draft.
# These versions accept header variants and always cut the text at the scores block.

_SCORES_START = re.compile(r'\n?[ \t>*#_]*(?:DIMENSION\s+A\s+SCORES|```\s*json|\{\s*"round"\s*:)', re.I)


def clean_draft(text, n=None):
    """Remove a leading 'ROUND n DRAFT' header line and anything from the scores block on."""
    t = text or ''
    m = _SCORES_START.search(t)
    if m:
        t = t[:m.start()]
    t = re.sub(r'^\s*[*#_>\s]*ROUND\s*\d\s*DRAFT[^\n]*\n', '', t, flags=re.I)
    return t.strip().strip('*').strip()


def _scores_json(text):
    for m in re.finditer(r'\{.*?\}\s*(?=```|$)', text or '', re.S):
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and ('dimension_a_scores' in obj or 'style_fidelity_score' in obj):
                return obj
        except Exception:
            continue
    m = re.search(r'\{\s*"round".*\}', text or '', re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    return None


def _parse_round(response, n, strict):
    draft, scores = strict(response) if strict else (None, None)
    text = response or ''
    if draft and draft is not response and draft.strip() != text.strip():
        draft = clean_draft(draft, n)
    else:
        m = re.search(rf'ROUND\s*{n}\s*DRAFT[^\n]*\n', text, re.I)
        draft = clean_draft(text[m.end():] if m else text, n)
    if scores is None:
        scores = _scores_json(text)
    return draft, scores


def parse_round1(response):
    return _parse_round(response, 1, P2.parse_judge_call1_response)


def parse_round2(response):
    return _parse_round(response, 2, P2.parse_judge_call2_response)


JUNK_PATTERN = re.compile(r'ROUND \d DRAFT|DIMENSION A SCORES|"dimension_a_scores"|```json', re.I)


# ── Free-form profile ───────────────────────────────────────────────────────

FREEFORM_BUILDER = """You are an expert computational linguist specializing in writing analysis. Below are {n} writing samples from ONE author. Read all carefully and describe this author's writing style.

Rules:
- Base all claims on the text
- Do NOT infer patterns not present

═══════════════════════
SAMPLES
═══════════════════════
{samples}
═══════════════════════

Describe this author's writing style in plain prose of about {target_words} words. Do not use headings, lists, or JSON.

Return ONLY the description.
"""


def build_freeform_prompt(profile_entries, task, target_words):
    return FREEFORM_BUILDER.format(n=len(profile_entries), samples=P2.build_samples_block(profile_entries, task),
                                   target_words=int(target_words))


def _string_leaves(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _string_leaves(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _string_leaves(v)
    elif isinstance(obj, (int, float, bool)) and not isinstance(obj, bool):
        yield str(obj)


def psp_word_count(psp_json_str):
    """Words in a StylePrism profile's values (field names and JSON syntax are not counted)."""
    try:
        obj = json.loads(psp_json_str)
    except Exception:
        return len(re.findall(r'\w+', psp_json_str or ''))
    return sum(len(s.split()) for s in _string_leaves(obj))


def word_count(text):
    return len((text or '').split())


# ── LongLaMP baseline prompt (notebook 02's formatters, unchanged) — used by the timing run ──

def _profile_block(profile_entries):
    lines = []
    for i, entry in enumerate(profile_entries or [], 1):
        text = entry.get('text', '').strip()
        if not text:
            if 'abstract' in entry:
                text = f"Title: {entry.get('title','')}\nAbstract: {entry.get('abstract','')}".strip()
            elif 'reviewText' in entry:
                parts = []
                if entry.get('overall'):     parts.append(f"Rating: {entry['overall']}")
                if entry.get('description'): parts.append(f"Product: {entry['description']}")
                if entry.get('summary'):     parts.append(f"Summary: {entry['summary']}")
                if entry.get('reviewText'):  parts.append(f"Review: {entry['reviewText']}")
                text = '\n'.join(parts)
            elif 'output' in entry:
                text = f"Summary: {entry.get('input','')}\nPost: {entry.get('output','')}".strip()
        if text:
            lines.append(f'[Profile entry {i}]\n{text}')
    return '\n\n'.join(lines)


_BASES = {
    'generation_abstract': ('You are a scientific writing assistant. '
                            'Given the paper title and keywords below, write a complete abstract.\n\n{x}\n\nAbstract:'),
    'product_review_writing': ('You are a product reviewer. '
                               'Given the product description, rating, and experience summary below, '
                               'write a detailed review.\n\n{x}\n\nReview:'),
    'topic_writing': ('You are writing a Reddit post. '
                      'Given the post summary below, write the full post content.\n\n{x}\n\nPost:'),
}


def build_longlamp_prompt(task, task_input, profile_entries):
    profile = _profile_block(profile_entries)
    base = _BASES[task].format(x=task_input)
    return (f"Below are examples of this user's previous writing:\n\n{profile}\n\n---\n\n{base}"
            if profile else base)


# ── Metrics and paired statistics ───────────────────────────────────────────

def corpus_metrics_fn(repo_dir):
    """LongLaMP's compute_metrics (as in notebooks 03 and 07), else HF evaluate."""
    import sys
    try:
        sys.path.insert(0, str(Path(repo_dir) / 'longLaMP'))
        from metrics.generation_metrics import compute_metrics

        def f(preds, refs):
            m = compute_metrics(preds, refs)
            return {'R-1': m['rouge-1'], 'R-L': m['rouge-L'], 'MET': m['meteor']}
        return f, 'LongLaMP compute_metrics'
    except Exception as e:
        import evaluate
        rouge, meteor = evaluate.load('rouge'), evaluate.load('meteor')

        def f(preds, refs):
            r = rouge.compute(predictions=preds, references=refs)
            m = meteor.compute(predictions=preds, references=refs)
            return {'R-1': r['rouge1'], 'R-L': r['rougeL'], 'MET': m['meteor']}
        return f, f'HF evaluate (LongLaMP metrics not importable: {e})'


_SCORER = None


def per_record_metrics(preds, refs):
    """Per-record ROUGE-1 / ROUGE-L F1 (rouge_score, stemmed) and METEOR (nltk), for paired tests.
    Corpus means can differ slightly from LongLaMP's compute_metrics; report those for the table."""
    global _SCORER
    from rouge_score import rouge_scorer
    from nltk.translate.meteor_score import meteor_score
    if _SCORER is None:
        _SCORER = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
    r1, rl, met = [], [], []
    for p, r in zip(preds, refs):
        s = _SCORER.score(r, p)
        r1.append(s['rouge1'].fmeasure)
        rl.append(s['rougeL'].fmeasure)
        met.append(meteor_score([r.split()], p.split()))
    return {'R-1': np.array(r1), 'R-L': np.array(rl), 'MET': np.array(met)}


def paired_test(x, y, n_boot=10000, seed=42):
    """Paired comparison of y vs x on the same records.
    Returns mean(y-x), 95% bootstrap CI, two-sided bootstrap p, Wilcoxon p, and wins/ties/losses."""
    from scipy.stats import wilcoxon
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = ~(np.isnan(x) | np.isnan(y))
    d = (y - x)[keep]
    if len(d) < 2:
        return {'n': len(d), 'diff': np.nan, 'ci_low': np.nan, 'ci_high': np.nan, 'p_boot': np.nan, 'p_wilcoxon': np.nan,
                'wins': 0, 'ties': 0, 'losses': 0}
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    # two-sided bootstrap p: share of resampled means on the other side of zero, doubled
    p_boot = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
    try:
        p_w = wilcoxon(d, zero_method='wilcox').pvalue if np.any(d != 0) else 1.0
    except ValueError:
        p_w = np.nan
    return {'n': int(len(d)), 'diff': float(d.mean()), 'ci_low': float(np.percentile(bs, 2.5)),
            'ci_high': float(np.percentile(bs, 97.5)), 'p_boot': float(p_boot), 'p_wilcoxon': float(p_w),
            'wins': int((d > 0).sum()), 'ties': int((d == 0).sum()), 'losses': int((d < 0).sum())}


def judge_value(scores, rec_id, key, dim):
    """dim: 'A' → style_fidelity_score, 'B' → task_quality_score, or a criterion key like 'A5_formatting'."""
    s = (scores.get(rec_id) or {}).get(key) or {}
    if dim == 'A':
        return (s.get('dimension_a') or {}).get('style_fidelity_score', np.nan)
    if dim == 'B':
        return (s.get('dimension_b') or {}).get('task_quality_score', np.nan)
    d = s.get('dimension_a') if dim.startswith('A') else s.get('dimension_b')
    return (d or {}).get(dim, np.nan)


# ── Item 5: wrapper leakage and stripped extraction ─────────────────────────
# build_samples_block() wraps each sample in a banner and field labels ("━━ SAMPLE 1 ━━", "Summary:",
# "Review:", "Rating:", ...). Saved profiles quote these as the author's habits (e.g. section_naming_style
# evidence ["Summary:", "Review:"]). The stripped variant shows extraction only the author's text of the
# type the task generates, with a plain separator, and adds one rule saying the separator is not the author's.

WRAPPER_PATTERNS = {
    'sample_banner': r'━━|SAMPLE \d',
    'field_label': r'\b(?:Title|Abstract|Summary|Post|Rating|Product|Review):',
}


def wrapper_flags(profile_text):
    """Which wrapper patterns occur anywhere in a profile string."""
    return {k: bool(re.search(p, profile_text or '')) for k, p in WRAPPER_PATTERNS.items()}


def is_valid_json(s):
    try:
        json.loads(s)
        return True
    except Exception:
        return False


def author_text(entry, task):
    """The author-written text of the same type the task generates, with no labels."""
    if task == 'generation_abstract':
        words = (entry.get('abstract') or '').split()
        return ' '.join(words[:750])          # same 750-word cap as format_sample_for_psp
    if task == 'product_review_writing':
        return entry.get('reviewText') or ''
    if task == 'topic_writing':
        return entry.get('output') or entry.get('content') or ''
    raise ValueError(task)


SAMPLE_SEPARATOR = '=========='


def build_stripped_samples_block(profile_entries, task):
    return f'\n\n{SAMPLE_SEPARATOR}\n\n'.join(author_text(e, task).strip() for e in profile_entries)


_PSP_RULES_OLD = '- If not observable, write: "not observable from samples"\n'
_PSP_RULES_NEW = (_PSP_RULES_OLD +
                  f'- The {SAMPLE_SEPARATOR} lines only separate the samples; they are not part of the author\'s writing\n')
STRIPPED_PSP_BUILDER = _sub(P2.PSP_BUILDER, _PSP_RULES_OLD, _PSP_RULES_NEW)


def build_stripped_psp_prompt(profile_entries, task):
    return STRIPPED_PSP_BUILDER.format(n=len(profile_entries),
                                       samples=build_stripped_samples_block(profile_entries, task))


# ── Item 6: a third revision round ──────────────────────────────────────────
# JUDGE_CALL_2 relabelled one round later (Round 1 → Round 2, Round 2 → Round 3); every other word is the same.

def _shift_round(t):
    t = t.replace('ROUND 2', 'ROUND 3').replace('Round 2', 'Round 3').replace('"round": 2', '"round": 3')
    t = t.replace('ROUND 1', 'ROUND 2').replace('Round 1', 'Round 2')
    return t


ROUND3_CALL = _shift_round(P2.JUDGE_CALL_2)
CONTROL_ROUND3_CALL = _shift_round(CONTROL_CALL_2)
assert 'ROUND 3 DRAFT:' in ROUND3_CALL and 'ROUND 1' not in ROUND3_CALL


def build_round3_prompt(arm, profile_entries, task, task_input, round2_draft, round2_scores_json, profile_text=None):
    t = ROUND3_CALL if arm == 'styleprism' else CONTROL_ROUND3_CALL
    # the placeholders keep their original names (round1_draft / round1_scores_json)
    return _fill(t, profile_entries, task, task_input, profile_text,
                 round1_draft=round2_draft, round1_scores_json=round2_scores_json)


def _strict3(response):
    draft = P2._extract_section(response, 'ROUND 3 DRAFT:')
    scores = P2._extract_json_block(response, 'DIMENSION A SCORES (ROUND 3):')
    if not draft and scores is None:
        return response, None
    return draft, scores


def parse_round3(response):
    return _parse_round(response, 3, _strict3)


# ── Item 3a: second judge (Claude Haiku via Azure AI Foundry) ───────────────

class ClaudeJudgeClient:
    """Text-in/text-out client for the second judge.

    sdk='anthropic': Anthropic Messages API on the Foundry endpoint, exactly as the deployment's Python sample:
                     anthropic.Anthropic(base_url=<resource endpoint>/anthropic, api_key=...).
    sdk='openai'   : OpenAI-compatible chat completions on the Foundry endpoint (…/openai/v1/).
    Use whichever matches the Python sample that came with the deployment.
    """

    def __init__(self, api_key, base_url, deployment, sdk='anthropic', log_path=None, rpm=200,
                 max_output_tokens=1500, max_retries=4):
        self.sdk, self.deployment = sdk, deployment
        if sdk == 'anthropic':
            import anthropic
            # same call as the Foundry sample: anthropic.Anthropic(base_url=f"{ENDPOINT}/anthropic", api_key=...)
            self.client = anthropic.Anthropic(api_key=api_key, base_url=base_url.rstrip('/'))
        else:
            from openai import OpenAI
            self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.max_output_tokens, self.max_retries = max_output_tokens, max_retries
        self.throttle = _Throttle(rpm)
        self.log_path = Path(log_path) if log_path else None
        self._lock = threading.Lock()

    def call(self, system, prompt, tag='', task='', rec_id=''):
        last = None
        for attempt in range(self.max_retries):
            self.throttle.wait()
            t0 = time.time()
            try:
                if self.sdk == 'anthropic':
                    r = self.client.messages.create(model=self.deployment, max_tokens=self.max_output_tokens,
                                                    system=system, messages=[{'role': 'user', 'content': prompt}])
                    text = ''.join(getattr(b, 'text', '') for b in r.content)
                    pt, ct = r.usage.input_tokens, r.usage.output_tokens
                else:
                    r = self.client.chat.completions.create(
                        model=self.deployment, max_completion_tokens=self.max_output_tokens,
                        messages=[{'role': 'system', 'content': system}, {'role': 'user', 'content': prompt}])
                    text = r.choices[0].message.content or ''
                    pt, ct = r.usage.prompt_tokens, r.usage.completion_tokens
            except Exception as e:
                last = e
                time.sleep(min(60, 5 * 2 ** attempt))
                continue
            if self.log_path:
                with self._lock, open(self.log_path, 'a', encoding='utf-8') as f:
                    f.write(json.dumps({'time': time.time(), 'role': 'judge2', 'deployment': self.deployment, 'tag': tag,
                                        'task': task, 'id': rec_id, 'latency_s': round(time.time() - t0, 3),
                                        'prompt_tokens': pt, 'completion_tokens': ct}) + '\n')
            return text
        raise RuntimeError(f'{self.deployment}: {tag} {task}/{rec_id} failed after {self.max_retries} tries: {last}')


def parse_rubric_lenient(text):
    """parse_rubric, and if the JSON is invalid (e.g. unescaped quotes in evaluation_notes, or the answer cut off
    after the scores) read the nine criterion scores directly. Means are recomputed from them either way."""
    s = parse_rubric(text)
    if s:
        return s
    vals = {}
    for k in A_KEYS + B_KEYS:
        m = re.search(rf'"{k}"\s*:\s*([1-5])(?![0-9.])', text or '')
        if not m:
            return None
        vals[k] = int(m.group(1))
    a = {k: vals[k] for k in A_KEYS}
    b = {k: vals[k] for k in B_KEYS}
    a['style_fidelity_score'] = round(float(np.mean([a[k] for k in A_KEYS])), 3)
    b['task_quality_score'] = round(float(np.mean([b[k] for k in B_KEYS])), 3)
    return {'dimension_a': a, 'dimension_b': b, 'parsed_leniently': True}


def rubric_with(client, task, task_input, generated, gold, tag='', rec_id='', max_retries=3):
    """The paper's rubric (FINAL_EVAL_PROMPT, 04c system message) scored by another client."""
    if not (generated or '').strip():
        return empty_rubric()
    prompt = build_final_eval_prompt(task_input, task, generated, gold)
    text = ''
    for _ in range(max_retries):
        text = client.call(RubricJudge.SYSTEM, prompt, tag=tag, task=task, rec_id=rec_id)
        s = parse_rubric_lenient(text)
        if s:
            return s
    raise RuntimeError(f'unparseable rubric for {task}/{tag}/{rec_id}: …{text[-300:]!r}')


PAIRWISE_SYSTEM = 'You are an expert in authorship and writing style. Return ONLY the requested JSON.'

PAIRWISE_PROMPT = """Below are {n} texts written by ONE author, followed by two candidate texts (A and B) written for a new task. Judge which candidate better matches this author's writing style: word choice, sentence length and structure, tone and formality, how the text opens, moves and closes, and formatting. Ignore which candidate is more correct, more complete or better written; judge style only. If they match the author equally well, answer "tie".

═══════════════════════
TEXTS BY THE AUTHOR
═══════════════════════
{author_texts}

═══════════════════════
NEW TASK
═══════════════════════
Task type: {task_type}

═══════════════════════
CANDIDATE A
═══════════════════════
{text_a}

═══════════════════════
CANDIDATE B
═══════════════════════
{text_b}

Return ONLY this JSON:
{{"reason": "<one sentence>", "winner": "A" | "B" | "tie"}}
"""


def build_pairwise_prompt(author_texts, task, text_a, text_b):
    blocks = f'\n\n{SAMPLE_SEPARATOR}\n\n'.join(t.strip() for t in author_texts)
    return PAIRWISE_PROMPT.format(n=len(author_texts), author_texts=blocks,
                                  task_type=P2.TASK_TYPE_DESCRIPTIONS[task], text_a=text_a, text_b=text_b)


def parse_pairwise(text):
    m = re.search(r'\{.*\}', text or '', re.S)
    if m:
        try:
            w = str(json.loads(m.group(0)).get('winner', '')).strip().upper()
            return {'A': 'A', 'B': 'B', 'TIE': 'tie'}.get(w)
        except Exception:
            pass
    m = re.search(r'"winner"\s*:\s*"?(A|B|tie)', text or '', re.I)
    return {'A': 'A', 'B': 'B', 'TIE': 'tie'}.get(m.group(1).upper()) if m else None


def normalize_entry(entry, task):
    """Same field fix as notebook 01 (topic_writing: summary/content → input/output)."""
    if task == 'topic_writing':
        return {**entry, 'input': entry.get('summary', entry.get('input', '')),
                'output': entry.get('content', entry.get('output', ''))}
    return entry


def held_out_texts(record, retrieved_indices, task, n=3, seed=42):
    """Up to n of the user's own texts that were NOT among the retrieved samples (and are not the reference).
    Falls back to retrieved samples only if the user has too few other texts; returns (texts, n_held_out)."""
    prof = [normalize_entry(e, task) for e in (record.get('profile') or [])]
    gold = (record.get('output') or '').strip()
    idx = set(retrieved_indices or [])
    pool = [author_text(e, task) for j, e in enumerate(prof) if j not in idx]
    pool = [t for t in pool if t.strip() and t.strip() != gold]
    rng = random.Random(f'{seed}-{record.get("id")}')
    pick = rng.sample(pool, min(n, len(pool)))
    n_held = len(pick)
    if len(pick) < n:
        extra = [author_text(prof[j], task) for j in (retrieved_indices or []) if j < len(prof)]
        pick += [t for t in extra if t.strip()][: n - len(pick)]
    return pick, n_held


# ── Short profile (profile-length sensitivity): StylePrism with evidence and avoid-lists removed ──

def short_profile(psp_json_str):
    """Keep every StylePrism aspect's pattern and numeric/categorical fields; drop 'evidence' and 'avoid'.
    Truncated (invalid) JSON is handled by deleting those fields with regexes."""
    try:
        obj = json.loads(psp_json_str)

        def strip(x):
            if isinstance(x, dict):
                return {k: strip(v) for k, v in x.items() if k not in ('evidence', 'avoid')}
            if isinstance(x, list):
                return [strip(v) for v in x]
            return x
        return json.dumps(strip(obj), indent=2, ensure_ascii=False)
    except Exception:
        s = re.sub(r'"evidence"\s*:\s*\[(?:[^\[\]]|\\.)*?\]\s*,?', '', psp_json_str or '', flags=re.S)
        s = re.sub(r'"avoid"\s*:\s*"(?:[^"\\]|\\.)*"\s*,?', '', s, flags=re.S)
        return s
