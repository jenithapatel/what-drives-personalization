"""
experiment_analysis.py — analysis for notebooks 17 and 18. No API calls.

Lives in code/ next to experiment_utils.py. Reads every generator's project folder (or the shared copies), writes only
under <PROJECT_ROOT>/experiments/analysis/.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd

import experiment_utils as U
import pag_prompts_v2 as P2

TASKS = U.TASKS
METRICS = ['R-1', 'R-L', 'MET']


# ── Loading ─────────────────────────────────────────────────────────────────

def load_json_if(p, default=None):
    p = Path(p)
    return U.load_json(p) if p.exists() else default


def load_generator(root, task):
    """Everything one generator has for one task: October outputs, judge scores, notebook 11–16 outputs."""
    root = Path(root)
    d = {'preds': {}, 'judge': {}, 'arms': {}, 'arm_judge': {}, 'psp': None}
    for m in ['longlamp_rag', 'pag_1step', 'pag_full', 'pag_judge_v2', 'no_profile']:
        p = U.load_preds(root / 'predictions', task, m)
        if p is not None:
            d['preds'][m] = p
    d['judge'] = load_json_if(root / 'predictions' / task / 'judge_gpt54nano_scores.json', {})
    d['psp'] = load_json_if(root / 'predictions' / task / 'psp_cache.json')
    variants = {'matched_control': ['refine_fresh', 'control_noprofile'], 'freeform': ['freeform'],
                'stripped_wrappers': ['refine_stripped'], 'short_profile': ['refine_short']}
    for folder, arms in variants.items():
        jf = load_json_if(root / 'experiments' / folder / task / 'judge_gpt54nano_scores.json', {})
        for arm in arms:
            meta = load_json_if(root / 'experiments' / folder / task / f'{arm}.json')
            if meta:
                d['arms'][arm] = {g['id']: g for g in meta['golds']}
                for i, v in jf.items():
                    for k, s in v.items():
                        if k.startswith(arm + '_'):
                            d['arm_judge'].setdefault(i, {})[k] = s
    return d


def bad_ids(d):
    """Records excluded everywhere (same rule as notebook 14): a notebook-11 arm with an unparsed round or scores
    text left in the output, plus October SP-Refine outputs with scores text left in."""
    bad = set()
    for arm in ['refine_fresh', 'control_noprofile']:
        for i, g in d['arms'].get(arm, {}).items():
            if not (g.get('parse_ok_r1', True) and g.get('parse_ok_r2', True)) \
                    or U.JUNK_PATTERN.search(g['r1']) or U.JUNK_PATTERN.search(g['r2']):
                bad.add(i)
    for i, t in d['preds'].get('pag_judge_v2', {}).items():
        if U.JUNK_PATTERN.search(t or ''):
            bad.add(i)
    return bad


def texts_for(d, key):
    """{id: text} for a method key: October methods by name, or '<arm>_r1/_r2' for notebook 11–16 arms."""
    if key in d['preds']:
        return d['preds'][key]
    for arm, rows in d['arms'].items():
        for r in ['r1', 'r2']:
            if key == f'{arm}_{r}':
                return {i: g[r] for i, g in rows.items()}
    return {}


def judge_for(d, i, key, dim):
    src = d['arm_judge'] if key not in d['preds'] else d['judge']
    return U.judge_value(src, i, key, dim)


# ── Per-record metrics with an on-disk cache ────────────────────────────────

def per_record_cached(cache_dir, gen, task, key, texts, records):
    """Per-record R-1, R-L, METEOR for {id: text}; cached by content so reruns are instant."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    ids = sorted(i for i in texts if i in records and records[i].get('output'))
    h = hashlib.sha1(json.dumps([[i, texts[i]] for i in ids]).encode()).hexdigest()[:12]
    p = cache_dir / f'{gen}__{task}__{key}__{h}.csv'
    if p.exists():
        return pd.read_csv(p, dtype={'id': str}).set_index('id')
    m = U.per_record_metrics([texts[i] for i in ids], [records[i]['output'] for i in ids])
    df = pd.DataFrame({'id': ids, **{k: v for k, v in m.items()}}).set_index('id')
    df.to_csv(p)
    return df


def compare(gen, task, d, records, cache_dir, y, x, ids=None, seed=42, label=None):
    """Paired tests of method y vs x on records both have (optionally restricted to `ids`)."""
    ty, tx = texts_for(d, y), texts_for(d, x)
    common = sorted(set(ty) & set(tx) & set(records))
    if ids is not None:
        common = [i for i in common if i in set(ids)]
    if not common:
        return []
    my = per_record_cached(cache_dir, gen, task, y, {i: ty[i] for i in common}, records).loc[common]
    mx = per_record_cached(cache_dir, gen, task, x, {i: tx[i] for i in common}, records).loc[common]
    rows = []
    for met in METRICS:
        rows.append({'generator': gen, 'task': U.TASK_DISPLAY[task], 'comparison': label or f'{y} vs {x}', 'metric': met,
                     **U.paired_test(mx[met].values, my[met].values, seed=seed)})
    for dim, name in [('A', 'DIM_A'), ('B', 'DIM_B')]:
        a = np.array([judge_for(d, i, y, dim) for i in common], float)
        b = np.array([judge_for(d, i, x, dim) for i in common], float)
        rows.append({'generator': gen, 'task': U.TASK_DISPLAY[task], 'comparison': label or f'{y} vs {x}', 'metric': name,
                     **U.paired_test(b, a, seed=seed)})
    return rows


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def summarize_counts(df, alpha=0.05):
    """'better in X / N, significant in Y' per comparison and metric family (reference-based vs judge)."""
    out = []
    df = df.copy()
    df['family'] = np.where(df.metric.isin(METRICS), 'ROUGE/METEOR', 'judge')
    for (comp, fam), g in df.groupby(['comparison', 'family'], sort=False):
        adj = holm(g.p_boot.values)
        out.append({'comparison': comp, 'family': fam, 'n_comparisons': len(g),
                    'better': int((g['diff'] > 0).sum()), 'worse': int((g['diff'] < 0).sum()),
                    'sig_better': int(((g['diff'] > 0) & (g.p_boot < alpha)).sum()),
                    'sig_worse': int(((g['diff'] < 0) & (g.p_boot < alpha)).sum()),
                    'sig_better_holm': int(((g['diff'] > 0) & (adj < alpha)).sum()),
                    'sig_worse_holm': int(((g['diff'] < 0) & (adj < alpha)).sum())})
    return pd.DataFrame(out)


def fmt_line(r):
    s = ' sig' if r.p_boot < 0.05 else ''
    return f"{r.metric} {r.diff:+.4f} [{r.ci_low:+.4f}, {r.ci_high:+.4f}]{s}"


# ── Cost ────────────────────────────────────────────────────────────────────

METHOD_CALLS = {
    # method: list of (call tag in the log, how many of that call per example)
    'LongLaMP':               [('timing_longlamp', 1)],
    'SP-Infer':               [('timing_pag_1step', 1)],
    'SP-Refine':              [('timing_psp_extract', 1), ('timing_pag_1step', 1), ('refine_fresh_r1', 1), ('refine_fresh_r2', 1)],
    'Matched control':        [('timing_pag_1step', 1), ('control_noprofile_r1', 1), ('control_noprofile_r2', 1)],
}


def cost_tables(logs, prices, reuse=(1, 5, 20)):
    """logs: {generator: DataFrame of its call_log.jsonl}. prices: {generator: (in $/M, out $/M)}."""
    rows, per_call = [], []
    for gen, log in logs.items():
        log = log[(log.role == 'generator') & (log.tag != 'test')]
        pin, pout = prices[gen]
        for task, lt in log.groupby('task'):
            stats = lt.groupby('tag').agg(n=('tag', 'size'), pt=('prompt_tokens', 'mean'), ct=('completion_tokens', 'mean'),
                                          lat=('latency_s', 'mean'))
            for tag, r in stats.iterrows():
                per_call.append({'generator': gen, 'task': U.TASK_DISPLAY.get(task, task), 'call': tag, 'n_logged': int(r.n),
                                 'input_tokens': r.pt, 'output_tokens': r.ct, 'latency_s': r.lat})
            for method, calls in METHOD_CALLS.items():
                if not all(t in stats.index for t, _ in calls):
                    continue
                it = sum(stats.loc[t, 'pt'] * k for t, k in calls)
                ot = sum(stats.loc[t, 'ct'] * k for t, k in calls)
                lat = sum(stats.loc[t, 'lat'] * k for t, k in calls)
                usd = (it * pin + ot * pout) / 1e6
                row = {'generator': gen, 'task': U.TASK_DISPLAY.get(task, task), 'method': method,
                       'calls': sum(k for _, k in calls), 'input_tokens': it, 'output_tokens': ot,
                       'latency_s': lat, 'usd_per_example': usd, 'usd_per_1k_examples': 1000 * usd}
                if method == 'SP-Refine':
                    ex_i, ex_o = stats.loc['timing_psp_extract', 'pt'], stats.loc['timing_psp_extract', 'ct']
                    ex_usd = (ex_i * pin + ex_o * pout) / 1e6
                    ex_lat = stats.loc['timing_psp_extract', 'lat']
                    for rr in reuse:
                        row[f'usd_per_1k_profile_reused_{rr}x'] = 1000 * (usd - ex_usd + ex_usd / rr)
                        row[f'latency_s_profile_reused_{rr}x'] = lat - ex_lat + ex_lat / rr
                rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(per_call)


# ── LUAR ────────────────────────────────────────────────────────────────────

class LUAR:
    """LUAR-MUD (Rivera-Soto et al., 2021) as on its model card: texts are grouped into 'episodes'; one embedding
    per episode. An author's held-out texts form one episode; each output is an episode of one text."""

    def __init__(self, name='rrivera1849/LUAR-MUD', max_len=512, device=None):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(name, trust_remote_code=True).eval().to(self.device)
        self.max_len = max_len

    def episodes(self, episodes, batch=8):
        """episodes: list of lists of texts, all the same length within a call."""
        out = []
        with self.torch.no_grad():
            for s in range(0, len(episodes), batch):
                chunk = episodes[s:s + batch]
                n_ep, ep_len = len(chunk), len(chunk[0])
                flat = [t for ep in chunk for t in ep]
                t = self.tok(flat, max_length=self.max_len, padding='max_length', truncation=True, return_tensors='pt')
                ids = t['input_ids'].reshape(n_ep, ep_len, -1).to(self.device)
                mask = t['attention_mask'].reshape(n_ep, ep_len, -1).to(self.device)
                e = self.model(input_ids=ids, attention_mask=mask)
                e = e if isinstance(e, self.torch.Tensor) else e[0]
                out.append(self.torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 512))


def embed_cached(luar, cache_path, items):
    """items: {key: list_of_texts}. Embeds each as one episode (grouped by episode length). Cached in an .npz."""
    cache_path = Path(cache_path)
    store = dict(np.load(cache_path, allow_pickle=False)) if cache_path.exists() else {}
    hk = {k: hashlib.sha1(json.dumps(v).encode()).hexdigest() for k, v in items.items()}
    todo = {}
    for k, v in items.items():
        if hk[k] not in store:
            todo[hk[k]] = v
    by_len = {}
    for h, v in todo.items():
        by_len.setdefault(len(v), []).append(h)
    for n, hs in by_len.items():
        embs = luar.episodes([todo[h] for h in hs])
        for h, e in zip(hs, embs):
            store[h] = e
    if todo:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, **store)
    return {k: store[h] for k, h in hk.items()}


# ── Extraction audit ────────────────────────────────────────────────────────

def _norm(s):
    s = (s or '').lower()
    s = s.replace('’', "'").replace('‘', "'").replace('“', '"').replace('”', '"').replace('—', '-').replace('–', '-')
    s = re.sub(r'\s+', ' ', s)
    return s.strip(' "\'.,;:!?()[]')


def evidence_strings(psp_obj):
    out = []

    def walk(x, key=None):
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, k)
        elif isinstance(x, list):
            for v in x:
                walk(v, key)
        elif isinstance(x, str) and key == 'evidence':
            out.append(x)
    walk(psp_obj)
    return out


def evidence_found(ev, samples_norm, min_words=3):
    """True / False / None (too short to check). '...' splits a quote into fragments; each fragment of at least
    `min_words` words must occur verbatim (after normalising quotes, dashes, spaces, case)."""
    frags = [f for f in (_norm(x) for x in re.split(r'\.\.\.|…', ev)) if len(f.split()) >= min_words]
    if not frags:
        return None
    return all(f in samples_norm for f in frags)


def audit_profile(psp_text, profile_entries, task):
    flags = U.wrapper_flags(psp_text)
    row = {'valid_json': U.is_valid_json(psp_text), 'field_label': flags['field_label'], 'sample_banner': flags['sample_banner'],
           'n_evidence_checked': 0, 'n_evidence_not_found': 0}
    if row['valid_json']:
        samples_norm = _norm(P2.build_samples_block(profile_entries, task))
        for ev in evidence_strings(json.loads(psp_text)):
            f = evidence_found(ev, samples_norm)
            if f is None:
                continue
            row['n_evidence_checked'] += 1
            row['n_evidence_not_found'] += int(not f)
    return row


# ── Human study ─────────────────────────────────────────────────────────────

def fleiss_kappa(table):
    """table: items x categories counts, same number of ratings per item."""
    t = np.asarray(table, float)
    n = t.sum(1)[0]
    p_j = t.sum(0) / t.sum()
    P_i = ((t ** 2).sum(1) - n) / (n * (n - 1))
    P_bar, P_e = P_i.mean(), (p_j ** 2).sum()
    return (P_bar - P_e) / (1 - P_e) if P_e < 1 else np.nan


def cohen_kappa(a, b, cats):
    a, b = list(a), list(b)
    n = len(a)
    if n == 0:
        return np.nan
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def bad_october(d):
    """October SP-Refine outputs with the scores block left in the text (excluded from the October tests)."""
    return {i for i, t in d['preds'].get('pag_judge_v2', {}).items() if U.JUNK_PATTERN.search(t or '')}
