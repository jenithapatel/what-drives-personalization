"""Build the blinded human-study rating sheets (SP-Refine vs SP-Infer).

Inputs : scripts/human_study/pairs.json (the 36 pairs used in the paper: 4 per generator x task, rank 0-2 = core block,
         rank 3 = extra block) and the three run folders under runs/ (data, retrievals, predictions).
Outputs: scripts/human_study/out/rating_sheet_<rater>.xlsx (one per rater; each pair is rated by 3 of the 4 raters),
         KEY_human_study_DO_NOT_OPEN.csv and human_study_items_FULL_KEYED.json (keep the key away from raters).

Each row shows two other texts by the same user (not among the retrieved samples and not the reference, capped at
200 words), the task input, and the two outputs in a random order. Notebook 18 reads the filled sheets.

Usage: python scripts/human_study/build_sheets.py
"""
import json, random, csv, os
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RUNS = {'Grok-4.1-Fast': REPO / 'runs' / 'grok-4.1-fast', 'GPT-5.4-nano': REPO / 'runs' / 'gpt-5.4-nano',
        'DeepSeek-V4-Flash': REPO / 'runs' / 'deepseek-v4-flash'}
SHORT = {'generation_abstract': 'abstract', 'product_review_writing': 'review', 'topic_writing': 'topic'}
OUT = HERE / 'out'
OUT.mkdir(exist_ok=True)

SEED = 42
RATERS = ['rater_1', 'rater_2', 'rater_3', 'rater_4']
TASK_NAME = {'generation_abstract': 'Paper abstract', 'product_review_writing': 'Product review', 'topic_writing': 'Reddit post'}

import re
LEAD = re.compile(r'^\s*(?:\*\*)?\s*(?:Title|Rating|Product|Summary)\s*:.*$', re.I)
LABEL = re.compile(r'^\s*(?:\*\*)?\s*(?:Abstract|Review|Post)\s*:\s*(?:\*\*)?\s*', re.I)
def clean_output(t):
    lines = (t or '').strip().split('\n')
    # drop leading wrapper lines (title/rating/product/summary) and blank lines
    while lines and (LEAD.match(lines[0]) or not lines[0].strip()):
        lines.pop(0)
    for k in range(1, min(4, len(lines))):    # a title line (bold or plain) followed by an 'Abstract:/Review:/Post:' label
        if LABEL.match(lines[k]):
            lines = lines[k:]
            break
    if lines:
        lines[0] = LABEL.sub('', lines[0])
    s = '\n'.join(lines).strip()
    s = re.sub(r'[ \t]+\n', '\n', s)          # trailing spaces (markdown line breaks)
    return s


def _preds(gen, task, method):
    d = json.load(open(RUNS[gen] / 'predictions' / task / f'{method}.json', encoding='utf-8'))
    return {g['id']: g.get('output') or '' for g in d['golds']} if isinstance(d, dict) and 'golds' in d else d

def _norm(e, t):
    if t == 'topic_writing':
        return {**e, 'input': e.get('summary', e.get('input', '')), 'output': e.get('content', e.get('output', ''))}
    return e

def _author_text(e, t):
    if t == 'generation_abstract':
        return ' '.join((e.get('abstract') or '').split()[:750])
    if t == 'product_review_writing':
        return e.get('reviewText') or ''
    return e.get('output') or e.get('content') or ''

def load_items(pairs):
    """Outputs for every pair and two held-out past texts per record (same seeds as the paper's sheets)."""
    sel, recs = [], {}
    base = RUNS['Grok-4.1-Fast']
    for t, short in SHORT.items():
        want = {p['id'] for p in pairs if p['task'] == t}
        if not want:
            continue
        data = {r['id']: r for r in json.load(open(base / 'data' / f'{short}_test_full.json', encoding='utf-8')) if r['id'] in want}
        rets = {r['id']: r.get('indices', []) for r in json.load(open(base / 'retrieved' / f'{short}_contriever_k4.json', encoding='utf-8'))}
        for i in want:
            rec = data[i]
            prof = [_norm(e, t) for e in (rec.get('profile') or [])]
            gold = (rec.get('output') or '').strip()
            ret = set(rets.get(i, []))
            pool = [x for x in (_author_text(e, t) for j, e in enumerate(prof) if j not in ret) if x.strip() and x.strip() != gold]
            pick = random.Random(f'42-{i}').sample(pool, min(2, len(pool)))
            n_held = len(pick)
            if len(pick) < 2:
                extra = [_author_text(prof[j], t) for j in rets.get(i, []) if j < len(prof)]
                pick += [x for x in extra if x.strip()][:2 - len(pick)]
            recs[f'{t}|{i}'] = {'input': rec['input'], 'past': pick, 'n_held_out': n_held}
    for p in pairs:
        sel.append({**p, 'sp_refine': clean_output(_preds(p['generator'], p['task'], 'pag_judge_v2').get(p['id'], '')),
                    'sp_infer': clean_output(_preds(p['generator'], p['task'], 'pag_1step').get(p['id'], ''))})
    return sel, recs

sel, recs = load_items(json.load(open(HERE / 'pairs.json')))


def cap(t, n=200):
    w = t.split()
    return t if len(w) <= n else ' '.join(w[:n]) + ' […]'

rng = random.Random(f'human-order-{SEED}')
core = [s for s in sel if s['rank'] < 3]          # 27 pairs: 3 per task x model
extra = [s for s in sel if s['rank'] == 3]        # 9 more: the 4th per task x model
rng.shuffle(core); rng.shuffle(extra)
pairs = []
for block, items in [('core', core), ('extra', extra)]:
    for s in items:
        n = len(pairs) + 1
        a_is_refine = random.Random(f'human-ab-{SEED}-{s["task"]}-{s["generator"]}-{s["id"]}').random() < 0.5
        r = recs[f"{s['task']}|{s['id']}"]
        pairs.append({
            'pair': f'P{n:02d}', 'block': block, 'task': s['task'], 'generator': s['generator'], 'id': s['id'],
            'A_method': 'sp_refine' if a_is_refine else 'sp_infer', 'B_method': 'sp_infer' if a_is_refine else 'sp_refine',
            'task_input': r['input'], 'past1': cap(r['past'][0]), 'past2': cap(r['past'][1]) if len(r['past']) > 1 else '',
            'n_held_out': r['n_held_out'],
            'text_A': s['sp_refine'] if a_is_refine else s['sp_infer'], 'text_B': s['sp_infer'] if a_is_refine else s['sp_refine'],
        })

# each pair rated by 3 of the 4 raters: within each block, pair k skips rater k % 4
assign = {r: [] for r in RATERS}
for block in ['core', 'extra']:
    blk = [p for p in pairs if p['block'] == block]
    for k, p in enumerate(blk):
        skip = RATERS[(k + (0 if block == 'core' else 2)) % 4]
        p['raters'] = [r for r in RATERS if r != skip]
        for r in p['raters']:
            assign[r].append(p)

thin = Side(style='thin', color='BBBBBB')
def sheet(rater, items):
    wb = Workbook()
    ins = wb.active; ins.title = 'Instructions'
    lines = [
        f'Style rating — {rater}', '',
        'For each row: read the two past texts by the author once, then read Text A and Text B (two outputs written for the task shown).',
        'Question: Which text sounds more like the author of the past texts?',
        'Ignore the content and which one is more correct or complete; focus on voice, structure, word choice, and tone.',
        'Answer in the "Your choice" column with the dropdown: A, B, or Tie. Use Tie only when you truly cannot tell.',
        '',
        'Timing: enter the minutes you spent on each of your FIRST 5 rows in the "Minutes" column.',
        'If it is above 4 minutes per row, stop after the rows marked "core" (your extra rows are at the end).',
        '',
        'Rate on your own; do not discuss items with the other raters until everyone is finished.',
        'Texts may contain strong language (Reddit posts); past texts are cut at about 200 words.',
        f'You have {len(items)} rows: {sum(p["block"] == "core" for p in items)} core + {sum(p["block"] == "extra" for p in items)} extra.',
    ]
    for i, l in enumerate(lines, 1):
        c = ins.cell(row=i, column=1, value=l); c.alignment = Alignment(wrap_text=True, vertical='top')
    ins['A1'].font = Font(bold=True, size=14); ins['A4'].font = Font(bold=True)
    ins.column_dimensions['A'].width = 120

    ws = wb.create_sheet('Ratings')
    head = ['Pair', 'Block', 'Task', 'Task input', 'Past text 1 (by the author)', 'Past text 2 (by the author)',
            'Text A', 'Text B', 'Your choice', 'Minutes (first 5)', 'Notes (optional)']
    widths = [7, 7, 14, 40, 55, 55, 65, 65, 12, 10, 25]
    ws.append(head)
    for j, w in enumerate(widths, 1):
        ws.column_dimensions[ws.cell(row=1, column=j).column_letter].width = w
        c = ws.cell(row=1, column=j); c.font = Font(bold=True, color='FFFFFF'); c.fill = PatternFill('solid', fgColor='334155')
        c.alignment = Alignment(wrap_text=True, vertical='center')
    for p in items:
        ws.append([p['pair'], p['block'], TASK_NAME[p['task']], p['task_input'], p['past1'], p['past2'], p['text_A'], p['text_B'], None, None, None])
    dv = DataValidation(type='list', formula1='"A,B,Tie"', allow_blank=True, showDropDown=False)
    dv.error, dv.errorTitle = 'Choose A, B or Tie', 'Invalid choice'
    ws.add_data_validation(dv); dv.add(f'I2:I{len(items) + 1}')
    for row in ws.iter_rows(min_row=2, max_row=len(items) + 1):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical='top'); c.border = Border(top=thin, bottom=thin, left=thin, right=thin)
        row[8].fill = PatternFill('solid', fgColor='FEF3C7')
        if row[1].value == 'extra':
            row[1].fill = PatternFill('solid', fgColor='E5E7EB')
    ws.freeze_panes = 'D2'
    wb.save(OUT / f'rating_sheet_{rater}.xlsx')

for r in RATERS:
    sheet(r, assign[r])

# key: method behind A/B, generator, record — keep away from raters
with open(OUT / 'KEY_human_study_DO_NOT_OPEN.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['pair', 'block', 'task', 'generator', 'record_id', 'A_method', 'B_method', 'raters', 'n_held_out_past_texts'])
    for p in pairs:
        w.writerow([p['pair'], p['block'], p['task'], p['generator'], p['id'], p['A_method'], p['B_method'], ';'.join(p['raters']), p['n_held_out']])
json.dump([{k: v for k, v in p.items()} for p in pairs], open(OUT / 'human_study_items_FULL_KEYED.json', 'w'), indent=1, ensure_ascii=False)

for r in RATERS:
    print(r, len(assign[r]), 'rows:', sum(p['block'] == 'core' for p in assign[r]), 'core +', sum(p['block'] == 'extra' for p in assign[r]), 'extra')
import collections
print('A = SP-Refine in', sum(p['A_method'] == 'sp_refine' for p in pairs), 'of', len(pairs))
print('raters per pair:', collections.Counter(len(p['raters']) for p in pairs))
print('per task x model (core):', collections.Counter((p['task'][:5], p['generator'][:4]) for p in pairs if p['block'] == 'core'))
