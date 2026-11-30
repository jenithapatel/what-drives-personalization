# Reproducing the experiments

This guide walks through the full pipeline, from raw data to every table in the paper. All paths are relative to
the repository root.

## 1. Environment

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Notebook 01 downloads the LongLaMP data from the Hugging Face Hub and clones the
[LongLaMP evaluation code](https://github.com/LongLaMP-benchmark/LongLaMP-Benchmark), so it needs internet access.
Contriever retrieval (notebook 01) and LUAR (notebook 17) run on a GPU if one is available, and otherwise on the CPU.

## 2. Credentials

All models are called through OpenAI-compatible endpoints (Azure AI Foundry in our runs). Copy the templates and fill
them in. The `.env` files are git-ignored.

| File | Used by | Contents |
|---|---|---|
| `config/generator.env` | 02, 02.1, 07, 11–13, 15, 16 | the generator for the current run (`AZURE_*`) |
| `config/judge.env` | 04c, 11–13, 15, 16 | the GPT-5.4-nano rubric judge (`JUDGE_*`) |
| `config/haiku.env` | 14 | the Claude Haiku 5.5 second judge (`HAIKU_*`) |

Every call uses the system message "You are a helpful assistant." with the prompt as the user message, at the
providers' default sampling settings.

## 3. Run folders

Each generator gets its own run folder under `runs/`. Choose it with `RUN_NAME` before you start Jupyter, or edit the
default in the first cell of each notebook:

```bash
cd notebooks
RUN_NAME=grok-4.1-fast     jupyter lab      # then gpt-5.4-nano, then deepseek-v4-flash
```

The first code cell of every notebook sets `REPO_ROOT`, `PROJECT_ROOT = runs/<RUN_NAME>` and `CONFIG_DIR`, and adds
`code/` to the import path. Within a run folder the notebooks create:

```
runs/<generator>/
  data/<task>_test_full.json              LongLaMP test records (user setting)
  retrieved/<task>_contriever_k4.json     top-4 retrieved history entries per record
  LongLaMP-Benchmark/                     evaluator (cloned by notebook 01)
  predictions/<task>/<method>.json        outputs of every method
  predictions/<task>/psp_cache.json       every extracted StylePrism profile
  predictions/<task>/judge_gpt54nano_scores.json
  results/                                ROUGE/METEOR tables
  experiments/<experiment>/               outputs of notebooks 11-18
  cache/                                  API response cache (makes reruns free and resumable)
```

## 4. Main study (once per generator)

| Step | Notebook | Produces |
|---|---|---|
| 1 | `01_setup_and_data` | `data/`, `retrieved/` |
| 2 | `02_run_methods` | predictions for all baselines, SP-Infer, SP-Profile, SP-Refine, Oracle-Regen; `psp_cache.json` |
| 3 | `02.1_pag_2step_judge_revise` | Oracle-Regen+P and Oracle-Select |
| 4 | `03_evaluate_and_table` | `results/<task>_metrics.json`, `results/table2.md` (ROUGE-1, ROUGE-L, METEOR) |
| 5 | `04c_styleprism_judge_gpt` | `judge_gpt54nano_scores.json` (Style Fidelity, Task Quality) |
| 6 | `07_leakage_check` | reference-free control (SP-Regen) and reference-reuse analysis |

Set `RUN_FULL_DATASET = True` for the full test sets (4,560 / 1,822 / 2,452 instances), which is what the paper
reports. `SMOKE_TEST = True` in notebook 02 runs 3 records per task first. All runs use `SEED = 42` and `k = 4`.
Generation is resumable: completed records are cached and skipped on rerun.

## 5. Follow-up experiments (once per generator)

These notebooks use nested random subsets of each test set (100 ⊂ 300 ⊂ 500 instances, seed 42; written to
`experiments/subsets/`), identical across generators. Each one defaults to `SMOKE_TEST = True`; set it to `False`
for the real run.

| Notebook | Experiment | Output folder |
|---|---|---|
| `11_matched_control` | SP-Refine vs the same two revisions without the profile, every round scored; also times all methods for the cost table | `experiments/matched_control/` |
| `12_freeform_profile` | free-form profile of matched length | `experiments/freeform/` |
| `13_stripped_wrapper_rerun` | extraction without sample separators and field labels | `experiments/stripped_wrappers/` |
| `15_sensitivity` | 0–3 revision rounds; *k* = 1, 2, 4, 8 | `experiments/sensitivity/` |
| `16_short_profile` | StylePrism with `pattern` fields only | `experiments/short_profile/` |

## 6. Cross-generator analysis (once)

When all three run folders are complete:

| Notebook | Computes | Output |
|---|---|---|
| `14_haiku_judge` | Claude Haiku 5.5 rubric re-scoring (agreement with GPT-5.4-nano) and reference-free pairwise judgement | `runs/grok-4.1-fast/experiments/haiku_judge/` |
| `17_analysis_now` | paired-bootstrap significance with Holm correction, subset-vs-full check, cost and latency, LUAR authorship, automatic extraction audit, round and variant tables; also writes the manual-audit sheets | `runs/grok-4.1-fast/experiments/analysis/` |
| `18_analysis_final` | human-study statistics (majority vote, sign test, Fleiss' κ, judge–human agreement), manual-audit rates, combined tables | same folder |

Notebook 18 needs two sets of sheets filled in by hand:

- **Human study.** `python scripts/human_study/build_sheets.py` rebuilds the paper's 36 blinded SP-Refine vs SP-Infer
  pairs (`scripts/human_study/pairs.json`) as one sheet per rater, plus an answer key. Put the filled sheets in
  `runs/grok-4.1-fast/experiments/human_study/filled/` and the key files in `.../human_study/key/`.
- **Manual extraction audit.** Notebook 17 writes `experiments/analysis/audit_sheets/`. Put the filled copies in
  `audit_sheets/filled/`.

## 7. Where each paper result comes from

| Paper result | Source |
|---|---|
| Table 1 (ROUGE-1/ROUGE-L/METEOR) and ablation table | notebook 03 |
| Table 2 and per-criterion judge tables | notebook 04c |
| Significance counts, rerun variance, subset check | notebook 17 (A, B) and notebook 11 (rerun) |
| Cost and latency table | notebook 17 (C), using the timings logged by notebook 11 |
| Matched-budget control and round table | notebooks 11, 17 (F) |
| Second judge and reference-free pairwise judge | notebook 14 |
| Authorship (LUAR) | notebook 17 (D) |
| Human study | `scripts/human_study/build_sheets.py` and notebook 18 |
| Free-form and short profiles | notebooks 12, 16, 17 (F) |
| Extraction audit and error propagation | notebooks 13, 17 (E), 18 |
| Oracle variants and reference-free control | notebooks 02, 02.1, 07 |
| Sensitivity to rounds and *k* | notebook 15 |

## 8. Notes

- API models change over time, so a rerun will not match the paper's numbers exactly. In our own complete rerun,
  Style Fidelity moved by −0.10 to +0.08 and ROUGE-L by −0.003 to +0.011 per setting.
- A response blocked by a provider's content filter is stored as an empty output and scored as such.
- Notebooks print progress only. All results are written to files under the run folder.
