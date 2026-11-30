<div align="center">

# Explicit Style Extraction for Personalized Long-Form Text Generation

[![arXiv](https://img.shields.io/badge/arXiv-2611.27211-b31b1b.svg)](https://arxiv.org/abs/2611.27211)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](requirements.txt)

Jenitha Reddy Patel<sup>1</sup>, Sameeksha Kini<sup>1</sup>, Amulya Rayasam<sup>1</sup>, Anisa Dye<sup>1</sup>,
Abhinav Sharma<sup>2</sup>, Sai Karthik Navuluru<sup>3</sup>, Bo Ni<sup>4</sup>, Li Li<sup>5</sup>, Junda Wu<sup>6,7</sup>,
Tong Yu<sup>6</sup>, Nedim Lipka<sup>6</sup>, Xiaolei Huang<sup>8,9</sup>, Tyler Derr<sup>4</sup>, Yue Zhao<sup>5</sup>,
Zhengzhong Tu<sup>10</sup>, Yu Wang<sup>11,12</sup>, Hongjie Chen<sup>13</sup>, Thien Huu Nguyen<sup>12,14</sup>,
Nesreen K. Ahmed<sup>15</sup>, Franck Dernoncourt<sup>6</sup>, Ryan A. Rossi<sup>16</sup>

<sup>1</sup>University of Chicago · <sup>2</sup>University of Massachusetts Amherst · <sup>3</sup>University of Texas at Dallas ·
<sup>4</sup>Vanderbilt University · <sup>5</sup>University of Southern California · <sup>6</sup>Adobe Research ·
<sup>7</sup>UCSD · <sup>8</sup>University of Missouri · <sup>9</sup>University of Memphis ·
<sup>10</sup>Texas A&M University · <sup>11</sup>University of Georgia · <sup>12</sup>University of Oregon ·
<sup>13</sup>Dolby Laboratories · <sup>14</sup>Amazon · <sup>15</sup>Cisco · <sup>16</sup>Zillow

[Paper (arXiv)](https://arxiv.org/abs/2611.27211) · [Reproduction guide](docs/REPRODUCING.md) · [Examples](examples/)

</div>

This repository contains the code, prompts and example outputs for our study of inference-time personalization on the
[LongLaMP](https://github.com/LongLaMP-benchmark/LongLaMP-Benchmark) benchmark. It covers the experiments in the
arXiv paper and the follow-up experiments added during review (matched-budget control, second judge, reference-free
evaluation, human study and extraction audit).

**StylePrism** is a taxonomy of 28 stylistic aspects in 7 categories. An LLM fills it from a user's past writing,
producing an explicit style profile with quoted evidence and habits to avoid. **SP-Refine** extracts this profile,
drafts from the user's samples, and revises the draft twice against both. We compare it with LongLaMP's
retrieval-augmented baseline and with ablations that isolate each step.

![SP-Refine and its ablations](docs/assets/methods.png)

## Main findings

- SP-Refine beats LongLaMP's retrieval baseline in 25 of 27 ROUGE/METEOR comparisons (24 significant after Holm
  correction). It also beats the baseline in judged style in 8 of 9 settings, and on reference-free measures:
  authorship accuracy 0.52 vs 0.31, and preferred in 88% of decided pairwise comparisons.
- A single style-aware call (SP-Infer) recovers most of that gain at about an eighth of the cost.
- Revising against the user's samples adds most of the rest. In a matched-budget control, the StylePrism profile adds
  small gains in overlap and authorship similarity, but none in judged style.
- The explicit profile makes the process checkable. Its predictions can be verified on held-out texts, its errors can be
  audited, and a structured profile beats a free-form description of the same length.

## Results on the LongLaMP user setting (full test sets)

ROUGE-1 / ROUGE-L / METEOR (Table 1 of the paper):

| Generator | Method | Abstract | Review | Topic |
|---|---|---|---|---|
| DeepSeek-V4-Flash | LongLaMP | .419 / .234 / .335 | .335 / .170 / .211 | .282 / .143 / .208 |
|  | **SP-Refine** | **.443 / .264 / .354** | **.387 / .185 / .281** | **.327 / .160 / .259** |
| Grok-4.1-Fast | LongLaMP | .390 / .222 / .307 | .344 / .158 / **.290** | .305 / .149 / **.249** |
|  | **SP-Refine** | **.432 / .269 / .327** | **.351 / .168** / .274 | **.305 / .153** / .236 |
| GPT-5.4-nano | LongLaMP | .386 / .213 / .290 | .317 / .146 / .189 | .285 / .128 / .218 |
|  | **SP-Refine** | **.403 / .228 / .341** | **.349 / .153 / .256** | **.305 / .142 / .232** |

Style measured without the reference (means over the 9 generator × task settings):

| Measure | LongLaMP | SP-Infer | SP-Refine without profile | SP-Refine |
|---|---|---|---|---|
| Authorship model, true author ranked first among 11 (LUAR acc@1) | 0.31 | 0.46 | 0.51 | **0.52** |
| Reference-free judge: SP-Refine preferred (% of decided pairs) | 88% | 73% | 53% | – |

## Repository layout

```
code/                     prompts, LLM clients, judges and analysis helpers
  pag_prompts.py            extraction (StylePrism), SP-Profile, SP-Infer and oracle prompts
  pag_prompts_v2.py         SP-Refine revision prompts (revise + self-score, targeted revision)
  pag_judge_eval.py         rubric-judge prompt (Style Fidelity and Task Quality)
  azure_openai_client.py    rate-limited, cached client used by the main pipeline
  experiment_utils.py       shared code for notebooks 11-18 (clients, parsing, statistics, profile variants)
  experiment_analysis.py    loading, significance tests, cost, LUAR, extraction audit, human-study statistics
notebooks/                every experiment, numbered in run order (outputs removed)
config/                   *.env.example credential templates (copy to *.env; never committed)
examples/                 three fully worked test instances with every method's output and the extracted profile
docs/REPRODUCING.md       step-by-step reproduction guide, expected outputs and run times
runs/<generator>/         created by the notebooks: data, retrievals, predictions, judge scores, experiment outputs
```

Method names in the code follow an earlier internal naming. The mapping to the paper is:

| Paper | Code (`predictions/<task>/<name>.json`) | Calls |
|---|---|---|
| No Profile | `no_profile` | 1 |
| Random-Samples | `randomize` | 1 |
| LongLaMP | `longlamp_rag` | 1 |
| SP-Infer | `pag_1step` | 1 |
| SP-Profile | `pag_full` | 2 |
| SP-Refine | `pag_judge_v2` (revision 1: `pag_judge_v2_round1`) | 4 |
| Oracle-Regen / Oracle-Regen+P | `pag_judge_revise` / `pag_2step_judge_revise` | + 1 |
| Oracle-Select | `*_best` | – |
| SP-Regen (reference-free control) | notebook 07, `pag_judge_revise_nogt` | + 1 |
| SP-Refine without profile (matched control) | notebook 11, `control_noprofile` | 2 revisions |

## Quick start

```bash
git clone https://github.com/jenithapatel/what-drives-personalization.git
cd what-drives-personalization
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp config/generator.env.example config/generator.env    # generator credentials
cp config/judge.env.example     config/judge.env        # GPT-5.4-nano judge
cp config/haiku.env.example     config/haiku.env        # only for notebook 14

cd notebooks
RUN_NAME=grok-4.1-fast jupyter lab                       # one run folder per generator under runs/
```

Then run the notebooks in order: `01 → 02 → 02.1 → 03 → 04c → 07` for the main study, and `11–16` for the
follow-up experiments. Repeat these for each generator (`RUN_NAME=grok-4.1-fast | gpt-5.4-nano | deepseek-v4-flash`),
then run `17` and `18` once to compute statistics across all three. Every notebook that calls an API has a
`SMOKE_TEST` switch for a 2–3 record check before the full run. [docs/REPRODUCING.md](docs/REPRODUCING.md) gives the
details, the expected files and the paper table each notebook produces.

## Notebooks

| Notebook | What it does | Paper |
|---|---|---|
| `01_setup_and_data` | Downloads LongLaMP (user setting, test split) and computes Contriever top-4 retrievals | Setup |
| `02_run_methods` | Runs No Profile, Random-Samples, LongLaMP, SP-Infer, SP-Profile, SP-Refine and Oracle-Regen; saves every StylePrism profile | Tables 1, 3 |
| `02.1_pag_2step_judge_revise` | Oracle-Regen+P and Oracle-Select | Oracle appendix |
| `03_evaluate_and_table` | ROUGE-1, ROUGE-L, METEOR with the LongLaMP evaluator | Tables 1, 3 |
| `04c_styleprism_judge_gpt` | GPT-5.4-nano rubric judge: Style Fidelity and Task Quality | Table 2, judge appendix |
| `07_leakage_check` | Reference-free control for the oracle (SP-Regen) and reference-reuse analysis | Oracle appendix |
| `11_matched_control` | SP-Refine vs the same two revisions without the profile; scores every round | Matched-budget control |
| `12_freeform_profile` | Free-form style description instead of StylePrism | Taxonomy |
| `13_stripped_wrapper_rerun` | Profiles extracted without prompt separators and field labels | Extraction errors |
| `14_haiku_judge` | Second judge (Claude Haiku 5.5): rubric re-scoring and reference-free pairwise judgement | Style without the reference |
| `15_sensitivity` | Number of revision rounds and retrieved samples *k* | Sensitivity appendix |
| `16_short_profile` | StylePrism with pattern fields only | Taxonomy |
| `17_analysis_now` | Significance tests, subset check, cost and latency, LUAR authorship, automatic extraction audit | Results, cost appendix |
| `18_analysis_final` | Human-study statistics, manual audit rates, combined tables | Human study, extraction errors |

## Cost

All generation and judging uses API models. At list prices, SP-Refine costs USD 4.2–7.1 per 1,000 instances
with these generators (about 8× LongLaMP), and the full main study is about 26,500 instances per method. Start with
`SMOKE_TEST = True` and the nested 100/300/500-instance subsets used by notebooks 11–16.

## Data

LongLaMP is downloaded from the Hugging Face Hub by notebook 01 and is not redistributed here. The texts in
`examples/` come from the public benchmark and are included only to illustrate the method.

## Citation

If you use this code or StylePrism, please cite:

```bibtex
@article{patel2026explicit,
  title   = {Explicit Style Extraction for Personalized Long-Form Text Generation},
  author  = {Patel, Jenitha Reddy and Kini, Sameeksha and Rayasam, Amulya and Dye, Anisa and Sharma, Abhinav and
             Navuluru, Sai Karthik and Ni, Bo and Li, Li and Wu, Junda and Yu, Tong and Lipka, Nedim and
             Huang, Xiaolei and Derr, Tyler and Zhao, Yue and Tu, Zhengzhong and Wang, Yu and Chen, Hongjie and
             Nguyen, Thien Huu and Ahmed, Nesreen K. and Dernoncourt, Franck and Rossi, Ryan A.},
  journal = {arXiv preprint arXiv:2611.27211},
  year    = {2026}
}
```

## Acknowledgments

This work began as a University of Chicago capstone project sponsored by Adobe Research, advised by
Prof. Ashish Pujari. We thank the authors of LongLaMP for releasing the benchmark and its evaluation code.

## Contact

Jenitha Reddy Patel, jenithapatel@uchicago.edu. Questions and issues are welcome through GitHub issues.
