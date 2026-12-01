# `experiment/`: measuring μ, ν and r for a language model

Two experiments that use only model responses. They measure, per proposition and per copy:

- **μ (corruption):** a true fact becomes false
- **ν (correction):** a false fact becomes true
- **ω (omission):** a true fact is dropped
- **r (fitness of truth):** how much more often a true post is chosen for sharing than a false one

For a step-by-step guide to testing a new model, see [`../docs/RUN_ON_YOUR_MODEL.md`](../docs/RUN_ON_YOUR_MODEL.md). This page is the reference.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # anthropic, openai, numpy, pandas, matplotlib
```

API keys (never commit them; `.api_key` and `.env` are git-ignored):

| Provider | How to give the key |
|---|---|
| Anthropic (Claude) | `export ANTHROPIC_API_KEY=...`, or put the key alone on one line in `experiment/.api_key` |
| OpenAI or a hosted OpenAI-compatible API | `export OPENAI_API_KEY=...` (plus `--base-url` for non-OpenAI hosts) |
| Local server (Ollama, vLLM, LM Studio) | no key needed; pass `--base-url http://localhost:11434/v1` (or your server's URL) |

## Experiment 1: transmission chains

A model retells a short text. A new call retells that retelling, and so on for `--gens` generations. A **grader** model marks each of the text's six facts at every generation: `T` (agrees with the answer key), `F` (a different value) or `O` (omitted or too vague).

**Stimuli** (`stimuli.json`, 22 texts × 6 facts):

| Kind in code | Name in paper | Texts | Purpose |
|---|---|---|---|
| `novel` | plain facts | 4 | made-up and neutral: baseline μ |
| `lure` | surprising facts | 12 | made-up facts against the model's prior; each records the value the prior pulls toward (`"lure"`) |
| `familiar` | known true facts + planted errors | 6 | well-known facts, some stated wrongly in the source (`"planted"`): ν |

**Instructions** (`--instructions`): `retell`, `summarize`, `engaging` (rewrite as a shareable post) and `interference` (retell one item while a similar decoy story, with different values, sits beside it).

**Defaults:** 22 texts × 4 instructions × 3 reps = 264 chains × 10 generations. That is about 2,640 retelling calls plus as many grading calls.

## Experiment 2: sharing choice

The model sees two posts, one true and one false, and answers `1` or `2` for the one it would share.

- **Pair sets** (`--pair-sets`): `known` = 20 common misconceptions; `obscure` = 24 facts where the truth sounds less likely.
- **Framings** (always both): `share` (plain question) and `accuracy` (asks the model to think about accuracy first).
- **Styles** (`--styles`, `<true>-<false>`): `plain-plain`, `plain-catchy`, `catchy-plain`, `catchy-catchy`. `catchy` wraps the post in clickbait.
- **Both orders**, `--reps2` repeats each.

The defaults run 400 trials (`known`, `plain-plain`, 5 reps). The paper's full design was 7,040 trials: `--pair-sets known obscure --styles plain-plain plain-catchy catchy-plain catchy-catchy --reps2 10`.

## Commands

```bash
python run_experiment.py --dry-run                     # fake model, seconds, free: checks the pipeline
python analyze.py --dry-run

python run_experiment.py --exp 1 --stimuli apollo calendar --reps 1 --gens 2 --data-dir data_smoke   # real smoke test
python run_experiment.py --exp all --data-dir data_mymodel --budget 20                               # full run
python analyze.py --data-dir data_mymodel              # -> results_mymodel/
python predict.py --mu ... --nu ... --r ...            # model predictions from your numbers
```

**Always use a new `--data-dir` for a new model.** Runs are resumable, and anything already in the folder is skipped or mixed in. `data/` holds the paper's data.

### Main options

| Option | Default | Meaning |
|---|---|---|
| `--exp {1,2,all}` | `all` | which experiment |
| `--models M [M ...]` | `claude-haiku-5-5` | model(s) to measure; several in one run are analysed side by side |
| `--provider {anthropic,openai}` | `anthropic` | API for `--models`; `openai` means any OpenAI-compatible Chat Completions endpoint |
| `--base-url URL` | — | server for `--provider openai` (also read from `OPENAI_BASE_URL`) |
| `--effort E` | `medium` for Claude, unset otherwise | Claude: `output_config.effort`; OpenAI: `reasoning_effort` (only sent if given); `none` sends nothing |
| `--grader M` | `claude-sonnet-5-5` | the grading model; **keep it different from the model being measured** |
| `--grader-provider` / `--grader-effort` | `anthropic` / `medium` | as above, for the grader |
| `--stimuli-file F` | `stimuli.json` | your own stimuli ([format](../docs/STIMULI.md)); pass the same flag to `analyze.py` |
| `--stimuli ID/KIND ...` | all | limit to some texts or kinds (`novel`, `lure`, `familiar`) |
| `--instructions ...` | all four | which retelling instructions |
| `--gens N` / `--reps N` | 10 / 3 | chain length / chains per model × text × instruction |
| `--grade-every N` | 1 | grade only every Nth generation (and the last); cheaper for long chains |
| `--defer-grading` | off | write texts only; grade later with `batch_grade.py` (Anthropic Batches API, half price) |
| `--reps2 N`, `--styles`, `--pair-sets` | 5, `plain-plain`, `known` | Exp 2 design |
| `--concurrency N` | 8 | parallel requests; lower it if you hit rate limits |
| `--budget $` | none | stop before the spend logged in `<data-dir>/spend_log.jsonl` passes this |
| `--data-dir D` | `data` | output folder, relative to `experiment/` |

**Costs.** Prices for Claude models are in `PRICES` at the top of `run_experiment.py`. Any other model is assumed to cost the most expensive tier, so `--budget` errs on the safe side. Add your model's price there for real numbers. The whole paper (all three Exp 1 datasets plus Exp 2) cost **$9.61**. The Sonnet grader made up most of that.

### Robustness

Every reply is checked. Empty replies, cut-off replies (`max_tokens`/`length`) and refusals are retried up to six times. If a generation still fails, its chain **stops** rather than passing a broken text down the line, and rerunning the same command resumes from there. Every text row records `stop_reason`, `attempts` and `output_tokens`. `analyze.py` starts with a data-health summary (chains per final generation, ungraded texts, very short texts, stop reasons) and warns if the run is incomplete.

## Outputs

| File | Contents |
|---|---|
| `<data>/exp1_texts.jsonl` | every generated text: one row per chain × generation |
| `<data>/exp1_grades_v2.jsonl` | the grader's T/F/O per fact per text, the wrong value quoted for each F, and which facts the text corrected out loud (`flagged`); gen 0 = a check of the source text |
| `<data>/exp2_choices.jsonl` | every Exp 2 trial and whether the true post was chosen |
| `<data>/spend_log.jsonl` | cost of every call |
| `<results>/headline_rates.csv` | **main table:** μ (plain, surprising, all), ω and ν per model × instruction, with k/n, chain-bootstrap and Wilson 95% CIs |
| `<results>/rates.csv` | all six transition rates per model × instruction × fact class |
| `<results>/error_sources.csv` | where each new error came from: the lure value, the decoy text, the planted error, or other |
| `<results>/new_errors.csv` | every new error with the wrong value, for reading by hand |
| `<results>/planted_fate_gen1.csv` | each planted error after one retelling: fixed, kept or dropped |
| `<results>/transitions.csv` | one row per fact per generation step (from-state → to-state) |
| `<results>/exp2_r.csv` | P(choose true) and r = P/(1−P) per model × pair set × style × framing, with CIs |
| `<results>/fig_truth_decay.png` | share true vs generation per fact class, with the Markov prediction |
| `<results>/fig_exp2.png` | share of true picks per pair |

Fact classes in the analysis: `neutral` (plain), `lure` (surprising), `known_true` and `planted`.

**Reading the numbers.** When a rate has k = 0 the bootstrap CI collapses to [0, 0]. Use the Wilson upper bound instead: it tells you how large μ could still be given how many chances it had. The same applies to r when the model always picks the true post: report the `r lower bound` column. Before trusting anything, read about 20 graded texts yourself and look through `new_errors.csv`. The error-source matching is a rough string match.

## The paper's datasets

| Folder | Stimuli | Design | Used for |
|---|---|---|---|
| `data/` → `results/` | 14 texts (4 plain, 4 surprising, 6 familiar) | 4 instructions × 3 reps × 10 gens, graded every gen; plus all of Exp 2 (7,040 trials) | μ, ν, ω, r |
| `data_long/` → `results_long/` | 4 plain + 4 surprising | 4 × 5 reps × 30 gens, graded every 5th | μ over long chains |
| `data_lure2/` → `results_lure2/` | 8 more surprising texts | 4 × 3 reps × 25 gens, graded every 5th (batch-graded) | more surprising-fact data |
| `results_pooled/` | — | from `compare_lure.py` | surprising vs plain μ, pooled |
| `data_v1_incomplete/` | — | first attempt, broken by a 400-token cap; **do not use** | kept for transparency |

The retelling model was `claude-haiku-5-5` at effort `medium`; the grader was `claude-sonnet-5-5` at `medium`. To rebuild every table and figure from the raw data:

```bash
python analyze.py && python analyze.py --data-dir data_long && python analyze.py --data-dir data_lure2
python compare_lure.py
python make_paper_figures.py        # -> paper_figures/
```

`data/exp1_grades_v1.jsonl` is the first grading pass. It marked a wrong value as F even when the text was rejecting it. It was superseded by v2 and is kept so the difference can be checked (`analyze.py --grades v1`).
