# Running the experiments on your own model

This guide takes you from a fresh clone to μ, ν and r for any model, and then to the paper's predictions. Everything runs from the `experiment/` folder.

**Time and cost.** A smoke test costs cents. A full default run makes about 5,500 calls in total. With a cheap model and a mid-tier grader that comes to roughly $5–$20, and a local model being measured only costs the grader. The whole original study cost $9.61.

---

## Step 0: set up

```bash
git clone https://github.com/noah-1019/ai-meme-evolution.git
cd ai-meme-evolution/experiment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_experiment.py --dry-run && python analyze.py --dry-run    # free; should end with "Wrote tables and figures"
```

## Step 1: choose the model to measure

| Your model is… | Flags |
|---|---|
| a Claude model | `--models claude-sonnet-5-5` (key in `ANTHROPIC_API_KEY` or `experiment/.api_key`) |
| an OpenAI model | `--provider openai --models gpt-5-mini` (key in `OPENAI_API_KEY`) |
| served by Ollama | `--provider openai --base-url http://localhost:11434/v1 --models llama3.1:8b` |
| served by vLLM / LM Studio | `--provider openai --base-url http://localhost:8000/v1 --models <name>` (LM Studio's default port is 1234) |
| on OpenRouter, Together, Groq, … | `--provider openai --base-url <their /v1 URL> --models <their model id>` with their key in `OPENAI_API_KEY` |
| something else (Gemini SDK, HF `transformers`, …) | add a branch to `LLM._request()` in `run_experiment.py`. It must return `(text, stop_reason, input_tokens, output_tokens)` with `stop_reason == "end_turn"` for a normal finish. That's the only provider-specific code. |

**Reasoning effort.** Claude models default to `--effort medium`, which is what the paper used. For OpenAI-style models nothing is sent unless you pass `--effort low|medium|high`. Non-reasoning models reject `reasoning_effort`, so leave it off for them. `--effort none` never sends it.

## Step 2: choose a grader

The grader reads every retelling and marks each fact T/F/O against the answer key. It is the most important quality control in the study.

- **Use a different model from the one being measured**, so a model never grades its own output.
- **Use a strong model.** It must return valid JSON reliably and follow the "judge only against the reference values" rule.
- The default is `claude-sonnet-5-5`, which the paper used, so it needs an Anthropic key. To keep everything on OpenAI: `--grader-provider openai --grader gpt-5`. A strong local model can grade too (`--grader-provider openai --base-url ...`), but check its grades by hand (Step 5).

`--base-url` applies to every `openai`-provider call. If the measured model is local and the grader is on OpenAI's API, run the texts first with `--defer-grading`. Then grade in a second run without `--base-url`, keeping the same `--data-dir` and model flags; finished texts are skipped and only grading runs. Alternatively, use the Claude grader with `batch_grade.py`, which costs half as much.

## Step 3: smoke test (cents)

```bash
python run_experiment.py --exp 1 --data-dir data_smoke \
       --provider openai --models gpt-5-mini \
       --stimuli apollo calendar --reps 1 --gens 2 --budget 1
python analyze.py --data-dir data_smoke
```

Check that:

- the data-health summary says every chain reached generation 2;
- `data_smoke/exp1_texts.jsonl` holds sensible retellings, with no refusals and no "Sure! Here is…" preambles;
- every gen-0 (source) grade in `data_smoke/exp1_grades_v2.jsonl` is `T`, except the planted facts, which should be `F`. If not, the grader is unreliable.

## Step 4: the full run

Use a **new data folder for each model**. Runs are resumable, so if anything crashes or hits the budget, rerun the exact same command.

```bash
# Experiment 1 at the paper's default design (22 texts x 4 instructions x 3 reps x 10 generations)
python run_experiment.py --exp 1 --data-dir data_gpt5mini --provider openai --models gpt-5-mini --budget 15

# Experiment 2 at the paper's full design (7,040 trials; drop flags for the 400-trial default)
python run_experiment.py --exp 2 --data-dir data_gpt5mini --provider openai --models gpt-5-mini \
       --pair-sets known obscure --styles plain-plain plain-catchy catchy-plain catchy-catchy --reps2 10

python analyze.py --data-dir data_gpt5mini        # -> results_gpt5mini/
```

**Options worth knowing:**

- `--models a b c` measures several models in one run, and the tables split by model. They must share one provider.
- For long chains (the paper also ran 25–30 generations), add `--gens 30 --grade-every 5` to cut grading costs by 5×.
- `--defer-grading` followed by `python batch_grade.py --data-dir D --gens G --grade-every N --budget $` grades through Anthropic's Batches API at half price.
- Lower `--concurrency` (default 8) if you hit rate limits. Local servers often work best at 1–4.

## Step 5: check the grader by hand

Open `results_<name>/new_errors.csv`: every T→F event with the wrong value the grader quoted. Read each one against the text in `exp1_texts.jsonl`. With good models these events are rare, so a handful of grader mistakes can swing μ. Also skim about 20 random graded texts. If you find grader mistakes, list them the way `GRADER_MISTAKES` does in `compare_lure.py` and exclude them.

## Step 6: read off μ, ν, r

From `results_<name>/headline_rates.csv`, rows `instruction == "ALL (pooled)"`:

| Row | Paper symbol |
|---|---|
| `mu, neutral` | μ for plain facts |
| `mu, lure` | μ for surprising facts |
| `mu, all true facts` | μ overall |
| `omega, all true facts` | omission rate |
| `nu, planted errors` | ν (per generation) |

From `results_<name>/planted_fate_gen1.csv`: for each planted error and instruction, the share fixed, kept or dropped on the first retelling. The paper's "76% fixed" is these first-retelling outcomes pooled over all errors and instructions (127 of 168 chains).

From `results_<name>/exp2_r.csv`: `r = P/(1-P)` per condition. If the model chose the true post every time, r is infinite. Report the `r lower bound` instead; the paper used the hardest condition.

## Step 7: run the model's predictions

```bash
python predict.py --mu 0.0012 --nu 0.46 --r 39
python predict.py --mu 0.0012 --nu 0.46 --r 0.59 --mu-h 0.001 --nu-h 0.3 --alpha 0.5
```

The first command prints the AI-only fixed point p\*, the half-life of a fact and the error threshold. The second adds human rates (you supply them) and prints p\* with and without AI, dp\*/dα, and whether more AI use **helps or hurts**, via the paper's equations 10–14. See [THEORY.md](THEORY.md) for what each equation means.

## Step 8 (optional): your own stimuli

Copy `stimuli.json`, add or replace items following [STIMULI.md](STIMULI.md), and pass `--stimuli-file my_stimuli.json` to **both** `run_experiment.py` and `analyze.py`.

## Sharing results

To contribute a model's numbers back, open a pull request. Include the `data_<name>/` folder, the `results_<name>/` folder and a note listing the exact model ID, provider, effort and grader. Never commit a key: `.api_key`, `.env` and `*.key` are git-ignored, but check `git status` before you push.
