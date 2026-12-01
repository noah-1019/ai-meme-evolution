# Prompt: have your AI assistant run these experiments on your model

Copy everything in the box below into an AI coding assistant that can run terminal commands, such as Claude Code, Cursor, Codex CLI or Aider. Open it in a clone of this repository. First fill in the three lines marked `<<< >>>`.

The assistant will set up the environment, run a free check and a cheap smoke test, ask before spending real money, run both experiments, check the grader, and report μ, ν, r and the model's predictions.

---

````text
You are helping me measure how a language model copies, corrupts and corrects facts,
using the research code in this repository ("Is AI a Superspreader of Misinformation or
a Cultural Immune System?"). Read README.md, docs/RUN_ON_YOUR_MODEL.md and
experiment/README.md before doing anything else. They are the source of truth for
commands and flags. If anything below conflicts with them, follow the docs and tell me.

MY SETUP
- Model to measure: <<< e.g. "gpt-5-mini on OpenAI" / "llama3.1:8b on Ollama at http://localhost:11434/v1" / "claude-sonnet-5-5" >>>
- Grader model:     <<< e.g. "claude-sonnet-5-5 (default)" / "gpt-5 on OpenAI" >>>
- Spending limit:   <<< e.g. "$15 total" >>>

RULES
1. Never print, log, commit or paste an API key. Read keys only from environment
   variables (ANTHROPIC_API_KEY, OPENAI_API_KEY) or experiment/.api_key, which is git-ignored.
   If a key is missing, tell me which variable to set and stop. Don't ask me to paste the key
   into the chat.
2. Ask me before any command that spends more than $1. Pass --budget on every real run
   so the code enforces the limit.
3. Write all new data to a NEW folder: --data-dir data_<short-model-name>. Never write
   to experiment/data/, data_long/ or data_lure2/. Those hold the original study.
4. The grader must be a different model from the one being measured.
5. Don't change the experiment's prompts, stimuli or analysis code unless I ask. If the
   model or provider needs a code change (for example a provider that isn't
   OpenAI-compatible), make the smallest change, in LLM._request() in
   experiment/run_experiment.py, and show me the diff first.
6. Report what actually happened. If something fails or looks wrong, say so with the
   output. Don't paper over it.

STEPS
1. Setup: cd experiment, create a virtualenv, pip install -r requirements.txt.
   Run `python run_experiment.py --dry-run` and `python analyze.py --dry-run`. Both must
   finish without errors.
2. Work out the flags for my model and grader (--provider, --base-url, --models,
   --grader, --grader-provider, --effort) from docs/RUN_ON_YOUR_MODEL.md, Steps 1–2.
   If the model is served locally, check the server is up first (for Ollama:
   `curl http://localhost:11434/v1/models`). Show me the flags you chose and why.
3. Smoke test (cents): Experiment 1 with --stimuli apollo calendar --reps 1 --gens 2
   into data_smoke_<name>, then analyze it. Show me:
   - one source text and the model's first two retellings, side by side;
   - the gen-0 grades. All should be T except planted facts, which should be F. If not, the
     grader is unreliable: stop and tell me;
   - any refusals, preambles ("Sure! Here's…") or truncated replies.
4. Estimate the cost of the full run from the smoke test's spend_log.jsonl
   (calls × average cost per call). Experiment 1 at defaults is about 2,640 retelling
   calls plus about 2,660 grading calls. Experiment 2 at the paper's full design is
   7,040 calls. Ask me which design to run and confirm the cost.
5. Run Experiment 1, then Experiment 2, with --budget. If a run stops (budget, rate
   limit, crash), rerun the identical command; it resumes. Lower --concurrency on rate
   limits.
6. Run `python analyze.py --data-dir data_<name>` and read its data-health summary.
   Every chain should reach its last generation, with nothing ungraded.
7. Check the grader. Open results_<name>/new_errors.csv and read each T→F event against
   the text in exp1_texts.jsonl. List any you judge to be grader mistakes, with the
   evidence, so I can confirm them.
8. Report, as a short table:
   - μ for plain (neutral), surprising (lure) and all true facts, with k/n and 95% Wilson CI
     (headline_rates.csv, rows "ALL (pooled)");
   - ω (omission) and ν (planted errors), same format;
   - r per Experiment 2 condition (exp2_r.csv). Where r is infinite, give the "r lower bound";
   - the same numbers for Claude Haiku 5.5 from the paper (README.md), for comparison.
   Then run `python predict.py --mu <μ all> --nu <ν> --r <r from the hardest condition>`
   and include its output. Finally, write 3–5 sentences on what the numbers say. Is this
   model more like a "high-fidelity copier" or a "mutagen" for truth? Do surprising facts
   drift toward the model's prior? Note caveats: sample sizes, events that were zero,
   grader issues.
````

---

**Tip.** To compare several models, list them in the first setup line ("gpt-5-mini and gpt-5-nano on OpenAI"). If they share a provider, the assistant can pass them all to `--models` in one run, and the tables will split by model.
