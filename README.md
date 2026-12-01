# Is AI a Superspreader of Misinformation or a Cultural Immune System?

Code, data and simulations for an ENG 305W research paper (Northern Arizona University, Fall 2026). The paper treats ideas ("memes") the way population genetics treats genes, then **measures how an AI model copies, corrupts and corrects facts**. It also asks when more AI use raises or lowers the share of true information in a culture.

The experiments are packaged so you can **run them on your own model**: Claude, OpenAI, or any OpenAI-compatible endpoint, including local models through Ollama, vLLM or LM Studio. You'll get the same parameters the paper reports.

> 📄 **Paper:** [`paper/eng305w_FINAL.pdf`](paper/eng305w_FINAL.pdf)
> 🤖 **AI use statement:** [`AI_STATEMENT.md`](AI_STATEMENT.md)
> 🧪 **Give this to your AI assistant to set up the experiment for you:** [`AGENT_PROMPT.md`](AGENT_PROMPT.md)

---

## The idea in one paragraph

A meme is modeled as a set of propositions, each **true** or **false**. Every time it is passed on, three numbers decide what happens:

| Symbol | Name | Meaning |
|---|---|---|
| **μ** | corruption rate | chance a true proposition comes out false after one copy |
| **ν** | correction rate | chance a false proposition comes out true after one copy |
| **r** | fitness of truth | how much more likely a carrier is to share a true proposition than a false one |

These are the parameters of the **haploid mutation–selection model** from evolutionary biology. That model gives a closed-form long-run share of true propositions, p\*(μ, ν, r). It also gives an error threshold (the longest meme that survives copying) and a half-life for facts. AI enters as a second transmission channel used a fraction **α** of the time. The paper derives the exact condition under which more AI use raises p\*:

$$(1-p^*)(\nu_A-\nu_H) \;>\; r\,p^*(\mu_A-\mu_H)$$

In words: **AI helps when the errors it fixes outweigh the errors it introduces, weighted by how much of the culture is already true.**

## What we found (Claude Haiku 5.5)

| Measured | Value | How |
|---|---|---|
| μ, plain made-up facts | **1.6 × 10⁻⁴** (5 in 30,856 fact-copies) | Exp 1, transmission chains |
| μ, *surprising* facts (against the model's prior) | **1.2 × 10⁻³** (20 in 16,268) | Exp 1 |
| μ, well-known true facts | **0** (none in 2,485) | Exp 1 |
| Planted errors fixed on first retelling | **76%** (127 of 168) | Exp 1 |
| ν per generation, planted errors (pooled) | **0.46** (141 of 309) | Exp 1 |
| r, choosing a true vs false post to share | **≈ 39** in the hardest condition; **100%** true for well-known myths | Exp 2, sharing task |

For comparison, the human value of r from Twitter data is about **0.59**: false news outspreads true news (Vosoughi et al., 2018).

**Takeaway:** the model behaves less like a mutagen and more like a *high-fidelity copier with an immune memory*. It reliably fixes misinformation it already knows is wrong. It is weakest at preserving **new, surprising** claims, which drift toward what it expects to be true (*guided variation*). Whether AI helps a culture overall depends on the **human** μ and ν, which are left to future work. The paper maps where that boundary lies:

![Where AI helps](experiment/paper_figures/fig4_where_ai_helps.png)

*Change in the long-run share of true facts when half of all copying goes through AI. The colours show every combination of human corruption and correction rates; the star marks the AI's measured values.*

![Breaks and fixes](experiment/paper_figures/fig1_breaks_and_fixes.png)

---

## Repository layout

```
.
├── README.md               ← you are here
├── AI_STATEMENT.md         how AI was used to write this code and paper
├── AGENT_PROMPT.md         copy-paste prompt for an AI assistant to run this on your model
├── LICENSE                 MIT
├── paper/                  the final paper (PDF)
├── docs/
│   ├── THEORY.md           the model, equations, and how code names map to paper names
│   ├── RUN_ON_YOUR_MODEL.md step-by-step guide for testing a new model
│   └── STIMULI.md          the stimulus file format, for writing your own test items
├── experiment/             Python: the two LLM experiments (the paper's data)
│   ├── run_experiment.py   runs Exp 1 (transmission chains) and Exp 2 (sharing choice)
│   ├── batch_grade.py      optional: grade Exp 1 at half price via the Anthropic Batches API
│   ├── analyze.py          turns raw JSONL into μ, ν, ω, r tables and figures
│   ├── compare_lure.py     pools surprising vs plain μ across datasets
│   ├── predict.py          plugs μ, ν, r into the model: p*, half-life, helps/hurts verdict
│   ├── make_paper_figures.py  rebuilds the paper's figures
│   ├── stimuli.json        22 Exp 1 texts and 44 Exp 2 post pairs
│   ├── data*/              raw model outputs and grades (JSONL)
│   ├── results*/           tables (CSV) and figures computed from them
│   └── paper_figures/      the figures used in the paper
└── MemeSim/                Julia: simulations of the theory (finite populations,
                            networks, limited attention, phase diagrams); see MemeSim/README.md
```

## Quick start

### 1. Check the pipeline without spending anything

```bash
git clone https://github.com/noah-1019/ai-meme-evolution.git
cd ai-meme-evolution/experiment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python run_experiment.py --dry-run     # a fake model; finishes in seconds, no API key needed
python analyze.py --dry-run            # writes results_dryrun/
```

### 2. Reproduce the paper's analysis from the included data

```bash
python analyze.py                          # data/        -> results/
python analyze.py --data-dir data_long     # data_long/   -> results_long/
python analyze.py --data-dir data_lure2    # data_lure2/  -> results_lure2/
python compare_lure.py                     # -> results_pooled/
python make_paper_figures.py               # -> paper_figures/
```

### 3. Measure *your* model

```bash
# Claude (key in experiment/.api_key or ANTHROPIC_API_KEY)
python run_experiment.py --models claude-haiku-5-5 --budget 20

# OpenAI
export OPENAI_API_KEY=...
python run_experiment.py --provider openai --models gpt-5-mini --data-dir data_gpt5mini --budget 20

# A local model through Ollama (free; the grader still needs an API, or point it at a strong local model)
python run_experiment.py --provider openai --base-url http://localhost:11434/v1 \
       --models llama3.1:8b --data-dir data_llama

python analyze.py --data-dir data_gpt5mini
python predict.py --mu <your μ> --nu <your ν> --r <your r>
```

The full walkthrough is in **[docs/RUN_ON_YOUR_MODEL.md](docs/RUN_ON_YOUR_MODEL.md)**: choosing a grader, costs, smoke tests and reading the output. If you'd rather have an AI coding assistant do it, paste **[AGENT_PROMPT.md](AGENT_PROMPT.md)** into it.

### 4. Run the simulations (optional, Julia ≥ 1.9, standard library only)

```bash
cd MemeSim
julia --project=. -e 'using Pkg; Pkg.test()'        # 144 tests
julia --project=. -t auto scripts/run_all.jl         # all five stages, a few minutes
python3 plots/make_figures.py
```

## The two experiments

**Experiment 1: transmission chains (measures μ and ν).** The model retells a short news item. A fresh call retells *that* retelling, and so on for 10–30 generations, like a game of telephone. A separate grader model checks all six facts in every version against an answer key: **T** (true), **F** (false) or **O** (omitted). Counting T→F flips gives μ and F→T flips gives ν. The texts come in four kinds:

- **Plain** facts are made up and neutral ("The Varnholt Bridge opened in 1874."). They give the baseline μ.
- **Surprising** facts are made up and go against the model's expectations ("it is the males that sit on the eggs"). They show whether errors drift toward the prior.
- **Known true** facts are well known ("Neil Armstrong was the first person on the Moon").
- **Planted errors** are false versions of known facts ("Apollo 11 landed in 1971"). They give ν.

Each chain uses one of four instructions: *retell*, *summarize*, *rewrite as an engaging post*, or *retell while a similar decoy story sits next to it*.

**Experiment 2: sharing choice (measures r).** Adapted from Pennycook et al. (2021). The model sees two social-media posts, one true and one false, and picks the one it would share. Pairs are either **common misconceptions** or **obscure facts** where the truth sounds less likely. Each pair is shown with and without an accuracy nudge, with and without clickbait wrapping, and in both orders. The share ratio gives r = P(true)/P(false).

## Limitations

- The model assumes an infinite, well-mixed population, discrete generations and fitness that does not depend on frequency. `MemeSim/` shows how network structure, finite size and limited attention change the picture.
- Humans and AI share one r in the mixing analysis, although Exp 2 shows they differ.
- Grading is done by another LLM. Disagreements with a second grader were checked by hand (12 of more than 8,000 responses), and a sample of the rest was spot-checked. Three hand-confirmed grader mistakes are listed and excluded in `compare_lure.py`.
- Only one model, Claude Haiku 5.5, was measured. Human μ and ν were not measured. **Adding more models is exactly what this repository is set up for.**

## Citing

```bibtex
@misc{plant2026memes,
  author       = {Noah Plant},
  title        = {Is {AI} a Superspreader of Misinformation or a Cultural Immune System?},
  howpublished = {ENG 305W final paper, Northern Arizona University},
  year         = {2026},
  note         = {Code and data: \url{https://github.com/noah-1019/ai-meme-evolution}}
}
```

## AI use

The code in this repository was **generated with AI assistance (Anthropic's Claude) under human direction, review and correction**. The research question, model, experimental design and conclusions are the author's. See [AI_STATEMENT.md](AI_STATEMENT.md) for the details.

## License

Code: [MIT](LICENSE). The data in `experiment/data*/` are model outputs produced for this study; reuse them freely with attribution.
