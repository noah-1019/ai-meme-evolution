# The model in brief

This is a summary of Section III of the [paper](../paper/eng305w_FINAL.pdf), with pointers to where each result is computed. Equation numbers match the paper.

## Mapping culture onto population genetics

A **meme** is a set of L **propositions**, each true or false, much like a genome of L loci, each carrying a good or a bad allele. One generation of copying does two things:

1. **Selection.** A carrier picks what to pass on. A true proposition is chosen r times as readily as a false one.
2. **Mutation.** The copy is imperfect. A true proposition becomes false with probability **μ**; a false one becomes true with probability **ν**.

Assumptions: propositions are binary; copies are imperfect; sharing depends only on truth value (pure content bias, no conformist bias); the population is infinite; generations are discrete; and errors are independent across propositions.

## Fixed point (eqs. 6–8)

With p the share of true propositions, one generation maps p to

$$p' = \frac{r p (1-\mu) + (1-p)\nu}{r p + (1-p)}.$$

Setting p′ = p gives $(r-1)p^2 + (1 - r + r\mu + \nu)p - \nu = 0$. Its root in [0, 1] is the long-run share of truth:

$$p^* = \frac{-(1-r+r\mu+\nu) + \sqrt{(1-r+r\mu+\nu)^2 + 4(r-1)\nu}}{2(r-1)}.$$

- If ν > 0, truth never dies out completely.
- If ν = 0, truth survives only if r(1 − μ) > 1, so a preference for truth (r > 1) is not enough by itself.

→ `predict.py` (`pstar`), `MemeSim/src/analytic.jl`

## Error threshold (eqs. 4, 5, 9)

For a whole meme of L uncorrectable propositions, a perfect copy happens with probability $Q = (1-\mu)^L$. If the fully true meme has fitness σ, it survives only while

$$L < L_{\max} = \frac{\ln \sigma}{-\ln(1-\mu)}, \qquad \text{equivalently}\quad \mu < \mu_c \approx \frac{\ln\sigma}{L}.$$

Above this threshold the original message is lost entirely. In biology this is the "error catastrophe" that RNA viruses sit just below.

→ `predict.py` (`L_max`), MemeSim Stage 1 and 5

## Adding AI (eqs. 10–14)

A fraction α of copies go through AI, with rates (μ_A, ν_A); the rest go through humans, with (μ_H, ν_H):

$$\mu_{\text{eff}} = (1-\alpha)\mu_H + \alpha\mu_A,\qquad \nu_{\text{eff}} = (1-\alpha)\nu_H + \alpha\nu_A.$$

Differentiating the fixed point with respect to α shows that **more AI use raises p\* exactly when**

$$(1-p^*)(\nu_A - \nu_H) \;>\; r\,p^*(\mu_A - \mu_H).$$

| | AI corrupts less | equal | AI corrupts more |
|---|---|---|---|
| **AI corrects more** | always helps | always helps | helps only while p\* < p_c |
| **equal** | always helps | no effect | never helps |
| **AI corrects less** | helps only while p\* > p_c | never helps | never helps |

with $p_c = \dfrac{\nu_A-\nu_H}{\nu_A-\nu_H + r\mu_A - r\mu_H}$.

→ `predict.py --mu-h --nu-h --alpha`, `make_paper_figures.py` (Fig. 4)

## Half-life of a fact (eqs. 15–18)

A single copying chain is a two-state Markov chain with nontrivial eigenvalue λ = 1 − μ − ν. Its memory of the starting state decays as λⁿ, so

$$t_{1/2} = \frac{\ln 2}{-\ln(1-\mu-\nu)}.$$

Both corruption and correction shorten it, because both change the message. Fitness drops out because only one chain is followed. A chain's own long-run share of truth, without selection, is ν/(μ + ν).

→ `predict.py`, `analyze.py` (Markov prediction in `fig_truth_decay.png`)

## How the experiments estimate the parameters

| Parameter | Estimate | Code |
|---|---|---|
| μ | T→F transitions ÷ true-fact-generations at risk | `analyze.py` → `headline_rates.csv` (`mu, ...`) |
| ν | F→T transitions of planted errors ÷ planted-error-generations at risk | `analyze.py` (`nu, planted errors`) |
| ω | T→O transitions (omission; not in the model but reported) | `analyze.py` (`omega, ...`) |
| r | P(choose true) / P(choose false) in the sharing task | `analyze.py` → `exp2_r.csv` |

When a chain is graded only every k generations, each step counts as k fact-generations at risk. This is valid for small rates such as μ and ω. Confidence intervals are chain-level bootstraps (facts within a chain are not independent) plus Wilson intervals, which still give an upper bound when no events occur.

## Names in code vs. paper

| Code | Paper |
|---|---|
| `novel` / `neutral` | plain facts |
| `lure` | surprising facts |
| `familiar`, `known_true` | known true facts |
| `planted` | planted errors |
| `omega` | omission ("left out") |
| `catchy` | clickbait wording |
| pair set `known` / `obscure` | common misconceptions / obscure facts |
| framing `share` / `accuracy` | plain question / accuracy nudge |

## Beyond the mean-field model

`MemeSim/` (Julia) tests these formulas by simulation and relaxes the assumptions: finite populations (extinction times, Muller's ratchet), social networks (clustering acts like a weaker r) and limited attention (with one post in view, selection disappears). One result matters for the AI question: **an AI that hurts in a well-mixed population can help on sparse networks or short feeds**, because whether it helps depends on how much error is already present. See [`MemeSim/README.md`](../MemeSim/README.md).
