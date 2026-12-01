# MemeSim — how truth survives copying, in finite populations, networks and attention-limited feeds

Julia simulations for the AI–meme evolution project. They implement the five
simulation stages of the research plan and test every result against the
derivations in *Truth Under Copying: The Derivations From First Principles*.
Each mean-field formula from the derivations was reproduced. The finite
populations, networks and limited attention then each add an effect that the
mean-field model leaves out.

## Quick start

The package uses only Julia's standard library, so there is nothing to install
beyond Julia itself (1.9 or newer; developed on 1.13).

```bash
cd MemeSim
julia --project=. -e 'using Pkg; Pkg.test()'          # 144 tests
julia --project=. -t auto scripts/run_all.jl           # all five stages, ~2.5 min on 2 cores
python3 plots/make_figures.py                          # figures/ from results/ (numpy + matplotlib)
```

Run one stage with `julia --project=. -t auto scripts/stage3_networks.jl`.
Set `MEMESIM_QUICK=1` for a fast low-replicate pass. Every job has a fixed
seed, so reruns give identical numbers. The full console output of the run
behind this README is in `results/run_log.txt`.

## The model

A meme carries `L` propositions, each true or false. A meme with `k` false
propositions is in class `k`; class 0, the fully true meme, is the *master
sequence*. One copy event:

1. **Selection.** Choose a parent with probability proportional to fitness. A
   true proposition is worth a factor `r` (`r > 1`: truth is more shareable).
2. **Mutation.** Copy each proposition. True becomes false with probability `μ`
   (corruption); false becomes true with probability `ν` (correction).

A fraction `α` of copy events go through an AI channel with its own rates
`(μ_A, ν_A)`; the rest use the human rates `(μ_H, ν_H)`.

Unless stated otherwise: `r = 1.5`, humans `μ_H = 0.10, ν_H = 0.01`. The two AI
examples from Section 5.3 of the derivations are used throughout:

| AI | μ_A | ν_A | Mean-field verdict |
| --- | --- | --- | --- |
| "hurts" | 0.15 | 0.10 | lowers p* from 0.708 to 0.655 as α goes 0 → 1 |
| "helps" | 0.15 | 0.25 | raises p* from 0.708 to 0.733 |

**Implementation note.** With fitness depending only on `k` and errors
independent across propositions, the class counts `n_0 … n_L` are a sufficient
statistic. A Wright–Fisher generation is therefore two exact multinomial draws
over `L + 1` classes, whatever the population size. `src/rng.jl` contains exact
binomial and multinomial samplers (inversion for small means, Knuth's
beta-splitting recursion for large ones). This makes populations of 10⁵ cheap
and keeps the small counts near extinction exact.

## Summary of effects

| # | Effect | Stage | Key number |
| --- | --- | --- | --- |
| 1 | All mean-field formulas (p*, Eigen threshold, quasispecies eigenvector, information decay) are reproduced by simulation | 1 | max error 0.0011 (one proposition, N = 10⁵) |
| 2 | Below the threshold, truth's extinction time grows exponentially with N; above it, only slowly | 2 | μ = 0.25: 20 → 15,174 generations as N goes 16 → 256 |
| 3 | A single true copy establishes with the branching-process probability set by R₀ = r(1 − μ) | 2 | 0.311 simulated vs 0.314 predicted at μ = 0.2 |
| 4 | Muller's ratchet: the fully accurate class is lost for good at a rate set only by n₀ = N·e^(−U/s) | 2 | rate 0.056 per generation at n₀ ≈ 0.7, ≈ 0 for n₀ > 150 |
| 5 | **Sparse networks weaken selection for truth**: they behave like a smaller effective r | 3 | ring: truth 0.42 vs 0.71 well-mixed; r_eff = 1.18 instead of 1.5 |
| 6 | **The same AI can hurt truth well-mixed but help it on sparse networks**, because its value depends on how much error is already present | 3 | "hurts" AI: ring truth 0.42 → 0.57 as α goes 0 → 1 |
| 7 | **Limited attention switches off selection**: with one post in view, truth's advantage does nothing | 4 | r = 3, S = 1: truth 0.23, the same as r = 1 |
| 8 | Popularity is heavy-tailed with or without any truth advantage | 4 | top 1% of memes carry 45–55% of all posts |
| 9 | **Whether viral memes are accurate depends on attention**: with choice, big memes are more accurate; without it, less | 4 | largest memes: 0.71 true (S = 10) vs 0.13 (S = 1) |
| 10 | The critical AI fraction α_c is reached earlier in small populations | 5 | α where survival < 50%: 0.33 (N = 100), 0.53 (N = 10³), 0.58 (N = 10⁴); theory 0.583 |
| 11 | The error threshold is blurred and shifted in finite populations; the shift shrinks as a power of N | 5 | μ_c − μ₅₀ ∝ N^(−0.60) |

The three findings that bear most directly on the paper:

- **Network structure and limited attention both act like a weaker `r`.**
  Selection needs a choice between a true and a false version. Clustered
  neighborhoods and short feeds remove that choice, so they push the ecosystem
  toward the threshold even when people genuinely prefer true content.
- **Whether AI helps or hurts is not a property of the AI alone.** The
  condition from Section 5.3, `(1 − p*)(ν_A − ν_H) > r p*(μ_A − μ_H)`, depends on the
  current truth level `p*`. Anything that lowers `p*` (sparse networks, short
  feeds) makes a fact-checking AI more valuable. This happened in both Stage 3
  and Stage 4.
- **Finite size matters near the threshold.** Real communities are finite, so
  the practical threshold sits well below the mean-field one: for N = 100,
  truth is lost at μ ≈ 0.22 rather than 1/3.

---

## Stage 1 — Validation in the large-population limit

`scripts/stage1_validate.jl` · Figure 1

The derivations' predictions were compared with Wright–Fisher simulations at
N = 10⁵ and with direct numerical iteration.

| Check | Result |
| --- | --- |
| (a) One proposition, 125 combinations of (r, μ, ν) | analytic p* vs WF mean: max error **0.0011** |
| (b) Single-peak landscape, σ = 2, ν = 0, L = 5, 10, 20 | master fraction (σQ − 1)/(σ − 1): max error ≤ 0.0007; exact class model agrees to 10⁻¹¹ |
| (b) Threshold | exact μ_c = 1 − σ^(−1/L) = 0.129, 0.067, 0.034; Eigen's ln σ/L = 0.139, 0.069, 0.035 |
| (c) Multiplicative landscape, L = 10 | master fraction = (p*)^L to 6 × 10⁻¹⁶ (the sites decouple, Section 4.2) |
| (d) Linearization (Section 4.5) | iterating the nonlinear model = Perron eigenvector of M·diag(f) to 2 × 10⁻¹³; eigenvalue = mean fitness |
| (e) Information decay, 2 × 10⁶ lineages | memory λⁿ and I(X₀; Xₙ) match theory to 0.0008 and 0.0005 bits; information halves after 5 copies vs 11.2 for the memory, the predicted factor of about 2 |

![Stage 1](figures/fig1_stage1_validation.png)

**Two things worth knowing from this stage.**

- At μ = 0 with r < 1, the fixed-point quadratic has *two* roots in [0, 1]:
  p = 1 (unstable) and ν/(1 − r) (stable). Section 3.8's uniqueness argument
  holds on [0, 1); `pstar` returns the stable root.
- A finite population started all true at μ = 0 never leaves p = 1, even when
  that fixed point is unstable, because nothing can create the first false
  copy. Absorbing states are the first finite-population effect; Stage 2
  explores them.

---

## Stage 2 — Finite populations

`scripts/stage2_finite_population.jl` · Figure 2

**(a) Wright–Fisher vs Moran.** Both converge to the same equilibrium
(r = 1.5, μ = 0.2, ν = 0.01; p* = 0.427). At N = 10⁴: WF 0.426, Moran 0.428.
They differ in noise. Moran's fluctuations are 1.3–1.4 times larger (sd 0.035
vs 0.025 at N = 10³; 0.0105 vs 0.0083 at N = 10⁴), close to the √2 expected if
its effective size is N/2. Small populations sit slightly
below p* (0.416 for WF, 0.383 for Moran at N = 100), because the occasional
near-extinction pulls the time average down.

**(b) Extinction time of truth** (ν = 0, so losing truth is permanent; μ_c = 1/3).
Median generations until the last true copy is lost:

| μ | N = 16 | 64 | 256 | 1024 |
| --- | --- | --- | --- | --- |
| 0.20 | 36 | 778 | > 50,000 | > 50,000 |
| 0.25 | 20 | 95 | 15,174 | > 50,000 |
| 0.30 | 15 | 39 | 114 | 2,714 |
| 0.333 (= μ_c) | 12 | 24 | 57 | 112 |
| 0.40 | 9 | 16 | 26 | 37 |

Below the threshold, extinction time grows exponentially in N. At and above
it, extinction time grows roughly like log N. In a finite population the sharp
threshold becomes a crossover between these two regimes. A small community
can lose a truth that a large one would keep at the same error rate.

**(c) Invasion of one true copy** into 10⁴ false copies (r = 1.5). A rare true
copy leaves Poisson(r) children, each accurate with probability 1 − μ. So it
founds a branching process with R₀ = r(1 − μ), which survives with probability
π solving 1 − π = e^(−R₀π). Simulation matches this at every μ, for example
0.582 vs 0.583 at μ = 0 and 0.091 vs 0.094 at μ = 0.3. Invasion becomes
impossible exactly at R₀ = 1, the same threshold as Section 3.7, now as an
invasion criterion.

**(d) Muller's ratchet.** Memes have many propositions (Poisson(U) new errors
per copy, cost s = 0.05 per error, no correction). The deterministic model
keeps a fully accurate class of size n₀ = N·e^(−U/s) forever. In a finite
population that class is lost by chance, never comes back, and the next-best
class takes its place: one "click." Runs with very different U and N fall on a
single curve when plotted against n₀ (Figure 2c). The rate is about 0.05 clicks
per generation for n₀ ≈ 1, 0.01 for n₀ ≈ 20, and effectively zero above
n₀ ≈ 150. In meme terms, a rare but fully accurate version of a detailed claim
is lost permanently unless the population holding it is large. Correction
(ν > 0) is the only thing that can undo a click.

![Stage 2](figures/fig2_stage2_finite_population.png)

---

## Stage 3 — Networks with human and AI agents

`scripts/stage3_networks.jl` · Figure 3

N = 1000 agents on four topologies, all with mean degree 4 except the complete
graph. Update rule: a random agent copies a neighbor chosen in proportion to
fitness, through its own channel; AI agents use the AI rates. A fraction α of
agents are AI, placed at random or on the highest-degree hubs.

**(a) Topology alone (no AI).**

| Topology | Truth, μ = 0.10 | Truth, μ = 0.20 | Excess same-state edges |
| --- | --- | --- | --- |
| complete (well-mixed) | 0.708 (theory 0.708) | 0.425 (theory 0.427) | — |
| scale-free | 0.607 | 0.257 | +0.12 |
| small-world | 0.528 | 0.167 | +0.20 |
| ring lattice | 0.421 | 0.131 | +0.25 |

Sparse networks hold far less truth than the well-mixed model predicts. The
mechanism: true and false copies form clusters (positive excess same-state
edges, i.e. local echo chambers). Inside a cluster every neighbor holds the
same version, so there is nothing to choose between. Selection acts only at
cluster boundaries, while mutation acts everywhere.

**Effective selection strength.** For each topology I fitted the `r_eff` that
makes the mean-field p* match the no-AI truth level: complete 1.50,
scale-free 1.33, small-world 1.25, ring 1.18. With that single number the
mean-field formula predicts the whole α curve: within 0.004 on the scale-free
network, 0.023 small-world, 0.053 ring. The remaining gap has a consistent
direction: simulations sit *above* the r_eff prediction as α grows. A likely
reason is that the AI adds more errors and corrections, which break up
clusters and give selection more boundaries to act on. If so, r_eff is not a
constant; it rises with the total copying noise.

**(b) The AI verdict flips with topology.** For the "hurts" AI, truth as α goes 0 → 1:

| Topology | α = 0 | α = 1 | Direction |
| --- | --- | --- | --- |
| complete | 0.707 | 0.656 | down (as mean field predicts) |
| scale-free | 0.612 | 0.594 | slightly down |
| small-world | 0.531 | 0.581 | **up** |
| ring | 0.423 | 0.573 | **up** |

This is the state dependence in Section 5.3 at work. On sparse networks, truth
starts low, so the AI's extra corrections (applied to the many false copies)
outweigh its extra corruption. The "helps" AI helps everywhere, and much more
on sparse networks (ring: 0.425 → 0.705).

**(c) AI on hubs vs at random.** Placement made little difference under this
update rule. The largest gap is about +0.02 for the helpful AI at low α on the
scale-free network (0.669 vs 0.648 at α = 0.2). In this model every agent
copies at the same rate, so hubs spread their state further but do not copy
more often. A model where hubs also post more, as influencers do, would likely
show a larger effect.

![Stage 3](figures/fig3_stage3_networks.png)

---

## Stage 4 — Limited attention

`scripts/stage4_attention.jl` · Figure 4

Modeled after Weng et al. (2012). 1000 agents on a scale-free follower network
(mean degree 6). Each agent sees only its S most recent incoming posts. On its
turn it posts a new claim (probability 0.05, true half the time) or reshares a
post from its screen, choosing in proportion to fitness. The reshare passes
through the human or AI channel.

**(a) Attention controls selection.** For an agent seeing S posts, each true
with probability p, the chance of resharing a true one is
s_S(p) = E[rT / (rT + S − T)] with T ~ Binomial(S, p). With S = 1 this is just p,
so there is no selection at all. As S → ∞ it becomes rp/(rp + 1 − p).

| S | r = 1 | r = 1.5 (mean field) | r = 3 (mean field) |
| --- | --- | --- | --- |
| 1 | 0.221 | 0.226 (0.223) | 0.229 (0.223) |
| 2 | 0.225 | 0.455 (0.497) | 0.725 (0.744) |
| 5 | 0.228 | 0.614 (0.624) | 0.807 (0.807) |
| 20 | 0.222 | 0.660 (0.663) | 0.820 (0.820) |
| 50 | 0.226 | 0.675 (0.669) | 0.822 (0.822) |

With one post in view, even a threefold preference for truth does nothing.
Most of the benefit of attention arrives by S ≈ 5. Mean field is accurate
except at S = 2–3, where real screens are correlated (neighbors share posts)
and the formula's independence assumption overstates selection by up to 0.04.

**(b) Heavy tails without quality differences.** The distribution of meme
popularity is heavy-tailed in every condition, including r = 1, where no
version is intrinsically better. The top 1% of memes carry 45–55% of all posts.
This reproduces Weng et al.'s central finding: competition for limited
attention on a network is enough to produce viral outliers.

**(c) Are viral memes accurate?** Fraction of a meme's posts that are true, by meme size:

| Condition | Smallest memes (1 post) | Largest memes (1000+ posts) |
| --- | --- | --- |
| r = 1, S = 10 (no truth advantage) | 0.49 | 0.14 |
| r = 1.5, S = 10 | 0.45 | **0.71** |
| r = 1.5, S = 1 (no choice) | 0.50 | **0.13** |

A large meme is a long chain of copies. Without selection, each extra copy
drifts it toward the corruption–correction balance ν/(μ + ν) ≈ 0.09, so
**the most viral memes are the least accurate**. With selection and enough
attention to use it, the long chains are filtered and the most viral memes are
the most accurate. The same preference for truth (r = 1.5) produces opposite
correlations between virality and accuracy depending only on screen size.

**(d) AI under limited attention.** For the "hurts" AI, truth as α goes 0 → 1:
S = 20: 0.662 → 0.630 (it hurts, as in mean field). S = 1: 0.222 → 0.421 (it
helps a lot). This is the same flip as on sparse networks, for the same
reason. Mean field predicts both within 0.005.

**(e) Collective attention.** The entropy of meme identities across all
screens rises from about 4 bits (S = 1) to about 8 bits (S = 50). More attention
means more memes coexist in view.

![Stage 4](figures/fig4_stage4_attention.png)

---

## Stage 5 — Phase diagrams and finite-size scaling

`scripts/stage5_phase_diagram.jl` · Figure 5

**(a, b) The (μ, r) phase diagram.** The analytic surface p*(μ, r) with ν = 0.01 has
the threshold curve r(1 − μ) = 1 drawn in. Wright–Fisher at N = 1000 on a 13 × 11
grid matches it with mean bias −0.0004 and max error 0.008. The largest errors
sit just above the threshold, where fluctuations are biggest.

**(c) p*(α) for the two AIs** (N = 10⁴): max error 0.0007 against the analytic
curves. The predicted slopes dp*/dα at α = 0 are −0.073 ("hurts") and +0.046 ("helps").

**(d) The critical AI fraction in finite populations.** r = 1.5, μ_H = 0.10,
μ_A = 0.50, ν = 0, so the analytic α_c = (1 − 1/r − μ_H)/(μ_A − μ_H) = 0.583.
The α at which truth survives 1000 generations in under half of runs:

| N | 100 | 1,000 | 10,000 | ∞ (theory) |
| --- | --- | --- | --- | --- |
| α where truth is lost | 0.33 | 0.53 | 0.58 | 0.583 |

The tipping point exists and converges to the formula. Small populations tip
much earlier.

**(e) Finite-size scaling of the error threshold.** μ₅₀(N) is the corruption
rate at which truth survives 2000 generations in half of runs (r = 1.5, ν = 0,
μ_c = 1/3):

| N | 100 | 316 | 1,000 | 3,162 | 10,000 | 31,623 |
| --- | --- | --- | --- | --- | --- | --- |
| μ₅₀ | 0.220 | 0.271 | 0.301 | 0.317 | 0.325 | 0.330 |
| μ_c − μ₅₀ | 0.114 | 0.062 | 0.032 | 0.017 | 0.008 | 0.0035 |

A power-law fit gives μ_c − μ₅₀ ∝ N^(−0.60). A heuristic gives an exponent of
−1/2. Near the threshold the true population behaves like a logistic process
with carrying capacity ∝ Nδ and growth rate ∝ δ (δ = μ_c − μ), whose extinction
time scales like exp(cNδ²). Setting that equal to the run length gives
δ ∝ N^(−1/2), up to logarithmic corrections. Those corrections are a plausible
reason the measured exponent is steeper at these sizes; that remains to be
checked analytically.

**(f) Single-peak (μ, L) diagram.** The fully true fraction over L = 1–30, with
the exact threshold μ_c = 1 − σ^(−1/L) and Eigen's ln σ/L overlaid. They are
nearly indistinguishable for L ≥ 10. Correction (ν = 0.01) turns the sharp edge
into a smooth crossover (`master_nu001` column in the CSV).

![Stage 5](figures/fig5_stage5_phase_diagram.png)

---

## Limitations and next steps

- **One proposition dominates.** Networks and attention use L = 1. The class
  machinery supports any L, so extending Stages 3–4 to the single-peak
  landscape is a small change. It would show whether clustering and attention
  also move Eigen's L-dependent threshold.
- **Update rule.** Stage 3 uses death–birth imitation, in which every agent
  copies at the same rate. Birth–death or activity-weighted rules, where hubs
  post more, are likely to make hub placement matter.
- **r_eff drifts with noise.** The effective-r description of networks is good
  but not exact (Stage 3). Measuring r_eff as a function of μ + ν would make
  this a quantitative result.
- **Constant fitness.** Frequency-dependent selection r(p) (bandwagon effects)
  and survival of the flattest are not yet implemented. Both are open
  questions in the derivations guide.
- **Parameters are illustrative.** The rates are the worked examples from the
  derivations, not measurements. The LLM transmission-chain experiment is what
  will put real values of μ, ν and r into these phase diagrams.

## File map

```
MemeSim/
├── Project.toml            stdlib-only Julia package
├── src/
│   ├── MemeSim.jl          module and exports
│   ├── rng.jl              exact binomial, multinomial, gamma, beta samplers
│   ├── params.jl           Rates, Ecosystem, effective rates
│   ├── analytic.jl         every closed-form / mean-field result (Derivations 1–4, branching, attention)
│   ├── landscapes.jl       fitness landscapes, class mutation matrix, quasispecies iteration and eigenvector
│   ├── wrightfisher.jl     WF populations, extinction, invasion, Muller's ratchet
│   ├── moran.jl            Moran birth–death dynamics
│   ├── networks.jl         complete, ring, Watts–Strogatz, Barabási–Albert graphs; AI placement
│   ├── network_model.jl    death–birth copying on graphs with human and AI agents
│   ├── attention.jl        limited-attention feed model
│   └── io.jl               CSV output
├── scripts/                common.jl, stage1–stage5, run_all.jl
├── test/runtests.jl        144 tests
├── plots/make_figures.py   figures from results/*.csv
├── results/                CSV outputs and run_log.txt
└── figures/                fig1–fig5 PNGs
```
