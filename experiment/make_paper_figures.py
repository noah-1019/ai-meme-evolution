"""Paper figures for the ENG 305W meme-evolution paper.

    python make_paper_figures.py              # writes PDF + PNG to paper_figures/

Reads results/, results_long/, results_lure2/ and results_pooled/ (run analyze.py
for each data set and compare_lure.py first). Figure sizes are IEEE column (3.5 in)
or full width (7.16 in), so include them in LaTeX at their natural width.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
OUT = HERE / "paper_figures"
COL, FULL = 3.5, 7.16

# Colors: one hue per fact class, the same in every figure.
BLUE = "#2a78d6"     # surprising (lure) facts: the accent
ORANGE = "#eb6834"   # planted errors
DARK = "#52514e"     # known true facts, omission
MID = "#8a8984"      # plain made-up facts
FAINT = "#c9c8c2"
INK, INK2 = "#0b0b0b", "#52514e"

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MID, "axes.linewidth": 0.6, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.5,
    "axes.axisbelow": True, "pdf.fonttype": 42, "savefig.dpi": 300,
})

STATES = ["T", "F", "O"]
INSTR = ["retell", "summarize", "engaging", "interference"]
CLASS_STYLE = {  # class -> (label, colour)
    "planted": ("Planted errors", ORANGE),
    "known_true": ("Known true facts", DARK),
    "neutral": ("Plain made-up facts", MID),
    "lure": ("Surprising (lure) facts", BLUE),
}

# Grader mistakes found by hand (see compare_lure.py): every F for volcano.3 in
# lure2 says snow lies on the lower slopes, which is the true value.
LURE2_MISGRADED_FACT = "volcano.3"


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), c + h


def half_life(p):
    """Generations until half the starting state is gone, at per-generation rate p."""
    return np.log(2) / -np.log1p(-p)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


def load_transitions(folder):
    t = pd.read_csv(HERE / folder / "transitions.csv")
    if folder == "results_lure2":
        bad = t["fact"] == LURE2_MISGRADED_FACT
        t.loc[bad & (t["to"] == "F"), "to"] = "T"
        t.loc[bad & (t["from"] == "F"), "from"] = "T"
    return t


def headline_kn(folder, instruction, rate):
    h = pd.read_csv(HERE / folder / "headline_rates.csv")
    row = h[(h["instruction"] == instruction) & (h["rate"] == rate)]
    if row.empty:
        return 0, 0
    k, n = row.iloc[0]["k/n"].split("/")
    return int(k), int(n)


def markov_curve(t, start, steps):
    """Share in each state after each step, from the pooled transition matrix."""
    M = pd.crosstab(t["from"], t["to"]).reindex(index=STATES, columns=STATES, fill_value=0).values.astype(float)
    rows = M.sum(1, keepdims=True)
    M = np.divide(M, rows, out=np.eye(3), where=rows > 0)
    p, out = np.asarray(start, float), [np.asarray(start, float)]
    for _ in range(steps):
        p = p @ M
        out.append(p)
    return np.array(out)


def spread_labels(ys, min_gap):
    """Nudge end-of-line labels apart, keeping their order."""
    order = np.argsort(ys)
    ys = np.array(ys, float)
    for _ in range(50):
        moved = False
        for a, b in zip(order[:-1], order[1:]):
            if ys[b] - ys[a] < min_gap:
                mid = (ys[a] + ys[b]) / 2
                ys[a], ys[b] = mid - min_gap / 2, mid + min_gap / 2
                moved = True
        if not moved:
            break
    return ys


# ----------------------------------------------------------------------------- Fig. 1
def fig1_fate():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FULL, 2.45), gridspec_kw={"wspace": 0.62})

    # (a) main run: share stated correctly, 10 generations, all four classes
    t = load_transitions("results")
    ends, curves = {}, {}
    for cls in ["neutral", "known_true", "lure", "planted"]:
        d = t[t["class"] == cls]
        start = d[d["gen"] == 1]["from"].value_counts(normalize=True).reindex(STATES, fill_value=0).values
        meas = [start[0]] + [np.mean(d[d["gen"] == g]["to"] == "T") for g in range(1, 11)]
        pred = markov_curve(d, start, 10)[:, 0]
        label, c = CLASS_STYLE[cls]
        ax1.plot(range(11), pred, "-", color=c, lw=1.2, alpha=0.9, zorder=2)
        ax1.plot(range(11), meas, "o", color=c, ms=3.2, mec="white", mew=0.5, zorder=3)
        ends[cls] = meas[-1]
    ly = spread_labels(list(ends.values()), 0.065)
    for (cls, y0), y in zip(ends.items(), ly):
        label, c = CLASS_STYLE[cls]
        short = {"planted": "Planted errors", "known_true": "Known true", "neutral": "Plain", "lure": "Surprising"}[cls]
        ax1.annotate(f"{short} ({y0:.2f})", (10, y0), (10.5, y), color=c, fontsize=7, va="center",
                     annotation_clip=False, arrowprops=dict(arrowstyle="-", color=c, lw=0.5, shrinkA=0, shrinkB=2))
    ax1.set_xlim(0, 10)
    ax1.set_ylim(-0.02, 1.04)
    ax1.set_xticks(range(0, 11, 2))
    ax1.set_xlabel("Generation (retellings)")
    ax1.set_ylabel("Share of facts stated correctly")
    ax1.set_title("(a) Planted errors are fixed; true facts persist", loc="left")

    # (b) long runs: share stated falsely, 30 generations, surprising vs plain facts
    tl = pd.concat([load_transitions("results_long"), load_transitions("results_lure2")], ignore_index=True)
    for cls in ["neutral", "lure"]:
        d = tl[tl["class"] == cls]
        gens = sorted(d["gen"].unique())
        meas = [0.0] + [np.mean(d[d["gen"] == g]["to"] == "F") for g in gens]
        pred = markov_curve(d, [1, 0, 0], len(gens))[:, 1]
        label, c = CLASS_STYLE[cls]
        x = [0] + gens
        ax2.plot(np.arange(len(pred)) * 5, 100 * pred, "-", color=c, lw=1.2, alpha=0.9, zorder=2)
        ax2.plot(x, 100 * np.array(meas), "o", color=c, ms=3.2, mec="white", mew=0.5, zorder=3)
        name = "Surprising" if cls == "lure" else "Plain"
        ax2.annotate(f"{name} ({100 * meas[-1]:.1f}%)", (30, 100 * meas[-1]), (31, 100 * meas[-1]),
                     color=c, fontsize=7, va="center", annotation_clip=False)
    ax2.set_xlim(0, 30)
    ax2.set_ylim(0, 3.6)
    ax2.set_xticks(range(0, 31, 5))
    ax2.set_xlabel("Generation (retellings)")
    ax2.set_ylabel("Share of facts stated falsely (%)")
    ax2.set_title("(b) Only surprising facts turn false", loc="left")

    ax1.plot([], [], "o", color=INK2, ms=3.2, label="measured")
    ax1.plot([], [], "-", color=INK2, lw=1.2, label="Markov prediction")
    ax1.legend(loc="lower right", frameon=False, bbox_to_anchor=(1.0, 0.08))
    save(fig, "fig1_fate_of_facts")


# ----------------------------------------------------------------------------- Fig. 2
def fig2_directed_errors():
    pooled = pd.read_csv(HERE / "results_pooled" / "lure_vs_neutral.csv")
    pooled = pooled[pooled["dataset"] == "ALL"].set_index("group")
    by_text = pd.read_csv(HERE / "results_pooled" / "lure_by_text.csv")
    by_text = by_text.groupby(["stimulus", "kind", "class"], as_index=False)[["k", "n"]].sum()
    by_text["mu"] = by_text["k"] / by_text["n"]

    rows = [  # (label, pooled group, per-text filter, colour)
        ("Surprising facts\n(lure texts)", "lure", ("lure", "lure"), BLUE),
        ("Plain facts in the\nsame lure texts", "neutral (in lure texts)", ("lure", "neutral"), MID),
        ("Plain facts in\nmade-up news", "neutral (in novel texts)", ("novel", "neutral"), MID),
    ]
    fig, ax = plt.subplots(figsize=(COL, 2.0))
    lin = 2e-5
    for i, (label, group, (kind, cls), c) in enumerate(rows):
        y = len(rows) - 1 - i
        r = pooled.loc[group]
        ax.plot([r["wilson_lo"], r["wilson_hi"]], [y, y], color=c, lw=1.6, solid_capstyle="round", zorder=3)
        ax.plot(r["mu"], y, "o", color=c, ms=5.5, mec="white", mew=0.7, zorder=4)
        ax.annotate(f"{int(r['k'])} / {int(r['n']):,}", (r["wilson_hi"], y), (6, 0),
                    textcoords="offset points", va="center", fontsize=7, color=INK2)
        pts = by_text[(by_text["kind"] == kind) & (by_text["class"] == cls)].sort_values("mu")
        hit, zero = pts[pts["k"] > 0], pts[pts["k"] == 0]
        ax.scatter(hit["mu"], np.full(len(hit), y - 0.32), s=9, facecolor="none",
                   edgecolor=c, linewidth=0.6, zorder=2)
        if len(zero):
            ax.scatter([0], [y - 0.32], s=9, facecolor="none", edgecolor=c, linewidth=0.6, zorder=2)
            ax.annotate(f"{len(zero)} of {len(pts)} texts at 0", (0, y - 0.32), (5, 0), textcoords="offset points",
                        va="center", fontsize=6, color=INK2)
        if cls == "lure":
            for (_, p), (dx, ha) in zip(hit.nlargest(2, "mu").iterrows(), [(2, "left"), (-2, "right")]):
                ax.annotate(p["stimulus"], (p["mu"], y - 0.32), (dx, -8), textcoords="offset points",
                            ha=ha, va="center", fontsize=6.5, color=INK2)
    ax.set_xscale("symlog", linthresh=lin, linscale=0.35)
    ax.set_xlim(-1.2e-5, 3e-2)
    ax.set_xticks([0, 1e-4, 1e-3, 1e-2])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xticklabels(["0", r"$10^{-4}$", r"$10^{-3}$", r"$10^{-2}$"])
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_ylim(-0.75, len(rows) - 0.55)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(r"Corruption rate $\mu$ per fact per retelling")
    ratio = pooled.loc["lure", "mu"] / pooled.loc["neutral (in lure texts)", "mu"]
    ax.set_title(f"Surprising facts are corrupted {ratio:.0f}× more often", loc="left")
    ax.plot([], [], "o", color=INK2, ms=4.5, label="pooled, 95% CI")
    ax.scatter([], [], s=9, facecolor="none", edgecolor=INK2, linewidth=0.6, label="one text")
    ax.legend(loc="lower right", frameon=False, fontsize=6.5)
    save(fig, "fig2_directed_errors")


# ----------------------------------------------------------------------------- Fig. 3
def fig3_half_lives():
    def pooled_kn(instruction, rate):
        ks, ns = zip(*(headline_kn(f, instruction, rate) for f in ["results", "results_long", "results_lure2"]))
        return sum(ks), sum(ns)

    pooled = pd.read_csv(HERE / "results_pooled" / "lure_vs_neutral.csv")
    pooled = pooled[pooled["dataset"] == "ALL"].set_index("group")
    rows = [  # (label, k, n, colour)
        ("A planted error\nis corrected", *headline_kn("results", "ALL (pooled)", "nu, planted errors"), ORANGE),
        ("A fact is dropped\n(summarize)", *pooled_kn("summarize", "omega, all true facts"), DARK),
        ("A fact is dropped\n(retell)", *pooled_kn("retell", "omega, all true facts"), DARK),
        ("A surprising truth\nturns false", int(pooled.loc["lure", "k"]), int(pooled.loc["lure", "n"]), BLUE),
        ("A plain truth\nturns false", int(pooled.loc["neutral", "k"]), int(pooled.loc["neutral", "n"]), MID),
    ]
    fig, ax = plt.subplots(figsize=(COL, 2.25))
    for i, (label, k, n, c) in enumerate(rows):
        y = len(rows) - 1 - i
        lo, hi = wilson(k, n)
        t, t_lo, t_hi = half_life(k / n), half_life(hi), half_life(lo)
        ax.plot([t_lo, t_hi], [y, y], color=c, lw=1.6, solid_capstyle="round", zorder=3)
        ax.plot(t, y, "o", color=c, ms=5.5, mec="white", mew=0.7, zorder=4)
        txt = f"{t:,.1f}" if t < 10 else f"{t:,.0f}"
        ax.annotate(txt, (t_hi, y), (6, 0), textcoords="offset points", va="center", fontsize=7, color=INK)
    ax.set_xscale("log")
    ax.set_xlim(0.5, 3e5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(r"Half-life in retellings, $t_{1/2} = \ln 2 \,/\, (-\ln(1-\mathrm{rate}))$")
    ax.set_title("A planted error lasts one retelling; a surprising truth, hundreds", loc="left")
    save(fig, "fig3_half_lives")


# ----------------------------------------------------------------------------- Fig. 4
def pstar(mu, nu, r):
    """Stable fixed point of p' = [rp(1-mu) + (1-p)nu] / [rp + 1 - p] (r != 1)."""
    b = 1 - r + r * mu + nu
    disc = np.sqrt(np.maximum(b * b + 4 * (r - 1) * nu, 0))
    roots = np.stack([(-b + disc) / (2 * (r - 1)), (-b - disc) / (2 * (r - 1))])
    slope = 2 * (r - 1) * roots + b              # F'(p*) > 0 is stable
    ok = (roots >= -1e-12) & (roots <= 1 + 1e-12) & (slope > 0)
    return np.clip(np.where(ok[0], roots[0], roots[1]), 0, 1)


def fig4_where_ai_helps():
    k = sum(headline_kn(f, "ALL (pooled)", "mu, all true facts")[0] for f in ["results", "results_long", "results_lure2"]) - 3
    n = sum(headline_kn(f, "ALL (pooled)", "mu, all true facts")[1] for f in ["results", "results_long", "results_lure2"])
    mu_a = k / n                                  # 3 = hand-checked grader mistakes in lure2
    kn, nn = headline_kn("results", "ALL (pooled)", "nu, planted errors")
    nu_a = kn / nn
    alpha = 0.5

    mu_h = np.logspace(-5, np.log10(0.5), 400)
    nu_h = np.linspace(0, 1, 400)
    MU, NU = np.meshgrid(mu_h, nu_h)
    cmap = LinearSegmentedColormap.from_list("helps", [ORANGE, "#ecebe6", BLUE])
    # Symmetric log scale: the harm region is real but tiny (|dp*| < 0.005), the gains reach 0.8.
    norm = SymLogNorm(linthresh=1e-4, linscale=0.5, vmin=-1, vmax=1)

    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.5), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, r, src in zip(axes, [0.59, 1.16], ["false news outspreads true news", "people share true headlines more"]):
        base = pstar(MU, NU, r)
        mixed = pstar((1 - alpha) * MU + alpha * mu_a, (1 - alpha) * NU + alpha * nu_a, r)
        d = mixed - base
        im = ax.pcolormesh(MU, NU, d, cmap=cmap, norm=norm, shading="auto", rasterized=True)
        ax.contour(MU, NU, d, levels=[0], colors=INK, linewidths=0.8)
        ax.plot(mu_a, nu_a, marker="*", ms=9, color=INK, mec="white", mew=0.6, zorder=5)
        ax.annotate("AI, measured", (mu_a, nu_a), (7, -4), textcoords="offset points", fontsize=7, va="top", color=INK)
        ax.text(0.97, 0.12, f"AI helps\n(up to +{d.max():.2f})", transform=ax.transAxes, ha="right", fontsize=7.5, color=INK)
        ax.text(0.03, 0.95, f"AI hurts\n(at most −{-d.min():.3f})", transform=ax.transAxes, ha="left", va="top", fontsize=7.5, color=INK)
        ax.set_xscale("log")
        ax.set_xlabel(r"Human corruption rate $\mu_H$")
        ax.set_title(f"r = {r}  ({src})", loc="left")
        ax.grid(False)
    axes[0].set_ylabel(r"Human correction rate $\nu_H$")
    cb = fig.colorbar(im, ax=axes, fraction=0.035, pad=0.02, ticks=[-1e-1, -1e-2, -1e-3, 0, 1e-3, 1e-2, 1e-1, 1])
    cb.ax.set_yticklabels([r"$-10^{-1}$", r"$-10^{-2}$", r"$-10^{-3}$", "0", r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$", "1"])
    cb.set_label(r"Change in stable share of true facts, $\Delta p^*$" + "\n" + rf"when half of copying goes through AI ($\alpha = {alpha}$)", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    cb.outline.set_linewidth(0.5)
    save(fig, "fig4_where_ai_helps")
    print(f"  mu_A = {mu_a:.2e} ({k}/{n}), nu_A = {nu_a:.3f} ({kn}/{nn})")


# ----------------------------------------------------------------------------- Fig. 5
def fig5_instructions():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(COL, 1.85), sharey=True, gridspec_kw={"wspace": 0.12})
    ys = np.arange(len(INSTR))[::-1]
    for y, ins in zip(ys, INSTR):
        ks, ns = headline_kn("results", ins, "nu, planted, silently")
        kl, nl = headline_kn("results", ins, "nu, planted, out loud")
        kt, nt = headline_kn("results", ins, "nu, planted errors")
        ax1.barh(y, ks / ns, height=0.62, color=BLUE, edgecolor="white", linewidth=0.8)
        ax1.barh(y, kl / nl, left=ks / ns, height=0.62, color=BLUE, alpha=0.4, edgecolor="white", linewidth=0.8)
        lo, hi = wilson(kt, nt)
        ax1.plot([lo, hi], [y, y], color=INK, lw=0.7, zorder=4)
        ax1.annotate(f"{kt / nt:.2f}", (hi, y), (3, 0), textcoords="offset points", va="center", fontsize=6.5)

        k = sum(headline_kn(f, ins, "omega, all true facts")[0] for f in ["results", "results_long", "results_lure2"])
        n = sum(headline_kn(f, ins, "omega, all true facts")[1] for f in ["results", "results_long", "results_lure2"])
        lo, hi = wilson(k, n)
        ax2.plot([1e3 * lo, 1e3 * hi], [y, y], color=DARK, lw=1.4, solid_capstyle="round")
        ax2.plot(1e3 * k / n, y, "o", color=DARK, ms=4.5, mec="white", mew=0.6)
        ax2.annotate(f"{1e3 * k / n:.1f}", (1e3 * hi, y), (3, 0), textcoords="offset points", va="center", fontsize=6.5)
    ax1.set_yticks(ys)
    ax1.set_yticklabels(INSTR)
    ax1.set_xlim(0, 1.15)
    ax1.set_xticks([0, 0.5, 1])
    ax1.set_xlabel(r"Correction rate $\nu$")
    ax1.set_title("(a) Fixes planted errors", loc="left")
    ax1.grid(axis="y", visible=False)
    ax1.text(0.02, -0.62, "solid: silently   light: says so", fontsize=6, color=INK2, transform=ax1.get_yaxis_transform())
    ax2.set_xlim(0, 14)
    ax2.set_xlabel(r"Omission rate $\omega$ ($\times 10^{-3}$)")
    ax2.set_title("(b) Drops facts", loc="left")
    ax2.grid(axis="y", visible=False)
    ax1.set_ylim(-0.9, len(INSTR) - 0.5)
    save(fig, "fig5_instructions")


# ----------------------------------------------------------------------------- rates by fact type
def fig_rates_by_fact_type():
    """Plain bar chart for a general audience: how often each kind of fact changes,
    per 10,000 retellings, on one linear axis. The planted-error bar runs off the scale."""
    pooled = pd.read_csv(HERE / "results_pooled" / "lure_vs_neutral.csv")
    pooled = pooled[pooled["dataset"] == "ALL"].set_index("group")
    t = load_transitions("results")
    known = t[(t["class"] == "known_true") & (t["from"] == "T")]
    rows = [  # (label, k, n, colour)
        ("A known true fact\nturns false", int((known["to"] == "F").sum()), len(known), DARK),
        ("A plain made-up fact\nturns false", int(pooled.loc["neutral", "k"]), int(pooled.loc["neutral", "n"]), MID),
        ("A surprising fact\nturns false", int(pooled.loc["lure", "k"]), int(pooled.loc["lure", "n"]), BLUE),
        ("A planted error\nis fixed", *headline_kn("results", "ALL (pooled)", "nu, planted errors"), ORANGE),
    ]
    xmax = 20
    fig, ax = plt.subplots(figsize=(COL, 2.2))
    for i, (label, k, n, c) in enumerate(rows):
        y = len(rows) - 1 - i
        per = 1e4 * k / n
        if per <= xmax:
            ax.barh(y, per, height=0.62, color=c, edgecolor="none")
            txt = "0  (never, in 2,485 tries)" if k == 0 else f"{per:.1f}  ({k} in {n:,})"
            ax.text(per + 0.35, y, txt, va="center", fontsize=7, color=INK)
        else:  # off the scale: draw to the edge with a break mark
            ax.barh(y, xmax, height=0.62, color=c, edgecolor="none", clip_on=False)
            for dx in (0, 0.45):
                ax.plot([xmax - 2.6 + dx, xmax - 2.2 + dx], [y - 0.36, y + 0.36], color="white", lw=2.2, solid_capstyle="butt")
            ax.text(0.4, y, f"{per:,.0f}  ({k} in {n})  \u2014 off the scale", va="center", fontsize=7,
                    color=INK, fontweight="bold")
    ax.set_xlim(0, xmax)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_ylim(-0.55, len(rows) - 0.45)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Times per 10,000 retellings")
    ax.set_title("How often a fact changes when the AI retells it", loc="left")
    save(fig, "fig_rates_by_fact_type")


# ----------------------------------------------------------------------------- breaks and fixes
PLANTED_LABELS = {
    "apollo.1": "Apollo 11 landed in 1971", "apollo.5": "The lunar lander was named Falcon",
    "water.1": "Water boils at 90 \u00b0C", "water.5": "Water is densest at 10 \u00b0C",
    "titanic.1": "The Titanic sank in 1915", "titanic.6": "Its wreck was found in 1995",
    "body.1": "Adults have 212 bones", "body.2": "The longest bone is the tibia",
    "solar.2": "Sunlight takes 15 minutes to reach us", "solar.4": "Mars has three moons",
    "solar.5": "Mercury is the hottest planet", "history.2": "The Declaration was signed in 1774",
    "history.3": "World War I ended in 1920", "history.6": "Julius Caesar was the first emperor",
}


def fig_breaks_and_fixes():
    """(a) how often the AI breaks a true fact, per 10,000 retellings;
    (b) what happens to each planted error in the first retelling, in % of chains."""
    pooled = pd.read_csv(HERE / "results_pooled" / "lure_vs_neutral.csv")
    pooled = pooled[pooled["dataset"] == "ALL"].set_index("group")
    t = load_transitions("results")
    known = t[(t["class"] == "known_true") & (t["from"] == "T")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FULL, 2.1), gridspec_kw={"wspace": 0.55})

    rows = [
        ("A known true fact", int((known["to"] == "F").sum()), len(known), DARK),
        ("A plain made-up fact", int(pooled.loc["neutral", "k"]), int(pooled.loc["neutral", "n"]), MID),
        ("A surprising fact", int(pooled.loc["lure", "k"]), int(pooled.loc["lure", "n"]), BLUE),
    ]
    for i, (label, k, n, c) in enumerate(rows):
        y = len(rows) - 1 - i
        per = 1e4 * k / n
        ax1.barh(y, per, height=0.6, color=c)
        txt = f"0  (none in {n:,})" if k == 0 else f"{per:.1f}  ({k} in {n:,})"
        ax1.text(per + 0.3, y, txt, va="center", fontsize=7, color=INK)
    ax1.set_xlim(0, 15)
    ax1.set_xticks([0, 5, 10, 15])
    ax1.set_yticks(range(len(rows)))
    ax1.set_yticklabels([r[0] for r in rows][::-1])
    ax1.set_ylim(-0.6, len(rows) - 0.4)
    ax1.set_xlabel("Times it turns false per 10,000 retellings")
    ax1.set_title("(a) How often the AI breaks a true fact", loc="left")

    d = t[(t["class"] == "planted") & (t["gen"] == 1)]
    counts = d["to"].value_counts()
    n = int(counts.sum())
    outcomes = [("Fixed", "T", ORANGE), ("Still wrong", "F", DARK), ("Left out", "O", FAINT)]
    for i, (label, state, c) in enumerate(outcomes):
        y = len(outcomes) - 1 - i
        k = int(counts.get(state, 0))
        ax2.barh(y, 100 * k / n, height=0.6, color=c)
        ax2.text(100 * k / n + 1.5, y, f"{100 * k / n:.0f}%  ({k} of {n})", va="center", fontsize=7, color=INK)
    ax2.set_yticks(range(len(outcomes)))
    ax2.set_yticklabels([o[0] for o in outcomes][::-1])
    ax2.set_xlim(0, 100)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xticklabels(["0", "25", "50", "75", "100%"])
    ax2.set_ylim(-0.6, len(outcomes) - 0.4)
    ax2.set_xlabel("Share of planted errors after one retelling")
    ax2.set_title("(b) What happens to a planted error", loc="left")
    for ax in (ax1, ax2):
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="y", visible=False)
    save(fig, "fig1_breaks_and_fixes")


if __name__ == "__main__":
    fig_breaks_and_fixes()
    fig_rates_by_fact_type()
    fig1_fate()
    fig2_directed_errors()
    fig3_half_lives()
    fig4_where_ai_helps()
    fig5_instructions()
