"""Make the MemeSim figures from the CSV files in results/.

Usage (from the MemeSim folder):
    python3 plots/make_figures.py

Needs numpy and matplotlib. Writes PNGs to figures/.
"""
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

# Categorical slots in fixed order (never cycled), text inks and surface.
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, SURFACE, GRID = "#0b0b0b", "#52514e", "#8a8984", "#fcfcfb", "#e4e3df"
BLUES = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.labelsize": 10, "font.size": 9.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 1.8, "lines.markersize": 5,
    "legend.frameon": False, "legend.fontsize": 8.5, "figure.dpi": 150,
})


def load(name):
    return np.genfromtxt(RES / name, delimiter=",", names=True, dtype=None, encoding="utf-8")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=180)
    plt.close(fig)
    print("wrote", FIG / name)


# ---------------------------------------------------------------------------
# Stage 1
# ---------------------------------------------------------------------------
def fig_stage1():
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    d = load("stage1_single.csv")
    cases = [(0.8, 0.01), (1.5, 0.01), (2.0, 0.01), (1.5, 0.0), (2.0, 0.0)]
    for k, (r, nu) in enumerate(cases):
        m = (np.isclose(d["r"], r)) & (np.isclose(d["nu"], nu))
        ls = "-" if nu > 0 else "--"
        ax[0].plot(d["mu"][m], d["analytic"][m], ls, color=C[k], label=f"r = {r}, ν = {nu}")
        ax[0].plot(d["mu"][m], d["wf_mean"][m], "o", color=C[k], mfc="none", ms=4.5)
    ax[0].set(xlabel="corruption rate μ", ylabel="equilibrium truth fraction p*",
              title="(a) One proposition: theory (lines) vs WF, N = 10⁵ (circles)")
    ax[0].legend(loc="upper right")

    d = load("stage1_singlepeak.csv")
    for k, L in enumerate([5, 10, 20]):
        m = d["L"] == L
        ax[1].plot(d["mu"][m], d["analytic"][m], "-", color=C[k], label=f"L = {L}")
        ax[1].plot(d["mu"][m], d["wf_mean"][m], "o", color=C[k], mfc="none", ms=4.5)
        ax[1].axvline(d["mu_c_exact"][m][0], color=C[k], lw=1, ls=":")
    ax[1].set(xlabel="per-proposition corruption rate μ", ylabel="fully true fraction (master)",
              title="(b) Eigen threshold, single peak σ = 2, ν = 0")
    ax[1].legend(title="dotted: μ_c = 1 − σ^(−1/L)", title_fontsize=8)

    d = load("stage1_information.csv")
    ax[2].plot(d["n"], d["memory_theory"], "-", color=C[0], label="memory  aₙ − bₙ = λⁿ")
    ax[2].plot(d["n"], d["memory_sim"], "o", color=C[0], mfc="none", ms=4)
    ax[2].plot(d["n"], d["MI_theory"], "-", color=C[1], label="mutual information I(X₀;Xₙ), bits")
    ax[2].plot(d["n"], d["MI_sim"], "o", color=C[1], mfc="none", ms=4)
    ax[2].axhline(0.5, color=MUTED, lw=1, ls=":")
    ax[2].set(xlabel="number of copies n", ylabel="value",
              title="(c) Information decay, μ = 0.05, ν = 0.01")
    ax[2].legend()
    save(fig, "fig1_stage1_validation.png")


# ---------------------------------------------------------------------------
# Stage 2
# ---------------------------------------------------------------------------
def fig_stage2():
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    d = load("stage2_extinction.csv")
    mus = np.unique(d["mu"])
    for k, mu in enumerate(mus):
        m = np.isclose(d["mu"], mu)
        cens = d["censored_frac"][m] >= 0.5
        y = np.where(cens, np.nan, d["median_time"][m])
        label = f"μ = {mu:.3f}" + ("  (= μ_c)" if np.isclose(mu, 1 / 3) else "")
        ax[0].plot(d["N"][m], y, "o-", color=C[k % 8], label=label, ms=4)
    ax[0].set(xscale="log", yscale="log", xlabel="population size N",
              ylabel="median generations until truth is lost",
              title="(a) Extinction time of truth, r = 1.5, ν = 0")
    ax[0].legend(fontsize=7.5, ncol=2, title="missing points: beyond the run cap", title_fontsize=7.5)

    d = load("stage2_invasion.csv")
    mu = np.linspace(0, 0.5, 200)
    R = 1.5 * (1 - mu)
    pi = []
    for x in R:
        p = 0.0
        if x > 1:
            p = 1.0
            for _ in range(200):
                p = 1 - np.exp(-x * p)
        pi.append(p)
    ax[1].plot(mu, pi, "-", color=C[0], label="branching theory: 1 − π = e^(−r(1−μ)π)")
    ax[1].errorbar(d["mu"], d["sim"], yerr=2 * d["sim_se"], fmt="o", color=C[1], ms=4.5,
                   label="WF simulation, N = 10⁴", capsize=2)
    ax[1].axvline(1 / 3, color=MUTED, lw=1, ls=":")
    ax[1].set(xlabel="corruption rate μ", ylabel="probability one true copy establishes",
              title="(b) Invasion of a single true copy, r = 1.5")
    ax[1].legend()

    d = load("stage2_ratchet.csv")
    for k, U in enumerate(np.unique(d["U"])):
        m = np.isclose(d["U"], U)
        ax[2].errorbar(d["n0"][m], d["click_rate"][m], yerr=d["click_rate_sd"][m], fmt="o-",
                       color=C[k], ms=4.5, capsize=2, label=f"U = {U}")
    ax[2].set(xscale="log", xlabel="Haigh's n₀ = N·e^(−U/s)", ylabel="ratchet clicks per generation",
              title="(c) Muller's ratchet collapses onto n₀ (s = 0.05)")
    ax[2].legend(title="genomic error rate", title_fontsize=8)
    save(fig, "fig2_stage2_finite_population.png")


# ---------------------------------------------------------------------------
# Stage 3
# ---------------------------------------------------------------------------
def fig_stage3():
    d = load("stage3_alpha_sweep.csv")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    configs = [("complete", "random"), ("ring", "random"), ("small-world", "random"),
               ("scale-free", "random"), ("scale-free", "hubs")]
    for j, ai in enumerate(["hurts", "helps"]):
        a = ax[j]
        base = (d["ai_type"] == ai) & (d["topology"] == "complete")
        a.plot(d["alpha"][base], d["meanfield"][base], "-", color=INK, lw=1.4, label="mean field (true r = 1.5)")
        for k, (topo, pl) in enumerate(configs):
            m = (d["ai_type"] == ai) & (d["topology"] == topo) & (d["placement"] == pl)
            reff = d["r_eff"][m][0]
            ls = "--" if pl == "hubs" else "-"
            col = C[4] if pl == "hubs" else C[k]
            a.errorbar(d["alpha"][m], d["truth"][m], yerr=2 * d["se"][m], fmt="o", color=col, ms=4,
                       capsize=0, label=f"{topo}{' (AI on hubs)' if pl == 'hubs' else ''}, r_eff = {reff:.2f}")
            a.plot(d["alpha"][m], d["meanfield_reff"][m], ls, color=col, lw=1.2, alpha=0.9)
        a.set(xlabel="fraction of copy events through AI, α",
              title=f"({'a' if j == 0 else 'b'}) AI that {ai} truth in mean field"
                    + (" (μ_A=0.15, ν_A=0.10)" if ai == "hurts" else " (μ_A=0.15, ν_A=0.25)"))
        if j == 0:
            a.set_ylabel("time-averaged truth fraction")
    ax[1].legend(loc="lower right", fontsize=7.5,
                 title="points: simulation, N = 1000; thin lines: mean field with r_eff", title_fontsize=7.5)
    save(fig, "fig3_stage3_networks.png")


# ---------------------------------------------------------------------------
# Stage 4
# ---------------------------------------------------------------------------
def fig_stage4():
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    d = load("stage4_screen_size.csv")
    for k, r in enumerate([1.0, 1.5, 3.0]):
        m = np.isclose(d["r"], r)
        ax[0].plot(d["S"][m], d["meanfield"][m], "-", color=C[k], label=f"r = {r}")
        ax[0].errorbar(d["S"][m], d["truth"][m], yerr=2 * d["se"][m], fmt="o", color=C[k], mfc="none", ms=5)
        ax[0].axhline(d["meanfield_unlimited"][m][0], color=C[k], lw=1, ls=":")
    ax[0].set(xscale="log", xlabel="screen size S (posts an agent can attend to)",
              ylabel="fraction of posts that are true",
              title="(a) Limited attention switches off selection")
    ax[0].legend(title="lines: mean field; dotted: S → ∞", title_fontsize=8)

    d = load("stage4_popularity.csv")
    conds = [(1.0, 10, "r = 1, S = 10"), (1.5, 10, "r = 1.5, S = 10"), (1.5, 1, "r = 1.5, S = 1")]
    for k, (r, S, lab) in enumerate(conds):
        m = np.isclose(d["r"], r) & (d["S"] == S)
        p = np.sort(d["popularity"][m])
        ccdf = 1 - np.arange(len(p)) / len(p)
        ax[1].plot(p, ccdf, "-", color=C[k], label=lab, drawstyle="steps-post")
    ax[1].set(xscale="log", yscale="log", xlabel="meme popularity (number of posts)",
              ylabel="fraction of memes at least this popular", title="(b) Heavy-tailed popularity")
    ax[1].legend()

    d = load("stage4_truth_by_popularity.csv")
    for k, (r, S, lab) in enumerate(conds):
        m = np.isclose(d["r"], r) & (d["S"] == S)
        ax[2].plot(d["bin_lower"][m], d["truth"][m], "o-", color=C[k], label=lab, ms=4.5)
    ax[2].set(xscale="log", xlabel="meme popularity (bin lower edge, posts)",
              ylabel="fraction of the meme's posts that are true",
              title="(c) Are viral memes accurate? Depends on attention")
    ax[2].legend()
    save(fig, "fig4_stage4_attention.png")


# ---------------------------------------------------------------------------
# Stage 5
# ---------------------------------------------------------------------------
def fig_stage5():
    fig, ax = plt.subplots(2, 2, figsize=(12, 9))
    d = load("stage5_phase_analytic.csv")
    m = np.isclose(d["nu"], 0.01)
    mus, rs = np.unique(d["mu"][m]), np.unique(d["r"][m])
    Z = d["pstar"][m].reshape(len(mus), len(rs))
    im = ax[0, 0].pcolormesh(rs, mus, Z, cmap=BLUES, vmin=0, vmax=1, shading="nearest")
    rr = np.linspace(1.0001, 3, 200)
    ax[0, 0].plot(rr, 1 - 1 / rr, "-", color=C[1], lw=2, label="threshold r(1 − μ) = 1 (ν = 0)")
    s = load("stage5_phase_sim.csv")
    err = np.abs(s["wf_mean"] - s["analytic"])
    ax[0, 0].scatter(s["r"], s["mu"], s=8 + 600 * err, facecolors="none", edgecolors=INK, lw=0.7,
                     label=f"WF N = 1000 checks (size ∝ error, max {err.max():.3f})")
    ax[0, 0].set(xlabel="selective advantage of truth r", ylabel="corruption rate μ",
                 title="(a) Phase diagram p*(μ, r), ν = 0.01", ylim=(0, 0.6))
    ax[0, 0].legend(loc="upper left", fontsize=8)
    fig.colorbar(im, ax=ax[0, 0], label="equilibrium truth fraction p*")

    d = load("stage5_singlepeak_phase.csv")
    Ls, mus = np.unique(d["L"]), np.unique(d["mu"])
    Z = d["master_nu0"].reshape(len(Ls), len(mus)).T
    im2 = ax[0, 1].pcolormesh(Ls, mus, Z, cmap=BLUES, vmin=0, vmax=1, shading="nearest")
    LL = np.linspace(1, 30, 200)
    ax[0, 1].plot(LL, 1 - 2.0 ** (-1 / LL), "-", color=C[1], lw=2, label="exact μ_c = 1 − σ^(−1/L)")
    ax[0, 1].plot(LL, np.log(2.0) / LL, "--", color=INK, lw=1.2, label="Eigen's ln σ / L")
    ax[0, 1].set(xlabel="propositions per meme L", ylabel="corruption rate μ",
                 title="(b) Single peak σ = 2, ν = 0: fully true fraction", ylim=(0, 0.3))
    ax[0, 1].legend(loc="upper right", fontsize=8)
    fig.colorbar(im2, ax=ax[0, 1], label="fully true fraction")

    d = load("stage5_alpha_critical.csv")
    for k, N in enumerate(np.unique(d["N"])):
        m = d["N"] == N
        ax[1, 0].plot(d["alpha"][m], d["survival"][m], "o-", color=C[k], ms=3.5, label=f"N = {N}")
    m = d["N"] == np.unique(d["N"])[0]
    ac = (1 - 1 / 1.5 - 0.1) / 0.4
    ax[1, 0].axvline(ac, color=INK, lw=1.2, ls="--", label=f"analytic α_c = {ac:.3f}")
    ax[1, 0].set(xlabel="fraction of copy events through AI, α",
                 ylabel="P(truth survives 1000 generations)",
                 title="(c) Critical AI fraction (μ_H = 0.10, μ_A = 0.50, r = 1.5, ν = 0)")
    ax[1, 0].legend()

    d = load("stage5_fss_mu50.csv")
    ok = np.isfinite(d["shift"]) & (d["shift"] > 0)
    x, y = np.log(d["N"][ok]), np.log(d["shift"][ok])
    a, b = np.polyfit(x, y, 1)
    ax[1, 1].plot(d["N"][ok], d["shift"][ok], "o", color=C[0], ms=6, label="simulation")
    NN = np.logspace(np.log10(d["N"][ok].min()), np.log10(d["N"][ok].max()), 50)
    ax[1, 1].plot(NN, np.exp(b) * NN ** a, "-", color=C[1], label=f"fit ∝ N^({a:.2f})")
    ax[1, 1].plot(NN, d["shift"][ok][0] * (NN / NN[0]) ** -0.5, ":", color=INK2, label="slope −1/2 reference")
    ax[1, 1].set(xscale="log", yscale="log", xlabel="population size N",
                 ylabel="μ_c − μ₅₀(N)", title="(d) Finite-size shift of the error threshold")
    ax[1, 1].legend()
    save(fig, "fig5_stage5_phase_diagram.png")


if __name__ == "__main__":
    for f in (fig_stage1, fig_stage2, fig_stage3, fig_stage4, fig_stage5):
        try:
            f()
        except OSError as e:
            print(f"skipped {f.__name__}: {e}")
