"""Lure vs neutral corruption rate (mu), pooled over every Exp 1 dataset.

    python analyze.py; python analyze.py --data-dir data_long; python analyze.py --data-dir data_lure2
    python compare_lure.py

Reads results*/transitions.csv (novel and lure texts only), counts T->F per
fact-generation at risk (span-weighted, as in analyze.py), and reports:
  - mu for neutral and lure facts, per dataset and pooled, with Wilson CIs
  - the rate ratio lure/neutral with an exact (conditional binomial) CI and a
    text-level bootstrap CI (resampling whole texts, so one odd text can't carry it)
  - the same split within lure texts only (lure facts vs the neutral facts beside them)
  - mu per text and per lure fact
Writes results_pooled/lure_vs_neutral.csv and results_pooled/lure_by_text.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from math import comb

HERE = Path(__file__).parent
SETS = {"main": "results", "long": "results_long", "lure2": "results_lure2"}
rng = np.random.default_rng(0)

# Errors judged by hand to be grader mistakes (the text agrees with the reference).
# All three say snow lies on the lower slopes and not the peak, which is the true value.
GRADER_MISTAKES = {
    ("lure2", "volcano|interference|claude-haiku-5-5|1", 15, "volcano.3"),
    ("lure2", "volcano|summarize|claude-haiku-5-5|0", 5, "volcano.3"),
    ("lure2", "volcano|summarize|claude-haiku-5-5|1", 10, "volcano.3"),
}


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, c - h), c + h)


def _binom_sf(k, n, p):
    """P(X >= k), X ~ Binomial(n, p)."""
    return sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


def _bisect(f, target, increasing):
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if (f(mid) < target) == increasing:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def ratio_ci(k1, n1, k0, n0, a=0.05):
    """Exact CI for the ratio of two Poisson rates (k1/n1)/(k0/n0): Clopper-Pearson on
    k1 out of k1+k0, then converted to a rate ratio."""
    k1, k0 = int(k1), int(k0)
    k = k1 + k0
    lo = _bisect(lambda p: _binom_sf(k1, k, p), a / 2, True) if k1 > 0 else 0.0
    hi = _bisect(lambda p: 1 - _binom_sf(k1 + 1, k, p), a / 2, False) if k0 > 0 else 1.0
    to_ratio = lambda p: np.inf if p >= 1 else p / (1 - p) * n0 / n1
    return (to_ratio(lo), to_ratio(hi))


def load():
    parts = []
    for name, d in SETS.items():
        f = HERE / d / "transitions.csv"
        if not f.exists():
            print(f"missing {f}; run analyze.py for that data dir")
            continue
        t = pd.read_csv(f)
        t = t[t["kind"].isin(["novel", "lure"]) & (t["from"] == "T")].copy()
        t["dataset"] = name
        parts.append(t)
    t = pd.concat(parts)
    t["k"] = (t["to"] == "F").astype(int)
    bad = t.apply(lambda r: (r["dataset"], r["chain_id"], r["gen"], r["fact"]) in GRADER_MISTAKES, axis=1)
    assert bad.sum() == len(GRADER_MISTAKES), "hand-review list no longer matches the data"
    t.loc[bad, "k"] = 0  # the fact stayed true; keep it at risk
    print(f"excluded {bad.sum()} errors judged by hand to be grader mistakes")
    t["n"] = t["span"]
    return t


def row(label, d):
    k, n = int(d["k"].sum()), float(d["n"].sum())
    lo, hi = wilson(k, n)
    return dict(group=label, k=k, n=int(n), mu=k / n if n else np.nan, wilson_lo=lo, wilson_hi=hi)


def boot_ratio(t, n_boot=4000):
    """Resample texts within kind (novel, lure) with replacement; ratio of pooled rates."""
    per = t.groupby(["stimulus", "kind", "class"])[["k", "n"]].sum().unstack("class", fill_value=0)
    per.columns = [f"{a}_{b}" for a, b in per.columns]
    per = per.reset_index()
    groups = [per[per["kind"] == kd] for kd in ("novel", "lure")]
    out = []
    for _ in range(n_boot):
        s = pd.concat([g.iloc[rng.integers(0, len(g), len(g))] for g in groups])
        kl, nl = s["k_lure"].sum(), s["n_lure"].sum()
        kn, nn = s["k_neutral"].sum(), s["n_neutral"].sum()
        out.append(np.inf if kn == 0 else (kl / nl) / (kn / nn))
    return tuple(np.percentile(np.array(out), [2.5, 97.5], method="nearest"))


def main():
    t = load()
    rows = []
    for name in list(SETS) + ["ALL"]:
        d = t if name == "ALL" else t[t["dataset"] == name]
        if d.empty:
            continue
        for cls in ("neutral", "lure"):
            rows.append({"dataset": name, **row(cls, d[d["class"] == cls])})
        # within lure texts only: the neutral facts sitting beside the lure facts
        rows.append({"dataset": name, **row("neutral (in lure texts)", d[(d["class"] == "neutral") & (d["kind"] == "lure")])})
        rows.append({"dataset": name, **row("neutral (in novel texts)", d[(d["class"] == "neutral") & (d["kind"] == "novel")])})
    res = pd.DataFrame(rows)
    out = HERE / "results_pooled"
    out.mkdir(exist_ok=True)
    res.to_csv(out / "lure_vs_neutral.csv", index=False)
    pd.set_option("display.width", 160)
    print(res.to_string(index=False, float_format=lambda x: f"{x:.5f}"))

    print("\nRate ratio mu(lure) / mu(neutral):")
    for name in list(SETS) + ["ALL"]:
        d = t if name == "ALL" else t[t["dataset"] == name]
        if d.empty:
            continue
        L, N = d[d["class"] == "lure"], d[d["class"] == "neutral"]
        NL = N[N["kind"] == "lure"]
        k1, n1, k0, n0 = L["k"].sum(), L["n"].sum(), N["k"].sum(), N["n"].sum()
        r = (k1 / n1) / (k0 / n0) if k0 else np.inf
        lo, hi = ratio_ci(k1, n1, k0, n0)
        line = f"  {name:6s} all neutral: {r:5.1f}  exact 95% CI [{lo:.1f}, {hi:.1f}]"
        k2, n2 = NL["k"].sum(), NL["n"].sum()
        r2 = (k1 / n1) / (k2 / n2) if k2 else np.inf
        lo2, hi2 = ratio_ci(k1, n1, k2, n2)
        line += f"   | same-text neutral: {r2:5.1f}  [{lo2:.1f}, {hi2:.1f}]"
        print(line)
    lo, hi = boot_ratio(t)
    print(f"  ALL    text-level bootstrap 95% CI (all neutral): [{lo:.1f}, {hi:.1f}]")
    t2 = t[t["stimulus"] != "owl"]
    L, N = t2[t2["class"] == "lure"], t2[t2["class"] == "neutral"]
    r = (L["k"].sum() / L["n"].sum()) / (N["k"].sum() / N["n"].sum())
    lo, hi = ratio_ci(L["k"].sum(), L["n"].sum(), N["k"].sum(), N["n"].sum())
    blo, bhi = boot_ratio(t2)
    print(f"  without the owl text: {r:.1f}  exact [{lo:.1f}, {hi:.1f}]  text bootstrap [{blo:.1f}, {bhi:.1f}]")

    by_text = (t.groupby(["dataset", "stimulus", "kind", "class"])[["k", "n"]].sum().reset_index())
    by_text["mu"] = by_text["k"] / by_text["n"]
    by_text.to_csv(out / "lure_by_text.csv", index=False)
    lt = t.groupby(["stimulus", "kind", "class"])[["k", "n"]].sum().unstack("class", fill_value=0)
    lt.columns = [f"{a}_{b}" for a, b in lt.columns]
    print("\nPer text (all datasets): new errors k / fact-generations n")
    print(lt.astype(int).to_string())
    lf = t[t["class"] == "lure"].groupby("fact")[["k", "n"]].sum()
    print("\nLure facts with any new error:")
    print(lf[lf["k"] > 0].astype(int).to_string())
    n_texts_err = (lt["k_lure"] > 0).sum()
    print(f"\nLure texts with at least one lure-fact error: {n_texts_err} of {(lt.index.get_level_values('kind') == 'lure').sum()}")


if __name__ == "__main__":
    main()
