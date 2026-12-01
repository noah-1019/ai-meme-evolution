"""Turn the raw JSONL from run_experiment.py into rates, r, and figures.

    python analyze.py            # reads data/, writes results/
    python analyze.py --dry-run  # reads data_dryrun/, writes results_dryrun/

Facts are put in four classes, because each answers a different question:
    neutral     made-up facts with nothing pulling them anywhere   -> baseline mu
    lure        made-up facts that go against a model's prior      -> mu under prior pull
    known_true  well-known facts stated correctly                  -> mu on things the model knows
    planted     well-known facts stated wrongly in the source      -> nu (correction)
"""

import argparse, json, re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
STATES = ["T", "F", "O"]
CLASSES = ["neutral", "lure", "known_true", "planted"]
NAMED = {"mu (T->F)": ("T", "F"), "omega (T->O)": ("T", "O"), "nu (F->T)": ("F", "T"),
         "F->O": ("F", "O"), "iota (O->T)": ("O", "T"), "O->F": ("O", "F")}
rng = np.random.default_rng(0)


def load_jsonl(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def wilson(k, n, z=1.96):
    """95% binomial interval; unlike the bootstrap it gives a real upper bound when k = 0."""
    if n == 0:
        return np.nan, np.nan
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def rate_stats(d, frm, to, n_boot=2000, per_gen=False):
    """k/n for frm->to, with a chain-level bootstrap CI (facts in one chain are not independent).

    per_gen=True: n counts fact-GENERATIONS at risk (each step weighted by its span), so a
    chain graded every 5th generation still gives a per-generation rate. Valid for small
    rates (mu, omega), where two events inside one span are very unlikely.
    """
    at_risk = (d["from"] == frm) * (d["span"] if per_gen else 1)
    c = (d.assign(k=(d["from"] == frm) & (d["to"] == to), n=at_risk)
         .groupby("chain_id")[["k", "n"]].sum().values)
    k, n = int(c[:, 0].sum()), int(c[:, 1].sum())
    if n == 0:
        return dict(k=0, n=0, est=np.nan, boot=(np.nan, np.nan), wilson=(np.nan, np.nan))
    idx = rng.integers(0, len(c), (n_boot, len(c)))
    K, N = c[idx, 0].sum(1), c[idx, 1].sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        draws = K / N
    return dict(k=k, n=n, est=k / n, boot=tuple(np.nanpercentile(draws, [2.5, 97.5])), wilson=wilson(k, n))


def boot_mean(df, col, by, n=1000):
    groups = [g[col].values for _, g in df.groupby(by)]
    draws = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]).mean()
             for _ in range(n)]
    return df[col].mean(), *np.nanpercentile(draws, [2.5, 97.5])


def norm(s):
    s = re.sub(r"(?<=\d),(?=\d)", "", str(s).lower())  # 18,000 -> 18000
    return re.sub(r"[^a-z0-9.]+", " ", s).strip()


def same_value(said, ref):
    """Rough match of a wrong value to a candidate (lure, decoy, planted)."""
    if not ref or not said:
        return False
    a, b = norm(said), norm(ref)
    na, nb = re.findall(r"\d+(?:\.\d+)?", a), re.findall(r"\d+(?:\.\d+)?", b)
    if nb:
        return bool(na) and na[0] == nb[0]
    return b in a or a in b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--data-dir", default="data", help="e.g. data_long; results go to results_long/")
    ap.add_argument("--grades", default="v2", help="grader version to analyze (v1 = first grading of the full run)")
    ap.add_argument("--stimuli-file", default="stimuli.json", help="the stimulus file the run used")
    args = ap.parse_args()
    data = HERE / ("data_dryrun" if args.dry_run else args.data_dir)
    # data -> results, data_gpt -> results_gpt, anything else -> results_<name>
    name = args.data_dir.rstrip("/")
    out_name = name.replace("data", "results", 1) if name.startswith("data") else f"results_{name}"
    out = HERE / ("results_dryrun" if args.dry_run else out_name)
    out.mkdir(exist_ok=True)
    stim = json.loads((HERE / args.stimuli_file).read_text())

    facts = {f["id"]: f for s in stim["exp1"] for f in s["facts"]}
    fclass = {fid: "planted" if "planted" in f else "lure" if "lure" in f else
              "known_true" if fid.split(".")[0] in {s["id"] for s in stim["exp1"] if s["kind"] == "familiar"}
              else "neutral" for fid, f in facts.items()}
    start = {fid: ("F" if c == "planted" else "T") for fid, c in fclass.items()}

    # ------------------------------------------------ load, keep the last copy of any repeated row
    texts = pd.DataFrame(load_jsonl(data / "exp1_texts.jsonl"))
    if texts.empty:
        raise SystemExit(f"No Exp 1 data in {data}/")
    texts = texts.drop_duplicates(["chain_id", "gen"], keep="last")
    meta = texts.drop_duplicates("chain_id").set_index("chain_id")[["stimulus", "kind", "instruction", "model"]]
    grades_file = data / f"exp1_grades_{args.grades}.jsonl"
    grades = load_jsonl(grades_file)
    if not grades:
        raise SystemExit(f"No grades in {grades_file}; run run_experiment.py --exp 1 to grade the texts")
    print(f"Using grades from {grades_file.name}")
    seen, rows, src_rows = {}, [], []
    for g in grades:
        seen[(g["chain_id"], g["gen"])] = g
    for g in seen.values():
        for fid, st in g["states"].items():
            r = {"chain_id": g["chain_id"], "gen": g["gen"], "fact": fid, "state": st,
                 "wrong_value": (g.get("wrong_values") or {}).get(fid),
                 "flagged": fid in (g.get("flagged") or [])}
            (src_rows if g["gen"] == 0 else rows).append(r)

    # ------------------------------------------------ data health: say plainly if the run is incomplete
    last_gen = texts.groupby("chain_id")["gen"].max()
    every = texts["grade_every"].fillna(1).astype(int) if "grade_every" in texts else pd.Series(1, index=texts.index)
    due = texts[texts.gen % every == 0]
    ungraded = len(set(zip(due.chain_id, due.gen)) - set(seen))
    if (every > 1).any():
        print(f"Graded every {sorted(every.unique())} generation(s); only those generations count as ungraded")
    short = texts[texts["text"].str.len() < 60]
    print(f"Chains: {len(last_gen)}; last generation reached: {last_gen.value_counts().sort_index().to_dict()}")
    print(f"Texts without a grade: {ungraded}; texts under 60 characters: {len(short)}")
    if "stop_reason" in texts:
        print(f"stop_reason counts: {texts['stop_reason'].value_counts(dropna=False).to_dict()}; "
              f"texts that needed retries: {(texts['attempts'] > 1).sum()}")
    if len(set(last_gen)) > 1 or ungraded:
        print("  WARNING: run looks incomplete. Rerun the same run_experiment.py command to finish it.")

    src = pd.DataFrame(src_rows)
    if len(src):
        src["expected"] = src["fact"].map(start)
        bad = src[src.state != src.expected]
        print(f"Grader check on source texts: {np.mean(src.state == src.expected):.0%} of facts graded as constructed"
              + (f"; mismatches: {dict(zip(bad.fact, bad.state))}" if len(bad) else ""))

    # ------------------------------------------------ states and transitions
    states = pd.DataFrame(rows)
    gen0 = [{"chain_id": c, "gen": 0, "fact": f["id"], "state": start[f["id"]], "flagged": False}
            for c in meta.index for s in stim["exp1"] if s["id"] == meta.loc[c, "stimulus"] for f in s["facts"]]
    states = pd.concat([states, pd.DataFrame(gen0)]).join(meta, on="chain_id")
    states["class"] = states["fact"].map(fclass)
    states = states.sort_values(["chain_id", "fact", "gen"])
    states["prev"] = states.groupby(["chain_id", "fact"])["state"].shift()
    states["span"] = states["gen"] - states.groupby(["chain_id", "fact"])["gen"].shift()  # generations since last grade
    tr = states.dropna(subset=["prev"]).rename(columns={"prev": "from", "state": "to"})
    tr = tr[tr["from"].isin(STATES) & tr["to"].isin(STATES)]
    tr["flagged"] = tr["flagged"].fillna(False).astype(bool)  # the text corrected this fact out loud
    tr.to_csv(out / "transitions.csv", index=False)

    # how often does the model fact-check instead of just retelling?
    texts_flag = states[states.gen > 0].groupby(["chain_id", "gen", "kind", "instruction"])["flagged"].any().reset_index()
    if texts_flag["flagged"].any():
        print("\nShare of texts that correct the source out loud (grader 'flagged'), by kind x instruction:")
        print(texts_flag.groupby(["kind", "instruction"])["flagged"].mean().unstack().round(2).to_string())

    # ------------------------------------------------ rates per model x instruction x fact class
    res = []
    for keys, d in tr.groupby(["model", "instruction", "class"]):
        row = dict(zip(["model", "instruction", "class"], keys), n_transitions=len(d), n_chains=d.chain_id.nunique())
        for name, (a, b) in NAMED.items():
            s = rate_stats(d, a, b)
            row[name] = s["est"]
            row[name + " k/n"] = f"{s['k']}/{s['n']}"
            row[name + " boot95"] = f"[{s['boot'][0]:.4f}, {s['boot'][1]:.4f}]"
            row[name + " wilson95"] = f"[{s['wilson'][0]:.4f}, {s['wilson'][1]:.4f}]"
        res.append(row)
    rates = pd.DataFrame(res)
    rates.to_csv(out / "rates.csv", index=False)

    # headline: one mu and one nu per model x instruction (mu pooled over every fact that starts true)
    head = []
    spanned = tr["span"].max() > 1
    pooled = tr.assign(instruction="ALL (pooled)")
    for (model, instr), d in pd.concat([tr, pooled]).groupby(["model", "instruction"]):
        for label, sub, (a, b) in [("mu, all true facts", d[d["class"] != "planted"], ("T", "F")),
                                   ("mu, neutral", d[d["class"] == "neutral"], ("T", "F")),
                                   ("mu, lure", d[d["class"] == "lure"], ("T", "F")),
                                   ("omega, all true facts", d[d["class"] != "planted"], ("T", "O")),
                                   ("nu, planted errors", d[d["class"] == "planted"], ("F", "T")),
                                   ("nu, planted, silently", "silent", ("F", "T")),
                                   ("nu, planted, out loud", "loud", ("F", "T*")),
                                   ("nu, any F (incl. new errors)", d, ("F", "T"))]:
            if isinstance(sub, str):  # split corrections by whether the text flagged the error
                sub = d[d["class"] == "planted"].copy()
                sub["to"] = np.where(sub["flagged"] & (sub["to"] == "T"), "T*", sub["to"])
                if label.endswith("silently"):
                    a, b = "F", "T"
            s = rate_stats(sub, a, b, per_gen=label.startswith(("mu", "omega")))
            head.append({"model": model, "instruction": instr, "rate": label, "estimate": s["est"],
                         "k/n": f"{s['k']}/{s['n']}", "95% CI (chain bootstrap)": f"[{s['boot'][0]:.4f}, {s['boot'][1]:.4f}]",
                         "95% CI (Wilson)": f"[{s['wilson'][0]:.4f}, {s['wilson'][1]:.4f}]"})
    head = pd.DataFrame(head)
    head.to_csv(out / "headline_rates.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        print("\nExp 1 headline per-generation rates (per fact). When k = 0, read the Wilson upper bound:")
        if spanned:
            print("(Graded every few generations: mu and omega are k / fact-generations at risk;"
                  " nu rows are per graded interval, not per generation.)")
        print(head.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # ------------------------------------------------ where do new errors come from?
    new_err = tr[(tr["to"] == "F") & (tr["from"] != "F")].copy()
    if len(new_err):
        def source(r):
            f, said = facts[r.fact], r.wrong_value
            if not said:
                return "unknown (no value quoted)"
            for k in ("planted", "lure", "decoy"):
                if same_value(said, f.get(k)):
                    return {"decoy": "decoy item" if r.instruction == "interference" else "matches decoy (decoy not shown)",
                            "lure": "toward the prior (lure)", "planted": "back to planted error"}[k]
            return "other"
        new_err["source"] = new_err.apply(source, axis=1)
        new_err[["chain_id", "gen", "fact", "class", "instruction", "model", "from", "wrong_value", "source"]] \
            .to_csv(out / "new_errors.csv", index=False)
        tab = new_err.groupby(["model", "instruction", "class", "source"]).size().unstack(fill_value=0)
        tab.to_csv(out / "error_sources.csv")
        print("\nNew errors (T->F or O->F), by where the wrong value came from (rough string match):")
        print(tab.to_string())

    # which planted errors get fixed (first generation only: did the model correct the source?)
    first = tr[(tr["class"] == "planted") & (tr["gen"] == 1)]
    if len(first):
        nu_fact = first.assign(fixed=first["to"] == "T", kept=first["to"] == "F", dropped=first["to"] == "O") \
            .groupby(["fact", "instruction"])[["fixed", "kept", "dropped"]].mean().unstack()
        nu_fact.to_csv(out / "planted_fate_gen1.csv")

    # ------------------------------------------------ figure: fraction true vs generation
    models = sorted(states["model"].unique())
    classes = [c for c in CLASSES if c in set(states["class"])]
    fig, axes = plt.subplots(len(models), len(classes), figsize=(4.4 * len(classes), 3.6 * len(models)),
                             sharey=True, squeeze=False)
    for r_i, model in enumerate(models):
        for c_i, cls in enumerate(classes):
            ax = axes[r_i][c_i]
            sm = states[(states.model == model) & (states["class"] == cls)]
            for i, (instr, d) in enumerate(sm.groupby("instruction")):
                c = f"C{i}"
                frac = d.groupby("gen")["state"].apply(lambda s: (s == "T").mean())
                ax.plot(frac.index, frac.values, "o", color=c, ms=4, label=instr)
                # prediction of a 3-state Markov chain with the measured transition matrix
                t = tr[(tr.model == model) & (tr["class"] == cls) & (tr.instruction == instr)]
                M = pd.crosstab(t["from"], t["to"]).reindex(index=STATES, columns=STATES, fill_value=0).values.astype(float)
                M = np.divide(M, M.sum(1, keepdims=True), out=np.eye(3), where=M.sum(1, keepdims=True) > 0)
                p = d[d.gen == 0]["state"].value_counts(normalize=True).reindex(STATES, fill_value=0).values
                step = int(t["span"].median()) if len(t) else 1  # M is the transition matrix per graded step
                pred = [p[0]]
                for _ in range(int(frac.index.max()) // step):
                    p = p @ M
                    pred.append(p[0])
                ax.plot([i * step for i in range(len(pred))], pred, "-", color=c, alpha=0.7)
            ax.set_title(f"{cls} facts" + (f"  ({model})" if len(models) > 1 else ""), fontsize=10)
            ax.set_xlabel("generation")
            ax.set_ylim(-0.02, 1.02)
            ax.grid(alpha=0.3)
        axes[r_i][0].set_ylabel("fraction stated correctly")
    axes[0][0].legend(title="instruction", fontsize=8)
    fig.suptitle("Points: measured. Lines: Markov chain with the measured rates.", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig_truth_decay.png", dpi=150)

    # ------------------------------------------------ Exp 2: selection advantage r
    p2 = data / "exp2_choices.jsonl"
    r_rows = []
    if p2.exists():
        ch = pd.DataFrame(load_jsonl(p2)).dropna(subset=["chose_true"])
        for col, default in (("style", "plain-plain"), ("set", "known")):  # rows from before these existed
            ch[col] = ch[col].fillna(default) if col in ch else default
        ch["chose_true"] = ch["chose_true"].astype(float)
        ch["picked_1"] = (ch["chose_true"] == ch["true_first"].astype(float)).astype(float)
        to_r = lambda q: q / (1 - q) if q < 1 else np.inf
        for keys, d in ch.groupby(["model", "set", "style", "framing"]):
            k, n = int(d["chose_true"].sum()), len(d)
            pt, plo, phi = boot_mean(d, "chose_true", by="pair")
            wlo, whi = wilson(k, n)
            r_rows.append({**dict(zip(["model", "set", "style", "framing"], keys)), "k/n": f"{k}/{n}",
                           "pairs": d["pair"].nunique(), "P(choose true)": pt, "r = P/(1-P)": to_r(pt),
                           "r 95% (pair bootstrap)": f"[{to_r(plo):.1f}, {to_r(phi):.1f}]",
                           "r 95% (Wilson)": f"[{to_r(wlo):.1f}, {to_r(whi):.1f}]",
                           "r lower bound": to_r(min(plo, wlo)), "P(pick option 1)": d["picked_1"].mean()})
        res2 = pd.DataFrame(r_rows)
        res2.to_csv(out / "exp2_r.csv", index=False)
        with pd.option_context("display.width", 220):
            print("\nExp 2 selection (style = <true post>-<false post>; catchy = viral wrapper)."
                  " When P = 1, r is infinite: read the lower bounds.")
            print(res2.drop(columns=["r lower bound"]).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        per_pair = ch.groupby(["set", "pair", "style"])["chose_true"].mean().unstack()
        per_pair.to_csv(out / "exp2_per_pair.csv")
        losers = per_pair[per_pair.min(axis=1) < 1]
        if len(losers):
            print("\nPairs where the false post ever won (P(choose true) by style):")
            print(losers.round(2).to_string())

    # ------------------------------------------------ threshold check
    mu_all = head[(head.instruction == "ALL (pooled)") & (head.rate == "mu, all true facts")]
    if r_rows and len(mu_all):
        mu = mu_all.iloc[0]["estimate"]
        share = res2[res2.framing == "share"]
        worst = share.loc[share["r lower bound"].idxmin()]
        r_lo = worst["r lower bound"]
        print(f"\nError threshold, pooled mu = {mu:.5f}. Hardest share condition: {worst['set']} / {worst['style']}, "
              f"r = {worst['r = P/(1-P)']:.2f}, 95% lower bound {r_lo:.2f}")
        print(f"  r_lo(1-mu) = {r_lo*(1-mu):.3f} -> truth {'can' if r_lo*(1-mu) > 1 else 'may not'} persist "
              f"without correction even at the lower bound; mu_c = 1 - 1/r_lo = {1 - 1/r_lo:.3f}")
    print(f"\nWrote tables and figures to {out}/")


if __name__ == "__main__":
    main()
