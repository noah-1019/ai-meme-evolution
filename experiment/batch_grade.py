"""Grade texts written with `run_experiment.py --defer-grading`, through the Anthropic
Message Batches API (half price). The grader must be a Claude model; the texts being
graded can come from any provider. Writes the same grade rows as inline grading.

    python batch_grade.py --data-dir data_lure2 --gens 30 --grade-every 5 --budget 9.80

Grades gen 0 (each source text, as a grader check) plus every generation where
gen % grade_every == 0 or gen == gens. Already-graded texts are skipped, so it is
safe to rerun. Replies that are not usable JSON are resubmitted (up to 2 more rounds),
then recorded as NA, like inline grading.
"""
import argparse
import json
import os
import time

import run_experiment as rx

BATCH_DISCOUNT = 0.5
EST_COST = 0.0015  # per grading request at batch price; observed $0.0013


def build_jobs(data, stim_by_id, gens, every):
    texts = rx.load_jsonl(data / "exp1_texts.jsonl")
    done = {(r["chain_id"], r["gen"]) for r in rx.load_jsonl(data / rx.GRADES_FILE)}
    jobs = []
    for sid in sorted({r["stimulus"] for r in texts}):
        if (f"{sid}|source", 0) not in done:
            jobs.append((f"{sid}|source", 0, stim_by_id[sid], stim_by_id[sid]["text"]))
    for r in texts:
        g = r["gen"]
        if (g % every == 0 or g == gens) and (r["chain_id"], g) not in done:
            jobs.append((r["chain_id"], g, stim_by_id[r["stimulus"]], r["text"]))
    return jobs


def grader_user(stim, text):
    facts = [{"id": f["id"], "fact": f["claim"], "reference": f["truth"]} for f in stim["facts"]]
    return "FACTS:\n" + json.dumps(facts, indent=1) + "\n\nTEXT:\n" + text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--gens", type=int, required=True)
    ap.add_argument("--grade-every", type=int, required=True)
    ap.add_argument("--grader", default="claude-sonnet-5-5")
    ap.add_argument("--grader-effort", default="medium")
    ap.add_argument("--stimuli-file", default="stimuli.json", help="the stimulus file the run used")
    ap.add_argument("--budget", type=float, required=True,
                    help="total logged spend (<data-dir>/spend_log.jsonl) this run may not pass")
    args = ap.parse_args()

    data = rx.HERE / args.data_dir
    spend_log = data / "spend_log.jsonl"
    stim_by_id = {s["id"]: s for s in json.loads((rx.HERE / args.stimuli_file).read_text())["exp1"]}
    jobs = build_jobs(data, stim_by_id, args.gens, args.grade_every)
    spent = sum(r["cost"] for r in rx.load_jsonl(spend_log))
    est = len(jobs) * EST_COST
    print(f"{len(jobs)} texts to grade; estimated ${est:.2f}; logged so far ${spent:.2f}; budget ${args.budget:.2f}")
    if not jobs:
        return
    if spent + est > args.budget:
        raise SystemExit("Estimated cost would pass the budget; nothing submitted.")

    key_file = rx.HERE / ".api_key"
    if not os.environ.get("ANTHROPIC_API_KEY") and key_file.exists():
        os.environ["ANTHROPIC_API_KEY"] = key_file.read_text().strip()
    import anthropic
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    client = anthropic.Anthropic()
    pin, pout = rx.PRICES.get(args.grader, rx.UNKNOWN_PRICE)

    pending = dict(enumerate(jobs))  # custom_id must be short and alphanumeric, so use an index
    for rnd in range(3):
        if not pending:
            break
        batch = client.messages.batches.create(requests=[
            Request(custom_id=f"g{i}", params=MessageCreateParamsNonStreaming(
                model=args.grader, max_tokens=rx.MAX_TOKENS, system=rx.GRADER_SYSTEM,
                output_config={"effort": args.grader_effort},
                messages=[{"role": "user", "content": grader_user(stim, text)}]))
            for i, (_, _, stim, text) in pending.items()])
        print(f"round {rnd + 1}: submitted batch {batch.id} with {len(pending)} requests")
        while (batch := client.messages.batches.retrieve(batch.id)).processing_status != "ended":
            c = batch.request_counts
            print(f"  {time.strftime('%H:%M:%S')} processing={c.processing} succeeded={c.succeeded} errored={c.errored}",
                  flush=True)
            time.sleep(30)
        retry = {}
        for res in client.messages.batches.results(batch.id):
            i = int(res.custom_id[1:])
            chain_id, gen, stim, text = pending[i]
            g = None
            if res.result.type == "succeeded":
                msg = res.result.message
                u = msg.usage
                tin = u.input_tokens + (u.cache_creation_input_tokens or 0) + (u.cache_read_input_tokens or 0)
                cost = BATCH_DISCOUNT * (tin * pin + u.output_tokens * pout) / 1e6
                rx.append_jsonl(spend_log, {"model": args.grader, "input_tokens": tin,
                                            "output_tokens": u.output_tokens, "cost": cost, "batch": True})
                spent += cost
                reply = "".join(b.text for b in msg.content if b.type == "text")
                if msg.stop_reason == "end_turn":
                    g = rx.parse_json(reply)
                if not (g and all(g.get("facts", {}).get(f["id"]) in ("T", "F", "O") for f in stim["facts"])):
                    g = None
            if g is None:
                retry[i] = pending[i]
                continue
            rx.append_jsonl(data / rx.GRADES_FILE, {
                "chain_id": chain_id, "stimulus": stim["id"], "gen": gen, "states": g["facts"],
                "wrong_values": g.get("wrong_values") or {}, "flagged": g.get("flagged") or [],
                "added_claims": g.get("added_claims"), "grader": args.grader,
                "grader_version": rx.GRADER_VERSION, "batch": True})
        print(f"round {rnd + 1} done: {len(pending) - len(retry)} graded, {len(retry)} to retry; logged ${spent:.2f}")
        pending = retry
        if pending and spent + len(pending) * EST_COST > args.budget:
            print("Retries would pass the budget; stopping.")
            break
    for chain_id, gen, stim, _ in pending.values():
        print(f"  no usable grade for {chain_id} gen {gen}; recording as missing")
        rx.append_jsonl(data / rx.GRADES_FILE, {
            "chain_id": chain_id, "stimulus": stim["id"], "gen": gen,
            "states": {f["id"]: "NA" for f in stim["facts"]}, "wrong_values": {}, "flagged": [],
            "added_claims": None, "grader": args.grader, "grader_version": rx.GRADER_VERSION, "batch": True})
    print(f"finished; logged spend ${spent:.2f}. Now run: python analyze.py --data-dir {args.data_dir}")


if __name__ == "__main__":
    main()
