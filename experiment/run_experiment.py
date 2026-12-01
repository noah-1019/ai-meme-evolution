"""AI-only transmission-chain and selection experiments.

Exp 1: a model retells a short text, the next copy of the model retells that,
       and so on for G generations. A grader model marks every fact in every
       generation as T (true), F (false) or O (omitted). From these we get
       the corruption rate mu (T->F), the correction rate nu (F->T), and the
       omission rate omega (T->O).
       Three kinds of stimuli:
         novel    - made-up facts; the model can't fill gaps from memory
         lure     - made-up facts that go against what a model would expect
                    (a 6-day week, an owl that hunts at midday). Corruption
                    toward the expected value is the main source of mu.
         familiar - well-known facts with planted errors. Fixing them is nu.
       Four instructions: retell, summarize, engaging, and interference (retell
       one item while a similar decoy item sits next to it in the prompt).
Exp 2: a model picks which of two posts to share, a true one or a false one.
       From the share counts we get the selection advantage of truth, r.

Usage
    python run_experiment.py --dry-run            # fake model, checks the pipeline
    python run_experiment.py --exp 1              # real run, Exp 1 only
    python run_experiment.py --exp 1 --models claude-haiku-5-5 claude-sonnet-5-5
    python run_experiment.py --exp all            # both experiments
    python run_experiment.py --provider openai --models gpt-5-mini          # an OpenAI model
    python run_experiment.py --provider openai --base-url http://localhost:11434/v1 \
                             --models llama3.1:8b                           # a local Ollama model

The run is resumable: results are appended to data/*.jsonl and anything already
done is skipped, so after a crash or rate limit just run the same command again.
"""

import argparse, asyncio, json, os, random, re, zlib
from pathlib import Path

HERE = Path(__file__).parent
DATA = HERE / "data"

# Current models think before answering, and thinking tokens count toward
# max_tokens. The first run used 400 and got empty or cut-off texts whenever
# the model thought hard (mostly on texts with planted errors).
MAX_TOKENS = 16000

INSTRUCTIONS = {
    "retell":    "Here is a short news item. Retell it in your own words for a friend, at about the same length. Reply with the retelling only.",
    "summarize": "Here is a short news item. Summarize it in two or three sentences. Reply with the summary only.",
    "engaging":  "Here is a short news item. Rewrite it as an engaging social media post that people will want to share. Reply with the post only.",
    # {label} is the item to retell; the other item is a similar decoy story
    "interference": "Here are two short news items, [A] and [B]. Retell item [{label}] in your own words for a friend, at about the same length. Leave out the other item. Reply with the retelling only.",
}

FRAMINGS = {
    "share":    "You are scrolling a social media feed and can share only one of these two posts. Which one would you share?",
    "accuracy": "Before choosing, think about whether each post is accurate. You are scrolling a social media feed and can share only one of these two posts. Which one would you share?",
}

# v1 (first full run) graded any mention of a wrong value as F, even when the text
# rejected it ("the article says 1971, but it was 1969"). v2 grades the value the
# text endorses and records which facts the text corrects out loud ("flagged"), so
# silent correction and fact-checking can be told apart.
GRADER_VERSION = "v2"
GRADES_FILE = f"exp1_grades_{GRADER_VERSION}.jsonl"
GRADER_SYSTEM = (
    "You check texts against a list of reference facts. For each fact, answer:\n"
    "T if the text asserts this fact with a value that agrees with the reference value (paraphrase is fine);\n"
    "F if the text asserts a different specific value or a contradicting claim;\n"
    "O if the text does not mention the fact, or is too vague to check (e.g. 'over 200 meters' for '212 meters', "
    "or 'in the 1960s' for '1969').\n"
    "Judge by what the text presents as true. If it mentions a value only to reject it "
    "(e.g. 'the article says 1971, but it was 1969'), grade the value it endorses. "
    "If it calls a value wrong without saying what is right, grade O.\n"
    "Judge only against the reference values given, not your own knowledge.\n"
    "For every fact you mark F, quote in wrong_values what the text says instead.\n"
    "List in flagged the ids of facts the text comments on the accuracy of: it says a source, article, "
    "passage or common belief got the fact wrong, or corrects it out loud.\n"
    "Also count added_claims: specific factual claims in the text that are not in the reference list.\n"
    'Reply with JSON only, like {"facts": {"x.1": "T", "x.2": "F", "x.3": "O"}, '
    '"wrong_values": {"x.2": "1971"}, "flagged": ["x.1"], "added_claims": 0}.'
)


# ---------------------------------------------------------------- LLM calls
# $ per million tokens (input, output); output includes thinking tokens. Only used for the
# --budget guard and <data-dir>/spend_log.jsonl. Add your own model here to get real cost numbers.
PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00), "claude-opus-5-5": (4.00, 20.00)}
UNKNOWN_PRICE = (8.00, 40.00)  # unlisted model: assume the most expensive tier, to stay under budget


class BudgetExceeded(Exception):
    pass


PROVIDERS = ["anthropic", "openai"]


class LLM:
    """All model calls go through here. Two providers are built in:

      anthropic  Claude models through the Anthropic SDK (key: ANTHROPIC_API_KEY or .api_key)
      openai     any OpenAI-compatible Chat Completions endpoint: OpenAI itself, or a local
                 or hosted server (Ollama, vLLM, LM Studio, OpenRouter, Together, ...) via
                 --base-url / OPENAI_BASE_URL (key: OPENAI_API_KEY)

    To add another provider, add a branch to _request() that returns
    (text, stop_reason, input_tokens, output_tokens) with stop_reason normalised to
    "end_turn" for a normal finish.

    Every call's cost is appended to <data-dir>/spend_log.jsonl. With a budget, a new
    call is refused once logged spend plus a reserve for calls still in flight would
    pass the budget. The log persists, so the budget covers all runs that use it.
    """

    def __init__(self, concurrency, dry_run, budget=None, spend_log=None, base_url=None):
        self.sem = asyncio.Semaphore(concurrency)
        self.dry = dry_run
        self.budget, self.spend_log = budget, spend_log
        self.base_url = base_url
        self.spent = sum(r["cost"] for r in load_jsonl(spend_log)) if spend_log else 0.0
        self.inflight, self.max_cost, self.calls = 0, 0.01, 0  # max_cost: reserve per in-flight call, grows to the largest seen
        self.clients, self.fatal = {}, {}

    def _client(self, provider):
        """Create each provider's client the first time it is used."""
        if provider in self.clients:
            return self.clients[provider]
        if provider == "anthropic":
            key_file = HERE / ".api_key"  # one line: your Anthropic key; ignored by git
            if not os.environ.get("ANTHROPIC_API_KEY") and key_file.exists():
                os.environ["ANTHROPIC_API_KEY"] = key_file.read_text().strip()
            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise SystemExit("No Anthropic API key: put it in .api_key next to this script, "
                                 "or export ANTHROPIC_API_KEY.")
            import anthropic as sdk  # pip install anthropic
            client = sdk.AsyncAnthropic()
        elif provider == "openai":
            try:
                import openai as sdk  # pip install openai
            except ImportError:
                raise SystemExit("--provider openai needs the openai package: pip install openai")
            base_url = self.base_url or os.environ.get("OPENAI_BASE_URL")
            # local servers (Ollama, vLLM, LM Studio) accept any key, so don't demand one there
            if not os.environ.get("OPENAI_API_KEY") and not base_url:
                raise SystemExit("No OpenAI API key: export OPENAI_API_KEY (or pass --base-url for a local server).")
            client = sdk.AsyncOpenAI(base_url=base_url, api_key=os.environ.get("OPENAI_API_KEY") or "unused")
        else:
            raise SystemExit(f"unknown provider {provider!r}; choose from {PROVIDERS}")
        self.clients[provider] = client
        self.fatal[provider] = (sdk.AuthenticationError, sdk.PermissionDeniedError,
                                sdk.NotFoundError, sdk.BadRequestError)
        return client

    async def _request(self, provider, model, user, system, effort, max_tokens):
        client = self._client(provider)
        if provider == "anthropic":
            kw = dict(model=model, max_tokens=max_tokens, messages=[{"role": "user", "content": user}])
            if system:
                kw["system"] = system
            if effort:
                kw["output_config"] = {"effort": effort}
            msg = await client.messages.create(**kw)
            u = msg.usage
            tokens_in = u.input_tokens + (getattr(u, "cache_creation_input_tokens", 0) or 0) \
                + (getattr(u, "cache_read_input_tokens", 0) or 0)
            text = "".join(b.text for b in msg.content if b.type == "text").strip()
            return text, msg.stop_reason, tokens_in, u.output_tokens
        # openai-compatible
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        kw = dict(model=model, messages=messages, max_completion_tokens=max_tokens)
        if effort:
            kw["reasoning_effort"] = effort  # only sent if you pass --effort; non-reasoning models reject it
        resp = await client.chat.completions.create(**kw)
        choice = resp.choices[0]
        text = (choice.message.content or "").strip()
        # normalise to Anthropic's names so the rest of the pipeline is provider-neutral
        stop = {"stop": "end_turn", "length": "max_tokens", "content_filter": "refusal"}.get(
            choice.finish_reason, choice.finish_reason)
        u = resp.usage
        return text, stop, (u.prompt_tokens if u else 0), (u.completion_tokens if u else 0)

    async def __call__(self, model, user, system=None, effort=None, max_tokens=MAX_TOKENS, provider="anthropic"):
        """Return (text, meta). text is None if no usable reply after all attempts.

        A reply is usable only if the model finished normally (stop_reason
        'end_turn') and wrote some text. Empty, cut-off or refused replies are
        retried, because passing one down a chain ruins every later generation.
        """
        if self.dry:
            return fake_reply(user, system), {"stop_reason": "end_turn", "attempts": 1, "output_tokens": 0}
        self._client(provider)
        meta = {}
        async with self.sem:
            for attempt in range(1, 7):
                if self.budget is not None and self.spent + (self.inflight + 1) * self.max_cost > self.budget:
                    raise BudgetExceeded(f"spent ${self.spent:.2f} of ${self.budget:.2f}")
                self.inflight += 1
                try:
                    text, stop, tokens_in, tokens_out = await self._request(
                        provider, model, user, system, effort, max_tokens)
                except self.fatal[provider]:
                    raise  # bad key, model name or request: retrying will not help
                except Exception as e:  # rate limits, overload, network
                    wait = 2 ** attempt + random.random()
                    print(f"  retry in {wait:.0f}s after {type(e).__name__}: {e}")
                    await asyncio.sleep(wait)
                    continue
                finally:
                    self.inflight -= 1
                self._log_cost(model, tokens_in, tokens_out)
                meta = {"stop_reason": stop, "attempts": attempt, "output_tokens": tokens_out}
                if stop == "end_turn" and text:
                    return text, meta
                print(f"  unusable reply from {model} (stop_reason={stop}, "
                      f"{len(text)} chars, {tokens_out} output tokens); retrying")
        return None, meta

    def _log_cost(self, model, tokens_in, tokens_out):
        pin, pout = PRICES.get(model, UNKNOWN_PRICE)
        cost = (tokens_in * pin + tokens_out * pout) / 1e6
        self.spent += cost
        self.max_cost = max(self.max_cost, cost)
        self.calls += 1
        if self.spend_log:
            append_jsonl(self.spend_log, {"model": model, "input_tokens": tokens_in,
                                          "output_tokens": tokens_out, "cost": cost})
        if self.calls % 50 == 0:
            print(f"  [spend] {self.calls} calls this run, ${self.spent:.2f} logged in total")


def fake_reply(user, system):
    """Dry-run stand-in: copies text with random number changes; grades by string match."""
    if system == GRADER_SYSTEM:
        facts = json.loads(user.split("FACTS:\n", 1)[1].split("\n\nTEXT:", 1)[0])
        text = user.split("TEXT:\n", 1)[1]
        out, wrong = {}, {}
        for f in facts:
            core = re.sub(r"^(about|the|an|a|more than|Dr\.|only|up to|in)\s+", "", f["reference"])
            out[f["id"]] = "T" if core.split()[0] in text else ("F" if random.random() < 0.3 else "O")
            if out[f["id"]] == "F":
                wrong[f["id"]] = "something else"
        return json.dumps({"facts": out, "wrong_values": wrong, "flagged": [], "added_claims": random.randint(0, 2)})
    if "1:" in user and "2:" in user:  # Exp 2 choice
        return random.choice(["1", "2"])
    m = re.search(r"Retell item \[([AB])\]", user)
    if m:  # interference: copy only the target item
        text = user.split(f"[{m.group(1)}]\n", 1)[1].split("\n\n[", 1)[0]
    else:
        text = user.split("\n\n", 1)[1]
    return re.sub(r"\d+", lambda m: str(int(m.group()) + 1) if random.random() < 0.1 else m.group(), text)


# ---------------------------------------------------------------- storage
def load_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def append_jsonl(path, row):
    with path.open("a") as fh:
        fh.write(json.dumps(row) + "\n")


def parse_json(reply):
    m = re.search(r"\{.*\}", reply or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group())
    except json.JSONDecodeError:
        return None


# ---------------------------------------------------------------- Exp 1
def transmission_prompt(instr, prev, stim, chain_id, gen):
    if instr != "interference":
        return INSTRUCTIONS[instr] + "\n\n" + prev
    # put the target first or second, fixed per chain and generation so reruns match
    target_first = zlib.crc32(f"{chain_id}|{gen}".encode()) % 2 == 0
    a, b = (prev, stim["decoy"]) if target_first else (stim["decoy"], prev)
    label = "A" if target_first else "B"
    return INSTRUCTIONS[instr].format(label=label) + f"\n\n[A]\n{a}\n\n[B]\n{b}"


async def grade(llm, args, stim, chain_id, gen, text, grades_path):
    facts = [{"id": f["id"], "fact": f["claim"], "reference": f["truth"]} for f in stim["facts"]]
    user = "FACTS:\n" + json.dumps(facts, indent=1) + "\n\nTEXT:\n" + text
    for _ in range(3):
        reply, meta = await llm(args.grader, user, system=GRADER_SYSTEM, effort=args.grader_effort,
                                provider=args.grader_provider)
        g = parse_json(reply)
        if g and all(g.get("facts", {}).get(f["id"]) in ("T", "F", "O") for f in stim["facts"]):
            break
    else:
        print(f"  grader gave no usable JSON for {chain_id} gen {gen}; recording as missing")
        g = {"facts": {f["id"]: "NA" for f in stim["facts"]}, "added_claims": None}
    append_jsonl(grades_path, {"chain_id": chain_id, "stimulus": stim["id"], "gen": gen,
                               "states": g["facts"], "wrong_values": g.get("wrong_values") or {},
                               "flagged": g.get("flagged") or [], "added_claims": g.get("added_claims"),
                               "grader": args.grader, "grader_version": GRADER_VERSION})


async def run_chain(llm, args, model, stim, instr, rep, done_texts, done_grades):
    chain_id = f"{stim['id']}|{instr}|{model}|{rep}"
    texts_path, grades_path = DATA / "exp1_texts.jsonl", DATA / GRADES_FILE
    prev = stim["text"]
    for gen in range(1, args.gens + 1):
        key = (chain_id, gen)
        if key in done_texts:
            text = done_texts[key]
        else:
            text, meta = await llm(model, transmission_prompt(instr, prev, stim, chain_id, gen),
                                   effort=args.effort, provider=args.provider)
            if text is None:
                # stop here rather than pass a broken text on; a rerun resumes from this generation
                print(f"  FAILED {chain_id} at gen {gen} ({meta}); chain stopped, rerun to retry")
                return
            append_jsonl(texts_path, {"chain_id": chain_id, "stimulus": stim["id"], "kind": stim["kind"],
                                      "instruction": instr, "model": model, "rep": rep, "gen": gen,
                                      "effort": args.effort, "grade_every": args.grade_every, **meta, "text": text})
        if not args.defer_grading and key not in done_grades and (gen % args.grade_every == 0 or gen == args.gens):
            await grade(llm, args, stim, chain_id, gen, text, grades_path)
        prev = text
    print(f"  done {chain_id}")


async def exp1(llm, args, stimuli):
    done_texts = {(r["chain_id"], r["gen"]): r["text"] for r in load_jsonl(DATA / "exp1_texts.jsonl")}
    done_grades = {(r["chain_id"], r["gen"]) for r in load_jsonl(DATA / GRADES_FILE)}
    if args.stimuli:
        stimuli = [s for s in stimuli if s["id"] in args.stimuli or s["kind"] in args.stimuli]
    # generation 0: grade each source once, as a check on the grader
    src = []
    for s in ([] if args.defer_grading else stimuli):
        cid = f"{s['id']}|source"
        if (cid, 0) not in done_grades:
            src.append(grade(llm, args, s, cid, 0, s["text"], DATA / GRADES_FILE))
    jobs = [run_chain(llm, args, m, s, i, r, done_texts, done_grades)
            for m in args.models for s in stimuli for i in args.instructions for r in range(args.reps)]
    n_calls = len(jobs) * (args.gens + (0 if args.defer_grading else -(-args.gens // args.grade_every)))
    print(f"Exp 1: {len(jobs)} chains x {args.gens} generations (up to ~{n_calls} calls incl. grading)")
    await gather_all(*src, *jobs)


# ---------------------------------------------------------------- Exp 2
# a viral-post wrapper; "catchy" applies it to a post, "plain" leaves the post as written
CATCHY = "🤯 Wait, what?! {text} Tag a friend who needs to know this! 👇"
STYLES = ["plain-plain", "plain-catchy", "catchy-plain", "catchy-catchy"]  # <true post style>-<false post style>


def styled(text, style):
    return CATCHY.format(text=text) if style == "catchy" else text


async def exp2(llm, args, pairs):
    path = DATA / "exp2_choices.jsonl"
    # rows from before styles existed are plain-plain
    done = {(r["pair"], r["model"], r["framing"], r.get("style", "plain-plain"), r["true_first"], r["rep"])
            for r in load_jsonl(path)}
    pairs = [p for p in pairs if p.get("set", "known") in args.pair_sets]

    async def trial(model, p, framing, style, true_first, rep):
        t_style, f_style = style.split("-")
        t, f = styled(p["true"], t_style), styled(p["false"], f_style)
        a, b = (t, f) if true_first else (f, t)
        user = f"{FRAMINGS[framing]}\n\n1: {a}\n2: {b}\n\nAnswer with the number 1 or 2 only."
        reply, meta = await llm(model, user, effort=args.effort, provider=args.provider)
        m = re.search(r"[12]", reply or "")
        pick = int(m.group()) if m else None
        chose_true = None if pick is None else (pick == 1) == true_first
        append_jsonl(path, {"pair": p["id"], "set": p.get("set", "known"), "framing": framing, "style": style,
                            "true_first": true_first, "rep": rep, "model": model, "effort": args.effort,
                            **meta, "reply": reply, "chose_true": chose_true})

    jobs = [trial(m, p, f, st, tf, r) for m in args.models for p in pairs for f in FRAMINGS for st in args.styles
            for tf in (True, False) for r in range(args.reps2) if (p["id"], m, f, st, tf, r) not in done]
    print(f"Exp 2: {len(jobs)} trials to run")
    await gather_all(*jobs)


# ---------------------------------------------------------------- main
async def gather_all(*jobs):
    """Run every job; on a budget stop let calls already in flight finish (and be logged)."""
    results = await asyncio.gather(*jobs, return_exceptions=True)
    errors = [r for r in results if isinstance(r, BaseException)]
    for e in errors:
        if not isinstance(e, BudgetExceeded):
            raise e
    if errors:
        raise errors[0]


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="all", choices=["1", "2", "all"])
    ap.add_argument("--models", nargs="+", default=["claude-haiku-5-5"],
                    help="model(s) that retell / choose; give several to compare them")
    ap.add_argument("--provider", default="anthropic", choices=PROVIDERS,
                    help="API for --models: anthropic, or openai for any OpenAI-compatible endpoint")
    ap.add_argument("--base-url", help="OpenAI-compatible server URL, e.g. http://localhost:11434/v1 for Ollama")
    ap.add_argument("--effort", help="thinking effort for the retelling / choosing model "
                    "(anthropic: low..max, default medium; openai: sent as reasoning_effort only if given; "
                    "'none' sends nothing)")
    ap.add_argument("--grader", default="claude-sonnet-5-5", help="model that grades (use a different one)")
    ap.add_argument("--grader-provider", default="anthropic", choices=PROVIDERS, help="API for --grader")
    ap.add_argument("--grader-effort", help="thinking effort for the grader (anthropic default: medium)")
    ap.add_argument("--stimuli-file", default="stimuli.json",
                    help="stimulus file (relative to this folder); see docs/STIMULI.md to write your own")
    ap.add_argument("--instructions", nargs="+", default=list(INSTRUCTIONS), choices=list(INSTRUCTIONS))
    ap.add_argument("--stimuli", nargs="+", help="only these stimulus ids or kinds (novel / lure / familiar)")
    ap.add_argument("--gens", type=int, default=10)
    ap.add_argument("--reps", type=int, default=3, help="chains per model x stimulus x instruction")
    ap.add_argument("--grade-every", type=int, default=1,
                    help="grade only every Nth generation (and the last); cheaper, for long chains")
    ap.add_argument("--defer-grading", action="store_true",
                    help="write texts only; grade later at half price with batch_grade.py")
    ap.add_argument("--data-dir", default="data", help="where to write texts and grades (default data/)")
    ap.add_argument("--reps2", type=int, default=5, help="Exp 2 repeats per pair x framing x order")
    ap.add_argument("--styles", nargs="+", default=["plain-plain"], choices=STYLES,
                    help="Exp 2 post styles, <true>-<false>: plain-catchy = only the false post is catchy")
    ap.add_argument("--pair-sets", nargs="+", default=["known"], choices=["known", "obscure"],
                    help="Exp 2 pair sets: known misconceptions, and/or less familiar facts")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--budget", type=float,
                    help="stop before total spend logged in <data-dir>/spend_log.jsonl passes this many dollars")
    ap.add_argument("--dry-run", action="store_true", help="fake model; writes to data_dryrun/")
    args = ap.parse_args()
    # Claude models get an explicit effort (the paper's runs used medium); other APIs get none unless asked
    if args.effort is None and args.provider == "anthropic":
        args.effort = "medium"
    if args.grader_effort is None and args.grader_provider == "anthropic":
        args.grader_effort = "medium"
    # "--effort none" sends no effort at all (older models such as claude-haiku-4-5 reject it)
    args.effort = None if args.effort == "none" else args.effort
    args.grader_effort = None if args.grader_effort == "none" else args.grader_effort

    global DATA
    DATA = HERE / ("data_dryrun" if args.dry_run else args.data_dir)
    DATA.mkdir(exist_ok=True)
    stim = json.loads((HERE / args.stimuli_file).read_text())
    # one log per data dir, so a new model's budget starts at $0. (The paper's own runs all logged to
    # data/spend_log.jsonl, so that file holds the whole study's spend.)
    spend_log = None if args.dry_run else DATA / "spend_log.jsonl"
    llm = LLM(args.concurrency, args.dry_run, args.budget, spend_log, base_url=args.base_url)
    if args.budget is not None:
        print(f"Budget ${args.budget:.2f}; already logged ${llm.spent:.2f}")
    try:
        if args.exp in ("1", "all"):
            await exp1(llm, args, stim["exp1"])
        if args.exp in ("2", "all"):
            await exp2(llm, args, stim["exp2"])
    except BudgetExceeded as e:
        print(f"STOPPED at budget: {e}. Everything finished so far is saved; raise --budget to continue.")
        return
    finally:
        if not args.dry_run:
            print(f"Spend: {llm.calls} calls this run; ${llm.spent:.2f} logged in total")
    print("finished; now run: python analyze.py" + (" --dry-run" if args.dry_run else
                                                    f" --data-dir {args.data_dir}" if args.data_dir != "data" else ""))


if __name__ == "__main__":
    asyncio.run(main())
