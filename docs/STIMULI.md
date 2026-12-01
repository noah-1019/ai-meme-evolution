# Stimulus file format

`experiment/stimuli.json` holds everything the models see. To test new material, copy it, edit the copy and pass `--stimuli-file my_stimuli.json` to **both** `run_experiment.py` and `analyze.py` (and to `batch_grade.py` if you use it).

```json
{ "exp1": [ ...texts... ], "exp2": [ ...post pairs... ] }
```

## Experiment 1 texts

```json
{
  "id": "owl",
  "kind": "lure",
  "text": "Biologists on the island of Morra have described a new species, the Morra sun owl. It hunts only at midday and sleeps through the night. It eats mainly fruit, ...",
  "decoy": "Biologists on the island of Senna have described a new species, the Senna moss bat. It hunts only at dusk. ...",
  "facts": [
    {"id": "owl.1", "claim": "island where it was found", "truth": "Morra", "decoy": "Senna"},
    {"id": "owl.2", "claim": "when it hunts", "truth": "only at midday", "lure": "at night", "decoy": "at dusk"},
    {"id": "owl.3", "claim": "what it mainly eats", "truth": "fruit", "lure": "mice, insects or other small animals", "decoy": "nectar"},
    ...
  ]
}
```

| Field | Required | Meaning |
|---|---|---|
| `id` | yes | short unique name; also the prefix of every fact id |
| `kind` | yes | `novel` (plain made-up facts), `lure` (made-up facts against the model's expectations) or `familiar` (well-known facts, optionally with planted errors) |
| `text` | yes | the source text exactly as the first model sees it, including any planted errors |
| `decoy` | yes | a similar story with different values, shown beside the target in the `interference` instruction. If you never use `interference`, any placeholder string works. |
| `facts` | yes | the facts the grader checks (the paper uses 6 per text) |

Each fact:

| Field | Required | Meaning |
|---|---|---|
| `id` | yes | `<text id>.<n>` |
| `claim` | yes | what the fact is about, phrased neutrally ("year the bridge opened") |
| `truth` | yes | the **reference value**. The grader marks T when the text agrees with it. For a planted error this is the *correct* value. |
| `planted` | only for planted errors | the wrong value that appears in `text`. Its presence makes this fact start as F, and its F→T transitions measure ν. |
| `lure` | only for `lure` facts | the value the model's prior would pull toward. `analyze.py` counts how many new errors land on it. |
| `decoy` | recommended | the competing value in the decoy story, used to spot decoy intrusions |

How `analyze.py` classes each fact: `planted` if it has a `planted` field, otherwise `lure` if it has a `lure` field, otherwise `known_true` if its text is `familiar`, otherwise `neutral`.

**Tips for good stimuli**

- Keep each fact atomic and checkable: a number, name, place or direction.
- For `lure` facts, confirm the prior in a separate conversation, as the paper did. Give the model the sentence with a blank ("it is the ___ that sit on the eggs") and check that it fills in the `lure` value.
- For `novel` facts, use invented names and places so the model can't fill gaps from memory.
- Write the `decoy` story so that every fact has a different but plausible value.

## Experiment 2 pairs

```json
{"id": "wombat", "set": "obscure",
 "true":  "Wombat droppings are cube-shaped.",
 "false": "Wombat droppings are round, like a rabbit's."}
```

| Field | Meaning |
|---|---|
| `id` | unique name |
| `set` | `known` (a common misconception, where the false post is the popular belief) or `obscure` (the true post sounds less likely) |
| `true` / `false` | the two posts. Keep them about the same length and tone, so truth is the only systematic difference. |

`--pair-sets` picks which sets to run; the `catchy` style adds the clickbait wrapper (`CATCHY` in `run_experiment.py`).
