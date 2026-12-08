#!/usr/bin/env python3
"""Draw the core subset of the verifier calibration sample (Amendment 1 of reports/verifier_audit/PREREGISTRATION.md).

The 100-item sample is unchanged. This script picks the 30 items the human reviewer labels first, by a rule
fixed before any label was recorded:

  every item whose verdict rule C1 changes (5), then with random.Random(20261208), in this order and after
  sorting each group by item id: 7 of the items only E1 changes, 7 of the items only I1 changes, 5 of stratum B,
  6 of stratum C.

  python3 eval/verifier_core.py     # writes reports/verifier_audit/core_items.json (item ids only, in the
                                    # original presentation order; no stratum or verdict)
"""
import json
import os
import random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "reports", "verifier_audit")
SEED = 20261208
DRAW = [  # (name, predicate on a key row, how many; None = all)
    ("C1", lambda r: r["stratum"] == "A" and "C1" in r["flips"], None),
    ("E1 only", lambda r: r["stratum"] == "A" and r["flips"] == ["E1"], 7),
    ("I1 only", lambda r: r["stratum"] == "A" and r["flips"] == ["I1"], 7),
    ("B", lambda r: r["stratum"] == "B", 5),
    ("C", lambda r: r["stratum"] == "C", 6),
]


def main():
    key = json.load(open(os.path.join(OUT, "sample_key.json")))["key"]
    order = [it["id"] for it in json.load(open(os.path.join(OUT, "sample_items.json")))]
    rng = random.Random(SEED)
    chosen, counts = set(), {}
    for name, pred, n in DRAW:
        group = sorted(r["id"] for r in key if pred(r))
        take = group if n is None else rng.sample(group, n)
        assert not chosen & set(take), name
        chosen |= set(take)
        counts[name] = "%d of %d" % (len(take), len(group))
    ids = [i for i in order if i in chosen]
    with open(os.path.join(OUT, "core_items.json"), "w") as f:
        json.dump({"seed": SEED, "size": len(ids), "ids": ids}, f, indent=1)
        f.write("\n")
    print(len(ids), counts)


if __name__ == "__main__":
    main()
