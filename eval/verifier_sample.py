#!/usr/bin/env python3
"""Draw the confirmatory sample of the verifier calibration study (reports/verifier_audit/PREREGISTRATION.md).

Population: every (task, run) pair of five recorded runs on the 194 locked attribution tasks, minus the 40 pairs
read in report section 17 (the failed answers of Claude Sonnet 5.5 zero-shot). Each pair is graded by v1 and by
the candidate v2 on replayed tool calls, placed in a stratum, and drawn with the seed fixed in the pre-registration.

  python3 eval/verifier_sample.py     # writes sample_items.json (what the reviewer sees), sample_key.json
                                      # (run, verdicts, stratum: not shown), verdicts_v1_v2.json (all 970 pairs)
"""
import collections
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from gov_platform import Platform  # noqa: E402
from agent.run import RulesEngine  # noqa: E402
from posttrain.harness import TOOL_NAMES, compact  # noqa: E402
from posttrain.harness_v2 import EnvV2, parse_scope  # noqa: E402
from posttrain.grader_v2 import grade_v2  # noqa: E402

OUT = os.path.join(ROOT, "reports", "verifier_audit")
WORLDS = os.path.join(ROOT, "data", "worlds")
SEED = 20261207
RUNS = [  # key (also the sort key of the pre-registration), label, per-task records
    ("4b_s1", "Qwen3-4B fine-tuned, seed 1", "reports/runs/4b_current/eval_sft_v2_qwen3_4b_s1_test.jsonl"),
    ("4b_s2", "Qwen3-4B fine-tuned, seed 2", "reports/runs/4b_current/eval_sft_v2_qwen3_4b_s2_test.jsonl"),
    ("qwen35_zs", "Qwen3.5-397B, zero-shot", "reports/external/qwen35_zs/eval_qwen35_zs_test.compact.jsonl"),
    ("sonnet55_fs4", "Claude Sonnet 5.5, 4-shot", "reports/external/sonnet55_fs4/eval_sonnet55_fs4_test.jsonl"),
    ("sonnet55_zs", "Claude Sonnet 5.5, zero-shot", "reports/external/sonnet55_zs/eval_sonnet55_zs_test.jsonl"),
]
CAP_A, N_B, N_C = 45, 30, 25
_platforms = {}


def platform(world):
    if world not in _platforms:
        _platforms[world] = Platform(data_dir=os.path.join(WORLDS, world))
    return _platforms[world]


def load(path):
    return [json.loads(l) for l in open(os.path.join(ROOT, path))]


def replay(task, calls):
    """Tools are deterministic on the frozen world: re-execute the recorded calls through the same environment and
    return the call log (with reference ids) and the observation text the model was shown for each call."""
    p = platform(task["world"])
    env = EnvV2(p, parse_scope(task["query"], p.meta))
    obs = [env.step(c["tool"], dict(c.get("args") or {})) for c in calls]
    return env.calls, obs


def reference(task):
    """The rule engine's own episode on this question: its calls, observations and reasons for escalating."""
    p = platform(task["world"])
    p.refs.clear(); p._ref_n = 0
    tr = RulesEngine(p).attribution(task["query"])
    steps = []
    for e in tr.events:
        if e["kind"] == "tool_call" and e["tool"] in TOOL_NAMES:
            args = {k: v for k, v in e["args"].items() if v is not None}
            steps.append({"tool": e["tool"], "args": args, "obs": compact(e["tool"], args, e["result"])})
    return {"card": task["teacher_submit"], "steps": steps, "escalation_reasons": tr.card.get("escalation_reasons") or []}


def round_robin(groups, n, rng):
    """Take n items, one group at a time in turn, so groups are represented as evenly as their sizes allow."""
    pools = {k: rng.sample(v, len(v)) for k, v in sorted(groups.items())}
    out = []
    while len(out) < n and any(pools.values()):
        for k in sorted(pools):
            if pools[k] and len(out) < n:
                out.append(pools[k].pop())
    return out


def main():
    tasks = {t["task_id"]: t for t in load("posttrain/runs/tasks_test.jsonl")}
    meta = json.load(open(os.path.join(OUT, "reference_meta.json")))
    pairs, mismatch = [], 0
    for run, label, path in RUNS:
        for r in sorted(load(path), key=lambda r: r["task_id"]):
            t = tasks[r["task_id"]]
            calls, obs = replay(t, r.get("calls") or [])
            g = grade_v2(t, r.get("submit"), calls, platform(t["world"]), meta[t["task_id"]])
            mismatch += g["pass"] != bool(r["pass"])
            first_fail = next((k for k, v in g["criteria"].items() if v is False), None)
            pairs.append({"run": run, "task_id": t["task_id"], "kind": t["kind"], "v1": bool(g["pass"]), "v2": bool(g["pass_v2"]),
                          "flips": g["flips"], "criteria_v1": g["criteria"], "criteria_v2": g["criteria_v2"], "first_failed_check": first_fail,
                          "excluded": run == "sonnet55_zs" and not g["pass"],
                          "_rec": r, "_calls": calls, "_obs": obs})
    assert mismatch == 0, f"{mismatch} replayed v1 verdicts differ from the recorded ones"

    pop = [p for p in pairs if not p["excluded"]]
    A = [p for p in pop if p["v1"] != p["v2"]]
    B = [p for p in pop if not p["v1"] and not p["v2"]]
    C = [p for p in pop if p["v1"] and p["v2"]]
    rng = random.Random(SEED)
    by = lambda rows, key: {k: [r for r in rows if key(r) == k] for k in {key(r) for r in rows}}
    sa = round_robin(by(A, lambda p: "+".join(p["flips"])), min(CAP_A, len(A)), rng)
    sb = round_robin(by(B, lambda p: p["first_failed_check"]), N_B, rng)
    sc = round_robin(by(C, lambda p: p["run"]), N_C, rng)
    sample = [dict(p, stratum=s) for s, rows in (("A", sa), ("B", sb), ("C", sc)) for p in rows]
    rng.shuffle(sample)

    items, key = [], []
    for i, p in enumerate(sample, 1):
        t, r = tasks[p["task_id"]], p["_rec"]
        scope = parse_scope(t["query"], platform(t["world"]).meta)
        iid = f"item-{i:03d}"
        items.append({
            "id": iid, "query": t["query"],
            "preparse": {k: scope.get(k) for k in ("market", "date", "metric", "scenario")},
            "reference": reference(t),
            "model": {"card": r.get("submit"),
                      "steps": [{"tool": c["tool"], "args": c["args"], "obs": o} for c, o in zip(p["_calls"], p["_obs"])],
                      "format_errors": r.get("format_errors", 0), "gate_rejects": r.get("gate_rejects") or {}},
        })
        key.append({"id": iid, **{k: p[k] for k in ("run", "task_id", "kind", "stratum", "v1", "v2", "flips", "criteria_v1", "criteria_v2", "first_failed_check")}})

    strata = {"A": len(A), "B": len(B), "C": len(C)}
    summary = {
        "seed": SEED, "population": len(pairs), "excluded": sum(p["excluded"] for p in pairs), "strata_population": strata,
        "strata_sample": dict(collections.Counter(k["stratum"] for k in key)),
        "A_by_rule_population": dict(collections.Counter("+".join(p["flips"]) for p in A)),
        "A_by_rule_sample": dict(collections.Counter("+".join(k["flips"]) for k in key if k["stratum"] == "A")),
        "B_by_first_failed_check_population": dict(collections.Counter(p["first_failed_check"] for p in B)),
        "B_by_first_failed_check_sample": dict(collections.Counter(k["first_failed_check"] for k in key if k["stratum"] == "B")),
        "sample_by_run": dict(collections.Counter(k["run"] for k in key)),
        "pass_v1_v2_by_run": {run: [sum(p["v1"] for p in pairs if p["run"] == run), sum(p["v2"] for p in pairs if p["run"] == run)] for run, _, _ in RUNS},
    }
    strip = lambda p: {k: v for k, v in p.items() if not k.startswith("_")}
    dump = lambda obj, name: json.dump(obj, open(os.path.join(OUT, name), "w"), ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "sample_items.json"), "w") as f:   # one array, one record per line (the labelling page fetches it)
        f.write("[\n" + ",\n".join(json.dumps(it, ensure_ascii=False) for it in items) + "\n]\n")
    dump({"summary": summary, "runs": {run: label for run, label, _ in RUNS}, "key": key}, "sample_key.json")
    dump([strip(p) for p in pairs], "verdicts_v1_v2.json")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
