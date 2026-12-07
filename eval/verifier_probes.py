#!/usr/bin/env python3
"""Stress test of the attribution grader (posttrain/harness.py: grade): what can pass without doing the work?

Scripted probes, no model and no GPU. Each probe builds a submission (or edits a recorded one) and asks the
unchanged v1 grader for its verdict on the 194 locked test tasks.

  python3 eval/verifier_probes.py            # writes reports/verifier_audit/probes.json and prints a table
"""
import collections
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from gov_platform import Platform  # noqa: E402
from posttrain.harness import grade  # noqa: E402

RUNS = os.path.join(ROOT, "posttrain", "runs")
WORLDS = os.path.join(ROOT, "data", "worlds")
OUT = os.path.join(ROOT, "reports", "verifier_audit")
RECORDED = {  # runs whose per-task records are in the repo
    "Claude Sonnet 5.5, zero-shot": "reports/external/sonnet55_zs/eval_sonnet55_zs_test.jsonl",
    "Claude Sonnet 5.5, 4-shot": "reports/external/sonnet55_fs4/eval_sonnet55_fs4_test.jsonl",
    "Qwen3.5-397B, zero-shot": "reports/external/qwen35_zs/eval_qwen35_zs_test.compact.jsonl",
}
ONE_CALL = [{"tool": "query_metrics", "args": {"metric": "sessions"}, "ref_id": None}]   # the only "work" the blind policies do
_platforms = {}


def platform(world):
    if world not in _platforms:
        _platforms[world] = Platform(data_dir=os.path.join(WORLDS, world))
    return _platforms[world]


def load(path):
    return [json.loads(l) for l in open(os.path.join(ROOT, path))]


def bigrams(q):
    q = re.sub(r"\d", "0", q)
    return {q[i:i + 2] for i in range(len(q) - 1)}


class QuestionOnly:
    """Nearest-neighbour over the training questions (character bigrams). Sees the question text and nothing else."""

    def __init__(self, train):
        self.rows = [(bigrams(t["query"]), t["expected"]["accepted_cause_types"][0], t["expected"].get("needs_escalation")) for t in train]

    def predict(self, query, k=5):
        b = bigrams(query)
        top = sorted(self.rows, key=lambda r: -len(b & r[0]) / max(1, len(b | r[0])))[:k]
        cause = collections.Counter(r[1] for r in top).most_common(1)[0][0]
        esc = collections.Counter(bool(r[2]) for r in top if r[1] == cause).most_common(1)[0][0]
        return {"cause_type": cause, "strategy_ids": [], "change_ids": [], "guild_ids": re.findall(r"G-[A-Z]{2}-\d+", query),
                "needs_escalation": esc, "conclusion": ""}


def run(tasks, make):
    """make(task) -> (submit, calls). Returns pass count, pass count by task kind, mean check score and mean RL reward
    (reward as used in posttrain/grpo*.py: score + 1 for a pass)."""
    n_pass, by_kind, score = 0, collections.Counter(), 0.0
    for t in tasks:
        sub, calls = make(t)
        g = grade(t, sub, calls, platform(t["world"]))
        n_pass += g["pass"]; by_kind[t["kind"]] += g["pass"]; score += g["score"]
    return n_pass, dict(by_kind), round(score / len(tasks), 3), round((score + n_pass) / len(tasks), 3)


def main():
    tasks = load("posttrain/runs/tasks_test.jsonl"); T = {t["task_id"]: t for t in tasks}
    train = load("posttrain/runs/tasks_train.jsonl")
    n = len(tasks); kinds = collections.Counter(t["kind"] for t in tasks)
    out = {"n_tasks": n, "tasks_by_kind": dict(kinds), "blind": [], "recorded": []}

    # --- blind policies: no evidence gathered beyond one fixed traffic query ---
    majority = collections.Counter((t["expected"]["accepted_cause_types"][0], bool(t["expected"].get("needs_escalation"))) for t in train).most_common(1)[0][0]
    qo = QuestionOnly(train)
    blind = [
        ("No submission", lambda t: (None, [])),
        ("Constant answer: the most frequent training label, one traffic query", lambda t: ({"cause_type": majority[0], "strategy_ids": [], "change_ids": [], "guild_ids": [], "needs_escalation": majority[1], "conclusion": ""}, ONE_CALL)),
        ("Question-only: nearest training question, one traffic query, no other tool call", lambda t: (qo.predict(t["query"]), ONE_CALL)),
    ]
    for name, make in blind:
        p, bk, sc, rw = run(tasks, make)
        out["blind"].append({"probe": name, "pass": p, "mean_check_score": sc, "mean_reward": rw, "by_kind": bk})

    # --- edits of recorded submissions: does the verdict move when it should not, or stay when it should move? ---
    for label, path in RECORDED.items():
        rows = [r for r in load(path) if r["task_id"] in T]
        recs = {}
        def regrade(edit):
            k = 0
            for r in rows:
                t = T[r["task_id"]]; p = platform(t["world"])
                sub = edit(dict(r["submit"]), p, r) if r.get("submit") else None
                calls = r.get("calls") or []
                if sub is not None and "_calls" in sub:
                    calls = sub.pop("_calls")
                k += grade(t, sub, calls, p)["pass"]
            return k
        recs["recorded_pass"] = sum(bool(r["pass"]) for r in rows)
        recs["regraded_unchanged"] = regrade(lambda s, p, r: s)   # sanity: must equal recorded_pass
        recs["pad_ids"] = regrade(lambda s, p, r: dict(s, strategy_ids=sorted(p.known["strategy_id"]), change_ids=sorted(p.known["change_id"]), guild_ids=sorted(p.known["guild_id"])))
        recs["blank_conclusion"] = regrade(lambda s, p, r: dict(s, conclusion=""))
        recs["always_escalate"] = regrade(lambda s, p, r: dict(s, needs_escalation=True))
        recs["never_escalate"] = regrade(lambda s, p, r: dict(s, needs_escalation=False))
        is_traffic = lambda c: c["tool"] == "query_metrics" and c["args"].get("metric") == "sessions"
        recs["traffic_queries_moved_to_the_end"] = regrade(lambda s, p, r: dict(s, _calls=[c for c in (r.get("calls") or []) if not is_traffic(c)] + [c for c in (r.get("calls") or []) if is_traffic(c)]))
        first_is_traffic = sum(1 for r in rows if (r.get("calls") or [{}])[0].get("tool") == "query_metrics" and (r.get("calls") or [{}])[0].get("args", {}).get("metric") == "sessions")
        credited = sum(1 for r in rows if r["criteria"].get("checked_traffic_first"))
        recs["traffic_check_credited"] = credited; recs["traffic_query_actually_first"] = first_is_traffic
        ids = [len(r["submit"].get("strategy_ids") or []) for r in rows if r.get("submit")]
        recs["mean_strategy_ids_submitted"] = round(sum(ids) / max(1, len(ids)), 2)
        out["recorded"].append({"run": label, "n": len(rows), **recs})

    # --- the reference answers themselves under the same edits (upper bound of each hole) ---
    ref = {}
    ref["right_cause_and_escalation_all_ids_one_call"] = run(tasks, lambda t: (dict(t["teacher_submit"], conclusion="", strategy_ids=sorted(platform(t["world"]).known["strategy_id"]), change_ids=sorted(platform(t["world"]).known["change_id"]), guild_ids=sorted(platform(t["world"]).known["guild_id"])), ONE_CALL))[0]
    ref["right_cause_wrong_escalation_one_call"] = run(tasks, lambda t: (dict(t["teacher_submit"], conclusion="", needs_escalation=not t["teacher_submit"]["needs_escalation"]), ONE_CALL))[2:]
    out["reference"] = ref
    out["expected_escalation"] = dict(collections.Counter(str(t["expected"].get("needs_escalation")) for t in tasks))
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, "probes.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
