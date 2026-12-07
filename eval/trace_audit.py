#!/usr/bin/env python3
"""Trace-level audit of the fine-tuned 4B runs and of the demonstrations they were trained on.

The pass rate says how many answers match the reference. This script reads what happens inside the episodes:
where the stated reasoning and the next action disagree, where the conclusion says something no tool returned,
where a correct answer was reached wastefully. The same checks run on the 831 teacher demonstrations, to separate
"the model made this up" from "the model was taught this".

  python3 posttrain/worlds.py --extra-train 16 && python3 posttrain/tasks.py && AUGMENT_RARE=1 python3 posttrain/tasks_v2.py
  python3 eval/trace_audit.py          # writes reports/trace_audit/audit.json and prints the tables
"""
import collections
import json
import os
import re
import sys
from datetime import date

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = {"seed 1": "reports/runs/4b_current/eval_sft_v2_qwen3_4b_s1_test.jsonl",
        "seed 2": "reports/runs/4b_current/eval_sft_v2_qwen3_4b_s2_test.jsonl",
        # the follow-up run with DEMO_FIX=1 demonstrations (reports/trace_audit/README.md, section 5)
        "demo-fix seed 1": "reports/runs/4b_demo_fix/eval_sft_v2_qwen3_4b_s1_test.jsonl",
        "demo-fix seed 2": "reports/runs/4b_demo_fix/eval_sft_v2_qwen3_4b_s2_test.jsonl"}
SCN = {"adult_content": "色情低俗", "minor_safety": "未成年人安全", "scam_fraud": "诈骗引流", "violence": "暴力血腥", "spam_bot": "垃圾刷量",
       "gambling": "赌博", "hate_harassment": "仇恨骚扰", "counterfeit": "假冒侵权"}
CALL_RE = re.compile(r"<tool_call>\s*(\{.*\})\s*</tool_call>", re.S)


def load(path):
    return [json.loads(l) for l in open(os.path.join(ROOT, path))]


def parse_assistant(text):
    m = CALL_RE.search(text)
    thought = text.split("<tool_call>")[0].strip()
    if not m:
        return thought, None, {}
    try:
        obj = json.loads(m.group(1))
    except Exception:
        return thought, None, {}
    return thought, obj.get("name"), obj.get("arguments") or {}


def steps_from_transcript(transcript):
    """[(thought, tool, args, observation)] ; the final submit has observation None."""
    out, i = [], 0
    while i < len(transcript):
        if transcript[i]["role"] == "assistant":
            th, name, args = parse_assistant(transcript[i]["text"])
            obs = transcript[i + 1]["text"] if i + 1 < len(transcript) and transcript[i + 1]["role"] == "tool" else None
            out.append((th, name, args, obs))
        i += 1
    return out


def steps_from_demo(turns):
    return [(*parse_assistant(a), o) for a, o in turns]


def checks(steps):
    """Per-episode flags. Each is something the pass/fail verdict does not look at."""
    f = {}
    tools = [(n, json.dumps(a, sort_keys=True, ensure_ascii=False)) for _, n, a, _ in steps if n and n != "submit_card"]
    f["n_calls"] = len(tools)
    f["repeated_calls"] = len(tools) - len(set(tools))
    f["reminder_shown"] = any(o and "还剩" in o for _, _, _, o in steps)
    sub = next((a for _, n, a, _ in steps if n == "submit_card"), None)
    if isinstance(sub, dict) and not isinstance(sub.get("conclusion"), str):
        sub = dict(sub, conclusion="")
    f["submitted"] = sub is not None
    obs_all = " ".join(o for _, _, _, o in steps if o)
    last_th = steps[-1][0] if steps else ""

    # 1. the note on the metric says "clearly abnormal" and the card says "no anomaly"
    said_abnormal = any("明显异常" in th for th, _, _, _ in steps)
    f["says_abnormal_then_no_anomaly"] = bool(sub and sub.get("cause_type") == "no_anomaly" and said_abnormal)

    # 2. the note names the top contributor, the next call drills into a different one
    mism = 0
    for th, n, a, _ in steps:
        m = re.match(r"按(scenario|strategy_id)拆开后 ([\w-]+) ", th)
        if m and n == "query_metrics":
            key = "scenario" if m.group(1) == "scenario" else "strategy_id"
            if a.get(key) and a[key] != m.group(2):
                mism += 1
    f["note_names_one_drills_another"] = mism

    # 3. the sample contained a head host and the card does not escalate (the prompt says: escalate)
    saw_head = "含头部主播=True" in obs_all
    f["head_host_seen_not_escalated"] = bool(sub and saw_head and not sub.get("needs_escalation"))

    # 4. the conclusion names a scenario other than the one the episode drilled into
    f["conclusion_names_wrong_scenario"] = False
    if sub:
        m = re.search(r"但 (\S+) 场景异常", sub.get("conclusion") or "")
        drilled = [a.get("scenario") for _, n, a, _ in steps if n == "query_metrics" and a.get("scenario")]
        if m and drilled and SCN.get(drilled[-1]) and m.group(1) != SCN[drilled[-1]]:
            f["conclusion_names_wrong_scenario"] = True

    # 5. the final note or conclusion cites a strategy version that no tool returned
    f["cites_version_not_in_evidence"] = False
    if sub:
        cited = set(re.findall(r"v\d+@\d\d-\d\d", last_th + " " + (sub.get("conclusion") or "")))
        f["cites_version_not_in_evidence"] = any(v not in obs_all for v in cited)

    # 6. a drill-down after the first one silently changed the date window (the baseline moves with it)
    win = [(a.get("start_date"), a.get("end_date")) for _, n, a, _ in steps if n == "query_metrics" and a.get("group_by")]
    f["drilldown_window_changes"] = len(set(win)) > 1
    return f


def summarise(flag_rows):
    n = len(flag_rows)
    out = {"episodes": n, "mean_calls": round(sum(r["n_calls"] for r in flag_rows) / n, 2),
           "mean_repeated_calls": round(sum(r["repeated_calls"] for r in flag_rows) / n, 2)}
    for k in ("repeated_calls", "reminder_shown", "says_abnormal_then_no_anomaly", "note_names_one_drills_another", "head_host_seen_not_escalated",
              "conclusion_names_wrong_scenario", "cites_version_not_in_evidence", "drilldown_window_changes"):
        out[k] = sum(1 for r in flag_rows if r[k])
    return out


def after_wide_window(steps):
    """(label the note gives the metric after the 21-day query, what the episode does next); (None, None) if no such query."""
    for i in range(1, len(steps)):
        pn, pa = steps[i - 1][1], steps[i - 1][2]
        if pn != "query_metrics" or pa.get("group_by") or pa.get("metric") == "sessions" or not (pa.get("start_date") and pa.get("end_date")):
            continue
        if (date.fromisoformat(pa["end_date"]) - date.fromisoformat(pa["start_date"])).days != 20:
            continue
        th, n, a, _ = steps[i]
        label = "clearly abnormal" if "明显异常" in th else "within normal fluctuation" if "在正常波动内" in th else "other"
        if n == "submit_card":
            nxt = "submits " + str(a.get("cause_type"))
        elif n == "query_metrics" and a.get("group_by"):
            nxt = "drills down by " + "+".join(a["group_by"])
        else:
            nxt = "continues with " + str(n)
        return label, nxt
    return "no 21-day query", "-"


def tally(rows):
    c = collections.Counter(" | ".join(r) for r in rows)
    return dict(sorted(c.items(), key=lambda kv: -kv[1]))


def main():
    tasks = {t["task_id"]: t for t in load("posttrain/runs/tasks_test.jsonl")}
    out = {"runs": {}, "failures": {}, "by_kind": {}}

    for label, path in RUNS.items():
        rows = load(path)
        flags = {r["task_id"]: checks(steps_from_transcript(r["transcript"])) for r in rows}
        passed = {r["task_id"]: bool(r["pass"]) for r in rows}
        out["runs"][label] = {"all": summarise(list(flags.values())),
                              "passed_only": summarise([flags[t] for t in flags if passed[t]]),
                              "failed_only": summarise([flags[t] for t in flags if not passed[t]]) if not all(passed.values()) else {}}
        kinds = collections.defaultdict(lambda: [0, 0])
        for r in rows:
            k = tasks[r["task_id"]]["kind"]; kinds[k][0] += bool(r["pass"]); kinds[k][1] += 1
        out["by_kind"][label] = {k: v for k, v in sorted(kinds.items())}
        fails = []
        for r in rows:
            if r["pass"]:
                continue
            t, sub, fl = tasks[r["task_id"]], r.get("submit") or {}, flags[r["task_id"]]
            if not r.get("submit"):
                cls = "ran out of turns"
            elif sub.get("cause_type") == "no_anomaly" and fl["n_calls"] <= 3:
                cls = "stopped at the market total"
            elif r["criteria"].get("cause_correct"):
                cls = "right cause, wrong escalation"
            else:
                cls = "wrong cause after drilling down"
            fails.append({"task_id": r["task_id"], "kind": t["kind"], "class": cls, "submitted_cause": sub.get("cause_type"),
                          "calls": fl["n_calls"], **{k: v for k, v in fl.items() if isinstance(v, bool) and v}})
        out["failures"][label] = fails

    demo_path = os.path.join(ROOT, "posttrain", "runs", "sft_train_v2.jsonl")
    if os.path.exists(demo_path):
        demos = load("posttrain/runs/sft_train_v2.jsonl")
        dflags = [checks(steps_from_demo(d["turns"])) for d in demos]
        out["demonstrations"] = summarise(dflags)
        out["demonstrations"]["calls_12_or_more"] = sum(1 for r in dflags if r["n_calls"] >= 12)
        # what the demonstrations do right after the 21-day query, split by the label their own note gives the metric
        out["demonstrations"]["after_21_day_query"] = tally(
            (("scenario named" if d["scope"].get("scenario") else "no scenario named") + ", " + str(d["scope"].get("metric")),
             *after_wide_window(steps_from_demo(d["turns"]))) for d in demos)

    # the same split for the one task family that still fails, and how close its reference runs to the turn limit
    out["overturn_up_after_21_day_query"] = {}
    for label, path in RUNS.items():
        rows = [r for r in load(path) if tasks[r["task_id"]]["kind"] == "overturn_up"]
        out["overturn_up_after_21_day_query"][label] = tally(
            (*after_wide_window(steps_from_transcript(r["transcript"])), "pass" if r["pass"] else "fail") for r in rows)
    ref_calls = collections.defaultdict(list)
    for t in tasks.values():
        ref_calls[t["kind"]].append(t["teacher_tool_calls"])
    out["reference_calls_by_kind"] = {k: {"median": sorted(v)[len(v) // 2], "max": max(v)} for k, v in sorted(ref_calls.items())}

    os.makedirs(os.path.join(ROOT, "reports", "trace_audit"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "reports", "trace_audit", "audit.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
