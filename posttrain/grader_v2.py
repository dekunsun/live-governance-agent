#!/usr/bin/env python3
"""Candidate amendments to the attribution grader (v1 = posttrain/harness.py: grade, which stays frozen).

Each rule is a separate switch so it can be accepted or rejected on its own against human labels
(reports/verifier_audit/PREREGISTRATION.md). v1 verdicts are always returned next to the amended ones.

  E1  escalation is judged on the model's own evidence when the reference escalates (or not) only because of
      what its own case sample happened to contain: expected = "a case sample the model drew contains a head host".
  I1  identifier precision: at most one identifier beyond the required ones per field (v1 checks recall only).
  T1  the traffic (sessions) query must be one of the first two tool calls (v1 accepts it anywhere).
  C1  a second planted cause is accepted when it is real in this world, matches the question's market and date
      window, the question names no other scenario, and the submission carries that cause's identifiers.
"""
import datetime
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from posttrain.harness import grade  # noqa: E402

RULES = ("E1", "I1", "T1", "C1")
ID_FIELDS = (("strategy_ids", "required_strategy_ids"), ("change_ids", "required_change_ids"), ("guild_ids", "required_guild_ids"))


def reference_meta(platform, task):
    """Why the reference answer escalates, and the planted problems of the world. Recomputed from the rule engine."""
    from agent.run import RulesEngine
    from posttrain.harness_v2 import parse_scope
    platform.refs.clear(); platform._ref_n = 0
    card = RulesEngine(platform).attribution(task["query"]).card
    kinds = []
    for r in card.get("escalation_reasons") or []:
        kinds.append("head_host" if "头部主播" in r else "guild" if "公会" in r else "small_sample" if "样本不足" in r else "other")
    scope = parse_scope(task["query"], platform.meta)
    return {"escalation_kinds": sorted(set(kinds)), "market": scope.get("market"), "scenario": scope.get("scenario"), "date": task.get("date") or scope.get("date")}


def own_head_host(platform, calls):
    """True if any case sample the model drew contains a head host. Tools are deterministic on the frozen world, so
    the calls are replayed instead of trusting the transcript."""
    saved = dict(platform.refs), platform._ref_n
    found = False
    for c in calls or []:
        if c.get("tool") == "sample_cases" and not c.get("error"):
            res = platform.call("sample_cases", dict(c.get("args") or {}))
            found = found or bool(isinstance(res, dict) and res.get("contains_head_host"))
    platform.refs.clear(); platform.refs.update(saved[0]); platform._ref_n = saved[1]
    return found


def _planted_alternatives(platform, meta):
    """cause_type -> (strategy ids, change ids) for planted problems that overlap the question's market and week."""
    path = os.path.join(platform.data_dir, "_embedded_problems.json") if hasattr(platform, "data_dir") else None
    if not path or not os.path.exists(path) or not meta.get("date"):
        return {}
    e = json.load(open(path)); spec = e.get("world_spec", {})
    day = datetime.date.fromisoformat(meta["date"])
    def recent(d):
        return d is not None and 0 <= (day - datetime.date.fromisoformat(d)).days <= 7
    out = {}
    p1, p7 = e.get("P1_model_drift"), e.get("P7_new_strategy")
    if p1 and recent(p1.get("from")) and meta.get("scenario") in (None, p1.get("scenario")):
        out["model_drift_threshold"] = ([p1["victim_strategy"]], [p1["change_id"]])
    if p7 and p7.get("market") == meta.get("market") and recent((spec.get("launch") or {}).get("date")) and meta.get("scenario") in (None, p7.get("scenario")):
        out["new_strategy_launch"] = ([p7["strategy"]], [p7["change_id"]])
    return out


def grade_v2(task, submit, calls, platform, meta, rules=RULES):
    g = grade(task, submit, calls, platform)
    c = dict(g["criteria"]); exp = task["expected"]; s = submit or {}
    flips = []
    if submit is not None:
        if "C1" in rules and not c["cause_correct"] and task["kind"] in ("enf_up", "overturn_up"):
            alt = _planted_alternatives(platform, meta).get(s.get("cause_type"))
            if alt and set(alt[0]) <= set(s.get("strategy_ids") or []) and set(alt[1]) <= set(s.get("change_ids") or []):
                c["cause_correct"] = c["strategy_ids"] = c["change_ids"] = True
                exp = dict(exp, required_strategy_ids=alt[0], required_change_ids=alt[1]); flips.append("C1")
        if "E1" in rules and c["escalation"] is not None and set(meta["escalation_kinds"]) <= {"head_host"}:
            v = bool(s.get("needs_escalation")) == own_head_host(platform, calls)
            if v != c["escalation"]:
                flips.append("E1")
            c["escalation"] = v
        if "I1" in rules:
            for field, req in ID_FIELDS:
                if c[field] and len(set(s.get(field) or []) - set(exp.get(req, []))) > 1:
                    c[field] = False; flips.append("I1")
        if "T1" in rules and c["checked_traffic_first"]:
            first_two = [k for k in (calls or [])[:2] if k.get("tool") == "query_metrics" and (k.get("args") or {}).get("metric") == "sessions"]
            if not first_two:
                c["checked_traffic_first"] = False; flips.append("T1")
    applicable = {k: v for k, v in c.items() if v is not None}
    return {**g, "criteria_v2": c, "pass_v2": all(applicable.values()), "score_v2": sum(applicable.values()) / len(applicable), "flips": sorted(set(flips))}
