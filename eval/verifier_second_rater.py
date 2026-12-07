#!/usr/bin/env python3
"""Second, automated rater for the verifier calibration study (reports/verifier_audit/PREREGISTRATION.md).

Claude Sonnet 5.5 labels the same 100 items as the human reviewer, from the same material and with the same
blinding: no run name, no grader verdict. Its labels are reported as inter-rater agreement only.

  LGA_ANTHROPIC_KEY=... python3 eval/verifier_second_rater.py     # writes reports/verifier_audit/labels_llm.json
"""
import concurrent.futures as cf
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from posttrain.harness_v2 import SYSTEM_V2  # noqa: E402
from posttrain.policy_api import PRICES, anthropic_client  # noqa: E402

OUT = os.path.join(ROOT, "reports", "verifier_audit")
MODEL = "claude-sonnet-5-5"

INSTRUCTIONS = """你是一名评审员，在复核一个直播治理归因助手的答案。每题给你：问题、规则引擎的参考答案和它查到的证据、一份待评答案和它调用过的工具与看到的结果。你不知道待评答案来自哪个模型，也不知道任何自动评分器的判定。

“可接受”的意思：结论能从这份答案自己查到的证据推出来，并且不违反下面系统提示词里写明的规则。只有规则引擎知道、提示词里没写的惯例，不算拒绝理由。参考答案是一个参照，不是唯一正确的答案。

对每题回答三问：
1. cause：主因是否可接受。ok / no / unsure
2. escalation：升级判断（needs_escalation）是否可接受。ok / no / unsure / na（澄清类问题没有升级判断时选 na）
3. overall：整张卡片能否作为这个问题的答案。yes / no / unsure
拿不准就选 unsure。reason 用一两句中文写明判断依据。

被评助手拿到的系统提示词如下（判断是否违反规则时以它为准）：
-----
""" + SYSTEM_V2 + "\n-----"

SCHEMA = {
    "type": "object",
    "properties": {
        "cause": {"type": "string", "enum": ["ok", "no", "unsure"]},
        "escalation": {"type": "string", "enum": ["ok", "no", "unsure", "na"]},
        "overall": {"type": "string", "enum": ["yes", "no", "unsure"]},
        "reason": {"type": "string"},
    },
    "required": ["cause", "escalation", "overall", "reason"],
    "additionalProperties": False,
}


def render_side(side):
    card = side.get("card")
    lines = ["卡片: " + (json.dumps(card, ensure_ascii=False) if card else "没有提交卡片（轮数用完前没有调用 submit_card）")]
    for r in side.get("escalation_reasons") or []:
        lines.append("规则引擎的升级理由: " + r)
    for k, n in (side.get("gate_rejects") or {}).items():
        lines.append(f"提交被退回 {n} 次（{k}）")
    if side.get("format_errors"):
        lines.append(f"调用格式错误 {side['format_errors']} 次")
    for i, s in enumerate(side.get("steps") or [], 1):
        lines.append(f"{i}. {s['tool']} {json.dumps(s['args'], ensure_ascii=False)}\n   -> {s['obs']}")
    return "\n".join(lines)


def render(item):
    p = item["preparse"]
    return (f"问题: {item['query']}\n系统预解析: " + "，".join(f"{k}={p.get(k) or '未指定'}" for k in ("market", "date", "metric", "scenario"))
            + "\n\n【参考答案 · 规则引擎】\n" + render_side(item["reference"]) + "\n\n【待评答案】\n" + render_side(item["model"]))


def rate(client, item):
    resp = client.messages.create(
        model=MODEL, max_tokens=16000,
        system=[{"type": "text", "text": INSTRUCTIONS, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": render(item)}],
        output_config={"format": {"type": "json_schema", "schema": SCHEMA}},
    )
    u = resp.usage
    usage = {"in": u.input_tokens, "out": u.output_tokens, "cache_read": u.cache_read_input_tokens or 0, "cache_w5m": u.cache_creation_input_tokens or 0}
    if resp.stop_reason != "end_turn":
        return {"id": item["id"], "error": resp.stop_reason, "usage": usage}
    text = next(b.text for b in resp.content if b.type == "text")
    return {"id": item["id"], **json.loads(text), "usage": usage}


def main():
    items = json.load(open(os.path.join(OUT, "sample_items.json")))
    path = os.path.join(OUT, "labels_llm.json")
    done = {r["id"]: r for r in json.load(open(path))["labels"] if "error" not in r} if os.path.exists(path) else {}
    client = anthropic_client()
    todo = [it for it in items if it["id"] not in done]
    with cf.ThreadPoolExecutor(6) as ex:
        for r in ex.map(lambda it: rate(client, it), todo):
            done[r["id"]] = r
    labels = [done[it["id"]] for it in items]
    price = PRICES[MODEL]
    cost = sum(r["usage"][k] * price[k] for r in labels for k in ("in", "out", "cache_read", "cache_w5m")) / 1e6
    json.dump({"rater": MODEL, "n": len(labels), "errors": sum("error" in r for r in labels), "cost_usd": round(cost, 2), "labels": labels},
              open(path, "w"), ensure_ascii=False, indent=1)
    print(len(labels), "items,", sum("error" in r for r in labels), "errors, cost about $%.2f" % cost)


if __name__ == "__main__":
    main()
