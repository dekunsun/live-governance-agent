# live-governance-agent

**English** · [中文](README.zh-CN.md)

A demo-ready prototype of a governance assistant for live-streaming policy operations: anomaly attribution and strategy health checks.

It simulates a mature live-streaming governance platform and puts a read-only conversational agent on top of it. The agent does three things: **anomaly attribution**, **strategy health checks** and **case evidence packs**. An evaluation report comes with it. All data is synthetic; the repository contains no real internal information.

**Status:** prototype, evaluation and post-training experiments complete (2026-10-19); documents consolidated into one PRD and one technical appendix (2026-10-21). December 2026: the current version was re-run with public per-task records and weights (done), and a calibration study of the grader is in progress.

**Documents:** [PRD summary (English)](docs/PRD.en.md) · [Technical summary (English)](docs/technical-one-pager.en.md) · [Post-training report summary (English)](reports/posttrain_report.en.md) · [Eval report summary (English)](reports/eval_report.en.md) · [Program brief (English)](docs/program-brief.en.md)

The English documents are summaries; the full versions are in Chinese and linked from each summary.

In this repository a *strategy* is an enforcement rule on the platform (for example S-102), a *policy* is the written rule it implements, and a *guild* is an agency that manages creators.

## Post-training study at a glance

The prototype is also a small post-training study: can a 4B open model learn tool-based anomaly attribution to the platform's own standard, and which lever gets it there. All numbers are on synthetic data.

- **Setup.** Synthetic worlds with planted problems. A rule engine writes the reference answers and the demonstrations. A deterministic grader with 8 checks is both the exam and the RL reward. Test tasks come from worlds the model never trains on: 194 attribution tasks and 150 strategy-adjustment tasks.
- **Result.** Qwen3-4B goes from 3.6% untrained to 94–96% after LoRA fine-tuning. Frontier API models without training reach 61–81% on the same harness and grader.
- **What moved the score.** Harness fixes first, then demonstration fixes (10–30 points per change, under US$1 each), and RL last (1–2 points). The chart below shows each data change landing on the task class it targeted.
- **Evidence.** The current version was re-run on 2026-12-07 with two seeds: 184 and 187 of 194 attribution tasks, 147 and 147 of 150 strategy-adjustment tasks. Per-task records are in [reports/runs/4b_current/](reports/runs/4b_current/) and the two adapters are on [Hugging Face](https://huggingface.co/DekunSun/live-governance-agent-qwen3-4b-lora).
- **Grader audit.** Scripted probes show what the grader accepts without the work being done: a constant answer passes 48 of 194 tasks, and a correct cause submitted with every identifier on the platform passes all 194. A [pre-registered study](reports/verifier_audit/PREREGISTRATION.md) on a 100-item sample measures false rejects and false accepts and tests four amendments. The human reviewer labels a core subset of 30, blind to the grader (amended before any label was recorded, to fit the reviewer's time); labelling is in progress.
- **Trace audit.** Reading the episodes of the current version step by step: all 17 failures over two seeds are in one task family (questions about overturned appeals with no scenario named), where the reference follows a convention the prompt does not state and uses 13 of the 14 allowed calls. 64 of the 831 demonstrations carry a note that says "clearly abnormal" before a "no anomaly" card, and the model reproduces it. Ten answers name a scenario the episode never looked at, and seven of them pass. A follow-up run with the notes fixed removed that pattern and did not raise the pass rate (8 and 7 of 16 on the weak family against 6 and 9): the decision the notes were covering for depends on a quantity the tool output does not show. [Trace audit](reports/trace_audit/README.md).
- **How it was run.** Stage by stage, with the question, the one change, the result and the decision: [program brief](docs/program-brief.en.md).

![Pass rate by task class after each data change (labels in Chinese)](docs/images/results-ablation.png)

<sub>Labels are in Chinese. Task classes, left to right: recall drop (attribution, 11 tasks), tightening a threshold (strategy adjustment, 54), a new-market rule asked in a phrasing that appears only in the test set (strategy adjustment, 16), model drift (attribution, 32), no anomaly (attribution, 48, the control). Bars, light to dark: 374 demonstrations; rare classes added, 831 demonstrations; strategy-adjustment demonstrations rewritten to show the comparison of candidates; one more phrasing in training; 2 epochs, the current version. Bar height is the mean over seeds and each dot is one seed. The chart uses the October runs.</sub>

## Summary

1. **What was built**
   - a. The design of a **read-only conversational assistant** on top of a live-streaming governance platform. A strategy owner asks a one-line question. The assistant follows a playbook, calls platform tools to gather evidence, and returns an evidence pack in which every item has an evidence ID. In the first rollout tier it gives evidence only and a person reaches the conclusion; conclusion suggestions come in a later tier. The person concludes, confirms, edits or overturns, and conclusions adjudicated by a person go into the training sample pool. Strategy changes are produced as drafts that go through approval, and financial actions are only flagged "needs finance approval".
   - b. A runnable prototype (synthetic platform, rule engine, open 4B model) that runs the whole chain: automatic task generation, deterministic grading, fine-tuning, reinforcement learning, evaluation.

2. **Results (prototype, synthetic data)**

   | Item | Result | Note |
   |---|---|---|
   | Rule engine | All gold-set tasks correct, 0 hallucinations | Serves as teacher and answer key |
   | 4B model, no training | Attribution 3.6%, strategy adjustment 16% | Failures are in how tools are called; the model does not reach the judgement step |
   | 4B model, fine-tuned (current version) | Attribution 94–96%, strategy adjustment 91–98%, 0 hallucinations | 194 + 150 tasks, two random seeds. December re-run: 184 and 187 of 194; 147 and 147 of 150 ([records](reports/runs/4b_current/)) |
   | 8B model, same data | Attribution 96% | Only 4 more tasks correct than 4B |
   | Frontier models, no training (API baseline) | Attribution: Sonnet 5.5 zero-shot 79%, few-shot 81%; Qwen3.5-397B zero-shot 61%; 0 hallucinations for all | Same harness and grader. The gap is in platform conventions (cumulative metric definitions, escalation that depends on sampling, guild questions that need no date), not in tool use. Four demonstrations add only 4 correct tasks |
   | Reinforcement learning (GRPO, 3 seeds) | Attribution +4 / +1 / 0 tasks, strategy adjustment +3 / +7 / +17 tasks | Much smaller gain than improving the demonstrations |
   | Cost | About US$36 of GPU and US$13 of API in total; one training run takes about 1 hour and costs under US$1 | GPU: US$26 in the report's ledger, about US$6 of later runs, US$2 for the December re-run |

   Attribution leaderboard: the same 194 tasks, the same grader, the same harness. Synthetic data, greedy decoding. A task passes only if all 8 checks are correct.

   | Model | Setup | Attribution pass % | Main cause correct % | Escalation correct % | Hallucinations | Avg. tool calls | Inference cost per pass |
   |---|---|---:|---:|---:|---:|---:|---:|
   | Rule engine (reference) | Hard-coded rules; teacher and answer key | 100.0 | 100.0 | 100.0 | 0 | 5.2 | n/a |
   | Qwen3-8B | Fine-tuned, 831 demonstrations | 96.4 | 96.4 | 98.9 | 0 | 5.2 | ≈ $0.03 |
   | Qwen3-4B (current version) | Fine-tuned, mixed demonstrations, 2 epochs, two seeds | 93.8–95.9 | 94.3–96.4 | 96.6–98.9 | 0 | 5.0 | ≈ $0.02 |
   | Claude Sonnet 5.5 | No training, 4 demonstrations in the prompt | 81.4 | 89.7 | 83.1 | 0 | 4.5 | $2.82 |
   | Claude Sonnet 5.5 | No training, zero-shot | 79.4 | 89.2 | 79.2 | 0 | 4.2 | $2.55 |
   | Qwen3-0.6B | Fine-tuned, 374 demonstrations | 75.3 | 77.3 | 86.0 | 0 | 4.7 | ≈ $0.01 |
   | Qwen3.5-397B-A17B | No training, zero-shot | 61.3 | 76.8 | 78.7 | 0 | 9.1 | $5.21 |
   | Qwen3-4B | No training | 3.6 | 10.9 | 73.9 | 0 | 7.0 | ≈ $0.02 |

   <sub>Inference cost per pass = one run over the 194 tasks. API costs are estimated from usage bills; self-hosted models are costed as GPU time during evaluation on an A40 at US$0.59 per hour. Training is a separate one-off cost (about US$0.8 for 4B). The same table as a figure, with Chinese labels: [docs/images/results-board-light.png](docs/images/results-board-light.png).</sub>

3. **Conclusions.** Fix the interaction layer first, then the demonstrations, and reinforcement learning last: the three differ by about an order of magnitude in return for effort. A 4B model is enough for this task. A single run varies by about ±8 tasks, so gates are set on the median over several seeds. The numbers measure only agreement with the rule engine; validation on real data is a gate before launch. The grader has known gaps (it checks that required identifiers are present but not that extra ones are absent, and its escalation check depends on which cases the rule engine happened to sample); they are being measured in the [verifier study](reports/verifier_audit/PREREGISTRATION.md). Frontier models used without training (79–81%) do not reach the fine-tuned 4B model (94–96%), and the gap is in platform conventions, not capability. The prototype also shows that a governance platform can be turned into a training environment with an answer key (tools, tasks, grader). That is its value to the model side: an environment that can be used directly is more useful than raw data.

4. **Open decisions.** Choose one of three options: minimal, recommended, or full (comparison table in the [PRD summary](docs/PRD.en.md)). Which team pilots it. Who labels the external validation set. Engineering details are in the [technical summary](docs/technical-one-pager.en.md), and the experiment record is in the [post-training report summary](reports/posttrain_report.en.md).

Strategies, markets, guilds and numbers in this repository are synthetic. Values written as xxx / xx are to be set from real baselines before launch, and numbers marked "prototype" come from the synthetic world.

## How it works

A strategy owner asks a one-line question. The assistant queries the governance platform, drills down, checks changes made in the same period, and returns a conclusion card. The person can confirm, edit or overturn it, and both edits and confirmations are recorded as training samples. [Animated version, 28 seconds](docs/media/assistant-flow.mp4).

![One complete conversation with the assistant (labels in Chinese)](docs/images/assistant-flow-example.png)

<sub>Labels are in Chinese. ① The owner asks why false-positive appeals rose in the US yesterday. ② The assistant calls read-only tools: appeal overturns, drill-down by strategy, changes in the same period, score drift, 15 sampled cases. ③ It replies with a conclusion card: main cause, evidence IDs, escalation, suggestion. ④ The owner confirms, edits or overturns. ⑤ Only conclusions confirmed by a person enter the training pool. ⑥ The draft change goes through approval; the assistant has no write tool and changes no strategy itself.</sub>

## Design principles

- **The agent adds no capability of its own; it orchestrates what the platform already has.** All analysis goes through the 11 tools in `gov_platform/tools.py`. The agent cannot see the hidden ground-truth labels and can only estimate precision and recall from QA samples and appeal outcomes.
- **Conclusions must cite evidence.** Every tool result carries a `ref_id`, and the `Validator` checks every ID that appears in a card. If the LLM engine cites an ID that does not exist, the card is rejected and resubmitted once; if it fails again, it is marked as failing validation and escalated.
- **Writes are drafts only.** `draft_change` grades a change by reach and reversibility (low: one person confirms; medium: strategy and operations both confirm; high: suggestion only) and writes it to `drafts/`. Nothing takes effect.
- **Escalation rules are hard-coded.** Insufficient sample, top creator, missing data, conflicting metric definitions. They do not depend on the model remembering them.
- **Global by design.** One shared core with the market as a parameter. Small markets (fewer than 150 sessions a day) are handled more conservatively by default, and evaluation is broken down by market.
- **Observable.** Each run writes a trace to `traces/`: tool calls, arguments, result summaries, guardrail decisions, tokens and cost.

### Two engines

| Engine | What it is | When to use it |
|---|---|---|
| `rules` | A deterministic playbook executor: calls tools in the fixed playbook order and classifies the main cause with hard-coded rules | Offline demos, regression baseline, and the referee the LLM engine is compared against |
| `llm` | A Claude (`claude-opus-5-5`) tool-use loop: the playbook is the system prompt, the platform tools are the tools, and the card must be submitted through a strict `submit_card` call | The real conversational experience; needs `ANTHROPIC_API_KEY` |

Both engines share the tool layer, the validation layer, the guardrails (insufficient sample, top creator or missing data forces escalation), the trace format and the evaluation scripts. This is the PRD's "AI / rules / human" decision framework in code: steps the playbook can state clearly run as deterministic code, fuzzy intent understanding and narration go to the LLM, and high-impact decisions stay with people.

## Planted problems

The synthetic world is generated by `data/generate.py`. Each session carries a `guild_id` (51 guilds; about 55% of sessions belong to one), so attribution can drill down to guild level. Each guild has a daily health score, and penalties include a ladder of financial actions (delayed settlement, frozen earnings, gifts disabled).

| # | Problem | Where | Who should find it |
|---|---|---|---|
| P1 | After a model upgrade the scores shift upward and a fixed threshold produces false positives | scam_fraud, C-006 on 2026-10-13, S-102 | Attribution and health check |
| P2 | Adversarial evasion lowers recall | BR gambling, from 2026-10-08, S-115 | Attribution (recent decline) and health check |
| P3 | Two strategies overlap and penalize twice | S-104 / S-121 | Health check |
| P4 | Zombie strategies | S-108 (depends on the retired feature C-007), S-119 | Health check |
| P5 | Trap: penalties rose only because traffic rose | ID, 2026-10-03/04, +45% | Attribution |
| P6 | A policy update with a matching strategy change (expected) | GB hate_harassment, C-003 → C-004, S-112 v3 | Attribution (not an anomaly) |
| P7 | A new strategy goes live | ID minor_safety, S-126, C-005 | Attribution |
| P8 | A wrongful penalty on a top creator | US, 2026-10-15, S-102 | Case evidence pack and escalation |
| P9 | One guild concentrates spam, with no strategy or model change | BR spam_bot, G-BR-002, from 2026-10-13 | Attribution: drill down to the guild and hand over to guild governance instead of changing the strategy |
| P10 | Guild health score: G-BR-002 falls into the "warning" tier because of real violations; a US guild is docked unfairly because of the S-102 drift | Daily guild health score table | Attribution: real violation or unfair deduction; health check: list of tier crossings |
| P11 | Financial actions: S-114 / S-129 freeze earnings and S-125 delays settlement; S-129 is affected by the same model drift as S-102 | Penalty table, `financial_action` / `frozen_amount` | The attribution card gives the frozen amount and an unfreeze suggestion; the draft must notify settlement |

## Running it

Questions to the agent are written in Chinese; the English meaning is in the comments.

```bash
pip install -r requirements.txt
python data/generate.py                      # ~10 s, generates 100,000 sessions
python -m agent.run -q "美国昨天误杀申诉涨了，帮我看看"   # attribution from the command line (rules engine, offline): "US false-positive appeals rose yesterday, take a look"
python -m agent.run --health                 # strategy health check
python -m agent.run --case LS-0101617        # case evidence pack (wrongful penalty on a top creator; ids in data/out/_embedded_problems.json)
python eval/run_eval.py --engine rules       # gold-set evaluation → reports/eval_results_rules.md
python eval/run_eval.py --engine rules --sweep   # false-alert rate over the full sweep → eval/sweep_rules.json
streamlit run app/app.py                     # interface
```

```bash
export ANTHROPIC_API_KEY=...
python -m agent.run -q "美国昨天误杀申诉涨了" --engine llm
python eval/run_eval.py --engine llm --repeats 5    # runs each input 5 times to check consistency; records tokens and cost
```

`make check` runs the grader tests, replays the reference solver, verifies the test-set checksums and confirms the demo page can be rebuilt from its sources.

A 5-minute demo script is in the [Chinese README](README.zh-CN.md).

## Evidence and weights

- **Per-task records of the current version:** [reports/runs/4b_current/](reports/runs/4b_current/). One row per test task with the full transcript and the grader's checks, for the untrained base model and both fine-tuned seeds, plus training logs and the commit the pod ran.
- **Adapters:** [DekunSun/live-governance-agent-qwen3-4b-lora](https://huggingface.co/DekunSun/live-governance-agent-qwen3-4b-lora) on Hugging Face, folders `seed1/` and `seed2/`, LoRA r=16 on `Qwen/Qwen3-4B`.
- **Frontier API baselines:** [reports/external/](reports/external/), per-task records for Claude Sonnet 5.5 (zero-shot and 4-shot) and Qwen3.5-397B.
- **Trace audit:** [reports/trace_audit/](reports/trace_audit/README.md). Per-episode checks on both seeds and on the 831 demonstrations, with the counts in `audit.json`.
- **Grader audit:** [reports/verifier_audit/](reports/verifier_audit/). The pre-registration, the probe results, the v1 and candidate-v2 verdict for all 970 (task, run) pairs, the 100-item sample, the 30-item core subset the reviewer labels, and the labelling page.
- **Not available:** per-task records and adapters of the October small-model runs were kept on a session disk and lost. The numbers of those runs are in the report; the December re-run is the public evidence for the current version.

## Repository layout

```
live-governance-agent/
  data/generate.py          synthetic data and the 11 planted problems (see the file header)
  data/out/                 generated tables (sessions / hit_logs / appeals / qa_samples / metrics / strategies / change_log)
  gov_platform/tools.py     simulated platform tools (10 read tools and 1 write tool that only produces drafts), JSON schema, results carry a ref_id
  gov_platform/validator.py validation layer: every strategy / change / metric / session id the agent cites must exist
  agent/playbooks/          the attribution and health-check playbooks (both documentation and the LLM system prompt)
  agent/run.py              two engines (rules / llm), guardrails (hard-coded escalation rules), full trace
  app/app.py                Streamlit chat interface: cards, evidence, "open in platform", expandable trace
  eval/golden_set.json      37 gold scenarios and the expected health-check findings
  eval/run_eval.py          evaluation: accuracy, hallucination, traps, metric definitions, consistency, small-market escalation, health-check false and missed alerts, cost and latency, full-sweep false-alert rate
  reports/eval_report.en.md evaluation summary (English); eval_report.md is the full report (Chinese)
  reports/runs/4b_current/  per-task records of the December re-run of the current version (two seeds and the untrained base)
  reports/runs/4b_demo_fix/ per-task records of the follow-up run with fixed demonstrations (a negative result)
  reports/external/         per-task records of the frontier API baselines
  reports/verifier_audit/   grader calibration study: pre-registration, probe results, sample, labelling page, v1 and v2 verdicts
  reports/trace_audit/      trace audit of the current version: where the failures are, what the notes and calls show, proposed changes
  eval/trace_audit.py       the checks behind it, run on the model's episodes and on the demonstrations
  eval/verifier_probes.py   scripted probes of the grader: what passes without doing the work
  eval/verifier_sample.py   draws the pre-registered sample (eval/verifier_core.py: the 30-item core subset); eval/verifier_second_rater.py is the automated second rater
  reports/posttrain_report.en.md  post-training summary (English); posttrain_report.md is the full report (Chinese): baselines, harness v1/v2, SFT, added data, 8B, GRPO over three seeds, demonstration fixes for Policy-to-Strategy, controls, external API baselines
  demo/                     sources for the partner demo page and the flow animation (see demo/README.md); feedback_to_tasks.py turns partner feedback into new tasks to label
  docs/program-brief.en.md  the post-training work as a program: stages, decisions, budget, what went wrong
  docs/diagrams/            sources of the charts and diagrams in docs/images/
  docs/PRD.en.md            PRD summary (English)
  docs/PRD.md               full PRD, v3.5 (Chinese)
  docs/technical-one-pager.en.md  technical summary (English)
  docs/technical-one-pager.md   PRD appendix, engineering view (Chinese): evaluation, agent architecture, model knowledge and prompts, gated online learning
  docs/simulated-*.md       plain-language notes on the simulated strategy library and data (Chinese)
  posttrain/                post-training prototype: multi-world environment, tasks, grader, LoRA SFT, GRPO and evaluation
  posttrain/grader_v2.py    candidate amendments to the grader, each switchable; the v1 grader in harness.py is unchanged
  posttrain/gpu/            pod job and controller for the GPU runs (Runpod), upload of adapters to Hugging Face
  tests/test_llm_mock.py    tests the Claude tool-use loop with a fake client (the validator catches a hallucinated id and asks for a resubmission)
  tests/test_grader.py      unit tests that lock the grader's existing rules (rules may be added, not changed)
  Makefile                  make check
  eval/external/            directory for an external validation set (template in docs/external-validation-template.md; real labels are not committed)
```

The directory is named `gov_platform/` because `platform` is a Python standard-library module and would be shadowed.
