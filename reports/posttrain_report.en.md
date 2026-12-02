# Post-training report summary

**English summary** · [中文（完整版）](posttrain_report.md)

This page condenses the full post-training report, which is written in Chinese and has 17 sections; where the two differ, the full report is authoritative. It covers the overview (section 0) and the external model baselines (section 17).

**Status.** All experiments are complete: plan A (0.6B), plan B stages B0 / B1 / B2, SFT with added data, an 8B control, GRPO v2 over three seeds, the fix to the Policy-to-Strategy (P2S) demonstrations and a phrasing experiment, two controls, and external API baselines. The current version is the 4B model trained on mixed attribution and P2S demonstrations for 2 epochs. All data is synthetic and decoding is greedy.

Terms: *attribution* tasks ask why a metric changed; *P2S* tasks turn a policy text into a strategy change that can be backtested. A task passes only if all 8 grader checks are correct. The *harness* is the layer between agent and environment: parsing, argument normalization, the submission gate and the call budget.

## 1. Summary

1. **What was built.** A read-only conversational agent on a synthetic governance platform. The model queries, drills down and attributes through read-only tools and outputs a conclusion card with evidence IDs. Format, arguments, ID validation and escalation rules sit in the harness and guardrails; only "choose the main cause given the evidence" is left to the model. The whole chain was run end to end, changing one thing at each step: synthetic world → automatic tasks → deterministic grading → rule-engine demonstrations → SFT → GRPO → evaluation, across three model sizes (0.6B, 4B, 8B) and more than ten GPU runs.

2. **Results (synthetic data).**

   | Item | Result | Note |
   |---|---|---|
   | Rule engine | All gold-set tasks correct, 0 hallucinations | Teacher and answer key |
   | 4B, no training | Attribution 3.6%, strategy adjustment 16% | 7 cause classes were never right |
   | 4B, fine-tuned (current version) | Attribution 94–96%, strategy adjustment 91–98%, 0 hallucinations, about 18 seconds per task | 194 + 150 tasks, two seeds, LoRA for 2 epochs on mixed demonstrations |
   | 8B, same data | Attribution 96% | Only 4 more tasks |
   | GRPO v2, 3 seeds | Attribution +4 / +1 / 0 tasks, strategy adjustment +3 / +7 / +17 tasks | Much smaller gain than changing demonstrations |
   | Frontier models, no training (API baselines) | Attribution: Qwen3.5-397B zero-shot 61%; Claude Sonnet 5.5 zero-shot 79% and few-shot 81%; 0 hallucinations | Same harness and grader; the gap is in escalation conventions, procedural rules and turn discipline, not tool use |
   | Cost | About US$26 of GPU in total; one training run takes about 1 hour and costs under US$1 | Includes three wasted runs and one stopped early, about US$3 |

3. **Conclusions.** Fix the harness first, then the demonstrations, and RL last; the three differ by about an order of magnitude in return for effort. A 4B model is enough. A single run varies by about ±8 tasks, mostly from the 16-task "false-positive rate rose" category, so gates use the median over seeds. The evaluation environment (tools, tasks, grader) is itself reusable on the model side.

4. **Not solved.** Scores measure only agreement with the rule engine, and validation on real data is a gate before launch. Attribution in the "false-positive rate rose" category varies a lot and needs more test tasks. On phrasings unseen in training, the "create new or change existing" judgement differs by seed. The RL probe set has to grow to at least 96 tasks before it can select a final version.

## 2. Results at a glance

| Stage | Model | Training | Harness | Test set | Attribution pass | P2S pass | Cost |
|---|---|---|---|---|---|---|---|
| A baseline | 0.6B | None | v1 | 73 tasks | 0/73 (0%) | 2/56 | CPU |
| A baseline | 0.6B | None | v2 | 73 tasks | 4/73 (5%) | 6/56 | CPU |
| A | 0.6B | SFT (v1 demonstrations, 2 epochs) | v1 | 73 tasks | 35/73 (48%) | n/a | CPU |
| B0 | 4B | None | v2 | 194 tasks | 7/194 (3.6%) | 24/150 (16%) | $0.3 |
| B0 | 8B | None | v2 | 194 tasks | 7/194 (3.6%) | 61/150 (41%) | same run |
| B1 | 4B | SFT (v2 demonstrations, 1 epoch), 3 seeds | v2.1 | 194 tasks | 79–85% | 53–63% | $0.9 |
| B1 re-test | 4B, seed 1 | Same, 384-token cap | v2.1 | 194 tasks | 162/194 (83.5%) | 85/150 (57%) | in B2 |
| B2 | 4B, seed 1 | SFT + GRPO, 9 rounds | v2.1 | 194 tasks | 158/194 (81.4%) | 89/150 (59%) | $1.75 |
| Control | 0.6B | None | v2.1 | 194 tasks | 7/194 (3.6%) | 18/150 (12%) | $0.2 |
| Control | 0.6B, seed 1 | SFT (v2 demonstrations, 1 epoch) | v2.1 | 194 tasks | 146/194 (75.3%) | 85/150 (57%) | same run |
| B1 with added data | 4B | SFT (831 demonstrations, 1 epoch), 2 seeds | v2.1 | 194 tasks | 92–94% | 69% | $1.8 |
| B1 with added data | 8B | Same, 1 seed | v2.1 | 194 tasks | 187/194 (96.4%) | 70% | $0.7 |
| B2 v2 | 4B (added data), 3 RL seeds | SFT + GRPO v2, 10–12 rounds | v2.1 | 194 tasks | Start 180/180/183 → 184/181/183 (mean +1.7 tasks) | Start 99/118/104 → 102/125/121 (mean +9 tasks) | $6.5 |
| P2S demonstrations fixed | 4B, seed 1 | SFT (831 + 153, evidence-based P2S reasoning) | v2.1 | 194 tasks | 191/194 (98.5%) | 134/150 (89%) | $0.6 |
| P2S demonstrations fixed | 4B, seed 2 | Same | v2.1 | 194 tasks | 170/194 (87.6%) | 143/150 (95%) | $0.6 |
| P2S fixed, plus C phrasing | 4B, seed 1 | SFT (831 + 306) | v2.1 | 194 tasks | 175/194 (90.2%) | 145/150 (97%) | $0.7 |
| Control: attribution only | 4B, seeds 1 / 2 | SFT (831, no P2S demonstrations) | v2.1 | 194 tasks | 177 / 181 | 52 / 43 (zero-shot) | $1.1 |
| **Current version** | 4B, seeds 1 / 2 | SFT (831 + 306, 2 epochs) | v2.1 | 194 tasks | **182 / 186 (94–96%)** | **147 / 136 (91–98%)** | $1.6 |
| External baseline | Qwen3.5-397B-A17B (API) | None (zero-shot) | v2.1 | 194 tasks | 119/194 (61.3%) | n/a | $5.2 (API) |
| External baseline | Claude Sonnet 5.5 (API) | None / 4 demonstrations in the prompt | v2.1 | 194 tasks | 154 / 158 (79–81%), main cause correct 89–90% | n/a | $2.5 / $2.8 (API) |
| Reference | Rule engine | n/a | n/a | all | 100% | 100% | n/a |

GPU spend was about $26 in total: about $3 for three wasted runs and one stopped early, $6.5 for the three GRPO v2 seeds, and about $4.3 for the P2S demonstration work, the phrasing experiment and the two controls.

## 3. Nine conclusions

1. **The chain works and is cheap.** Synthetic world → automatic tasks and answers → rule-engine demonstrations → LoRA SFT → deterministic grading takes the 0.6B model from 0% to 48% and the 4B model from 3.6% to 79–85%, consistent over three seeds, at 17 minutes and $0.15 per training run.
2. **Fixing the harness before training is the right order.** Harness v1 → v2 turned failures from all tool interaction into mainly judgement (first errors in attribution 73:0 → 22:47; in P2S 33:21 → 5:45), and v2.1 fixed three more interaction gaps. A harness fix costs a few lines of code; training costs GPU hours.
3. **An untrained model does not find the tasks too hard; it does not know the procedure.** The untrained 4B model averages 0.72 on the checks (it checks traffic first, invents no IDs, gets the format right) but never gets 7 of the 10 cause classes right, and systematically answers "no anomaly" as "model drift". These are concepts of a governance taxonomy that is not in pre-training data, and demonstrations teach them quickly.
4. **The reasoning in a demonstration has to be generated from evidence.** After the first SFT round on 0.6B, teacher-forcing showed 99.8% token agreement but errors exactly at the branch points: template reasoning made the model memorize steps by position. With evidence-based reasoning ("S-102 accounts for 100% of the increase and a model upgrade happened in the same period → check drift"), new phrasings no longer lose points (61% against 31% on 0.6B; 85% against 85% on 4B).
5. **GRPO gives no reliable gain on attribution and a small consistent gain on P2S.** v1 went from 83.5% to 81.4%, within noise. v2 (tasks chosen by pass rate, PPO clipping plus KL, early stopping on a probe, learning rate 5e-6) added +4 / +1 / 0 attribution tasks over three seeds and +3 / +7 / +17 P2S tasks. A run at learning rate 2e-5 damaged the starting point within three rounds. The same money spent on demonstrations returns several times more, so RL goes last.
6. **Adding demonstrations for rare categories fixes the weak spots directly.** With data only and the same model: the recall-drop category went from 0/11 to 11/11, attribution from 85% to 94% (92–94% over two seeds), and P2S from 63% to 69%.
7. **At this scale data quality is worth more than model size.** With the added data, 8B beats 4B by 4 tasks (96.4% against 94.3%). The same 0.6B model goes from 48% to 75% on the same 73 tasks when template reasoning is replaced with evidence-based reasoning and harness v2.1 is used (+27 points); moving the same data from 0.6B to 4B adds 10 points (75% to 85%).
8. **The weak spots are clear and consistent:** the recall-drop (evasion) category at 0–3/11, model drift under the "false-positive rate rose" phrasing at 31%, and P2S tightening tasks that must satisfy three constraints at once at 7–17/54. The first two had few demonstrations (9 and 15), so adding data was cheaper than RL.
9. **Reasoning in demonstrations should state the selection rule, not only the answer.** Rewriting the P2S teacher reasoning as "list the constraints → list the thresholds that satisfy them → take the one with the highest coverage and some margin" took P2S from 69% to 89–97% without touching a single attribution demonstration. Attribution looked less stable afterwards (170–191), but the attribution-only control gives 177 / 181 too: this is the variation of 1-epoch SFT on the 16-task "false-positive rate rose" category, not interference from P2S. **Two epochs on the mixed data hold both**: 182 / 186 on attribution and 147 / 136 on P2S, which is the current version. Differences under 10 attribution tasks in a single run are not treated as conclusions.

## 4. Limits

Tasks, answers and demonstrations all come from the same rule engine, so scores measure agreement with it, not accuracy in the real world. Test worlds and training worlds come from the same generator. The main numbers use greedy decoding; pass@k was run once. External validation needs real tasks labelled by people, which is a gate for the using team to complete before launch. The prototype had no labellers, and this report contains no results on real data.

**Cost and engineering lessons.** Two wasted pod runs (an import path, and a control script that terminated before results were checked) and one session held up by a usage limit while the pod idled for 1 hour 43 minutes cost about $1.5 together. Changes made: the control script terminates only after results are checked, pods delete themselves when finished, and every stage can resume from a checkpoint.

## 5. External model baselines (section 17 of the full report)

The same 194 attribution tasks, harness v2.1 and grader were given to frontier API models without training, to ask how far the trained 4B model is from "just use a large model", and how strict "agreement with the rule engine" is for a strong model that has seen no demonstrations. An adapter (`posttrain/policy_api.py`) maps the harness onto chat APIs with structured tool calls; the harness, test set and grader were not changed. Zero-shot means the harness system prompt only, the same as the small models get. Few-shot adds 4 rule-engine demonstrations from training worlds at the end of the system prompt.

| Model | Training | Attribution pass | Main cause correct | Escalation | Hallucination | Avg. calls | "False-positive rate rose" (16) | Recall drop (11) | Cost for 194 tasks |
|---|---|---|---|---|---|---|---|---|---|
| 4B current version, seeds 1 / 2 | SFT 831 + 306, 2 epochs | 182 / 186 (94–96%) | 94.3% / 96.4% | 96.6% / 98.9% | 0 | About the teacher's 5.2 | 38% / 56% | 11/11 | $0.8 per seed, including training |
| 8B | SFT 831, 1 epoch | 187/194 (96.4%) | 96.4% | 98.9% | 0 | About the teacher's | 75% | 10/11 | $0.7, including training |
| Qwen3.5-397B-A17B, zero-shot | None | 119/194 (61.3%) | 76.8% | 78.7% (140/178) | 0 (18 tasks not submitted) | 9.1 | 9/16 (56%) | 10/11 (91%) | $5.2 |
| Claude Sonnet 5.5, zero-shot | None | 154/194 (79.4%) | 89.2% | 79.2% (141/178) | 0 | 4.2 | 7/16 (44%) | 11/11 | $2.55 (list-price estimate, batch discount) |
| Claude Sonnet 5.5, 4 demonstrations | None | 158/194 (81.4%) | 89.7% | 83.1% (148/178) | 0 | 4.5 | 4/16 (25%) | 7/11 | $2.82 (same basis) |
| Rule engine (teacher) | n/a | 194/194 | 100% | 100% | 0 | 5.2 | 100% | 100% | n/a |

**Qwen3.5-397B, zero-shot.** The interaction layer is not a problem: 2 format errors, 0 gate rejections, 0 hallucinations, and traffic checked first on all 194 tasks. The 75 failures split into right cause with wrong escalation (29), wrong cause (27), ran out of turns without submitting (18) and a missing ID (1). The weakest categories are procedural rules, not reasoning: guild health score 2/16, clarification 8/16, traffic-driven 4/9. A manual review of 20 failed tasks found 10 model errors, 7 cases where the model's conclusion was defensible but differed from the rule engine's procedure or enum, and 3 on the border.

**Claude Sonnet 5.5, zero-shot.** Over 1,008 requests there were 0 hallucinations and 0 gate rejections, and traffic was checked first on all 194 tasks. The 40 failures split into guild health-score questions answered with "needs clarification" (13: the question has no date, and the prompt says to clarify when a date is missing, but these questions do not need one), right cause with wrong escalation (19, of which 13 depend on sampling), and wrong cause elsewhere (8). In the "false-positive rate rose" category (7/16) the rule engine uses a 7-day cumulative standard that the prompt does not state. Scoring the 13 sampling-dependent escalation cases on the model's own evidence gives 167/194 (86.1%) zero-shot and 171/194 (88.1%) few-shot.

**Claude Sonnet 5.5, 4 demonstrations.** Only 4 more tasks pass (158 against 154), and the errors move: "penalties rose" goes from 79/94 to 86/94, but recall drop falls from 11/11 to 7/11 and the "false-positive rate rose" phrasing from 7/16 to 4/16. The demonstrations changed procedure, not judgement. They always sample `n=15` and the model copied that (85 of 93 sampling calls, against `n=5` in 96 of 98 zero-shot), so top creators were sampled in 25 tasks instead of 10 and more tasks were escalated. They also taught the guild-concentration escalation rule (1 miss against 6). A manual review of 20 failed tasks across the two Sonnet runs found 8 model errors, 10 differences of convention and 2 on the border.

**Reading.** Without training, the frontier model is 13–17 points below the trained 4B model, but only 4–7 points below on main cause. The gap sits in two conventions: escalation, where 13 tasks per run depend on whether and how much the rule engine samples, and two procedures not written in the prompt (the cumulative standard for "false-positive rate rose", and no date needed for guild health-score questions). Frontier models can use the tools and reason; what they lack is this platform's procedural conventions, and four demonstrations carry over only the conventions they happen to contain, plus details that are not wanted. On the same standard the fine-tuned 4B model costs less than a tenth as much per task, takes 18 seconds, and scores 13–17 points higher. The frontier model is useful on new kinds of question that have no demonstrations (recall drop 11/11 zero-shot) and as an audit of the standard: it exposed two places where the answer key is too narrow.

**Next steps on the standard** (the numbers of this round are not changed): when the only reason to escalate in the answer key is "the sample included a top creator", grade escalation on the model's own sample, or make the top-creator flag a property of the task; add the two missing procedures to the prompt; and give API models few-shot demonstrations in their own structured tool-call format, with the sample size written as a rule.

Total API spend for the two Sonnet runs was about $7 against a budget of $25, estimated from list prices; the Qwen run cost $5.21 for graded tasks ($6.07 charged to the account).
