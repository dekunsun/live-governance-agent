# Verifier calibration study: pre-registration

Written and committed before any item of the confirmatory sample was drawn or labelled. All data is synthetic.

## Why

The deterministic grader (`posttrain/harness.py: grade`, 8 checks) is used twice: as the exam that produces every
reported number, and as the reward in reinforcement learning (reward = share of checks passed, plus 1 for a pass).
An earlier reading of 40 failed tasks from frontier API models (report section 17) found that about half of the
"failures" were defensible answers the grader rejected. That reading was exploratory, done by the author after
seeing the verdicts, and it never measured the opposite error (wrong answers the grader accepts). This study
measures both, on a fresh sample, with labels made blind to the grader.

## Questions

1. False rejects: of the answers grader v1 fails, what share does a human reviewer accept?
2. False accepts: of the answers grader v1 passes, what share does a human reviewer reject?
3. Do four candidate amendments (grader v2, below) move verdicts toward the human ones?
4. What can pass, or earn reward, without doing the work (scripted probes, no labels needed)?

## Candidate amendments (frozen in `posttrain/grader_v2.py` at this commit)

| Rule | v1 behaviour | v2 behaviour |
|---|---|---|
| E1 escalation on own evidence | Must equal the reference answer's flag, which in 132 of 178 applicable tasks depends only on whether the reference's own case sample contained a head host | In those tasks, must equal "a case sample the model itself drew contains a head host" (calls are replayed on the frozen world). Tasks whose reference escalates for a guild-level action or a small sample are unchanged |
| I1 identifier precision | Required identifiers must be present; extra ones cost nothing | At most one identifier beyond the required ones per field |
| T1 traffic first | A traffic query anywhere in the episode | A traffic query among the first two tool calls |
| C1 second planted cause | Only the reference cause | Also a different cause that is planted in this world, overlaps the question's market and the 7 days before its date, is not excluded by a scenario named in the question, and is submitted with that cause's identifiers |

The rule-engine reference answers pass v2 on all 194 tasks (checked at this commit).

## Population and sample

- Population: every (task, run) pair from five runs on the 194 locked attribution tasks: Claude Sonnet 5.5
  zero-shot, Claude Sonnet 5.5 4-shot, Qwen3.5-397B zero-shot, and the fine-tuned Qwen3-4B seeds 1 and 2 from the
  re-run in `reports/runs/4b_current/` (970 pairs).
- Excluded: the 40 pairs read in report section 17 (they shaped the rules).
- Strata, drawn with `random.Random(20261207)` after sorting by (run, task id):
  - A: v1 and v2 disagree (either direction). All of them, capped at 45; if more, 45 are drawn with equal
    numbers per rule as far as possible.
  - B: v1 fails and v2 fails. 30, spread evenly over the first failed check.
  - C: v1 passes and v2 passes. 25, spread evenly over the five runs.
- Target size 100. If the reviewer stops early, items are analysed in the randomised presentation order and the
  achieved size is reported.

## Labels

One human reviewer (the author, who wrote the platform conventions) labels each item blind to: which run produced
it, the v1 verdict, and the v2 verdict. Shown: the question, the system prompt's rules, the reference answer with
its evidence, the model's answer with every tool call and observation.

Per item, three answers:

1. Main cause: acceptable / not acceptable / cannot tell.
2. Escalation decision: acceptable / not acceptable / cannot tell / not applicable.
3. Overall, would you accept this card as the answer to the question: yes / no / cannot tell.

"Acceptable" means: follows from the evidence the model gathered and does not break a rule that is written in the
system prompt. A convention that only the rule engine knows is not a reason to reject.

A second, automated rater (Claude Sonnet 5.5, same instructions, same blinding) labels the same items. It is
reported as inter-rater agreement only; human labels decide every outcome below.

## Measures

- False-reject rate of v1 = share of v1-failed items the human accepts overall; false-accept rate of v1 = share of
  v1-passed items the human rejects. Each is estimated per stratum and then weighted by stratum size in the
  population, with a 95% bootstrap interval. "Cannot tell" items are reported and left out of rates.
- The same two rates for v2, and Cohen's kappa of each grader against the human label.
- Per rule: number of labelled items whose verdict the rule changes, and the share of those changes that agree
  with the human label on the affected check (E1: escalation; C1: main cause; I1 and T1: overall).

## Decisions fixed in advance

- A rule is adopted if it changes at least 5 labelled items and at least 80% of its changes agree with the human
  label. A rule that changes fewer than 5 labelled items is reported as "not enough evidence" and not adopted.
- Adopted rules form grader v2. Every recorded run is then re-scored; v1 and v2 pass counts are shown side by
  side. Existing reports keep their v1 numbers.
- Reward experiment (separate, later): GRPO from the same published adapter with v1 reward and with v2 reward,
  compared on v2 pass rate and on two exploit indicators (mean extra identifiers per submission; share of
  escalation flags not supported by the model's own sample). It is run only if at least one rule is adopted.

## What this study cannot show

- One human reviewer, who is also the author of the conventions. Agreement with a second human is not measured.
- All worlds are synthetic and share one generator; a rule that is right here may be wrong on real data.
- The sample covers answers from five runs. A policy trained against v2 could find holes none of these runs
  touched; the scripted probes in `eval/verifier_probes.py` cover only the holes we thought of.
