# Program brief: how the post-training work was run

This page describes the project as a program: the question at each stage, what was changed, what the data said,
and what was decided. The technical detail is in the [post-training report](../reports/posttrain_report.en.md).
All data is synthetic.

## In one paragraph

Goal: find out whether a small open model can do tool-based anomaly attribution on a governance platform to the
platform's own standard, and which lever gets it there. Setup: synthetic worlds with planted problems, a rule
engine that writes reference answers and demonstrations, and a deterministic grader used both as the exam and as
the RL reward. Result: a fine-tuned 4B model passes 94–96% of 194 held-out attribution tasks and 91–98% of 150
policy-to-strategy tasks; an untrained 4B model passes 3.6%; frontier API models without training pass 61–81% on
the same harness and grader. Cost: about US$36 of GPU and US$13 of API over more than a dozen GPU runs; the main work took about a week.

## The working rule

One change per stage, a written question before the run, and a gate that decides the next step. A difference
smaller than 10 tasks between two single runs is not treated as a result, because the same configuration varied
by up to 21 tasks across runs.

## Stages and decisions

| # | Question before the run | The one change | Result | Decision |
|---|---|---|---|---|
| 1 | Does the loop run end to end at all? | 0.6B on CPU, harness v1, 73 tasks | 0% untrained, 48% after SFT | The chain works. Most untrained failures are format and argument errors, so fix the harness before training more |
| 2 | How much is harness, how much is model? | Harness v2 (lenient parsing, argument normalisation, submit gate), same model and grader | 0% → 5% untrained | Harness fixes remove interaction errors but not judgement errors. Move to GPU and larger models |
| 3 | Is model size the lever? | 4B and 8B untrained, 194 tasks | 3.6% both | No. Train the 4B |
| 4 | Does SFT hold across seeds? | LoRA SFT, 374 demonstrations, 3 seeds | 79–85% | Yes. Two categories fail on every seed (recall drop 0–1 of 11, one phrasing of model drift) |
| 5 | Does RL fix the weak categories? | GRPO on top of SFT seed 1 | 162 → 158, no gain | No. Diagnosis: most sampled tasks were already solved, so few groups carried signal; the weak category had 9 training tasks |
| 6 | Is it a data problem? | Oversample the two weak categories, 374 → 831 demonstrations | 92–94%; recall drop 11 of 11 | Yes. Demonstrations were the lever |
| 7 | Would 8B be worth it now? | Same data, 8B | 96.4%, 4 tasks above 4B | Stay on 4B: the gain is inside run-to-run variation and the model is twice as large to serve |
| 8 | Does a redesigned RL stage help? | GRPO v2 (curriculum on 20–60% pass-rate tasks, PPO clip + KL, probe early stop), 3 seeds | Attribution +4 / +1 / 0 tasks; policy-to-strategy +3 / +7 / +17 | Small and positive. RL stays last in the order of work |
| 9 | Why does policy-to-strategy stall at 69%? | Rewrite the demonstrations' reasoning to list constraints and compare candidate thresholds | 69% → 89–95% | The model had been copying a number without the rule behind it |
| 10 | Does the new data hurt attribution? | Two controls: attribution-only training; 2 epochs on the mix | Attribution-only 177 / 181; 2 epochs 182 / 186 | No systematic interference. 2 epochs on the mix becomes the current version |
| 11 | How far is "just use a large model"? | Frontier API models, same harness and grader, zero-shot and 4-shot | 61%, 79%, 81% | Frontier models reason well and lack the platform's conventions; 4 demonstrations move errors around but do not close the gap |
| 12 | Is the grader itself right? | Read 40 failed frontier answers | About half were defensible answers | The grader is too narrow in places. Opened the verifier study below |

## What decided the order of work

Return on effort differed by roughly an order of magnitude between levers: harness fixes cost hours and no GPU;
demonstration fixes cost one training run each (under US$1) and moved the score by 10–30 points; RL cost the most
(US$6.5 for three seeds) and moved it by 1–2 points. The [ablation chart](images/results-ablation.png) shows each
data change landing on the category it targeted and leaving the control category flat.

## Release criteria used in the design

Defined in the PRD and the technical summary, and applied to every stage above:

- Zero tolerance for invented identifiers (0 in every trained run).
- Gate on the median over seeds, not on a single run.
- No category may regress beyond a threshold, even when the total rises.
- Every bad case that led to a data or harness change becomes a regression task.
- A new version runs in shadow before it is shown to users.

## Budget and schedule

| Item | Spend | Note |
|---|---|---|
| GPU, more than a dozen runs | About US$36 | US$26 in the report, about US$6 of later runs including two lost 14B runs, US$2 for the December re-run, US$2 for the demonstration-fix run. One training run is about an hour and under US$1 |
| Of which avoidable | About US$3 | Two failed pod runs, one pod idling behind a usage limit, one early stop |
| Frontier API baselines | About US$13 | Against a US$25 budget |
| Calendar time | About a week for stages 1–12 | 2026-10-17 to 2026-10-23 |

## What went wrong, and the process change each time

| What happened | Cost | Change |
|---|---|---|
| A control script terminated a pod before the results were checked | One lost run | The script terminates only after every listed file is downloaded |
| A pod idled while the controlling session was paused | 1 h 43 min of GPU | Pods delete themselves after a grace period |
| Results of two runs of a 14B model were lost when pods self-deleted during a pause | Two lost runs; the 14B point was dropped | Longer grace period; reminders scheduled independently of the waiting process |
| Per-task records and adapters of the small-model runs were kept only on a session disk and were lost | The headline number had no public per-task evidence | December re-run: records are committed under `reports/runs/`, adapters are uploaded from the pod to a public model repository |
| The cloud provider retired its API version | A few blocked hours | Controller moved to the new API |

## Open items (December)

1. **Evidence re-run (done, 2026-12-07).** The current version was retrained on two seeds so that per-task records
   and adapters are public: 184 and 187 of 194 attribution tasks (report: 182 and 186) and 147 and 147 of 150
   policy-to-strategy tasks (report: 147 and 136). Seed 2's policy-to-strategy score is 11 tasks above the October
   run; that class was already described as unstable, so this is one more sample of the spread, not a gain.
   Records: [reports/runs/4b_current/](../reports/runs/4b_current/). Cost US$1.99, 3 h 13 min.
2. **Verifier calibration study.** [Pre-registered](../reports/verifier_audit/PREREGISTRATION.md): a blind human
   review of graded answers to measure false rejects and false accepts of the grader, four candidate
   amendments judged against those labels, and scripted probes of what can pass without doing the work. The
   sample of 100 is drawn. The reviewer labels a core subset of 30 (amended on 2026-12-08, before any label was
   recorded, to fit the reviewer's time: enough to decide each amendment, too few for precise error rates);
   labelling is in progress. First probe results: a constant answer passes 48 of 194 tasks, a policy that reads only the question passes 54, and a
   correct cause submitted with every identifier on the platform passes all 194.
3. **Reward experiment.** GRPO from the same published adapter with the current reward and with the amended one,
   compared on pass rate and on two exploit indicators. Run only if the study adopts at least one amendment.

4. **Trace audit and its follow-up run (done, 2026-12-07).** A step-by-step reading of both seeds
   ([report](../reports/trace_audit/README.md)) puts all 17 remaining failures in one task family and points at
   the demonstrations and the reference path: notes that label a number with a different test from the one that
   decides, and a reference that uses 13 of 14 allowed calls. The follow-up regenerated the demonstrations with
   those two things fixed and retrained two seeds, with the reading rule written down first. Result: no support.
   The weak family went from 6 and 9 of 16 to 8 and 7. The contradictory notes disappeared from the model's
   episodes and so did the early stops, but the same episodes then failed further down. Decision: keep the
   December version. The remaining lever is the environment, which does not show the quantity the reference
   decides on; that needs a new harness version and a re-run of the baselines, and has not been started.

## What a real deployment would add

The prototype removes the hard dependencies on purpose. With real data the program would need: a frozen snapshot
of platform data per evaluation world, reference answers adjudicated by policy owners rather than a rule engine,
a labelling budget for the weekly calibration set, an evaluation platform that can replay tool calls, and a
compute reservation for weekly retraining. The PRD lists each dependency with the step it blocks.
