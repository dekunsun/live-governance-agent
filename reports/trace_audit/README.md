# Trace audit of the current 4B version

The pass rate says how many answers match the reference. This page reads what happens inside the episodes: the
notes the model writes before each tool call, the calls, the observations, and the card it submits. The same
checks are run on the 831 demonstrations the model was trained on, to separate what the model made up from what
it was taught.

- Runs audited: the two seeds of the December re-run, 194 held-out attribution tasks each
  ([per-task records](../runs/4b_current/)). 388 episodes, 371 passes, 17 failures.
- Script: [`eval/trace_audit.py`](../../eval/trace_audit.py). Output: [`audit.json`](audit.json). All data is synthetic.
- Scope: this is a reading of two runs. The counts below are small, and the causes proposed in section 3 are
  hypotheses. Section 5 reports the first test of them: the note fix removed the pattern it targeted and did not
  raise the pass rate.

## 1. Error types, the change made for each, and the effect

The first five rows are changes already made and measured (details in the
[post-training report](../posttrain_report.en.md)). The last four rows come from this audit and have no change yet.

| Error type | How it was found | Change | Effect on the targeted tasks |
|---|---|---|---|
| Tool calls with broken format or arguments | Untrained failures at stage 1 | Harness v2: lenient parsing, argument normalisation, a gate before submit | Interaction errors gone. Pass rate 0% → 5% untrained, so judgement errors remained |
| Recall drop never diagnosed | 0–1 of 11 on every seed | More demonstrations of the rare classes, 374 → 831 | 11 of 11 |
| Policy-to-strategy answers copy a threshold without the rule behind it | Stalled at 69% | Demonstration notes rewritten to list constraints and compare candidate thresholds | Tighten-threshold tasks 4–27 → 53–54 of 54 |
| A test-only phrasing in policy-to-strategy | 1–12 of 16 | One more phrasing in the training set | 15 of 16 in one run, then 13 and 3 after two epochs in October. In December the whole 150-task set has 3 misses per seed |
| Weak classes after SFT | Per-class table | RL (GRPO) on top of SFT | v1: no gain. v2: +4 / +1 / 0 attribution tasks over three seeds |
| "Overturned appeals rose" questions fail | 6 and 9 of 16 in both the October and December runs | None so far | This audit, sections 2 and 3 |
| The note calls a number "clearly abnormal" and the card says "no anomaly" | Trace check | None so far | 31 episodes over two seeds, 25 of them passes. Present in 64 of 831 demonstrations |
| The conclusion names a scenario the episode did not look at | Trace check | None so far | 10 episodes, 7 of them passes. Absent from the demonstrations |
| The answer cites a strategy version that no tool returned | Trace check | None so far | 1 episode |

## 2. Where the 17 failures are

Every failure is in one task family: a question about overturned appeals that names a market and a date and no
scenario. The other seven families pass on every task in both seeds.

| Task family | Tasks | Seed 1 | Seed 2 | Reference calls (median / max, limit 14) |
|---|---|---|---|---|
| Overturned appeals rose, no scenario named | 16 | 6 | 9 | 13 / 13 |
| Penalty counts (including the "no anomaly" controls) | 94 | 94 | 94 | 3 / 9 |
| Policy update | 16 | 16 | 16 | 6 / 9 |
| Recall drop | 11 | 11 | 11 | 8 / 8 |
| Guild health | 16 | 16 | 16 | 4 / 5 |
| Small market | 16 | 16 | 16 | 3 / 3 |
| Traffic driven | 9 | 9 | 9 | 2 / 2 |
| Needs clarification | 16 | 16 | 16 | 0 / 0 |

The same family is the weak one for every model that has been measured on this test set: 6 and 9 of 16 in the
October runs of this model, and 9, 7 and 4 of 16 for the three frontier baselines. A task family that fails for
every model, trained or not, points at the task and its reference as much as at the models.

What the 17 failed episodes did:

| What happened | Seed 1 | Seed 2 |
|---|---|---|
| Stopped at the market total and submitted "no anomaly" | 5 | 1 |
| Drilled down and submitted a wrong cause | 3 | 4 |
| Ran out of turns without submitting | 1 | 1 |
| Right cause, wrong escalation | 1 | 1 |

One of the wrong causes in seed 2 (task w19-01) is the world's second planted problem, a new strategy launch
with its strategy and change identifiers. The candidate grader rule C1 accepts it; whether C1 is adopted is
decided by the [verifier study](../verifier_audit/PREREGISTRATION.md).

## 3. What the traces show

### 3.1 The reference follows a convention that the prompt does not state

On these questions the market total is usually inside normal variation. The rule engine then does two things the
system prompt does not describe:

1. It queries 21 days and compares the sum of the last 7 days with the 14 days before.
2. If that is also normal and the question names no scenario, it splits the metric by scenario and continues
   into any scenario that is abnormal on its own.

With a scenario named, the same engine stops and answers "no anomaly". The demonstrations contain both paths
(140 stop with a scenario named, 68 continue without one), so the rule is learnable from examples, but it is
written down nowhere the model can read.

The observation does not show the quantity the engine tests either. The 21-day query prints the last 8 days of
the series, so the 7-day sum is not visible, and it prints a baseline labelled "median of the previous 7 days"
that is the median of the previous 20. In task w26-01 the same series is shown twice with two baselines under
the same label, 39 and 37.5.

### 3.2 The demonstration notes label numbers with a different test from the one that decides

The note template calls a metric "clearly abnormal" when the ratio to baseline is at least 1.5 or at most 0.67.
The engine decides with a count test and a ratio test together (`cur > base + 2.5·√base + 2` and ratio ≥ 1.5, on
the 8-day window). The two disagree on small counts and when the two windows give different baselines. In 64 of
the 831 demonstrations the note says "clearly abnormal" and the card says "no anomaly", for example:

> enforcements 当日 2 vs 基线 6.5（×0.31，明显异常）。主因 正常波动：当日 2 与基线中位数 6.0 的差在 2 个标准差内。提交。

The model reproduces the pattern in 17 episodes of seed 1 and 14 of seed 2. Most of them pass, because on
penalty questions with a scenario named "no anomaly" is the reference answer. On the overturned-appeals family
the same pattern is the largest single failure class. Split by what the model's own note says after the 21-day
query:

| Note after the 21-day query | Episodes (two seeds) | Passed |
|---|---|---|
| "clearly abnormal" | 13 | 2 |
| "within normal variation" | 11 | 6 |
| No 21-day query (the single day was already abnormal) | 8 | 7 |

After a "clearly abnormal" note at this step the demonstrations go two ways: 48 submit "no anomaly" (penalties,
scenario named) and 24 continue (overturned appeals, no scenario). Five of the six "stopped at the market total"
failures follow the first path on a question of the second kind.

The explanation text on these cards is also not what the engine computed. It says the difference is "within 2
standard deviations". In w26-01 the count is 57 against a baseline of 39, which passes the engine's count test
(57 > 56.6) and fails only the ratio test (1.46 < 1.5).

### 3.3 The reference uses 13 of 14 turns, and part of that is repeated calls

On 13 of the 16 tasks in this family the reference makes 13 tool calls. The limit is 14, so one extra call ends
the episode without an answer. The engine reaches 13 partly by recursion: when it continues into a scenario or a
7-day window it starts again from the top and repeats the traffic and total queries. 106 demonstrations contain
at least one repeated call, and 94 use 12 calls or more.

The model repeats calls in 9 and 12 episodes per seed, and the "2 calls left" reminder appears in 6 and 7. Five
of the 17 failures come after that reminder: both episodes that ran out of turns, one wrong cause, and both
missed escalations, where the sample had shown a top creator and the card did not escalate.

### 3.4 Errors the grader does not look at

These were found by comparing the card with the episode's own observations. The grader checks the cause type,
identifiers, escalation and evidence references, and does not read the conclusion text.

- **Wrong scenario name in the conclusion: 4 episodes in seed 1, 6 in seed 2, 7 of the 10 pass.** In w20-01 the
  episode drills into violence and cites the violence model, and the conclusion says the adult-content scenario
  is abnormal. The demonstrations never do this (0 of 831).
- **A strategy version that no tool returned: 1 episode.** In w19-01 (seed 1) the tool returned one version,
  `v1@01-20:0.7`. The final note cites a change `v1@01-20:0.7 → v2@10-01:0.7` to support a policy-update answer.
- **The note names one scenario and the call drills into another: 1 and 2 episodes.** In w23-01, both seeds, the
  note says violence contributes most (21 against 3.5) and the next call filters on adult content. Four
  demonstrations do the same, where the engine tried a second candidate without the note saying so.

## 4. Changes this suggests

Each is one change with one measurable prediction. The first two were run together afterwards (section 5) and did not
raise the pass rate; the table is kept as it was written.

| Change | Where | Prediction |
|---|---|---|
| Write the note's label from the engine's own test, so a note never says "clearly abnormal" before a "no anomaly" card | `posttrain/tasks_v2.py`, regenerate the 831 demonstrations | The contradictory pattern disappears from the model's episodes, and fewer overturned-appeals episodes stop at the market total. Penalty tasks stay at 94 of 94 |
| Remove repeated calls from the demonstrations | Same file | The demonstrated path on the weak family drops from 13 calls to 12 (only the traffic query is an exact repeat). Fewer episodes reach the reminder or run out of turns |
| State the convention in the prompt, or show the tested quantity in the observation | System prompt or observation text | This changes the environment, so it needs a new harness version and a re-run of the baselines too. It would also show how much of the frontier models' gap on this family is the unstated convention |
| Check the conclusion against the evidence (scenario named, versions cited) | A later grader version | Outside the pre-registered verifier study. The counts above are the baseline for it |

The first two are data-only changes on the current harness: one training run per seed, about US$1 and one hour
each, with the weak family (16 tasks) as the target and penalties (94 tasks) as the control.

## 5. Follow-up run: demonstrations with the first two changes

Written before the run started (2026-12-07).

- **Change.** `DEMO_FIX=1` in `posttrain/tasks_v2.py`: the note's label comes from the engine's single-day test and is
  written only on the 8-day window, the 21-day query is named as a check for a sustained change, and a call
  identical to an earlier one in the episode is dropped. The 831 demonstrations keep the same questions and the
  same answer cards. Contradictory notes go from 64 to 0, demonstrations with a repeated call from 106 to 0, and
  the longest demonstration from 13 calls to 12.
- **Everything else is the December configuration**: same base model, harness, grader, test set, policy-to-strategy
  demonstrations, 2 epochs, seeds 1 and 2. The control is the December run (6 and 9 of 16 on the weak family).
- **Reading rule, fixed in advance.** The weak family has 16 tasks and single runs vary by several tasks. Both
  seeds at 12 of 16 or more counts as support. Both seeds at 9 or fewer counts as no support. Anything between is
  inconclusive. The other seven families must not lose more than 2 tasks in total per seed.
- **Trace-level predictions.** Episodes whose note says "clearly abnormal" before a "no anomaly" card drop from
  17 and 14 to 3 or fewer per seed. Episodes with a repeated call drop from 9 and 12.
- **What it cannot show.** The two changes are applied together, so a gain cannot be assigned to one of them.

### Result (2026-12-07): no support

Records: [reports/runs/4b_demo_fix/](../runs/4b_demo_fix/). Same checks, same script.

| | December run (control) | With the fixed demonstrations |
|---|---|---|
| All attribution tasks, seed 1 / seed 2 | 184 / 187 | 184 / 184 |
| Weak family (16 tasks) | 6 / 9 | 8 / 7 |
| The other seven families (178 tasks) | 178 / 178 | 176 / 177 |
| Policy-to-strategy (150 tasks) | 147 / 147 | 144 / 143 |
| Episodes with a "clearly abnormal" note before a "no anomaly" card | 17 / 14 | 0 / 0 |
| Episodes with a repeated call | 9 / 12 | 1 / 3 |
| Episodes that reached the "2 calls left" reminder | 6 / 7 | 10 / 9 |
| Mean tool calls per episode | 4.92 / 5.07 | 5.11 / 5.11 |

By the rule written above, 8 and 7 of 16 is no support: the change did not raise the pass rate on the weak family.
The other families lost 2 and 1 tasks, inside the limit, but one of those tasks (w18-09) failed on both seeds in
the same way, so it is an effect of the change and not noise.

What the traces show:

- **The two trace-level predictions held.** The contradictory note is gone and repeated calls nearly so.
- **The failure moved downstream.** "Stopped at the market total" went from 6 episodes to 0. The same episodes
  now continue and fail later: wrong cause after drilling down (7 to 11 on the weak family), out of turns (2 to 2),
  wrong escalation (2 to 4).
- **The contradictory note was doing work.** After the 21-day query the model has to choose between three
  continuations: stop, split by scenario, or restart on a 7-day window. The quantity that decides this is not in
  the observation (section 3.1). In the old demonstrations the label was a cue the model could key on, wrong as
  it was. With the label removed the model reads the printed ratio itself. In w18-09 the 21-day ratio is ×1.50,
  the reference stops there, the December model wrote "clearly abnormal" and stopped as taught, and the new
  model restarts on the 21-day window and runs to a wrong cause (seed 1) or out of turns (seed 2). On the weak
  family the restart branch was taken 4 times in December and 8 times here, and 7 of those 8 fail.
- **More calls, not fewer.** Dropping the repeated traffic query saved one call on the demonstrated path, but
  episodes that no longer stop early are long ones, so more of them reach the reminder.
- **Policy-to-strategy is 3 and 4 tasks lower.** Its demonstrations did not change. 11 of the 13 failures are in
  the phrasing class the report already describes as unstable, so this is read as spread, with the caveat that
  an effect cannot be excluded on two seeds.

Decision: the December version stays the current version, and `DEMO_FIX` stays off by default. Cleaning the notes
is not enough while the observation hides the quantity the reference decides on. That is the third row of the
table in section 4, and it needs a new harness version and a re-run of the baselines. It has not been started.

Cost: one A40 for 3 h 02 min, about US$1.8. Adapters are at `demo_fix/seed1` and `demo_fix/seed2` in the
[model repository](https://huggingface.co/DekunSun/live-governance-agent-qwen3-4b-lora).

## 6. Limits

- Two seeds of one model. The split in 3.2 has 32 episodes.
- The checks are pattern matches on Chinese note templates. They find the patterns listed and nothing else; an
  error phrased differently is not counted.
- The October per-task records were lost, so the comparison with October uses the published per-class counts only.
- The frontier baselines were not put through these checks. Their notes do not follow the template.
