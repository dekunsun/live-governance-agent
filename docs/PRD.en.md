# PRD summary: governance assistant for strategy health checks and anomaly attribution

**English summary** · [中文（完整版）](PRD.md)

Dekun Sun · summary of PRD v3.5 (Oct 21, 2026). This page condenses the full PRD, which is written in Chinese; where the two differ, the full PRD is authoritative. The engineering view is in the [technical summary](technical-one-pager.en.md). Strategies, markets, guilds and numbers are synthetic. Values written as xxx / xx are to be set from real baselines before launch, and numbers marked "prototype" come from the synthetic world.

Terms: a *strategy* is an enforcement rule on the platform, a *policy* is the written rule it implements, a *guild* is an agency that manages creators, and a *metric definition* is the agreed way a number is counted (denominator, window, version).

## Summary

1. **What was built.** The design of a read-only conversational assistant on top of a live-streaming governance platform, and a runnable prototype of it. A strategy owner asks a one-line question; the assistant follows a playbook, calls platform tools, and returns an evidence pack in which every item has an evidence ID. In the first tier it gives evidence only and a person reaches the conclusion. Conclusions adjudicated by a person go into a training sample pool. Strategy changes are drafts that go through approval; financial actions are only flagged "needs finance approval".
2. **Results (prototype, synthetic data).** The rule engine gets every gold-set task right with 0 hallucinations. An open 4B model goes from 3.6% attribution without training to 94–96% after fine-tuning (194 tasks, two seeds), with 0 hallucinations. Frontier models without training reach 79–81% (Sonnet 5.5) and 61% (Qwen3.5-397B) on the same grader. Reinforcement learning adds 0 to 4 attribution tasks. Total GPU cost was about US$26. The full table is in the [README](../README.md).
3. **Conclusions.** Fix the interaction layer first, then the demonstrations, then reinforcement learning. A 4B model is enough for this task. The numbers measure only agreement with the rule engine, so validation on real data is a gate before launch.
4. **Decisions needed.** Which of three options to build (A minimal, B recommended, C full). How conclusions are shown (evidence only, suggestions opened category by category after a shadow period, or suggestions from the start). Which team pilots. Who labels the external validation set.

## 1. Background

Policy, governance operations, guild governance and risk strategy teams all ask the same kind of question: why did this metric change?

| Question | Data that has to be read together | Why it is hard |
|---|---|---|
| Why did penalties rise in this market and scenario? | Traffic, strategy hits, changes in the same period (model, strategy, policy), appeal overturns, QA precision | One symptom has several causes (traffic, score drift, a strategy change, a new strategy, one guild), each with a different action. Order matters: changes explained by traffic have to be removed first |
| Is this strategy still healthy? | Hit trend, precision, overturn rate, overlap with other strategies, score distribution | No single metric answers it; problems are usually noticed only after a metric has clearly moved |
| How does this policy update become a strategy change? | Policy text, target strategy, replay results for a set of candidate thresholds | Coverage, precision and human-review volume must all hold at once; a threshold tuned on the replay window may not hold on future data |
| Why did this guild's health score drop? | Penalties and appeals of its creators, error rate of the strategies involved | Real violations have to be separated from unfair deductions caused by a strategy's false positives |

What these have in common: many steps with branches, many traps in metric definitions, and judgements that are not retained in a reusable form.

**Why this can be built now.** The data and tools are already on the platform. The way of working is already standard (rule out traffic, find where the increase is concentrated, check changes in the same period, decide between false positives and missed cases), which is the playbook and also the model's prompt. And conclusions can be checked automatically: the main cause comes from a finite set, cited IDs either exist or do not, and escalation conditions are explicit rules.

## 2. Goals and metrics

The assistant does not reach conclusions for people. It removes the time spent gathering evidence and records human judgement as data a model can be trained on.

| # | Goal | In one line |
|---|---|---|
| 1 | Save time for users | Attribution becomes one conversation, and every conclusion can be traced |
| 2 | Turn adjudication into training data | Each confirmation, edit and overturn becomes a sample with no extra labelling |
| 3 | Make the platform a reusable evaluation and training environment | Tools, tasks and grader can be used for post-training in-house models |

**North-star metric:** governance decisions confirmed by a person each week (cards confirmed, including confirmed after editing; views do not count).

**Guardrails** (if any one is crossed, expansion stops):

| Guardrail | Definition | Threshold |
|---|---|---|
| Hallucination rate | Cites an ID that does not exist or was not retrieved in this run | 0 |
| Overturn rate | Overturned cards ÷ cards | ≤ xx%; if the north star rises and overturns rise with it, check whether confirmation has become a formality |
| Wrongful-penalty level | Wrongful penalties on top creators, wrongly frozen amounts, share of unfair guild deductions restored | No worse than before launch |
| Regression pass rate | Gold-set tasks with all 8 checks correct ÷ tasks, run on every release | ≥ xx% (prototype on synthetic data: 94–96%) |

The principle is to measure business output, not input: conversation counts and call counts are used only for debugging.

## 3. Solution

Compared with a general conversational assistant, three properties of governance work move the effort to the grader, the gates and the approval flow: one attribution takes around ten tool calls with branches, conclusions can be checked by rule, and an error affects enforcement across a whole market.

### Options

| | A: minimal | B: recommended | C: full |
|---|---|---|---|
| What it does | The rule engine runs attribution by playbook and outputs a conclusion card with evidence IDs; a person confirms or overturns; read-only | A, plus a small open model fine-tuned on rule-engine demonstrations to accept natural-language questions; evaluation set and grader; health-check alerts; policy to change draft (with approval) | B, plus continuous training of in-house models on confirmed conclusions; playbooks as a platform for several teams; internal model routing |
| What it leaves out | No model, fixed question forms; no health checks or drafts | No continuous training of in-house models; single team | n/a |
| What it delivers | Attribution drops from xxx minutes to minutes, and conclusions are traceable | Natural-language questions that generalize to new phrasings; every confirmation becomes a training sample | Capability improves with use; strategy teams write their own playbooks |
| Dependencies | Read-only platform interfaces | A's, plus one GPU, a pilot team for a parallel comparison, and an external validation set | B's, plus an algorithm team to own training and integration with the approval flow |
| Time (rough) | A few weeks to a pilot | About a quarter until a pilot team can use it | More than half a year |
| Main risk | Rules have to keep being written as question forms and scenarios multiply | Real accuracy depends on external validation; user trust | Aligning metric definitions, division of work across teams, bias in training samples |

The rest of the PRD is written for option B. A is its first step and C is its extension.

### The six-step flow

| Step | Who | What happens | Output and constraint |
|---|---|---|---|
| 1. Ask | Strategy owner | A one-line question | If market or date is missing, the assistant asks first |
| 2. Gather evidence | Assistant | Calls read-only tools by playbook: query, drill down, check changes, check drift | Every result has an evidence ID; calls are capped |
| 3. Evidence pack or conclusion card | Assistant | The evidence pack lays out the evidence with IDs. A suggested conclusion (main cause, escalation, action) is shown only in suggestion mode and above | Cited IDs must exist and must have been retrieved in this run, or the card is sent back; escalation rules are hard-coded |
| 4. Human decision | Strategy owner | Confirm, confirm after editing, or overturn with a reason | The decision record is traceable |
| 5. Keep the sample | System | Conclusions confirmed by a person go into the training pool | Confirmed ones only; edits keep the original value |
| 6. No direct change | System | Strategy changes become drafts that go through approval; financial actions are only flagged | A draft takes effect only after approval; no execution instruction is generated for financial actions |

**Intent routing.** The assistant is not an open chat box. Each question is classified (anomaly attribution, strategy health, guild health score, policy to strategy, follow-up, out of scope), its scope is completed (market, scenario, date, strategy or guild ID), and it is routed to the matching playbook. Unrecognized questions are clarified or declined, not guessed.

### Features by wave

| Wave | Features |
|---|---|
| 1. Evidence pack | Intent routing and scope clarification; case evidence pack; structured conclusion entry; rule-based escalation flags; feedback on the evidence pack (missing evidence, wrong evidence, wrong metric definition); shadow conclusions and an agreement dashboard; evaluation set and grader; visible tool calls and audit log |
| 2. Suggestions | A one-question prompt when the shadow conclusion disagrees with the person's, asked after submission to avoid anchoring; suggested conclusions opened category by category; a retrieval knowledge base of metric definitions; scheduled strategy health checks |
| 3. Confirmation | Confirmation mode (the model prepares the conclusion and a person confirms with one click); Policy-to-Strategy drafts; post-training on adjudications |
| Not planned | Automatic execution of strategy changes, penalties or financial actions |

A category opens for suggestions only when three conditions all hold: its shadow agreement rate has stayed above the line for x consecutive weeks, the cost of an error is low, and users ask for it.

**Two directions still to decide.** How conclusions are shown: evidence pack only for the long term; evidence pack plus shadow, with suggestions opened by category (recommended); or suggestion mode from the start, which shows the AI effect soonest but anchors the labels. And how disagreement is collected: a one-question prompt after the person submits, with a daily cap (recommended), or offline comparison only.

### Attribution playbook (prototype)

| Step | What | Judgement |
|---|---|---|
| 1 | Confirm the metric definition: denominator, metric version | If ambiguous, choose one and state it |
| 2 | Decompose the change: traffic × violation rate × strategy hit rate | If traffic explains it, stop here |
| 3 | Drill down: market → scenario → strategy → guild | Find the largest contributor |
| 4 | Check changes in the same period: strategy version, model upgrade, policy update, retired feature | |
| 5 | Classify | Model upgrade with scores shifted up: drift, the fixed threshold no longer holds. Strategy version or new launch: expected. Hits fall while reports do not: evasion, recall has dropped. No change and the increase sits in one guild: a guild-level problem. None of these: low confidence, escalate |
| 6 | Sample cases as evidence; output conclusion, confidence, evidence IDs and next step | |

The health check is the scheduled version of the same checks: declining effect, long periods without hits, overlap, and score drift that breaks a threshold.

## 4. Boundaries

| Situation | What the assistant does | Where it is enforced |
|---|---|---|
| Write access | No write tool. The only "write" is a draft, which must go through the approval flow; no draft is produced for financial actions | Tool layer |
| Hallucination | Cited IDs must exist and must have been retrieved in this run; otherwise the card is rejected with the list of IDs seen | Validation layer |
| When to clarify | Market or date is missing; the question points at several strategies and cannot be resolved | Scope parsing |
| When to call tools | In playbook order; a "penalties rose" question cannot be submitted without checking traffic | Submission gate |
| When to say "I don't know" | Insufficient sample in a small market, incomplete data window, contradictory data | The grader treats "insufficient data" as a correct answer |
| When to decline | Interpreting policy text, recommending action on a single creator or guild, questions outside the governance taxonomy | Default reply |
| When to hand over to a person | Financial actions, top creators, a change in penalties above a threshold, insufficient sample, repeated overturns of the same kind of conclusion, a user request for review. The full trace and evidence go to the person taking over | Guardrails, not left to the model |
| Draft grading | Low risk: one person confirms. Medium risk: strategy and operations both confirm. High risk (wide-reaching penalties, top creators, new penalty types): suggestion only | Approval flow |
| Failure recovery | A failed tool call is retried once; if it still fails the assistant reports what is missing and does not invent it | Harness |
| Observability | Every run leaves a full trace in the audit log; playbooks and strategies are versioned; there is a global switch, a switch per playbook and a cap on the reach of a single change | Platform |

Out of scope: content detection models (attribution is at strategy and population level, not single streams); executing strategy changes or financial actions; recommending action on individual creators or guilds; replacing policy interpretation; giving a conclusion when evidence is insufficient; replacing the existing platform interface.

Proposed division of responsibility: the person who approves is responsible for the decision, and the platform is responsible for the quality of the assistant.

## 5. Evaluation

The evaluation defines what "good" means and therefore the direction of optimization, so its criteria start from what users mean by good, not from scores a model can easily produce.

| What users say | What they want | What is measured |
|---|---|---|
| "The evidence should be complete, so I don't have to go back to the platform" | Remove the evidence-gathering time | Re-query rate: share of cases where the user manually queries the same scope within 30 minutes of reading the pack |
| "Use the same metric definitions we do" | Consistency with the team's conventions | Share of feedback marked "wrong metric definition"; rule-engine reproduction rate on historical cases |
| "Call me when you should, and not otherwise" | Accurate escalation without interruption | Missed escalations (zero tolerance) and unnecessary escalations (interruptions per person per day) |
| "The conclusion should be right" | Agreement with experts | Shadow agreement rate (evidence-pack mode); adoption and overturn rates (suggestion mode), by category |
| "Be fast" | Shorter time to locate the cause | Median time from question to the person submitting a conclusion, against the manual baseline |
| "When something goes wrong, we can find out why" | Traceability | Share of conclusions that trace back to evidence IDs and a metric-definition version |

**Four layers of metrics.** Offline release gates (regression pass rate with all 8 checks correct, pass rate by category, zero-tolerance items at 0, routing accuracy). Online process metrics (pack usage, re-query rate, feedback rate, shadow agreement by category, latency, clarification and refusal rates, calls and cost per case). Online outcome metrics (time to locate, cases handled per person per week, the north star, days from confirmed anomaly to action, new usable samples by category and market). Guardrails.

**Three phases of evaluation in the field.**

| Phase | What is compared | Condition to move on |
|---|---|---|
| Shadow | The model's silent conclusion against the person's, on real cases, not shown to users | Zero-tolerance items at 0; agreement in the target categories above the line for x consecutive weeks |
| Parallel comparison | With the evidence pack against without, cases randomly split within the pilot team | Time drops significantly and no guardrail is crossed |
| Opening up | Before against after, opened category by category | Each tier passes its own gate |

**Bad cases.** Every bad case becomes a regression task and is assigned to the layer that can fix it, by the first step that went wrong: routing, tools and data, playbook and metric definitions, demonstrations and training data, the grader's accepted set, or (when later ground truth shows the person was wrong) the hard-case set. Zero-tolerance cases are handled the same day.

**Gates before launch.** A gold set of xx scenarios with known causes drawn from historical tickets; a grader with 8 deterministic checks where a task passes only if all are correct and rules are added but never changed; external validation on real tasks, because prototype numbers measure only agreement with the rule engine ([template, Chinese](external-validation-template.md)); and real baselines for manual attribution time, overturn rate of manual conclusions and wrongful-penalty level.

## 6. Rollout and adoption

Rollout goes through three modes, matching the three feature waves: evidence-pack mode (the assistant gives evidence, a person concludes), suggestion mode (the assistant suggests, a person confirms, edits or overturns), confirmation mode (the assistant prepares, a person clicks confirm). Strategy changes, penalties and financial actions are never executed automatically. The gate for each step up is adoption rate, overturn rate and hallucination rate, with thresholds set from real baselines. Scope starts with one pilot team in large markets; small markets are read-only and escalate when the sample is insufficient.

| Needed before | Before which step | Status |
|---|---|---|
| A named owner for each metric definition | Evidence-pack mode | To be agreed; the platform carries definitions and does not decide them |
| Read-only interfaces for metrics, change logs and QA samples | Evidence-pack mode | Some capabilities have no interface yet |
| External validation set and real baselines | Suggestion mode | Template ready, labelling to be scheduled |
| Integration with the approval flow | Change drafts | To be done |
| Data permissions and retention | Samples entering the training pool | Through the existing process |

## 7. Data flywheel

The assistant also records, in a reusable form, the judgements the governance team makes every day: which fluctuations can be ignored, which need escalation, which metric definitions mislead, how conservative to be in a small market. From the platform's side this is a controlled continuous-improvement mechanism, with three controls:

| Control | How |
|---|---|
| The partner team sets the standard | "Correct" is defined by rules signed off by the owners of the metric definitions and by their adjudications; neither the model nor the platform changes the standard |
| Every version sits an exam first | A new version must pass the locked evaluation set, with zero-tolerance items at 0 and no category regressing |
| It can always be rolled back | Opened category by category; if any category crosses a line, the previous version is restored |

- **Phase 0, before launch.** Platform operation logs are turned into trajectories in the assistant's format: the query sequence, parameters, results and final action for each case. They replace rule-engine demonstrations as first training data and supply real evaluation tasks and baselines. Existing logs only; nothing new is collected.
- **Phase 1, after launch.** Adopted runs become training trajectories, edited conclusions become preference pairs, and overturned cases with the confirmed cause extend the evaluation set. Only conclusions confirmed by a person are collected, samples are stratified by market, and a random share of adopted conclusions is re-checked as an unbiased calibration set.
- **Phase 2, later.** Online learning behind gates. Signals are collected online and training is offline; each version passes the locked evaluation set before release and can be rolled back. To keep labels from being contaminated by the model's own suggestions, only conclusions a person reached without seeing a suggestion are used as training labels.

Daily use replaces large-scale repetitive labelling. A small amount of targeted human labelling is still needed: cold start, an external validation set, the unbiased calibration set, arbitration of disagreements, new and rare categories, and changes of metric definition.

The sample library and the evaluation environment are deliverables in their own right: read-only tools, tasks with answers, a deterministic grader and demonstration generation. For the model side an environment is easier to use than raw data, because the grader is a verifiable reward.

## 8. What the prototype tested

The prototype builds a synthetic governance platform (28 days, 6 markets, 8 risk categories, 29 strategies, 51 guilds) with 11 kinds of planted problems that have known answers, and runs the whole chain. Each step changes one thing.

| Step | What changed | Attribution pass rate (194 tasks) | Strategy-adjustment pass rate (150 tasks) | What was learned |
|---|---|---|---|---|
| Rule engine (reference) | n/a | All gold-set tasks correct | n/a | 0 hallucinations; teacher and answer key |
| 4B, no training | n/a | 3.6% | 16% | Failures are in how tools are called, before any judgement |
| One round of supervised fine-tuning | 374 rule-engine demonstrations | 79–85% (3 seeds) | 53–63% | The "reasoning" in a demonstration has to be generated from the evidence, not from a template |
| Demonstrations added for rare categories | 374 → 831 demonstrations | 92–94% (2 seeds) | 69% | The recall-drop category went from 0/11 to 11/11; look at which category fails and add to that one |
| 8B, same data | Model only | 96% | 70% | Only 4 more tasks than 4B; at this scale data quality matters more than model size |
| Rewritten "reasoning" in the strategy-adjustment demonstrations, 2 epochs | Demonstrations state the constraints, candidate thresholds and selection rule | **94–96% (2 seeds)** | **91–98%** | **Current version** (4B) |
| Reinforcement learning (GRPO), 3 seeds | On top of SFT | +4 / +1 / 0 tasks (within noise) | +3 / +7 / +17 tasks | Much smaller gain than changing demonstrations; RL goes last |
| Frontier models, no training (API, same grader) | Sonnet 5.5 zero-shot and 4-shot; Qwen3.5-397B zero-shot | 79% / 81%; 61% | n/a | 0 hallucinations and 0 gate rejections; the gap is in platform conventions. Few-shot added only 4 tasks and skewed the sampling habit. In a review of 20 tasks, half of the misses were cases where the answer key was too narrow |

| What it means for the product | Basis |
|---|---|
| Fix the interaction layer, then the demonstrations, then RL; returns differ by about an order of magnitude | Interaction-layer problems take a few lines of code and account for most failures of the untrained model; each change to demonstrations added more than 10 points; RL added 1–2 points |
| A 4B model is enough for this task | 4B and 8B differ by a few tasks after training |
| A single run varies, so gates use the median over seeds | Seeds differ by about ±8 tasks, mostly from one category with only 16 tasks |
| The real bottleneck is real data and real labels | Tasks, answers and demonstrations all come from the same rule engine, so the numbers do not represent real accuracy |

## 9. Risks and open questions

| Risk | Effect | Response |
|---|---|---|
| Users do not trust the assistant's conclusions | Low adoption | Parallel comparison, visible evidence, the platform is always one click away |
| Markets differ and small markets have little data | Attribution errors concentrate in small markets | Evaluate by market; escalate when the sample is insufficient |
| The assistant performs poorly on complex scenarios | Unstable conclusions | Start with the most standardized workflows and keep complex ones manual |
| Training samples are biased | Post-training learns the bias | Re-check a random share of adopted conclusions as an unbiased calibration set |
| Numbers on synthetic data do not represent real accuracy | Gates set wrongly | External validation as a gate before launch; gates use the median over seeds |
| Some capabilities have no interface | The assistant has no tool to call | Add shared data services and put them on the platform roadmap |

| Open question | Who decides |
|---|---|
| Which team pilots, and which kind of question comes first | The using team |
| Who owns each metric definition | Metric owners |
| Where human approval sits for decisions the assistant takes part in | Head of strategy |
| Division of work between training and playbook writing | Strategy product and model operations |
| Who labels the external validation set, and when | The using team |

The full PRD also contains the interaction states (Appendix A), the P0 functional requirements (Appendix B) and screenshots of a three-turn conversation.
