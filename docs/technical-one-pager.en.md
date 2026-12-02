# Technical summary: governance assistant prototype

**English summary** · [中文（完整版）](technical-one-pager.md)

Dekun Sun · summary of the technical one-pager v1.9 (Oct 21, 2026), the engineering appendix to the [PRD](PRD.en.md). This page condenses the full document, which is written in Chinese; where the two differ, the full document is authoritative. Everything here is based on the runnable prototype and synthetic data in this repository and contains no internal implementation of any real platform.

**How to read the numbers.** Almost all numbers come from the prototype's synthetic world. They show that the approach is technically feasible and do not represent a real business. Values written as xxx / xx are real thresholds to be set by the using team before launch. Markets, scenarios and strategy IDs are examples.

The document follows three threads of an AI product:

| Thread | Question | What the prototype does | Sections |
|---|---|---|---|
| Evaluation: define what good means | What must be right, which errors are acceptable, how to grade, how to avoid fooling yourself | A task passes only if all 8 deterministic checks are correct; errors are graded by cost; the test set is locked, phrasings are held out, several seeds are run; failures are classified by the first step that went wrong | 4 |
| Agent architecture: turn the business process into an executable system | One agent or several, when to call tools, how to route, how to handle multiple turns, where people step in | One agent with a playbook and read-only tools; intent routing and scope parsing; a submission gate and a call budget; state-machine turns; guardrails and human adjudication in code | 2 |
| Model, knowledge and prompts | Which model, how knowledge reaches it, how prompts are iterated | Three kinds of model benchmarked in one environment; a design for a retrieval knowledge base of metric definitions; a record of prompt and demonstration iterations | 2.5–2.6, 2.9, 4.5 |

## 1. Technical difficulties and metrics

1. **Long reasoning chains.** One attribution takes 5–9 tool calls on average, with branches. One wrong step puts the model on a branch it has not seen.
2. **Metric definitions.** A rise in penalties may be only a rise in traffic; small markets have few samples; the denominator of the appeal rate changes. General models systematically "see an anomaly" here: the untrained 4B model answered 40 of 48 "no anomaly" tasks as anomalies.
3. **Hallucinated IDs are costly.** Conclusions cite strategy, change and guild IDs; one invented ID means the wrong strategy gets changed.
4. **Without an answer key there is no iteration.** In real settings a conclusion is hard to grade automatically, so neither evaluation nor training can get started.

Technical metrics beyond those in the PRD: valid-conversation rate ((tasks − not submitted − rejected twice by the gate − format errors) ÷ tasks, ≥ xx%); median latency and generated tokens per task; reproducibility (the test set is locked byte for byte and grading rules are only added, checked by `make check`).

## 2. Architecture

### 2.1 Components

| Component | Code | Responsibility |
|---|---|---|
| Conversation layer | `app/app.py`, `demo/` | Chat interface: cards, evidence, "open in platform", expandable trace; confirm, edit, overturn |
| Agent layer | `agent/` | Two engines sharing the same tools and playbooks: a rule engine (deterministic; teacher and answer key) and an LLM engine (tool-use loop). Escalation rules are hard-coded in the guardrails |
| Harness | `posttrain/harness_v2.py`, `posttrain/p2s.py` | Argument normalization (aliases, date clipping, dimension names), blocking of repeated errors, the submission gate (main cause in the enum, traffic checked first, IDs must have been seen), call-budget reminders |
| Platform tools | `gov_platform/` | 11 tools: 10 read-only and 1 that only produces drafts. Each result carries an evidence ID; a validation layer rejects strategy, change, metric or session IDs that do not exist |
| Synthetic world | `data/generate.py`, `posttrain/worlds.py` | Generates "parallel worlds" from a config (28 days, 6 markets, 8 scenarios, 29 strategies, 51 guilds, about 100,000 sessions) with 11 kinds of planted problems that have known answers; training and test worlds are separate |
| Grader | `harness.grade` | 8 deterministic checks, all must be correct; the same grader is the RL reward |
| Training and evaluation | `posttrain/train_sft.py`, `posttrain/grpo2.py`, `posttrain/evaluate.py` | LoRA SFT → GRPO v2 → evaluation; one-command GPU pod scripts |
| Model serving | vLLM with LoRA hot-swapping | Evaluation and RL sampling; in-process transformers for CPU debugging |

Capabilities: anomaly attribution (one line → multi-step evidence gathering → conclusion card), scheduled strategy health checks, case evidence packs, and Policy-to-Strategy (policy text → backtest → change draft, including whether finance approval is needed).

Architecture and flow diagrams, with Chinese labels: [system layers](images/arch-layers.png), [response and training loops](images/response-flow.png).

### 2.2 Response generation

| Task | Entry | Handling | Output |
|---|---|---|---|
| Anomaly attribution | Conversation | Scope parsing → loop with a call cap (14 in the prototype: a thought and one tool call → the harness normalizes and executes → the observation is appended) → submission gate → card | Conclusion card: main cause (an enum of 10), IDs, escalation, suggestion |
| Strategy adjustment (P2S) | Conversation with policy text | Find the target strategy → replay a set of thresholds → take one that meets the constraints with margin → draft | A change draft that can only be submitted for approval; financial actions are flagged for finance approval |
| Strategy health check | Scheduled job | Rule scan of all live strategies; paused strategies and expected changes are shown as notes | A list of items to handle |
| No anomaly / insufficient data / needs clarification | Conversation | Compare with the recent median; apply a sample threshold in small markets; ask when a field is missing | "Normal fluctuation", "insufficient data", or a clarifying question |

Submission gate: the main cause must be in the enum; a card is refused if traffic was not checked; IDs must have appeared in an observation. Each kind of refusal happens at most twice and comes back with a hint the model can copy. Escalation is decided by the guardrails, not the model.

### 2.3 Routing and 2.4 evidence retrieval

Routing is by rule: questions mentioning policy, threshold or human-review volume go to P2S, the rest to attribution; the health check is a scheduled job. Scope parsing (market, scenario, date) is separate from routing, and a field that cannot be parsed is clarified, not guessed. Embedding or LLM routing is deferred until a third kind of conversational task appears.

There is no document RAG in the prototype, because the knowledge is in platform data, not a text store. Its place is taken by playbook-driven evidence gathering: the playbook sets the order (traffic first, then drill-down, then changes in the same period, then score drift and QA precision, then reports and recall estimates), each result carries an evidence ID, branches are triggered by evidence, and calls are capped at 14 with a reminder to submit near the end. The "thoughts" in the demonstrations spell out these conditions, so the model learns conditions and not step positions.

### 2.5 Knowledge and how problems are planted

Playbooks come from the strategy team's standard practice and are versioned. Strategy library, metrics, change log and QA samples are read from the platform through read-only tools. The cause taxonomy (10 classes) and escalation rules are fixed, and grading rules are only added (`tests/test_grader.py` locks them). The evaluation set is 194 attribution tasks and 150 strategy-adjustment tasks, with test worlds separate from training worlds and locked by md5 and content fingerprint.

The generator first creates the hidden truth of each session, then lets strategies execute mechanically, with appeals and QA samples following from that truth. Planting a problem means changing one parameter at one step, market and date (for example, model scores +0.15 while the threshold stays), so the symptoms are derived by the pipeline and the chain of evidence is self-consistent. The 11 kinds of problem cover every branch of the attribution playbook.

### 2.6 A retrieval knowledge base for metric definitions (design only, not implemented)

The external baseline shows that frontier models lose points mainly on platform conventions. Definitions and policy clauses are text, so retrieval can put the few that apply into the context. The design: chunk policy by clause and definitions one per chunk with effective date and version, never by fixed length (which would split "single day" from "7-day cumulative"); build QA pairs from historical tickets plus similar-but-not-applicable negatives; hybrid retrieval (keywords for IDs and terms, vectors for natural phrasing) filtered by market and effective date; rerank to the top 3–5; inject them into an "applicable definitions" section of the system prompt and the tool descriptions; cite the entry ID and version in the card. Evaluate with recall@5 and MRR at the retrieval layer, and end to end by whether the definition-type errors decrease. The first experiment is the column the external baseline did not run: a frontier model with the definitions written into the prompt by hand, as an upper bound.

### 2.8 Orchestration

| Question | Prototype choice | Reason | When to change |
|---|---|---|---|
| One agent or several | One agent follows one chain of evidence from start to end | Attribution is a linear chain where each step depends on the previous observation; splitting it loses context at hand-offs and makes errors hard to locate | Parallel subtasks per strategy when a health check scans hundreds of strategies; a dedicated agent if Policy-to-Strategy grows complex |
| When to call tools | The playbook sets the order and evidence sets the branch; a "penalties rose" card cannot be submitted without checking traffic; budget of 14 calls with a reminder at 2 left | "What to check" becomes a verifiable rule; the model only chooses the next branch given the evidence | For a new scenario, write the playbook and gate first, then connect the model |
| Routing | Rules and scope parsing; unrecognized questions are clarified or declined | Few entries and clear keywords; rules are explainable and can be evaluated separately | Add a small classifier when a third conversational task appears |
| Multiple turns | A state machine: clarify → gather evidence → gate → evidence pack or card → human adjudication; follow-ups reuse the previous turn's evidence | Entry and exit conditions are explicit, and the audit log can reconstruct each step | Conversation summaries for dialogues that span days |
| Where people step in | Adjudication, escalation, approval; a guardrail hit forces a hand-over | Clear responsibility: the platform answers for the evidence, the signer for the conclusion | Opened category by category |

### 2.9 Prompt and demonstration iterations

Prompts and demonstrations are iterated against the same grader: tuned on training tasks, with test tasks locked, one change at a time.

| Change | Result | Lesson |
|---|---|---|
| Tool errors return a correct example that can be copied; parameters become enums | Interaction failures went from all cases to a few | Fix prompts and tool descriptions before considering training |
| The playbook as system prompt, stating order and branch conditions | The model learns conditions, not step positions | Write conditions, not step numbers |
| Thoughts in demonstrations are generated from the previous observation, not from a template | New phrasings no longer lose points | A demonstration's reasoning has to match its evidence |
| Strategy-adjustment demonstrations state the selection rule: list constraints, list candidates, take the one with margin | Strategy adjustment 69% → 89–97% | Give the selection rule, not only the answer |
| Four demonstrations in the prompt for a frontier model | Only 4 more tasks correct; a constant in the examples (sample 15 cases) was copied, and the recall category got worse | Write rules as rules, do not hide them in examples |

## 3. Key design decisions

| Decision | Alternatives | Choice and reason |
|---|---|---|
| Source of the answer key | Human labels, LLM judge, rule engine | Rule engine with planted problems: tasks, grading and demonstrations can be generated automatically. The cost is that scores measure only agreement with the rule engine; external validation is left to the using team |
| Reward | LLM judge, deterministic grader | A deterministic grader (8 checks) plus 1 for a pass: reproducible, cannot be flattered, and serves as both exam and reward |
| Boundary between harness and model | All training, all rules | Format, arguments, loops, ID validation and escalation rules go in the harness and guardrails (a few lines of code); only "choose the main cause given the evidence" is left to the model |
| Model | Open 0.6B / 4B / 8B; closed API | 4B. The 0.6B model loses half its score on new phrasings; 8B gets only 4 more tasks after training at twice the cost and latency. Closed APIs are a comparison only |
| Training | Full fine-tuning, LoRA | LoRA r=16: convenient for several seeds and hot-swapping; 2 epochs are more stable than 1 |
| RL algorithm | PPO, GRPO | GRPO: the reward is deterministic, no value network is needed, and within-group normalization produces gradient only on tasks that are sometimes right and sometimes wrong |
| Serving | In-process transformers, vLLM | vLLM for evaluation and RL sampling (prefix caching, LoRA hot-swapping) |

## 4. Evaluation and results

### 4.1 How the evaluation set is built

- **Worlds.** One generator produces 48 parallel worlds, each moving the 11 kinds of problem to different scenarios, markets, guilds and dates: 32 training worlds and 16 test worlds.
- **Train/test separation.** The pools of problem combinations do not overlap: model drift appears in three scenarios in training and in two others in testing, and the market × scenario pairs for recall drops are entirely different. Test tasks also carry a B phrasing (colloquial, reworded) never seen in training.
- **Attribution test set, 194 tasks:** penalties rose 94, guild health score 16, policy update 16, "false-positive rate rose" phrasing 16, needs clarification 16, insufficient data (small market) 16, recall drop 11, traffic-driven 9. Only tasks the rule engine answers correctly are kept, so the answer key is reliable.
- **Strategy-adjustment (P2S) test set, 150 tasks:** tighten a threshold 54, market-specific new rule 32, wording change with no strategy change 32, change of action 32. The replay window uses review labels from the first 14 days and grading uses the hidden truth of the last 14, so a threshold tuned only on the replay window may fail.
- **Locking.** The md5 and a content fingerprint (task, phrasing, expected answer) of both test sets are committed, and `make check` verifies them on each release.

### 4.2 The grader

Errors are graded by cost, which matters more than a single score:

| Level | Includes | Handling |
|---|---|---|
| Zero tolerance | Inventing an ID or citing one not retrieved in this run; an unauthorized write; failing to escalate when required (financial actions, top creators, insufficient sample in a small market) | Blocked by the validation layer and guardrails, not left to the model; the hallucination threshold is 0 |
| Gated | Wrong main cause, traffic not checked first, a key ID missing | Counted in the 8 checks; the regression pass rate must clear the line, viewed by category |
| Acceptable | Extra steps; over-escalation (costly but safe); answering "insufficient data" or "needs clarification" instead of guessing | Those answers count as correct. Over-escalation is currently penalized the same as a missed escalation; the next grader should make this asymmetric |
| Not graded | Wording and explanatory text in the card | n/a |

The 8 attribution checks: submitted, main cause in the accepted set, strategy ID, change ID, guild ID, escalation, no hallucination, traffic checked first. The 8 strategy-adjustment checks: submitted, decision type (no change, change existing, create new), target strategy, action, threshold meets the constraints in the grading window (with tolerance), financial flag, a replay was run, no hallucination. Existing rules are never changed (`tests/test_grader.py` locks 10 of them), so numbers from different dates are comparable.

### 4.3 Failure classification

Each failed trajectory is replayed to find the first step that went wrong (`posttrain/triage.py`) and put in one of two classes: fixable in the harness (invalid arguments, submitting without checking traffic, retrying the same error, unparseable output, main cause outside the enum) or needing training (format and steps right, but the wrong main cause or escalation given the evidence). This decides where the next dollar goes. For the untrained 0.6B model, all 73 failed tasks had a harness-fixable first error. From harness v1 to v2 the first errors in attribution changed from 73:0 to 22:47, and after v2.1 fixed three more interaction gaps, almost all remaining failures were judgement.

### 4.4 Training setup

| Item | Setting |
|---|---|
| Demonstrations | Rule-engine solutions rewritten as conversation trajectories, with each thought generated from the previous observation. 831 for attribution (rare categories oversampled) and 306 for strategy adjustment (A phrasing and a training-only C phrasing; B phrasing appears only in the test set) |
| SFT | LoRA r=16, learning rate 2e-4, attribution and strategy-adjustment demonstrations mixed, 2 epochs (about 570 steps); about 80 minutes for 4B on an A40 |
| GRPO v2 | 96 tasks × 4 samples per round (vLLM, temperature 0.7), tasks chosen by estimated pass rate (weight 3 for tasks at 20–60%, rare categories ×2), PPO clipping plus KL to the SFT reference, learning rate 5e-6. A fixed probe of 48 tasks is run greedily each round and the final version is the round with the highest probe score, with the SFT start as a candidate; 10–12 rounds take about 2.5 hours |
| Evaluation | vLLM with LoRA hot-swapping, greedy decoding, 384 output tokens, at most 14 calls per task; pass@k uses 4 samples at temperature 0.7 |
| Infrastructure | One-command GPU pod: clone → build worlds → train → evaluate → package → self-delete. Results are tied to a commit, and a test-set md5 mismatch fails the run |

### 4.5 Results

Current version (4B, mixed demonstrations, 2 epochs, two seeds):

| Metric | Seed 1 | Seed 2 | Note |
|---|---|---|---|
| Attribution pass (194 tasks) | 182 (93.8%) | 186 (95.9%) | 8B, same data, 1 epoch: 187 (96.4%) |
| Main cause accuracy | 94.3% | 96.4% | |
| Escalation | 96.6% | 98.9% | |
| Hallucination rate | 0 | 0 | Blocked by the validation layer |
| Traffic checked first / valid-conversation rate | 100% / 100% | 100% / 100% | Untrained models ran out of turns without submitting in 13–29% of tasks |
| Strategy-adjustment pass (150 tasks) | 147 (98%) | 136 (91%) | Tightening tasks 54/54 on both seeds |
| Latency / cost | Median about 18 s per task | same | About 600–850 generated tokens |

By category: recall drop 11/11; the "false-positive rate rose" phrasing 6/16 and 9/16, which is the weakest category and the source of the variation; the other 7 categories together miss 1–2 tasks on main cause. In strategy adjustment, tightening 54/54, change of action 32/32, wording change 32/32, and market-specific new rule 29/32 and 18/32 (seed 2 answered "change existing" instead of "create new" on the unseen B phrasing).

Each step changes one thing:

| Step | Attribution | Strategy adjustment | Lesson |
|---|---|---|---|
| 4B, no training | 3.6% | 16% | Failures are in how tools are called: 7 cause classes were never right, and 40 of 48 "no anomaly" tasks were answered as anomalies |
| Harness v1 → v2.1 | Failures change from all tool interaction to mainly judgement | n/a | Fix the harness before training |
| SFT, 374 demonstrations | 79–85% (3 seeds) | 53–63% | Template thoughts make the model memorize steps by position; thoughts must come from evidence |
| Rare-category demonstrations added (831) | 92–94% (2 seeds) | 69% | Recall drop 0/11 → 11/11; find the failing category and add to it |
| 8B, same data | 96% | 70% | Only 4 more tasks; at this scale data quality matters more than model size |
| Rewritten strategy-adjustment thoughts (plus C phrasing) | 170–191 (3 runs) | 134 / 143 / 145 | The threshold-margin problem is solved; the attribution variation also appears in an attribution-only control (177 / 181) |
| Mixed demonstrations, 2 epochs | 182 / 186 | 147 / 136 | Both hold; current version |
| GRPO v2, 3 seeds | +4 / +1 / 0 tasks | +3 / +7 / +17 tasks | Attribution within noise; a small consistent gain in strategy adjustment; far smaller than changing demonstrations, so RL goes last |

GRPO detail: probe scores started at 0.854 / 0.875 / 0.896 and peaked at 0.958 / 0.938 / 0.958. Paired per task over three seeds, GRPO alone solved 16 attribution tasks and SFT alone 11; in strategy adjustment, 38 against 11. A run at learning rate 2e-5 took the probe from 0.896 to 0.75 in three rounds, so RL is very sensitive to step size. The probe has only 48 tasks and correlates weakly with the 194-task test set; it needs at least 96 to select a final version.

Comparison with external models, on the same harness and grader, is in the [README leaderboard](../README.md) and the [post-training report summary](../reports/posttrain_report.en.md). Figures with Chinese labels: [by category](images/results-by-class.png), [steps](images/results-steps.png), [accuracy against inference cost](images/results-pareto.png), [where points are lost](images/results-failures.png), [category heatmap](images/results-category-heatmap.png).

**Variation and confidence.** Over 9 runs of the same 1-epoch configuration, attribution ranged from 170 to 191 tasks (median 180), a spread of 21, mostly from the 16-task "false-positive rate rose" category (31–81% in single runs). So differences under 10 tasks are not treated as conclusions, launch gates use the median over seeds, and that category needs more test tasks. With temperature sampling (seed 1, the version with added data): pass@1 90.3%, pass@4 97.4%, all 4 correct 80.4%, all 4 agreeing 83%; greedy numbers are slightly optimistic compared with sampling.

**Cost.** About US$26 of GPU in total, including three wasted runs and one stopped early (about US$3). One SFT run is under US$1, one GRPO seed about US$2, one 8B SFT about US$0.7.

### 4.6 What the results do and do not show

They show that the chain from synthetic world to automatic tasks and grading, rule-engine demonstrations, SFT and evaluation works and is cheap; that the data side (fixing the harness, adding rare categories, rewriting the reasoning in demonstrations) is where effort pays off, with RL adding a small gain at the end; and that 4B is enough. They do not show real accuracy: tasks, answers and demonstrations all come from the same rule engine, so the score measures agreement with it. External validation needs real tasks labelled by the using team.

## 5. How real data enters the evaluation environment

A "world" is five things: a data snapshot, read-only tools that query it, tasks, an answer key and a grader. With real data the answers come from human adjudication and the other four stay the same.

| Part | Prototype (synthetic) | With real data |
|---|---|---|
| Snapshot | Generated: 28 days, 6 markets | For each adjudicated case, a frozen slice of the markets, scenarios and time window involved (including the baseline period), de-identified and stored in the prototype's table format |
| Tools | Query the snapshot | Unchanged; freezing makes every call return the same result, so evaluation and training are reproducible |
| Tasks | Template A / B phrasings | The user's original words plus one or two rewordings |
| Answer key | Set by the planted problem | From the decision record: main cause, IDs, escalation, action. Confirmed and edited-then-confirmed only; overturned cases enter only with a human-confirmed cause |
| Grader | All 8 checks | The same, with two additions: an accepted set of main cause plus secondary cause, and "insufficient data / needs escalation" as the correct answer for cases a person escalated |

Design points: split by case, then by time (early for training, late for testing), and hold out whole categories of combination for testing. Rare categories use semi-synthetic data: a real snapshot as the base with a known problem planted in it, so the distribution is real and the answer is known. Answer reliability is checked by double adjudication on a sample. The deliverable is a task bank, snapshots, tools, a grader and version numbers, behind three calls (get a task, submit a tool call, submit a card), which is already the shape of the prototype's harness.

## 6. Online learning behind gates (later)

Signals are collected online, training is offline, and release is gated by evaluation; weights are not updated online.

| Signal | When it arrives | What it is | Training it feeds |
|---|---|---|---|
| Checks verifiable at run time (ID exists, traffic checked first, gate passed, cause in enum) | Immediately | Verifiable reward | GRPO reward terms; the same code as the offline grader |
| A person's conclusion in evidence-pack mode, reached without seeing the model's | Same day | Clean label | Confirmed trajectories into SFT |
| An edit (original against edited conclusion) | Same day | Preference pair | DPO |
| An overturn and its reason | Same day | Failed task and failure class | Routed by cause: tools, metric definitions, demonstrations, grader |
| Later ground truth (appeal outcomes, QA precision) | Days to weeks | Third-party referee | Backfilled to the case: corrects labels and extends the evaluation set |

**Preventing label contamination.** Only conclusions a person reached without seeing the model's conclusion are used as training labels. Once suggestion mode is on, confirmations of a suggestion go to evaluation and monitoring only; edits and overturns remain usable because they correct the suggestion. Every sample records the model version that produced it, whether a suggestion was shown, and the metric-definition version.

**Release gate and rollback.** Retrain offline weekly or by sample volume (one LoRA SFT run takes about an hour and costs under US$1). Run the full locked evaluation set, with zero-tolerance items at 0, no category regressing beyond a threshold, and all new bad-case regression tasks passing. Run the new version in shadow first, then open by category. Each version is a LoRA adapter, so rollback is a swap. Monitoring by category triggers an automatic return to the previous version when a line is crossed.

**Human labelling becomes calibration and backstop.** Signals from use replace large-scale repetitive labelling but are biased, so a small amount of targeted labelling remains: cold start, an external validation set, a random unbiased calibration set, arbitration of informative disagreements, new and rare categories, and re-labelling after a change of metric definition. All labels use the same fields as the structured conclusion form and record the labeller, the definition version and whether a model suggestion was seen; a share is double-labelled and agreement is computed by category.

## 7. Risks and open questions

| Risk | Response |
|---|---|
| Scores measure only agreement with the rule engine | An external validation set labelled by the using team is a gate before launch; the documents do not pretend to have real data |
| Hallucination | ID validation, gate refusal and zero tolerance in the grader; conclusions must cite evidence IDs |
| Judgement errors | The main failure of untrained models is choosing the wrong cause given the evidence; this is fixed by demonstrations and RL reward, not by the harness |
| Data sensitivity and permissions | The assistant is read-only and drafts do not take effect; in a real deployment the choice of internal or external model follows the data classification |
| Biased training samples | Re-check a random share of adopted conclusions as an unbiased calibration set |
| Generalization to new phrasings | The test set keeps phrasings unseen in training; real phrasings flow back into the training set after launch |

Open technical questions: routing between models (sensitive data to an internal model), multiple languages, configurable health-check rules; the RL probe set has to grow to at least 96 tasks; the "false-positive rate rose" category needs more test tasks. Everything else depends on the using team: labelling the external validation set, collecting real baselines, and a read-only parallel comparison.

## 8. Roadmap

| | This quarter | Next quarter | Later |
|---|---|---|---|
| Features | Evidence pack, structured conclusion entry, shadow conclusions | Suggestions opened by category, health-check alerts | Confirmation mode, change drafts, a second operations team |
| Knowledge | Playbook and metric definitions written into prompts and tool descriptions by hand | Retrieval knowledge base of metric definitions | Definition owners maintain the entries themselves |
| Foundations | Evaluation set and grader, harness v2.1, SFT | External validation set, release regression, asymmetric escalation penalty | Gated online learning, internal model routing, configurable health checks |
| Ecosystem | Read-only platform tools connected | Approval-flow integration, evidence-pack export | Playbooks from other governance teams |

The full document also covers the interfaces to specialized components (2.7), a glossary (2.10) and the engineering detail of human labelling (6.5).
