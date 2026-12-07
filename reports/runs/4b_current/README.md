# Qwen3-4B, current configuration: rerun of 2026-12-07

Per-task records from one fresh GPU run of the configuration that section 16 of
`reports/posttrain_report.md` names as the current version.

## What was run

- Base model `Qwen/Qwen3-4B`, LoRA r=16, supervised fine-tuning for 2 epochs, seeds 1 and 2.
- Training data: 831 attribution demonstrations (32 train worlds, rare classes oversampled) plus
  306 policy-to-strategy (P2S) demonstrations, mixed. 569 steps and about 79 minutes per seed.
- Evaluation: Harness v2, vLLM, 194 attribution test tasks and 150 P2S test tasks, for the untrained
  base model and for both seeds.
- Command: `python posttrain/gpu/runpod_ctl.py create --stage B1 --models Qwen/Qwen3-4B --seeds "1 2"
  --env "EXTRA_TRAIN=16 AUGMENT_RARE=1 SFT_EPOCHS=2 SAVE_LORA=1" --max-hours 4.5` (plus the two secret flags).
- Pod `q6pv1vpu9p7oj5`, one NVIDIA A40 (Runpod secure cloud, US$0.59/h), image `vllm/vllm-openai:latest`.
- Repository commit the pod ran: `4aba27b56b6c0a1cbb8f91a98a36ea18d19c28e7` (see `commit.txt`).

## Results

Counts are rows with `pass` true in the `eval_*` and `p2s_eval_*` files in this folder.

| Model | Attribution passed | P2S passed |
|---|---|---|
| Untrained Qwen3-4B | 7/194 | 33/150 |
| SFT seed 1 | 184/194 | 147/150 |
| SFT seed 2 | 187/194 | 147/150 |

Two base-model attribution tasks (`w27-11`, `w28-11`) ended in a grader error and count as failures here;
`summary_base_v2_qwen3_4b_test.json` leaves them out and reports 7 of 192.

## Comparison with section 16 of the report

| | Report, section 16 | This run |
|---|---|---|
| Attribution, seed 1 / seed 2 | 182 / 186 | 184 / 187 |
| P2S, seed 1 / seed 2 | 147 / 136 | 147 / 147 |
| Untrained base, attribution | 7/194 (section 9), 6/192 (section 10) | 7/194 (7/192 graded) |
| Untrained base, P2S | 24/150 (section 9), 31/150 (section 10) | 33/150 |

Attribution is within 2 tasks of the report for both seeds, and P2S seed 1 is identical. P2S seed 2 is
11 tasks higher than the earlier run (147 against 136); the report already describes that seed's P2S result
as unstable on the unseen phrasing of the "new market rule" class, so this is one more sample of that
spread, not an improvement. GPU training is not bit-for-bit repeatable, so numbers a few tasks apart are expected.

## Time and cost

- Pod wall time 3 h 13 min (created 01:41 UTC, job done 04:46 UTC, terminated 04:54 UTC).
- Account balance went down by US$1.99 in total. That includes a first pod (`b2cddc16dcbx70`) that was
  stopped after about 4 minutes so the run could be restarted with the Hugging Face upload switched on.

## Adapters

The two LoRA adapters were uploaded from inside the pod to the address in `hf_repo.txt`:
https://huggingface.co/DekunSun/live-governance-agent-qwen3-4b-lora (folders `seed1/` and `seed2/`).
They are not stored in this repository.

## Files

- `eval_*_test.jsonl`, `p2s_eval_*_test.jsonl`: one row per test task, with the full transcript and grader checks.
- `summary_*_test.json`: overall and per-category scores for attribution.
- `triage_*`, `p2s_triage_*`: failure classification, as text and as JSON.
- `train_log_*.jsonl`: training loss per step for each seed.
- `LOG.txt`, `commit.txt`, `MANIFEST.txt`, `hf_repo.txt`: pod job log, commit, list of files the pod produced, adapter address.

Not committed: vLLM and boot logs, the result bundle, and the adapter archives.
