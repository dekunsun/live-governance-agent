# Qwen3-4B with the trace-audit demonstration fixes (DEMO_FIX=1), 2026-12-07

A follow-up to the [trace audit](../../trace_audit/README.md). Section 5 of that page has the question, the
reading rule written before the run, and the result. This is not the current version: the change did not raise
the pass rate, and the December run in [`../4b_current/`](../4b_current/) stays the reference.

- Same configuration as `4b_current` (Qwen3-4B, LoRA r=16, 2 epochs, seeds 1 and 2, 831 attribution plus 306
  policy-to-strategy demonstrations, Harness v2, same test sets). The only difference is `DEMO_FIX=1` when the
  attribution demonstrations are generated (`posttrain/tasks_v2.py`): same questions and answer cards, note labels
  from the rule engine's own test, exact repeat calls dropped. Checksum of the training file in `LOG.txt`.
- Command: `python posttrain/gpu/runpod_ctl.py create --stage B1 --models Qwen/Qwen3-4B --seeds "1 2"
  --env "EXTRA_TRAIN=16 AUGMENT_RARE=1 SFT_EPOCHS=2 SAVE_LORA=1 DEMO_FIX=1 SKIP_BASE=1 HF_PATH_PREFIX=demo_fix"
  --max-hours 4` (plus the two secret flags). Commit in `commit.txt`. The untrained base was not re-evaluated.
- Pod `pjpje7jp4166ok`, one NVIDIA A40 at US$0.59/h, 3 h 02 min, about US$1.8.

| | Attribution passed | Policy-to-strategy passed |
|---|---|---|
| Seed 1 | 184/194 | 144/150 |
| Seed 2 | 184/194 | 143/150 |

Adapters: `demo_fix/seed1` and `demo_fix/seed2` in
https://huggingface.co/DekunSun/live-governance-agent-qwen3-4b-lora. Files here follow the layout of `4b_current`.
