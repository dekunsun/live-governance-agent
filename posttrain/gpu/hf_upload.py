#!/usr/bin/env python3
"""Runs inside the Pod after B1: uploads the SFT LoRA adapters to the Hugging Face Hub.

Needs HF_TOKEN in the Pod's environment (a Runpod account secret, so the token never passes through the
controlling session). The repo is <token owner>/<HF_REPO_NAME>, created public if missing. Nothing is printed
that contains the token.

  python3 posttrain/gpu/hf_upload.py --lora-dir /root/work/lora --results /workspace/results --base Qwen/Qwen3-4B
"""
import argparse
import glob
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora-dir", required=True); ap.add_argument("--results", required=True); ap.add_argument("--base", required=True)
    ap.add_argument("--repo-name", default=os.environ.get("HF_REPO_NAME", "live-governance-agent-qwen3-4b-lora"))
    ap.add_argument("--path-prefix", default=os.environ.get("HF_PATH_PREFIX", ""), help="sub-folder for a variant run; the model card is left as it is")
    a = ap.parse_args()
    prefix = a.path_prefix.strip("/") + "/" if a.path_prefix.strip("/") else ""
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ["HF_TOKEN"])
    repo = f"{api.whoami()['name']}/{a.repo_name}"
    api.create_repo(repo, exist_ok=True, private=False)
    commit = open(os.path.join(a.results, "commit.txt")).read().strip() if os.path.exists(os.path.join(a.results, "commit.txt")) else "unknown"
    rows = []
    for d in sorted(glob.glob(os.path.join(a.lora_dir, "*_s*"))):
        seed = d.rsplit("_s", 1)[1]
        if not os.path.exists(os.path.join(d, "adapter_model.safetensors")):
            continue
        api.upload_folder(repo_id=repo, folder_path=d, path_in_repo=f"{prefix}seed{seed}", allow_patterns=["adapter_config.json", "adapter_model.safetensors", "train_log.jsonl"])
        line = f"| seed {seed} | `{prefix}seed{seed}/` |"
        for pre in ("eval_sft_v2_*_s%s_test.jsonl", "p2s_eval_sft_v2_*_s%s_test.jsonl"):
            f = [x for x in glob.glob(os.path.join(a.results, pre % seed)) if os.path.basename(x).startswith(pre[:4])]
            try:
                rs = [json.loads(l) for l in open(f[0])]; line += f" {sum(bool(r.get('pass')) for r in rs)}/{len(rs)} |"
            except Exception:
                line += " see repo |"
        rows.append(line)
    card = f"""---
base_model: {a.base}
library_name: peft
license: mit
tags: [lora, agent, tool-use, synthetic-data]
---
# LoRA adapters for the governance attribution agent ({a.base})

Adapters from the public prototype at https://github.com/dekunsun/live-governance-agent (commit `{commit}`).
LoRA r=16 on all attention and MLP projections, supervised fine-tuning on rule-engine demonstrations generated in
synthetic worlds (attribution demos plus policy-to-strategy demos, 2 epochs). All data is synthetic.

| Adapter | Path | Attribution tasks passed | P2S tasks passed |
|---|---|---|---|
{chr(10).join(rows)}

A task passes only if every check of the deterministic grader holds. Per-task records for these exact adapters are
in the GitHub repo under `reports/runs/`. Single runs vary by several tasks; read the report before comparing.
"""
    if prefix:   # a variant run: keep the main card, describe the variant next to its adapters
        card = f"Variant run `{prefix.rstrip('/')}` of commit `{commit}`.\n\n| Adapter | Path | Attribution tasks passed | P2S tasks passed |\n|---|---|---|---|\n" + "\n".join(rows) + "\n"
    api.upload_file(path_or_fileobj=card.encode(), path_in_repo=f"{prefix}README.md", repo_id=repo)
    open(os.path.join(a.results, "hf_repo.txt"), "w").write(f"https://huggingface.co/{repo}\n")
    print(f"uploaded {len(rows)} adapters to {repo}")


if __name__ == "__main__":
    main()
