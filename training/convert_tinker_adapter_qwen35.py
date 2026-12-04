"""Convert the downloaded Qwen3.5 Tinker adapter to a standard PEFT adapter.

This avoids downloading the full 9.3GB base model. It uses the small remote
safetensors index only to validate that every adapted target module exists.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file

TINKER_PREFIX = "base_model.model.model."
PEFT_PREFIX = "base_model.model.model.language_model."


def peft_name(tinker_key: str) -> str:
    if not tinker_key.startswith(TINKER_PREFIX):
        raise ValueError(f"unexpected Tinker key prefix: {tinker_key}")
    key = PEFT_PREFIX + tinker_key[len(TINKER_PREFIX) :]
    return key.replace("unembed_tokens.lora_", "embed_tokens.lora_")


def convert(input_path: Path, output_path: Path, base_model: str) -> None:
    raw = load_file(str(input_path / "adapter_model.safetensors"))
    raw_config = json.loads((input_path / "adapter_config.json").read_text())
    rank = int(raw_config["r"])
    alpha = int(raw_config["lora_alpha"])

    grouped: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
    output: dict[str, torch.Tensor] = {}
    for key, tensor in raw.items():
        if ".linear_attn.in_proj_q." in key or ".linear_attn.in_proj_k." in key or ".linear_attn.in_proj_v." in key:
            layer = key.split(".linear_attn.", 1)[0]
            role = key.split(".linear_attn.in_proj_", 1)[1].split(".lora_", 1)[0]
            matrix = "A" if ".lora_A." in key else "B"
            grouped[layer][f"{role}_{matrix}"] = tensor
        else:
            output[peft_name(key)] = tensor

    merged_qkv = 0
    for layer, tensors in sorted(grouped.items()):
        missing = {f"{role}_{matrix}" for role in "qkv" for matrix in "AB"} - set(tensors)
        if missing:
            raise ValueError(f"incomplete q/k/v adapter group for {layer}: {sorted(missing)}")
        q_a, k_a, v_a = tensors["q_A"], tensors["k_A"], tensors["v_A"]
        q_b, k_b, v_b = tensors["q_B"], tensors["k_B"], tensors["v_B"]
        if not (q_a.shape == k_a.shape == v_a.shape):
            raise ValueError(f"q/k/v LoRA A shapes differ for {layer}")
        merged_rank = q_a.shape[0] + k_a.shape[0] + v_a.shape[0]
        merged_a = torch.cat([q_a, k_a, v_a], dim=0)
        merged_b = torch.zeros(
            q_b.shape[0] + k_b.shape[0] + v_b.shape[0],
            merged_rank,
            dtype=q_b.dtype,
        )
        row = 0
        col = 0
        for b in (q_b, k_b, v_b):
            rows, cols = b.shape
            merged_b[row : row + rows, col : col + cols] = b
            row += rows
            col += cols
        module = f"{layer}.linear_attn.in_proj_qkv"
        module = module.replace("base_model.model.model.", "base_model.model.model.language_model.")
        output[f"{module}.lora_A.weight"] = merged_a
        output[f"{module}.lora_B.weight"] = merged_b
        merged_qkv += 1

    # Validate target modules against the small base-model weight index, not the weights.
    index_path = hf_hub_download(base_model, "model.safetensors.index.json")
    base_keys = set(json.loads(Path(index_path).read_text())["weight_map"])
    missing_targets = []
    target_modules = set()
    for key in output:
        if not key.startswith(PEFT_PREFIX) or ".lora_A." not in key:
            continue
        module = key[len(PEFT_PREFIX) :].replace(".lora_A.weight", "")
        target_modules.add(module.rsplit(".", 1)[-1])
        candidates = {f"model.language_model.{module}.weight"}
        if module == "embed_tokens":
            candidates.add("model.language_model.embed_tokens.weight")
        if not any(candidate in base_keys for candidate in candidates):
            missing_targets.append(module)
    if missing_targets:
        raise ValueError(f"adapted modules absent from base index: {missing_targets[:10]}")

    output_path.mkdir(parents=True, exist_ok=False)
    save_file(output, str(output_path / "adapter_model.safetensors"))
    qkv_rank = rank * 3
    config = {
        "peft_type": "LORA",
        "auto_mapping": None,
        "base_model_name_or_path": base_model,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "modules_to_save": None,
        "r": rank,
        "rank_pattern": {"in_proj_qkv": qkv_rank},
        "alpha_pattern": {"in_proj_qkv": alpha * 3},
        "target_modules": sorted(target_modules),
        "task_type": "CAUSAL_LM",
    }
    (output_path / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"wrote {len(output)} tensors to {output_path}")
    print(f"merged split q/k/v LoRA in {merged_qkv} linear-attention layers")
    print(f"target_modules={sorted(target_modules)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    args = parser.parse_args()
    convert(Path(args.input), Path(args.output), args.base_model)


if __name__ == "__main__":
    main()
