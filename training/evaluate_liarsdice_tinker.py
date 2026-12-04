"""Independent held-out evaluation for base and Tinker-trained Liar's Dice policies."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import tinker
from tinker_cookbook import renderers
from tinker_cookbook.completers import TinkerTokenCompleter
from tinker_cookbook.rl.message_env import EnvFromMessageEnv
from tinker_cookbook.rl.rollouts import do_single_rollout
from tinker_cookbook.tokenizer_utils import get_tokenizer

from training.liarsdice_tinker_env import LiarsDiceMessageEnv, load_tasks


async def evaluate_policy(
    *,
    service_client: tinker.ServiceClient,
    renderer,
    label: str,
    model_path: str | None,
    base_model: str,
    tasks: list[dict],
    max_tokens: int,
    temperature: float,
    replicates: int,
) -> dict:
    if model_path is None:
        sampling_client = await service_client.create_sampling_client(base_model=base_model)
    else:
        sampling_client = await service_client.create_sampling_client(model_path=model_path)

    async def one(task: dict, replicate: int):
        message_env = LiarsDiceMessageEnv(
            seed=int(task["seed"]),
            start_player=int(task.get("start_player", 0)),
            opponent=task.get("opponent", "random"),
            opponent_offset=replicate,
        )
        env = EnvFromMessageEnv(
            renderer,
            message_env,
            failed_parse_reward=-1.0,
            terminate_on_parse_error=True,
            max_trajectory_tokens=4096,
            max_generation_tokens=max_tokens,
            context_overflow_reward=-1.0,
        )
        policy = TinkerTokenCompleter(sampling_client, max_tokens=max_tokens, temperature=temperature)
        traj = await do_single_rollout(policy, env)
        rewards = [t.reward for t in traj.transitions]
        metrics = {}
        for t in traj.transitions:
            metrics.update(t.metrics)
        return {
            "task_id": task.get("task_id"),
            "seed": task["seed"],
            "opponent": task.get("opponent", "random"),
            "reward": sum(rewards),
            "win": float(sum(rewards) > 0.5),
            "turns": len(traj.transitions),
            "valid_action": metrics.get("valid_action", 0.0),
            "parse_error": metrics.get("parse_error", 0.0),
            "illegal_action": metrics.get("illegal_action", 0.0),
        }

    rows = await asyncio.gather(
        *[one(task, replicate) for replicate in range(replicates) for task in tasks]
    )
    n = len(rows)
    return {
        "label": label,
        "model_path": model_path,
        "episodes": n,
        "mean_reward": sum(r["reward"] for r in rows) / n,
        "win_rate": sum(r["win"] for r in rows) / n,
        "valid_action_rate": sum(r["valid_action"] for r in rows) / n,
        "parse_error_rate": sum(r["parse_error"] for r in rows) / n,
        "illegal_action_rate": sum(r["illegal_action"] for r in rows) / n,
        "mean_turns": sum(r["turns"] for r in rows) / n,
        "rows": rows,
    }


async def run() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--renderer", default="qwen3_5_disable_thinking")
    parser.add_argument("--trained-sampler-path", required=True)
    parser.add_argument("--tasks", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--replicates", type=int, default=1)
    args = parser.parse_args()

    tokenizer = get_tokenizer(args.model)
    renderer = renderers.get_renderer(args.renderer, tokenizer=tokenizer)
    service_client = tinker.ServiceClient()
    results = []
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        for task_path in args.tasks:
            tasks = load_tasks(Path(task_path), shuffle_seed=None)
            for label, model_path in [
                ("base", None),
                ("trained", args.trained_sampler_path),
            ]:
                result = await evaluate_policy(
                    service_client=service_client,
                    renderer=renderer,
                    label=f"{label}:{Path(task_path).stem}",
                    model_path=model_path,
                    base_model=args.model,
                    tasks=tasks,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    replicates=args.replicates,
                )
                results.append(result)
                out.write_text(json.dumps({"config": vars(args), "results": results + [result]}, indent=2))
                print(
                    result["label"],
                    "mean_reward",
                    round(result["mean_reward"], 4),
                    "win_rate",
                    round(result["win_rate"], 4),
                    "valid",
                    round(result["valid_action_rate"], 4),
                )
    finally:
        close_result = service_client.close("success")
        if hasattr(close_result, "result"):
            close_result.result()
    out.write_text(json.dumps({"config": vars(args), "results": results}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    asyncio.run(run())
