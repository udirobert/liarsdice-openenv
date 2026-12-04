"""Small capped Tinker RL pilot for Liar's Dice."""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime
from pathlib import Path

from tinker_cookbook import checkpoint_utils
from tinker_cookbook.rl.train import Config, main
from training.liarsdice_tinker_env import LiarsDiceDatasetBuilder


async def run() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--renderer", default=None)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--groups-per-batch", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--train-task-limit", type=int, default=32)
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-path", default=None)
    parser.add_argument("--train-path", default=None)
    parser.add_argument("--heldout-path", default=None)
    args = parser.parse_args()

    renderer_name = (
        await checkpoint_utils.resolve_renderer_name_from_checkpoint_or_default_async(
            model_name=args.model,
            explicit_renderer_name=args.renderer,
            load_checkpoint_path=None,
        )
    )
    root = Path(__file__).resolve().parents[1]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = args.log_path or str(
        Path.home() / "tinker-runs" / f"liarsdice-pilot-{stamp}"
    )
    builder = LiarsDiceDatasetBuilder(
        batch_size=args.groups_per_batch,
        model_name_for_tokenizer=args.model,
        renderer_name=renderer_name,
        group_size=args.group_size,
        train_path=args.train_path or str(root / "tasks" / "train.jsonl"),
        heldout_path=args.heldout_path or str(root / "tasks" / "heldout.jsonl"),
        seed=args.seed,
        train_task_limit=args.train_task_limit,
    )
    config = Config(
        learning_rate=args.learning_rate,
        dataset_builder=builder,
        model_name=args.model,
        recipe_name="liarsdice_tinker_pilot",
        renderer_name=renderer_name,
        lora_rank=args.lora_rank,
        max_tokens=args.max_tokens,
        temperature=1.0,
        log_path=log_path,
        eval_every=args.eval_every,
        save_every=args.save_every,
        loss_fn="stable_reinforce",
        max_steps=args.max_steps,
        session_name=f"liarsdice-pilot-{stamp}",
    )
    print(f"log_path={log_path}")
    print(f"renderer={renderer_name}")
    await main(config)


if __name__ == "__main__":
    asyncio.run(run())
