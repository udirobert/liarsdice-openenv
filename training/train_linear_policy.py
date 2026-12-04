"""Train a small linear policy on the packaged Liar's Dice environment.

This is deliberately tiny and CPU-only. It uses black-box random-search
reinforcement learning on the training task seeds and evaluates once on the
held-out task seeds. The policy consumes only agent-visible information:
private dice, public bid history and legal actions. It never consumes the
episode seed or hidden dice.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

try:
    from ..evaluation.verify_episode_trace import verify_trace_payload
    from ..models import LiarsDiceAction
    from ..server.liarsdice_environment import LiarsDiceEnvironment
except ImportError:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from evaluation.verify_episode_trace import verify_trace_payload  # type: ignore
    from models import LiarsDiceAction  # type: ignore
    from server.liarsdice_environment import LiarsDiceEnvironment  # type: ignore

FEATURE_NAMES = [
    "bias",
    "is_call",
    "quantity_over_4",
    "face_over_5",
    "is_wild_face",
    "is_minimal_bid",
    "overbid_margin_over_4",
    "own_matching_dice_over_4",
    "history_len_over_20",
    "call_x_overbid",
    "bid_x_overbid",
    "opening_bid",
    "quantity_at_least_3",
]
DIM = len(FEATURE_NAMES)
WILD_FACE = 5


def _bid_match_estimate(face: int, private_dice: list[int]) -> tuple[int, float]:
    if face == WILD_FACE:
        own = sum(1 for die in private_dice if die == WILD_FACE)
        expected_opponent = 2 * (1 / 5)
    else:
        own = sum(1 for die in private_dice if die in (face, WILD_FACE))
        expected_opponent = 2 * (2 / 5)
    return own, expected_opponent


def _features(
    action: dict[str, Any],
    *,
    private_dice: list[int],
    bid_history: list[dict[str, Any]],
    legal_actions: list[dict[str, Any]],
) -> np.ndarray:
    is_call = 1.0 if action["action_type"] == "call" else 0.0
    last_bid = bid_history[-1] if bid_history else None
    if is_call:
        quantity = int(last_bid["quantity"])
        face = int(last_bid["face"])
    else:
        quantity = int(action["quantity"])
        face = int(action["face"])
    own, expected_opponent = _bid_match_estimate(face, private_dice)
    overbid = (quantity - own - expected_opponent) / 4.0
    first_bid = next((a for a in legal_actions if a["action_type"] == "bid"), None)
    minimal = 1.0 if not is_call and first_bid == action else 0.0
    return np.array(
        [
            1.0,
            is_call,
            quantity / 4.0,
            face / 5.0,
            1.0 if face == WILD_FACE else 0.0,
            minimal,
            overbid,
            own / 4.0,
            len(bid_history) / 20.0,
            is_call * overbid,
            (1.0 - is_call) * overbid,
            1.0 if last_bid is None else 0.0,
            1.0 if quantity >= 3 else 0.0,
        ],
        dtype=np.float64,
    )


def action_logits(weights: np.ndarray, observation: Any) -> np.ndarray:
    rows = [
        _features(
            action,
            private_dice=list(observation.private_dice),
            bid_history=list(observation.bid_history),
            legal_actions=list(observation.legal_actions),
        )
        for action in observation.legal_actions
    ]
    return np.asarray(rows, dtype=np.float64) @ weights


def select_action(
    weights: np.ndarray, observation: Any, rng: np.random.Generator | None = None
) -> dict[str, Any]:
    logits = action_logits(weights, observation)
    if rng is None:
        index = int(np.argmax(logits))
    else:
        shifted = logits - np.max(logits)
        probs = np.exp(shifted)
        probs = probs / probs.sum()
        index = int(rng.choice(len(probs), p=probs))
    return dict(observation.legal_actions[index])


def run_episode(
    weights: np.ndarray,
    task: dict[str, Any],
    max_steps: int = 64,
    policy_seed: int | None = None,
) -> dict[str, Any]:
    env = LiarsDiceEnvironment(
        mode="adversarial", opponent=task.get("opponent", "random")
    )
    obs = env.reset(
        seed=int(task["seed"]),
        start_player=int(task.get("start_player", 0)),
        mode="adversarial",
    )
    policy_rng = None if policy_seed is None else np.random.default_rng(policy_seed)
    steps = 0
    while not obs.done and steps < max_steps and obs.legal_actions:
        action = select_action(weights, obs, policy_rng)
        obs = env.step(LiarsDiceAction(**action))
        steps += 1
    reward = float(obs.reward or 0.0)
    return {
        "reward": reward,
        "steps": steps,
        "done": bool(obs.done),
        "terminal_info": obs.terminal_info,
        "observation": obs,
    }


def mean_reward(
    weights: np.ndarray,
    tasks: list[dict[str, Any]],
    *,
    samples_per_task: int = 1,
    policy_seed_offset: int = 0,
) -> tuple[float, list[float]]:
    rewards = []
    for task in tasks:
        task_rewards = [
            run_episode(
                weights,
                task,
                policy_seed=policy_seed_offset + int(task["seed"]) * 7919 + sample,
            )["reward"]
            for sample in range(samples_per_task)
        ]
        rewards.append(float(np.mean(task_rewards)))
    return float(np.mean(rewards)), rewards


def sample_episode_gradient(
    weights: np.ndarray, task: dict[str, Any], policy_seed: int, max_steps: int = 64
) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(policy_seed)
    env = LiarsDiceEnvironment(
        mode="adversarial", opponent=task.get("opponent", "random")
    )
    obs = env.reset(
        seed=int(task["seed"]),
        start_player=int(task.get("start_player", 0)),
        mode="adversarial",
    )
    steps = []
    while not obs.done and len(steps) < max_steps and obs.legal_actions:
        rows = np.asarray(
            [
                _features(
                    action,
                    private_dice=list(obs.private_dice),
                    bid_history=list(obs.bid_history),
                    legal_actions=list(obs.legal_actions),
                )
                for action in obs.legal_actions
            ],
            dtype=np.float64,
        )
        logits = rows @ weights
        logits = logits - np.max(logits)
        probs = np.exp(logits)
        probs = probs / probs.sum()
        index = int(rng.choice(len(probs), p=probs))
        steps.append((rows, index, probs))
        obs = env.step(LiarsDiceAction(**obs.legal_actions[index]))
    reward = float(obs.reward or 0.0)
    gradient = np.zeros_like(weights)
    for rows, index, probs in steps:
        gradient += rows[index] - probs @ rows
    return gradient, reward


def train_reinforce(
    base: np.ndarray,
    tasks: list[dict[str, Any]],
    *,
    iterations: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    samples_per_task: int,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    weights = base.copy()
    rng = np.random.default_rng(seed)
    initial_fit, _ = mean_reward(
        weights, tasks, samples_per_task=samples_per_task, policy_seed_offset=10_000
    )
    history = [{"iteration": 0, "train_reward": initial_fit}]
    for iteration in range(1, iterations + 1):
        batch_indices = rng.choice(
            len(tasks), size=min(batch_size, len(tasks)), replace=False
        )
        rows = [
            sample_episode_gradient(
                weights,
                tasks[int(index)],
                policy_seed=20_000 + iteration * 1000 + int(index),
            )
            for index in batch_indices
        ]
        batch_reward = float(np.mean([row[1] for row in rows]))
        baseline = batch_reward
        gradient = sum(
            (reward - baseline) * episode_gradient for episode_gradient, reward in rows
        ) / len(rows)
        weights += learning_rate * gradient
        if iteration % 25 == 0 or iteration == iterations:
            fit, _ = mean_reward(
                weights,
                tasks,
                samples_per_task=samples_per_task,
                policy_seed_offset=10_000,
            )
            history.append(
                {
                    "iteration": iteration,
                    "train_reward": fit,
                    "batch_reward": batch_reward,
                }
            )
    return weights, history


def terminal_trace(task: dict[str, Any], observation: Any) -> dict[str, Any]:
    actions = [
        {
            "player": int(row["player"]),
            "action": {
                "action_type": "bid",
                "quantity": int(row["quantity"]),
                "face": int(row["face"]),
            },
        }
        for row in observation.bid_history
    ]
    terminal = observation.terminal_info or {}
    if "caller" in terminal:
        actions.append(
            {
                "player": int(terminal["caller"]),
                "action": {"action_type": "call"},
            }
        )
    return {
        "seed": int(task["seed"]),
        "start_player": int(task.get("start_player", 0)),
        "actions": actions,
        "final_reward_player0": float(observation.reward or 0.0),
    }


def read_tasks(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def train_random_search(
    base: np.ndarray,
    tasks: list[dict[str, Any]],
    *,
    iterations: int,
    step_scale: float,
    seed: int,
    samples_per_task: int,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    best = base.copy()
    best_fit, _ = mean_reward(
        best, tasks, samples_per_task=samples_per_task, policy_seed_offset=10_000
    )
    history = [{"iteration": 0, "train_reward": best_fit, "accepted": True}]
    scale = float(step_scale)
    for iteration in range(1, iterations + 1):
        candidate = best + rng.normal(0.0, scale, size=DIM)
        fit, _ = mean_reward(
            candidate,
            tasks,
            samples_per_task=samples_per_task,
            policy_seed_offset=10_000,
        )
        accepted = fit > best_fit
        if accepted:
            best = candidate
            best_fit = fit
        elif iteration % 50 == 0:
            scale *= 0.75
        if iteration % 10 == 0 or accepted:
            history.append(
                {
                    "iteration": iteration,
                    "train_reward": best_fit,
                    "candidate_reward": fit,
                    "accepted": accepted,
                    "step_scale": scale,
                }
            )
    return best, history


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-file", type=Path, default=Path("tasks/train.jsonl"))
    parser.add_argument(
        "--heldout-file", type=Path, default=Path("tasks/heldout.jsonl")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("training/out"))
    parser.add_argument("--iterations", type=int, default=400)
    parser.add_argument("--train-count", type=int, default=100)
    parser.add_argument("--train-samples-per-task", type=int, default=3)
    parser.add_argument("--eval-samples-per-task", type=int, default=20)
    parser.add_argument("--step-scale", type=float, default=0.5)
    parser.add_argument(
        "--method", choices=["reinforce", "random-search"], default="reinforce"
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    started = time.time()
    train_tasks = read_tasks(args.train_file)[: args.train_count]
    heldout_tasks = read_tasks(args.heldout_file)
    base = np.zeros(DIM)
    base_train, base_train_rewards = mean_reward(
        base,
        train_tasks,
        samples_per_task=args.train_samples_per_task,
        policy_seed_offset=10_000,
    )
    if args.method == "reinforce":
        trained, history = train_reinforce(
            base,
            train_tasks,
            iterations=args.iterations,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            seed=args.seed,
            samples_per_task=args.train_samples_per_task,
        )
    else:
        trained, history = train_random_search(
            base,
            train_tasks,
            iterations=args.iterations,
            step_scale=args.step_scale,
            seed=args.seed,
            samples_per_task=args.train_samples_per_task,
        )
    train_reward, train_rewards = mean_reward(
        trained,
        train_tasks,
        samples_per_task=args.train_samples_per_task,
        policy_seed_offset=10_000,
    )
    base_heldout, base_heldout_rewards = mean_reward(
        base,
        heldout_tasks,
        samples_per_task=args.eval_samples_per_task,
        policy_seed_offset=50_000,
    )
    trained_heldout, trained_heldout_rewards = mean_reward(
        trained,
        heldout_tasks,
        samples_per_task=args.eval_samples_per_task,
        policy_seed_offset=50_000,
    )
    example_result = run_episode(
        trained,
        heldout_tasks[0],
        policy_seed=50_000 + int(heldout_tasks[0]["seed"]) * 7919,
    )
    example_trace = terminal_trace(heldout_tasks[0], example_result["observation"])
    example_verdict = verify_trace_payload(example_trace)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_payload = {
        "schema": "liarsdice-linear-policy/v1",
        "feature_names": FEATURE_NAMES,
        "base_weights": [float(x) for x in base],
        "trained_weights": [float(x) for x in trained],
        "action_selection": "softmax_over_linear_logits_of_legal_actions",
        "training_method": f"{args.method} reinforcement learning on packaged adversarial tasks",
        "train_file": str(args.train_file),
        "heldout_file": str(args.heldout_file),
    }
    eval_payload = {
        "schema": "liarsdice-linear-policy-eval/v1",
        "generated_at_unix": started,
        "wall_time_s": time.time() - started,
        "training": {
            "method": args.method,
            "iterations": args.iterations,
            "train_count": len(train_tasks),
            "train_samples_per_task": args.train_samples_per_task,
            "eval_samples_per_task": args.eval_samples_per_task,
            "step_scale": args.step_scale,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "random_seed": args.seed,
            "base_train_reward": base_train,
            "trained_train_reward": train_reward,
            "base_train_rewards": base_train_rewards,
            "trained_train_rewards": train_rewards,
            "history": history,
        },
        "heldout": {
            "task_count": len(heldout_tasks),
            "base_mean_reward": base_heldout,
            "trained_mean_reward": trained_heldout,
            "delta": trained_heldout - base_heldout,
            "base_rewards": base_heldout_rewards,
            "trained_rewards": trained_heldout_rewards,
            "tasks": heldout_tasks,
        },
        "reward_hacking_check": {
            "inputs_used": FEATURE_NAMES,
            "episode_seed_used_as_feature": False,
            "hidden_dice_used_as_feature": False,
            "note": "The policy consumes only private dice, public bid history and legal actions. Episode seeds select tasks but are not model inputs.",
            "example_trace_verified": bool(example_verdict["valid"]),
            "example_verdict": example_verdict,
        },
    }
    (args.output_dir / "linear_policy.json").write_text(
        json.dumps(model_payload, indent=2) + "\n"
    )
    (args.output_dir / "heldout_eval.json").write_text(
        json.dumps(eval_payload, indent=2) + "\n"
    )
    (args.output_dir / "example_trace.json").write_text(
        json.dumps(example_trace, indent=2) + "\n"
    )
    (args.output_dir / "example_verdict.json").write_text(
        json.dumps(example_verdict, indent=2) + "\n"
    )
    print(json.dumps(eval_payload["heldout"], indent=2))
    print("train", {"base": base_train, "trained": train_reward})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
