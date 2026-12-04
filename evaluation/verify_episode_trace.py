"""Deterministic replay verifier for Liar's Dice episode traces.

The verifier accepts a JSON object with ``seed``, optional ``start_player``,
``actions`` and optional ``final_reward_player0``. Each action row may either
be a bare action or contain ``player`` plus an ``action`` object. It replays
the exact game logic and reports whether the action sequence is legal,
terminal, and reward-consistent.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

try:
    from ..game import LiarsDiceGame
except ImportError:  # direct script execution / dataset checkout use
    import sys as _sys

    _sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from game import LiarsDiceGame  # type: ignore


def _normalise_action_row(row: dict[str, Any]) -> tuple[int | None, dict[str, Any]]:
    if "action" in row:
        player = row.get("player")
        action = row["action"]
    else:
        player = row.get("player")
        action = row
    if not isinstance(action, dict):
        raise ValueError("each action row must contain an action object")
    if "action_type" not in action and "type" in action:
        action = {**action, "action_type": action["type"]}
    return None if player is None else int(player), action


def verify_trace_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Replay one trace payload and return a machine-readable verdict."""
    errors: list[str] = []
    seed = payload.get("seed", payload.get("episode_seed"))
    if seed is None:
        return {
            "valid": False,
            "reward": 0.0,
            "error": "missing seed/episode_seed",
            "steps_replayed": 0,
        }
    start_player = payload.get("start_player")
    rows = payload.get("actions")
    if not isinstance(rows, list):
        return {
            "valid": False,
            "reward": 0.0,
            "error": "missing actions list",
            "steps_replayed": 0,
        }

    game = LiarsDiceGame(seed=int(seed))
    game.reset(seed=int(seed), start_player=start_player)
    steps = 0
    terminal_reward = 0.0
    try:
        for index, row in enumerate(rows):
            if not isinstance(row, dict):
                raise ValueError(f"action row {index} is not an object")
            player, action = _normalise_action_row(row)
            result = game.step(action, player=player)
            terminal_reward = float(result["reward_player0"])
            steps += 1
    except Exception as exc:  # report invalid traces without traceback noise
        errors.append(f"step {steps}: {exc}")

    if not game.done and not errors:
        errors.append("trace is not terminal")
    if len(rows) != steps:
        errors.append("not all actions replayed")

    claimed = payload.get("final_reward_player0", payload.get("reward"))
    reward_matches = None
    if claimed is not None:
        reward_matches = float(claimed) == terminal_reward
        if not reward_matches:
            errors.append(
                f"claimed final reward {claimed} does not match replayed reward {terminal_reward}"
            )

    valid = not errors and game.done
    return {
        "valid": valid,
        "reward": terminal_reward if valid else 0.0,
        "terminal_reward_player0": terminal_reward,
        "steps_replayed": steps,
        "done": game.done,
        "reward_matches_claim": reward_matches,
        "terminal_info": game.terminal_info,
        "error": "; ".join(errors) if errors else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="episode trace JSON file")
    parser.add_argument(
        "--output", type=Path, default=None, help="write verdict JSON here"
    )
    args = parser.parse_args(argv)

    payload = json.loads(args.trace.read_text())
    verdict = verify_trace_payload(payload)
    text = json.dumps(verdict, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    print(text)
    return 0 if verdict["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
