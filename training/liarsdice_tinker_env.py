"""Tinker RL environment wrapper for Liar's Dice 2D5F.

This is a training-side textual agent interface over the same game mechanics as
the packaged OpenEnv server. It deliberately exposes only private dice, public
bid history and legal actions: never episode seeds or opponent dice.
"""

from __future__ import annotations

import random
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import chz

# Allow running both from the package root and from the repository root.
_PACKAGE_PARENT = str(Path(__file__).resolve().parents[2])
if _PACKAGE_PARENT not in sys.path:
    sys.path.insert(0, _PACKAGE_PARENT)

from tinker_cookbook import renderers  # noqa: E402
from tinker_cookbook.renderers.base import Message  # noqa: E402
from tinker_cookbook.rl.message_env import (  # noqa: E402
    EnvFromMessageEnv,
    MessageEnv,
    MessageStepResult,
)
from tinker_cookbook.rl.types import (  # noqa: E402
    Env,
    EnvGroupBuilder,
    Metrics,
    RLDataset,
    RLDatasetBuilder,
    Trajectory,
)
from tinker_cookbook.tokenizer_utils import get_tokenizer  # noqa: E402

from liarsdice_openenv.game import LiarsDiceGame, choose_heuristic_action  # noqa: E402

_ACTION_RE = re.compile(r"ACTION\s*:\s*(BID\s+([1-4])\s+([1-5])|CALL)\b", re.IGNORECASE)


def _action_list_text(legal_actions: list[dict]) -> str:
    parts = []
    for action in legal_actions:
        if action["action_type"] == "call":
            parts.append("CALL")
        else:
            parts.append(f"BID {action['quantity']} {action['face']}")
    return ", ".join(parts)


def _history_text(history: list[dict]) -> str:
    if not history:
        return "none"
    return ", ".join(
        f"p{row['player']} bid {row['quantity']}x{row['face']}" for row in history
    )


class LiarsDiceMessageEnv(MessageEnv):
    """One adversarial Liar's Dice episode as a message-level environment."""

    def __init__(
        self,
        seed: int,
        start_player: int,
        opponent: str = "random",
        opponent_offset: int = 0,
        max_turns: int = 32,
    ):
        self.seed = seed
        self.start_player = start_player
        self.opponent = opponent
        self.max_turns = max_turns
        self.example_id = (
            f"liarsdice-seed{seed}-start{start_player}-opp{opponent_offset}"
        )
        self.game = LiarsDiceGame(seed=seed)
        self.game.reset(seed=seed, start_player=start_player)
        self.opponent_rng = random.Random(seed + 1000003 + opponent_offset)
        self.messages: list[Message] = []
        self.turns = 0
        self.invalid_actions = 0
        self._run_opponent_turns()

    def _opponent_action(self) -> dict:
        legal = self.game.legal_actions()
        bids = [a for a in legal if a["action_type"] == "bid"]
        if self.opponent == "first_bid_then_call" and self.game.last_bid is not None:
            return {"action_type": "call"}
        if self.opponent == "heuristic":
            return choose_heuristic_action(self.game, 1, self.opponent_rng)
        return self.opponent_rng.choice(bids or legal)

    def _run_opponent_turns(self) -> float:
        reward = 0.0
        while not self.game.done and self.game.active_player == 1:
            result = self.game.step(self._opponent_action(), player=1)
            reward = result["reward_player0"]
        return reward

    def _state_prompt(self, initial: bool = False) -> str:
        snap = self.game.snapshot()
        current = (
            "none"
            if snap["last_bid"] is None
            else f"{snap['last_bid']['quantity']}x{snap['last_bid']['face']}"
        )
        preamble = (
            "You are player 0 in two-player Liar's Dice 2D5F. Each player has two hidden dice; "
            "faces are 1-5 and face 5 is wild unless the called face is 5. Players alternate raising "
            "the bid lexicographically (higher quantity, or same quantity with higher face). CALL ends "
            "the round: the caller wins if the current bid is false and loses if it is true. Reward is "
            "+1 for a win and -1 for a loss.\n\n"
            "Respond with exactly one action and nothing else, in one of these forms:\n"
            "ACTION: BID <quantity> <face>\n"
            "ACTION: CALL\n\n"
            if initial
            else ""
        )
        return (
            preamble
            + f"Your private dice: {snap['dice'][0]}\n"
            + f"Public bid history: {_history_text(snap['bid_history'])}\n"
            + f"Current bid: {current}\n"
            + f"Legal actions: {_action_list_text(snap['legal_actions'])}\n"
            + "Choose the action with the best expected terminal reward. Example format: ACTION: BID 1 2"
        )

    async def initial_observation(self) -> list[Message]:
        self.messages = [{"role": "user", "content": self._state_prompt(initial=True)}]
        return self.messages

    async def step(self, message: Message) -> MessageStepResult:
        content = renderers.get_text_content(message)
        self.messages.append(message)
        match = _ACTION_RE.search(content)
        if not match:
            self.invalid_actions += 1
            return MessageStepResult(
                reward=-1.0,
                episode_done=True,
                next_messages=self.messages,
                metrics={"parse_error": 1.0, "valid_action": 0.0, "terminal_win": 0.0},
                logs={
                    "raw_response": content[:500],
                    "failure": "missing ACTION: BID q f or ACTION: CALL",
                },
            )
        if match.group(1).strip().upper() == "CALL":
            action = {"action_type": "call"}
            action_text = "CALL"
        else:
            action = {
                "action_type": "bid",
                "quantity": int(match.group(2)),
                "face": int(match.group(3)),
            }
            action_text = f"BID {action['quantity']} {action['face']}"

        try:
            result = self.game.step(action, player=0)
        except ValueError as exc:
            self.invalid_actions += 1
            return MessageStepResult(
                reward=-1.0,
                episode_done=True,
                next_messages=self.messages,
                metrics={
                    "illegal_action": 1.0,
                    "valid_action": 0.0,
                    "terminal_win": 0.0,
                },
                logs={
                    "raw_response": content[:500],
                    "failure": str(exc),
                    "parsed_action": action_text,
                },
            )

        reward = result["reward_player0"]
        valid_bonus = 0.0
        if not result["done"]:
            opponent_reward = self._run_opponent_turns()
            if self.game.done:
                reward = opponent_reward

        self.turns += 1
        done = bool(self.game.done)
        if not done and self.turns >= self.max_turns:
            done = True
            reward = -0.2

        terminal_win = float(done and reward > 0.5)
        metrics: Metrics = {
            "valid_action": 1.0,
            "terminal_win": terminal_win,
            "terminal_loss": float(done and reward < -0.5),
            "turns": float(self.turns),
        }
        logs = {"parsed_action": action_text}
        if self.game.terminal_info:
            logs["terminal_info"] = str(self.game.terminal_info)

        if not done:
            self.messages.append({"role": "user", "content": self._state_prompt()})
        return MessageStepResult(
            reward=reward + valid_bonus,
            episode_done=done,
            next_messages=self.messages,
            metrics=metrics,
            logs=logs,
        )


@dataclass(frozen=True)
class LiarsDiceEnvGroupBuilder(EnvGroupBuilder):
    seed: int
    start_player: int
    opponent: str
    num_envs: int
    renderer: renderers.Renderer
    max_turns: int = 32
    dataset_name: str = "liarsdice"

    async def make_envs(self) -> Sequence[Env]:
        envs = []
        for i in range(self.num_envs):
            message_env = LiarsDiceMessageEnv(
                seed=self.seed,
                start_player=self.start_player,
                opponent=self.opponent,
                opponent_offset=i,
                max_turns=self.max_turns,
            )
            envs.append(
                EnvFromMessageEnv(
                    self.renderer,
                    message_env,
                    failed_parse_reward=-1.0,
                    terminate_on_parse_error=True,
                    max_trajectory_tokens=4096,
                    max_generation_tokens=32,
                    context_overflow_reward=-0.2,
                )
            )
        return envs

    async def compute_group_rewards(
        self, trajectory_group: list[Trajectory], env_group: Sequence[Env]
    ) -> list[tuple[float, Metrics]]:
        return [(0.0, {}) for _ in trajectory_group]

    def logging_tags(self) -> list[str]:
        return [self.dataset_name, self.opponent]


class LiarsDiceRLDataset(RLDataset):
    def __init__(
        self,
        tasks: list[dict],
        batch_size: int,
        group_size: int,
        renderer: renderers.Renderer,
        max_turns: int,
    ):
        self.tasks = tasks
        self.batch_size = batch_size
        self.group_size = group_size
        self.renderer = renderer
        self.max_turns = max_turns

    def get_batch(self, index: int) -> Sequence[EnvGroupBuilder]:
        start = index * self.batch_size
        end = min((index + 1) * self.batch_size, len(self.tasks))
        if start >= end:
            raise IndexError("batch index out of range")
        return [
            LiarsDiceEnvGroupBuilder(
                seed=int(task["seed"]),
                start_player=int(task.get("start_player", 0)),
                opponent=task.get("opponent", "random"),
                num_envs=self.group_size,
                renderer=self.renderer,
                max_turns=self.max_turns,
                dataset_name="liarsdice_" + task.get("split", "train"),
            )
            for task in self.tasks[start:end]
        ]

    def __len__(self) -> int:
        return (len(self.tasks) + self.batch_size - 1) // self.batch_size


def load_tasks(path: Path, shuffle_seed: int | None = None) -> list[dict]:
    import json

    tasks = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(tasks)
    return tasks


@chz.chz
class LiarsDiceDatasetBuilder(RLDatasetBuilder):
    batch_size: int
    model_name_for_tokenizer: str
    renderer_name: str
    group_size: int
    train_path: str
    heldout_path: str
    seed: int = 0
    max_turns: int = 32
    train_task_limit: int | None = None

    async def __call__(self) -> tuple[LiarsDiceRLDataset, LiarsDiceRLDataset]:
        tokenizer = get_tokenizer(self.model_name_for_tokenizer)
        renderer = renderers.get_renderer(self.renderer_name, tokenizer=tokenizer)
        train_tasks = load_tasks(Path(self.train_path), shuffle_seed=self.seed)
        if self.train_task_limit is not None:
            train_tasks = train_tasks[: self.train_task_limit]
        heldout_tasks = load_tasks(Path(self.heldout_path), shuffle_seed=None)
        return (
            LiarsDiceRLDataset(
                train_tasks, self.batch_size, self.group_size, renderer, self.max_turns
            ),
            LiarsDiceRLDataset(
                heldout_tasks, self.batch_size, 1, renderer, self.max_turns
            ),
        )
