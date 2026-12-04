from __future__ import annotations

import random
from uuid import uuid4

from openenv.core.env_server.interfaces import Environment

try:
    from ..game import LiarsDiceGame, choose_heuristic_action
    from ..models import LiarsDiceAction, LiarsDiceObservation, LiarsDiceState
except ImportError:
    from game import LiarsDiceGame, choose_heuristic_action
    from models import LiarsDiceAction, LiarsDiceObservation, LiarsDiceState


def _action_dict(action: LiarsDiceAction) -> dict:
    if action.action_type == "call":
        return {"action_type": "call"}
    return {"action_type": "bid", "quantity": action.quantity, "face": action.face}


class LiarsDiceEnvironment(Environment):
    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(
        self, mode: str = "self_play", opponent: str = "random", seed: int | None = None
    ):
        self.mode = mode
        self.opponent = opponent
        self.base_seed = seed
        self.game = LiarsDiceGame(seed=seed)
        self.game._episode_index = -1
        self._opponent_rng = random.Random(seed)
        self._state = LiarsDiceState(episode_id=str(uuid4()), step_count=0)
        self._sync_state()

    def _sync_state(self):
        self._state.active_player = self.game.active_player
        self._state.mode = self.mode

    def _viewer(self) -> int:
        return self.game.active_player if self.mode == "self_play" else 0

    def _observation(
        self, reward: float = 0.0, done: bool = False
    ) -> LiarsDiceObservation:
        snap = self.game.snapshot()
        viewer = self._viewer()
        return LiarsDiceObservation(
            active_player=snap["active_player"],
            viewer=viewer,
            private_dice=[] if viewer not in (0, 1) else snap["dice"][viewer],
            bid_history=snap["bid_history"],
            last_bid=snap["last_bid"],
            legal_actions=snap["legal_actions"]
            if self.mode == "self_play" or snap["active_player"] == 0
            else [],
            mode=self.mode,
            terminal_info=snap["terminal_info"],
            done=done,
            reward=reward,
        )

    def reset(
        self, seed=None, episode_id=None, mode=None, **kwargs
    ) -> LiarsDiceObservation:
        if mode is not None:
            if mode not in ("self_play", "adversarial"):
                raise ValueError("mode must be self_play or adversarial")
            self.mode = mode
        opponent = kwargs.get("opponent")
        if opponent is not None:
            if opponent not in ("random", "first_bid_then_call", "heuristic"):
                raise ValueError("opponent must be random, first_bid_then_call, or heuristic")
            self.opponent = opponent
        self.game.reset(seed=seed, start_player=kwargs.get("start_player"))
        self._opponent_rng = random.Random((self.game.episode_seed + 1000003) % (2**63))
        self._state = LiarsDiceState(
            episode_id=episode_id or str(uuid4()), step_count=0
        )
        self._sync_state()
        if self.mode == "adversarial":
            self._run_opponent_turns()
        return self._observation(reward=0.0, done=self.game.done)

    def _opponent_action(self) -> dict:
        legal = self.game.legal_actions()
        bids = [a for a in legal if a["action_type"] == "bid"]
        if self.opponent == "first_bid_then_call" and self.game.last_bid is not None:
            return {"action_type": "call"}
        if self.opponent == "heuristic":
            return choose_heuristic_action(self.game, 1, self._opponent_rng)
        return self._opponent_rng.choice(bids or legal)

    def _run_opponent_turns(self) -> float:
        reward = 0.0
        while not self.game.done and self.game.active_player == 1:
            result = self.game.step(self._opponent_action(), player=1)
            reward = result["reward_player0"]
            self._state.step_count += 1
        return reward

    def step(
        self, action: LiarsDiceAction, timeout_s=None, **kwargs
    ) -> LiarsDiceObservation:
        if self.mode == "adversarial" and self.game.active_player != 0:
            raise ValueError("in adversarial mode the client controls player 0")
        result = self.game.step(_action_dict(action))
        reward = result["reward_player0"]
        self._state.step_count += 1
        if self.mode == "adversarial" and not result["done"]:
            reward = self._run_opponent_turns()
        self._sync_state()
        return self._observation(reward=reward, done=self.game.done)

    @property
    def state(self) -> LiarsDiceState:
        return self._state
