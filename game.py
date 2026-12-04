from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, order=True)
class Bid:
    quantity: int
    face: int

    def as_dict(self) -> dict[str, int]:
        return {"quantity": self.quantity, "face": self.face}


class LiarsDiceGame:
    def __init__(
        self, dice_per_player: int = 2, num_faces: int = 5, seed: int | None = None
    ):
        if dice_per_player != 2 or num_faces != 5:
            raise ValueError(
                "this environment currently implements the paper-scoped LiDi 2D5F variant"
            )
        self.dice_per_player = dice_per_player
        self.num_faces = num_faces
        self.num_dice = 2 * dice_per_player
        self.wild_face = num_faces
        self._master_seed = seed
        self._episode_index = -1
        self.reset(seed=seed)

    def reset(
        self, seed: int | None = None, start_player: int | None = None
    ) -> dict[str, Any]:
        self._episode_index += 1
        if seed is None:
            seed = self._master_seed
        self.episode_seed = (
            seed if seed is not None else random.SystemRandom().randrange(2**63)
        )
        self.rng = random.Random(self.episode_seed)
        self.dice = [
            sorted(
                self.rng.randint(1, self.num_faces) for _ in range(self.dice_per_player)
            )
            for _ in range(2)
        ]
        self.active_player = (
            self._episode_index % 2 if start_player is None else start_player
        )
        if self.active_player not in (0, 1):
            raise ValueError("start_player must be 0 or 1")
        self.last_bid: Bid | None = None
        self.bid_history: list[dict[str, Any]] = []
        self.done = False
        self.terminal_info: dict[str, Any] | None = None
        return self.snapshot()

    def legal_actions(self) -> list[dict[str, Any]]:
        if self.done:
            return []
        actions = []
        if self.last_bid is None:
            start_q, start_face = 1, 1
        else:
            start_q, start_face = self.last_bid.quantity, 1
        for quantity in range(start_q, self.num_dice + 1):
            face_start = start_face
            if self.last_bid is not None and quantity == self.last_bid.quantity:
                face_start = self.last_bid.face + 1
            for face in range(face_start, self.num_faces + 1):
                actions.append(
                    {"action_type": "bid", "quantity": quantity, "face": face}
                )
        if self.last_bid is not None:
            actions.append({"action_type": "call"})
        return actions

    def snapshot(self) -> dict[str, Any]:
        return {
            "active_player": self.active_player,
            "dice": [list(x) for x in self.dice],
            "last_bid": None if self.last_bid is None else self.last_bid.as_dict(),
            "bid_history": [dict(x) for x in self.bid_history],
            "legal_actions": self.legal_actions(),
            "done": self.done,
            "terminal_info": self.terminal_info,
            "episode_seed": self.episode_seed,
        }

    @staticmethod
    def _normalize_action(action: dict[str, Any]) -> dict[str, Any]:
        action_type = action.get("type") or action.get("action_type")
        if action_type == "call":
            return {"action_type": "call"}
        if action_type == "bid":
            return {
                "action_type": "bid",
                "quantity": int(action.get("quantity", 0)),
                "face": int(action.get("face", 0)),
            }
        raise ValueError("action type must be 'bid' or 'call'")

    def _is_legal(self, action: dict[str, Any]) -> bool:
        return action in self.legal_actions()

    def step(self, action: dict[str, Any], player: int | None = None) -> dict[str, Any]:
        if self.done:
            raise ValueError("episode is already terminal; call reset()")
        actor = self.active_player if player is None else int(player)
        if actor != self.active_player:
            raise ValueError(
                f"player {actor} cannot act; active player is {self.active_player}"
            )
        action = self._normalize_action(action)
        if not self._is_legal(action):
            raise ValueError(
                f"illegal action {action!r}; legal actions are {self.legal_actions()!r}"
            )
        if action["action_type"] == "bid":
            bid = Bid(action["quantity"], action["face"])
            self.last_bid = bid
            self.bid_history.append({"player": actor, **bid.as_dict()})
            self.active_player = 1 - self.active_player
            return {"done": False, "reward_player0": 0.0, "snapshot": self.snapshot()}
        if self.last_bid is None:
            raise ValueError("cannot call before any bid")
        caller = actor
        bidder = 1 - caller
        matches = 0
        bid_is_wild = self.last_bid.face == self.wild_face
        for player_dice in self.dice:
            for die in player_dice:
                if die == self.last_bid.face or (
                    not bid_is_wild and die == self.wild_face
                ):
                    matches += 1
        bid_was_true = matches >= self.last_bid.quantity
        winner = bidder if bid_was_true else caller
        loser = 1 - winner
        reward_player0 = 1.0 if winner == 0 else -1.0
        self.done = True
        self.terminal_info = {
            "caller": caller,
            "bidder": bidder,
            "called_bid": self.last_bid.as_dict(),
            "matching_dice": matches,
            "bid_was_true": bid_was_true,
            "winner": winner,
            "loser": loser,
            "full_dice": [list(x) for x in self.dice],
            "reward_player0": reward_player0,
        }
        self.active_player = -1
        return {
            "done": True,
            "reward_player0": reward_player0,
            "snapshot": self.snapshot(),
        }


def choose_heuristic_action(game: LiarsDiceGame, player: int, rng: random.Random) -> dict[str, Any]:
    """Choose a legal action using only player's private dice and public bids.

    This is deliberately simple and transparent, but much stronger than a uniform
    random opponent: it calls bids that are implausible in expectation and otherwise
    prefers small raises supported by its own dice.
    """
    legal = game.legal_actions()
    bids = [a for a in legal if a["action_type"] == "bid"]
    own = game.dice[player]
    unknown_dice = game.num_dice - len(own)

    def expected_matches(face: int) -> float:
        own_matches = sum(
            1 for die in own if die == face or (face != game.wild_face and die == game.wild_face)
        )
        unknown_probability = 1 / game.num_faces if face == game.wild_face else 2 / game.num_faces
        return own_matches + unknown_dice * unknown_probability

    if game.last_bid is not None:
        required = game.last_bid.quantity
        expected = expected_matches(game.last_bid.face)
        if required >= expected + 0.15 or not bids:
            return {"action_type": "call"}

    if not bids:
        return {"action_type": "call"}
    rng.shuffle(bids)

    def bid_score(action: dict[str, Any]) -> float:
        face = int(action["face"])
        quantity = int(action["quantity"])
        support = sum(
            1 for die in own if die == face or (face != game.wild_face and die == game.wild_face)
        )
        return support - 0.45 * quantity - 0.03 * face + rng.random() * 0.01

    return max(bids, key=bid_score)
