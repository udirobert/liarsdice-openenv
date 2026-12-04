import unittest

import random

from liarsdice_openenv.game import LiarsDiceGame, choose_heuristic_action


class LiarsDiceGameTest(unittest.TestCase):
    def test_opening_actions_and_bid_progression(self):
        game = LiarsDiceGame(seed=0)
        legal = game.legal_actions()
        self.assertEqual(len(legal), 20)
        self.assertNotIn({"action_type": "call"}, legal)
        game.step({"action_type": "bid", "quantity": 1, "face": 5})
        legal = game.legal_actions()
        self.assertIn({"action_type": "call"}, legal)
        self.assertNotIn({"action_type": "bid", "quantity": 1, "face": 5}, legal)
        self.assertIn({"action_type": "bid", "quantity": 2, "face": 1}, legal)

    def test_illegal_regression_rejected(self):
        game = LiarsDiceGame(seed=0)
        game.step({"action_type": "bid", "quantity": 2, "face": 3})
        with self.assertRaises(ValueError):
            game.step({"action_type": "bid", "quantity": 2, "face": 2})

    def test_exact_face_call(self):
        game = LiarsDiceGame(seed=1)
        game.dice = [[1, 2], [3, 4]]
        game.step({"action_type": "bid", "quantity": 2, "face": 1})
        result = game.step({"action_type": "call"})
        self.assertTrue(result["done"])
        info = result["snapshot"]["terminal_info"]
        self.assertEqual(info["matching_dice"], 1)
        self.assertFalse(info["bid_was_true"])
        self.assertEqual(info["winner"], 1)

    def test_wild_face_counts_for_nonwild_bid(self):
        game = LiarsDiceGame(seed=1)
        game.dice = [[1, 5], [2, 3]]
        game.step({"action_type": "bid", "quantity": 2, "face": 1})
        result = game.step({"action_type": "call"})
        info = result["snapshot"]["terminal_info"]
        self.assertEqual(info["matching_dice"], 2)
        self.assertTrue(info["bid_was_true"])
        self.assertEqual(info["winner"], 0)
        self.assertEqual(result["reward_player0"], 1.0)

    def test_wild_bid_counts_only_wild_dice(self):
        game = LiarsDiceGame(seed=1)
        game.dice = [[5, 5], [1, 2]]
        game.step({"action_type": "bid", "quantity": 2, "face": 5})
        result = game.step({"action_type": "call"})
        info = result["snapshot"]["terminal_info"]
        self.assertEqual(info["matching_dice"], 2)
        self.assertTrue(info["bid_was_true"])

    def test_deterministic_seed(self):
        a = LiarsDiceGame(seed=123).dice
        b = LiarsDiceGame(seed=123).dice
        self.assertEqual(a, b)

    def test_heuristic_action_is_legal_and_deterministic(self):
        for seed in range(10):
            game = LiarsDiceGame(seed=seed)
            action_a = choose_heuristic_action(game, 0, random.Random(seed))
            action_b = choose_heuristic_action(game, 0, random.Random(seed))
            self.assertEqual(action_a, action_b)
            self.assertIn(action_a, game.legal_actions())

    def test_heuristic_calls_implausible_bid(self):
        game = LiarsDiceGame(seed=1)
        game.dice = [[2, 3], [4, 4]]
        game.step({"action_type": "bid", "quantity": 4, "face": 1})
        action = choose_heuristic_action(game, 1, random.Random(0))
        self.assertEqual(action, {"action_type": "call"})

    def test_heuristic_prefers_supported_opening_bid(self):
        game = LiarsDiceGame(seed=1)
        game.dice = [[2, 2], [4, 4]]
        action = choose_heuristic_action(game, 0, random.Random(0))
        self.assertEqual(action["action_type"], "bid")
        self.assertIn(action, game.legal_actions())



if __name__ == "__main__":
    unittest.main()
