from __future__ import annotations

import unittest

from liarsdice_openenv.evaluation.verify_episode_trace import verify_trace_payload
from liarsdice_openenv.game import LiarsDiceGame


class VerifyEpisodeTraceTest(unittest.TestCase):
    def _make_terminal_trace(self):
        game = LiarsDiceGame(seed=42)
        game.reset(seed=42, start_player=0)
        rows = []
        final = 0.0
        while not game.done:
            player = game.active_player
            legal = game.legal_actions()
            action = legal[0]
            result = game.step(action)
            final = result["reward_player0"]
            rows.append({"player": player, "action": action})
        return {
            "seed": 42,
            "start_player": 0,
            "actions": rows,
            "final_reward_player0": final,
        }

    def test_valid_terminal_trace(self):
        verdict = verify_trace_payload(self._make_terminal_trace())
        self.assertTrue(verdict["valid"])
        self.assertTrue(verdict["done"])
        self.assertTrue(verdict["reward_matches_claim"])
        self.assertIn(verdict["terminal_reward_player0"], (-1.0, 1.0))

    def test_illegal_or_nonterminal_trace_fails_closed(self):
        trace = self._make_terminal_trace()
        trace["actions"] = trace["actions"][:-1]
        verdict = verify_trace_payload(trace)
        self.assertFalse(verdict["valid"])
        self.assertEqual(verdict["reward"], 0.0)

    def test_wrong_claimed_reward_fails(self):
        trace = self._make_terminal_trace()
        trace["final_reward_player0"] = -trace["final_reward_player0"]
        verdict = verify_trace_payload(trace)
        self.assertFalse(verdict["valid"])
        self.assertFalse(verdict["reward_matches_claim"])


if __name__ == "__main__":
    unittest.main()
