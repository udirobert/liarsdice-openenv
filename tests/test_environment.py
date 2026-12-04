import unittest

try:
    from liarsdice_openenv.models import LiarsDiceAction
    from liarsdice_openenv.server.liarsdice_environment import LiarsDiceEnvironment
except ModuleNotFoundError:
    LiarsDiceAction = None
    LiarsDiceEnvironment = None


@unittest.skipIf(LiarsDiceEnvironment is None, "openenv is not installed")
class LiarsDiceEnvironmentTest(unittest.TestCase):
    def test_bid_fields_required(self):
        with self.assertRaises(ValueError):
            LiarsDiceAction(action_type="bid")

    def test_adversarial_opponent_deterministic_for_seed(self):
        outputs = []
        for _ in range(2):
            env = LiarsDiceEnvironment(seed=11, mode="adversarial")
            obs = env.reset(seed=11, start_player=1)
            outputs.append((obs.active_player, obs.private_dice, obs.bid_history))
        self.assertEqual(outputs[0], outputs[1])

    def test_pinned_start_player(self):
        env = LiarsDiceEnvironment(seed=5)
        self.assertEqual(env.reset(seed=5, start_player=1).active_player, 1)
        self.assertEqual(env.reset(seed=5, start_player=1).active_player, 1)

    def test_seed_not_exposed_to_agent(self):
        env = LiarsDiceEnvironment(mode="adversarial", seed=42)
        obs = env.reset(seed=42, start_player=0)
        self.assertFalse(hasattr(obs, "episode_seed"))
        self.assertFalse(hasattr(env.state, "episode_seed"))

    def test_reset_accepts_heuristic_opponent(self):
        env = LiarsDiceEnvironment(mode="adversarial", seed=11)
        env.reset(seed=11, start_player=1, opponent="heuristic")
        self.assertEqual(env.opponent, "heuristic")
        with self.assertRaises(ValueError):
            env.reset(seed=11, opponent="unknown")



if __name__ == "__main__":
    unittest.main()
