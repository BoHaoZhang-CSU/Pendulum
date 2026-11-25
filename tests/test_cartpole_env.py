import unittest

import numpy as np

from cartpole.cartpole_env import CartPoleEnv
from cartpole.paths import MODEL_PATH


class CartPoleEnvTests(unittest.TestCase):
    def test_reset_and_step_return_gymnasium_values(self):
        env = CartPoleEnv()
        self.addCleanup(env.close)

        observation, info = env.reset(seed=42)
        self.assertEqual(observation.shape, env.observation_space.shape)
        self.assertEqual(info, {})

        observation, reward, terminated, truncated, info = env.step(
            np.zeros(env.action_space.shape, dtype=np.float32)
        )
        self.assertEqual(observation.shape, env.observation_space.shape)
        self.assertIsInstance(reward, float)
        self.assertIsInstance(terminated, bool)
        self.assertIsInstance(truncated, bool)
        self.assertEqual(info, {})

    def test_model_asset_is_available(self):
        self.assertTrue(MODEL_PATH.is_file())


if __name__ == "__main__":
    unittest.main()
