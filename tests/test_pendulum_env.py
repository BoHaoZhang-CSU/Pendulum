import unittest

import numpy as np

from pendulum.config import MODEL_PATH
from pendulum.pendulum_env import PendulumEnv


class PendulumEnvTests(unittest.TestCase):
    def test_reset_and_step_return_gymnasium_values(self):
        env = PendulumEnv()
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
