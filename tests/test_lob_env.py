import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from src.env.lob_market_making_env import LOBMarketMakingEnv


def test_lob_env_steps_against_current_engine():
    env = LOBMarketMakingEnv(seed=0)
    env.reset(seed=0)
    for _ in range(300):
        _, _, terminated, truncated, _ = env.step(np.array([1, 1]))
        if terminated or truncated:
            break
    assert env.step_count > 0
