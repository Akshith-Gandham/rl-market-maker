import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

from src.env.market_making_env import MarketMakingEnv


def test_env_api_compliance():
    from stable_baselines3.common.env_checker import check_env
    env = MarketMakingEnv()
    check_env(env, warn=True)


def test_reset_returns_correct_shape():
    env = MarketMakingEnv()
    obs, info = env.reset(seed=0)
    assert obs.shape == (5,)
    assert obs.dtype == np.float32
    assert isinstance(info, dict)


def test_step_returns_five_tuple():
    env = MarketMakingEnv()
    env.reset(seed=0)
    result = env.step(env.action_space.sample())
    assert len(result) == 5
    obs, reward, terminated, truncated, info = result
    assert obs.shape == (5,)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)


def test_determinism():
    env1 = MarketMakingEnv()
    obs1, _ = env1.reset(seed=42)
    env2 = MarketMakingEnv()
    obs2, _ = env2.reset(seed=42)
    np.testing.assert_array_equal(obs1, obs2)


def test_truncated_at_episode_end():
    env = MarketMakingEnv(episode_length=5)
    env.reset(seed=0)
    for _ in range(4):
        _, _, terminated, truncated, _ = env.step(np.array([2, 2]))
        if terminated:
            return
    _, _, terminated, truncated, _ = env.step(np.array([2, 2]))
    assert truncated or terminated


def test_terminated_on_inventory_breach():
    env = MarketMakingEnv(max_inventory=2, episode_length=10_000)
    env.reset(seed=0)
    env.inventory = 3
    _, _, terminated, truncated, _ = env.step(np.array([0, 0]))
    assert terminated and not truncated


def test_info_has_final_fields_on_done():
    env = MarketMakingEnv(episode_length=3)
    env.reset(seed=0)
    info = {}
    for _ in range(3):
        _, _, terminated, truncated, info = env.step(np.array([2, 2]))
        if terminated or truncated:
            break
    assert "final_inventory" in info or "final_pnl" in info


def test_informed_fraction_no_crash():
    env = MarketMakingEnv(informed_fraction=0.5)
    env.reset(seed=0)
    for _ in range(100):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        if terminated or truncated:
            break


def test_observation_inventory_normalized():
    env = MarketMakingEnv(max_inventory=20)
    env.reset(seed=0)
    env.inventory = 10
    obs = env._obs()
    assert abs(obs[2] - 0.5) < 1e-6
