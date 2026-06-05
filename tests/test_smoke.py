import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from src.env.market_making_env import MarketMakingEnv
from src.agents.avellaneda_stoikov import AvellanedaStoikovAgent
from src.analysis.rollout import run_episode, run_n_episodes
from src.analysis.policy_grid import extract_policy_grid


def test_ppo_smoke_train():
    env = make_vec_env(MarketMakingEnv, n_envs=2, seed=0)
    model = PPO("MlpPolicy", env, n_steps=64, batch_size=32, n_epochs=2, verbose=0)
    model.learn(total_timesteps=512)


def test_as_rollout():
    env = MarketMakingEnv()
    agent = AvellanedaStoikovAgent()
    df = run_episode(env, agent, seed=0)
    assert len(df) > 0
    assert set(["step", "pnl", "inventory", "bid_action", "ask_action"]).issubset(df.columns)


def test_ppo_rollout():
    env_single = MarketMakingEnv()
    env_vec = make_vec_env(MarketMakingEnv, n_envs=2, seed=0)
    model = PPO("MlpPolicy", env_vec, n_steps=64, batch_size=32, n_epochs=2, verbose=0)
    model.learn(total_timesteps=256)
    df = run_episode(env_single, model, seed=0)
    assert len(df) > 0


def test_run_n_episodes():
    env = MarketMakingEnv(episode_length=50)
    agent = AvellanedaStoikovAgent()
    df = run_n_episodes(env, agent, n=3, seed_start=0)
    assert df["episode"].nunique() == 3


def test_policy_grid_as():
    agent = AvellanedaStoikovAgent()
    grid = extract_policy_grid(agent)
    assert "bid_ticks" in grid
    assert grid["bid_ticks"].shape == (9, 9)
    assert np.all(grid["bid_ticks"] >= 1) and np.all(grid["bid_ticks"] <= 6)


def test_policy_grid_ppo():
    env_vec = make_vec_env(MarketMakingEnv, n_envs=2, seed=0)
    model = PPO("MlpPolicy", env_vec, n_steps=64, batch_size=32, n_epochs=2, verbose=0)
    model.learn(total_timesteps=256)
    grid = extract_policy_grid(model)
    assert grid["ask_ticks"].shape == (9, 9)
