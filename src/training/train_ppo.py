import os
import sys
import yaml
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import (
    CheckpointCallback,
    EvalCallback,
    CallbackList,
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.env.market_making_env import MarketMakingEnv
from src.training.callbacks import InventoryStatsCallback


def _env_factory(cfg_env: dict):
    def _init():
        return MarketMakingEnv(**cfg_env)
    return _init


def train(config_path: str = "configs/default.yaml") -> PPO:
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cfg_env = cfg["env"]
    cfg_ppo = cfg["ppo"]

    os.makedirs("models", exist_ok=True)
    os.makedirs("models/best", exist_ok=True)
    os.makedirs(cfg_ppo["tensorboard_log"], exist_ok=True)
    os.makedirs("results/eval", exist_ok=True)

    train_env = make_vec_env(
        _env_factory(cfg_env),
        n_envs=cfg_ppo["n_envs"],
        seed=0,
    )

    eval_env = MarketMakingEnv(**cfg_env, seed=42)

    checkpoint_cb = CheckpointCallback(
        save_freq=max(1, cfg_ppo["checkpoint_freq"] // cfg_ppo["n_envs"]),
        save_path="models/",
        name_prefix="ppo_mm",
    )
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path="models/best/",
        log_path="results/eval/",
        eval_freq=max(1, cfg_ppo["eval_freq"] // cfg_ppo["n_envs"]),
        n_eval_episodes=20,
        deterministic=True,
        verbose=1,
    )
    inventory_cb = InventoryStatsCallback(verbose=0)
    callback = CallbackList([checkpoint_cb, eval_cb, inventory_cb])

    ppo_kwargs = {k: v for k, v in cfg_ppo.items()
                  if k not in ("n_envs", "total_timesteps", "checkpoint_freq", "eval_freq")}

    model = PPO(
        "MlpPolicy",
        train_env,
        **ppo_kwargs,
        verbose=1,
        seed=0,
    )

    model.learn(
        total_timesteps=cfg_ppo["total_timesteps"],
        callback=callback,
        progress_bar=True,
        tb_log_name="ppo_mm_run",
        log_interval=10,
    )

    model.save("models/ppo_mm_final")
    print("Model saved to models/ppo_mm_final.zip")
    return model
