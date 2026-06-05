import numpy as np
import pandas as pd

import gymnasium as gym


def run_episode(
    env: gym.Env,
    predictor,
    seed: int | None = None,
) -> pd.DataFrame:
    obs, _ = env.reset(seed=seed)
    records = []
    done = False
    while not done:
        action, _ = predictor.predict(obs, deterministic=True)
        next_obs, reward, terminated, truncated, info = env.step(action)
        records.append(
            {
                "step": env.step_count,
                "mid": env.mid,
                "inventory": env.inventory,
                "cash": env.cash,
                "pnl": env.cash + env.inventory * env.mid,
                "reward": reward,
                "bid_action": int(action[0]),
                "ask_action": int(action[1]),
                "bid_offset_ticks": int(action[0]) + 1,
                "ask_offset_ticks": int(action[1]) + 1,
            }
        )
        obs = next_obs
        done = terminated or truncated
    return pd.DataFrame(records)


def run_n_episodes(
    env: gym.Env,
    predictor,
    n: int = 50,
    seed_start: int = 0,
) -> pd.DataFrame:
    dfs = []
    for i in range(n):
        df = run_episode(env, predictor, seed=seed_start + i)
        df["episode"] = i
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)


def compute_sharpe(episode_df: pd.DataFrame) -> float:
    pnl_by_ep = episode_df.groupby("episode")["pnl"]
    step_returns = pnl_by_ep.diff().dropna()
    mu = float(step_returns.mean())
    sigma = float(step_returns.std(ddof=1))
    if sigma == 0:
        return float("nan")
    episode_len = int(episode_df.groupby("episode")["step"].max().mean())
    return float(mu / sigma * np.sqrt(episode_len))
