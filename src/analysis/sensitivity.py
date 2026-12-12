import yaml
import numpy as np
import pandas as pd

from src.env.market_making_env import MarketMakingEnv
from src.agents.avellaneda_stoikov import AvellanedaStoikovAgent
from src.analysis.rollout import run_n_episodes


def _as_agent_from_cfg(cfg: dict) -> AvellanedaStoikovAgent:
    return AvellanedaStoikovAgent(
        gamma=cfg["as_agent"]["gamma"],
        sigma=cfg["env"]["sigma"],
        kappa=cfg["as_agent"]["kappa"],
        tick_size=cfg["env"]["tick_size"],
        inventory_scale=float(cfg["env"]["max_inventory"]),
    )


def sweep_informed_fraction(
    fractions: list[float],
    n_episodes: int = 50,
    config_path: str = "configs/default.yaml",
    ppo_model_path: str = "models/ppo_mm_final",
) -> pd.DataFrame:
    from stable_baselines3 import PPO

    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ppo = PPO.load(ppo_model_path)
    as_agent = _as_agent_from_cfg(cfg)

    results = []
    for frac in fractions:
        env_kwargs = {**cfg["env"], "informed_fraction": frac}
        for agent_name, agent in [("PPO", ppo), ("A-S", as_agent)]:
            env = MarketMakingEnv(**env_kwargs)
            df = run_n_episodes(env, agent, n=n_episodes, seed_start=0)
            ep_pnl = df.groupby("episode")["pnl"].last()
            ep_inv = df.groupby("episode")["inventory"].last().abs()
            results.append(
                {
                    "informed_fraction": frac,
                    "agent": agent_name,
                    "mean_pnl": float(ep_pnl.mean()),
                    "std_pnl": float(ep_pnl.std()),
                    "mean_final_inventory": float(ep_inv.mean()),
                }
            )
            print(
                f"  frac={frac:.1f} {agent_name:4s}: "
                f"mean_pnl={ep_pnl.mean():.3f} std={ep_pnl.std():.3f}"
            )

    return pd.DataFrame(results)
