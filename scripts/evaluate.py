import argparse
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from stable_baselines3 import PPO

from src.env.market_making_env import MarketMakingEnv
from src.env.lob_market_making_env import LOBMarketMakingEnv
from src.agents.avellaneda_stoikov import AvellanedaStoikovAgent
from src.analysis.rollout import run_n_episodes, compute_sharpe
from src.analysis.policy_grid import extract_policy_grid
from src.analysis.sensitivity import sweep_informed_fraction


def main(config_path: str, model_path: str, n_episodes: int, use_lob: bool = False):
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    os.makedirs("results", exist_ok=True)

    prefix = "lob" if use_lob else "simple"

    ppo = PPO.load(model_path)
    as_agent = AvellanedaStoikovAgent(
        gamma=cfg["as_agent"]["gamma"],
        sigma=cfg["env"]["sigma"],
        kappa=cfg["as_agent"]["kappa"],
        tick_size=cfg["env"]["tick_size"],
        inventory_scale=float(cfg["env"]["max_inventory"]),
    )

    env_cls = LOBMarketMakingEnv if use_lob else MarketMakingEnv
    env = env_cls(**cfg["env"])

    print(f"[{prefix}] Running {n_episodes} episodes for PPO...")
    ppo_df = run_n_episodes(env, ppo, n=n_episodes, seed_start=100)
    ppo_df.to_parquet(f"results/ppo_{prefix}_episodes.parquet")
    ppo_final = ppo_df.groupby("episode")["pnl"].last()
    ppo_sharpe = compute_sharpe(ppo_df)
    print(f"  PPO mean final PnL : {ppo_final.mean():.3f}  std: {ppo_final.std():.3f}")
    print(f"  PPO Sharpe (step)  : {ppo_sharpe:.3f}  "
          f"[cross-ep ratio: {ppo_final.mean()/ppo_final.std():.1f}]")

    print(f"[{prefix}] Running {n_episodes} episodes for A-S...")
    as_df = run_n_episodes(env, as_agent, n=n_episodes, seed_start=100)
    as_df.to_parquet(f"results/as_{prefix}_episodes.parquet")
    as_final = as_df.groupby("episode")["pnl"].last()
    as_sharpe = compute_sharpe(as_df)
    print(f"  A-S  mean final PnL : {as_final.mean():.3f}  std: {as_final.std():.3f}")
    print(f"  A-S  Sharpe (step)  : {as_sharpe:.3f}  "
          f"[cross-ep ratio: {as_final.mean()/as_final.std():.1f}]")

    print("Extracting policy grids...")
    ppo_grid = extract_policy_grid(
        ppo,
        tick_size=cfg["env"]["tick_size"],
        max_inventory=cfg["env"]["max_inventory"],
    )
    as_grid = extract_policy_grid(
        as_agent,
        tick_size=cfg["env"]["tick_size"],
        max_inventory=cfg["env"]["max_inventory"],
    )
    np.save(f"results/ppo_{prefix}_grid.npy", ppo_grid)
    np.save(f"results/as_{prefix}_grid.npy", as_grid)
    print("  Grids saved.")

    if not use_lob:
        print("Running informed fraction sweep...")
        fractions = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
        sens_df = sweep_informed_fraction(
            fractions=fractions,
            n_episodes=max(20, n_episodes // 2),
            config_path=config_path,
            ppo_model_path=model_path,
        )
        sens_df.to_parquet("results/sensitivity.parquet")
        print("  Sensitivity sweep done.")

    print(f"\nAll results saved to results/ (prefix: {prefix})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate PPO vs A-S baseline")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--model", default="models/ppo_mm_final")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument(
        "--env", choices=["simple", "lob"], default="simple",
        help="simple = original probabilistic env; lob = real LOB matching engine",
    )
    args = parser.parse_args()
    main(args.config, args.model, args.episodes, use_lob=args.env == "lob")
