import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from src.analysis.plots import (
    plot_training_curves,
    plot_pnl_comparison,
    plot_inventory_trajectories,
    plot_policy_heatmaps,
    plot_sensitivity,
)


_ENV_TABLE = [
    ["State dimension", "5"],
    ["mid_change", "ABM step: Δs ~ N(0, σ)"],
    ["order_imbalance", "Uniform(-1, 1) — LOB proxy"],
    ["inventory_norm", "q / max_inventory ∈ [-1, 1]"],
    ["time_remaining", "(T - t) / T ∈ [0, 1]"],
    ["spread", "Placed spread = bid_off + ask_off"],
    ["Action space", "MultiDiscrete([6,6])"],
    ["bid/ask action k", "Offset = (k+1) × tick_size"],
    ["Fill probability", "exp(−offset / fill_decay)"],
    ["Reward", "ΔPnL − γ_penalty × q²"],
    ["Termination", "|q| > max_inventory or t ≥ T"],
]

_AS_TEXT = (
    "Avellaneda-Stoikov (2008) optimal market-making under ABM mid-price.\n\n"
    "Reservation price:  r = s − q·γ·σ²·τ\n"
    "Optimal half-spread: δ/2 = (γσ²τ)/2 + (1/γ)·ln(1 + γ/κ)\n"
    "Bid offset: δ/2 + q·γσ²τ   |   Ask offset: δ/2 − q·γσ²τ\n\n"
    "Parameters: γ=0.1 (risk aversion), σ=0.02 (vol), κ=20 (mkt depth)\n"
    "Offsets quantized to nearest tick, clipped to action space [0,5]."
)

_PPO_TEXT = (
    "PPO (Proximal Policy Optimization) with MLP policy.\n\n"
    "Key hyperparameters: lr=3×10⁻⁴, n_steps=2048, batch=64,\n"
    "clip_range=0.2, γ=0.99, GAE λ=0.95, 8 parallel envs.\n"
    "Total training: 2,000,000 environment steps.\n\n"
    "Inventory stats callback logs mean |q| to TensorBoard.\n"
    "Best model checkpointed via EvalCallback (20 eval episodes)."
)


def _page1_content() -> plt.Figure:
    fig = plt.figure(figsize=(11, 8.5))
    fig.patch.set_facecolor("white")

    fig.text(
        0.5, 0.95,
        "RL Market-Making Agent: PPO vs Avellaneda-Stoikov",
        ha="center", va="top", fontsize=16, fontweight="bold",
    )
    fig.text(
        0.5, 0.91,
        "Custom Gymnasium Environment · Stable-Baselines3 PPO · Analytical Baseline Comparison",
        ha="center", va="top", fontsize=10, color="#555555",
    )

    ax_table = fig.add_axes([0.05, 0.42, 0.42, 0.44])
    ax_table.set_axis_off()
    tbl = ax_table.table(
        cellText=_ENV_TABLE,
        colLabels=["Component", "Description"],
        cellLoc="left",
        loc="center",
        colWidths=[0.35, 0.65],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1, 1.4)
    ax_table.set_title("Environment Design", fontsize=11, pad=4)

    fig.text(
        0.55, 0.84, "Avellaneda-Stoikov Baseline",
        fontsize=11, fontweight="bold",
    )
    fig.text(0.55, 0.81, _AS_TEXT, fontsize=8, va="top",
             linespacing=1.5, family="monospace")

    fig.text(
        0.55, 0.56, "PPO Agent",
        fontsize=11, fontweight="bold",
    )
    fig.text(0.55, 0.53, _PPO_TEXT, fontsize=8, va="top", linespacing=1.5)

    ax_reward = fig.add_axes([0.05, 0.06, 0.88, 0.30])
    ax_reward.set_axis_off()
    reward_text = (
        "Reward Design\n\n"
        "r_t = [PnL_t − PnL_{t-1}] − λ·q²_t\n\n"
        "where PnL = cash + q·mid (mark-to-market). The incremental PnL captures spread revenue "
        "and inventory mark-to-market changes. The quadratic inventory penalty λ·q² (λ=0.01) "
        "penalises large directional positions, encouraging mean-reverting behaviour.\n\n"
        "Informed Trader Model: with probability f_informed, an arriving order carries private "
        "information. If a fill occurs, mid drifts adversely by ε_adverse = 0.02 before the "
        "random walk step. Setting f_informed=0 recovers the symmetric baseline."
    )
    ax_reward.text(
        0.0, 1.0, reward_text,
        transform=ax_reward.transAxes,
        fontsize=8.5, va="top", linespacing=1.6,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#f0f4ff", edgecolor="#aaaacc"),
    )

    return fig


def generate_report(
    output_path: str = "results/report.pdf",
    ppo_episodes_path: str = "results/ppo_episodes.parquet",
    as_episodes_path: str = "results/as_episodes.parquet",
    ppo_grid_path: str = "results/ppo_grid.npy",
    as_grid_path: str = "results/as_grid.npy",
    sensitivity_path: str = "results/sensitivity.parquet",
    tb_log_dir: str = "tensorboard_logs/",
    author: str = "Veda Kumar Gandham",
):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    ppo_df = pd.read_parquet(ppo_episodes_path)
    as_df = pd.read_parquet(as_episodes_path)
    ppo_grid = np.load(ppo_grid_path, allow_pickle=True).item()
    as_grid = np.load(as_grid_path, allow_pickle=True).item()
    sens_df = pd.read_parquet(sensitivity_path)

    figs = []

    figs.append(_page1_content())

    fig_train = plot_training_curves(tb_log_dir)
    fig_train.suptitle("Training Dynamics — PPO on MarketMakingEnv", fontsize=13)
    figs.append(fig_train)

    figs.append(plot_pnl_comparison(ppo_df, as_df))
    figs.append(plot_inventory_trajectories(ppo_df, as_df))
    figs.append(plot_policy_heatmaps(ppo_grid, as_grid))
    figs.append(plot_sensitivity(sens_df))

    with PdfPages(output_path) as pdf:
        for fig in figs:
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

        d = pdf.infodict()
        d["Title"] = "RL Market-Making Agent: PPO vs Avellaneda-Stoikov"
        d["Author"] = author
        d["Subject"] = "Reinforcement Learning, Market Microstructure"
        d["Keywords"] = "PPO, market making, Avellaneda-Stoikov, LOB, adverse selection"

    print(f"Report written to {output_path}")
