import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


_COLORS = {"PPO": "#2563eb", "A-S": "#dc2626"}


def plot_training_curves(tb_log_dir: str) -> plt.Figure:
    try:
        from tensorboard.backend.event_processing.event_accumulator import (
            EventAccumulator,
        )
        ea = EventAccumulator(tb_log_dir)
        ea.Reload()
        tags = ea.Tags().get("scalars", [])

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        fig.suptitle("PPO Training Curves", fontsize=13)

        for tag, ax, title in [
            ("rollout/ep_rew_mean", axes[0], "Episode Reward (mean)"),
            ("rollout/ep_len_mean", axes[1], "Episode Length (mean)"),
        ]:
            if tag in tags:
                events = ea.Scalars(tag)
                steps = [e.step for e in events]
                vals = [e.value for e in events]
                ax.plot(steps, vals, color=_COLORS["PPO"], linewidth=1.2)
            ax.set_xlabel("Timestep")
            ax.set_title(title)
            ax.grid(True, alpha=0.3)

        fig.tight_layout()
        return fig

    except Exception as e:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, f"TensorBoard data unavailable:\n{e}",
                ha="center", va="center", transform=ax.transAxes, fontsize=9)
        ax.set_axis_off()
        return fig


def plot_pnl_comparison(
    ppo_df: pd.DataFrame,
    as_df: pd.DataFrame,
    n_sample_episodes: int = 5,
) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Cumulative P&L: PPO vs Avellaneda-Stoikov", fontsize=13)

    ax = axes[0]
    for ep in range(min(n_sample_episodes, ppo_df["episode"].nunique())):
        sub = ppo_df[ppo_df["episode"] == ep]
        ax.plot(sub["step"], sub["pnl"], color=_COLORS["PPO"], alpha=0.6,
                linewidth=0.9, label="PPO" if ep == 0 else None)
    for ep in range(min(n_sample_episodes, as_df["episode"].nunique())):
        sub = as_df[as_df["episode"] == ep]
        ax.plot(sub["step"], sub["pnl"], color=_COLORS["A-S"], alpha=0.6,
                linewidth=0.9, linestyle="--", label="A-S" if ep == 0 else None)
    ax.axhline(0, color="black", linewidth=0.6, linestyle=":")
    ax.set_xlabel("Step")
    ax.set_ylabel("P&L")
    ax.set_title("Sample Episode Trajectories")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ppo_final = ppo_df.groupby("episode")["pnl"].last()
    as_final = as_df.groupby("episode")["pnl"].last()
    bins = np.linspace(
        min(ppo_final.min(), as_final.min()),
        max(ppo_final.max(), as_final.max()),
        25,
    )
    ax.hist(ppo_final, bins=bins, alpha=0.6, color=_COLORS["PPO"],
            label=f"PPO μ={ppo_final.mean():.2f}")
    ax.hist(as_final, bins=bins, alpha=0.6, color=_COLORS["A-S"],
            label=f"A-S μ={as_final.mean():.2f}", histtype="step",
            linewidth=1.5)
    ax.set_xlabel("Final Episode P&L")
    ax.set_ylabel("Count")
    ax.set_title("Episode-End P&L Distribution")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


def plot_inventory_trajectories(
    ppo_df: pd.DataFrame,
    as_df: pd.DataFrame,
) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Inventory Management: PPO vs Avellaneda-Stoikov", fontsize=13)

    for ax, df, label, color in [
        (axes[0], ppo_df, "PPO", _COLORS["PPO"]),
        (axes[1], as_df, "A-S", _COLORS["A-S"]),
    ]:
        grouped = df.groupby("step")["inventory"]
        mean_inv = grouped.mean()
        std_inv = grouped.std().fillna(0)
        ax.plot(mean_inv.index, mean_inv.values, color=color, linewidth=1.2, label="Mean")
        ax.fill_between(
            mean_inv.index,
            mean_inv - std_inv,
            mean_inv + std_inv,
            alpha=0.25,
            color=color,
            label="±1 std",
        )
        ax.axhline(0, color="black", linewidth=0.6, linestyle=":")
        ax.set_xlabel("Step")
        ax.set_ylabel("Inventory")
        ax.set_title(f"{label} Inventory")
        ax.legend()
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


def plot_policy_heatmaps(ppo_grid: dict, as_grid: dict) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    fig.suptitle("Learned Quote Policy: Bid/Ask Offset (ticks)", fontsize=13)

    inv_vals = ppo_grid["inv_vals"]
    time_vals = ppo_grid["time_vals"]

    configs = [
        (axes[0, 0], ppo_grid["bid_ticks"], "PPO — Bid Offset"),
        (axes[0, 1], ppo_grid["ask_ticks"], "PPO — Ask Offset"),
        (axes[1, 0], as_grid["bid_ticks"],  "A-S — Bid Offset"),
        (axes[1, 1], as_grid["ask_ticks"],  "A-S — Ask Offset"),
    ]

    vmin = min(d.min() for _, d, _ in configs)
    vmax = max(d.max() for _, d, _ in configs)

    for ax, data, title in configs:
        im = ax.imshow(
            data,
            aspect="auto",
            origin="lower",
            vmin=vmin,
            vmax=vmax,
            cmap="RdYlGn_r",
            extent=[time_vals[0], time_vals[-1], inv_vals[0], inv_vals[-1]],
        )
        ax.set_xlabel("Time Remaining")
        ax.set_ylabel("Inventory")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, label="Ticks")

    fig.tight_layout()
    return fig


def plot_sensitivity(sensitivity_df: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Sensitivity to Informed Trader Fraction", fontsize=13)

    for agent, color in [("PPO", _COLORS["PPO"]), ("A-S", _COLORS["A-S"])]:
        sub = sensitivity_df[sensitivity_df["agent"] == agent]

        axes[0].errorbar(
            sub["informed_fraction"],
            sub["mean_pnl"],
            yerr=sub["std_pnl"],
            label=agent,
            color=color,
            marker="o",
            linewidth=1.5,
            capsize=4,
        )
        axes[1].plot(
            sub["informed_fraction"],
            sub["mean_final_inventory"],
            label=agent,
            color=color,
            marker="s",
            linewidth=1.5,
        )

    axes[0].set_xlabel("Informed Trader Fraction")
    axes[0].set_ylabel("Mean Final P&L")
    axes[0].set_title("P&L Degradation vs. Adverse Selection")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel("Informed Trader Fraction")
    axes[1].set_ylabel("Mean |Final Inventory|")
    axes[1].set_title("Inventory Exposure vs. Adverse Selection")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    return fig
