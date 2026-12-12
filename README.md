# RL Market-Making Agent

PPO agent trained to market-make in a simulated limit order book, compared against the Avellaneda-Stoikov (2008) analytical baseline.

## Results

| Metric | PPO | A-S |
|---|---|---|
| Mean final P&L | **31.8** | 24.4 |
| Std final P&L | **1.1** | 11.8 |
| Sharpe (P&L) | **~30** | ~2.1 |

Here "Sharpe" is mean divided by std of final P&L across 50 evaluation episodes (seeds 100 to 149), not a time-series Sharpe. All of it is from the synthetic environment below, where a fill happens with probability `exp(-offset/0.05)` and there is no queue.
| Mean \|inventory\| at end | **0.4** | 16.4 |

PPO learns tighter inventory control than A-S. The A-S model accumulates large inventory because the continuous optimal offsets cannot be expressed accurately in the 6-tick discrete action space — the quantization error impairs its skew.

## Environment

Custom Gymnasium env (`src/env/market_making_env.py`):

- **Mid-price**: arithmetic Brownian motion, σ=0.02 per step
- **State** (5-dim): `[mid_change, order_imbalance, inventory_norm, time_remaining, spread]`
- **Action**: `MultiDiscrete([6, 6])` — bid/ask offset in ticks; action `k` → offset `(k+1) × tick_size`
- **Fill probability**: `exp(−offset / fill_decay)` (exponential decay, fill_decay=0.05)
- **Reward**: `ΔPnL − λ·q²` (incremental mark-to-market minus inventory penalty)
- **Termination**: `|inventory| > 20` or `t ≥ T`
- **Informed trader** (optional): with probability `informed_fraction`, a fill causes an adverse mid-price drift of `adverse_strength` before the random walk step

## A-S Baseline

Avellaneda-Stoikov (2008) formulas under arithmetic BM:

```
reservation price:  r = s − q·γ·σ²·τ
optimal half-spread: δ/2 = γσ²τ/2 + (1/γ)·ln(1 + γ/κ)
bid offset = δ/2 + q·γσ²τ
ask offset = δ/2 − q·γσ²τ
```

Parameters: γ=0.1 (risk aversion), κ=20 (=1/fill_decay), σ=0.02. Continuous offsets quantized to nearest tick, clipped to [0, 5].

Implements the same `predict(obs, deterministic)` interface as SB3 models — drop-in for all evaluation code.

## Setup

The trained PPO checkpoint used for the table is committed at `models/ppo_mm_final.zip` (loads with `PPO.load("models/ppo_mm_final")`; re-evaluating it on the default config reproduces 31.75 mean and 1.05 std). Retrain with `scripts/train.py` if you want your own.

Requires [lob-simulator](https://github.com/Akshith-Gandham/lob-simulator) for the LOB-based environment.

```bash
git clone https://github.com/Akshith-Gandham/lob-simulator
pip install -e "../lob-simulator"
pip install -r requirements.txt
```

## Usage

```bash
# Train (2M steps, ~30min on CPU)
python scripts/train.py

# Evaluate PPO vs A-S (50 episodes each + sensitivity sweep)
python scripts/evaluate.py --model models/ppo_mm_final --episodes 50

# Generate 6-page PDF report
python scripts/make_report.py

# Run tests
python -m pytest tests/ -v
```

Open `analysis.ipynb` for interactive results (all cells pre-executed).

## Structure

```
configs/default.yaml          all hyperparameters
src/env/market_making_env.py  Gymnasium environment
src/agents/avellaneda_stoikov.py  A-S analytical baseline
src/training/train_ppo.py     PPO training loop
src/training/callbacks.py     inventory stats TensorBoard callback
src/analysis/rollout.py       episode rollout harness
src/analysis/policy_grid.py   policy heatmap data extraction
src/analysis/sensitivity.py   informed fraction sweep
src/analysis/plots.py         all matplotlib figures
src/report/generate_pdf.py    6-page PDF assembler
scripts/train.py              CLI entry point
scripts/evaluate.py           CLI: saves parquet/npy results
scripts/make_report.py        CLI: generates report.pdf
tests/                        22 pytest tests
analysis.ipynb                full results notebook
results/report.pdf            pre-generated PDF
```

## Key Design Choices

**Why PPO over DQN/SAC?** Action space is `MultiDiscrete([6,6])` — 36 joint actions. PPO handles this natively without factorization tricks.

**Why arithmetic BM?** The A-S model is derived under arithmetic BM. Using GBM would break the closed-form solution and make the comparison unfair.

**Why `inv_penalty = λ·q²`?** Quadratic penalty makes the reward differentiable in inventory, giving a smoother gradient signal than a hard constraint.

**Informed trader model**: adverse selection is the primary risk in market-making. The `informed_fraction` parameter lets you measure P&L degradation as a function of toxic flow — a standard sensitivity analysis in the microstructure literature.
