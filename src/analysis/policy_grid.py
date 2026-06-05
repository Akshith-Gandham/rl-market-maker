import numpy as np


def extract_policy_grid(
    predictor,
    tick_size: float = 0.01,
    max_inventory: int = 20,
    n_inv: int = 9,
    n_time: int = 9,
) -> dict:
    inv_vals = np.linspace(-max_inventory, max_inventory, n_inv)
    time_vals = np.linspace(0.1, 0.9, n_time)

    rows = []
    for q in inv_vals:
        for t in time_vals:
            rows.append(
                [
                    0.0,
                    0.0,
                    q / max_inventory,
                    t,
                    2 * tick_size,
                ]
            )
    obs_batch = np.array(rows, dtype=np.float32)

    actions, _ = predictor.predict(obs_batch, deterministic=True)
    actions = np.asarray(actions)

    bid_ticks = (actions[:, 0] + 1).reshape(n_inv, n_time)
    ask_ticks = (actions[:, 1] + 1).reshape(n_inv, n_time)

    return {
        "inv_vals": inv_vals,
        "time_vals": time_vals,
        "bid_ticks": bid_ticks.astype(float),
        "ask_ticks": ask_ticks.astype(float),
        "half_spread": (bid_ticks + ask_ticks) / 2.0,
        "skew": (ask_ticks - bid_ticks) / 2.0,
    }
