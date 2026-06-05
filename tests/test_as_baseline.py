import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

from src.agents.avellaneda_stoikov import AvellanedaStoikovAgent


def _obs(inv_norm=0.0, time=0.5):
    return np.array([0.0, 0.0, inv_norm, time, 0.02], dtype=np.float32)


def test_symmetry_at_zero_inventory():
    agent = AvellanedaStoikovAgent()
    action, _ = agent.predict(_obs(inv_norm=0.0))
    assert action[0] == action[1], "Bid/ask should be symmetric at zero inventory"


def test_inventory_aversion_positive():
    agent = AvellanedaStoikovAgent()
    action, _ = agent.predict(_obs(inv_norm=0.5))
    assert action[1] <= action[0], "With positive inventory, ask offset <= bid offset"


def test_inventory_aversion_negative():
    agent = AvellanedaStoikovAgent()
    action, _ = agent.predict(_obs(inv_norm=-0.5))
    assert action[0] <= action[1], "With negative inventory, bid offset <= ask offset"


def test_actions_in_bounds():
    agent = AvellanedaStoikovAgent()
    for q_norm in np.linspace(-1, 1, 11):
        for t in np.linspace(0.05, 0.95, 11):
            action, _ = agent.predict(_obs(inv_norm=q_norm, time=t))
            assert 0 <= action[0] <= 5, f"bid action {action[0]} out of bounds"
            assert 0 <= action[1] <= 5, f"ask action {action[1]} out of bounds"


def test_batched_predict():
    agent = AvellanedaStoikovAgent()
    obs_batch = np.stack([_obs(0.3, 0.4), _obs(-0.2, 0.7), _obs(0.0, 0.5)])
    actions, _ = agent.predict(obs_batch)
    assert actions.shape == (3, 2)
    assert np.all(actions >= 0) and np.all(actions <= 5)


def test_continuous_offsets_positive():
    agent = AvellanedaStoikovAgent()
    bid_cont, ask_cont = agent.predict_continuous(_obs(0.0, 0.5))
    assert bid_cont > 0 and ask_cont > 0


def test_spread_widens_with_time():
    agent = AvellanedaStoikovAgent()
    bid_early, ask_early = agent.predict_continuous(_obs(0.0, 0.9))
    bid_late, ask_late = agent.predict_continuous(_obs(0.0, 0.1))
    spread_early = bid_early + ask_early
    spread_late = bid_late + ask_late
    assert spread_early > spread_late, "Spread should widen further from expiry"
