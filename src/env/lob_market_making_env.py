from __future__ import annotations

import os
import sys

import gymnasium as gym
import numpy as np

_LOBSIM_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "LOBsimulator")
)
if _LOBSIM_DIR not in sys.path:
    sys.path.insert(0, _LOBSIM_DIR)

try:
    from lobsim._engine import LimitOrderBook, Order
    from lobsim.metrics.pnl import PnLTracker
    from lobsim.simulator import OrderFlowSimulator
except ImportError as exc:
    raise ImportError(
        "lobsim Cython extension not found. "
        f"Build it: cd {_LOBSIM_DIR!r} && python setup.py build_ext --inplace"
    ) from exc

_MM_TRADER_ID = 1
_INFORMED_TRADER_ID = 2
_UNINFORMED_TRADER_ID = 3


class LOBMarketMakingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        episode_length: int = 1000,
        tick_size: float = 0.01,
        sigma: float = 0.02,
        fill_decay: float = 0.05,        # unused; kept for API parity
        inv_penalty: float = 0.01,
        max_inventory: int = 20,
        informed_fraction: float = 0.0,
        adverse_strength: float = 0.02,  # unused; LOB flow models this natively
        seed: int | None = None,
        arrival_rate: float = 10.0,
        flow_mean_size: float = 10.0,
        quote_size: int = 1,
        stp_mode: str = "none",
        ema_alpha: float = 0.5,
        price_series: np.ndarray | None = None,
        jump_intensity: float = 0.0,   # unused; config parity with MarketMakingEnv
        jump_size: float = 5.0,        # unused
        market_impact: float = 0.0,    # unused
    ):
        super().__init__()
        self._price_series = (
            np.asarray(price_series, dtype=np.float64) if price_series is not None else None
        )
        self.episode_length = (
            len(self._price_series) - 1 if self._price_series is not None else episode_length
        )
        self.tick_size = tick_size
        self.sigma = sigma
        self.inv_penalty = inv_penalty
        self.max_inventory = max_inventory
        self.informed_fraction = informed_fraction
        self.arrival_rate = arrival_rate
        self.flow_mean_size = flow_mean_size
        self.quote_size = quote_size
        self.stp_mode = stp_mode
        self.ema_alpha = ema_alpha

        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(5,), dtype=np.float32
        )
        self.action_space = gym.spaces.MultiDiscrete([6, 6])

        # Public attrs matching MarketMakingEnv (used by rollout.py)
        self.mid: float = 100.0
        self.step_count: int = 0

        self._true_price: float = 100.0
        self._pnl: PnLTracker = PnLTracker()
        self._book: LimitOrderBook = LimitOrderBook(stp_mode)
        self._flow: OrderFlowSimulator | None = None
        self._next_oid: int = 0
        self._prev_pnl: float = 0.0
        self._last_mid_change: float = 0.0
        self._last_flow_imbalance: float = 0.0
        self._spread: float = 2 * tick_size

        if seed is not None:
            self.reset(seed=seed)

    @property
    def inventory(self) -> int:
        return self._pnl.inventory

    @property
    def cash(self) -> float:
        return self._pnl.cash

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        flow_seed = int(self.np_random.integers(0, 2**31 - 1))

        self.mid = 100.0
        self._true_price = 100.0
        self.step_count = 0
        self._prev_pnl = 0.0
        self._last_mid_change = 0.0
        self._last_flow_imbalance = 0.0
        self._spread = 2 * self.tick_size
        self._next_oid = 0

        if self._price_series is not None:
            self.mid = float(self._price_series[0])
            self._true_price = self.mid

        self._pnl = PnLTracker()
        self._book = LimitOrderBook(self.stp_mode)
        self._flow = OrderFlowSimulator(
            rng=np.random.default_rng(flow_seed),
            tick_size=self.tick_size,
            arrival_rate=self.arrival_rate,
            informed_fraction=self.informed_fraction,
            mean_size=self.flow_mean_size,
            aggressive_fraction=0.4,
        )
        return self._obs(), {}

    def _obs(self) -> np.ndarray:
        return np.array(
            [
                self._last_mid_change,
                self._last_flow_imbalance,
                self._pnl.inventory / self.max_inventory,
                1.0 - self.step_count / self.episode_length,
                self._spread,
            ],
            dtype=np.float32,
        )

    def step(self, action):
        bid_offset_ticks = int(action[0]) + 1
        ask_offset_ticks = int(action[1]) + 1
        self._spread = (bid_offset_ticks + ask_offset_ticks) * self.tick_size

        mid_tick = int(round(self.mid / self.tick_size))
        bid_tick = mid_tick - bid_offset_ticks
        ask_tick = mid_tick + ask_offset_ticks

        bid_oid = self._next_oid
        self._next_oid += 1
        ask_oid = self._next_oid
        self._next_oid += 1

        # Post GTC quotes on both sides
        _safe_submit(self._book, Order(
            order_id=bid_oid, side="buy", price=bid_tick,
            quantity=self.quote_size, trader_id=_MM_TRADER_ID,
            tif="gtc", timestamp=self.step_count,
        ))
        _safe_submit(self._book, Order(
            order_id=ask_oid, side="sell", price=ask_tick,
            quantity=self.quote_size, trader_id=_MM_TRADER_ID,
            tif="gtc", timestamp=self.step_count,
        ))

        # Advance true price: replay price_series if provided, else arithmetic BM
        prev_mid = self.mid
        if self._price_series is not None:
            next_idx = min(self.step_count + 1, len(self._price_series) - 1)
            self._true_price = float(self._price_series[next_idx])
        else:
            self._true_price += float(self.np_random.normal(0.0, self.sigma))
        self.mid = self.ema_alpha * self._true_price + (1.0 - self.ema_alpha) * self.mid
        self._last_mid_change = self.mid - prev_mid

        # Draw and submit one incoming IOC order from the flow model
        incoming = self._flow.next_order(self._true_price, self.mid)
        flow_tid = _INFORMED_TRADER_ID if incoming.is_informed else _UNINFORMED_TRADER_ID
        flow_trades = _safe_submit(self._book, Order(
            order_id=incoming.order_id,
            side=incoming.side,
            price=incoming.price_tick,
            quantity=incoming.quantity,
            trader_id=flow_tid,
            tif="ioc",
            timestamp=self.step_count,
        ))

        for tr in flow_trades:
            if tr.passive_trader_id == _MM_TRADER_ID:
                mm_side = "sell" if tr.aggressor_side == "buy" else "buy"
                self._pnl.record_fill(
                    side=mm_side,
                    price=tr.price * self.tick_size,
                    quantity=tr.quantity,
                )

        # Direction of last incoming order as order-flow imbalance signal
        self._last_flow_imbalance = 1.0 if incoming.side == "buy" else -1.0

        # Cancel stale quotes; fills already recorded above
        self._book.cancel(bid_oid)
        self._book.cancel(ask_oid)

        self.step_count += 1

        pnl = self._pnl.mark_to_market(self.mid)
        inv_penalty = self.inv_penalty * self._pnl.inventory ** 2
        reward = float((pnl - self._prev_pnl) - inv_penalty)
        self._prev_pnl = pnl

        terminated = bool(abs(self._pnl.inventory) > self.max_inventory)
        truncated = bool(self.step_count >= self.episode_length)

        if terminated:
            reward -= 1.0

        info: dict = {}
        if terminated or truncated:
            info["final_inventory"] = self._pnl.inventory
            info["final_pnl"] = pnl

        return self._obs(), reward, terminated, truncated, info


def _safe_submit(book: LimitOrderBook, order: Order) -> list:
    try:
        return book.submit(order)
    except (ValueError, KeyError):
        return []
