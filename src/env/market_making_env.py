import gymnasium as gym
import numpy as np


class MarketMakingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        episode_length: int = 1000,
        tick_size: float = 0.01,
        sigma: float = 0.02,
        fill_decay: float = 0.05,
        inv_penalty: float = 0.01,
        max_inventory: int = 20,
        informed_fraction: float = 0.0,
        adverse_strength: float = 0.02,
        seed: int | None = None,
        # Realism extensions (default off for backward compatibility)
        jump_intensity: float = 0.0,   # Poisson rate: expected jumps per step
        jump_size: float = 5.0,        # jump magnitude as a multiple of sigma
        market_impact: float = 0.0,    # ticks of adverse mid shift per filled unit
    ):
        super().__init__()
        self.episode_length = episode_length
        self.tick_size = tick_size
        self.sigma = sigma
        self.fill_decay = fill_decay
        self.inv_penalty = inv_penalty
        self.max_inventory = max_inventory
        self.informed_fraction = informed_fraction
        self.adverse_strength = adverse_strength
        self.jump_intensity = jump_intensity
        self.jump_size = jump_size
        self.market_impact = market_impact

        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(5,), dtype=np.float32
        )
        self.action_space = gym.spaces.MultiDiscrete([6, 6])

        self._last_mid_change: float = 0.0
        self._last_order_imbalance: float = 0.0
        self.spread: float = 2 * tick_size

        self.mid: float = 100.0
        self.inventory: int = 0
        self.cash: float = 0.0
        self.step_count: int = 0
        self.prev_pnl: float = 0.0

        if seed is not None:
            self.reset(seed=seed)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.mid = 100.0
        self.inventory = 0
        self.cash = 0.0
        self.step_count = 0
        self.prev_pnl = 0.0
        self._last_mid_change = 0.0
        self._last_order_imbalance = 0.0
        self.spread = 2 * self.tick_size
        return self._obs(), {}

    def _obs(self) -> np.ndarray:
        time_remaining = 1.0 - self.step_count / self.episode_length
        return np.array(
            [
                self._last_mid_change,
                self._last_order_imbalance,
                self.inventory / self.max_inventory,
                time_remaining,
                self.spread,
            ],
            dtype=np.float32,
        )

    def step(self, action):
        bid_offset = (action[0] + 1) * self.tick_size
        ask_offset = (action[1] + 1) * self.tick_size
        self.spread = bid_offset + ask_offset

        bid_px = self.mid - bid_offset
        ask_px = self.mid + ask_offset

        bid_fill_prob = np.exp(-bid_offset / self.fill_decay)
        ask_fill_prob = np.exp(-ask_offset / self.fill_decay)
        bid_filled = bool(self.np_random.random() < bid_fill_prob)
        ask_filled = bool(self.np_random.random() < ask_fill_prob)

        if bid_filled:
            self.inventory += 1
            self.cash -= bid_px
        if ask_filled:
            self.inventory -= 1
            self.cash += ask_px

        # Market impact: fills push mid adversely by market_impact ticks per unit
        if self.market_impact > 0.0:
            net_fill = int(bid_filled) - int(ask_filled)
            self.mid -= net_fill * self.market_impact * self.tick_size

        # Adverse selection: informed flow biases mid against the maker
        if self.np_random.random() < self.informed_fraction:
            adverse_drift = self.adverse_strength * (int(ask_filled) - int(bid_filled))
            self.mid += adverse_drift

        # Diffusion step (arithmetic BM)
        prev_mid = self.mid
        self.mid += self.np_random.normal(0.0, self.sigma)

        # Jump component (Merton): Poisson number of jumps, each N(0, jump_size*sigma)
        if self.jump_intensity > 0.0:
            n_jumps = int(self.np_random.poisson(self.jump_intensity))
            if n_jumps > 0:
                jump_vol = self.jump_size * self.sigma
                self.mid += float(self.np_random.normal(0.0, jump_vol * np.sqrt(n_jumps)))

        self._last_mid_change = self.mid - prev_mid
        self._last_order_imbalance = float(self.np_random.uniform(-1.0, 1.0))

        self.step_count += 1

        pnl = self.cash + self.inventory * self.mid
        inv_penalty = self.inv_penalty * self.inventory**2
        reward = float((pnl - self.prev_pnl) - inv_penalty)
        self.prev_pnl = pnl

        terminated = bool(abs(self.inventory) > self.max_inventory)
        truncated = bool(self.step_count >= self.episode_length)

        if terminated:
            reward -= 1.0

        info = {}
        if terminated or truncated:
            info["final_inventory"] = self.inventory
            info["final_pnl"] = pnl

        return self._obs(), reward, terminated, truncated, info
