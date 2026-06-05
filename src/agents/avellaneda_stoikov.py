import numpy as np


class AvellanedaStoikovAgent:
    def __init__(
        self,
        gamma: float = 0.1,
        sigma: float = 0.02,
        kappa: float = 20.0,
        tick_size: float = 0.01,
        inventory_scale: float = 20.0,
    ):
        self.gamma = gamma
        self.sigma = sigma
        self.kappa = kappa
        self.tick_size = tick_size
        self.inventory_scale = inventory_scale

    def _compute_offsets(self, q: np.ndarray, tau: np.ndarray):
        # δ/2 = γσ²τ/2 + (1/γ)ln(1+γ/κ),  skew = q·γσ²τ
        half_spread = (
            0.5 * self.gamma * self.sigma**2 * tau
            + (1.0 / self.gamma) * np.log(1.0 + self.gamma / self.kappa)
        )
        skew = q * self.gamma * self.sigma**2 * tau
        bid_offset_cont = half_spread + skew
        ask_offset_cont = half_spread - skew
        return bid_offset_cont, ask_offset_cont

    def _quantize(self, offset_cont: np.ndarray) -> np.ndarray:
        action = np.round(offset_cont / self.tick_size - 1.0)
        return np.clip(action, 0, 5).astype(int)

    def predict(self, obs: np.ndarray, deterministic: bool = True):
        single = obs.ndim == 1
        if single:
            obs = obs[np.newaxis, :]

        q = obs[:, 2] * self.inventory_scale
        tau = np.clip(obs[:, 3], 1e-6, 1.0)

        bid_cont, ask_cont = self._compute_offsets(q, tau)

        bid_a = self._quantize(bid_cont)
        ask_a = self._quantize(ask_cont)

        actions = np.stack([bid_a, ask_a], axis=1)
        if single:
            return actions[0], None
        return actions, None

    def predict_continuous(self, obs: np.ndarray):
        single = obs.ndim == 1
        if single:
            obs = obs[np.newaxis, :]
        q = obs[:, 2] * self.inventory_scale
        tau = np.clip(obs[:, 3], 1e-6, 1.0)
        bid_cont, ask_cont = self._compute_offsets(q, tau)
        if single:
            return float(bid_cont[0]), float(ask_cont[0])
        return bid_cont, ask_cont
