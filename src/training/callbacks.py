import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class InventoryStatsCallback(BaseCallback):
    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self._episode_inventories: list[float] = []

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "final_inventory" in info:
                self._episode_inventories.append(abs(info["final_inventory"]))

        if len(self._episode_inventories) >= 8:
            arr = np.array(self._episode_inventories)
            self.logger.record("rollout/mean_abs_inventory", float(arr.mean()))
            self.logger.record("rollout/std_abs_inventory", float(arr.std()))
            self._episode_inventories.clear()

        return True
