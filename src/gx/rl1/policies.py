import numpy as np


class Policy:
    def __init__(self, name, k=2, seed=0):
        if name not in {"NONE", "random", "heuristic", "WHAT"}:
            raise ValueError("Unknown policy")
        self.name, self.k = name, k
        self.rng = np.random.default_rng(seed)

    def action(self, observation):
        if self.name == "NONE":
            return 0
        if self.name == "WHAT":
            return 4
        if self.name == "random":
            return int(self.rng.integers(5))
        # Current problem's cumulative failures reset on AC or observed abandonment.
        return min(4, observation["meaningful_failures"] // self.k)
