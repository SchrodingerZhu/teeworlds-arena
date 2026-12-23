"""The learned policy. training/network.py has the same network for PyTorch."""

from pathlib import Path

import numpy as np
from geometry import World

LAYERS = "patch own enemy1 enemy2 query key trunk1 trunk2 logits pointer".split()
HEADS = (3, 2, 2, 2, 2)  # move, jump, hook, hammer, bounce; the rest is the aim


class Policy:
    def __init__(self, path: Path, world: World):
        with np.load(path) as file:
            self.layers = {name: (file[f"{name}_weight"], file[f"{name}_bias"]) for name in LAYERS}
        # The tiles around the player change only with its tile, so the first layer is calculated before the match.
        weight, bias = self.layers["patch"]
        self.patches = np.zeros((world.tiles.size, len(bias)), np.float32)
        open_tiles = np.flatnonzero(~np.isin(world.tiles, (1, 3)))
        for part in np.array_split(open_tiles, len(open_tiles) // 2048 + 1):
            self.patches[part] = np.maximum(world.patches(part) @ weight + bias, 0)

    def apply(self, name: str, x: np.ndarray) -> np.ndarray:
        weight, bias = self.layers[name]
        return x @ weight + bias

    def __call__(self, tile: int, own: np.ndarray, enemies: np.ndarray):
        """Returns the values of all fixed choices, and of the aim at each enemy."""
        s = np.maximum(self.apply("own", np.concatenate([own, self.patches[tile]])), 0)
        e = np.maximum(self.apply("enemy2", np.maximum(self.apply("enemy1", enemies), 0)), 0)
        if len(e):
            scores = self.apply("key", e) @ self.apply("query", s) / 8
            weights = np.exp(scores - scores.max())
            summary = weights @ e / weights.sum(), e.max(0)
        else:
            summary = (np.zeros(2 * e.shape[1], np.float32),)
        h = np.maximum(self.apply("trunk1", np.concatenate([s, *summary])), 0)
        h = np.maximum(self.apply("trunk2", h), 0)
        return self.apply("logits", h), e @ self.apply("pointer", h) / 8
