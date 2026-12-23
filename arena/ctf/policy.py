"""The learned policy: network layout, weight files, and inference with NumPy."""

import ctypes
from functools import cache
from pathlib import Path

import numpy as np

from ..native import pointer
from ..types import Input
from . import native
from .map import Map
from .types import State

FRAME_SKIP = 4  # ticks between two decisions


@cache
def observation_size() -> int:
    return native.library().arena_policy_observation_size()


@cache
def head_sizes() -> tuple[int, ...]:
    lib = native.library()
    sizes = np.zeros(lib.arena_policy_num_heads(), np.int32)
    lib.arena_policy_head_sizes(pointer(sizes, ctypes.c_int32))
    return tuple(int(s) for s in sizes)


class Policy:
    """Actor network from arena/ctf/train.py: linear, layer norm, ReLU; then one linear layer."""

    def __init__(self, path: Path):
        with np.load(path) as weights:
            self.layers = [
                {k: weights[f"{i}.{k}"].astype(np.float32) for k in ("weight", "bias", "scale", "shift")}
                for i in range(int(weights["depth"]))
            ]
            self.head_weight = weights["head.weight"].astype(np.float32)
            self.head_bias = weights["head.bias"].astype(np.float32)
        if self.layers[0]["weight"].shape[1] != observation_size() or len(self.head_bias) != sum(head_sizes()):
            raise ValueError(f"{path} does not fit this version of the arena")

    def logits(self, x: np.ndarray) -> np.ndarray:
        for layer in self.layers:
            x = x @ layer["weight"].T + layer["bias"]
            x = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-5)
            x = np.maximum(x * layer["scale"] + layer["shift"], 0)
        return x @ self.head_weight.T + self.head_bias

    def sample(self, x: np.ndarray, random: np.random.Generator) -> np.ndarray:
        logits = self.logits(x)
        noisy = logits + random.gumbel(size=logits.shape)
        splits = np.split(noisy, np.cumsum(head_sizes())[:-1], axis=-1)
        return np.stack([part.argmax(-1) for part in splits], axis=-1).astype(np.int32)


def observe(map: Map, state: State, players) -> np.ndarray:
    out = np.zeros((len(players), observation_size()), np.float32)
    for row, player in zip(out, players):
        native.library().arena_policy_observe(map.handle, state, player, pointer(row))
    return out


def decode(map: Map, state: State, player: int, action: np.ndarray) -> Input:
    result = Input()
    native.library().arena_policy_decode(
        map.handle, state, player, pointer(action, ctypes.c_int32), result
    )
    return result
