"""Predict motion over a projectile's flight using a small feedforward network."""

import math
from pathlib import Path

import numpy as np

from arena import HookState

# Normalize times and average velocities to roughly unit scale during training.
HORIZON = 18
TIME_SCALE = 15
SPEED_SCALE = 12


def features(arena_map, player, previous, pull):
    """Reflect horizontal movement to share training data across sides."""
    vx, vy = player.vx, player.vy
    ax, ay = (vx - previous[0], vy - previous[1]) if previous else (0, 0)
    side = 1 if vx >= 0 else -1
    x, y = player.x, player.y
    active = player.hook_state in (HookState.FLYING, HookState.ATTACHED)
    hx, hy = (player.hook_x - x, player.hook_y - y) if active else (0, 0)
    length = max(1, math.hypot(hx, hy))

    def blocked(dx, dy):
        return not arena_map.line_of_sight((x, y), (x + side * dx, y + dy))

    return (
        abs(vx) / SPEED_SCALE, vy / SPEED_SCALE, ax * side / 4, ay / 4,
        player.grounded, player.air_jump_used, hx * side / length, hy / length,
        pull[0] * side / 300, pull[1] / 300,
        blocked(50, 0), blocked(110, 0), blocked(0, -50), blocked(0, 50),
        blocked(0, -110), blocked(0, 110), blocked(72, 72), blocked(72, -72),
        player.hook_state == HookState.FLYING, player.hooked_player >= 0,
        player.aim_x * side, player.aim_y, length / 360, player.reload_ticks / 25,
    )


def pulls(players):
    """Sum the vectors to all players pulling each victim."""
    result = {}
    for p in players:
        if p.alive and p.hooked_player >= 0:
            victim = players[p.hooked_player]
            if victim.alive:
                x, y = result.get(victim.id, (0, 0))
                result[victim.id] = (x + p.x - victim.x, y + p.y - victim.y)
    return result


class Motion:
    def __init__(self, arena_map):
        self.map = arena_map
        self.previous = {}
        with np.load(Path(__file__).with_name("motion.npz")) as weights:
            self.w1, self.b1, self.w2, self.b2, self.w3, self.b3 = (
                weights[k] for k in ("w1", "b1", "w2", "b2", "w3", "b3")
            )

    def observe(self, players):
        self.pull = pulls(players)
        self.cache = {}
        self.last = self.previous
        self.previous = {p.id: (p.vx, p.vy) for p in players if p.alive}

    def displacement(self, p, ticks):
        # Cache the snapshot term. Only flight time changes during aim refinement.
        if p.id not in self.cache:
            inputs = features(self.map, p, self.last.get(p.id), self.pull.get(p.id, (0, 0)))
            self.cache[p.id] = np.asarray(inputs, np.float32) @ self.w1[:-1] + self.b1
        h1 = np.tanh(self.cache[p.id] + (ticks / TIME_SCALE) * self.w1[-1])
        h2 = np.tanh(h1 @ self.w2 + self.b2)
        vx, vy = h2 @ self.w3 + self.b3
        scale = ticks * SPEED_SCALE
        return float(vx) * (scale if p.vx >= 0 else -scale), float(vy) * scale
