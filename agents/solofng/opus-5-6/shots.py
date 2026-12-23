"""Finds laser shots that hit. training/observe.h has the same calculations."""

from math import hypot

import numpy as np
from geometry import TILE, World

LASER_REACH = 800
HIT_RADIUS = 28
AIM_OFFSET = 20
BOUNCE_TICKS = 7
BOUNCE_ENEMIES = 4
BOUNCE_CANDIDATES = 12
BOUNCE_SPAN = 24


def is_blocked(me, players, target, aim, reach) -> bool:
    """True when a different player is on the line before the target."""
    for p in players:
        if p is target or p is me or not p.alive:
            continue
        dx, dy = p.x - me.x, p.y - me.y
        if 0 < dx * aim[0] + dy * aim[1] < reach and abs(dx * aim[1] - dy * aim[0]) < HIT_RADIUS + 1:
            return True
    return False


def direct_shot(world: World, me, players):
    """Direction of a laser that hits an enemy at once, or None. The most dangerous enemy comes first."""
    targets = []
    for p in players:
        if p is not me and p.alive and not p.frozen:
            away = hypot(p.x - me.x, p.y - me.y)
            if 1 < away < LASER_REACH + 20:
                targets.append((p.laser_reload, away, p.index, p))
    if not targets:
        return None
    targets.sort()
    options, lines = [], []
    for _, away, _, p in targets:
        dx, dy = p.x - me.x, p.y - me.y
        for offset in (0, AIM_OFFSET, -AIM_OFFSET):
            ax, ay = dx - dy / away * offset, dy + dx / away * offset
            length = hypot(ax, ay)
            ax, ay = ax / length, ay / length
            # The laser hits when it is this far, so a wall directly before the target does not matter.
            reach = max(away - (16 if offset else 25), 1)
            options.append((p, away, (ax, ay)))
            lines.append((me.x, me.y, me.x + ax * reach, me.y + ay * reach))
    visible = world.sight(np.array(lines, np.float32))
    for index in np.flatnonzero(visible):
        target, away, aim = options[index]
        if not is_blocked(me, players, target, aim, away) and world.laser_path(*lines[index]):
            return aim
    return None


def predict(world: World, p, ticks: int) -> tuple[float, float]:
    """Where a player is after some ticks, if its input stays the same."""
    x, y = p.x, p.y
    side = (p.vx > 0) - (p.vx < 0)
    for k in range(1, ticks + 1):
        if world.is_wall(p.x + p.vx * k + 14 * side, p.y):
            break
        x = p.x + p.vx * k
    if p.grounded:
        return x, y
    for k in range(1, ticks + 1):
        fall = p.vy * k + 0.25 * k * (k + 1)
        if world.is_wall(x, p.y + fall + (14 if fall > 0 else -14)):
            break
        y = p.y + fall
    return x, y


def bounce_shot(world: World, me, players):
    """A laser that hits an enemy after one reflection: (enemy, aim, length), or None."""
    near = []
    for p in players:
        if p is not me and p.alive and not p.frozen:
            away = hypot(p.x - me.x, p.y - me.y)
            if away < LASER_REACH - 40:
                near.append((away, p.index, p))
    if not near:
        return None
    near.sort()
    near = [p for _, _, p in near[:BOUNCE_ENEMIES]]
    ends = np.array([predict(world, p, BOUNCE_TICKS) for p in near])
    # Mirror each target at the lines between rows (axis 0) and at the lines between columns (axis 1).
    found = []
    for axis, (a0, a1) in enumerate(((me.y, me.x), (me.x, me.y))):
        own = int(a0 // TILE)
        line = np.concatenate([np.arange(own - BOUNCE_SPAN, own), np.arange(own + 1, own + BOUNCE_SPAN + 1)])
        side = np.where(line > own, 1, -1)
        plane = np.where(side > 0, line * TILE - 0.75, (line + 1) * TILE - 0.25)
        b0, b1 = ends[:, 1 - axis, None], ends[:, axis, None]
        mirrored = 2 * plane - b0
        length = np.hypot(mirrored - a0, b1 - a1)
        possible = ((plane - a0) * side >= 20) & ((plane - b0) * side >= 4) & (length <= LASER_REACH - 10)
        enemy, which = np.nonzero(possible)
        if not len(enemy):
            continue
        plane, side, line, length = plane[which], side[which], line[which], length[enemy, which]
        hit = a1 + (b1[enemy, 0] - a1) * (plane - a0) / (mirrored[enemy, which] - a0)
        inside = line * TILE + 16.0
        outside = inside - side * TILE
        xy = lambda depth: (depth, hit) if axis else (hit, depth)  # noqa: E731
        surface = world.wall[world.padded_index(*xy(inside))] & ~world.wall[world.padded_index(*xy(outside))]
        x, y = xy(plane - side * 1.5)
        for k in np.flatnonzero(surface):
            found.append((length[k], enemy[k], axis, line[k], x[k], y[k]))
    if not found:
        return None
    found = sorted(found)[:BOUNCE_CANDIDATES]
    walls = np.array([f[4:] for f in found])
    targets = ends[[f[1] for f in found]]
    starts = np.broadcast_to((me.x, me.y), walls.shape)
    lines = np.concatenate([np.concatenate([starts, walls], 1), np.concatenate([walls, targets], 1)])
    visible = world.sight(lines.astype(np.float32)).reshape(2, -1).all(0)
    for k in np.flatnonzero(visible):
        dx, dy = float(walls[k, 0]) - me.x, float(walls[k, 1]) - me.y
        away = hypot(dx, dy)
        aim = dx / away, dy / away
        if not is_blocked(me, players, None, aim, away):
            return near[found[k][1]], aim, float(found[k][0])
    return None
