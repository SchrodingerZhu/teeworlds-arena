"""What the policy sees. training/observe.h has the same calculations."""

import numpy as np
from geometry import TILE, World

from arena.solofng import HookState, Weapon

RAYS = 32
RAY_SAMPLES = 24
RAY_STEP = 16
RAY_ANGLES = np.arange(RAYS) * (2 * np.pi / RAYS)
RAY_X, RAY_Y = (
    (f(RAY_ANGLES)[:, None] * RAY_STEP * np.arange(1, RAY_SAMPLES + 1)).astype(np.float32) for f in (np.cos, np.sin)
)
OWN_FEATURES = 36
ENEMY_FEATURES = 46
SIGHT_DISTANCE = 1100
NUM_PATHS = 6
HAMMER_REACH, HAMMER_NEAR = 62, 80
HOOK_NEAR = 600
# Lines of sight: (is this player moved ahead, is the enemy moved ahead, offset of this player)
SIGHT_LINES = (
    (0, 0, 0, 0),
    (6, 6, 0, 0),
    (0, 6, 0, 0),
    (0, 0, -56, 0),
    (0, 0, 56, 0),
    (0, 0, 0, -72),
    (0, 0, 0, 56),
)
SIGHT_LINES = np.array(SIGHT_LINES, np.float32)


class Memory:
    """What the state does not show about this player."""

    jump = direction = hook_ticks = 0


def rays(world: World, x: float, y: float) -> np.ndarray:
    """For each direction: distance to a wall, whether the hook holds there, and distance to danger."""
    index = world.padded_index(x + RAY_X, y + RAY_Y)
    wall = world.wall[index]
    first = np.where(wall.any(1), wall.argmax(1), RAY_SAMPLES)
    danger = world.danger[index]
    first_danger = np.where(danger.any(1), danger.argmax(1), RAY_SAMPLES)
    out = np.ones((RAYS, 3), np.float32)
    hit = first < RAY_SAMPLES
    out[hit, 0] = (first[hit] + 1) / RAY_SAMPLES
    out[:, 1] = hit & world.solid[index[np.arange(RAYS), np.minimum(first, RAY_SAMPLES - 1)]]
    dangerous = first_danger < first
    out[dangerous, 2] = (first_danger[dangerous] + 1) / RAY_SAMPLES
    return out.ravel()


def enemy_features(world: World, me, enemies, players, bounce) -> np.ndarray:
    """One row for each enemy that is alive."""
    out = np.zeros((len(enemies), ENEMY_FEATURES), np.float32)
    if not enemies:
        return out
    hooks = [(p.index, p.hooked) for p in players if p.alive and p.hooked >= 0 and p is not me]
    values = np.array(
        [
            (
                e.x,
                e.y,
                e.vx,
                e.vy,
                free := not e.frozen,
                e.frozen / 500,
                e.laser_reload / 40,
                free and not e.laser_reload,
                free and e.weapon == Weapon.HAMMER,
                e.grounded,
                e.air_jump_used,
                e.touched_by == me.index,
                e.touched_by < 0,
                me.hooked == e.index,
                e.hooked == me.index,
                e.hooked >= 0 and e.hooked != me.index,
                any(target == e.index for _, target in hooks),
                e.hook_state == HookState.ATTACHED and e.hooked < 0,
                bounce is not None and bounce[0] is e,
            )
            for e in enemies
        ],
        np.float32,
    )
    x, y, vx, vy = values[:, :4].T
    dx, dy = x - me.x, y - me.y
    away = np.hypot(dx, dy) + 1e-3
    out[:, 0] = dx / 400
    out[:, 1] = dy / 400
    out[:, 7] = (vx - me.vx) / 15
    out[:, 8] = (vy - me.vy) / 15
    out[:, 9] = vx / 15
    out[:, 10] = vy / 15
    np.clip(out, -3, 3, out)
    out[:, 2] = np.clip(dx / 80, -1, 1)
    out[:, 3] = np.clip(dy / 80, -1, 1)
    out[:, 4] = np.minimum(away / 800, 3)
    out[:, 5] = dx / away
    out[:, 6] = dy / away
    out[:, 11:26] = values[:, 4:]
    out[:, 26] = away < HAMMER_REACH

    near = np.flatnonzero(away < SIGHT_DISTANCE)
    if len(near):
        ahead, enemy_ahead, offset_x, offset_y = SIGHT_LINES.T
        lines = np.empty((len(near), len(SIGHT_LINES), 4), np.float32)
        lines[..., 0] = me.x + ahead * me.vx + offset_x
        lines[..., 1] = me.y + ahead * me.vy + offset_y
        lines[..., 2] = x[near, None] + enemy_ahead * vx[near, None]
        lines[..., 3] = y[near, None] + enemy_ahead * vy[near, None]
        out[near, 27:34] = world.sight(lines.reshape(-1, 4)).reshape(len(near), -1)
    out[:, 34:42] = world.spikes[[world.tile_index(e.x, e.y) for e in enemies]]
    for index in np.argsort(away, kind="stable")[:NUM_PATHS]:
        e = enemies[index]
        length, path_x, path_y = world.path((me.x, me.y), (e.x, e.y))
        out[index, 42:] = 1, min(length / 60, 3), path_x, path_y
    return out


def own_features(world: World, me, enemies, players, bounce, memory: Memory) -> np.ndarray:
    clip = lambda value, limit: min(max(value, -limit), limit)  # noqa: E731
    hooking = me.hook_state in (HookState.FLYING, HookState.ATTACHED)
    near = any((e.x - me.x) ** 2 + (e.y - me.y) ** 2 < HAMMER_NEAR**2 for e in enemies)
    return np.concatenate(
        [
            (
                clip(me.vx / 15, 3),
                clip(me.vy / 15, 3),
                me.grounded,
                me.air_jump_used,
                memory.jump,
                memory.direction,
                *(me.hook_state == state for state in HookState),
                clip((me.hook_x - me.x) / 380, 2) if hooking else 0,
                clip((me.hook_y - me.y) / 380, 2) if hooking else 0,
                me.hooked >= 0,
                min(memory.hook_ticks / 60, 3),
                me.laser_reload / 40,
                me.laser_reload == 0,
                me.hammer_reload / 16,
                me.weapon == Weapon.HAMMER,
                2 * (me.x / TILE % 1) - 1,
                2 * (me.y / TILE % 1) - 1,
            ),
            world.spikes[world.tile_index(me.x, me.y)],
            (
                len(players) / 16,
                len(enemies) / 15,
                sum(not e.frozen for e in enemies) / 15,
                bounce is not None,
                bounce[2] / 800 if bounce else 0,
                *(bounce[1] if bounce else (0, 0)),
                near,
            ),
            rays(world, me.x, me.y),
        ],
        dtype=np.float32,
    )
