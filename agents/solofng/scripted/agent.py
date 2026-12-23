"""Hand-written baseline.

It freezes enemies with the laser. Then it goes to a frozen player, and moves
the player into the spikes with the hook and the hammer.
"""

import math

import numpy as np

from arena.solofng import SPIKE_POINTS, Context, HookState, Input, State, Tile, Weapon

TILE = 32
LASER_RANGE = 780
HOOK_RANGE = 360
HAMMER_RANGE = 55
PUSH_DISTANCE = 14  # tiles to the spikes from which the hammer is better than the hook
DEEP = 14  # tiles that are enough to leave a pit


def position(thing) -> tuple[float, float]:
    return thing.x, thing.y


def direction_to(start, goal) -> tuple[float, float]:
    length = math.dist(start, goal) or 1.0
    return (goal[0] - start[0]) / length, (goal[1] - start[1]) / length


class Agent:
    def __init__(self, context: Context):
        self.context = context
        self.map = context.map
        rows, columns = np.nonzero(np.isin(self.map.tiles, list(SPIKE_POINTS)))
        self.spikes = np.stack([columns, rows], axis=1) * TILE + TILE / 2
        # A better tile seems nearer, so that a detour of 5 tiles for each point is worthwhile.
        points = np.array([SPIKE_POINTS[Tile(t)] for t in self.map.tiles[rows, columns]])
        self.bonus = (points - min(SPIKE_POINTS.values())) * 5
        self.pit = self.find_pits()

    def find_pits(self) -> np.ndarray:
        """Distance in tiles to spikes straight below each tile, or a large value above safe ground."""
        pit = np.full(self.map.tiles.shape, np.inf)
        below = np.full(self.map.width, np.inf)
        for row in range(self.map.height - 1, -1, -1):
            tiles = self.map.tiles[row]
            solid = np.isin(tiles, [Tile.SOLID, Tile.UNHOOKABLE])
            below = np.where(solid, np.inf, np.where(tiles == Tile.EMPTY, below + 1, 0))
            pit[row] = below
        return pit

    def act(self, state: State) -> Input:
        me = state.players[self.context.player]
        if not me.alive or me.frozen_ticks:
            return Input()
        enemies = [p for i in self.context.enemies if (p := state.players[i]).alive]
        action = Input(aim_x=me.aim_x, aim_y=me.aim_y, weapon=Weapon.LASER)

        victim = self.choose_victim(me, enemies)
        if victim:
            self.sacrifice(state, me, victim, action)
        else:
            target = min(enemies, key=lambda p: math.dist(position(me), position(p)), default=None)
            if target:
                self.move(state, me, position(target), action)
        self.shoot(me, enemies, action)
        self.avoid_spikes(me, action)
        return action

    def choose_victim(self, me, enemies):
        """The frozen player that is nearest, if there is time to reach it."""
        if not len(self.spikes):
            return None
        best, best_distance = None, math.inf
        for player in enemies:
            if player.frozen_ticks:
                distance = self.map.distance(position(me), position(player))
                if distance * 4 < player.frozen_ticks and distance < best_distance:
                    best, best_distance = player, distance
        return best

    def choose_spike(self, point) -> tuple[float, float]:
        """The best spike by path length, from those that are near in a straight line."""
        candidates = np.argsort(np.hypot(*(self.spikes - point).T) / TILE - self.bonus)[:12:3]
        best = min(candidates, key=lambda i: self.map.distance(point, self.spikes[i]) - self.bonus[i])
        return tuple(self.spikes[best].tolist())

    def sacrifice(self, state: State, me, victim, action: Input) -> None:
        """Moves a frozen player along the path to the spikes."""
        here, there = position(me), position(victim)
        spike = self.choose_spike(there)
        if math.dist(there, spike) < 6 * TILE and self.map.line_of_sight(there, spike):
            push = direction_to(there, spike)
        else:
            push = direction_to(there, self.map.waypoint(there, spike, 4))
        apart = math.dist(here, there)
        aim = direction_to(here, there)
        behind = aim[0] * push[0] + aim[1] * push[1] > 0.3

        # The hammer pushes away from this player, so it is useful from behind the victim.
        if apart < HAMMER_RANGE and behind:
            action.weapon = Weapon.HAMMER
            action.fire = 1
            action.aim_x, action.aim_y = aim
            action.direction = (push[0] > 0) - (push[0] < 0)
            return

        # The hook pulls towards this player, so it is useful ahead of the victim.
        # Near the spikes, that place is dangerous.
        near_spikes = self.map.distance(there, spike) < PUSH_DISTANCE
        holds_victim = me.hooked_player == victim.id
        if not behind and not near_spikes and (holds_victim or self.can_hook(here, there)):
            self.move(state, me, spike, action)
            action.hook = holds_victim or me.hook_state in (HookState.IDLE, HookState.FLYING)
            action.aim_x, action.aim_y = aim
            return

        start = there[0] - push[0] * 1.5 * TILE, there[1] - push[1] * 1.5 * TILE
        self.move(state, me, start if near_spikes else there, action)
        if near_spikes and not behind and apart < 3 * TILE and me.grounded:
            action.jump = state.tick % 2  # over the victim

    def can_hook(self, here, there) -> bool:
        return math.dist(here, there) < HOOK_RANGE and self.map.line_of_sight(here, there)

    def move(self, state: State, me, goal, action: Input) -> None:
        here = position(me)
        near, far = self.map.waypoint(here, goal, 2), self.map.waypoint(here, goal, 7)
        dx, dy = near[0] - me.x, near[1] - me.y
        margin = 1 if me.grounded and dy > 0 else 6  # to go down, the player must leave the edge completely
        action.direction = (dx > margin) - (dx < -margin)
        climbing = far[1] < me.y - 40

        # A jump needs a new press, so the button is released on every other tick.
        wants_jump = dy < -20 or (me.grounded and climbing)
        if wants_jump and state.tick % 2 and (me.grounded or (me.vy > -2 and not me.air_jump_used)):
            action.jump = 1

        action.aim_x, action.aim_y = far[0] - me.x, far[1] - me.y
        if me.hook_state in (HookState.FLYING, HookState.ATTACHED):
            passed = me.hook_y - me.y > -20 or math.dist(here, (me.hook_x, me.hook_y)) < 60
            stuck = math.hypot(me.vx, me.vy) < 3
            action.hook = me.hook_state == HookState.FLYING or (climbing and not passed and not stuck)
        elif me.hook_state == HookState.IDLE and climbing:
            anchor = self.find_anchor(me, far)
            if anchor:
                action.aim_x, action.aim_y = anchor
                action.hook = 1

    def find_anchor(self, me, target):
        """Direction of a hookable tile above, as near as possible to the direction of travel."""
        travel = math.atan2(target[1] - me.y, target[0] - me.x)
        for offset in (0, 0.25, -0.25, 0.5, -0.5, 0.8, -0.8):
            dx, dy = math.cos(travel + offset), math.sin(travel + offset)
            if dy > -0.3:
                continue
            for reach in range(64, HOOK_RANGE, 16):
                tile = self.tile_at(me.x + dx * reach, me.y + dy * reach)
                if tile == Tile.SOLID and reach > 90:
                    return dx, dy
                if tile in (Tile.SOLID, Tile.UNHOOKABLE):
                    break
        return None

    def tile_at(self, x: float, y: float) -> int:
        row, column = int(y // TILE), int(x // TILE)
        if 0 <= row < self.map.height and 0 <= column < self.map.width:
            return self.map.tiles[row, column]
        return Tile.UNHOOKABLE

    def shoot(self, me, enemies, action: Input) -> None:
        """Fires at the nearest player that is not frozen. The laser hits at once."""
        if me.reload_ticks[Weapon.LASER]:
            return
        here = position(me)
        targets = [
            p
            for p in enemies
            if not p.frozen_ticks
            and math.dist(here, position(p)) < LASER_RANGE
            and self.map.line_of_sight(here, position(p))
        ]
        if targets:
            target = min(targets, key=lambda p: math.dist(here, position(p)))
            action.aim_x, action.aim_y = target.x - me.x, target.y - me.y
            action.weapon = Weapon.LASER
            action.fire = me.weapon == Weapon.LASER
            if me.hook_state == HookState.IDLE:
                action.hook = 0  # the hook and the laser use the same aim

    def avoid_spikes(self, me, action: Input) -> None:
        """Leaves a pit with spikes at the bottom."""
        row, column = int(me.y // TILE), int(me.x // TILE)
        if me.vy < 0 or not self.is_pit(row, column):
            return
        for distance in range(1, 12):
            for side in (-1, 1):
                if not self.is_pit(row, column + side * distance):
                    action.direction = side
                    action.jump = not me.air_jump_used
                    anchor = self.find_anchor(me, (me.x + side * 4 * TILE, me.y - 6 * TILE))
                    if anchor and me.hook_state != HookState.RETRACTED:
                        action.hook = 1
                        action.fire = 0
                        action.aim_x, action.aim_y = anchor
                    else:
                        action.hook = 0
                    return

    def is_pit(self, row: int, column: int) -> bool:
        inside = 0 <= row < self.map.height and 0 <= column < self.map.width
        return inside and self.pit[row, column] < DEEP
