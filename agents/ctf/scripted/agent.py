"""Hand-written baseline: one defender, the others attack.

It moves with paths, jumps and the hook, picks a weapon by distance, and leads
its shots.
"""

import math

from arena.ctf import Context, FlagStatus, HookState, Input, PickupType, State, Tile, Weapon

HOOK_RANGE = 360
SPEED = {Weapon.GUN: (2200, 1.25), Weapon.SHOTGUN: (2750, 1.25), Weapon.GRENADE: (1000, 7.0)}
USEFUL_PICKUPS = {
    PickupType.GRENADE: Weapon.GRENADE,
    PickupType.SHOTGUN: Weapon.SHOTGUN,
    PickupType.LASER: Weapon.LASER,
}


def position(thing) -> tuple[float, float]:
    return thing.x, thing.y


class Agent:
    def __init__(self, context: Context):
        self.context = context
        self.map = context.map

    def act(self, state: State) -> list[Input]:
        players = state.players
        return [self.control(state, players, players[i]) for i in self.context.players]

    def control(self, state: State, players, me) -> Input:
        if not me.alive:
            return Input()
        action = Input()
        goal = self.choose_goal(state, players, me)
        self.move(state, me, goal, action)
        self.fight(players, me, action)
        return action

    def choose_goal(self, state: State, players, me):
        team = self.context.team
        own, enemy = state.flags[team], state.flags[1 - team]
        home = own.stand_x, own.stand_y
        here = position(me)
        if enemy.status == FlagStatus.CARRIED and enemy.carrier == me.id:
            return home

        goal = position(enemy)
        defender = self.context.team_size > 1 and me.id == self.context.players[0]
        if own.status != FlagStatus.AT_STAND:
            nearest = min(
                (p for p in players if p.team == team and p.alive),
                key=lambda p: self.map.distance(position(p), position(own)),
            )
            if defender or nearest.id == me.id or enemy.status == FlagStatus.CARRIED:
                goal = position(own)
        elif defender:
            intruders = [
                p for p in players if p.team != team and p.alive and self.map.distance(position(p), home) < 25
            ]
            goal = position(min(intruders, key=lambda p: math.dist(position(p), here))) if intruders else home

        return self.detour(state, me, here) or goal

    def detour(self, state: State, me, here):
        """A pickup that is near and useful."""
        best, best_distance = None, 12 if me.health + me.armor < 8 else 7
        for pickup in state.pickups:
            if not pickup.available:
                continue
            weapon = USEFUL_PICKUPS.get(pickup.type)
            wanted = (
                (pickup.type == PickupType.HEALTH and me.health < 8)
                or (pickup.type == PickupType.ARMOR and me.armor < 8)
                or (weapon and me.ammo[weapon] < 4)
            )
            if wanted:
                distance = self.map.distance(here, position(pickup))
                if distance < best_distance:
                    best, best_distance = position(pickup), distance
        return best

    def move(self, state: State, me, goal, action: Input) -> None:
        here = position(me)
        near = self.map.waypoint(here, goal, 2)
        far = self.map.waypoint(here, goal, 7)
        dx, dy = near[0] - me.x, near[1] - me.y
        action.direction = (dx > 6) - (dx < -6)
        climbing = far[1] < me.y - 40

        # A jump needs a new press, so the button is released on every other tick.
        wants_jump = dy < -20 or (me.grounded and climbing)
        if wants_jump and state.tick % 2 and (me.grounded or (me.vy > -2 and not me.air_jump_used)):
            action.jump = 1

        action.aim_x, action.aim_y = far[0] - me.x, far[1] - me.y
        if me.hook_state in (HookState.FLYING, HookState.ATTACHED):
            passed = (me.hook_y - me.y) > -20 or math.dist(here, (me.hook_x, me.hook_y)) < 60
            action.hook = not (me.hook_state == HookState.ATTACHED and (passed or not climbing))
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
                column = int((me.x + dx * reach) // 32)
                row = int((me.y + dy * reach) // 32)
                if not (0 <= row < self.map.height and 0 <= column < self.map.width):
                    break
                tile = self.map.tiles[row, column]
                if tile == Tile.SOLID and reach > 90:
                    return dx, dy
                if tile != Tile.EMPTY:
                    break
        return None

    def fight(self, players, me, action: Input) -> None:
        here = position(me)
        visible = [
            p
            for p in players
            if p.team != me.team and p.alive and self.map.line_of_sight(here, position(p))
        ]
        if not visible or action.hook:
            return
        enemy = min(visible, key=lambda p: math.dist(here, position(p)))
        distance = math.dist(here, position(enemy))
        action.weapon = self.choose_weapon(me, distance)
        if distance < 750 and me.weapon == action.weapon:
            action.aim_x, action.aim_y = self.lead(me, enemy)
            action.fire = 1

    def choose_weapon(self, me, distance: float) -> Weapon:
        if distance < 55:
            return Weapon.HAMMER
        order = [Weapon.LASER, Weapon.GRENADE, Weapon.GUN]
        if distance < 300:
            order = [Weapon.SHOTGUN, Weapon.GRENADE, Weapon.LASER, Weapon.GUN]
        for weapon in order:
            if me.has_weapon[weapon] and me.ammo[weapon]:
                return weapon
        return Weapon.HAMMER

    def lead(self, me, enemy) -> tuple[float, float]:
        dx, dy = enemy.x - me.x, enemy.y - me.y
        if me.weapon not in SPEED:
            return dx, dy
        speed, curvature = SPEED[me.weapon]
        x, y = dx, dy
        for _ in range(3):
            time = min(math.hypot(x, y) / speed, 1.0)
            x = dx + enemy.vx * time * 50
            y = dy + enemy.vy * time * 50 - curvature / 10000 * (speed * time) ** 2
        return x, y
