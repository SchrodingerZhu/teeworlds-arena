"""Astra runs the flag as a group and sends the nearest players to intercept."""

import math

from arena import Context, FlagStatus, HookState, Input, PickupType, State, Tile, Weapon
from relay_motion import HORIZON, Motion
from mobility import Mobility

WEAPONS = {
    PickupType.SHOTGUN: Weapon.SHOTGUN,
    PickupType.GRENADE: Weapon.GRENADE,
    PickupType.LASER: Weapon.LASER,
}

# Speed in units per tick and drop per squared unit of travel.
BALLISTICS = {
    Weapon.GUN: (44, 0.000125),
    Weapon.SHOTGUN: (51, 0.000125),
    Weapon.GRENADE: (20, 0.0007),
}


def pos(obj):
    return obj.x, obj.y


def aim(me, target, weapon, motion):
    dx, dy = target.x - me.x, target.y - me.y
    if weapon not in BALLISTICS:
        return dx, dy
    speed, drop = BALLISTICS[weapon]
    x, y = dx, dy
    for _ in range(3):
        # Projectiles start 21 units in front of the shooter.
        travel = max(0, math.hypot(x, y) - 21)
        # The hit test sweeps a segment each tick. Aim at its midpoint.
        ticks = min(max(travel / speed - 0.5, 0), HORIZON)
        if ticks < 2:
            mx, my = target.vx * ticks, target.vy * ticks
        else:
            mx, my = motion.displacement(target, ticks)
        x = dx + mx
        y = dy + my - drop * travel**2
    return x, y


def weapon_for(me, distance, target):
    ammo = me.ammo
    if me.weapon == Weapon.NINJA:
        return Weapon.NINJA
    if ammo[Weapon.SHOTGUN] and distance < 180:
        return Weapon.SHOTGUN
    if distance < 120:
        # Start switching before a fast opponent enters hammer range.
        dx = target.x - me.x + 2.5 * (target.vx - me.vx)
        dy = target.y - me.y + 2.5 * (target.vy - me.vy)
        if distance < 62 or math.hypot(dx, dy) < 62:
            return Weapon.HAMMER
    if ammo[Weapon.LASER] and distance < 790:
        return Weapon.LASER
    if ammo[Weapon.GRENADE] and 70 < distance < 450:
        return Weapon.GRENADE
    if ammo[Weapon.SHOTGUN] and distance < 470:
        return Weapon.SHOTGUN
    return Weapon.GUN


def dodge(me, shots):
    """Jump when a crossing projectile would hit us on our current course."""
    if (me.air_jump_used and not me.grounded) or me.vy < -5:
        return False
    for shot in shots:
        x, y = shot.x - me.x, shot.y - me.y
        vx, vy = shot.vx - me.vx, shot.vy - me.vy
        # Time to closest approach under constant relative velocity.
        t = -(x * vx + y * vy) / max(1, vx * vx + vy * vy)
        if not 2.4 < t < 10:
            continue
        dx = x + vx * t
        drop = 0.28 if shot.weapon == Weapon.GRENADE else 0.24
        dy = y + vy * t + drop * t * (t - 1)
        if not me.grounded:
            dy -= 0.25 * t * (t + 1)
        if abs(dx) < 35 and -28 < dy < 42 and dy + (me.vy + 12) * (t - 1) > 35:
            return True
    return False


class Agent:
    def __init__(self, context: Context, weights=None):
        self.context = context
        self.small_team = context.team_size <= 2
        self.map = context.map
        self.motion = Motion(self.map)
        self.tiles = self.map.tiles.tolist()
        self.hazards = {x for row in self.tiles for x, tile in enumerate(row) if tile == Tile.DEATH}
        self.mobility = Mobility(context, weights)
        self.last_tick = -1

    def act(self, state: State) -> list[Input]:
        if state.tick < self.last_tick:
            for i in self.context.players:
                self.mobility.reset(i)
        self.last_tick = state.tick
        players = state.players
        self.motion.observe(players)
        allies = [players[i] for i in self.context.players if players[i].alive]
        enemies = [players[i] for i in self.context.enemies if players[i].alive]
        own, other = state.flags[self.context.team], state.flags[1 - self.context.team]
        goals = self.assign(allies, enemies, own, other)
        pickups = [p for p in state.pickups if p.available]
        shots = [s for s in state.projectiles if s.team != self.context.team]
        actions = []
        for i in self.context.players:
            me = players[i]
            if not me.alive:
                self.mobility.reset(i)
                actions.append(Input())
                continue
            goal = goals[i]
            # In large teams, keep half the players pushing through crowded lanes.
            slot = i % self.context.team_size
            rush = self.context.team_size >= 6 and slot < self.context.team_size // 2
            carrying = i == other.carrier
            attacking = other.status == FlagStatus.AT_STAND and goal == pos(other)
            escape = self.mobility.escape(me, enemies, carrying, state.tick)
            high = self.mobility.high_route(me, enemies, pickups, state.tick, attacking)
            if escape:
                goal, dropping = escape
            elif high:
                goal = high
            elif other.status == FlagStatus.AT_STAND:
                via = None
                if attacking and slot == 0:
                    via = self.mobility.flank(me, enemies, goal, pickups, state.tick)
                if via:
                    goal = via
                elif not rush:
                    goal = self.resupply(me, goal, pickups)
            action = self.control(me, goal, enemies, shots, own.carrier, carrying, state.tick)
            if high:
                action = self.mobility.climb_action(me, action, state.tick)
            elif escape and dropping:
                action.jump = action.hook = 0
            elif not escape:
                action = self.mobility.launch(me, goal, action, state.tick, carrying, enemies)
            actions.append(action)
        return actions

    def assign(self, allies, enemies, own, other):
        home = own.stand_x, own.stand_y
        # When a teammate takes the flag, sweep the route home ahead of them.
        carrying = other.status == FlagStatus.CARRIED
        if carrying:
            ahead = self.map.waypoint(pos(other), home, round(self.mobility.params.escort_lead))
            goals = {p.id: home if p.id == other.carrier else ahead for p in allies}
        else:
            goals = {p.id: pos(other) for p in allies}
        field = [p for p in allies if p.id != other.carrier]
        if own.status != FlagStatus.AT_STAND:
            # In a duel there is no teammate to break a flag standoff.
            if self.context.team_size == 1:
                field = allies
            target = pos(own)
            count = len(field) if carrying else (len(field) + 1) // 2
        else:
            intruders = [p for p in enemies if self.map.distance(pos(p), home) < self.mobility.params.defense_radius]
            if not intruders:
                return goals
            target = pos(min(intruders, key=lambda p: self.map.distance(pos(p), home)))
            count = min(len(intruders), len(field) if carrying else len(field) // 2)

        # A fresh spawn can take over an interception from a distant attacker.
        field.sort(key=lambda p: self.map.distance(pos(p), target))
        for p in field[:count]:
            goals[p.id] = target
        return goals

    def resupply(self, me, goal, pickups):
        here = pos(me)
        direct = self.map.distance(here, goal)
        # Finish the approach before detouring for another pickup.
        if direct <= 9:
            return goal
        best, choice = 0, None
        for pickup in pickups:
            point = pos(pickup)
            if math.dist(here, point) > 550:
                continue
            kind = pickup.type
            if kind == PickupType.HEALTH:
                value = 20 if me.health < 10 else 0
            elif kind == PickupType.ARMOR:
                value = self.mobility.params.armor_value if me.armor < 10 else 0
            elif kind in WEAPONS:
                value = self.mobility.params.weapon_value if me.ammo[WEAPONS[kind]] < 2 else 0
            elif kind == PickupType.NINJA:
                value = 8
            else:
                continue
            if not value:
                continue
            distance = self.map.distance(here, point)
            extra = distance + self.map.distance(point, goal) - direct
            score = value - max(0, extra) - 0.3 * distance
            if score > best:
                best, choice = score, pickup
        if choice is None:
            return goal
        # Reserve this pickup so the rest of the team keeps moving.
        pickups.remove(choice)
        return pos(choice)

    def choose_target(self, here, enemies, thief):
        # Prefer finishing a wounded opponent or stopping the flag thief.
        # With more teammates in range, focus fire on wounded targets sooner.
        health_weight = 18 if self.small_team else self.mobility.params.health_weight
        best, target = math.inf, None
        for enemy in enemies:
            distance = math.dist(here, pos(enemy))
            cost = distance + health_weight * (enemy.health + enemy.armor) - 180 * (enemy.id == thief)
            if cost < best and distance < 1150 and self.map.line_of_sight(here, pos(enemy)):
                best, target = cost, enemy
        return target

    def control(self, me, goal, enemies, shots, thief, carrying, tick) -> Input:
        here = pos(me)
        near = self.map.waypoint(here, goal, 2)
        far = self.map.waypoint(here, goal, 6)
        dx, dy = near[0] - me.x, near[1] - me.y
        fx, fy = far[0] - me.x, far[1] - me.y
        # Brake in the air, but steer all the way off platform edges on foot.
        steering = dx if me.grounded else dx - me.vx * 2
        action = Input(direction=(steering > 0) - (steering < 0), aim_x=fx, aim_y=fy)
        climbing = dy < -18 or (fy < -55 and dy < 15)
        # A fast tee can overshoot the next landing. Catch it before a death pit.
        col = int((me.x + 5 * me.vx) // 32)
        if col in self.hazards and me.vy >= 2 and not climbing:
            row = max(0, int(me.y // 32))
            if any(line[col] == Tile.DEATH for line in self.tiles[row:row + 9]):
                climbing = True
                dx = max(-38, min(38, dx))
                fy = -200
        if climbing and (me.grounded or (not me.air_jump_used and me.vy > -2)):
            action.jump = tick % 2

        if not climbing and dodge(me, shots):
            action.jump = 1

        target = self.choose_target(here, enemies, thief)
        distance = math.dist(here, pos(target)) if target else math.inf
        if target:
            self.attack(me, target, distance, action)
        else:
            # The gun replenishes ammunition while equipped.
            action.weapon = Weapon.GUN

        # Only the launch tick of the hook needs our aim. Keep shooting in flight.
        # In a crowd, save the hook for the last stretch to the flag.
        can_pull = not climbing and not carrying and (self.small_team or self.map.distance(here, goal) > 9)
        if me.hook_state == HookState.FLYING:
            action.hook = 1
        elif me.hook_state == HookState.ATTACHED:
            if me.hooked_player >= 0:
                action.hook = can_pull and any(p.id == me.hooked_player for p in enemies)
            else:
                hx, hy = me.hook_x - me.x, me.hook_y - me.y
                # Release anchors that pull us back into the underside of a ledge.
                upward = climbing and hy < -30 and hx * dx > -1000
                forward = hx * dx > 1700 and abs(dx) > 28 and dy < 24
                action.hook = math.hypot(hx, hy) > 50 and (upward or forward)
        elif me.hook_state == HookState.IDLE:
            if can_pull and target and distance < 335:
                action.hook = 1
                if not action.fire:
                    action.aim_x = target.x - me.x + target.vx * distance / 80
                    action.aim_y = target.y - me.y + target.vy * distance / 80
            elif (climbing and me.vy > -9) or (abs(fx) > 110 and abs(me.vx) < 14 and dy < 20):
                # Give a ready shot priority unless the hook is our only way up.
                if action.fire and not (climbing and not me.grounded and me.air_jump_used):
                    return action
                anchor = self.anchor(me, dx if climbing else fx, fy, climbing)
                if anchor:
                    action.hook = 1
                    action.fire = 0
                    action.aim_x, action.aim_y = anchor
        return action

    def attack(self, me, target, distance, action):
        weapon = weapon_for(me, distance, target)
        action.weapon = weapon
        if me.reload_ticks or not me.ammo[weapon]:
            return
        if weapon == Weapon.HAMMER:
            # At contact range both the gun and hammer can use the same aim.
            if distance > 62 or me.weapon not in (Weapon.HAMMER, Weapon.GUN):
                return
        elif me.weapon != weapon:
            return
        action.fire = 1
        action.aim_x, action.aim_y = aim(me, target, weapon, self.motion)

    def anchor(self, me, dx, dy, climbing):
        """Probe outward from the route heading for a hookable surface."""
        angle = math.atan2(min(dy, -100 if climbing else 0), dx)
        for offset in (0, -0.24, 0.24, -0.5, 0.5, -0.85, 0.85, -1.2, 1.2):
            x, y = math.cos(angle + offset), math.sin(angle + offset)
            if (climbing and y > -0.45) or (not climbing and (x * dx < 70 or y > 0.3)):
                continue
            for r in range(40, 355, 14):
                row, col = int((me.y + r * y) // 32), int((me.x + r * x) // 32)
                if not (0 <= row < self.map.height and 0 <= col < self.map.width):
                    break
                tile = self.tiles[row][col]
                if tile == Tile.SOLID and r >= 90 and (not climbing or r * y < -90):
                    return x, y
                if tile != Tile.EMPTY:
                    break
        return None
