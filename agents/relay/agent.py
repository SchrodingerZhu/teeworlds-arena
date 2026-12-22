"""Relay runs the flag as a group and sends the nearest players to intercept."""

import math

from arena import Context, FlagStatus, HookState, Input, PickupType, State, Tile, Weapon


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


def aim(me, target, weapon):
    dx, dy = target.x - me.x, target.y - me.y
    if weapon not in BALLISTICS:
        return dx, dy
    speed, drop = BALLISTICS[weapon]
    x, y = dx, dy
    for _ in range(3):
        # Projectiles start 21 units in front of the shooter.
        travel = max(0, math.hypot(x, y) - 21)
        ticks = min(travel / speed, 18)
        x = dx + target.vx * ticks
        y = dy + target.vy * ticks - drop * travel**2
        if not target.grounded:
            y += 0.25 * ticks**2
    return x, y


def weapon_for(me, distance):
    ammo = me.ammo
    if me.weapon == Weapon.NINJA:
        return Weapon.NINJA
    if ammo[Weapon.SHOTGUN] and distance < 180:
        return Weapon.SHOTGUN
    if distance < 61:
        return Weapon.HAMMER
    if ammo[Weapon.LASER] and distance < 790:
        return Weapon.LASER
    if ammo[Weapon.GRENADE] and 70 < distance < 450:
        return Weapon.GRENADE
    if ammo[Weapon.SHOTGUN] and distance < 470:
        return Weapon.SHOTGUN
    return Weapon.GUN


class Agent:
    def __init__(self, context: Context):
        self.context = context
        self.map = context.map
        self.tiles = self.map.tiles.tolist()

    def act(self, state: State) -> list[Input]:
        players = state.players
        allies = [players[i] for i in self.context.players if players[i].alive]
        enemies = [players[i] for i in self.context.enemies if players[i].alive]
        own, other = state.flags[self.context.team], state.flags[1 - self.context.team]
        goals = self.assign(allies, enemies, own, other)
        pickups = [p for p in state.pickups if p.available]
        actions = []
        for i in self.context.players:
            me = players[i]
            if not me.alive:
                actions.append(Input())
                continue
            goal = goals[i]
            if other.status == FlagStatus.AT_STAND:
                goal = self.resupply(me, goal, pickups)
            actions.append(self.control(me, goal, enemies, own.carrier, i == other.carrier, state.tick))
        return actions

    def assign(self, allies, enemies, own, other):
        home = own.stand_x, own.stand_y
        # When a teammate takes the flag, sweep the route home ahead of them.
        carrying = other.status == FlagStatus.CARRIED
        if carrying:
            ahead = self.map.waypoint(pos(other), home, 8)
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
            intruders = [p for p in enemies if self.map.distance(pos(p), home) < 26]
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
        if direct <= 4:
            return goal
        best, choice = 0, None
        for pickup in pickups:
            point = pos(pickup)
            if math.dist(here, point) > 430:
                continue
            kind = pickup.type
            if kind == PickupType.HEALTH:
                value = 10 if me.health < 9 else 0
            elif kind == PickupType.ARMOR:
                value = 8 if me.armor < 9 else 0
            elif kind in WEAPONS:
                value = 15 if me.ammo[WEAPONS[kind]] < 2 else 0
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
        best, target = math.inf, None
        for enemy in enemies:
            distance = math.dist(here, pos(enemy))
            cost = distance + 9 * (enemy.health + enemy.armor) - 180 * (enemy.id == thief)
            if cost < best and distance < 850 and self.map.line_of_sight(here, pos(enemy)):
                best, target = cost, enemy
        return target

    def control(self, me, goal, enemies, thief, carrying, tick) -> Input:
        here = pos(me)
        near = self.map.waypoint(here, goal, 2)
        far = self.map.waypoint(here, goal, 6)
        dx, dy = near[0] - me.x, near[1] - me.y
        fx, fy = far[0] - me.x, far[1] - me.y
        # Brake in the air, but steer all the way off platform edges on foot.
        steering = dx if me.grounded else dx - me.vx * 2
        action = Input(direction=(steering > 0) - (steering < 0), aim_x=fx, aim_y=fy)
        climbing = dy < -18 or (fy < -55 and dy < 15)
        if climbing and (me.grounded or (not me.air_jump_used and me.vy > -2)):
            action.jump = tick % 2

        target = self.choose_target(here, enemies, thief)
        distance = math.inf
        if target:
            distance = math.dist(here, pos(target))
            action.weapon = weapon_for(me, distance)
            action.aim_x, action.aim_y = aim(me, target, action.weapon)
            action.fire = me.reload_ticks == 0 and me.ammo[action.weapon] != 0

        # Only the launch tick of the hook needs our aim. Keep shooting in flight.
        can_pull = not climbing and not carrying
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
            elif (climbing and me.vy > -9) or (abs(fx) > 110 and abs(me.vx) < 11 and dy < 20):
                anchor = self.anchor(me, dx if climbing else fx, fy, climbing)
                if anchor:
                    action.hook = 1
                    action.fire = 0
                    action.aim_x, action.aim_y = anchor
        return action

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
