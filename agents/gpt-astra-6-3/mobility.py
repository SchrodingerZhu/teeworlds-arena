"""Short-horizon grenade jumps and longer-term route choices for Astra."""

import math
from pathlib import Path
from typing import NamedTuple

import numpy as np

from arena import Input, PickupType, Weapon

# Horizontal aim against the direction of travel, ticks between jumping and firing.
SHOTS = ((0.0, 1), (0.65, 1), (1.5, 1), (2.8, 0), (1.35, 0))
ROOT = Path(__file__).parent


def boost_input(kind, side, age):
    """The jump resets vertical speed. Add the vertical impulse after that reset."""
    angle, delay = SHOTS[kind]
    return Input(direction=side, jump=age == 0, weapon=Weapon.GRENADE,
                 fire=age == delay, aim_x=-angle * side, aim_y=1)


def terrain(arena_map, me, goal):
    """Mirror the path, velocity and clearance measurements into travel coordinates."""
    here = me.x, me.y
    points = [arena_map.waypoint(here, goal, k) for k in (3, 7, 14)]
    side = 1 if points[1][0] >= me.x else -1
    if abs(points[1][0] - me.x) < 16:
        side = 1 if points[-1][0] >= me.x else -1
    inputs = [me.vx * side / 12, me.vy / 12]
    for (x, y), scale in zip(points, (96, 224, 448)):
        inputs.extend(((x - me.x) * side / scale, (y - me.y) / scale))
    # Probe the ceiling, takeoff surface and any lip across the flight path.
    for dx, dy in ((0, -96), (0, -240), (0, -420), (96, 0), (224, 0),
                   (80, -120), (160, -240), (280, -190), (320, -50),
                   (-64, 32), (-100, 40), (96, 60)):
        inputs.append(arena_map.line_of_sight(here, (me.x + dx * side, me.y + dy)))
    return side, inputs


class Tactics(NamedTuple):
    """In the order used by the population search in train_mobility.py."""

    boost_gain: float
    weapon_value: float
    armor_value: float
    defense_radius: float
    escort_lead: float
    pressure: float
    flank_value: float
    health_weight: float


class Mobility:
    def __init__(self, context, weights=None):
        self.map = context.map
        self.team = context.team
        if weights is None:
            with np.load(ROOT / "mobility.npz") as data:
                weights = dict(data)
        self.net = weights["w"], weights["b"], weights["out"], weights["bias"]
        self.params = Tactics(*map(float, weights["params"]))
        self.wall = weights["wall"]
        self.climbs = {}
        self.pending = {}
        self.cooldown = {}
        self.routes = {}
        self.attempts = {}

    def reset(self, i):
        self.climbs.pop(i, None)
        self.pending.pop(i, None)
        self.cooldown.pop(i, None)
        self.routes.pop(i, None)
        self.attempts.pop(i, None)

    def launch(self, me, goal, action, tick, carrying, enemies):
        i = me.id
        if i in self.pending:
            kind, side, start = self.pending.pop(i)
            if (tick == start + 1 and me.weapon == Weapon.GRENADE and me.vy < 0
                    and me.health > 3 and not me.reload_ticks and me.ammo[Weapon.GRENADE]):
                return boost_input(kind, side, 1)
            return action
        if (not me.grounded or me.reload_ticks or not me.ammo[Weapon.GRENADE]
                or me.weapon == Weapon.NINJA or me.health <= 3
                or me.health + me.armor < 6 + 2 * carrying
                or tick < self.cooldown.get(i, 0) or action.fire):
            return action
        here = me.x, me.y
        if self.map.distance(here, goal) < 10 or any(
            math.dist(here, (p.x, p.y)) < 190 for p in enemies
        ):
            return action
        side, inputs = terrain(self.map, me, goal)
        if inputs[0] < -0.25 or inputs[3] > 0.4:
            return action
        w, b, out, bias = self.net
        gains = np.tanh(np.asarray(inputs, np.float32) @ w + b) @ out + bias
        kind = int(gains.argmax())
        # Save unarmored health for the next fight. A short boost can buy
        # distance in a rollout and still leave us too weak to win the flag.
        if gains[kind] < self.params.boost_gain + 1.5 * (me.armor == 0) + 0.5 * carrying:
            return action
        if me.weapon != Weapon.GRENADE:
            # Direct weapon selection takes two inputs on the live server.
            return Input(direction=side, weapon=Weapon.GRENADE, aim_y=1)
        if SHOTS[kind][1]:
            self.pending[i] = kind, side, tick
        self.cooldown[i] = tick + 70
        return boost_input(kind, side, 0)

    def high_route(self, me, enemies, pickups, tick, attacking):
        """Approach the ctf5 takeoff ledge when the middle lane is defended."""
        i = me.id
        if not attacking:
            self.climbs.pop(i, None)
            self.attempts.pop(i, None)
            return None
        if self.map.name != "ctf5":
            return None
        side = 1 if self.team == 0 else -1
        origin = 0 if side == 1 else 269 * 32
        x, y = (me.x - origin) * side / 32, me.y / 32
        laser = origin + side * 106.5 * 32, 30.5 * 32
        equipped = (me.ammo[Weapon.GRENADE] >= 2 and me.health >= 6
                    and me.health + me.armor >= 9 and not me.ammo[Weapon.LASER])
        if i in self.climbs:
            start, launched = self.climbs[i]
            if launched:
                if tick - start < 135 and not me.ammo[Weapon.LASER]:
                    return laser
                del self.climbs[i]
                return None
            if tick - start > 155 or not equipped:
                del self.climbs[i]
                self.cooldown[i] = tick + 100
                return None
        else:
            if (self.climbs or not equipped or not 68 < x < 94 or not 49 < y < 76
                    or tick < self.cooldown.get(i, 0)):
                return None
            if not any(100 < (p.x - origin) * side / 32 < 160 and p.y > 51 * 32
                       for p in enemies):
                return None
            if not any(p.type == PickupType.LASER and (p.x, p.y) == laser for p in pickups):
                return None
            self.attempts.pop(i, None)
            self.climbs[i] = tick, False
        if (me.grounded and 89.1 < x < 92.9 and 56 < y < 57 and abs(me.vx) <= 2.1
                and me.weapon == Weapon.GRENADE and not me.reload_ticks):
            self.climbs[i] = tick, True
            self.cooldown[i] = tick + 190
            return laser
        return origin + side * 90.5 * 32, 56.5 * 32

    def climb_action(self, me, move, tick):
        start, launched = self.climbs[me.id]
        if not launched:
            if not move.fire:
                move.weapon = Weapon.GRENADE
            return move
        side = 1 if self.team == 0 else -1
        age = tick - start
        delay, angle = self.wall
        if me.health <= 3 or not me.ammo[Weapon.GRENADE]:
            return move
        if age < 2:
            return boost_input(0, side, age)
        if age <= delay:
            move.weapon, move.fire = Weapon.GRENADE, 0
        if (age == delay and me.weapon == Weapon.GRENADE and not me.reload_ticks
                and me.air_jump_used and me.vy < 0):
            move.fire, move.hook = 1, 0
            move.aim_x, move.aim_y = side * angle, 1
        return move

    def escape(self, me, enemies, carrying, tick):
        """On ctf5, drop outside a defended flag platform and swing beneath it."""
        if self.map.name != "ctf5":
            return None
        i = me.id
        if not carrying:
            self.routes.pop(i, None)
            return None
        # Both bases mirror about the centre of the playable tiles.
        sign = 1 if self.team == 1 else -1
        origin = 0 if sign == 1 else 269 * 32
        x, y = (me.x - origin) * sign / 32, me.y / 32
        if i not in self.routes:
            # A defender already on the platform can cut off the exit alone.
            pressure = sum(
                1 + (math.dist((me.x, me.y), (p.x, p.y)) < 540)
                for p in enemies if x < (p.x - origin) * sign / 32 < 64
                and abs(p.y - me.y) < 540
            )
            if x < 37 and y < 65 and pressure >= self.params.pressure:
                self.routes[i] = tick
            else:
                return None
        if (x >= 88 and y <= 74) or tick - self.routes[i] > 520:
            del self.routes[i]
            return None
        # Turning straight home from below the island leads to a lethal gap.
        dropping = x < 24 and y < 69 or x < 41 and y < 65
        gx, gy = (16.4, 71) if dropping else (100, 69)
        return (origin + sign * gx * 32, gy * 32), dropping

    def flank(self, me, enemies, goal, pickups, tick):
        """Look for an open lane via an off-path pickup when opponents block the route."""
        here = me.x, me.y
        i = me.id
        if i in self.attempts:
            point, expires = self.attempts[i]
            if expires > tick and self.map.distance(here, point) > 2:
                return point
            del self.attempts[i]
        if (tick + i * 7) % 25 or self.params.flank_value <= 0:
            return None
        direct = self.map.distance(here, goal)
        if direct < 30:
            return None
        ahead = self.map.waypoint(here, goal, 16)
        blockers = [(p.x, p.y) for p in enemies if math.dist((p.x, p.y), ahead) < 520]
        if not blockers:
            return None
        best, pivot = 0, None
        for p in pickups:
            point = p.x, p.y
            if not 300 < math.dist(here, point) < 1050:
                continue
            remaining = self.map.distance(point, goal)
            detour = self.map.distance(here, point) + remaining - direct
            if remaining >= direct - 3 or not 5 < detour < 36:
                continue
            via = self.map.waypoint(here, point, 16)
            clearance = min(math.dist(via, b) for b in blockers)
            score = (clearance - 480) / 32 * self.params.flank_value - detour
            if score > best:
                best, pivot = score, point
        if pivot:
            self.attempts[i] = pivot, tick + 115
        return pivot
