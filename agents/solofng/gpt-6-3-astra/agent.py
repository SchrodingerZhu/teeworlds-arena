"""Reactive solofng player. All geometry is derived from the match map."""

from heapq import heappop, heappush
from math import atan2, cos, dist, hypot, sin, sqrt
from random import Random

from arena.solofng import SPIKE_POINTS, Context, HookState, Input, State, Tile, Weapon


def sign(x, margin=0):
    return (x > margin) - (x < -margin)


def pos(p):
    return p.x, p.y


class Terrain:
    """Multi-source shortest paths to sacrifices and a vertical hazard scan."""

    def __init__(self, arena_map):
        self.tiles = arena_map.tiles.tolist()
        self.h = len(self.tiles)
        self.w = len(self.tiles[0])
        self.cost = [[1e6] * self.w for _ in self.tiles]
        self.spike = [[None] * self.w for _ in self.tiles]
        self.pit = [[1e6] * self.w for _ in self.tiles]
        self.floor = [[1e6] * self.w for _ in self.tiles]
        queue = []
        for y in reversed(range(self.h)):
            for x, tile in enumerate(self.tiles[y]):
                if tile in SPIKE_POINTS:
                    # Prefer a more valuable spike at comparable travel time.
                    cost = (3 - SPIKE_POINTS[tile]) * 1.5
                    self.cost[y][x] = cost
                    self.spike[y][x] = (32 * x + 16, 32 * y + 16)
                    heappush(queue, (cost, x, y))
                if tile == Tile.DEATH or tile in SPIKE_POINTS:
                    self.pit[y][x] = y * 32
                elif tile == Tile.EMPTY and y + 1 < self.h:
                    self.pit[y][x] = self.pit[y + 1][x]
                    self.floor[y][x] = self.floor[y + 1][x]
                elif tile in (Tile.SOLID, Tile.UNHOOKABLE):
                    self.floor[y][x] = y * 32

        while queue:
            cost, x, y = heappop(queue)
            if self.cost[y][x] < cost:
                continue
            for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, 1), (1, -1), (-1, -1)):
                u, v = x + dx, y + dy
                if not (0 <= u < self.w and 0 <= v < self.h) or self.tiles[v][u]:
                    continue
                if dx and dy and (self.tiles[y][u] or self.tiles[v][x]):
                    continue
                step = 1.41 if dx and dy else 1
                new = cost + step + (0.25 if dy > 0 else 0)
                if new < self.cost[v][u]:
                    self.cost[v][u] = new
                    self.spike[v][u] = self.spike[y][x]
                    heappush(queue, (new, u, v))

    def cell(self, p):
        return (min(self.w - 1, max(0, int(p.x) // 32)), min(self.h - 1, max(0, int(p.y) // 32)))

    def tile(self, x, y):
        if 0 <= x < self.w * 32 and 0 <= y < self.h * 32:
            return self.tiles[int(y) // 32][int(x) // 32]
        return Tile.UNHOOKABLE


class Agent:
    def __init__(self, context: Context):
        self.mine = context.player
        self.map = context.map
        self.terrain = Terrain(self.map)
        self.rng = Random(context.seed)
        self.target = -1
        self.jumped = False
        self.origin = (0, 0)
        self.since = self.escape = 0
        self.route = None
        self.exit_side = 0
        self.detours = {}
        self.lift = None
        self.pass_side = 1

    def act(self, state: State) -> Input:
        self.tick = state.tick
        players = state.players
        me = players[self.mine]
        if not me.alive or me.frozen_ticks:
            self.jumped = False
            self.lift = None
            self.exit_side = self.escape = 0
            self.since = state.tick
            return Input()
        foes = [p for p in players if p.id != self.mine and p.alive]
        here = pos(me)
        nearby = sorted(((dist(here, pos(p)), p) for p in foes), key=lambda pair: pair[0])
        out = Input(weapon=Weapon.LASER, aim_x=me.aim_x, aim_y=me.aim_y)

        target = self.select(me, nearby)
        if self.lift is not None:
            pid, start, _, _ = self.lift
            victim = players[pid]
            if (
                victim.alive
                and victim.frozen_ticks > 10
                and state.tick - start < 46
                and dist(here, pos(victim)) < 385
            ):
                target = victim
            else:
                self.lift = None
        if target:
            self.target = target.id
            if target.frozen_ticks:
                self.convert(me, target, out)
            else:
                self.travel(me, pos(target), out)
            self.unstick(me, state.tick, out)

        if not self.lift:
            self.claim(me, nearby, out)
            self.disengage(me, nearby, out)
        if not me.reload_ticks[Weapon.LASER]:
            shot = self.shot(me, nearby)
            if shot:
                out.weapon = Weapon.LASER
                out.fire = me.weapon == Weapon.LASER
                out.aim_x, out.aim_y = shot
                if me.hook_state == HookState.IDLE:
                    out.hook = 0

        self.rescue(me, out)
        out.jump = out.jump and not self.jumped
        self.jumped = out.jump
        return out

    def shot(self, me, nearby):
        # The beam can hit the near edge of a tee beyond its 800 unit length.
        # Aim at visible parts of the hit circle around cover and other tees.
        here = pos(me)
        blockers = []
        options = []
        for d, p in nearby:
            if d >= 827.9:
                break
            dx, dy = p.x - me.x, p.y - me.y
            if not p.frozen_ticks and d:
                danger = p.reload_ticks[Weapon.LASER] * 24
                options.append((d + danger, dx, dy, d, len(blockers)))
            blockers.append((dx, dy))
        for _, dx, dy, d, count in sorted(options):
            ux, uy = dx / d, dy / d
            for offset in (0, 26.8, -26.8, 17, -17, 9, -9):
                # Stop the visibility test at the first intersection.
                reach = d - sqrt(27.95**2 - offset**2)
                if reach > 800:
                    continue
                ax, ay = reach * ux - offset * uy, reach * uy + offset * ux
                if reach < 1:
                    ax, ay = dx, dy
                length = hypot(ax, ay)
                if length > 800.1 or not self.map.line_of_sight(here, (me.x + ax, me.y + ay)):
                    continue
                if any(
                    abs(x * ay - y * ax) < 28 * length and x * ax + y * ay > 0 for x, y in blockers[:count]
                ):
                    continue
                return ax, ay
        # With the direct ray blocked, consider one reflection. Limit
        # the search to two close threats every third tick.
        if options and self.tick % 3 == 0:
            for _, _, _, d, count in sorted(options)[:2]:
                if d < 720:
                    p = nearby[count][1]
                    shot = self.bank(me, p, nearby)
                    if shot:
                        return shot
        return None

    def bank(self, me, p, nearby):
        a, b = pos(me)
        # A reflected ray reaches the moving target seven ticks later.
        x = p.x + 7 * p.vx
        y = p.y if p.grounded else p.y + 7 * p.vy + 14
        if self.terrain.tile(x, y):
            return None
        for vertical in (False, True):
            u, v = (a, x) if vertical else (b, y)
            for side in (-1, 1):
                near = max(u, v) if side > 0 else min(u, v)
                for i in range(10):
                    plane = (int(near) // 32 + (side > 0) + i * side) * 32
                    normal = 2 * plane - u - v
                    if normal == 0:  # both centres lie on the tile boundary
                        continue
                    if abs(normal) > 800:
                        break
                    dx, dy = (normal, y - b) if vertical else (x - a, normal)
                    f = (plane - u) / normal
                    hit_x, hit_y = a + f * dx, b + f * dy
                    nx, ny = (side, 0) if vertical else (0, side)
                    if self.terrain.tile(hit_x + nx * 2, hit_y + ny * 2) not in (Tile.SOLID, Tile.UNHOOKABLE):
                        continue
                    pivot = hit_x - nx * 2, hit_y - ny * 2
                    if (
                        hypot(dx, dy) > 805
                        or not self.map.line_of_sight((a, b), pivot)
                        or not self.map.line_of_sight(pivot, (x, y))
                    ):
                        continue
                    if self.blocked(nearby, a, b, *pivot, -1) or self.blocked(nearby, *pivot, x, y, p.id):
                        continue
                    return dx, dy
        return None

    @staticmethod
    def blocked(nearby, a, b, x, y, ignore):
        dx, dy = x - a, y - b
        length = hypot(dx, dy)
        for d, q in nearby:
            if d > 850:
                break
            if q.id == ignore:
                continue
            u, v = q.x - a, q.y - b
            if 0 < u * dx + v * dy < length * length and abs(u * dy - v * dx) < 28 * length:
                return True
        return False

    def claim(self, me, nearby, out):
        # Briefly catch a falling or airborne victim before it lands.
        # Release immediately once the last touch changes hands.
        for d, p in nearby:
            if d > 372:
                break
            if not p.frozen_ticks or p.last_touched_by == self.mine:
                continue
            x, y = self.terrain.cell(p)
            spike = self.terrain.spike[y][x]
            if not spike or dist(pos(p), spike) > 220:
                continue
            dx, dy = spike[0] - p.x, spike[1] - p.y
            if dx * p.vx + dy * p.vy < 2 * hypot(dx, dy) and abs(dx) + abs(dy) > 85:
                continue
            if self.map.line_of_sight(pos(me), pos(p)):
                out.hook = me.hook_state in (HookState.IDLE, HookState.FLYING)
                out.aim_x, out.aim_y = p.x - me.x, p.y - me.y
                out.weapon = Weapon.LASER
                out.fire = 0
                return

    def select(self, me, nearby):
        best = float("inf")
        target = None
        here = pos(me)
        for d, p in nearby:
            if d > best + 250:
                break
            cost = d - (130 if p.id == self.target else 0)
            if p.frozen_ticks:
                x, y = self.terrain.cell(p)
                difficulty = self.terrain.cost[y][x]
                prize = self.terrain.spike[y][x]
                easy = prize and abs(prize[0] - p.x) < 160 and 180 < p.y - prize[1] < 470
                cost += 480 if easy else min(4250, 900 + 145 * difficulty)
                if p.frozen_ticks < 120:
                    cost = d + (p.frozen_ticks * 4 if p.id > self.mine else 2000)
                if me.hooked_player == p.id:
                    cost -= 150
            if cost >= best:
                continue
            if len(nearby) > 1 and not self.map.line_of_sight(here, pos(p)):
                expires, extra = self.detours.get(p.id, (-1, 0))
                if expires < self.tick:
                    extra = max(0, self.map.distance(here, pos(p)) * 32 - d)
                    self.detours[p.id] = self.tick + 18, extra
                cost += extra * 0.85
            if cost < best:
                target, best = p, cost
        return target

    def disengage(self, me, nearby, out):
        # A simultaneous exchange is resolved in player order. Avoid sitting
        # beside a tee that can shoot first when the freeze expires.
        for distance, p in nearby:
            if distance > 1000:
                break
            wait = p.frozen_ticks
            reload = me.reload_ticks[Weapon.LASER]
            if wait:
                if wait > 142 or (self.mine < p.id and wait > reload):
                    continue
            elif reload <= p.reload_ticks[Weapon.LASER] or distance < 470:
                continue
            if not self.map.line_of_sight(pos(me), pos(p)):
                if wait and wait < 35 and self.target == p.id:
                    out.direction = out.jump = out.hook = 0
                continue
            away = sign(me.x - p.x) or 1
            if wait and distance > 855:
                out.direction = -sign(me.vx, 3)
                out.jump = out.hook = 0
                break
            out.direction = away
            out.weapon = Weapon.LASER
            out.fire = 0
            if me.grounded and self.terrain.tile(me.x + away * 91, me.y) != Tile.EMPTY:
                out.jump = 1
            if me.hook_state == HookState.IDLE:
                out.hook = 0
                self.anchor(me, away * 200, -40, out)
            else:
                out.hook = (me.hook_x - me.x) * away > 70
            break

    def convert(self, me, p, out):
        here, there = pos(me), pos(p)
        x, y = self.terrain.cell(p)
        spike = self.terrain.spike[y][x]
        d = dist(here, there)
        if self.lift is not None:
            self.throw(me, p, out)
            return
        if not spike or p.frozen_ticks < 44 or self.terrain.pit[y][x] - p.y < 450:
            if d > 640 or not self.map.line_of_sight(here, there):
                self.travel(me, there, out)
            return

        if self.map.line_of_sight(there, spike):
            gx, gy = spike
            if abs(gx - p.x) < 160 and 150 < p.y - gy < 480 and d < 300:
                # Pull towards the interior of the spike strip, away from its lip.
                for _ in range(2):
                    left = self.terrain.tile(gx - 32, gy) in SPIKE_POINTS
                    right = self.terrain.tile(gx + 32, gy) in SPIKE_POINTS
                    if left == right:
                        break
                    gx += 32 if right else -32
                if p.grounded and abs(p.y - me.y) < 165:
                    self.lineup(me, p, gx, gy, out)
                    return
                elif p.vy < -6 and p.y - gy < p.vy**2 + 65:
                    return
        else:
            gx, gy = self.map.waypoint(there, spike, 5)
        scale = hypot(gx - p.x, gy - p.y) or 1
        ux, uy = (gx - p.x) / scale, (gy - p.y) / scale
        dx, dy = p.x - me.x, p.y - me.y
        alignment = (ux * dx + uy * dy) / (d or 1)
        visible = d < 390 and self.map.line_of_sight(here, there)
        # When ahead, run along the route while towing the victim.
        tow = alignment < -0.32 and visible and d > 58 and abs(ux) > 0.35
        if tow:
            self.travel(me, (gx, gy), out)
            out.hook = me.hooked_player == p.id or me.hook_state in (HookState.IDLE, HookState.FLYING)
            out.aim_x, out.aim_y = dx, dy
        else:
            behind = p.x - 46 * ux, p.y - 46 * uy
            self.travel(me, behind if d < 300 else there, out)
            if d < 135 and visible and abs(ux) > 0.3 and abs(dy) < 60:
                out.direction = sign(dx - ux * 40, 4)
                out.hook = out.jump = 0
            if d < 98 and me.grounded and alignment < 0.05:
                out.jump = 1
            if d < 110 and alignment > 0.1 and not me.reload_ticks[Weapon.HAMMER]:
                out.weapon = Weapon.HAMMER
                if d < 62.8 and visible and me.weapon == Weapon.HAMMER:
                    out.hook = 0
                    out.fire = 1
                    out.aim_x, out.aim_y = dx, dy
                    out.direction = sign(ux, 0.1)

    def lineup(self, me, p, gx, gy, out):
        # Jump from the spike side. The offset lets the rising tee pass us.
        delta = gx - p.x
        side = sign(delta) if abs(delta) > 18 else sign(me.x - p.x) or 1
        start = p.x + side * max(46, abs(delta) * 0.7)
        if abs(me.x - start) < 24 and me.grounded and abs(me.vx) < 6:
            self.lift = p.id, self.tick, gx, gy
            self.throw(me, p, out)
        elif abs(p.x - me.x) < 64 and me.grounded and side * (me.x - p.x) < 0:
            out.jump = 1
            out.direction = side
        else:
            out.direction = sign(start - me.x - me.vx * 3, 4)

    def throw(self, me, p, out):
        _, start, gx, gy = self.lift
        age = self.tick - start
        dx, dy = p.x - me.x, p.y - me.y
        # Double jump, then release as the victim passes us. A taut hook
        # would brake it on the last part of the ascent.
        out.jump = age == 0 or (age >= 17 and not me.air_jump_used and me.vy > -5)
        if 15 <= age < 37 and dy > 42 and p.y - gy > 50:
            out.hook = me.hooked_player == p.id or me.hook_state in (HookState.IDLE, HookState.FLYING)
            out.aim_x, out.aim_y = dx, dy
        error = gx - p.x - p.vx * 12
        offset = max(-95, min(95, error * 1.15))
        out.direction = sign(dx + offset - me.vx * 4, 5)
        if age == 28:
            self.pass_side = sign(-dx) or sign(error) or 1
        if age >= 28:
            out.direction = self.pass_side
        if age > 15 and dy < 34:
            out.direction = sign(-dx)
            if p.vy < -6:
                self.lift = None

    def travel(self, me, goal, out):
        here = pos(me)
        # Retain a distant moving goal for a few frames so the arena can
        # reuse its path field. Near the objective every tile matters.
        if dist(here, goal) > 350:
            if not self.route or self.tick >= self.route[0] or dist(goal, self.route[1]) > 175:
                self.route = self.tick + 14, goal
            goal = self.route[1]
        near = self.map.waypoint(here, goal, 2)
        far = self.map.waypoint(here, goal, 7)
        dx, dy = near[0] - me.x, near[1] - me.y
        fx, fy = far[0] - me.x, far[1] - me.y
        if dist(here, goal) < 90 and self.map.line_of_sight(here, goal):
            dx, dy = goal[0] - me.x, goal[1] - me.y
        out.direction = sign(dx, 1 if dy > 15 else 5)
        climb = fy < -50 or dy < -22
        stuck = me.grounded and dx and abs(me.vx) < 1 and dy < 6
        if stuck or (climb and (me.grounded or (not me.air_jump_used and me.vy > -2))):
            out.jump = 1
        out.aim_x, out.aim_y = fx, fy
        if me.hook_state == HookState.FLYING:
            out.hook = 1
        elif me.hook_state == HookState.ATTACHED:
            hx, hy = me.hook_x - me.x, me.hook_y - me.y
            out.hook = (
                me.hooked_player < 0
                and hx * fx + hy * fy > 0
                and hypot(hx, hy) > 56
                and (hy < -30 or abs(hx) > 90)
            )
        elif me.hook_state == HookState.IDLE and (climb or abs(fx) > 140):
            self.anchor(me, fx, fy, out)

    def anchor(self, me, dx, dy, out):
        angle = atan2(dy, dx)
        for offset in (0, 0.22, -0.22, 0.45, -0.45, 0.75, -0.75, 1, -1):
            ux, uy = cos(angle + offset), sin(angle + offset)
            if uy > 0.12:
                continue
            for reach in range(40, 378, 16):
                tile = self.terrain.tile(me.x + reach * ux, me.y + reach * uy)
                if tile == Tile.SOLID and reach >= 88:
                    out.aim_x, out.aim_y = ux, uy
                    out.hook = 1
                    return
                if tile in (Tile.SOLID, Tile.UNHOOKABLE):
                    break

    def unstick(self, me, tick, out):
        if dist(self.origin, pos(me)) > 80:
            self.origin = pos(me)
            self.escape = 0
            self.since = tick
        elif tick - self.since > 45:
            self.since = tick
            self.escape = self.rng.choice((-1, 1))
        if self.escape:
            if tick - self.since >= 12:
                self.escape = 0
            else:
                out.direction = self.escape
                out.jump = me.grounded
                out.hook = 0

    def rescue(self, me, out):
        t = self.terrain
        x, y = t.cell(me)
        speed = me.vx
        if self.exit_side and not me.grounded and me.air_jump_used:
            # Commit until landing so a new target cannot reverse a rescue.
            out.direction = self.exit_side
            if me.hook_state == HookState.FLYING:
                out.hook = 1
            if me.hook_state == HookState.ATTACHED and me.hook_y < me.y - 70:
                out.hook = (me.hook_x - me.x) * self.exit_side >= 0
        # Check upward momentum against ceiling spikes.
        if me.vy < -3:
            for dt in (2, 5, 9):
                tile = t.tile(me.x + speed * dt, me.y + me.vy * dt + 0.25 * dt * dt - 10)
                if tile in SPIKE_POINTS or tile == Tile.DEATH:
                    out.hook = out.jump = 0
                    out.direction = sign(speed) or out.direction
                    return
            return
        pit = t.pit[y]
        floor = t.floor[y]
        look = min(t.w - 1, max(0, int(me.x + speed * 6) // 32))
        # A narrow shaft can have spike walls and a clear centre column.
        shaft = floor[x] - me.y > 360 and min(pit[max(0, x - 3) : x + 4]) - me.y < 310
        if not shaft and min(pit[x], pit[look]) - me.y > max(315, me.vy * 22 + 180):
            if me.grounded or not me.air_jump_used or floor[x] - me.y < 80:
                self.exit_side = 0
            return
        side = self.exit_side or out.direction or sign(speed) or 1
        for gap in range(1, min(24, t.w)):
            for move in (side, -side):
                nx = x + move * gap
                if 0 <= nx < t.w and not t.tiles[y][nx] and floor[nx] < me.y + 530:
                    side = move
                    break
            else:
                continue
            break
        self.exit_side = side
        out.direction = side
        out.jump = not me.air_jump_used
        if me.hook_state == HookState.IDLE and not out.fire:
            self.anchor(me, side * 100, -220, out)
        elif me.hook_state == HookState.ATTACHED:
            out.hook = me.hook_y < me.y - 80
