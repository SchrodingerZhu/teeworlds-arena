"""Fast Teeworlds map geometry, exact DDA raycasting, unhookable & cliff-edge route discovery."""

from __future__ import annotations

import math
from collections import deque

import numpy as np

from arena import PickupType, Tile

TILE = 32.0
INV_TILE = 1.0 / 32.0

TILE_EMPTY = int(Tile.EMPTY)
TILE_SOLID = int(Tile.SOLID)
TILE_DEATH = int(Tile.DEATH)
TILE_UNHOOKABLE = int(Tile.UNHOOKABLE)

# Upper-hemisphere probes to check if a SOLID hook anchor is reachable from airspace
_HOOK_CHECK_DIRS = (
    (0.0, -1.0),
    (0.5, -0.866),
    (-0.5, -0.866),
    (0.866, -0.5),
    (-0.866, -0.5),
    (0.98, -0.20),
    (-0.98, -0.20),
)


def point_to_segment_dist_sq(
    x0: float, y0: float, x1: float, y1: float, px: float, py: float
) -> tuple[float, float]:
    """Returns (dist_sq, param_t in [0, 1]) from point (px, py) to segment (x0,y0)-(x1,y1)."""
    vx = x1 - x0
    vy = y1 - y0
    l2 = vx * vx + vy * vy
    if l2 <= 1e-9:
        dx = px - x0
        dy = py - y0
        return dx * dx + dy * dy, 0.0
    t = ((px - x0) * vx + (py - y0) * vy) / l2
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    cx = x0 + t * vx
    cy = y0 + t * vy
    dx = px - cx
    dy = py - cy
    return dx * dx + dy * dy, t


class MapGeometry:
    """Precomputed map geometry, ultra-fast scalar queries, and multi-route / edge-swing discovery."""

    def __init__(self, arena_map):
        self.map = arena_map
        self.width: int = int(arena_map.width)
        self.height: int = int(arena_map.height)
        self.tiles: np.ndarray = arena_map.tiles
        self.tiles_bytes: bytes = self.tiles.tobytes()

        w, h = self.width, self.height
        t_arr = self.tiles

        self.has_death: bool = bool(np.any(t_arr == TILE_DEATH))
        self.has_unhookable: bool = bool(np.any(t_arr == TILE_UNHOOKABLE))

        pit_below = bytearray(w * h)
        floor_y = np.full((h, w), h * TILE, dtype=np.float32)
        ceil_dist = bytearray(w * h)

        for c in range(w):
            col = t_arr[:, c]
            cur_pit = 1
            cur_fy = h * TILE
            for r in range(h - 1, -1, -1):
                v = int(col[r])
                if v == TILE_EMPTY:
                    pit_below[r * w + c] = cur_pit
                    floor_y[r, c] = cur_fy
                elif v == TILE_DEATH:
                    cur_pit = 1
                    cur_fy = r * TILE
                    pit_below[r * w + c] = 1
                    floor_y[r, c] = cur_fy
                else:
                    cur_pit = 0
                    cur_fy = r * TILE
                    pit_below[r * w + c] = 0
                    floor_y[r, c] = cur_fy

            cur_ceil = 0
            for r in range(h):
                v = int(col[r])
                if v == TILE_EMPTY:
                    ceil_dist[r * w + c] = cur_ceil if cur_ceil < 15 else 15
                    cur_ceil += 1
                else:
                    ceil_dist[r * w + c] = 0
                    cur_ceil = 0

        self.pit_below: bytes = bytes(pit_below)
        self.floor_y_flat: list[float] = floor_y.reshape(-1).tolist()
        self.ceil_dist: bytes = bytes(ceil_dist)

        # Precompute proximity to UNHOOKABLE tiles (within 3 tiles) for rocket-climb decisions
        unhook_near = bytearray(w * h)
        if self.has_unhookable:
            u_mask = (t_arr == TILE_UNHOOKABLE)
            # Fast numpy 7x7 dilation via shifts
            dil = np.zeros_like(u_mask)
            for dr in range(-3, 4):
                r0_s = max(0, dr)
                r1_s = h + min(0, dr)
                r0_d = max(0, -dr)
                r1_d = h + min(0, -dr)
                for dc in range(-3, 4):
                    c0_s = max(0, dc)
                    c1_s = w + min(0, dc)
                    c0_d = max(0, -dc)
                    c1_d = w + min(0, -dc)
                    dil[r0_d:r1_d, c0_d:c1_d] |= u_mask[r0_s:r1_s, c0_s:c1_s]
            unhook_near = bytearray(dil.astype(np.uint8).tobytes())
        self.unhook_near: bytes = bytes(unhook_near)

        # BFS tile distance to nearest DEATH tile (cap 15)
        death_dist = bytearray([15] * (w * h))
        if self.has_death:
            q: deque[int] = deque()
            ys, xs = np.where(t_arr == TILE_DEATH)
            for r, c in zip(ys.tolist(), xs.tolist()):
                idx = r * w + c
                death_dist[idx] = 0
                q.append(idx)
            tb = self.tiles_bytes
            while q:
                idx = q.popleft()
                d = death_dist[idx]
                if d >= 14:
                    continue
                nd = d + 1
                r, c = divmod(idx, w)
                if c > 0:
                    ni = idx - 1
                    if death_dist[ni] > nd and tb[ni] == TILE_EMPTY:
                        death_dist[ni] = nd
                        q.append(ni)
                if c + 1 < w:
                    ni = idx + 1
                    if death_dist[ni] > nd and tb[ni] == TILE_EMPTY:
                        death_dist[ni] = nd
                        q.append(ni)
                if r > 0:
                    ni = idx - w
                    if death_dist[ni] > nd and tb[ni] == TILE_EMPTY:
                        death_dist[ni] = nd
                        q.append(ni)
                if r + 1 < h:
                    ni = idx + w
                    if death_dist[ni] > nd and tb[ni] == TILE_EMPTY:
                        death_dist[ni] = nd
                        q.append(ni)
        self.death_dist: bytes = bytes(death_dist)

        self._dist_cache: dict[tuple[int, int, int, int], float] = {}
        self._wp_cache: dict[tuple[int, int, int, int, int], tuple[float, float]] = {}

        # Dynamic map landmarks populated once on tick 0
        self.initialized_landmarks: bool = False
        self.flag_dist: float = 100.0
        self.own_stand: tuple[float, float] = (0.0, 0.0)
        self.enemy_stand: tuple[float, float] = (0.0, 0.0)
        self.stand_dir_x: float = 1.0
        self.pickup_home_dist: list[float] = []
        self.pickup_enemy_dist: list[float] = []
        self.defender_perch: tuple[float, float] = (0.0, 0.0)
        self.mid_sweeper_spot: tuple[float, float] = (0.0, 0.0)
        self.stalemate_spots: list[tuple[float, float]] = []
        self.flank_waypoints: list[tuple[float, float]] = []
        self.high_flank: tuple[float, float] | None = None
        self.low_flank: tuple[float, float] | None = None
        # Cliff-edge / under-island hook-swing escape waypoints (e.g., ctf5 lower edges!)
        self.edge_escape_waypoints: list[tuple[float, float]] = []

    def solid_hook_reachable(self, x: float, y: float, max_dist: float = 340.0) -> bool:
        """True if at least one SOLID hookable surface is reachable in the upper hemisphere."""
        for dx, dy in _HOOK_CHECK_DIRS:
            dist, _, _, tile, _, _ = self.raycast(x, y, dx, dy, max_dist)
            if tile == TILE_SOLID and dist >= 44.0:
                return True
        return False

    def init_landmarks(self, state, team: int) -> None:
        """Analyze flag stands, pickups, perches, high/low flanks, and cliff-edge hook routes."""
        if self.initialized_landmarks:
            return
        self.initialized_landmarks = True
        own_f = state.flags[team]
        en_f = state.flags[1 - team]
        self.own_stand = (float(own_f.stand_x), float(own_f.stand_y))
        self.enemy_stand = (float(en_f.stand_x), float(en_f.stand_y))
        self.flag_dist = max(10.0, self.map.distance(self.own_stand, self.enemy_stand))
        self.stand_dir_x = 1.0 if self.enemy_stand[0] >= self.own_stand[0] else -1.0

        pickups = state.pickups
        self.pickup_home_dist = [
            self.map.distance((p.x, p.y), self.own_stand) for p in pickups
        ]
        self.pickup_enemy_dist = [
            self.map.distance((p.x, p.y), self.enemy_stand) for p in pickups
        ]

        # 1. Defender perch overlooking own flag stand
        best_perch = self.own_stand
        best_score = -1e9
        for steps in (3, 5, 8, 11):
            wx, wy = self.map.waypoint(self.own_stand, self.enemy_stand, steps)
            if self.is_pit_below(wx, wy):
                continue
            los_stand = self.map.line_of_sight((wx, wy), self.own_stand)
            score = (40.0 if los_stand else -20.0) - abs(steps - 6) * 2.5
            score += max(-15.0, min(20.0, (self.own_stand[1] - wy) * 0.12))
            for p in pickups:
                if p.type in (
                    PickupType.GRENADE,
                    PickupType.LASER,
                    PickupType.SHOTGUN,
                    PickupType.ARMOR,
                ):
                    pd = math.hypot(p.x - wx, p.y - wy)
                    if pd < 220.0:
                        score += 10.0 * (1.0 - pd / 220.0)
            if score > best_score:
                best_score = score
                best_perch = (wx, wy)
        self.defender_perch = best_perch

        # 2. Forward midfield sweeper spot
        mid_steps = max(10, int(self.flag_dist * 0.44))
        self.mid_sweeper_spot = self.map.waypoint(self.own_stand, self.enemy_stand, mid_steps)
        best_mid_pk = None
        best_mid_s = -1e9
        for idx, p in enumerate(pickups):
            if p.type in (PickupType.LASER, PickupType.GRENADE, PickupType.NINJA, PickupType.SHOTGUN):
                hd = self.pickup_home_dist[idx]
                ed = self.pickup_enemy_dist[idx]
                if 0.25 * self.flag_dist <= hd <= 0.56 * self.flag_dist and hd + ed <= 1.25 * self.flag_dist:
                    if not self.is_pit_below(p.x, p.y):
                        bonus = 24.0 if p.type == PickupType.LASER else 16.0 if p.type == PickupType.GRENADE else 12.0
                        s = bonus - abs(hd - 0.45 * self.flag_dist) * 0.6
                        if s > best_mid_s:
                            best_mid_s = s
                            best_mid_pk = (float(p.x), float(p.y))
        if best_mid_pk is not None:
            self.mid_sweeper_spot = best_mid_pk

        # 3. Safe stalemate holding spots near home
        spots: list[tuple[float, tuple[float, float]]] = []
        for idx, p in enumerate(pickups):
            if p.type in (PickupType.HEALTH, PickupType.ARMOR):
                hd = self.pickup_home_dist[idx]
                if 3.0 <= hd <= 24.0 and not self.is_pit_below(p.x, p.y):
                    safety = self.pickup_enemy_dist[idx] - hd * 1.4
                    spots.append((safety, (float(p.x), float(p.y))))
        spots.sort(key=lambda item: item[0], reverse=True)
        chosen: list[tuple[float, float]] = []
        for _, pt in spots:
            if all(math.hypot(pt[0] - c[0], pt[1] - c[1]) > 96.0 for c in chosen):
                chosen.append(pt)
                if len(chosen) >= 5:
                    break
        if not chosen:
            chosen = [self.own_stand]
        self.stalemate_spots = chosen

        # 4. Multi-Lane Flank & Cliff-Edge Hook-Swing Route Discovery!
        main_pts: list[tuple[float, float]] = []
        num_samples = min(28, max(6, int(self.flag_dist // 8)))
        for k in range(1, num_samples):
            main_pts.append(self.map.waypoint(self.own_stand, self.enemy_stand, k * 8))

        def main_y_near_x(qx: float) -> float:
            if not main_pts:
                return 0.5 * (self.own_stand[1] + self.enemy_stand[1])
            best_p = min(main_pts, key=lambda pt: abs(pt[0] - qx))
            return best_p[1]

        x_lo = min(self.own_stand[0], self.enemy_stand[0])
        x_hi = max(self.own_stand[0], self.enemy_stand[0])
        x_span = max(x_hi - x_lo, 64.0)

        cand_points: list[tuple[float, float, float]] = []
        for p in pickups:
            if x_lo + 0.12 * x_span <= p.x <= x_hi - 0.12 * x_span:
                bonus = (
                    22.0
                    if p.type in (PickupType.GRENADE, PickupType.LASER, PickupType.NINJA)
                    else 14.0
                    if p.type == PickupType.SHOTGUN
                    else 6.0
                )
                cand_points.append((float(p.x), float(p.y), bonus))

        for frac in (0.28, 0.42, 0.56, 0.72):
            gx = x_lo + frac * x_span
            col = max(1, min(self.width - 2, int(gx * INV_TILE)))
            for row in range(2, self.height - 2, 3):
                if self.tiles_bytes[row * self.width + col] == TILE_EMPTY:
                    cand_points.append(((col + 0.5) * TILE, (row + 0.5) * TILE, 0.0))

        best_high = None
        best_high_s = -1e9
        best_low = None
        best_low_s = -1e9
        edge_cands: list[tuple[float, tuple[float, float]]] = []

        max_route_len = self.flag_dist * 1.52
        for px, py, pbonus in cand_points:
            pit = self.is_pit_below(px, py)
            my_ref = main_y_near_x(px)
            v_sep = my_ref - py  # > 0 means ABOVE main path

            # Detect safe cliff-edge / under-island hook-swing waypoints (e.g. ctf5 underside!)
            if pit and self.has_death:
                d_clear = self.floor_y_at(px, py) - py
                if (
                    d_clear >= 280.0
                    and py > my_ref + 96.0
                    and self.solid_hook_reachable(px, py, 300.0)
                ):
                    hd = self.map.distance(self.own_stand, (px, py))
                    ed = self.map.distance((px, py), self.enemy_stand)
                    total = hd + ed
                    if total <= self.flag_dist * 1.65 and hd >= 14.0 and ed >= 14.0:
                        # Prefer under-cliff spots with solid hookable rock closely overhead!
                        c_clear = self.ceil_clearance_tiles(px, py)
                        c_bonus = 24.0 if (1 <= c_clear <= 8) else 0.0
                        es = pbonus + c_bonus + min((py - my_ref) / 32.0, 20.0) * 1.5 - ((total - self.flag_dist) / self.flag_dist) * 55.0
                        edge_cands.append((es, (px, py)))
                continue

            if abs(v_sep) < 150.0:
                continue
            hd = self.map.distance(self.own_stand, (px, py))
            ed = self.map.distance((px, py), self.enemy_stand)
            total = hd + ed
            if total > max_route_len or hd < 12.0 or ed < 12.0:
                continue
            detour_ratio = (total - self.flag_dist) / self.flag_dist
            score = pbonus + min(abs(v_sep) / 32.0, 18.0) * 2.2 - detour_ratio * 75.0
            if v_sep > 0:
                score += 12.0
                if score > best_high_s:
                    best_high_s = score
                    best_high = (px, py)
            else:
                if score > best_low_s:
                    best_low_s = score
                    best_low = (px, py)

        self.high_flank = best_high if (best_high is not None and best_high_s > 0.0) else None
        self.low_flank = best_low if (best_low is not None and best_low_s > 0.0) else None

        flanks: list[tuple[float, float]] = []
        if self.high_flank is not None:
            flanks.append(self.high_flank)
        if self.low_flank is not None:
            flanks.append(self.low_flank)
        self.flank_waypoints = flanks

        # Select up to 3 spatially diverse cliff-edge hook-swing waypoints across the map!
        edge_cands.sort(key=lambda item: item[0], reverse=True)
        chosen_edges: list[tuple[float, float]] = []
        for _, ept in edge_cands:
            if all(abs(ept[0] - c[0]) > x_span * 0.18 for c in chosen_edges):
                chosen_edges.append(ept)
                if len(chosen_edges) >= 3:
                    break
        # Fallback for maps without death pits: use low_flank as an alternate under-route escape
        if not chosen_edges and self.low_flank is not None:
            chosen_edges.append(self.low_flank)
        self.edge_escape_waypoints = chosen_edges

    def tile_at_cell(self, c: int, r: int) -> int:
        if r >= self.height:
            return TILE_DEATH
        if c < 0 or c >= self.width or r < 0:
            return TILE_UNHOOKABLE
        return self.tiles_bytes[r * self.width + c]

    def tile_at(self, x: float, y: float) -> int:
        c = int(math.floor(x * INV_TILE))
        r = int(math.floor(y * INV_TILE))
        if r >= self.height:
            return TILE_DEATH
        if c < 0 or c >= self.width or r < 0:
            return TILE_UNHOOKABLE
        return self.tiles_bytes[r * self.width + c]

    def is_solid(self, x: float, y: float) -> bool:
        t = self.tile_at(x, y)
        return t == TILE_SOLID or t == TILE_UNHOOKABLE

    def is_unhookable_near(self, x: float, y: float) -> bool:
        if not self.has_unhookable:
            return False
        c = int(math.floor(x * INV_TILE))
        r = int(math.floor(y * INV_TILE))
        if c < 0 or c >= self.width or r < 0 or r >= self.height:
            return False
        return self.unhook_near[r * self.width + c] != 0

    def is_pit_below(self, x: float, y: float) -> bool:
        if not self.has_death:
            return False
        c = int(math.floor(x * INV_TILE))
        r = int(math.floor(y * INV_TILE))
        if r >= self.height:
            return True
        if c < 0 or c >= self.width or r < 0:
            return False
        return self.pit_below[r * self.width + c] != 0

    def death_distance(self, x: float, y: float) -> int:
        if not self.has_death:
            return 15
        c = int(math.floor(x * INV_TILE))
        r = int(math.floor(y * INV_TILE))
        if r >= self.height:
            return 0
        if c < 0 or c >= self.width or r < 0:
            return 15
        return self.death_dist[r * self.width + c]

    def floor_y_at(self, x: float, y: float) -> float:
        c = int(math.floor(x * INV_TILE))
        r = int(math.floor(y * INV_TILE))
        if c < 0:
            c = 0
        elif c >= self.width:
            c = self.width - 1
        if r < 0:
            r = 0
        elif r >= self.height:
            return self.height * TILE
        return self.floor_y_flat[r * self.width + c]

    def ceil_clearance_tiles(self, x: float, y: float) -> int:
        c = int(math.floor(x * INV_TILE))
        r = int(math.floor(y * INV_TILE))
        if c < 0 or c >= self.width or r < 0 or r >= self.height:
            return 0
        return self.ceil_dist[r * self.width + c]

    def distance(self, a: tuple[float, float], b: tuple[float, float]) -> float:
        ac = int(a[0] * INV_TILE)
        ar = int(a[1] * INV_TILE)
        bc = int(b[0] * INV_TILE)
        br = int(b[1] * INV_TILE)
        key = (ac, ar, bc, br)
        val = self._dist_cache.get(key)
        if val is not None:
            return val
        val = self.map.distance(a, b)
        if len(self._dist_cache) > 65536:
            self._dist_cache.clear()
        self._dist_cache[key] = val
        return val

    def waypoint(
        self, a: tuple[float, float], b: tuple[float, float], steps: int
    ) -> tuple[float, float]:
        ac = int(a[0] * INV_TILE)
        ar = int(a[1] * INV_TILE)
        bc = int(b[0] * INV_TILE)
        br = int(b[1] * INV_TILE)
        if ac == bc and ar == br:
            return b
        key = (ac, ar, bc, br, steps)
        val = self._wp_cache.get(key)
        if val is not None:
            return val
        val = self.map.waypoint(a, b, steps)
        if len(self._wp_cache) > 65536:
            self._wp_cache.clear()
        self._wp_cache[key] = val
        return val

    def raycast(
        self, x0: float, y0: float, dx: float, dy: float, max_dist: float
    ) -> tuple[float, float, float, int, float, float]:
        w = self.width
        h = self.height
        tb = self.tiles_bytes

        cx = int(math.floor(x0 * INV_TILE))
        cy = int(math.floor(y0 * INV_TILE))

        if 0 <= cx < w and 0 <= cy < h:
            t0 = tb[cy * w + cx]
            if t0 != 0:
                return 0.0, x0, y0, t0, -dx, -dy

        if dx > 1e-9:
            sx = 1
            t_delta_x = TILE / dx
            t_max_x = ((cx + 1) * TILE - x0) / dx
        elif dx < -1e-9:
            sx = -1
            t_delta_x = -TILE / dx
            t_max_x = (cx * TILE - x0) / dx
        else:
            sx = 0
            t_delta_x = 1e18
            t_max_x = 1e18

        if dy > 1e-9:
            sy = 1
            t_delta_y = TILE / dy
            t_max_y = ((cy + 1) * TILE - y0) / dy
        elif dy < -1e-9:
            sy = -1
            t_delta_y = -TILE / dy
            t_max_y = (cy * TILE - y0) / dy
        else:
            sy = 0
            t_delta_y = 1e18
            t_max_y = 1e18

        t = 0.0
        nx = 0.0
        ny = 0.0
        while True:
            if t_max_x < t_max_y:
                t = t_max_x
                if t > max_dist:
                    return max_dist, x0 + dx * max_dist, y0 + dy * max_dist, 0, 0.0, 0.0
                t_max_x += t_delta_x
                cx += sx
                nx = -float(sx)
                ny = 0.0
            else:
                t = t_max_y
                if t > max_dist:
                    return max_dist, x0 + dx * max_dist, y0 + dy * max_dist, 0, 0.0, 0.0
                t_max_y += t_delta_y
                cy += sy
                nx = 0.0
                ny = -float(sy)

            if cy >= h:
                return t, x0 + dx * t, y0 + dy * t, TILE_DEATH, nx, ny
            if cx < 0 or cx >= w or cy < 0:
                return t, x0 + dx * t, y0 + dy * t, TILE_UNHOOKABLE, nx, ny
            tile = tb[cy * w + cx]
            if tile != 0:
                return t, x0 + dx * t, y0 + dy * t, tile, nx, ny

    def trace_projectile_arc(
        self,
        x0: float,
        y0: float,
        dx: float,
        dy: float,
        speed: float,
        curvature: float,
        max_time: float,
        dt: float = 0.02,
    ) -> tuple[bool, float, float, float]:
        sx = x0 + 21.0 * dx
        sy = y0 + 21.0 * dy
        w = self.width
        h = self.height
        tb = self.tiles_bytes
        curv_k = curvature / 10000.0

        mc = int(math.floor(sx * INV_TILE))
        mr = int(math.floor(sy * INV_TILE))
        if 0 <= mc < w and 0 <= mr < h:
            mt = tb[mr * w + mc]
            if mt == TILE_SOLID or mt == TILE_UNHOOKABLE:
                return True, 0.0, sx, sy

        t = dt
        px, py = sx, sy
        while t <= max_time + 1e-6:
            s = speed * t
            nx = sx + dx * s
            ny = sy + dy * s + curv_k * s * s
            mx = 0.5 * (px + nx)
            my = 0.5 * (py + ny)
            for qx, qy in ((mx, my), (nx, ny)):
                c = int(math.floor(qx * INV_TILE))
                r = int(math.floor(qy * INV_TILE))
                if c < 0 or c >= w or r < 0 or r >= h:
                    return True, t, qx, qy
                tile = tb[r * w + c]
                if tile == TILE_SOLID or tile == TILE_UNHOOKABLE:
                    return True, t, qx, qy
            px, py = nx, ny
            t += dt
        return False, max_time, px, py
