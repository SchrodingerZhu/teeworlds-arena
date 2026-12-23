"""Map-agnostic topological, hazard, and spike analysis for SoloFNG.

Precomputes flat lookup tables, true point-of-no-return void/trap zones,
hookable anchors, fast safe-tile masks, and cached per-tile optimal spike targets
from `context.map` at match start (~12 ms).
"""

from __future__ import annotations

import math
import numpy as np

from arena.solofng import SPIKE_POINTS, Map, Tile

TILE = 32.0
HALF_TILE = 16.0


class Topology:
    def __init__(self, arena_map: Map):
        self.map = arena_map
        self.width = int(arena_map.width)
        self.height = int(arena_map.height)
        W, H = self.width, self.height
        tiles = arena_map.tiles

        is_solid = tiles == Tile.SOLID
        is_unhook = tiles == Tile.UNHOOKABLE
        is_wall = is_solid | is_unhook
        is_empty = tiles == Tile.EMPTY
        is_death = tiles == Tile.DEATH

        spike_pts_2d = np.zeros((H, W), dtype=np.uint8)
        for tile_type, pts in SPIKE_POINTS.items():
            spike_pts_2d[tiles == int(tile_type)] = pts
        is_spike = spike_pts_2d > 0
        is_hazard = is_spike | is_death

        # Fast flat bytes tables for O(1) zero-allocation Python indexing
        self.wall_flat: bytes = is_wall.astype(np.uint8).tobytes()
        self.hook_flat: bytes = is_solid.astype(np.uint8).tobytes()
        self.spike_flat: bytes = spike_pts_2d.tobytes()
        self.death_flat: bytes = is_death.astype(np.uint8).tobytes()

        # 1. Column-wise downward scan: distance straight down to hazard vs solid floor
        drop_to_hazard = np.zeros((H, W), dtype=bool)
        drop_to_death = np.zeros((H, W), dtype=bool)
        hazard_dist = np.full((H, W), 999, dtype=np.int16)

        cur_haz = np.ones(W, dtype=bool)  # out-of-bounds bottom treated as hazard
        cur_death = np.ones(W, dtype=bool)
        cur_dist = np.zeros(W, dtype=np.int16)

        for r in range(H - 1, -1, -1):
            w_row = is_wall[r]
            s_row = is_spike[r]
            d_row = is_death[r]

            cur_dist = np.minimum(cur_dist + 1, 999)
            cur_haz = np.where(w_row, False, np.where(s_row | d_row, True, cur_haz))
            cur_death = np.where(w_row | s_row, False, np.where(d_row, True, cur_death))
            cur_dist = np.where(w_row, 999, np.where(s_row | d_row, 0, cur_dist))

            drop_to_hazard[r] = cur_haz & is_empty[r]
            drop_to_death[r] = cur_death & is_empty[r]
            hazard_dist[r] = np.where(is_empty[r], cur_dist, 0)

        self.hazard_dist_2d = hazard_dist
        self.drop_to_hazard_flat: bytes = drop_to_hazard.astype(np.uint8).tobytes()
        self.drop_to_death_flat: bytes = drop_to_death.astype(np.uint8).tobytes()

        # 2. Safe standing tiles: empty tiles directly above a SOLID or UNHOOKABLE floor
        safe_stand = np.zeros((H, W), dtype=bool)
        if H > 1:
            safe_stand[:-1] = is_empty[:-1] & is_wall[1:]

        # 3. True Bottom-Up 45-Degree Fall-Cone DP + Air-Jump Lift:
        #    A falling tee can glide ~1 column horizontally per row dropped onto ANY platform below!
        can_glide_to_floor = safe_stand.copy()
        for r in range(H - 2, -1, -1):
            below = can_glide_to_floor[r + 1]
            reach_r = below.copy()
            if W > 1:
                reach_r[1:] |= below[:-1]
                reach_r[:-1] |= below[1:]
            can_glide_to_floor[r] |= is_empty[r] & reach_r

        # Add air-jump lift: up to 4 rows below a reachable ledge (and 3 columns laterally)
        recoverable = can_glide_to_floor.copy()
        for _ in range(4):
            nxt = recoverable.copy()
            if W > 1:
                nxt[:, 1:] |= recoverable[:, :-1] & is_empty[:, 1:]
                nxt[:, :-1] |= recoverable[:, 1:] & is_empty[:, :-1]
            if H > 1:
                nxt[1:, :] |= recoverable[:-1, :] & is_empty[1:, :]
            recoverable = nxt

        # 4. Upper hookable Tile.SOLID check (within ~10.8 tiles upward, |dc| <= 8)
        has_upper_hook = np.zeros((H, W), dtype=bool)
        for dr in range(2, 12):
            if dr >= H:
                break
            max_dc = min(8, int(math.sqrt(max(0, 118 - dr * dr))))
            src = is_solid[:-dr, :]
            for dc in range(-max_dc, max_dc + 1):
                if dc == 0:
                    has_upper_hook[dr:, :] |= src
                elif dc > 0 and dc < W:
                    has_upper_hook[dr:, dc:] |= src[:, :-dc]
                elif dc < 0 and -dc < W:
                    has_upper_hook[dr:, :dc] |= src[:, -dc:]

        # True point-of-no-return TRAP: below all reachable ledges/platforms AND no SOLID hook above!
        trap = is_empty & drop_to_hazard & (~recoverable) & (~has_upper_hook)
        self.trap_2d = trap
        self.trap_flat: bytes = trap.astype(np.uint8).tobytes()
        self.safe_stand_flat: bytes = (safe_stand & (~trap)).astype(np.uint8).tobytes()

        # 5. Fast-path mask for self-safety: empty tiles with floor below and ZERO
        #    spikes, death, or traps anywhere within a 13x13 (+-6 tile = 192 unit) neighborhood!
        any_bad = is_hazard | trap
        near_bad = any_bad.copy()
        for _ in range(6):
            nb = near_bad.copy()
            if H > 1:
                nb[:-1, :] |= near_bad[1:, :]
                nb[1:, :] |= near_bad[:-1, :]
            if W > 1:
                nb[:, :-1] |= near_bad[:, 1:]
                nb[:, 1:] |= near_bad[:, :-1]
            near_bad = nb
        fast_safe = is_empty & (~drop_to_hazard) & (~near_bad)
        self.fast_safe_flat: bytes = fast_safe.astype(np.uint8).tobytes()

        # 6. Catalog accessible spikes & initialize O(1) tile-keyed spike lookup cache
        self._spike_tile_cache: dict[tuple[int, int], tuple[float, float, float, int, float]] = {}
        self._build_spike_catalog(spike_pts_2d, is_empty, safe_stand & (~trap), trap, drop_to_death)

    def _build_spike_catalog(
        self,
        spike_pts_2d: np.ndarray,
        is_empty: np.ndarray,
        safe_stand: np.ndarray,
        trap: np.ndarray,
        drop_to_death: np.ndarray,
    ) -> None:
        H, W = self.height, self.width
        s_rows, s_cols = np.nonzero(spike_pts_2d > 0)
        if len(s_rows) == 0:
            self.spike_xy = np.zeros((0, 2), dtype=np.float32)
            self.spike_pts = np.zeros(0, dtype=np.float32)
            self.spike_bonus = np.zeros(0, dtype=np.float32)
            self.spike_safe_access = np.zeros(0, dtype=bool)
            self.spike_kind = np.zeros(0, dtype=np.int8)
            self.spike_x_list = []
            self.spike_y_list = []
            self.spike_pts_list = []
            self.spike_bonus_list = []
            self.spike_safe_list = []
            self.spike_kind_list = []
            return

        coords = []
        pts_list = []
        safe_list = []
        void_risk_list = []
        kind_list = []
        cluster_list = []

        for r, c in zip(s_rows.tolist(), s_cols.tolist()):
            empty_up = r > 0 and is_empty[r - 1, c]
            empty_dn = r + 1 < H and is_empty[r + 1, c]
            empty_lt = c > 0 and is_empty[r, c - 1]
            empty_rt = c + 1 < W and is_empty[r, c + 1]
            if not (empty_up or empty_dn or empty_lt or empty_rt):
                diag_empty = False
                for dr in (-1, 1):
                    for dc in (-1, 1):
                        rr, cc = r + dr, c + dc
                        if 0 <= rr < H and 0 <= cc < W and is_empty[rr, cc]:
                            diag_empty = True
                if not diag_empty:
                    continue

            if empty_up:
                kind = 0  # Floor/pit spike
            elif empty_lt or empty_rt:
                kind = 1  # Wall spike
            else:
                kind = 2  # Ceiling spike

            r0, r1 = max(0, r - 7), min(H, r + 8)
            c0, c1 = max(0, c - 7), min(W, c + 8)
            local_safe_count = int(np.count_nonzero(safe_stand[r0:r1, c0:c1]))

            r0n, r1n = max(0, r - 2), min(H, r + 4)
            c0n, c1n = max(0, c - 2), min(W, c + 3)
            near_empty = int(np.count_nonzero(is_empty[r0n:r1n, c0n:c1n]))
            near_trap = int(np.count_nonzero(trap[r0n:r1n, c0n:c1n]))
            near_death_drop = int(np.count_nonzero(drop_to_death[r0n:r1n, c0n:c1n]))
            trap_frac = near_trap / max(1, near_empty)
            death_frac = near_death_drop / max(1, near_empty)

            # Count neighboring spike tiles in 3x3 window: wide spike beds/walls are far higher-percentage targets!
            sr0, sr1 = max(0, r - 1), min(H, r + 2)
            sc0, sc1 = max(0, c - 1), min(W, c + 2)
            cluster_neighbors = int(np.count_nonzero(spike_pts_2d[sr0:sr1, sc0:sc1] > 0)) - 1

            # Check empty tiles on the APPROACH side (not underneath a floor spike!) for void risk
            adj_r0 = max(0, r - 1)
            adj_r1 = r + 1 if empty_up else min(H, r + 2)
            adj_c0, adj_c1 = max(0, c - 1), min(W, c + 2)
            adj_empty = is_empty[adj_r0:adj_r1, adj_c0:adj_c1]
            adj_death_drop = int(np.count_nonzero(adj_empty & drop_to_death[adj_r0:adj_r1, adj_c0:adj_c1]))
            overhangs_void = adj_death_drop > 0 and (not empty_up or cluster_neighbors < 2)

            # Accessible unless buried deep inside a point-of-no-return trap abyss (`trap_frac >= 0.55`)
            is_accessible = trap_frac < 0.55

            coords.append((c * TILE + HALF_TILE, r * TILE + HALF_TILE))
            pts_list.append(float(spike_pts_2d[r, c]))
            safe_list.append(is_accessible)
            void_risk_list.append(0.9 if overhangs_void else (0.6 * trap_frac + 0.25 * death_frac))
            kind_list.append(kind)
            cluster_list.append(min(5, cluster_neighbors))

        if not coords:
            coords = [(c * TILE + HALF_TILE, r * TILE + HALF_TILE) for r, c in zip(s_rows.tolist(), s_cols.tolist())]
            pts_list = [float(spike_pts_2d[r, c]) for r, c in zip(s_rows.tolist(), s_cols.tolist())]
            safe_list = [True] * len(coords)
            void_risk_list = [0.0] * len(coords)
            kind_list = [0] * len(coords)
            cluster_list = [2] * len(coords)

        self.spike_xy = np.array(coords, dtype=np.float32)
        self.spike_pts = np.array(pts_list, dtype=np.float32)
        self.spike_safe_access = np.array(safe_list, dtype=bool)
        self.spike_void_risk = np.array(void_risk_list, dtype=np.float32)
        self.spike_kind = np.array(kind_list, dtype=np.int8)

        cluster_arr = np.array(cluster_list, dtype=np.float32)
        min_pts = float(self.spike_pts.min())
        raw_bonus = (self.spike_pts - min_pts) * 3.0
        # Reward wide multi-tile spike beds (+0.45/neighbor) and penalize narrow void-overhanging lips!
        risk_mult = np.clip(1.0 - 0.9 * self.spike_void_risk, 0.0, 1.0)
        floor_bonus = np.where(self.spike_kind == 0, 1.0, np.where(self.spike_kind == 1, 0.3, -0.3))
        self.spike_bonus = (
            raw_bonus * risk_mult
            + 0.45 * cluster_arr
            + np.where(self.spike_safe_access, 0.0, -6.0)
            - 3.2 * self.spike_void_risk
            + floor_bonus
        ).astype(np.float32)

        self.spike_x_list: list[float] = self.spike_xy[:, 0].tolist()
        self.spike_y_list: list[float] = self.spike_xy[:, 1].tolist()
        self.spike_pts_list: list[float] = self.spike_pts.tolist()
        self.spike_bonus_list: list[float] = self.spike_bonus.tolist()
        self.spike_safe_list: list[bool] = self.spike_safe_access.tolist()
        self.spike_kind_list: list[int] = self.spike_kind.tolist()

    def is_wall_px(self, x: float, y: float) -> bool:
        c = int(x // TILE)
        r = int(y // TILE)
        if 0 <= r < self.height and 0 <= c < self.width:
            return self.wall_flat[r * self.width + c] != 0
        c_clamped = 0 if c < 0 else (self.width - 1 if c >= self.width else c)
        r_clamped = 0 if r < 0 else (self.height - 1 if r >= self.height else r)
        return self.wall_flat[r_clamped * self.width + c_clamped] != 0

    def is_trap_px(self, x: float, y: float) -> bool:
        c = int(x // TILE)
        r = int(y // TILE)
        if 0 <= r < self.height and 0 <= c < self.width:
            return self.trap_flat[r * self.width + c] != 0
        return r >= self.height

    def is_fast_safe_px(self, x: float, y: float) -> bool:
        c = int(x // TILE)
        r = int(y // TILE)
        if 0 <= r < self.height and 0 <= c < self.width:
            return self.fast_safe_flat[r * self.width + c] != 0
        return False

    def fast_los(self, x0: float, y0: float, x1: float, y1: float, step: float = 12.0) -> bool:
        """Pure-Python raycast on flat bytes table (~0.8 us)."""
        dx = x1 - x0
        dy = y1 - y0
        dist = math.hypot(dx, dy)
        if dist < 1.0:
            return True
        n = int(dist / step) + 1
        inv = 1.0 / n
        sx = dx * inv
        sy = dy * inv
        W, H = self.width, self.height
        wf = self.wall_flat
        cx, cy = x0, y0
        for _ in range(n + 1):
            c = int(cx // 32.0)
            r = int(cy // 32.0)
            if c < 0:
                c = 0
            elif c >= W:
                c = W - 1
            if r < 0:
                r = 0
            elif r >= H:
                r = H - 1
            if wf[r * W + c]:
                return False
            cx += sx
            cy += sy
        return True

    def find_hook_anchor(
        self,
        mx: float,
        my: float,
        target_x: float,
        target_y: float,
        emergency: bool = False,
        max_reach: float = 372.0,
    ) -> tuple[float, float] | None:
        """Finds a hookable Tile.SOLID anchor in direction of travel (or upward in emergency)."""
        base_angle = math.atan2(target_y - my, target_x - mx)
        offsets = (
            (0.0, 0.2, -0.2, 0.42, -0.42, 0.68, -0.68, 0.95, -0.95, 1.25, -1.25)
            if emergency
            else (0.0, 0.22, -0.22, 0.45, -0.45, 0.72, -0.72)
        )
        W, H = self.width, self.height
        wf = self.wall_flat
        hf = self.hook_flat
        sf = self.spike_flat
        df = self.death_flat
        min_reach = 56.0 if emergency else 88.0

        for off in offsets:
            ang = base_angle + off
            dx = math.cos(ang)
            dy = math.sin(ang)
            if not emergency and dy > -0.18:
                continue
            if emergency and dy > 0.15:
                continue
            reach = 32.0
            safe_ray = True
            while reach <= max_reach:
                px = mx + dx * reach
                py = my + dy * reach
                c = int(px // 32.0)
                r = int(py // 32.0)
                if 0 <= r < H and 0 <= c < W:
                    idx = r * W + c
                    if sf[idx] or df[idx]:
                        safe_ray = False
                        break
                    # Also check 1-tile clearance around ray against spikes
                    if (r + 1 < H and sf[(r + 1) * W + c]) or (c + 1 < W and sf[r * W + c + 1]) or (c > 0 and sf[r * W + c - 1]):
                        if not emergency:
                            safe_ray = False
                            break
                    if wf[idx]:
                        if safe_ray and hf[idx] and reach >= min_reach:
                            # Reject SOLID ceiling anchors that have a ceiling spike directly below/beside them!
                            has_adj_spike = False
                            for dr in (-1, 0, 1):
                                rr = r + dr
                                if 0 <= rr < H:
                                    for dc in (-1, 0, 1):
                                        cc = c + dc
                                        if 0 <= cc < W and sf[rr * W + cc]:
                                            has_adj_spike = True
                            if not has_adj_spike:
                                return dx, dy
                        break
                else:
                    break
                reach += 16.0
        return None

    def choose_spike_for_victim(
        self, vx: float, vy: float, bonus_scale: float = 1.0
    ) -> tuple[float, float, float, int, float]:
        """Returns cached `(spike_x, spike_y, spike_points, spike_index, path_dist_tiles)` in O(1)."""
        if len(self.spike_xy) == 0:
            return vx, vy, 0.0, -1, 999.0

        key = (int(vx // TILE), int(vy // TILE))
        cached = self._spike_tile_cache.get(key)
        if cached is not None:
            return cached

        tx = key[0] * TILE + HALF_TILE
        ty = key[1] * TILE + HALF_TILE
        dx = self.spike_xy[:, 0] - tx
        dy = self.spike_xy[:, 1] - ty
        euclid_tiles = np.hypot(dx, dy) * (1.0 / TILE)
        approx_score = euclid_tiles - self.spike_bonus * bonus_scale

        order = np.argsort(approx_score)
        limit = min(len(order), 20)
        best_idx = int(order[0])
        best_cost = math.inf
        best_dist = float(euclid_tiles[best_idx])
        checked = 0
        last_x, last_y = -9999.0, -9999.0

        sx_list = self.spike_x_list
        sy_list = self.spike_y_list
        pts_list = self.spike_pts_list
        bonus_list = self.spike_bonus_list

        for k in range(limit):
            idx = int(order[k])
            sx, sy = sx_list[idx], sy_list[idx]
            if abs(sx - last_x) + abs(sy - last_y) < 64.0 and k > 0:
                continue
            last_x, last_y = sx, sy
            d_tiles = self.map.distance((tx, ty), (sx, sy))
            cost = d_tiles - bonus_list[idx] * bonus_scale
            if cost < best_cost:
                best_cost = cost
                best_idx = idx
                best_dist = d_tiles
            checked += 1
            if checked >= 7:
                break

        res = (sx_list[best_idx], sy_list[best_idx], pts_list[best_idx], best_idx, best_dist)
        if len(self._spike_tile_cache) < 8192:
            self._spike_tile_cache[key] = res
        return res
