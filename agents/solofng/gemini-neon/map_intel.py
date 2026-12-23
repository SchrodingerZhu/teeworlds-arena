"""Map-agnostic spatial intelligence computed dynamically from context.map.tiles."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from arena.solofng import SPIKE_POINTS, Tile

TILE = 32.0
HALF_TILE = 16.0

# Tile type codes matching arena.solofng.Tile
T_EMPTY = int(Tile.EMPTY)
T_SOLID = int(Tile.SOLID)
T_DEATH = int(Tile.DEATH)
T_UNHOOKABLE = int(Tile.UNHOOKABLE)


@dataclass(slots=True)
class SpikeCluster:
    """One connected group of equal-value spike tiles."""

    cluster_id: int
    tile_type: int
    points: int
    centroid_x: float
    centroid_y: float
    rep_x: float  # Representative empty tile center adjacent to cluster (for cached pathfinding)
    rep_y: float
    target_x: float  # Exact spike tile center adjacent to rep (for final push/aim)
    target_y: float
    size: int
    is_ceiling: bool  # Mostly approachable from below (overhang/ceiling spike)
    is_pit: bool  # Mostly approachable from above (pit/floor spike)
    over_death: bool  # Adjacent empty tiles hang over DEATH tiles
    rep_dsafe: int  # BFS distance in tiles from rep to nearest safe solid ground
    has_hook_support: bool  # True if Tile.SOLID hook anchor exists within 330px of rep
    approach_pts: list[tuple[float, float, float, float]]  # (empty_x, empty_y, spike_x, spike_y)


class MapIntel:
    """Precomputed map-agnostic geometry, spike clusters, pit safety, and cover grids."""

    def __init__(self, arena_map) -> None:
        self.map = arena_map
        self.width: int = arena_map.width
        self.height: int = arena_map.height
        W, H = self.width, self.height
        N = W * H
        tiles = arena_map.tiles  # uint8 (H, W)
        self.tiles_2d = tiles

        # Flat bytes / lists for ultra-fast O(1) inner-loop scalar lookups (~25ns vs ~250ns numpy)
        self.tiles_flat: bytes = tiles.tobytes()

        solid_2d = (tiles == T_SOLID) | (tiles == T_UNHOOKABLE)
        hookable_2d = tiles == T_SOLID
        death_2d = tiles == T_DEATH
        empty_2d = tiles == T_EMPTY

        spike_pts_2d = np.zeros((H, W), dtype=np.uint8)
        for t_enum, pts in SPIKE_POINTS.items():
            spike_pts_2d[tiles == int(t_enum)] = pts
        spike_2d = spike_pts_2d > 0

        self.solid_flat: bytes = solid_2d.astype(np.uint8).tobytes()
        self.hookable_flat: bytes = hookable_2d.astype(np.uint8).tobytes()
        self.death_flat: bytes = death_2d.astype(np.uint8).tobytes()
        self.spike_pts_flat: bytes = spike_pts_2d.tobytes()
        self.empty_flat: bytes = empty_2d.astype(np.uint8).tobytes()

        # Hazard-below analysis (scanning bottom-up)
        # fall_hazard_dist: tiles down to SPIKE or DEATH, or 255 if SOLID/UNHOOKABLE is hit first
        # fall_hazard_pts: SPIKE points if spike below, 255 if DEATH below, 0 if safe solid below
        fall_dist = np.full((H, W), 255, dtype=np.uint8)
        fall_pts = np.zeros((H, W), dtype=np.uint8)
        floor_dist = np.full((H, W), 255, dtype=np.uint8)

        cur_h_dist = np.full(W, 255, dtype=np.int32)
        cur_h_pts = np.zeros(W, dtype=np.uint8)
        cur_f_dist = np.full(W, 255, dtype=np.int32)

        for r in range(H - 1, -1, -1):
            row_t = tiles[r]
            is_sol = (row_t == T_SOLID) | (row_t == T_UNHOOKABLE)
            is_dth = row_t == T_DEATH
            row_sp = spike_pts_2d[r]
            is_sp = row_sp > 0
            is_emp = row_t == T_EMPTY

            # Update floor distance (solid below without hazard in between)
            cur_f_dist = np.where(is_sol, 0, np.where(is_emp, np.minimum(cur_f_dist + 1, 255), 255))
            # Update hazard distance
            cur_h_dist = np.where(
                is_sol,
                255,
                np.where(is_sp | is_dth, 0, np.minimum(cur_h_dist + 1, 255)),
            )
            cur_h_pts = np.where(
                is_sol,
                0,
                np.where(is_dth, 255, np.where(is_sp, row_sp, cur_h_pts)),
            )
            fall_dist[r] = cur_h_dist.astype(np.uint8)
            fall_pts[r] = cur_h_pts
            floor_dist[r] = cur_f_dist.astype(np.uint8)

        self.fall_hazard_dist_flat: bytes = fall_dist.tobytes()
        self.fall_hazard_pts_flat: bytes = fall_pts.tobytes()
        self.floor_dist_flat: bytes = floor_dist.tobytes()

        # Safe ground: EMPTY tile that falls onto solid ground (not spike/death)
        # Also mark tiles directly adjacent to spike as slightly less safe for resting,
        # while strictly distinguishing tiles that have hazard straight below.
        safe_2d = empty_2d & (fall_dist == 255)
        self.safe_flat: bytes = safe_2d.astype(np.uint8).tobytes()

        # Multi-source BFS from safe_2d across empty_2d to get escape_dir and dist_to_safe
        escape_dx = [0] * N  # -1, 0, +1
        escape_dy = [0] * N  # -1, 0, +1
        dist_safe = [255] * N
        q: deque[int] = deque()
        safe_rs, safe_cs = np.nonzero(safe_2d)
        for r_i, c_i in zip(safe_rs.tolist(), safe_cs.tolist()):
            idx = r_i * W + c_i
            dist_safe[idx] = 0
            q.append(idx)

        empty_b = self.empty_flat
        while q:
            idx = q.popleft()
            d = dist_safe[idx]
            if d >= 250:
                continue
            r = idx // W
            c = idx - r * W
            nd = d + 1
            # Prefer horizontal escape over vertical when distances tie
            for dr, dc in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < H and 0 <= nc < W:
                    nidx = nr * W + nc
                    if empty_b[nidx] and dist_safe[nidx] == 255:
                        dist_safe[nidx] = nd
                        # Direction from neighbor (nr, nc) BACK toward safe tile (r, c)
                        escape_dx[nidx] = -dc
                        escape_dy[nidx] = -dr
                        q.append(nidx)

        self.escape_dx_flat: list[int] = escape_dx
        self.escape_dy_flat: list[int] = escape_dy
        self.dist_safe_flat: list[int] = dist_safe

        # Solid-wall proximity (for cover seeking & wall-jump/hook awareness)
        solid_adj_left = np.zeros((H, W), dtype=np.uint8)
        solid_adj_right = np.zeros((H, W), dtype=np.uint8)
        solid_adj_left[:, 1:] = solid_2d[:, :-1]
        solid_adj_right[:, :-1] = solid_2d[:, 1:]
        cover_2d = safe_2d & (solid_adj_left.astype(bool) | solid_adj_right.astype(bool))
        self.cover_flat: bytes = cover_2d.astype(np.uint8).tobytes()

        # Precompute map playable bounding box & central safe vantage points
        if len(safe_rs) > 0:
            self.center_x = float(np.mean(safe_cs)) * TILE + HALF_TILE
            self.center_y = float(np.mean(safe_rs)) * TILE + HALF_TILE
        else:
            self.center_x = W * HALF_TILE
            self.center_y = H * HALF_TILE

        # Extract spike clusters & warm C++ ArenaMap::Field cache for canonical targets
        self.clusters: list[SpikeCluster] = self._extract_spike_clusters(tiles, spike_pts_2d, empty_2d, fall_pts)
        self.max_spike_points: int = max((c.points for c in self.clusters), default=3)
        self.min_spike_points: int = min((c.points for c in self.clusters), default=3)

        # Warm C++ Dijkstra cache for up to 36 highest-value/distinct clusters so
        # map.distance / map.waypoint to spikes is O(1) (~1 us) during ticks!
        self._warm_cluster_cache()

        # Precompute exact gravity-aware FROZEN-TEE transport cost & flow fields (map-agnostic!)
        # Keys: 0 = any spike (>= min), plus each distinct spike point tier on this map.
        self.spike_tiers: list[int] = sorted(set(int(v) for v in np.unique(spike_pts_2d) if v > 0))
        self.frozen_dist: dict[int, list[int]] = {}
        self.frozen_flow_dx: dict[int, list[int]] = {}
        self.frozen_flow_dy: dict[int, list[int]] = {}
        self.frozen_goal_pts: dict[int, list[int]] = {}
        self._build_frozen_fields(spike_pts_2d)

        # Precompute O(1) DIRECT-OVERHEAD CEILING SPIKE grid (map-agnostic, ~3ms)!
        # For every EMPTY tile, finds the best spike within 11.5 tiles straight UP (±4 tiles horiz)
        # that can be hit in ~0.5s via our Double-Jump Hook-Sling!
        self.overhead_x: list[float] = [0.0] * N
        self.overhead_y: list[float] = [0.0] * N
        self.overhead_pts: list[int] = [0] * N
        self._build_overhead_spike_grid(spike_pts_2d)

        # Also precompute a flat list of safe vantage points near high-value spikes (map-agnostic!)
        self.vantage_points: list[tuple[float, float]] = self._compute_vantage_points(safe_2d)

    def _extract_spike_clusters(
        self,
        tiles: np.ndarray,
        spike_pts_2d: np.ndarray,
        empty_2d: np.ndarray,
        fall_pts: np.ndarray,
    ) -> list[SpikeCluster]:
        H, W = self.height, self.width
        visited = np.zeros((H, W), dtype=np.uint8)
        rs, cs = np.nonzero(spike_pts_2d > 0)
        clusters: list[SpikeCluster] = []
        cid = 0

        for r0, c0 in zip(rs.tolist(), cs.tolist()):
            if visited[r0, c0]:
                continue
            t_val = int(tiles[r0, c0])
            pts = int(spike_pts_2d[r0, c0])
            comp: list[tuple[int, int]] = []
            q: deque[tuple[int, int]] = deque([(r0, c0)])
            visited[r0, c0] = 1
            while q:
                r, c = q.popleft()
                comp.append((r, c))
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < H and 0 <= nc < W and not visited[nr, nc] and int(tiles[nr, nc]) == t_val:
                            visited[nr, nc] = 1
                            q.append((nr, nc))

            # Find approachable empty tiles directly 4-adjacent to this cluster
            above_cnt = 0
            below_cnt = 0
            side_cnt = 0
            death_cnt = 0
            adj_empty: dict[tuple[int, int], tuple[int, int]] = {}  # (er, ec) -> (sr, sc)
            for sr, sc in comp:
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    er, ec = sr + dr, sc + dc
                    if 0 <= er < H and 0 <= ec < W and empty_2d[er, ec]:
                        if (er, ec) not in adj_empty:
                            adj_empty[(er, ec)] = (sr, sc)
                            if dr == -1:
                                above_cnt += 1
                            elif dr == 1:
                                below_cnt += 1
                            else:
                                side_cnt += 1
                            if fall_pts[er, ec] == 255:
                                death_cnt += 1

            if not adj_empty:
                continue

            cx = sum(c for _, c in comp) / len(comp) * TILE + HALF_TILE
            cy = sum(r for r, _ in comp) / len(comp) * TILE + HALF_TILE

            # Score approach tiles: prefer safe-ground approach tiles (not over DEATH)
            # and closer to cluster centroid.
            scored_adj = []
            for (er, ec), (sr, sc) in adj_empty.items():
                idx = er * W + ec
                d_safe = self.dist_safe_flat[idx]
                ex, ey = ec * TILE + HALF_TILE, er * TILE + HALF_TILE
                sx, sy = sc * TILE + HALF_TILE, sr * TILE + HALF_TILE
                # Prefer tiles close to safe ground, not directly over death
                pen = d_safe * 2.0 + (20.0 if fall_pts[er, ec] == 255 else 0.0) + math.hypot(ex - cx, ey - cy) / TILE
                scored_adj.append((pen, ex, ey, sx, sy))
            scored_adj.sort(key=lambda x: x[0])

            # Keep up to 4 well-spaced approach points for large clusters (e.g., wide spike pits)
            approach_pts: list[tuple[float, float, float, float]] = []
            for _, ex, ey, sx, sy in scored_adj:
                if all(math.hypot(ex - px, ey - py) >= 4.0 * TILE for px, py, _, _ in approach_pts):
                    approach_pts.append((ex, ey, sx, sy))
                    if len(approach_pts) >= 4:
                        break
            if not approach_pts:
                _, ex, ey, sx, sy = scored_adj[0]
                approach_pts.append((ex, ey, sx, sy))

            rep_x, rep_y, tgt_x, tgt_y = approach_pts[0]
            total_adj = max(1, len(adj_empty))
            is_ceiling = below_cnt > above_cnt and below_cnt >= side_cnt * 0.5
            is_pit = above_cnt >= below_cnt and above_cnt > 0
            over_death = (death_cnt / total_adj) > 0.35

            def _cluster_safety(ex: float, ey: float) -> tuple[int, bool]:
                ec_i = max(0, min(W - 1, int(ex // TILE)))
                er_i = max(0, min(H - 1, int(ey // TILE)))
                ds = self.dist_safe_flat[er_i * W + ec_i]
                # Check if any Tile.SOLID hookable tile exists within ~10 tiles above/around (ex, ey)
                r_lo = max(0, er_i - 10)
                r_hi = min(H - 1, er_i + 2)
                c_lo = max(0, ec_i - 10)
                c_hi = min(W - 1, ec_i + 10)
                has_hk = bool(np.any(tiles[r_lo : r_hi + 1, c_lo : c_hi + 1] == T_SOLID))
                return ds, has_hk

            # Split very wide spike clusters (> 12 tiles wide) into sub-clusters so
            # we accurately represent left/middle/right ends of wide pits!
            c_min = min(c for _, c in comp)
            c_max = max(c for _, c in comp)
            if c_max - c_min > 14 and len(approach_pts) > 1:
                for ex, ey, sx, sy in approach_pts:
                    ds, has_hk = _cluster_safety(ex, ey)
                    clusters.append(
                        SpikeCluster(
                            cluster_id=cid,
                            tile_type=t_val,
                            points=pts,
                            centroid_x=sx,
                            centroid_y=sy,
                            rep_x=ex,
                            rep_y=ey,
                            target_x=sx,
                            target_y=sy,
                            size=len(comp) // len(approach_pts),
                            is_ceiling=is_ceiling,
                            is_pit=is_pit,
                            over_death=over_death,
                            rep_dsafe=ds,
                            has_hook_support=has_hk,
                            approach_pts=[(ex, ey, sx, sy)],
                        )
                    )
                    cid += 1
            else:
                ds, has_hk = _cluster_safety(rep_x, rep_y)
                clusters.append(
                    SpikeCluster(
                        cluster_id=cid,
                        tile_type=t_val,
                        points=pts,
                        centroid_x=cx,
                        centroid_y=cy,
                        rep_x=rep_x,
                        rep_y=rep_y,
                        target_x=tgt_x,
                        target_y=tgt_y,
                        size=len(comp),
                        is_ceiling=is_ceiling,
                        is_pit=is_pit,
                        over_death=over_death,
                        rep_dsafe=ds,
                        has_hook_support=has_hk,
                        approach_pts=approach_pts,
                    )
                )
                cid += 1

        # Sort highest points first
        clusters.sort(key=lambda cl: (-cl.points, -cl.size))
        return clusters

    def _build_frozen_fields(self, spike_pts_2d: np.ndarray) -> None:
        """Builds Dial-bucket backward Dijkstra cost & flow fields for frozen tees.

        Moving a frozen tee DOWN is very cheap (gravity), HORIZ is cheap (hammer/hook),
        UP is expensive (fighting gravity), and hanging far over DEATH is penalized so
        transport routes stay along safe solid floors!
        """
        H, W = self.height, self.width
        N = H * W
        empty_b = self.empty_flat
        fall_pts_b = self.fall_hazard_pts_flat
        floor_d_b = self.floor_dist_flat
        dist_safe = self.dist_safe_flat

        # (dx, dy, base_cost) for frozen tee moving by (+dx, +dy)
        steps = (
            (0, 1, 5),
            (1, 0, 10), (-1, 0, 10),
            (1, 1, 11), (-1, 1, 11),
            (0, -1, 22),
            (1, -1, 26), (-1, -1, 26),
        )
        max_cost = 1800
        INF = 65535

        def solve_tier(min_pts: int) -> tuple[list[int], list[int], list[int], list[int]]:
            dist = [INF] * N
            fdx = [0] * N
            fdy = [0] * N
            gpts = [0] * N
            buckets: list[list[int]] = [[] for _ in range(max_cost + 360)]

            rs, cs = np.nonzero(spike_pts_2d >= min_pts)
            for r, c in zip(rs.tolist(), cs.tolist()):
                spts = int(spike_pts_2d[r, c])
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < H and 0 <= nc < W:
                        idx = nr * W + nc
                        if empty_b[idx]:
                            # Dropping into pit spike (dr=-1): cost 4; horiz wall: 8; ceiling: 18
                            base = 4 if dr == -1 else (18 if dr == 1 else 8)
                            # Heavily penalize spike faces hanging over DEATH (especially underside overhangs!)
                            ds = dist_safe[idx]
                            if fall_pts_b[idx] == 255 and ds >= 2:
                                base += min(280, ds * 22 + (110 if dr == 1 else 0))
                            if base < dist[idx]:
                                dist[idx] = base
                                fdx[idx] = -dc
                                fdy[idx] = -dr
                                gpts[idx] = spts
                                buckets[base].append(idx)

            for cur_c in range(max_cost):
                b = buckets[cur_c]
                if not b:
                    continue
                for idx in b:
                    if cur_c != dist[idx]:
                        continue
                    r = idx // W
                    c = idx - r * W
                    gp = gpts[idx]
                    for dx, dy, sc in steps:
                        pr = r - dy
                        pc = c - dx
                        if 0 <= pr < H and 0 <= pc < W:
                            pidx = pr * W + pc
                            if not empty_b[pidx]:
                                continue
                            if dx and dy:
                                if not empty_b[r * W + pc] or not empty_b[pr * W + c]:
                                    continue
                            extra = 0
                            fd = floor_d_b[pidx]
                            # Gravity realism: keep frozen-tee paths GLUED to solid floors (fd == 1)!
                            # A frozen tee in deep free-fall (fd > 4) falls straight down (dx == 0);
                            # it CANNOT stop mid-air to turn horizontally/diagonally into a side alcove!
                            if dy == -1:
                                if fd > 5:
                                    extra += 160
                                elif fd > 3:
                                    extra += 65
                                elif fd > 1:
                                    extra += 18
                            elif dx != 0:
                                if fd > 4:
                                    extra += 95
                                elif fd > 2:
                                    extra += 30
                                elif fd > 1:
                                    extra += 10
                            # Frozen tees CANNOT hover/turn under overhangs over DEATH!
                            if fall_pts_b[pidx] == 255 and dist_safe[pidx] >= 2:
                                extra += 85
                            nc = cur_c + sc + extra
                            if nc < dist[pidx] and nc < max_cost:
                                dist[pidx] = nc
                                fdx[pidx] = dx
                                fdy[pidx] = dy
                                gpts[pidx] = gp
                                buckets[nc].append(pidx)
            return dist, fdx, fdy, gpts

        # Build field 0 (any spike) plus distinct higher tiers (> min)
        d0, x0, y0, p0 = solve_tier(1)
        self.frozen_dist[0] = d0
        self.frozen_flow_dx[0] = x0
        self.frozen_flow_dy[0] = y0
        self.frozen_goal_pts[0] = p0
        for tier in self.spike_tiers:
            if tier > self.min_spike_points:
                dt, xt, yt, pt = solve_tier(tier)
                self.frozen_dist[tier] = dt
                self.frozen_flow_dx[tier] = xt
                self.frozen_flow_dy[tier] = yt
                self.frozen_goal_pts[tier] = pt

    def frozen_cost_at(self, tier: int, x: float, y: float) -> tuple[int, int]:
        """O(1) lookup: returns (cost_x10, target_spike_pts) for moving a frozen tee from (x, y)."""
        c = int(x // TILE)
        r = int(y // TILE)
        if 0 <= r < self.height and 0 <= c < self.width:
            idx = r * self.width + c
            d_arr = self.frozen_dist.get(tier, self.frozen_dist[0])
            p_arr = self.frozen_goal_pts.get(tier, self.frozen_goal_pts[0])
            return d_arr[idx], p_arr[idx]
        return 65535, 0

    def frozen_waypoint(
        self, tier: int, x: float, y: float, steps: int = 5, clip_los: bool = True
    ) -> tuple[float, float, float, float, int]:
        """Follows the precomputed frozen-tee flow field up to `steps` tiles ahead.

        When `clip_los=True`, stops before bending around a solid wall corner so `push`
        never points through a wall. When `clip_los=False`, follows the full path ahead
        for dragging targets.
        Returns (wp_x, wp_y, unit_dx, unit_dy, goal_pts).
        """
        W, H = self.width, self.height
        c = max(0, min(W - 1, int(x // TILE)))
        r = max(0, min(H - 1, int(y // TILE)))
        fdx_arr = self.frozen_flow_dx.get(tier, self.frozen_flow_dx[0])
        fdy_arr = self.frozen_flow_dy.get(tier, self.frozen_flow_dy[0])
        pts_arr = self.frozen_goal_pts.get(tier, self.frozen_goal_pts[0])
        spike_b = self.spike_pts_flat

        gp = pts_arr[r * W + c]
        cr, cc = r, c
        for step_i in range(steps):
            idx = cr * W + cc
            dx = fdx_arr[idx]
            dy = fdy_arr[idx]
            if dx == 0 and dy == 0:
                break
            nr, nc = cr + dy, cc + dx
            if not (0 <= nr < H and 0 <= nc < W):
                break
            if clip_los and step_i >= 1:
                nwx = nc * TILE + HALF_TILE
                nwy = nr * TILE + HALF_TILE
                if not self.map.line_of_sight((x, y), (nwx, nwy)):
                    break
            cr, cc = nr, nc
            if spike_b[cr * W + cc]:
                gp = spike_b[cr * W + cc]
                break

        wx = cc * TILE + HALF_TILE
        wy = cr * TILE + HALF_TILE
        vx = wx - x
        vy = wy - y
        vl = math.hypot(vx, vy)
        if vl < 1e-4:
            idx = r * W + c
            ux, uy = float(fdx_arr[idx]), float(fdy_arr[idx])
            ul = math.hypot(ux, uy) or 1.0
            return wx, wy, ux / ul, uy / ul, gp
        return wx, wy, vx / vl, vy / vl, gp

    def _build_overhead_spike_grid(self, spike_pts_2d: np.ndarray) -> None:
        """For every EMPTY tile, finds the best directly-overhead spike tile within 11.5 tiles up
        (and ±4 tiles horizontally) with unobstructed open air between them."""
        H, W = self.height, self.width
        empty_b = self.empty_flat
        solid_b = self.solid_flat
        # First compute straight-up nearest spike for every (r, c) in O(H*W)
        up_r = [-1] * (H * W)
        up_pts = [0] * (H * W)
        for c in range(W):
            last_sp_r = -1
            last_sp_pts = 0
            for r in range(H):
                idx = r * W + c
                sp = int(spike_pts_2d[r, c])
                if sp > 0:
                    last_sp_r = r
                    last_sp_pts = sp
                elif solid_b[idx]:
                    last_sp_r = -1
                    last_sp_pts = 0
                elif empty_b[idx] and last_sp_r >= 0 and (r - last_sp_r) <= 11:
                    up_r[idx] = last_sp_r
                    up_pts[idx] = last_sp_pts

        # Now propagate ±4 columns horizontally across clear empty rows so spots just beside
        # a ceiling spike (e.g. 2-4 tiles offset) ALSO trigger instant ceiling-sling kills!
        oh_x = self.overhead_x
        oh_y = self.overhead_y
        oh_p = self.overhead_pts
        for r in range(H):
            row_off = r * W
            for c in range(W):
                idx = row_off + c
                if not empty_b[idx]:
                    continue
                best_sc = -1.0
                best_tx = 0.0
                best_ty = 0.0
                best_p = 0
                for dc in (0, -1, 1, -2, 2, -3, 3, -4, 4):
                    nc = c + dc
                    if nc < 0 or nc >= W:
                        continue
                    nidx = row_off + nc
                    sr = up_r[nidx]
                    if sr < 0:
                        continue
                    # Ensure horizontal path at row r from c to nc is empty (not through a wall)
                    if dc != 0:
                        step = 1 if dc > 0 else -1
                        blocked = False
                        for cc in range(c + step, nc + step, step):
                            if not empty_b[row_off + cc]:
                                blocked = True
                                break
                        if blocked:
                            continue
                    sp = up_pts[nidx]
                    dist_up = r - sr
                    if dist_up < 2:
                        continue
                    # Score: higher spike points first, then smaller horizontal offset & closer height
                    sc = sp * 10.0 - abs(dc) * 1.8 - dist_up * 0.4
                    if sc > best_sc:
                        best_sc = sc
                        best_tx = nc * TILE + HALF_TILE
                        best_ty = sr * TILE + HALF_TILE
                        best_p = sp
                if best_p > 0:
                    oh_x[idx] = best_tx
                    oh_y[idx] = best_ty
                    oh_p[idx] = best_p

    def overhead_spike_at(self, x: float, y: float) -> tuple[float, float, int]:
        """O(1) lookup: returns (target_x, target_y, points) of overhead ceiling spike, or (0,0,0)."""
        c = int(x // TILE)
        r = int(y // TILE)
        if 0 <= r < self.height and 0 <= c < self.width:
            idx = r * self.width + c
            pts = self.overhead_pts[idx]
            if pts:
                return self.overhead_x[idx], self.overhead_y[idx], pts
        return 0.0, 0.0, 0

    def _warm_cluster_cache(self) -> None:
        """Warm C++ ArenaMap::Field cache for canonical spike cluster targets."""
        origin = (self.center_x, self.center_y)
        for cl in self.clusters[:36]:
            self.map.distance(origin, (cl.rep_x, cl.rep_y))

    def _compute_vantage_points(self, safe_2d: np.ndarray) -> list[tuple[float, float]]:
        """Find a few map-agnostic central/high-value safe patrol points."""
        W, H = self.width, self.height
        # Standing safe tiles: safe empty tile with solid directly beneath it
        solid_2d = (self.tiles_2d == T_SOLID) | (self.tiles_2d == T_UNHOOKABLE)
        stand_2d = np.zeros((H, W), dtype=bool)
        stand_2d[:-1, :] = safe_2d[:-1, :] & solid_2d[1:, :]
        rs, cs = np.nonzero(stand_2d)
        if len(rs) == 0:
            return [(self.center_x, self.center_y)]

        pts = np.stack([cs * TILE + HALF_TILE, rs * TILE + HALF_TILE], axis=1)
        # Prefer standing tiles near center and near high-value spikes
        high_clusters = [c for c in self.clusters if c.points >= self.max_spike_points] or self.clusters[:4]
        scores = np.hypot(pts[:, 0] - self.center_x, pts[:, 1] - self.center_y) * 0.6
        if high_clusters:
            h_coords = np.array([[c.rep_x, c.rep_y] for c in high_clusters])
            dists = np.min(np.hypot(pts[:, None, 0] - h_coords[None, :, 0], pts[:, None, 1] - h_coords[None, :, 1]), axis=1)
            scores = scores + dists * 0.4

        order = np.argsort(scores)
        chosen: list[tuple[float, float]] = []
        for idx in order[:400]:
            x, y = float(pts[idx, 0]), float(pts[idx, 1])
            if all(math.hypot(x - cx, y - cy) > 10.0 * TILE for cx, cy in chosen):
                chosen.append((x, y))
                if len(chosen) >= 5:
                    break
        return chosen or [(self.center_x, self.center_y)]

    # --- Fast O(1) inline queries ---

    def tile_at_rc(self, r: int, c: int) -> int:
        if 0 <= r < self.height and 0 <= c < self.width:
            return self.tiles_flat[r * self.width + c]
        return T_UNHOOKABLE

    def tile_at(self, x: float, y: float) -> int:
        c = int(x // TILE)
        r = int(y // TILE)
        if 0 <= r < self.height and 0 <= c < self.width:
            return self.tiles_flat[r * self.width + c]
        return T_UNHOOKABLE

    def is_solid(self, x: float, y: float) -> bool:
        c = int(x // TILE)
        r = int(y // TILE)
        if 0 <= r < self.height and 0 <= c < self.width:
            return bool(self.solid_flat[r * self.width + c])
        return True

    def is_hookable(self, x: float, y: float) -> bool:
        c = int(x // TILE)
        r = int(y // TILE)
        if 0 <= r < self.height and 0 <= c < self.width:
            return bool(self.hookable_flat[r * self.width + c])
        return False

    def spike_points_at(self, x: float, y: float) -> int:
        c = int(x // TILE)
        r = int(y // TILE)
        if 0 <= r < self.height and 0 <= c < self.width:
            return self.spike_pts_flat[r * self.width + c]
        return 0

    def is_death(self, x: float, y: float) -> bool:
        c = int(x // TILE)
        r = int(y // TILE)
        if 0 <= r < self.height and 0 <= c < self.width:
            return bool(self.death_flat[r * self.width + c])
        return True

    def fall_hazard_info(self, x: float, y: float) -> tuple[int, int]:
        """Returns (dist_tiles, hazard_pts) where hazard_pts=255 means DEATH, 0 means safe solid."""
        c = int(x // TILE)
        r = int(y // TILE)
        if 0 <= r < self.height and 0 <= c < self.width:
            idx = r * self.width + c
            return self.fall_hazard_dist_flat[idx], self.fall_hazard_pts_flat[idx]
        return 0, 255

    def is_safe_tile(self, x: float, y: float) -> bool:
        c = int(x // TILE)
        r = int(y // TILE)
        if 0 <= r < self.height and 0 <= c < self.width:
            return bool(self.safe_flat[r * self.width + c])
        return False

    def escape_vector(self, x: float, y: float) -> tuple[int, int, int]:
        """Returns (dx, dy, dist_tiles) toward nearest safe-ground tile."""
        c = int(x // TILE)
        r = int(y // TILE)
        if 0 <= r < self.height and 0 <= c < self.width:
            idx = r * self.width + c
            return self.escape_dx_flat[idx], self.escape_dy_flat[idx], self.dist_safe_flat[idx]
        return (1 if x < self.center_x else -1), -1, 100
