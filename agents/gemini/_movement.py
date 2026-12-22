"""Pro-grade Teeworlds 0.7.5 movement: hook-slinging, overhang climbing, Tarzan pit-crossing,
zero-latency double-jump, combat micro-strafing, and stall-free navigation."""

from __future__ import annotations

import math
from dataclasses import dataclass

from arena import HookState, Input

from _geom import (
    TILE_DEATH,
    TILE_SOLID,
    TILE_UNHOOKABLE,
    MapGeometry,
    point_to_segment_dist_sq,
)
from _params import Params

HOOK_MAX_RANGE = 372.0
GRAVITY = 0.5

CLIMB_OFFSETS = (0.0, 0.18, -0.18, 0.38, -0.38, 0.62, -0.62, 0.90, -0.90)
SLING_ANGLES_RIGHT = (-0.92, -0.74, -0.58, -0.44, -0.32, -0.20, -0.10)
PIT_CROSS_ANGLES_RIGHT = (-1.15, -0.92, -0.72, -0.52, -0.34, -0.18, -1.40)
PIT_SAVE_ANGLES = (
    -1.57,
    -1.35,
    -1.79,
    -1.10,
    -2.04,
    -0.82,
    -2.32,
    -0.52,
    -2.62,
)


@dataclass
class PlayerMoveMemory:
    prev_jump: int = 0
    hook_attach_ticks: int = 0
    hook_stall_ticks: int = 0
    sling_cooldown: int = 0
    last_check_tick: int = 0
    last_check_x: float = 0.0
    last_check_y: float = 0.0
    unstuck_ticks: int = 0
    unstuck_dir: int = 1
    was_alive: bool = False


class MovementController:
    """High-speed Teeworlds movement controller with terrain hooking and hazard recovery."""

    def __init__(self, geom: MapGeometry, params: Params):
        self.geom = geom
        self.params = params
        self.mem: dict[int, PlayerMoveMemory] = {}

    def _get_mem(self, pid: int, me, tick: int) -> PlayerMoveMemory:
        m = self.mem.get(pid)
        if m is None:
            m = PlayerMoveMemory(
                last_check_tick=tick, last_check_x=me.x, last_check_y=me.y, was_alive=True
            )
            self.mem[pid] = m
        elif not m.was_alive:
            m.prev_jump = 0
            m.hook_attach_ticks = 0
            m.hook_stall_ticks = 0
            m.sling_cooldown = 0
            m.last_check_tick = tick
            m.last_check_x = me.x
            m.last_check_y = me.y
            m.unstuck_ticks = 0
            m.was_alive = True
        return m

    def mark_dead(self, pid: int) -> None:
        m = self.mem.get(pid)
        if m is not None:
            m.was_alive = False
            m.prev_jump = 0
            m.hook_attach_ticks = 0
            m.hook_stall_ticks = 0
            m.sling_cooldown = 0
            m.unstuck_ticks = 0

    def compute(
        self,
        state,
        players,
        enemies,
        me,
        goal: tuple[float, float],
        dodge_dir: int,
        dodge_jump: bool,
        allow_terrain_hook: bool,
        goal_is_flag: bool,
        action: Input,
    ) -> tuple[bool, bool]:
        geom = self.geom
        mem = self._get_mem(me.id, me, state.tick)
        if mem.sling_cooldown > 0:
            mem.sling_cooldown -= 1

        here = (me.x, me.y)
        goal_dist = geom.distance(here, goal)
        euclid_goal = math.hypot(goal[0] - me.x, goal[1] - me.y)

        # Stuck detector
        if goal_dist > 3.5:
            if state.tick - mem.last_check_tick >= 22:
                moved = math.hypot(me.x - mem.last_check_x, me.y - mem.last_check_y)
                if moved < 26.0:
                    mem.unstuck_ticks = 16
                    left_wall = geom.is_solid(me.x - 28.0, me.y)
                    right_wall = geom.is_solid(me.x + 28.0, me.y)
                    if left_wall and not right_wall:
                        mem.unstuck_dir = 1
                    elif right_wall and not left_wall:
                        mem.unstuck_dir = -1
                    else:
                        mem.unstuck_dir = -mem.unstuck_dir
                mem.last_check_tick = state.tick
                mem.last_check_x = me.x
                mem.last_check_y = me.y
        else:
            mem.last_check_tick = state.tick
            mem.last_check_x = me.x
            mem.last_check_y = me.y
            mem.unstuck_ticks = 0

        if euclid_goal < 140.0 and geom.map.line_of_sight(here, goal):
            wp2 = goal
            wp5 = goal
            wp9 = goal
            wp13 = goal
        else:
            wp2 = geom.waypoint(here, goal, 2)
            wp5 = geom.waypoint(here, goal, 5)
            wp9 = geom.waypoint(here, goal, 9)
            wp13 = geom.waypoint(here, goal, 13)

        dx2 = wp2[0] - me.x
        dy2 = wp2[1] - me.y
        dx5 = wp5[0] - me.x
        dy5 = wp5[1] - me.y
        dx9 = wp9[0] - me.x
        dy9 = wp9[1] - me.y

        # Movement regime classification
        want_drop = dy2 > 22.0 or (dy5 > 48.0 and dy2 > 8.0)

        # Distinguish safe high-altitude drop over pit vs Tarzan pit-crossing vs imminent death!
        pit_now = geom.is_pit_below(me.x, me.y)
        death_clearance = (geom.floor_y_at(me.x, me.y) - me.y) if pit_now else 9999.0
        pit_ahead = self._predicts_death_pit(me.x, me.y, me.vx, me.vy)
        # Only engage Tarzan pit-crossing when actually down near pit height OR falling fast without wanting to drop!
        crossing_pit = (
            pit_now
            and not me.grounded
            and (death_clearance < 340.0 or (not want_drop and me.vy > 2.5))
        )
        emergency_pit = pit_ahead or (
            pit_now
            and not me.grounded
            and (death_clearance < 165.0 or (me.vy > 6.5 and death_clearance < 270.0))
        )

        ceil_clear = geom.ceil_clearance_tiles(me.x, me.y)
        # If under a roof/platform and the immediate path (wp2) goes sideways to clear it,
        # walk out from under the overhang BEFORE jumping/hooking upward!
        clearing_roof = (
            bool(me.grounded)
            and ceil_clear <= 2
            and abs(dx2) > 28.0
            and dy2 >= -12.0
            and (dy5 < -32.0 or dy9 < -52.0)
        )
        near_goal_at_height = goal_dist < 8.5 and me.y <= goal[1] + 24.0
        need_climb = (
            not want_drop
            and not clearing_roof
            and not near_goal_at_height
            and (dy5 < -32.0 or dy9 < -52.0 or (dy2 < -20.0 and not me.grounded))
        )
        under_overhang = need_climb and ceil_clear <= 2 and abs(dx5) > 20.0

        # Base horizontal direction
        combat_weave_jump = False
        if euclid_goal < 24.0:
            # Combat micro-strafing when holding position under fire (never stand still as a target!)
            direction = 0
            if not goal_is_flag and enemies:
                near_vis = any(
                    math.hypot(e.x - me.x, e.y - me.y) < 520.0
                    and geom.map.line_of_sight(here, (e.x, e.y))
                    for e in enemies
                )
                if near_vis:
                    phase = (state.tick // 18 + me.id) % 2
                    cand_dir = 1 if phase == 0 else -1
                    # Stay within 64u of goal and away from pits
                    if (
                        abs((me.x + cand_dir * 28.0) - goal[0]) < 64.0
                        and not geom.is_pit_below(me.x + cand_dir * 38.0, me.y)
                    ):
                        direction = cand_dir
                    if (state.tick + me.id * 7) % 37 == 0 and me.grounded:
                        combat_weave_jump = True
        elif want_drop and abs(dx2) <= 44.0:
            direction = (dx2 > 8.0) - (dx2 < -8.0)
        elif abs(dx2) < 10.0 and abs(dx5) > 18.0:
            direction = 1 if dx5 > 0.0 else -1
        else:
            direction = (dx2 > 5.0) - (dx2 < -5.0)

        if direction == 0 and not me.grounded and abs(dx9) > 48.0 and not want_drop:
            if (dx9 > 0.0 and me.vx > 5.5) or (dx9 < 0.0 and me.vx < -5.5):
                direction = 1 if dx9 > 0.0 else -1

        if dodge_dir != 0 and not emergency_pit and not (goal_is_flag and goal_dist < 9.0):
            if not geom.is_pit_below(me.x + dodge_dir * 42.0, me.y):
                direction = dodge_dir

        if mem.unstuck_ticks > 0:
            mem.unstuck_ticks -= 1
            if not emergency_pit and not crossing_pit:
                direction = mem.unstuck_dir

        if emergency_pit and death_clearance < 135.0:
            safe_dir = self._safe_direction_from_pit(me.x, me.y, dx9)
            if safe_dir != 0:
                direction = safe_dir

        action.direction = direction

        # ------------------------------------------------------------------
        # JUMP & DOUBLE-JUMP CONTROL
        # ------------------------------------------------------------------
        want_jump = False
        if emergency_pit:
            if me.grounded or (not me.air_jump_used and me.vy > -1.5):
                want_jump = True
        elif dodge_jump and not (goal_is_flag and goal_dist < 6.0 and me.y < goal[1]):
            if me.grounded or (not me.air_jump_used and me.vy > -4.0):
                want_jump = True
        elif combat_weave_jump:
            want_jump = True
        elif not want_drop:
            wall_in_front = direction != 0 and (
                geom.is_solid(me.x + direction * 24.0, me.y + 4.0)
                or geom.is_solid(me.x + direction * 34.0, me.y + 10.0)
            )
            pit_in_front = (
                geom.has_death
                and direction != 0
                and me.grounded
                and geom.is_pit_below(me.x + direction * 44.0, me.y + 12.0)
                and dy5 <= 40.0
            )
            gap_in_front = (
                direction != 0
                and me.grounded
                and not geom.is_solid(me.x + direction * 36.0, me.y + 34.0)
                and dy5 <= 16.0
                and dy2 <= 10.0
                and abs(dx5) > 52.0
            )
            ledge_lip = (
                direction != 0
                and not me.grounded
                and geom.is_solid(me.x + direction * 24.0, me.y + 12.0)
                and not geom.is_solid(me.x + direction * 24.0, me.y - 24.0)
            )
            if me.grounded:
                stalled_step = (
                    direction != 0
                    and abs(me.vx) < 1.8
                    and euclid_goal > 44.0
                    and dy2 <= 10.0
                )
                if (
                    dy2 < -18.0
                    or (need_climb and not under_overhang)
                    or wall_in_front
                    or pit_in_front
                    or gap_in_front
                    or stalled_step
                    or mem.unstuck_ticks > 10
                ):
                    want_jump = True
            elif not me.air_jump_used:
                if me.vy > -1.5 and (
                    dy2 < -18.0
                    or (need_climb and me.hook_state != HookState.ATTACHED)
                    or (crossing_pit and me.vy > 3.0 and me.hook_state != HookState.ATTACHED)
                    or ledge_lip
                    or (wall_in_front and dy5 < 10.0)
                    or mem.unstuck_ticks == 8
                ):
                    want_jump = True

        action.jump = 1 if (want_jump and mem.prev_jump == 0) else 0

        action.aim_x = wp9[0] - me.x
        action.aim_y = wp9[1] - me.y

        # ------------------------------------------------------------------
        # TERRAIN HOOK CONTROL
        # ------------------------------------------------------------------
        launched_terrain_hook = False
        h_state = me.hook_state

        if h_state == HookState.ATTACHED and me.hooked_player >= 0:
            mem.hook_attach_ticks += 1
        elif h_state == HookState.RETRACTED:
            action.hook = 0
            mem.hook_attach_ticks = 0
            mem.hook_stall_ticks = 0
        elif h_state == HookState.FLYING:
            action.hook = 1
            mem.hook_attach_ticks = 0
            mem.hook_stall_ticks = 0
        elif h_state == HookState.ATTACHED:
            mem.hook_attach_ticks += 1
            hx = me.hook_x - me.x
            hy = me.hook_y - me.y
            hd = math.hypot(hx, hy)

            speed = math.hypot(me.vx, me.vy)
            if speed < 3.0 and hd > 52.0:
                mem.hook_stall_ticks += 1
            else:
                mem.hook_stall_ticks = 0

            t_ref_x = dx9 if goal_dist > 4.0 else dx5
            t_ref_y = dy9 if goal_dist > 4.0 else dy5
            t_len = math.hypot(t_ref_x, t_ref_y)
            if t_len > 1e-3:
                tx, ty = t_ref_x / t_len, t_ref_y / t_len
            else:
                tx, ty = float(direction), 0.0

            align = (hx * tx + hy * ty) / max(hd, 1.0)
            vel_along = me.vx * tx + me.vy * ty

            keep_hook = False
            if mem.hook_stall_ticks >= 5 and not emergency_pit:
                keep_hook = False
                mem.sling_cooldown = 12
            elif emergency_pit:
                keep_hook = hy < 15.0 and hd > 44.0 and mem.hook_attach_ticks < 45
            elif crossing_pit:
                keep_hook = hd > 54.0 and align > 0.15 and mem.hook_attach_ticks < 28
            elif want_drop:
                keep_hook = False
            elif mem.hook_attach_ticks > 36:
                keep_hook = False
            elif need_climb:
                wedged_ceil = (
                    ceil_clear == 0
                    and me.vy >= -0.4
                    and mem.hook_attach_ticks > 5
                    and abs(hx) < 56.0
                )
                keep_hook = not wedged_ceil and hd > 52.0 and (hy < -18.0 or align > 0.35)
            else:
                keep_hook = (
                    hd > 64.0
                    and align > 0.25
                    and (vel_along < self.params.sling_release_speed or align > 0.62)
                    and mem.hook_attach_ticks < 22
                )

            action.hook = 1 if keep_hook else 0
            if not keep_hook:
                mem.hook_attach_ticks = 0
                mem.hook_stall_ticks = 0
        else:
            mem.hook_attach_ticks = 0
            mem.hook_stall_ticks = 0
            if allow_terrain_hook or emergency_pit or crossing_pit:
                anchor = None
                if emergency_pit:
                    anchor = self._find_pit_recovery_anchor(me, players, dx9)
                elif crossing_pit and (me.vy > -0.5 or death_clearance < 250.0):
                    # Use wp2/wp5 horizontal direction when wp9 is directly above an island!
                    ref_dx = dx5 if abs(dx9) < 64.0 else dx9
                    cur_dir = 1 if ref_dx >= 0.0 else -1
                    anchor = self._find_pit_crossing_anchor(me, players, wp9, cur_dir)
                elif need_climb or mem.unstuck_ticks > 8:
                    anchor = self._find_climb_anchor(
                        me, players, wp5, wp9, under_overhang, ceil_clear
                    )
                elif (
                    not want_drop
                    and mem.sling_cooldown == 0
                    and goal_dist > 7.0
                    and abs(dx9) > 96.0
                    and abs(dy2) < 36.0
                    and abs(dy5) < 62.0
                    and geom.map.line_of_sight(here, wp2)
                ):
                    cur_dir = 1 if dx9 >= 0.0 else -1
                    if me.vx * cur_dir < self.params.sling_trigger_speed:
                        anchor = self._find_sling_anchor(me, players, wp9, wp13, cur_dir)

                if anchor is not None:
                    action.aim_x, action.aim_y = anchor
                    action.hook = 1
                    launched_terrain_hook = True

        mem.prev_jump = action.jump
        return launched_terrain_hook, emergency_pit

    def _predicts_death_pit(self, x: float, y: float, vx: float, vy: float) -> bool:
        geom = self.geom
        if not geom.has_death:
            return False
        px, py, pvx, pvy = x, y, vx, vy
        for _ in range(14):
            pvy += GRAVITY
            px += pvx
            py += pvy
            t = geom.tile_at(px, py)
            if t == TILE_DEATH:
                return True
            if t == TILE_SOLID or t == TILE_UNHOOKABLE:
                return False
        return False

    def _safe_direction_from_pit(self, x: float, y: float, prefer_dx: float) -> int:
        geom = self.geom
        for step in range(1, 14):
            off = step * 32.0
            left_safe = not geom.is_pit_below(x - off, y)
            right_safe = not geom.is_pit_below(x + off, y)
            if left_safe and right_safe:
                return 1 if prefer_dx >= 0.0 else -1
            if left_safe:
                return -1
            if right_safe:
                return 1
        return 1 if prefer_dx >= 0.0 else -1

    def _teammate_on_hook_ray(self, me, players, x1: float, y1: float) -> bool:
        mx, my = me.x, me.y
        my_team = me.team
        my_id = me.id
        for p in players:
            if p.id == my_id or not p.alive or p.team != my_team:
                continue
            d2, t = point_to_segment_dist_sq(mx, my, x1, y1, p.x, p.y)
            if 0.05 < t < 0.98 and d2 < 961.0:
                return True
        return False

    def _find_pit_crossing_anchor(
        self, me, players, wp9: tuple[float, float], cur_dir: int
    ) -> tuple[float, float] | None:
        geom = self.geom
        best = None
        best_score = -1e9
        for raw_ang in PIT_CROSS_ANGLES_RIGHT:
            dx = math.cos(raw_ang) * cur_dir
            dy = math.sin(raw_ang)
            dist, hx, hy, tile, _, _ = geom.raycast(me.x, me.y, dx, dy, HOOK_MAX_RANGE)
            if tile != TILE_SOLID or dist < 64.0:
                continue
            if self._teammate_on_hook_ray(me, players, hx, hy):
                continue
            score = (dx * cur_dir) * 55.0 - dy * 35.0 + min(dist, 320.0) * 0.06
            if not geom.is_pit_below(hx, hy):
                score += 18.0
            if score > best_score:
                best_score = score
                best = (dx, dy)
        return best

    def _find_pit_recovery_anchor(
        self, me, players, prefer_dx: float
    ) -> tuple[float, float] | None:
        geom = self.geom
        best = None
        best_score = -1e9
        pref_sign = 1.0 if prefer_dx >= 0.0 else -1.0
        for ang in PIT_SAVE_ANGLES:
            dx = math.cos(ang)
            dy = math.sin(ang)
            dist, hx, hy, tile, _, _ = geom.raycast(me.x, me.y, dx, dy, HOOK_MAX_RANGE)
            if tile != TILE_SOLID or dist < 48.0:
                continue
            if self._teammate_on_hook_ray(me, players, hx, hy):
                continue
            safe_bonus = 24.0 if not geom.is_pit_below(hx, hy) else 0.0
            score = -dy * 45.0 + (dx * pref_sign) * 28.0 + safe_bonus - abs(dist - 230.0) * 0.04
            if score > best_score:
                best_score = score
                best = (dx, dy)
        return best

    def _find_climb_anchor(
        self,
        me,
        players,
        wp5: tuple[float, float],
        wp9: tuple[float, float],
        under_overhang: bool,
        ceil_clear: int,
    ) -> tuple[float, float] | None:
        geom = self.geom
        tx = wp5[0] - me.x
        ty = wp5[1] - me.y
        tx9 = wp9[0] - me.x
        ty9 = wp9[1] - me.y

        base_ang = math.atan2(ty, tx) if under_overhang else math.atan2(ty9, tx9)
        t_len = math.hypot(tx9, ty9)
        if t_len > 1e-3:
            ux, uy = tx9 / t_len, ty9 / t_len
        else:
            ux, uy = 0.0, -1.0

        best = None
        best_score = -1e9
        for off in CLIMB_OFFSETS:
            ang = base_ang + off
            dx = math.cos(ang)
            dy = math.sin(ang)
            if dy > -0.20:
                continue
            dist, hx, hy, tile, nx, ny = geom.raycast(me.x, me.y, dx, dy, HOOK_MAX_RANGE)
            if tile != TILE_SOLID or dist < 76.0:
                continue
            if self._teammate_on_hook_ray(me, players, hx, hy):
                continue

            align = dx * ux + dy * uy
            if align < 0.22:
                continue

            score = align * 65.0 - dy * 22.0 - abs(off) * 12.0
            if ceil_clear <= 2 and ny > 0.5 and abs(hx - me.x) < 60.0:
                score -= 75.0
            if 130.0 <= dist <= 340.0:
                score += 12.0
            if math.hypot(wp9[0] - hx, wp9[1] - hy) < t_len:
                score += 14.0
            if score > best_score:
                best_score = score
                best = (dx, dy)

        return best if best_score > self.params.climb_min_score else None

    def _find_sling_anchor(
        self,
        me,
        players,
        wp9: tuple[float, float],
        wp13: tuple[float, float],
        cur_dir: int,
    ) -> tuple[float, float] | None:
        geom = self.geom
        tx = wp13[0] - me.x
        ty = wp13[1] - me.y
        t_len = math.hypot(tx, ty)
        if t_len < 130.0:
            return None
        ux, uy = tx / t_len, ty / t_len

        best = None
        best_score = -1e9
        for raw_ang in SLING_ANGLES_RIGHT:
            dx = math.cos(raw_ang) * cur_dir
            dy = math.sin(raw_ang)
            dist, hx, hy, tile, nx, ny = geom.raycast(me.x, me.y, dx, dy, HOOK_MAX_RANGE)
            if tile != TILE_SOLID or dist < 155.0:
                continue
            if dx * cur_dir < 0.52:
                continue
            if self._teammate_on_hook_ray(me, players, hx, hy):
                continue
            align = dx * ux + dy * uy
            if align < 0.52:
                continue
            score = align * 58.0 + (dist / HOOK_MAX_RANGE) * 20.0
            if ny > 0.5:
                score += 14.0
            elif hy > me.y - 44.0:
                score -= 30.0
            if score > best_score:
                best_score = score
                best = (dx, dy)

        return best if best_score > self.params.sling_min_score else None
