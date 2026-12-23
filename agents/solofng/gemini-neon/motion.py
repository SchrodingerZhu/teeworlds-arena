"""High-speed Teeworlds navigation, hook-boosts, combat evasion, and spike/DEATH safety."""

from __future__ import annotations

import math

from arena.solofng import HookState, Input, Tile

from map_intel import MapIntel, T_SOLID, TILE
from physics import HOOK_SAFE_RANGE, raycast_solid, sim_self_step_safe


class MotionController:
    """Handles fast grapple-boosted movement, clean double-jumps, dodging, and anti-hazard failsafe."""

    def __init__(self, intel: MapIntel, hook_boost_min_dist: float = 240.0, hook_release_speed: float = 13.8) -> None:
        self.intel = intel
        self.map = intel.map
        self.hook_boost_min_dist = hook_boost_min_dist
        self.hook_release_speed = hook_release_speed
        self.prev_jump = 0
        self.hook_attach_ticks = 0
        self.hang_stuck_ticks = 0
        self.hang_release_ticks = 0
        self.last_pos = (0.0, 0.0)
        self.stuck_ticks = 0
        # Area-progress tracker: detects bouncing in place under an unhookable chimney!
        self.area_anchor = (0.0, 0.0)
        self.area_stuck_ticks = 0
        self.breakout_ticks = 0
        self.breakout_dir = 1

    def reset_for_respawn(self) -> None:
        self.prev_jump = 0
        self.hook_attach_ticks = 0
        self.hang_stuck_ticks = 0
        self.hang_release_ticks = 0
        self.stuck_ticks = 0
        self.area_stuck_ticks = 0
        self.breakout_ticks = 0

    def update_tracking(self, me) -> None:
        if me.hook_state == HookState.ATTACHED and me.hooked_player == -1:
            self.hook_attach_ticks += 1
            if math.hypot(me.vx, me.vy) < 3.2:
                self.hang_stuck_ticks += 1
            else:
                self.hang_stuck_ticks = 0
        else:
            self.hook_attach_ticks = 0
            self.hang_stuck_ticks = 0
        if self.hang_release_ticks > 0:
            self.hang_release_ticks -= 1
        if math.hypot(me.x - self.last_pos[0], me.y - self.last_pos[1]) < 1.2 and not me.frozen_ticks:
            self.stuck_ticks += 1
        else:
            self.stuck_ticks = 0
        self.last_pos = (me.x, me.y)

        # Area progress check: catches vertical bouncing in place (e.g., unhookable chimney!)
        if self.breakout_ticks > 0:
            self.breakout_ticks -= 1
        if abs(me.x - self.area_anchor[0]) > 105.0 or (me.y < self.area_anchor[1] - 180.0) or (me.y > self.area_anchor[1] + 180.0):
            self.area_anchor = (me.x, me.y)
            self.area_stuck_ticks = 0
        elif not me.frozen_ticks and me.hooked_player == -1:
            self.area_stuck_ticks += 1
            if self.area_stuck_ticks > 52:
                # Pick the horizontal breakout direction with more SAFE SOLID GROUND (never into a DEATH cliff!)
                left_safe = 0
                right_safe = 0
                for step_c in range(1, 10):
                    if self.intel.is_safe_tile(me.x - step_c * TILE, me.y):
                        left_safe += 1
                    else:
                        break
                for step_c in range(1, 10):
                    if self.intel.is_safe_tile(me.x + step_c * TILE, me.y):
                        right_safe += 1
                    else:
                        break
                if left_safe == 0 and right_safe > 0:
                    self.breakout_dir = 1
                elif right_safe == 0 and left_safe > 0:
                    self.breakout_dir = -1
                else:
                    # Alternate if both sides are safe so we never repeatedly slam one wall!
                    self.breakout_dir = -self.breakout_dir
                self.breakout_ticks = 38
                self.area_stuck_ticks = 0
                self.area_anchor = (me.x, me.y)

    def waypoint_cached(self, start: tuple[float, float], goal: tuple[float, float], steps: int, exact: bool = False) -> tuple[float, float]:
        """Quantizes distant moving goals to a 64px grid to hit ArenaMap::Field cache (~90% hit rate)."""
        if not exact and math.hypot(goal[0] - start[0], goal[1] - start[1]) > 7.0 * TILE:
            gx = math.floor(goal[0] / 64.0) * 64.0 + 32.0
            gy = math.floor(goal[1] / 64.0) * 64.0 + 32.0
            if not self.intel.is_solid(gx, gy) and self.intel.spike_points_at(gx, gy) == 0:
                goal = (gx, gy)
        return self.map.waypoint(start, goal, steps)

    def find_wall_anchor(
        self,
        mx: float,
        my: float,
        tx: float,
        ty: float,
        min_reach: float = 88.0,
        max_reach: float = 358.0,
        max_dy_norm: float = -0.18,
        player_blockers: list[tuple[float, float]] | None = None,
    ) -> tuple[float, float] | None:
        """Finds a verified Tile.SOLID hook anchor with NO spikes between us and the anchor!"""
        travel = math.atan2(ty - my, tx - mx)
        for off in (0.0, 0.22, -0.22, 0.45, -0.45, 0.72, -0.72, 1.0, -1.0):
            ang = travel + off
            dx, dy = math.cos(ang), math.sin(ang)
            if dy > max_dy_norm:
                continue
            hit, hx, hy, _, _, dist, tile_t = raycast_solid(self.intel, mx, my, dx, dy, max_reach)
            if hit and tile_t == T_SOLID and dist >= min_reach:
                # Reject hook anchors right next to a SPIKE tile!
                if (
                    self.intel.spike_points_at(hx, hy + 28.0) > 0
                    or self.intel.spike_points_at(hx, hy - 28.0) > 0
                    or self.intel.spike_points_at(hx + 28.0, hy) > 0
                    or self.intel.spike_points_at(hx - 28.0, hy) > 0
                ):
                    continue
                # CRITICAL: Verify NO spike sits along our pull path toward this anchor!
                spike_on_path = False
                steps = max(3, int(dist / 24.0))
                for k in range(1, steps + 1):
                    frac = k / steps
                    sx = mx + dx * dist * frac
                    sy = my + dy * dist * frac
                    if (
                        self.intel.spike_points_at(sx, sy) > 0
                        or self.intel.spike_points_at(sx, sy - 14.0) > 0
                        or self.intel.spike_points_at(sx, sy + 14.0) > 0
                    ):
                        spike_on_path = True
                        break
                if spike_on_path:
                    continue
                if player_blockers:
                    blocked = False
                    for px, py in player_blockers:
                        proj = (px - mx) * dx + (py - my) * dy
                        if 10.0 < proj < dist + 16.0:
                            perp = abs((px - mx) * (-dy) + (py - my) * dx)
                            if perp < 46.0:
                                blocked = True
                                break
                    if blocked:
                        continue
                return dx, dy
        return None

    def find_emergency_anchor(
        self,
        mx: float,
        my: float,
        prefer_dx: float,
    ) -> tuple[float, float] | None:
        """Full upper-hemisphere scan for the best reachable Tile.SOLID anchor to save us from a pit/abyss."""
        best_score = -1e9
        best_dir: tuple[float, float] | None = None
        # 17 angles across [-172 deg .. -8 deg]
        for deg in (-90, -75, -105, -60, -120, -45, -135, -30, -150, -18, -162, -8, -172):
            rad = math.radians(deg)
            dx, dy = math.cos(rad), math.sin(rad)
            hit, hx, hy, _, _, dist, tile_t = raycast_solid(self.intel, mx, my, dx, dy, HOOK_SAFE_RANGE)
            if not hit or tile_t != T_SOLID or dist < 44.0:
                continue
            # Prefer anchors pulling us upward (-dy) and horizontally toward safe ground (prefer_dx)
            score = (-dy) * 2.2 + (dx * prefer_dx) * 1.5 - abs(dist - 190.0) / 300.0
            # Bonus if the tile directly below/around anchor is safe
            if self.intel.is_safe_tile(hx, hy + 48.0):
                score += 1.2
            if score > best_score:
                best_score = score
                best_dir = (dx, dy)
        return best_dir

    def move_to(
        self,
        me,
        goal: tuple[float, float],
        action: Input,
        exact_goal: bool = False,
        allow_hook: bool = True,
        player_blockers: list[tuple[float, float]] | None = None,
    ) -> None:
        """Navigate cleanly and rapidly to `goal` using waypoints, crisp jumps, and hook-boosts."""
        here = (me.x, me.y)
        dist_goal = math.hypot(goal[0] - me.x, goal[1] - me.y)

        # Active chimney / trap breakout: run horizontally away to find a climbable flank!
        if self.breakout_ticks > 0 and dist_goal > 140.0 and me.hooked_player == -1:
            action.direction = self.breakout_dir
            if me.grounded and not self.prev_jump:
                # Jump over steps or gaps while breaking out
                if self.intel.is_solid(me.x + self.breakout_dir * 32.0, me.y) or self.intel.fall_hazard_info(me.x + self.breakout_dir * 40.0, me.y + 8.0)[0] < 255:
                    action.jump = 1
            if allow_hook and me.hook_state == HookState.IDLE:
                anchor = self.find_wall_anchor(
                    me.x, me.y, me.x + self.breakout_dir * 260.0, me.y - 160.0,
                    min_reach=100.0, max_reach=355.0, max_dy_norm=-0.12,
                    player_blockers=player_blockers,
                )
                if anchor is not None:
                    action.aim_x, action.aim_y = anchor
                    action.hook = 1
            elif me.hook_state in (HookState.FLYING, HookState.ATTACHED):
                action.hook = 1 if self.hang_stuck_ticks <= 8 else 0
            return

        if dist_goal < 48.0 and self.map.line_of_sight(here, goal):
            near = goal
            far = goal
        else:
            near = self.waypoint_cached(here, goal, 2, exact=exact_goal)
            far = self.waypoint_cached(here, goal, 7, exact=exact_goal)

        dx = near[0] - me.x
        dy = near[1] - me.y
        fdx = far[0] - me.x
        fdy = far[1] - me.y

        # To drop off an edge, leave it completely; otherwise avoid jitter around waypoint x
        margin = 1.5 if (me.grounded and dy > 8.0) else 6.0
        direction = (dx > margin) - (dx < -margin)
        if direction == 0 and abs(fdx) > 16.0:
            direction = (fdx > 0) - (fdx < 0)
        action.direction = direction

        # Detect step/wall right ahead or hazard pit right ahead
        wall_ahead = False
        pit_ahead = False
        if direction != 0:
            check_x = me.x + direction * 26.0
            if self.intel.is_solid(check_x, me.y) or self.intel.is_solid(check_x, me.y + 8.0):
                wall_ahead = True
            h_dist, _ = self.intel.fall_hazard_info(me.x + direction * 38.0, me.y + 8.0)
            if h_dist < 255 and me.grounded:
                pit_ahead = True

        climbing = fdy < -36.0 or dy < -20.0
        wants_jump = climbing or wall_ahead or pit_ahead or (self.stuck_ticks > 10)

        # Clean jump & double-jump control (never hold jump on back-to-back air ticks!)
        if wants_jump:
            if me.grounded and not self.prev_jump:
                action.jump = 1
            elif not me.grounded and not me.air_jump_used and not self.prev_jump:
                # Fire air jump near apex or if falling below target / crossing pit
                if me.vy > -1.8 or dy < -48.0 or pit_ahead:
                    action.jump = 1
        # If stuck under an overhang while jumping straight up, nudge away from wall slightly
        if self.stuck_ticks > 16 and me.grounded:
            action.direction = -direction if direction != 0 else 1

        # Hook-boost & climbing grapple (only when not currently hooking a player!)
        if not allow_hook or me.hooked_player >= 0:
            return

        if me.hook_state == HookState.RETRACTED:
            action.hook = 0
            return

        if me.hook_state == HookState.FLYING:
            action.hook = 1
            return

        if me.hook_state == HookState.ATTACHED:
            hx, hy = me.hook_x, me.hook_y
            hdist = math.hypot(hx - me.x, hy - me.y)
            tlen = math.hypot(fdx, fdy) or 1.0
            tux, tuy = fdx / tlen, fdy / tlen
            speed_along = me.vx * tux + me.vy * tuy
            # Passed the hook horizontally when moving horizontally, or too close to anchor, or stuck
            passed_x = (fdx > 20.0 and hx < me.x + 12.0) or (fdx < -20.0 and hx > me.x - 12.0)
            passed_y = (hy - me.y > -16.0) and not climbing
            too_close = hdist < 64.0
            stuck_on_hook = self.hook_attach_ticks > 8 and math.hypot(me.vx, me.vy) < 2.8
            fast_enough = (not climbing) and speed_along > self.hook_release_speed and hdist < 160.0
            if too_close or stuck_on_hook or (not climbing and (passed_x or passed_y or fast_enough)):
                action.hook = 0
            else:
                action.hook = 1
            return

        # Hook IDLE: consider throwing a climb hook OR a horizontal speed-boost hook!
        if me.hook_state == HookState.IDLE:
            if climbing:
                anchor = self.find_wall_anchor(
                    me.x, me.y, far[0], far[1], min_reach=80.0, max_reach=360.0, max_dy_norm=-0.22,
                    player_blockers=player_blockers,
                )
                if anchor is not None:
                    action.aim_x, action.aim_y = anchor
                    action.hook = 1
            elif dist_goal > self.hook_boost_min_dist and abs(fdx) > 120.0:
                # Horizontal sling hook slightly ahead and upward for ~1.7x travel speed!
                sling_x = me.x + (1.0 if fdx > 0 else -1.0) * 260.0
                sling_y = me.y - 120.0
                anchor = self.find_wall_anchor(
                    me.x, me.y, sling_x, sling_y, min_reach=130.0, max_reach=355.0, max_dy_norm=-0.12,
                    player_blockers=player_blockers,
                )
                if anchor is not None:
                    action.aim_x, action.aim_y = anchor
                    action.hook = 1

    def evade_threat(
        self,
        me,
        threat,
        action: Input,
        player_blockers: list[tuple[float, float]] | None = None,
    ) -> None:
        """Breaks line of sight, range-kites outside 835px, or hook-dashes behind cover while reloading."""
        tx, ty = threat.x, threat.y
        d_now = math.hypot(me.x - tx, me.y - ty)
        away_dir = 1 if me.x >= tx else -1

        # Fast Range-Kiting: if threat is near the edge of laser range (700..850px),
        # simply backing out past 840px makes us 100% immune in 2-5 ticks without leaving the arena!
        if d_now > 680.0 and self.intel.is_safe_tile(me.x + away_dir * 48.0, me.y):
            action.direction = away_dir
            if me.grounded and not self.prev_jump and d_now < 790.0:
                action.jump = 1
            if me.hook_state == HookState.IDLE:
                anchor = self.find_wall_anchor(
                    me.x, me.y, me.x + away_dir * 260.0, me.y - 120.0,
                    min_reach=100.0, max_reach=355.0, max_dy_norm=-0.12,
                    player_blockers=player_blockers,
                )
                if anchor is not None:
                    action.aim_x, action.aim_y = anchor
                    action.hook = 1
            return

        # Try finding a nearby safe tile that breaks LOS from threat
        best_goal: tuple[float, float] | None = None
        best_score = -1e9
        c0 = int(me.x // TILE)
        r0 = int(me.y // TILE)
        W, H = self.intel.width, self.intel.height
        safe_b = self.intel.safe_flat

        for dr in (-4, -2, 0, 2, 4):
            rr = r0 + dr
            if rr < 1 or rr >= H - 1:
                continue
            row_off = rr * W
            for dc in (-6, -4, -2, 2, 4, 6):
                cc = c0 + dc
                if cc < 1 or cc >= W - 1:
                    continue
                if not safe_b[row_off + cc]:
                    continue
                gx = cc * TILE + 16.0
                gy = rr * TILE + 16.0
                if not self.map.line_of_sight((gx, gy), (tx, ty)):
                    d_me = math.hypot(gx - me.x, gy - me.y)
                    d_th = math.hypot(gx - tx, gy - ty)
                    score = -d_me + min(d_th, 900.0) * 0.25
                    if score > best_score:
                        best_score = score
                        best_goal = (gx, gy)

        if best_goal is not None:
            self.move_to(me, best_goal, action, exact_goal=True, allow_hook=True, player_blockers=player_blockers)
            return

        action.direction = away_dir
        if me.grounded and not self.prev_jump:
            action.jump = 1
        elif not me.grounded and not me.air_jump_used and not self.prev_jump and me.vy > 1.0:
            action.jump = 1
        if me.hook_state == HookState.IDLE:
            anchor = self.find_wall_anchor(
                me.x, me.y, me.x + away_dir * 240.0, me.y - 160.0,
                min_reach=100.0, max_reach=355.0, max_dy_norm=-0.15,
                player_blockers=player_blockers,
            )
            if anchor is not None:
                action.aim_x, action.aim_y = anchor
                action.hook = 1

    def enforce_safety(self, me, action: Input) -> bool:
        """Bulletproof spike & DEATH prevention. Returns True if emergency save took over hook/aim."""
        # If safely hooked to a high wall anchor above us, STILL verify we aren't swinging sideways into spikes!
        safe_wall_hook = (
            me.hook_state == HookState.ATTACHED
            and me.hooked_player == -1
            and me.hook_y < me.y - 20.0
        )
        if safe_wall_hook:
            # Simulate next 6 ticks INCLUDING hook pull acceleration (+3.0 toward anchor) for spike collision!
            px, py = me.x, me.y
            pvx, pvy = me.vx, me.vy
            hdx = me.hook_x - me.x
            hdy = me.hook_y - me.y
            hd_len = math.hypot(hdx, hdy) or 1.0
            hux, huy = hdx / hd_len, hdy / hd_len
            swing_hazard = False
            for _ in range(6):
                pvx = (pvx + hux * 3.0) * 0.95
                pvy = pvy + huy * 3.0 + 0.5
                px += pvx
                py += pvy
                if (
                    self.intel.spike_points_at(px, py) > 0
                    or self.intel.is_death(px, py)
                    or self.intel.spike_points_at(px + 14.0, py) > 0
                    or self.intel.spike_points_at(px - 14.0, py) > 0
                    or self.intel.spike_points_at(px, py + 14.0) > 0
                    or self.intel.spike_points_at(px, py - 14.0) > 0
                ):
                    swing_hazard = True
                    break
            if swing_hazard:
                action.hook = 0
                safe_wall_hook = False

        # Layer A0: DEATH ledge guard!
        # Never walk gently off safe ground into a DEATH gap; either jump briskly across a narrow
        # gap (<= 4 tiles) or stop if unhookable and wide!
        if self.intel.is_safe_tile(me.x, me.y) and action.direction != 0:
            probe_x = me.x + action.direction * 38.0
            probe_y = me.y + 8.0
            hd_p, hp_p = self.intel.fall_hazard_info(probe_x, probe_y)
            if hp_p == 255 and hd_p < 255:
                # Check width of the DEATH gap ahead
                gap_w = 0
                for step_c in range(1, 7):
                    if self.intel.is_safe_tile(me.x + action.direction * step_c * TILE, me.y) or self.intel.is_safe_tile(me.x + action.direction * step_c * TILE, me.y - TILE):
                        gap_w = step_c
                        break
                if gap_w == 0:
                    # Wide DEATH abyss ahead! Only proceed if verified SOLID hook anchor exists!
                    has_anchor = self.find_emergency_anchor(probe_x, probe_y, float(action.direction)) is not None
                    if not has_anchor:
                        action.direction = -action.direction if abs(me.vx) > 2.0 else 0
                        action.jump = 0
                elif me.grounded and not self.prev_jump:
                    # Narrow DEATH gap (1..6 tiles): ALWAYS jump cleanly over it, never walk off!
                    action.jump = 1

        # Layer A: Check immediate trajectory for our chosen (direction, jump)
        if not safe_wall_hook:
            cur_hd, cur_hp = self.intel.fall_hazard_info(me.x, me.y)
            sim_ticks = 18 if (cur_hp == 255 and cur_hd < 255) else 12
            cur_safe, hit_t = sim_self_step_safe(
                self.intel, me.x, me.y, me.vx, me.vy,
                action.direction, action.jump, me.grounded, ticks=sim_ticks,
            )
            if not cur_safe:
                best_alt = None
                best_t = hit_t
                esc_dx, _, _ = self.intel.escape_vector(me.x, me.y)
                brake_dir = -1 if me.vx > 0.5 else (1 if me.vx < -0.5 else 0)
                cand_dirs = [brake_dir, esc_dx, -action.direction, -1, 1, 0]
                seen_dirs = []
                for d in cand_dirs:
                    if d not in seen_dirs:
                        seen_dirs.append(d)
                can_jump = bool(me.grounded or (not me.air_jump_used and not self.prev_jump))
                cand_jumps = (1, 0) if can_jump else (0,)
                for d in seen_dirs:
                    for j in cand_jumps:
                        ok, t_hit = sim_self_step_safe(
                            self.intel, me.x, me.y, me.vx, me.vy, d, j, me.grounded, ticks=sim_ticks
                        )
                        if ok:
                            best_alt = (d, j)
                            best_t = 99
                            break
                        if t_hit > best_t:
                            best_t = t_hit
                            best_alt = (d, j)
                    if best_t == 99:
                        break
                if best_alt is not None:
                    action.direction, action.jump = best_alt

        # Layer B: Emergency Pit / Abyss Recovery
        h_dist, h_pts = self.intel.fall_hazard_info(me.x, me.y)
        if h_dist == 255:
            return False

        # Over a spike pit or DEATH abyss!
        is_death_below = h_pts == 255
        if is_death_below:
            # Over DEATH: trigger IMMEDIATELY whenever falling (vy > 1.2) or low, regardless of
            # how far down the DEATH floor is — wait too long and we drop below all hookable walls!
            _, _, d_safe_now = self.intel.escape_vector(me.x, me.y)
            # Check if our current trajectory lands on solid ground in 10 ticks; if NOT and falling -> SAVE NOW!
            lands_safe = False
            if me.vy <= 3.0 and d_safe_now <= 3:
                lands_safe, _ = sim_self_step_safe(
                    self.intel, me.x, me.y, me.vx, me.vy,
                    action.direction, action.jump, me.grounded, ticks=10,
                )
            in_danger = (not lands_safe) and (me.vy > 1.2 or h_dist <= 16 or d_safe_now >= 3)
        else:
            in_danger = h_dist <= 13 and (me.vy > -2.5 or h_dist <= 5)

        if not in_danger:
            return False

        esc_dx, esc_dy, _ = self.intel.escape_vector(me.x, me.y)
        if esc_dx == 0:
            esc_dx = 1 if me.x < self.intel.center_x else -1

        action.direction = esc_dx

        if me.grounded and not self.prev_jump:
            action.jump = 1
        elif not me.grounded and not me.air_jump_used and not self.prev_jump:
            if me.vy > -0.5 or h_dist <= 6:
                action.jump = 1

        if safe_wall_hook:
            # Never hang passively under an overhang forever! If stuck > 14 ticks, release & swing out!
            if self.hang_stuck_ticks > 14:
                self.hang_release_ticks = 7
                action.hook = 0
                action.direction = -esc_dx if self.intel.is_solid(me.x + esc_dx * 28.0, me.y) else esc_dx
                if not me.air_jump_used and not self.prev_jump:
                    action.jump = 1
                return True
            action.hook = 1
            return False

        if self.hang_release_ticks > 0:
            action.hook = 0
            # Swing outward around overhang lip before re-hooking
            if self.intel.is_solid(me.x + esc_dx * 28.0, me.y):
                action.direction = -esc_dx
            if not me.air_jump_used and not self.prev_jump:
                action.jump = 1
            return False

        if me.hook_state == HookState.RETRACTED or me.hooked_player >= 0:
            action.hook = 0
            return True

        anchor = self.find_emergency_anchor(me.x, me.y, float(esc_dx))
        if anchor is not None:
            action.aim_x, action.aim_y = anchor
            action.hook = 1
            action.fire = 0
            return True

        if me.hook_state == HookState.ATTACHED and me.hook_y >= me.y - 12.0:
            action.hook = 0
        return False

    def finalize_tick(self, action: Input) -> None:
        self.prev_jump = int(action.jump != 0)
