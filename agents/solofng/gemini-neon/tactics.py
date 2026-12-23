"""Elite solofng combat, kill-steal, gravity-aware ballistic sacrifice, and threat-management brain."""

from __future__ import annotations

import math

from arena.solofng import HookState, Input, Weapon

from map_intel import MapIntel, SpikeCluster, TILE
from motion import MotionController
from physics import (
    HAMMER_RANGE,
    HOOK_SAFE_RANGE,
    LASER_MAX_HIT_DIST,
    eval_hammer_shot,
    eval_hammer_shot_arc,
    find_bounce_laser_aim,
    find_clear_laser_aim,
    sim_frozen_ballistic,
)
from policy import TacticalPolicy


class TacticsEngine:
    """Orchestrates shooting, bank-shots, kill-steals, gravity-aware sacrifices, and cover."""

    def __init__(
        self,
        player_id: int,
        num_players: int,
        intel: MapIntel,
        motion: MotionController,
        policy: TacticalPolicy,
    ) -> None:
        self.player_id = player_id
        self.num_players = num_players
        self.intel = intel
        self.map = intel.map
        self.motion = motion
        self.policy = policy
        self.p = policy.params

        # Hysteresis & anti-deadlock state
        self.committed_plan: dict[int, tuple[int, int]] = {}  # victim_id -> (tier, ceiling_cluster_id)
        self.drag_victim_id: int = -1
        self.drag_ticks: int = 0
        self.drag_best_cost: int = 65535
        self.drag_cooldown_until: int = 0
        # Anti-stall tracker: detects standing next to a victim without moving them!
        self.stall_victim_id: int = -1
        self.stall_anchor: tuple[float, float] = (0.0, 0.0)
        self.stall_ticks: int = 0

    def choose_spike_plan(
        self,
        victim,
        me_dist_tiles: float,
        armed_threats_near: int,
        greed_mode: int = 1,
    ) -> tuple[int, tuple[float, float, int] | None, float, int]:
        """Selects the optimal sacrifice plan for `victim` in O(1) using frozen-tee Dijkstra fields
        PLUS O(1) direct-overhead ceiling-spike grid!

        Returns (tier, overhead_target_or_None, est_carry_sec, goal_pts).
          - If overhead_target is (tx, ty, pts): execute Double-Jump Hook-Sling straight up!
          - Else: follow precomputed frozen-tee flow field `tier`.
        """
        vx, vy = victim.x, victim.y
        rem_sec = victim.frozen_ticks / 50.0
        p = self.p

        if self.num_players == 2:
            greed = p["spike_greed_1v1"]
            crowd_pen = 0.0
        elif self.num_players <= 4:
            greed = 1.05
            crowd_pen = 0.25
        else:
            greed = p["spike_tempo_crowd"]
            crowd_pen = 0.60

        tier_cap = 46.0
        if greed_mode == 0:
            greed = 0.72
            tier_cap = 34.0
        elif greed_mode == 2:
            greed = 1.48
            tier_cap = 60.0

        prev_tier, prev_is_ceil = self.committed_plan.get(victim.id, (-1, 0))
        best_val = -1e9
        best_plan: tuple[int, tuple[float, float, int] | None, float, int] = (-1, None, 999.0, 0)

        # 1. Evaluate precomputed gravity-aware frozen-tee transport tiers (O(1) each!)
        fast_any_cost = self.intel.frozen_cost_at(0, vx, vy)[0] / 10.0
        for tier in self.intel.frozen_dist:
            cost_x10, gpts = self.intel.frozen_cost_at(tier, vx, vy)
            if cost_x10 >= 65000 or gpts <= 0:
                continue
            cost_tiles = cost_x10 / 10.0
            est_carry = cost_tiles * 0.135
            est_total = me_dist_tiles * 0.08 + est_carry
            if est_total > rem_sec - 0.45:
                continue
            if tier > 0 and cost_tiles > tier_cap and fast_any_cost < 26.0:
                continue
            pts_eff = (gpts ** greed) if greed != 1.0 else float(gpts)
            val = (pts_eff * p["spike_pt_weight"]) / (est_total + p["spike_time_bias"] + armed_threats_near * crowd_pen)
            if prev_is_ceil == 0 and tier == prev_tier:
                val *= 1.25

            if val > best_val:
                best_val = val
                best_plan = (tier, None, est_carry, gpts)

        # 2. O(1) DIRECT OVERHEAD CEILING SPIKE LOOKUP (~0.5s instant Double-Jump Hook-Sling kill!)
        oh_tx, oh_ty, oh_pts = self.intel.overhead_spike_at(vx, vy)
        if oh_pts > 0:
            dx_px = abs(oh_tx - vx)
            est_carry = 0.65 + dx_px / 220.0
            est_total = me_dist_tiles * 0.08 + est_carry
            if est_total <= rem_sec - 0.15:
                pts_eff = (oh_pts ** greed) if greed != 1.0 else float(oh_pts)
                val = (pts_eff * p["spike_pt_weight"]) / (est_total + p["spike_time_bias"] + armed_threats_near * crowd_pen)
                if prev_is_ceil == 1:
                    val *= 1.25
                if val > best_val:
                    best_val = val
                    best_plan = (0, (oh_tx, oh_ty, oh_pts), est_carry, oh_pts)

        # 3. In 1v1 (or when all enemies are frozen), never abandon a victim with > 30t left!
        if best_plan[0] == -1 and victim.frozen_ticks > 30 and self.num_players == 2:
            cost_x10, gpts = self.intel.frozen_cost_at(0, vx, vy)
            if cost_x10 < 65000 and gpts > 0:
                best_plan = (0, None, (cost_x10 / 10.0) * 0.12, gpts)

        if best_plan[0] != -1:
            self.committed_plan[victim.id] = (best_plan[0], 1 if best_plan[1] is not None else 0)
        return best_plan

    def find_best_laser_shot(
        self,
        me,
        enemies: list,
        frozen_enemies: list,
        leader_score: int,
        allow_bounce: bool = True,
        focus_mode: int = 0,
    ) -> tuple[float, float, float, int, bool] | None:
        """Finds the best direct or 1-bounce laser shot."""
        if me.reload_ticks[Weapon.LASER] > 0:
            return None

        mx, my = me.x, me.y
        p = self.p
        frozen_blockers = [(f.x, f.y) for f in frozen_enemies]

        best_direct: tuple[float, float, float, int, bool] | None = None
        unfrozen = [e for e in enemies if not e.frozen_ticks]

        for e in unfrozen:
            dist = math.hypot(e.x - mx, e.y - my)
            if dist > LASER_MAX_HIT_DIST:
                continue

            aim = find_clear_laser_aim(self.intel, mx, my, e.x, e.y, frozen_blockers)
            if aim is None:
                continue

            prio = 2.0 + (1.0 - dist / LASER_MAX_HIT_DIST) * p["shot_dist_w"]

            armed = e.reload_ticks[Weapon.LASER] <= 6
            if armed:
                prio += p["shot_armed_threat_w"]
            elif e.reload_ticks[Weapon.LASER] <= 18:
                prio += p["shot_armed_threat_w"] * 0.45

            # Enemy airborne/over a SPIKE -> INSTANT FREE SPIKE KILL!
            h_dist, h_pts = self.intel.fall_hazard_info(e.x, e.y)
            if h_dist < 255 and 0 < h_pts < 255:
                prio += p["shot_over_spike_w"] * (h_pts / 3.0)

            is_carrier = e.hooked_player >= 0
            anti_steal_threat = False
            if frozen_enemies:
                for fv in frozen_enemies:
                    dfv = math.hypot(e.x - fv.x, e.y - fv.y)
                    if dfv < 240.0:
                        is_carrier = True
                    # Anti-steal guard: enemy within hook range of OUR moving frozen victim near spikes!
                    if fv.last_touched_by == self.player_id and dfv < 390.0 and (abs(fv.vx) > 2.5 or abs(fv.vy) > 2.5):
                        anti_steal_threat = True
            if is_carrier:
                prio += p["shot_carrier_w"]
            if anti_steal_threat:
                prio += p["shot_carrier_w"] * 1.45

            is_leader = e.score >= leader_score and leader_score > 0
            if is_leader:
                prio += p["shot_leader_w"]

            # Neural focus head modulation
            if focus_mode == 1:
                if is_carrier or anti_steal_threat:
                    prio += 3.5
            elif focus_mode == 2:
                if is_leader:
                    prio += 2.5
                prio += (1.0 - dist / LASER_MAX_HIT_DIST) * 1.4

            if best_direct is None or prio > best_direct[2]:
                best_direct = (aim[0], aim[1], prio, e.id, False)

        if best_direct is not None:
            return best_direct

        if not allow_bounce or not unfrozen:
            return None

        close_unfrozen = sorted(
            (e for e in unfrozen if math.hypot(e.x - mx, e.y - my) < 760.0),
            key=lambda e: math.hypot(e.x - mx, e.y - my),
        )[:4]
        mx_f, my_f = mx + me.vx * 5.0, my + me.vy * 5.0
        for e in close_unfrozen:
            spd = math.hypot(e.vx, e.vy)
            e_armed = e.reload_ticks[Weapon.LASER] <= 14
            # Never waste our 40-tick laser reload on a low-odds speculative 8-tick bank shot
            # against an armed opponent who is moving fast or about to step into direct LOS!
            if e_armed:
                if spd > 6.5:
                    continue
                ex_f, ey_f = e.x + e.vx * 5.0, e.y + e.vy * 5.0
                if (
                    self.map.line_of_sight((mx_f, my_f), (ex_f, ey_f))
                    or self.map.line_of_sight((mx, my), (ex_f, ey_f))
                    or self.map.line_of_sight((mx_f, my_f), (e.x, e.y))
                ):
                    continue
            elif spd > 11.5:
                continue
            b_aim = find_bounce_laser_aim(
                self.intel, mx, my, e.x, e.y, e.vx, e.vy, e.grounded, frozen_blockers
            )
            if b_aim is not None:
                return (b_aim[0], b_aim[1], 3.8, e.id, True)

        return None

    def find_hot_steal_or_rescue(
        self,
        me,
        frozen_enemies: list,
    ) -> tuple[object | None, str, int]:
        """Detects instant kill-steals (victim flying into spike) and SAFE anti-DEATH rescues."""
        best_steal = None
        best_steal_pts = 0
        best_rescue = None
        best_rescue_d = 1e9

        mx, my = me.x, me.y
        me_is_safe = self.intel.is_safe_tile(mx, my)

        for fv in frozen_enemies:
            d = math.hypot(fv.x - mx, fv.y - my)
            moving = abs(fv.vx) > 0.35 or abs(fv.vy) > 0.35 or not fv.grounded
            if moving:
                out, pts, hit_t, _, _ = sim_frozen_ballistic(
                    self.intel, fv.x, fv.y, fv.vx, fv.vy, min(44, fv.frozen_ticks)
                )
                if out == 1 and fv.last_touched_by != self.player_id:
                    hook_time = int(d / 80.0) + 1
                    if d <= self.p["hot_steal_dist"] and hook_time <= hit_t + 1 and self.map.line_of_sight((mx, my), (fv.x, fv.y)):
                        if pts > best_steal_pts:
                            best_steal_pts = pts
                            best_steal = fv
                    elif d <= HAMMER_RANGE and me.reload_ticks[Weapon.HAMMER] == 0:
                        if pts > best_steal_pts:
                            best_steal_pts = pts
                            best_steal = fv
                elif out == 2 and me_is_safe and my < fv.y + 32.0 and d <= HOOK_SAFE_RANGE and fv.frozen_ticks > 80:
                    if fv.last_touched_by == self.player_id and self.map.line_of_sight((mx, my), (fv.x, fv.y)):
                        if d < best_rescue_d:
                            best_rescue_d = d
                            best_rescue = fv
            # Vulture tap-steal: if a frozen victim credited to SOMEONE ELSE is right next to a spike
            # (cost <= 55) and within hook range with LOS, tap-hook them to claim last_touched_by!
            if (
                best_steal is None
                and fv.last_touched_by != self.player_id
                and fv.last_touched_by >= 0
                and d <= self.p["hot_steal_dist"]
                and me.hook_state == HookState.IDLE
            ):
                fc, gpts = self.intel.frozen_cost_at(0, fv.x, fv.y)
                if fc <= 55 and gpts > 0 and self.map.line_of_sight((mx, my), (fv.x, fv.y)):
                    best_steal = fv
                    best_steal_pts = gpts

        if best_steal is not None:
            return best_steal, "STEAL", best_steal_pts
        if best_rescue is not None:
            return best_rescue, "RESCUE", 0
        return None, "", 0

    def choose_sacrifice_target(
        self,
        me,
        frozen_enemies: list,
        unfrozen_enemies: list,
        greed_mode: int = 1,
        carry_time_bonus: float = 0.0,
    ) -> tuple[object | None, tuple[int, SpikeCluster | None, float, int] | None, float]:
        """Selects the best (frozen_victim, spike_plan) pair."""
        if not frozen_enemies:
            return None, None, -1e9

        mx, my = me.x, me.y
        p = self.p
        best_v = None
        best_plan = None
        best_score = -1e9

        for fv in frozen_enemies:
            if fv.frozen_ticks < p["victim_min_margin_ticks"]:
                continue

            # If victim is ALREADY flying cleanly into a spike AND last_touched_by == me, bank it!
            if abs(fv.vx) > 0.35 or abs(fv.vy) > 0.35 or not fv.grounded:
                out, pts, _, _, _ = sim_frozen_ballistic(
                    self.intel, fv.x, fv.y, fv.vx, fv.vy, min(42, fv.frozen_ticks)
                )
                if out == 1 and fv.last_touched_by == self.player_id and pts >= 3:
                    continue

            euclid_tiles = math.hypot(fv.x - mx, fv.y - my) / TILE
            # In multi-player (>2p), skip victims way too far to even reach before thawing!
            if self.num_players > 2 and euclid_tiles * 3.2 > fv.frozen_ticks:
                continue

            armed_near = 0
            for ue in unfrozen_enemies:
                if math.hypot(ue.x - fv.x, ue.y - fv.y) < 520.0 and ue.reload_ticks[Weapon.LASER] < 20:
                    armed_near += 1

            plan = self.choose_spike_plan(fv, euclid_tiles, armed_near, greed_mode=greed_mode)
            tier, ceil_cl, est_carry, gpts = plan
            if tier == -1:
                continue

            is_steal = fv.last_touched_by != self.player_id and fv.last_touched_by >= 0
            is_mine = fv.last_touched_by == self.player_id
            already_hooked = me.hooked_player == fv.id

            eff_pts = float(gpts)
            if is_steal:
                eff_pts *= p["steal_value_mult"]
            elif is_mine:
                eff_pts += p["own_victim_bonus"]

            est_time = euclid_tiles * 0.08 + est_carry + p["spike_time_bias"]
            # In crowded lobbies (4p/8p/16p) with active unfrozen enemies to freeze, don't waste 7+ seconds
            # hauling a distant victim 60 tiles when freezing nearby enemies & taking fast kills yields 5x more pts/sec!
            if unfrozen_enemies and not already_hooked:
                max_t = (p.get("crowd_max_carry_4p", 5.2) if self.num_players <= 4 else p.get("crowd_max_carry_large", 3.4)) + carry_time_bonus
                if is_steal:
                    max_t += 1.2
                if (euclid_tiles * 0.08 + est_carry) > max_t:
                    continue
            score = eff_pts / est_time - armed_near * p["victim_threat_penalty"]
            if already_hooked:
                score += 1.2

            if score > best_score:
                best_score = score
                best_v = fv
                best_plan = plan

        return best_v, best_plan, best_score

    def execute_sacrifice(
        self,
        tick: int,
        me,
        victim,
        plan: tuple[int, SpikeCluster | None, float, int],
        action: Input,
        armed_threats: list,
        player_blockers: list[tuple[float, float]],
    ) -> tuple[bool, bool]:
        """Executes gravity-aware hammer-juggle, hook-drag, and Double-Jump Ceiling Hook-Sling!

        Returns (aim_locked, urgent_hammer_kill).
        """
        tier, ceil_cl, est_carry, goal_pts = plan
        mx, my = me.x, me.y
        vx, vy = victim.x, victim.y
        vvx, vvy = victim.vx, victim.vy
        here = (mx, my)
        there = (vx, vy)
        apart = math.hypot(vx - mx, vy - my)
        rem_t = min(48, victim.frozen_ticks)
        holds_victim = me.hooked_player == victim.id
        threat_near = len(armed_threats) > 0

        min_accept_pts = 3 if (victim.frozen_ticks < 180 or threat_near or goal_pts <= 5) else max(3, goal_pts - 2)

        # --- 1. INSTANT HOOK-RELEASE FLING CHECK ---
        if holds_victim:
            out, pts, _, _, _ = sim_frozen_ballistic(self.intel, vx, vy, vvx, vvy, rem_t)
            if out == 1 and pts >= min_accept_pts:
                action.hook = 0
                return False, False

        # --- 2. DIRECT OVERHEAD CEILING-SPIKE "DOUBLE-JUMP HOOK-SLING" ---
        if ceil_cl is not None:
            oh_tx, oh_ty, oh_pts = ceil_cl
            up_to_spike = vy - oh_ty
            dx_to_spike = oh_tx - vx
            launch_x = vx + max(-52.0, min(52.0, dx_to_spike * 0.45))
            if holds_victim:
                # Release at peak upward velocity so victim coasts 11+ tiles straight into ceiling spike!
                if (vvy <= -12.6 and (vy - my) < 92.0) or (vy < my + 16.0 and vvy < -6.5):
                    action.hook = 0
                    if apart <= HAMMER_RANGE and me.reload_ticks[Weapon.HAMMER] == 0:
                        action.weapon = Weapon.HAMMER
                        action.aim_x, action.aim_y = vx - mx, vy - my
                        if me.weapon == Weapon.HAMMER:
                            action.fire = 1
                            return True, True
                    return False, False
                action.hook = 1
                action.direction = (oh_tx > mx + 12.0) - (oh_tx < mx - 12.0)
                if not me.grounded and not me.air_jump_used and not self.motion.prev_jump and me.vy > -3.0:
                    action.jump = 1
                return False, False

            # If already in air above victim -> HOOK UP NOW!
            if (
                my < vy - 28.0
                and apart <= HOOK_SAFE_RANGE
                and abs(mx - vx) <= 135.0
                and me.hook_state in (HookState.IDLE, HookState.FLYING)
                and self.map.line_of_sight(here, there)
            ):
                action.hook = 1
                lead_t = min(3.0, apart / 80.0)
                action.aim_x = (vx + vvx * lead_t) - mx
                action.aim_y = (vy + vvy * lead_t) - my
                action.direction = (oh_tx > mx + 12.0) - (oh_tx < mx - 12.0)
                if not me.grounded and not me.air_jump_used and not self.motion.prev_jump and me.vy > -3.0:
                    action.jump = 1
                return True, False

            # Close horizontally under victim -> launch double jump straight up!
            if abs(mx - launch_x) <= 78.0 and abs(my - vy) <= 96.0:
                if up_to_spike < 130.0 and apart <= HAMMER_RANGE and me.reload_ticks[Weapon.HAMMER] == 0:
                    ho, hpts, _, _, _ = eval_hammer_shot(self.intel, mx, my, vx, vy, vvx, vvy, rem_t)
                    if ho == 1 and hpts >= min_accept_pts:
                        action.weapon = Weapon.HAMMER
                        action.aim_x, action.aim_y = vx - mx, vy - my
                        if me.weapon == Weapon.HAMMER:
                            action.fire = 1
                            return True, True
                        return False, False
                action.direction = (launch_x > mx + 8.0) - (launch_x < mx - 8.0)
                if me.grounded and not self.motion.prev_jump:
                    action.jump = 1
                elif not me.grounded and not me.air_jump_used and not self.motion.prev_jump and me.vy > -2.5:
                    action.jump = 1
                return False, False

            self.motion.move_to(
                me, (launch_x, vy), action,
                exact_goal=(apart < 7.0 * TILE),
                allow_hook=(apart > 5.0 * TILE),
                player_blockers=player_blockers,
            )
            return False, False

        # --- 3. FLOW-FIELD TRANSPORT ALONG GRAVITY-AWARE FROZEN PATH ---
        cur_cost, _ = self.intel.frozen_cost_at(tier, vx, vy)
        wp_x, wp_y, push_x, push_y, _ = self.intel.frozen_waypoint(tier, vx, vy, steps=5, clip_los=True)
        far_wx, far_wy, _, _, _ = self.intel.frozen_waypoint(tier, vx, vy, steps=16, clip_los=False)

        # Track hook-drag progress to prevent wall/ledge deadlocks
        if holds_victim:
            if self.drag_victim_id != victim.id:
                self.drag_victim_id = victim.id
                self.drag_ticks = 0
                self.drag_best_cost = cur_cost
            else:
                self.drag_ticks += 1
                if cur_cost < self.drag_best_cost - 12:
                    self.drag_best_cost = cur_cost
                    self.drag_ticks = 0
        else:
            self.drag_victim_id = -1
            self.drag_ticks = 0

        inv_a = 1.0 / (apart or 1.0)
        ahead_dot = ((mx - vx) * push_x + (my - vy) * push_y) * inv_a
        behind_dot = -ahead_dot

        # Update victim anti-stall tracker: if we are close (< 120px) and victim hasn't moved > 36px in 32t -> stalled!
        if self.stall_victim_id != victim.id or math.hypot(vx - self.stall_anchor[0], vy - self.stall_anchor[1]) > 36.0:
            self.stall_victim_id = victim.id
            self.stall_anchor = (vx, vy)
            self.stall_ticks = 0
        elif apart < 130.0:
            self.stall_ticks += 1

        # --- 4. INSTANT BALLISTIC HAMMER KILL OR RELENTLESS PROGRESS HAMMER ---
        sim_h = min(56, victim.frozen_ticks)
        can_hammer_now = apart <= HAMMER_RANGE and self.map.line_of_sight(here, there)
        if can_hammer_now and me.reload_ticks[Weapon.HAMMER] == 0:
            h_out, h_pts, _, h_ex, h_ey, min_arc_c = eval_hammer_shot_arc(
                self.intel, tier, mx, my, vx, vy, vvx, vvy, sim_h
            )
            want_hammer = False
            is_kill = False
            if h_out == 1 and h_pts >= min_accept_pts:
                want_hammer = True
                is_kill = True
            elif h_out != 2:  # STRICTLY FORBID hammering victim into DEATH!
                new_cost, _ = self.intel.frozen_cost_at(tier, h_ex, h_ey)
                eff_cost = min(new_cost, min_arc_c)
                dot_move = (h_ex - vx) * push_x + (h_ey - vy) * push_y
                if eff_cost < cur_cost - 6 and dot_move > -12.0:
                    want_hammer = True
                elif behind_dot > 0.18 and dot_move > 14.0 and new_cost <= cur_cost + 8:
                    # Relentless ground hammer chaining! Even over small steps/bumps, keep victim flying!
                    want_hammer = True
                elif self.stall_ticks > 28 and math.hypot(h_ex - vx, h_ey - vy) > 36.0:
                    want_hammer = True
                    self.stall_ticks = 0

            if want_hammer:
                action.weapon = Weapon.HAMMER
                action.aim_x, action.aim_y = vx - mx, vy - my
                action.direction = (push_x > 0.1) - (push_x < -0.1)
                if holds_victim:
                    action.hook = 0
                if me.weapon == Weapon.HAMMER:
                    action.fire = 1
                    return True, is_kill
                return False, False

        # --- 5. PHYSICS-SOLVED 8-OFFSET HAMMER POSITIONING ---
        # Always look for a 1-HIT SPIKE KILL when near spikes (cur_cost <= 165).
        # Only use offset-progress positioning very close to a corner/lip (cur_cost <= 70) and grounded
        # so we NEVER waste ticks jumping for mid-air offsets on flat floors!
        if not holds_victim and cur_cost <= 165:
            best_kill_spot: tuple[float, float] | None = None
            best_kill_sc = -1e9
            best_prog_spot: tuple[float, float] | None = None
            best_prog_sc = -1e9
            for ox, oy in (
                (-44.0, 0.0), (44.0, 0.0),
                (-38.0, -26.0), (38.0, -26.0),
                (-34.0, 30.0), (34.0, 30.0),
                (0.0, 44.0), (0.0, -40.0),
            ):
                cx, cy = vx + ox, vy + oy
                if self.intel.is_solid(cx, cy) or self.intel.spike_points_at(cx, cy) > 0 or self.intel.is_death(cx, cy):
                    continue
                hd, hp = self.intel.fall_hazard_info(cx, cy)
                if hp == 255 and hd < 255:
                    _, _, ds_c = self.intel.escape_vector(cx, cy)
                    if ds_c >= 2:
                        continue
                if not self.map.line_of_sight((cx, cy), there):
                    continue
                ho, hpts, ht, hex_, hey_, marc = eval_hammer_shot_arc(
                    self.intel, tier, cx, cy, vx, vy, vvx, vvy, sim_h
                )
                if ho == 2:
                    continue
                d_me = math.hypot(cx - mx, cy - my)
                if ho == 1 and hpts >= min_accept_pts:
                    spot_sc = hpts * 120.0 - d_me * 0.55 - ht * 1.5 + (40.0 if hd == 255 else 0.0) - abs(oy) * 0.8
                    if spot_sc > best_kill_sc:
                        best_kill_sc = spot_sc
                        best_kill_spot = (cx, cy)
                elif ho == 0 and cur_cost <= 70 and oy == 0.0:
                    nc, _ = self.intel.frozen_cost_at(tier, hex_, hey_)
                    gain = cur_cost - min(nc, marc)
                    if gain >= 12:
                        prog_sc = gain * 3.0 - d_me * 0.35 + (30.0 if hd == 255 else 0.0)
                        if prog_sc > best_prog_sc:
                            best_prog_sc = prog_sc
                            best_prog_spot = (cx, cy)

            chosen_spot = best_kill_spot if best_kill_spot is not None else best_prog_spot
            if chosen_spot is not None:
                d_spot = math.hypot(chosen_spot[0] - mx, chosen_spot[1] - my)
                self.motion.move_to(
                    me, chosen_spot, action, exact_goal=True,
                    allow_hook=(d_spot > 160.0), player_blockers=player_blockers,
                )
                if d_spot < 185.0 and me.reload_ticks[Weapon.HAMMER] <= 3:
                    action.weapon = Weapon.HAMMER
                if chosen_spot[1] < vy - 12.0 and abs(chosen_spot[0] - mx) < 44.0 and me.grounded and not self.motion.prev_jump:
                    action.jump = 1
                if (
                    abs(mx - vx) < 56.0
                    and (chosen_spot[0] - vx) * (mx - vx) < 0.0
                    and me.grounded
                    and not self.motion.prev_jump
                ):
                    action.jump = 1
                return False, False

        # --- 6. HOOK-DRAG & CLOSE-RANGE LIFT (ONLY FOR REAL TALL WALLS / STEEP CLIMBS!) ---
        step_dir = 1.0 if push_x >= 0.0 else -1.0
        tall_wall_ahead = (
            self.intel.is_solid(vx + step_dir * 42.0, vy)
            and self.intel.is_solid(vx + step_dir * 42.0, vy - 64.0)
        )
        need_lift = (push_y < -0.55) or (push_y < -0.35 and tall_wall_ahead)
        going_down = push_y > 0.35 and my < vy - 12.0
        victim_moving_fast = (vvx * push_x + vvy * push_y) > 6.5

        if holds_victim:
            # IMMEDIATELY release if we accidentally hooked victim from BEHIND (pulling backwards!!),
            # or deadlocked, or close to spike & close to us (hammer-finish!), or going down a shaft!
            if (
                ahead_dot < 0.05
                or self.drag_ticks > 20
                or (apart < 68.0 and cur_cost < 80)
                or going_down
            ):
                action.hook = 0
                self.drag_cooldown_until = tick + 24
                if apart < 185.0:
                    action.weapon = Weapon.HAMMER
                return False, False
            if need_lift and vvy <= -11.5 and (vy - my) < 75.0:
                action.hook = 0
                return False, False

            # Move far AHEAD of victim along unclipped flow field (keep pulling cleanly!)
            self.motion.move_to(me, (far_wx, far_wy), action, exact_goal=True, allow_hook=False)
            # Ensure we NEVER run backwards into the victim while dragging!
            if push_x > 0.25 and action.direction < 0:
                action.direction = 1
            elif push_x < -0.25 and action.direction > 0:
                action.direction = -1
            if (need_lift or (victim.grounded and abs(vvx) < 3.5)) and me.grounded and not self.motion.prev_jump:
                action.jump = 1
            elif need_lift and not me.grounded and not me.air_jump_used and not self.motion.prev_jump and me.vy > -2.5:
                action.jump = 1
            action.hook = 1
            return False, False

        # Throw hook onto victim ONLY when genuinely far ahead (pulling faster than walking behind)
        # or lifting over a tall wall — on flat ground within 160px, chain-hammering is 2x faster!
        can_hook_v = (
            tick >= self.drag_cooldown_until
            and not victim_moving_fast
            and not going_down
            and cur_cost > 55
            and (need_lift or apart > 155.0)
            and 58.0 < apart <= HOOK_SAFE_RANGE
            and self.map.line_of_sight(here, there)
            and me.hook_state in (HookState.IDLE, HookState.FLYING)
        )
        me_safe = self.intel.is_safe_tile(mx, my)
        good_hook_angle = (ahead_dot > 0.50 and (me.vx * push_x >= -1.0)) or (need_lift and my < vy - 26.0 and ahead_dot > -0.10)
        if can_hook_v and good_hook_angle and (me_safe or my < vy - 24.0):
            self.motion.move_to(me, (far_wx, far_wy), action, exact_goal=True, allow_hook=False)
            action.hook = 1
            lead_t = min(4.0, apart / 80.0)
            action.aim_x = (vx + vvx * lead_t) - mx
            action.aim_y = (vy + vvy * lead_t) - my
            return True, False

        # --- 7. STAY AT THE VICTIM: CLOSE-RANGE JUMP-HOOK-LIFT OR GROUND-LEVEL CHAIN HAMMERING! ---
        if need_lift and apart < 130.0 and tick >= self.drag_cooldown_until:
            lift_x = vx + push_x * 48.0
            action.direction = (lift_x > mx + 8.0) - (lift_x < mx - 8.0)
            if me.grounded and not self.motion.prev_jump:
                action.jump = 1
            elif not me.grounded and not me.air_jump_used and not self.motion.prev_jump and me.vy > -2.5:
                action.jump = 1
            return False, False

        # Position cleanly BEHIND victim ON THE SAME FLOOR LEVEL (behind_y = vy, NEVER vy - 30!)
        # Lead victim's horizontal motion slightly when chaining hammers so we arrive right as reload finishes!
        h_dir = 1.0 if push_x >= 0.0 else -1.0
        behind_x = vx + vvx * 2.0 - h_dir * 40.0
        behind_y = vy
        if self.intel.is_solid(behind_x, behind_y) or self.intel.spike_points_at(behind_x, behind_y) > 0:
            behind_x, behind_y = vx, vy
        # Never throw wall-hooks when within 260px behind victim (prevents accidentally hooking victim backwards!)
        allow_chase_hook = apart > 260.0 or (my > vy + 64.0)
        self.motion.move_to(
            me, (behind_x, behind_y), action,
            exact_goal=(apart < 7.0 * TILE),
            allow_hook=allow_chase_hook,
            player_blockers=player_blockers,
        )

        # Jump over victim ONLY if we are right in front of them on the wrong side!
        if behind_dot < -0.10 and apart < 2.8 * TILE and me.grounded and not self.motion.prev_jump:
            action.jump = 1

        # Relentlessly pre-switch to HAMMER when closing in!
        if apart < 200.0 and me.reload_ticks[Weapon.HAMMER] <= 4:
            action.weapon = Weapon.HAMMER

        return False, False

    def choose_hunt_target(
        self,
        me,
        unfrozen_enemies: list,
        frozen_enemies: list,
        leader_score: int,
        focus_mode: int = 0,
    ):
        """Chooses the best unfrozen enemy to hunt, preferring targets near spikes & reloading enemies."""
        if not unfrozen_enemies:
            return None
        mx, my = me.x, me.y
        near_sp_w = self.p.get("hunt_near_spike_w", 1.8)
        best_e = None
        best_sc = -1e9
        for e in unfrozen_enemies:
            d = math.hypot(e.x - mx, e.y - my)
            sc = -d / (240.0 if focus_mode == 2 else 320.0)
            if e.reload_ticks[Weapon.LASER] > me.reload_ticks[Weapon.LASER] + 5:
                sc += self.p["cover_aggro_reloading_enemy"]
            # Prefer fighting enemies who are ALREADY close to a spike (fast post-freeze conversion!)
            fc, gpts = self.intel.frozen_cost_at(0, e.x, e.y)
            if fc < 260 and gpts > 0:
                sc += near_sp_w * (1.0 - fc / 260.0) * (gpts / 3.0)
            # Overhead ceiling spike right above enemy = instant 0.5s conversion after freeze!
            _, _, oh_p = self.intel.overhead_spike_at(e.x, e.y)
            if oh_p > 0:
                sc += near_sp_w * 0.9 * (oh_p / 3.0)
            hd, hp = self.intel.fall_hazard_info(e.x, e.y)
            if hd < 255 and 0 < hp < 255:
                sc += 1.8
            is_carrier = e.hooked_player >= 0
            if not is_carrier and focus_mode == 1 and frozen_enemies:
                for fv in frozen_enemies:
                    if math.hypot(e.x - fv.x, e.y - fv.y) < 260.0:
                        is_carrier = True
                        break
            if is_carrier:
                sc += 4.5 if focus_mode == 1 else 2.2
            if e.score >= leader_score and leader_score > 0:
                sc += 2.2 if focus_mode == 2 else 0.6
            if sc > best_sc:
                best_sc = sc
                best_e = e
        return best_e
