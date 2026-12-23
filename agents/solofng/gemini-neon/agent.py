"""Gemini Neon solofng agent — map-agnostic physics + GPU PPO neural tactical policy."""

from __future__ import annotations

import math
from pathlib import Path
import random

from arena.solofng import Context, HookState, Input, State, Weapon

from map_intel import MapIntel
from motion import MotionController
from physics import HAMMER_RANGE, HOOK_SAFE_RANGE, LASER_MAX_HIT_DIST, find_bounce_laser_aim
from policy import (
    DECISION_STRIDE,
    DEFAULT_ACTIONS,
    TacticalPolicy,
    build_observation,
)
from tactics import TacticsEngine

WEIGHTS_FILE = Path(__file__).parent / "weights.npz"
_INTEL_BY_MAP_ID: dict[int, MapIntel] = {}


def _get_map_intel(arena_map) -> MapIntel:
    key = id(arena_map)
    intel = _INTEL_BY_MAP_ID.get(key)
    if intel is None or intel.map is not arena_map:
        intel = MapIntel(arena_map)
        if len(_INTEL_BY_MAP_ID) > 4:
            _INTEL_BY_MAP_ID.clear()
        _INTEL_BY_MAP_ID[key] = intel
    return intel


class Agent:
    def __init__(self, context: Context, weights_path: Path | None = WEIGHTS_FILE) -> None:
        self.context = context
        self.player_id = context.player
        self.num_players = context.num_players
        self.rng = random.Random(context.seed * 1000003 + context.player * 97 + 13)

        self.intel = _get_map_intel(context.map)
        self.policy = TacticalPolicy(weights_path)
        self.motion = MotionController(
            self.intel,
            hook_boost_min_dist=self.policy.params["hook_boost_min_dist"],
            hook_release_speed=self.policy.params["hook_release_speed"],
        )
        self.tactics = TacticsEngine(
            self.player_id,
            self.num_players,
            self.intel,
            self.motion,
            self.policy,
        )

        # Track spawn / fire edge state to work around the arena's tick-0 / post-respawn
        # m_aFireCount odd-parity quirk cleanly and deterministically.
        self.prev_alive = False
        self.prev_tried_laser_fire = False
        self.vantage_idx = self.rng.randrange(len(self.intel.vantage_points))

        # Neural tactical head state (queried every DECISION_STRIDE ticks when actor is loaded)
        self.cur_actions: tuple[int, int, int, int] = DEFAULT_ACTIONS
        self.decision_countdown: int = 0

        # Optional PPO rollout hooks (unused during normal inference)
        self.sample_rng = None
        self.last_decision_obs = None
        self.last_decision_actions = None
        self.last_decision_head_logps = None
        self.did_query_this_tick: bool = False
        self.stride_head_mask = [1, 0, 0, 0]

    def _apply_combat_movement(
        self,
        me,
        target,
        combat_mode: int,
        action: Input,
        all_enemy_pts: list[tuple[float, float]],
    ) -> None:
        """Executes the neural combat micro-movement head while hunting/dueling `target`."""
        self.stride_head_mask[1] = 1
        mx, my = me.x, me.y
        tx, ty = target.x, target.y
        d_t = math.hypot(tx - mx, ty - my)

        # Mode 0: Direct high-speed intercept (exact v14 default)
        if combat_mode == 0:
            self.motion.move_to(
                me, (tx, ty), action,
                exact_goal=(d_t < 7.0 * 32.0),
                allow_hook=True,
                player_blockers=all_enemy_pts,
            )
            return

        has_los = d_t < 860.0 and self.intel.map.line_of_sight((mx, my), (tx, ty))

        # Mode 1 / 2: Lateral strafe + flank approach + laser-timing air-jump juke!
        if combat_mode in (1, 2):
            s_dir = -1 if combat_mode == 1 else 1
            if has_los and d_t < 760.0:
                if self.intel.is_safe_tile(mx + s_dir * 48.0, my):
                    action.direction = s_dir
                else:
                    self.motion.move_to(me, (tx, ty), action, exact_goal=False, allow_hook=True, player_blockers=all_enemy_pts)
                if target.reload_ticks[Weapon.LASER] <= 10:
                    if me.grounded and not self.motion.prev_jump:
                        action.jump = 1
                    elif not me.grounded and not me.air_jump_used and not self.motion.prev_jump and me.vy > -1.0:
                        action.jump = 1
                return
            self.motion.move_to(
                me, (tx + s_dir * 160.0, ty), action,
                exact_goal=False, allow_hook=True, player_blockers=all_enemy_pts,
            )
            return

        # Mode 3: Mid-range kiting (optimal 480..720px laser spacing)
        if combat_mode == 3:
            if has_los and d_t < 460.0:
                away_dir = 1 if mx >= tx else -1
                if self.intel.is_safe_tile(mx + away_dir * 48.0, my):
                    action.direction = away_dir
                    if me.grounded and not self.motion.prev_jump and target.reload_ticks[Weapon.LASER] <= 12:
                        action.jump = 1
                    return
            elif d_t <= 700.0 and has_los:
                # Subtle micro-spacing on safe ground
                prefer_dir = 1 if mx < self.intel.center_x else -1
                if self.intel.is_safe_tile(mx + prefer_dir * 48.0, my):
                    action.direction = prefer_dir
                return
            self.motion.move_to(
                me, (tx, ty), action, exact_goal=False, allow_hook=True, player_blockers=all_enemy_pts
            )
            return

        # Mode 4: High-ground grapple & vertical superiority above target
        if combat_mode == 4:
            hg_x = tx
            hg_y = max(48.0, ty - 160.0)
            if self.intel.is_solid(hg_x, hg_y) or self.intel.spike_points_at(hg_x, hg_y) > 0:
                hg_y = ty
            self.motion.move_to(
                me, (hg_x, hg_y), action,
                exact_goal=False, allow_hook=True, player_blockers=all_enemy_pts,
            )
            return

        # Mode 5: Bait duel toward spikes near target (instant post-freeze conversions!)
        wp_x, wp_y, _, _, _ = self.intel.frozen_waypoint(0, tx, ty, steps=6, clip_los=False)
        if self.intel.is_safe_tile(wp_x, wp_y):
            self.motion.move_to(
                me, (wp_x, wp_y), action,
                exact_goal=False, allow_hook=True, player_blockers=all_enemy_pts,
            )
        else:
            self.motion.move_to(
                me, (tx, ty), action,
                exact_goal=(d_t < 7.0 * 32.0), allow_hook=True, player_blockers=all_enemy_pts,
            )

    def act(self, state: State) -> Input:
        self.did_query_this_tick = False
        me = state.players[self.player_id]
        if not me.alive:
            self.prev_alive = False
            self.prev_tried_laser_fire = False
            self.decision_countdown = 0
            self.motion.reset_for_respawn()
            return Input()

        just_spawned = (not self.prev_alive) or (state.tick == 0)
        self.prev_alive = True

        if me.frozen_ticks:
            self.prev_tried_laser_fire = False
            self.motion.prev_jump = 0
            return Input(weapon=Weapon.LASER)

        self.motion.update_tracking(me)

        # Gather live opponents
        enemies = [p for i in self.context.enemies if (p := state.players[i]).alive]
        if not enemies:
            action = Input(weapon=Weapon.LASER, aim_x=me.aim_x, aim_y=me.aim_y)
            self.motion.enforce_safety(me, action)
            self.motion.finalize_tick(action)
            return action

        unfrozen = [e for e in enemies if not e.frozen_ticks]
        frozen = [e for e in enemies if e.frozen_ticks]
        all_enemy_pts = [(e.x, e.y) for e in enemies]

        # Compute top-2 scores for relative match standing (map & player-count agnostic)
        leader_score = -999999
        second_score = -999999
        for p in state.players:
            sc = p.score
            if sc >= leader_score:
                second_score = leader_score
                leader_score = sc
            elif sc > second_score:
                second_score = sc

        action = Input(aim_x=me.aim_x, aim_y=me.aim_y, weapon=Weapon.LASER)

        # Identify immediate armed laser threats with line of sight to us
        mx, my = me.x, me.y
        armed_threats = [
            e
            for e in unfrozen
            if math.hypot(e.x - mx, e.y - my) < LASER_MAX_HIT_DIST + 20.0
            and e.reload_ticks[Weapon.LASER] <= 12
            and self.intel.map.line_of_sight((mx, my), (e.x, e.y))
        ]

        # Query GPU-trained neural tactical policy every DECISION_STRIDE ticks when loaded
        preview_v = None
        preview_plan = None
        preview_greed = self.cur_actions[2]
        if self.policy.has_actor:
            if self.decision_countdown <= 0:
                preview_v, preview_plan, _ = self.tactics.choose_sacrifice_target(
                    me, frozen, unfrozen, greed_mode=preview_greed
                )
                obs = build_observation(
                    me, state, self.intel, self.num_players,
                    enemies, unfrozen, frozen, armed_threats,
                    leader_score, second_score, preview_v, preview_plan,
                )
                if self.sample_rng is not None:
                    self.cur_actions, self.last_decision_head_logps = self.policy.act_sample_heads(obs, self.sample_rng)
                else:
                    self.cur_actions = self.policy.act_greedy(obs)
                self.last_decision_obs = obs
                self.last_decision_actions = self.cur_actions
                self.did_query_this_tick = True
                self.stride_head_mask = [1, 0, 1 if frozen else 0, 1 if unfrozen else 0]
                self.decision_countdown = DECISION_STRIDE - 1
            else:
                self.decision_countdown -= 1
                if frozen:
                    self.stride_head_mask[2] = 1
                if unfrozen:
                    self.stride_head_mask[3] = 1
        else:
            self.cur_actions = DEFAULT_ACTIONS

        macro_mode, combat_mode, greed_mode, focus_mode = self.cur_actions

        # Check laser shot opportunity first (runs at full 50 Hz with focus_mode modulation!)
        laser_shot = self.tactics.find_best_laser_shot(
            me, enemies, frozen, leader_score, allow_bounce=True, focus_mode=focus_mode
        )
        need_fire_reset = just_spawned or (
            self.prev_tried_laser_fire
            and me.weapon == Weapon.LASER
            and me.reload_ticks[Weapon.LASER] == 0
        )

        # --- PRIORITY 1: HOT KILL-STEAL OR ANTI-DEATH RESCUE (Always 50 Hz reactive!) ---
        aim_locked = False
        urgent_hammer_kill = False
        hot_v, hot_kind, _ = self.tactics.find_hot_steal_or_rescue(me, frozen)
        if hot_v is not None and hot_kind == "STEAL":
            d_hv = math.hypot(hot_v.x - mx, hot_v.y - my)
            if d_hv <= HAMMER_RANGE and me.reload_ticks[Weapon.HAMMER] == 0 and me.weapon == Weapon.HAMMER:
                action.weapon = Weapon.HAMMER
                action.fire = 1
                action.aim_x, action.aim_y = hot_v.x - mx, hot_v.y - my
                aim_locked = True
                urgent_hammer_kill = True
            elif d_hv <= HOOK_SAFE_RANGE and me.hook_state in (HookState.IDLE, HookState.FLYING):
                lead_t = min(4.0, d_hv / 80.0)
                action.hook = 1
                action.aim_x = (hot_v.x + hot_v.vx * lead_t) - mx
                action.aim_y = (hot_v.y + hot_v.vy * lead_t) - my
                aim_locked = True
        elif hot_v is not None and hot_kind == "RESCUE":
            esc_dx, _, _ = self.intel.escape_vector(hot_v.x, hot_v.y)
            action.direction = esc_dx or (1 if mx < self.intel.center_x else -1)
            if me.hooked_player == hot_v.id:
                action.hook = 1
                if me.grounded and not self.motion.prev_jump:
                    action.jump = 1
            elif me.hook_state in (HookState.IDLE, HookState.FLYING):
                d_hv = math.hypot(hot_v.x - mx, hot_v.y - my)
                lead_t = min(4.0, d_hv / 80.0)
                action.hook = 1
                action.aim_x = (hot_v.x + hot_v.vx * lead_t) - mx
                action.aim_y = (hot_v.y + hot_v.vy * lead_t) - my
                aim_locked = True

        # --- PRIORITY 2: SACRIFICE CANDIDATE & COVER / EVASION ---
        victim_cand, plan_cand, _ = (None, None, -1e9)
        if not aim_locked:
            carry_bonus = 3.2 if macro_mode == 1 else 0.0
            if self.did_query_this_tick and greed_mode == preview_greed and carry_bonus == 0.0:
                victim_cand, plan_cand = preview_v, preview_plan
            else:
                victim_cand, plan_cand, _ = self.tactics.choose_sacrifice_target(
                    me, frozen, unfrozen, greed_mode=greed_mode, carry_time_bonus=carry_bonus
                )
            # Macro Mode 2 (AGRO_HUNT): only take ultra-fast instant sacrifices, otherwise hunt!
            if macro_mode == 2 and unfrozen and victim_cand is not None and plan_cand is not None:
                if me.hooked_player != victim_cand.id:
                    if math.hypot(victim_cand.x - mx, victim_cand.y - my) > 165.0 or plan_cand[2] > 1.8:
                        victim_cand, plan_cand = None, None

        actively_sacrificing = (
            victim_cand is not None
            and math.hypot(victim_cand.x - mx, victim_cand.y - my) < 280.0
        )
        threat_range = 260.0 if (macro_mode == 1 and actively_sacrificing) else (440.0 if actively_sacrificing else 840.0)
        close_armed_threats = [
            e for e in armed_threats
            if math.hypot(e.x - mx, e.y - my) < threat_range
        ]
        very_close_to_bank = (
            victim_cand is not None
            and plan_cand is not None
            and math.hypot(victim_cand.x - mx, victim_cand.y - my) < 110.0
            and plan_cand[2] < 1.6
        )

        # Macro Mode 3 (EVADE_COVER): proactive cover / range-kiting whenever threatened & reloading or outnumbered
        retreat_thresh = 1.0 if macro_mode == 3 else self.policy.params["cover_retreat_thresh"]
        evade_forced = (
            macro_mode == 3
            and not aim_locked
            and not very_close_to_bank
            and me.hooked_player == -1
            and len(close_armed_threats) > 0
            and (me.reload_ticks[Weapon.LASER] > 0 or len(close_armed_threats) >= 2)
        )
        reloading_vs_threat = evade_forced or (
            not aim_locked
            and not very_close_to_bank
            and me.reload_ticks[Weapon.LASER] > retreat_thresh
            and len(close_armed_threats) > 0
            and me.hooked_player == -1
        )
        if reloading_vs_threat:
            nearest_threat = min(close_armed_threats, key=lambda e: math.hypot(e.x - mx, e.y - my))
            self.motion.evade_threat(me, nearest_threat, action, player_blockers=all_enemy_pts)

        # --- PRIORITY 2.5: MACRO MODE 4 (SPIKE VULTURE / STEAL AMBUSH) ---
        elif not aim_locked and macro_mode == 4 and me.hooked_player == -1 and not very_close_to_bank:
            steal_cands = [
                fv for fv in frozen
                if fv.last_touched_by >= 0
                and fv.last_touched_by != self.player_id
                and fv.frozen_ticks > 25
                and math.hypot(fv.x - mx, fv.y - my) < 680.0
            ]
            if steal_cands:
                sv = min(steal_cands, key=lambda fv: math.hypot(fv.x - mx, fv.y - my))
                self.motion.move_to(
                    me, (sv.x, sv.y), action,
                    exact_goal=(math.hypot(sv.x - mx, sv.y - my) < 220.0),
                    allow_hook=True, player_blockers=all_enemy_pts,
                )
            elif victim_cand is not None and plan_cand is not None:
                aim_locked, urgent_hammer_kill = self.tactics.execute_sacrifice(
                    state.tick, me, victim_cand, plan_cand, action, armed_threats, all_enemy_pts
                )
            else:
                target = self.tactics.choose_hunt_target(me, unfrozen, frozen, leader_score, focus_mode=focus_mode)
                if target is not None:
                    self._apply_combat_movement(me, target, combat_mode, action, all_enemy_pts)

        # --- PRIORITY 3: BALLISTIC SACRIFICE OF FROZEN VICTIM ---
        elif not aim_locked:
            if victim_cand is not None and plan_cand is not None:
                aim_locked, urgent_hammer_kill = self.tactics.execute_sacrifice(
                    state.tick, me, victim_cand, plan_cand, action, armed_threats, all_enemy_pts
                )
            else:
                thawing = [
                    fv for fv in frozen
                    if fv.frozen_ticks <= self.policy.params["victim_min_margin_ticks"] + 8
                ]
                if thawing and not unfrozen:
                    tv = min(thawing, key=lambda fv: fv.frozen_ticks)
                    d_tv = math.hypot(tv.x - mx, tv.y - my)
                    action.weapon = Weapon.LASER
                    action.aim_x, action.aim_y = tv.x - mx, tv.y - my
                    if self.player_id > tv.id and tv.frozen_ticks <= 18:
                        if self.intel.map.line_of_sight((mx, my), (tv.x, tv.y)) and d_tv < 835.0:
                            self.motion.evade_threat(me, tv, action, player_blockers=all_enemy_pts)
                        if tv.frozen_ticks in (8, 9) and me.reload_ticks[Weapon.LASER] == 0 and me.weapon == Weapon.LASER:
                            b_aim = find_bounce_laser_aim(
                                self.intel, mx, my, tv.x, tv.y, tv.vx, tv.vy, tv.grounded, []
                            )
                            if b_aim is not None and not need_fire_reset:
                                action.aim_x, action.aim_y = b_aim
                                action.fire = 1
                                action.hook = 0
                    else:
                        if d_tv < 220.0 and self.intel.map.line_of_sight((mx, my), (tv.x, tv.y)):
                            action.direction = 1 if mx >= tv.x else -1
                        elif d_tv > 380.0 or not self.intel.map.line_of_sight((mx, my), (tv.x, tv.y)):
                            self.motion.move_to(me, (tv.x, tv.y), action, allow_hook=(d_tv > 260.0))
                else:
                    # --- PRIORITY 4: HUNT UNFROZEN ENEMY WITH NEURAL COMBAT MICRO-MOVEMENT ---
                    target = self.tactics.choose_hunt_target(
                        me, unfrozen, frozen, leader_score, focus_mode=focus_mode
                    )
                    if target is not None:
                        d_t = math.hypot(target.x - mx, target.y - my)
                        if (
                            self.policy.params["unfrozen_knock_enable"] > 0.5
                            and me.reload_ticks[Weapon.LASER] > 10
                            and d_t <= HAMMER_RANGE
                            and me.reload_ticks[Weapon.HAMMER] == 0
                            and self.intel.map.line_of_sight((mx, my), (target.x, target.y))
                        ):
                            action.weapon = Weapon.HAMMER
                            action.aim_x, action.aim_y = target.x - mx, target.y - my
                            if me.weapon == Weapon.HAMMER:
                                action.fire = 1
                            aim_locked = True
                        else:
                            self._apply_combat_movement(me, target, combat_mode, action, all_enemy_pts)
                    else:
                        vp = self.intel.vantage_points[self.vantage_idx]
                        if math.hypot(vp[0] - mx, vp[1] - my) < 96.0:
                            self.vantage_idx = (self.vantage_idx + 1) % len(self.intel.vantage_points)
                            vp = self.intel.vantage_points[self.vantage_idx]
                        self.motion.move_to(me, vp, action, exact_goal=True, allow_hook=True)

        # --- SIMULTANEOUS LASER OFFENSE (Works even while ATTACHED to wall or dragging a victim!) ---
        if laser_shot is not None:
            sx, sy, sprio, _, _ = laser_shot
            immediate_life_threat = sprio >= 7.0
            if (not aim_locked and action.weapon != Weapon.HAMMER) or immediate_life_threat or (not urgent_hammer_kill and sprio >= 5.5 and hot_kind != "STEAL"):
                if me.hook_state == HookState.IDLE and action.hook == 1:
                    action.hook = 0
                action.aim_x, action.aim_y = sx, sy
                action.weapon = Weapon.LASER
                if me.weapon == Weapon.LASER and not need_fire_reset:
                    action.fire = 1
                else:
                    action.fire = 0

        # If we requested a weapon switch this tick, NEVER fire the old weapon accidentally!
        if action.weapon != Weapon.NONE and action.weapon != me.weapon:
            action.fire = 0

        # Apply reset rule on tick 0 / first tick alive so laser fires reliably on tick 1
        if need_fire_reset and action.weapon == Weapon.LASER:
            action.fire = 0

        # --- LAYER-FINAL: BULLETPROOF SPIKE & DEATH SAFETY ---
        self.motion.enforce_safety(me, action)

        # Track whether we attempted a laser shot this tick
        self.prev_tried_laser_fire = (
            action.fire == 1
            and me.weapon == Weapon.LASER
            and me.reload_ticks[Weapon.LASER] == 0
        )
        self.motion.finalize_tick(action)
        return action
