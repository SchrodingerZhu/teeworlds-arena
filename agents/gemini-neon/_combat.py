"""Lethal Teeworlds 0.7.5 combat + complete Grenade Rocket-Boost & Unhookable-Wall Climbing +
Colab-trained Neural Motion Predictor (motion_net.npz)."""

from __future__ import annotations

import math

import numpy as np

from arena import FlagStatus, HookState, Input, Weapon

from _geom import (
    TILE_SOLID,
    TILE_UNHOOKABLE,
    MapGeometry,
    point_to_segment_dist_sq,
)
from _nn import MOTION_FEAT_DIM, MotionPredictor, extract_motion_features
from _params import Params

PROJ_SPECS = {
    Weapon.GUN: (2200.0, 1.25, 2.0, 1050.0),
    Weapon.SHOTGUN: (2750.0, 1.25, 0.20, 440.0),
    Weapon.GRENADE: (1000.0, 7.0, 2.0, 820.0),
}

LASER_REACH = 795.0
HAMMER_RANGE = 47.0
EXPLOSION_RADIUS = 135.0
SELF_SAFE_EXPLOSION_DIST = 142.0
HOOK_RANGE = 370.0
HOOK_SPEED_PER_TICK = 80.0

GRENADE_ACC_TICK2 = 2.0 * (7.0 / 10000.0) * (1000.0 * 1000.0) / 2500.0  # 0.56
GUN_ACC_TICK2 = 2.0 * (1.25 / 10000.0) * (2200.0 * 2200.0) / 2500.0  # 0.484

# Behind-and-down grenade boost probes (verified 24.8 u/t burst on (-0.82, 0.57) 1 tick after jump!)
_ROCKET_SPEED_PROBES = (
    (-0.82, 0.57),
    (-0.72, 0.69),
    (-0.58, 0.81),
    (-0.92, 0.39),
)

# Downward & side-wall probes for climbing UNHOOKABLE walls and tall shafts (-24.7 u/t vertical!)
_ROCKET_CLIMB_PROBES = (
    (0.0, 1.0),
    (0.42, 0.91),
    (-0.42, 0.91),
    (0.76, 0.65),
    (-0.76, 0.65),
    (0.92, 0.39),
    (-0.92, 0.39),
)


def damage_kills(health: int, armor: int, dmg: int) -> bool:
    """Exact Teeworlds TakeDamage kill check (character.cpp:740-760)."""
    if armor > 0:
        if dmg > 1:
            health -= 1
            dmg -= 1
        if dmg > armor:
            dmg -= armor
        else:
            dmg = 0
    return (health - dmg) <= 0


class CombatController:
    """Handles dodging, player-hooking, rocket-boosting/unhookable-climbing, neural lead, & firing."""

    def __init__(
        self,
        team: int,
        geom: MapGeometry,
        params: Params,
        motion_net: MotionPredictor | None = None,
    ):
        self.team = team
        self.geom = geom
        self.params = params
        self.motion_net = motion_net
        self._prev_wanted: dict[int, int] = {}
        self._prev_enemy_vel: dict[int, tuple[float, float]] = {}
        self._enemy_motion_preds: dict[int, np.ndarray] = {}
        self._rocket_cooldown: dict[int, int] = {}

    def mark_dead(self, pid: int) -> None:
        self._prev_wanted.pop(pid, None)
        self._rocket_cooldown.pop(pid, None)

    def begin_tick(self, state, enemies) -> None:
        """Batch-updates neural motion predictions for all alive enemies (~0.03 ms/tick)."""
        for pid in list(self._rocket_cooldown):
            if self._rocket_cooldown[pid] > 0:
                self._rocket_cooldown[pid] -= 1
        self._enemy_motion_preds.clear()
        if not enemies:
            return

        own_f = state.flags[self.team]
        en_carrier_id = own_f.carrier if own_f.status == FlagStatus.CARRIED else -1

        if self.motion_net is not None and self.motion_net.loaded:
            feats = np.zeros((len(enemies), MOTION_FEAT_DIM), dtype=np.float32)
            for idx, e in enumerate(enemies):
                pvx, pvy = self._prev_enemy_vel.get(e.id, (e.vx, e.vy))
                ax, ay = e.vx - pvx, e.vy - pvy
                self._prev_enemy_vel[e.id] = (e.vx, e.vy)
                feats[idx] = extract_motion_features(
                    e, ax, ay, e.id == en_carrier_id, self.geom
                )
            preds = self.motion_net.forward_batch(feats)
            for idx, e in enumerate(enemies):
                self._enemy_motion_preds[e.id] = preds[idx]
        else:
            for e in enemies:
                self._prev_enemy_vel[e.id] = (e.vx, e.vy)

    # ------------------------------------------------------------------
    # ROCKET-BOOST CAPABILITY PROBES (for both execution & RL observation!)
    # ------------------------------------------------------------------
    def find_rocket_speed_aim(
        self, me, cur_dir: int
    ) -> tuple[float, float] | None:
        """Finds a nearby SOLID or UNHOOKABLE floor/wall behind-below for a +10 u/t speed burst."""
        if not (me.has_weapon[Weapon.GRENADE] and me.ammo[Weapon.GRENADE] >= 1):
            return None
        if self._rocket_cooldown.get(me.id, 0) > 0:
            return None
        geom = self.geom
        for bx, by in _ROCKET_SPEED_PROBES:
            ax = bx * cur_dir
            ay = by
            dist, _, _, tile, _, _ = geom.raycast(me.x, me.y, ax, ay, 82.0)
            if tile in (TILE_SOLID, TILE_UNHOOKABLE) and 12.0 <= dist <= 80.0:
                return (ax, ay)
        return None

    def find_rocket_climb_aim(
        self, me, dx_goal: float
    ) -> tuple[float, float] | None:
        """Finds a nearby SOLID or UNHOOKABLE floor/wall to blast straight UP unhookable walls!"""
        if not (me.has_weapon[Weapon.GRENADE] and me.ammo[Weapon.GRENADE] >= 1):
            return None
        if self._rocket_cooldown.get(me.id, 0) > 0:
            return None
        geom = self.geom
        pref_wall_x = 1.0 if dx_goal >= 0.0 else -1.0
        best_aim = None
        best_score = -1e9
        for bx, by in _ROCKET_CLIMB_PROBES:
            dist, _, _, tile, _, _ = geom.raycast(me.x, me.y, bx, by, 82.0)
            if tile in (TILE_SOLID, TILE_UNHOOKABLE) and 12.0 <= dist <= 80.0:
                # Prefer blasting straight down (maximum upward impulse!) or off an adjacent unhookable wall!
                score = by * 52.0 + (80.0 - dist) * 0.35
                if tile == TILE_UNHOOKABLE:
                    score += 12.0
                if bx * pref_wall_x > 0.0:
                    score += 4.0
                if score > best_score:
                    best_score = score
                    best_aim = (bx, by)
        return best_aim

    # ------------------------------------------------------------------
    # PROJECTILE DODGING & REACTIVE RELOAD-TIMED SHOT JUKING
    # ------------------------------------------------------------------
    def compute_dodge(self, state, me, enemies, is_carrier: bool) -> tuple[int, bool]:
        geom = self.geom
        P = self.params
        my_team = me.team
        mx, my = me.x, me.y
        low_hp = me.health + me.armor <= 6 or is_carrier
        best_threat = 0.0
        dodge_dir = 0
        dodge_jump = False

        if P.juke_enable >= 0.5 and me.grounded and not geom.is_pit_below(mx, my):
            for e in enemies:
                if e.reload_ticks > 2:
                    continue
                if e.weapon not in (Weapon.GRENADE, Weapon.SHOTGUN, Weapon.LASER):
                    continue
                ex = mx - e.x
                ey = my - e.y
                ed = math.hypot(ex, ey)
                if ed < 90.0 or ed > 560.0:
                    continue
                dot = (ex * e.aim_x + ey * e.aim_y) / ed
                if dot > 0.86 and geom.map.line_of_sight((e.x, e.y), (mx, my)):
                    dodge_jump = True
                    break

        for proj in state.projectiles:
            if proj.team == my_team:
                continue
            is_grenade = proj.weapon == Weapon.GRENADE
            if not is_grenade and not low_hp:
                continue

            dx0 = proj.x - mx
            dy0 = proj.y - my
            dist_sq = dx0 * dx0 + dy0 * dy0
            max_r = 460.0 if is_grenade else 320.0
            if dist_sq > max_r * max_r:
                continue
            if dx0 * proj.vx + dy0 * proj.vy > 100.0 and dist_sq > 130.0 * 130.0:
                continue

            acc = GRENADE_ACC_TICK2 if is_grenade else GUN_ACC_TICK2
            danger_r = 108.0 if is_grenade else 32.0
            horizon = 15 if is_grenade else 8

            px, py = proj.x, proj.y
            pvx, pvy = proj.vx, proj.vy
            hit_x, hit_y = px, py
            closest_d2 = 1e18
            hit_t = 99
            for t in range(1, horizon + 1):
                pvy += acc
                px += pvx
                py += pvy
                fx = mx + me.vx * (t * 0.45)
                fy = my + me.vy * (t * 0.45)
                ddx = px - fx
                ddy = py - fy
                d2 = ddx * ddx + ddy * ddy
                if d2 < closest_d2:
                    closest_d2 = d2
                    hit_x, hit_y = px, py
                    hit_t = t
                if geom.is_solid(px, py):
                    if is_grenade and d2 < danger_r * danger_r:
                        closest_d2 = d2
                        hit_x, hit_y = px, py
                        hit_t = t
                    break

            if closest_d2 < danger_r * danger_r:
                urgency = (danger_r - math.sqrt(closest_d2)) / max(hit_t, 1)
                if is_grenade:
                    urgency *= 3.0
                if urgency > best_threat:
                    best_threat = urgency
                    away_x = mx - hit_x
                    if abs(away_x) < 14.0:
                        dodge_dir = -1 if pvx >= 0.0 else 1
                    else:
                        dodge_dir = 1 if away_x > 0.0 else -1
                    if hit_y >= my - 24.0:
                        dodge_jump = True

        return dodge_dir, dodge_jump

    # ------------------------------------------------------------------
    # OFFENSIVE PLAYER-HOOKING
    # ------------------------------------------------------------------
    def handle_player_hook(
        self,
        state,
        players,
        me,
        enemies,
        role: str,
        allow_hook_enemy: bool,
        emergency_pit: bool,
        launched_terrain_hook: bool,
        move_style: int,
        action: Input,
    ) -> bool:
        geom = self.geom
        enemy_stand = geom.enemy_stand
        own_stand = geom.own_stand
        own_flag = state.flags[self.team]
        enemy_carrier_id = own_flag.carrier if own_flag.status == FlagStatus.CARRIED else -1

        if me.hook_state == HookState.ATTACHED and me.hooked_player >= 0:
            hp = players[me.hooked_player]
            if not hp.alive or hp.team == me.team or emergency_pit:
                action.hook = 0
                return False
            if hp.id == enemy_carrier_id:
                to_me_x = me.x - hp.x
                to_me_y = me.y - hp.y
                to_cap_x = enemy_stand[0] - hp.x
                to_cap_y = enemy_stand[1] - hp.y
                if (
                    geom.distance((me.x, me.y), enemy_stand) + 3.0
                    < geom.distance((hp.x, hp.y), enemy_stand)
                    and to_me_x * to_cap_x + to_me_y * to_cap_y > 0.0
                ):
                    action.hook = 0
                    return False
            if (
                role == "attack"
                and move_style != 2
                and hp.id != enemy_carrier_id
                and math.hypot(hp.x - me.x, hp.y - me.y) > 220.0
            ):
                action.hook = 0
                return False
            action.hook = 1
            return False

        if (
            not allow_hook_enemy
            or emergency_pit
            or launched_terrain_hook
            or me.hook_state != HookState.IDLE
            or me.weapon == Weapon.NINJA
        ):
            return False

        best_target = None
        best_aim = (0.0, 0.0)
        best_score = 0.0

        for e in enemies:
            dx = e.x - me.x
            dy = e.y - me.y
            dist = math.hypot(dx, dy)
            if dist < 44.0 or dist > HOOK_RANGE:
                continue

            is_carrier = e.id == enemy_carrier_id
            lead_t = min(dist / HOOK_SPEED_PER_TICK, 5.0)
            lx, ly = self._predict_target(e, lead_t / 50.0)
            ldx = lx - me.x
            ldy = ly - me.y
            ldist = math.hypot(ldx, ldy)
            if ldist < 32.0 or ldist > HOOK_RANGE:
                continue
            ux, uy = ldx / ldist, ldy / ldist

            rdist, _, _, rtile, _, _ = geom.raycast(me.x, me.y, ux, uy, ldist)
            if rtile != 0 and rdist < ldist - 16.0:
                continue

            blocked_mate = False
            for p in players:
                if p.id == me.id or not p.alive or p.team != me.team:
                    continue
                d2, t = point_to_segment_dist_sq(me.x, me.y, lx, ly, p.x, p.y)
                if 0.05 < t < 0.96 and d2 < 961.0:
                    blocked_mate = True
                    break
            if blocked_mate:
                continue

            score = 0.0
            if is_carrier:
                my_d_cap = geom.distance((me.x, me.y), enemy_stand)
                ec_d_cap = geom.distance((e.x, e.y), enemy_stand)
                if my_d_cap + 2.0 >= ec_d_cap or dist < 120.0:
                    score = 135.0 - dist * 0.1
            else:
                mid_x = 0.5 * (me.x + e.x)
                mid_y = 0.5 * (me.y + e.y)
                if (
                    geom.has_death
                    and geom.is_pit_below(mid_x, mid_y)
                    and not geom.is_pit_below(me.x, me.y)
                ):
                    score = 95.0
                elif role == "defender":
                    e_d_home = geom.distance((e.x, e.y), own_stand)
                    my_d_home = geom.distance((me.x, me.y), own_stand)
                    if e_d_home < 22.0 and my_d_home >= e_d_home - 2.0:
                        score = 74.0 - dist * 0.08
                elif move_style == 2 and dist < 260.0:
                    score = 60.0 - dist * 0.08
                elif (
                    dist < 210.0
                    and (
                        (me.has_weapon[Weapon.SHOTGUN] and me.ammo[Weapon.SHOTGUN] > 0)
                        or e.health + e.armor <= 5
                    )
                    and me.reload_ticks > 2
                ):
                    score = 50.0 - dist * 0.08

            if score > best_score:
                best_score = score
                best_target = e
                best_aim = (ux, uy)

        if best_target is not None and best_score >= self.params.hook_carrier_thresh:
            if (
                me.reload_ticks == 0
                and best_target.id != enemy_carrier_id
                and me.weapon in (Weapon.LASER, Weapon.GRENADE, Weapon.SHOTGUN)
                and me.ammo[me.weapon] > 0
                and best_score < 85.0
            ):
                return False
            action.aim_x, action.aim_y = best_aim
            action.hook = 1
            return True

        return False

    # ------------------------------------------------------------------
    # MAIN COMBAT + ROCKET-BOOST SPEED & UNHOOKABLE-WALL CLIMBING
    # ------------------------------------------------------------------
    def fight(
        self,
        state,
        players,
        me,
        enemies,
        goal: tuple[float, float],
        role: str,
        priority_enemy_id: int,
        aim_locked_for_hook: bool,
        is_carrier: bool,
        emergency_pit: bool,
        want_rocket_climb: bool,
        rocket_cmd: int,
        combat_mode: int,
        action: Input,
    ) -> tuple[bool, bool]:
        """Executes rocket-boosts/unhookable-climbs or lethal aimed combat.

        Returns (did_rocket_speed, did_rocket_climb) for RL logging/shaping!
        """
        if me.weapon == Weapon.NINJA:
            if not aim_locked_for_hook:
                if enemies:
                    self._handle_ninja_combat(me, enemies, goal, priority_enemy_id, action)
                else:
                    self._ninja_mobility_dash(me, goal, action)
            return False, False

        # 0. Emergency pit-save rocket blast off an unhookable wall when air-jump is spent!
        if (
            emergency_pit
            and not aim_locked_for_hook
            and me.air_jump_used
            and me.hook_state != HookState.ATTACHED
            and self._execute_rocket_climb(me, goal, action, min_hp=2)
        ):
            return False, True

        # 1. UNHOOKABLE-WALL / VERTICAL ROCKET-CLIMB!
        # rocket_cmd: -1=auto heuristic, 0=RL off, 1=RL speed_boost, 2=RL unhookable_climb
        # Guard explicit RL rocket_cmd == 2 so it only climbs when the route actually rises
        # and an unhookable wall or missing hook anchor prevents normal climbing!
        do_rocket_climb = False
        if want_rocket_climb and rocket_cmd in (-1, 2):
            do_rocket_climb = True
        elif rocket_cmd == 2:
            wp5 = self.geom.waypoint((me.x, me.y), goal, 5)
            wp9 = self.geom.waypoint((me.x, me.y), goal, 9)
            if (wp5[1] - me.y < -28.0 or wp9[1] - me.y < -48.0) and (
                self.geom.is_unhookable_near(me.x, me.y)
                or not self.geom.solid_hook_reachable(me.x, me.y, 340.0)
            ):
                do_rocket_climb = True
        if not aim_locked_for_hook and do_rocket_climb:
            min_hp = 3 if (me.armor >= 2 or is_carrier or rocket_cmd == 2) else 4
            if self._execute_rocket_climb(me, goal, action, min_hp=min_hp):
                return False, True

        geom = self.geom
        here = (me.x, me.y)
        own_flag = state.flags[self.team]
        enemy_flag = state.flags[1 - self.team]
        enemy_carrier_id = own_flag.carrier if own_flag.status == FlagStatus.CARRIED else -1
        team_size = state.num_players // 2
        our_carrier = (
            players[enemy_flag.carrier]
            if (
                enemy_flag.status == FlagStatus.CARRIED
                and self.team * team_size <= enemy_flag.carrier < (self.team + 1) * team_size
            )
            else None
        )

        best_shot = None  # (score, weapon, aim_x, aim_y)

        if enemies:
            has_laser = bool(me.has_weapon[Weapon.LASER] and me.ammo[Weapon.LASER] > 0)
            has_grenade = bool(me.has_weapon[Weapon.GRENADE] and me.ammo[Weapon.GRENADE] > 0)
            has_shotgun = bool(me.has_weapon[Weapon.SHOTGUN] and me.ammo[Weapon.SHOTGUN] > 0)
            has_gun = bool(me.has_weapon[Weapon.GUN] and me.ammo[Weapon.GUN] > 0)

            for e in enemies:
                dx = e.x - me.x
                dy = e.y - me.y
                dist = math.hypot(dx, dy)
                if dist > 980.0:
                    continue

                pri = 0.0
                if e.id == enemy_carrier_id:
                    pri += 185.0
                if e.id == priority_enemy_id:
                    pri += 65.0
                if our_carrier is not None and our_carrier.alive and our_carrier.id != me.id:
                    if math.hypot(e.x - our_carrier.x, e.y - our_carrier.y) < 360.0:
                        pri += 85.0
                if me.hook_state == HookState.ATTACHED and me.hooked_player == e.id:
                    pri += 75.0
                if (
                    enemy_flag.status == FlagStatus.AT_STAND
                    and math.hypot(e.x - enemy_flag.stand_x, e.y - enemy_flag.stand_y) < 220.0
                ):
                    pri += self.params.defender_target_bonus
                ehp = e.health + e.armor
                if ehp <= 5:
                    pri += 48.0 + (20.0 if combat_mode == 2 else 0.0)
                elif ehp <= 8:
                    pri += 24.0
                if e.health == 1 and e.armor > 0:
                    pri += 35.0
                if ehp < 10:
                    for p in players:
                        if p.id != me.id and p.alive and p.team == me.team:
                            if math.hypot(p.x - e.x, p.y - e.y) < 340.0:
                                pri += self.params.focus_fire_bonus
                                break

                los = geom.map.line_of_sight(here, (e.x, e.y))
                candidates: list[tuple[float, Weapon, float, float]] = []

                if dist <= HAMMER_RANGE and los:
                    w_score = 94.0
                    if damage_kills(e.health, e.armor, 3):
                        w_score += 55.0
                    if e.id == enemy_carrier_id or (
                        geom.has_death and geom.death_distance(e.x, e.y) <= 4
                    ):
                        w_score += 25.0
                    candidates.append((w_score, Weapon.HAMMER, dx, dy))

                if has_laser and dist <= LASER_REACH:
                    if los and not self._teammate_blocks_line(me, players, e.x, e.y, 18.0):
                        w_score = self.params.weapon_laser_bias + min(dist * 0.04, 24.0)
                        if damage_kills(e.health, e.armor, 5):
                            w_score += 65.0
                        if e.id == enemy_carrier_id:
                            w_score += 25.0
                        if dist < 170.0 and not damage_kills(e.health, e.armor, 5):
                            w_score -= 18.0
                        candidates.append((w_score, Weapon.LASER, dx, dy))
                    elif not los and dist < 680.0:
                        bank = self._find_laser_bank(me, e, players)
                        if bank is not None:
                            w_score = 72.0 + (45.0 if damage_kills(e.health, e.armor, 5) else 0.0)
                            candidates.append((w_score, Weapon.LASER, bank[0], bank[1]))

                if has_shotgun and dist <= 430.0 and los:
                    aim = self._solve_ballistics(me, e, Weapon.SHOTGUN, players, check_arc=False)
                    if aim is not None:
                        ax, ay, _, _ = aim
                        if dist < 110.0:
                            est_dmg = 5
                            w_score = self.params.weapon_shotgun_bias + 12.0
                        elif dist < 210.0:
                            est_dmg = 4
                            w_score = self.params.weapon_shotgun_bias
                        elif dist < 310.0:
                            est_dmg = 3
                            w_score = self.params.weapon_shotgun_bias - 20.0
                        else:
                            est_dmg = 2
                            w_score = self.params.weapon_shotgun_bias - 40.0
                        if damage_kills(e.health, e.armor, est_dmg):
                            w_score += 42.0
                        if e.health == 1 and e.armor >= est_dmg:
                            w_score -= 30.0
                        candidates.append((w_score, Weapon.SHOTGUN, ax, ay))

                if has_grenade and dist <= 820.0:
                    safe_self = dist > SELF_SAFE_EXPLOSION_DIST or (
                        not is_carrier
                        and me.health > 5
                        and (e.id == enemy_carrier_id or damage_kills(e.health, e.armor, 6))
                    )
                    if safe_self:
                        aim = self._solve_grenade(me, e, players, los, is_carrier)
                        if aim is not None:
                            ax, ay, est_dmg, self_risk = aim
                            if not self_risk or (
                                not is_carrier and me.health > 6 and e.id == enemy_carrier_id
                            ):
                                w_score = (
                                    self.params.weapon_grenade_bias
                                    + est_dmg * 6.5
                                    - (14.0 if self_risk else 0.0)
                                )
                                if 155.0 <= dist <= 520.0:
                                    w_score += 18.0
                                if damage_kills(e.health, e.armor, est_dmg):
                                    w_score += 48.0
                                if not los:
                                    w_score += 12.0
                                candidates.append((w_score, Weapon.GRENADE, ax, ay))

                if has_gun and dist <= 920.0 and los:
                    aim = self._solve_ballistics(me, e, Weapon.GUN, players, check_arc=True)
                    if aim is not None:
                        ax, ay, _, _ = aim
                        w_score = self.params.weapon_gun_bias - dist * 0.015
                        if e.health + e.armor <= 2:
                            w_score += 36.0
                        if e.health == 1 and e.armor >= 3:
                            w_score -= 22.0
                        candidates.append((w_score, Weapon.GUN, ax, ay))

                if not candidates:
                    continue

                best_c = max(
                    candidates,
                    key=lambda c: c[0] + (7.0 if c[1] == me.weapon and me.reload_ticks == 0 else 0.0),
                )
                total_score = best_c[0] + pri - dist * 0.08
                if best_shot is None or total_score > best_shot[0]:
                    best_shot = (total_score, best_c[1], best_c[2], best_c[3])

        # 2. HORIZONTAL / DIAGONAL SPEED ROCKET-BOOST!
        # rocket_cmd: -1=auto heuristic, 0=RL off, 1=RL speed_boost, 2=RL unhookable_climb
        want_speed_boost = (
            rocket_cmd == 1
            or (
                rocket_cmd == -1
                and self.params.rocket_jump_enable >= 0.5
                and (is_carrier or role in ("intercept", "return", "deny_grab", "attack"))
            )
        )
        # Don't override a guaranteed instant kill / close enemy-carrier shot!
        shot_threshold = 175.0 if (is_carrier or combat_mode == 0 or rocket_cmd == 1) else 125.0
        if (
            not aim_locked_for_hook
            and want_speed_boost
            and (best_shot is None or best_shot[0] < shot_threshold)
            and self._execute_rocket_speed(
                me, goal, is_carrier=(is_carrier or role == "intercept"), explicit=(rocket_cmd == 1), action=action
            )
        ):
            return True, False

        if best_shot is None:
            self._preselect_idle_weapon(me, action)
            self._prev_wanted[me.id] = action.weapon
            return False, False

        _, desired_weapon, ax, ay = best_shot

        prev_w = self._prev_wanted.get(me.id, 0)
        switching_completes_now = (
            prev_w == int(desired_weapon)
            and me.reload_ticks == 0
            and me.has_weapon[desired_weapon]
        )

        if desired_weapon != me.weapon:
            action.weapon = int(desired_weapon)
        else:
            action.weapon = int(Weapon.NONE)

        self._prev_wanted[me.id] = int(desired_weapon) if desired_weapon != me.weapon else 0

        if aim_locked_for_hook:
            return False, False

        if me.weapon == desired_weapon or switching_completes_now:
            # If we had a routine non-critical terrain hook queued, firing a ready lethal shot
            # takes 1 tick (20ms) and wins fights! Clear action.hook for this single shot tick!
            if action.hook == 1 and me.hook_state == HookState.IDLE:
                action.hook = 0
            action.aim_x = ax
            action.aim_y = ay
            action.fire = 1
        elif me.reload_ticks > 0 and not (action.hook == 1 and me.hook_state == HookState.IDLE):
            action.aim_x = ax
            action.aim_y = ay
        return False, False

    def _execute_rocket_climb(
        self, me, goal: tuple[float, float], action: Input, min_hp: int = 4
    ) -> bool:
        """Exact 2-tick jump-then-blast Grenade climb up UNHOOKABLE walls (-24.7 u/t vertical!)."""
        if not (me.has_weapon[Weapon.GRENADE] and me.ammo[Weapon.GRENADE] >= 1):
            return False
        if me.health < min_hp:
            return False
        if me.vy < -14.5:
            return False
        wp5 = self.geom.waypoint((me.x, me.y), goal, 5)
        aim = self.find_rocket_climb_aim(me, wp5[0] - me.x)
        if aim is None:
            return False
        prev_w = self._prev_wanted.get(me.id, 0)
        # Tick 1 (grounded): JUMP + pre-select GRENADE! Never blast on the same tick as jump,
        # because Teeworlds GroundJumpImpulse assigns vy = -13.2 and overwrites explosion vy!
        if me.grounded:
            action.jump = 1
            if me.weapon != Weapon.GRENADE:
                action.weapon = int(Weapon.GRENADE)
                self._prev_wanted[me.id] = int(Weapon.GRENADE)
            return True
        if me.weapon != Weapon.GRENADE:
            action.weapon = int(Weapon.GRENADE)
            self._prev_wanted[me.id] = int(Weapon.GRENADE)
            if prev_w != int(Weapon.GRENADE) or me.reload_ticks > 0:
                return True
        # Tick 2 (airborne, vy ≈ -12.7 or climbing next to unhookable wall): BLAST without air-jumping!
        if me.reload_ticks == 0:
            if action.hook == 1 and me.hook_state == HookState.IDLE:
                action.hook = 0
            action.jump = 0  # Save air-jump for apex so we don't overwrite the -24.7 u/t blast!
            action.aim_x, action.aim_y = aim
            action.fire = 1
            self._rocket_cooldown[me.id] = 18
            self._prev_wanted[me.id] = 0
            return True
        return False

    def _execute_rocket_speed(
        self,
        me,
        goal: tuple[float, float],
        is_carrier: bool,
        explicit: bool,
        action: Input,
    ) -> bool:
        """Exact 2-tick jump-then-blast horizontal speed boost (24.8 u/t flight, zero air drag!)."""
        min_ammo = 1 if explicit else 2
        if not (me.has_weapon[Weapon.GRENADE] and me.ammo[Weapon.GRENADE] >= min_ammo):
            return False
        ehp = me.health + me.armor
        min_hp = 5 if explicit else (5 if is_carrier else 7)
        min_ehp = 8 if explicit else (9 if is_carrier else self.params.rocket_jump_min_ehp)
        if me.health < min_hp or ehp < min_ehp:
            return False

        geom = self.geom
        here = (me.x, me.y)
        if geom.is_pit_below(me.x, me.y):
            return False
        gd = geom.distance(here, goal)
        if gd < (8.0 if explicit else 14.0):
            return False
        wp9 = geom.waypoint(here, goal, 9)
        dx9 = wp9[0] - me.x
        dy9 = wp9[1] - me.y
        if abs(dx9) < (56.0 if explicit else 84.0) or dy9 > 54.0:
            return False
        cur_dir = 1 if dx9 >= 0.0 else -1
        if me.vx * cur_dir > 13.0:
            return False
        if geom.ceil_clearance_tiles(me.x, me.y) < 2:
            return False

        aim = self.find_rocket_speed_aim(me, cur_dir)
        if aim is None:
            return False

        prev_w = self._prev_wanted.get(me.id, 0)
        # Tick 1 (grounded): JUMP + pre-select GRENADE so tick 2 blasts midair with ZERO ground friction!
        if me.grounded:
            action.direction = cur_dir
            action.jump = 1
            if me.weapon != Weapon.GRENADE:
                action.weapon = int(Weapon.GRENADE)
                self._prev_wanted[me.id] = int(Weapon.GRENADE)
            return True
        if me.weapon != Weapon.GRENADE:
            action.weapon = int(Weapon.GRENADE)
            self._prev_wanted[me.id] = int(Weapon.GRENADE)
            if prev_w != int(Weapon.GRENADE) or me.reload_ticks > 0:
                return True
        # Tick 2 (airborne right above floor/wall): BLAST behind-below -> vx ≈ 17.8 u/t!
        if me.reload_ticks == 0:
            if action.hook == 1 and me.hook_state == HookState.IDLE:
                action.hook = 0
            action.direction = cur_dir
            action.jump = 0  # Preserve double-jump & don't overwrite rocket vy!
            action.aim_x, action.aim_y = aim
            action.fire = 1
            self._rocket_cooldown[me.id] = 28 if is_carrier else 40
            self._prev_wanted[me.id] = 0
            return True
        return False

    def _preselect_idle_weapon(self, me, action: Input) -> None:
        for w in (Weapon.LASER, Weapon.GRENADE, Weapon.SHOTGUN):
            if me.has_weapon[w] and me.ammo[w] > 0:
                if me.weapon != w:
                    action.weapon = int(w)
                return
        if me.weapon != Weapon.GUN:
            action.weapon = int(Weapon.GUN)

    def _teammate_blocks_line(
        self, me, players, tx: float, ty: float, radius: float
    ) -> bool:
        r2 = radius * radius
        mx, my = me.x, me.y
        for p in players:
            if p.id == me.id or not p.alive or p.team != me.team:
                continue
            d2, t = point_to_segment_dist_sq(mx, my, tx, ty, p.x, p.y)
            if 0.02 < t < 0.98 and d2 < r2:
                return True
        return False

    def _predict_target(self, e, flight_time: float) -> tuple[float, float]:
        """Predicts enemy position combining Teeworlds physics + Colab-trained MotionPredictor."""
        ticks = min(flight_time * 50.0, 30.0)
        damp = 1.0 if ticks <= 10.0 else (10.0 + (ticks - 10.0) * 0.65) / ticks
        eff_t = ticks * damp
        px = e.x + e.vx * eff_t
        if e.grounded:
            py = e.y + e.vy * eff_t
        else:
            py = e.y + e.vy * eff_t + 0.25 * eff_t * eff_t

        # Add learned nonlinear residual correction if motion_net.npz is loaded!
        if self.motion_net is not None and self.motion_net.loaded:
            pred10 = self._enemy_motion_preds.get(e.id)
            if pred10 is not None:
                cdx, cdy = self.motion_net.predict_correction(pred10, ticks)
                # Blend conservatively and clamp to prevent wild extrapolation
                px += max(-90.0, min(90.0, cdx))
                py += max(-90.0, min(90.0, cdy))

        floor_y = self.geom.floor_y_at(px, e.y) - 14.0
        if py > floor_y:
            py = floor_y
        if self.geom.is_solid(px, py):
            px = e.x + e.vx * (eff_t * 0.35)
            py = e.y + e.vy * (eff_t * 0.35)
        return px, py

    def _solve_ballistics(
        self, me, enemy, weapon: Weapon, players, check_arc: bool = True
    ) -> tuple[float, float, float, tuple[float, float]] | None:
        speed, curv, lifetime, _ = PROJ_SPECS[weapon]
        curv_k = curv / 10000.0
        mx, my = me.x, me.y

        dist = math.hypot(enemy.x - mx, enemy.y - my)
        t = min(max((dist - 21.0) / speed, 0.01), lifetime * 0.85)
        dx, dy = 1.0, 0.0
        px, py = enemy.x, enemy.y

        for _ in range(4):
            px, py = self._predict_target(enemy, t)
            s = speed * t
            rx = px - mx
            ry = py - my - curv_k * s * s
            L = math.hypot(rx, ry)
            if L < 1e-3:
                return None
            dx = rx / L
            dy = ry / L
            t_new = min(max((L - 21.0) / speed, 0.01), lifetime * 0.9)
            if abs(t_new - t) < 0.004:
                t = t_new
                break
            t = t_new

        if check_arc:
            hit_wall, hit_t, _, _ = self.geom.trace_projectile_arc(
                mx, my, dx, dy, speed, curv, t, dt=0.025
            )
            if hit_wall and hit_t < t - 0.02:
                return None

        if self._teammate_blocks_line(me, players, px, py, 20.0):
            return None

        return dx, dy, t, (px, py)

    def _solve_grenade(
        self, me, enemy, players, has_los: bool, is_carrier: bool
    ) -> tuple[float, float, int, bool] | None:
        geom = self.geom
        speed, curv, _, _ = PROJ_SPECS[Weapon.GRENADE]
        mx, my = me.x, me.y

        base_dist = math.hypot(enemy.x - mx, enemy.y - my)
        t_est = min(max((base_dist - 21.0) / speed, 0.02), 1.0)
        ex, ey = self._predict_target(enemy, t_est)

        target_points: list[tuple[float, float]] = [(ex, ey)]
        floor_y = geom.floor_y_at(ex, ey)
        if 0.0 <= floor_y - ey < 90.0:
            target_points.append((ex, floor_y - 2.0))
        if not has_los:
            target_points.append((ex, ey - 36.0))
            target_points.append((ex, ey - 72.0))
            target_points.append((ex + 42.0, ey))
            target_points.append((ex - 42.0, ey))
            target_points.append((ex, ey + 32.0))

        best = None
        best_dmg = 0

        for tx, ty in target_points:
            curv_k = curv / 10000.0
            t = min(max((math.hypot(tx - mx, ty - my) - 21.0) / speed, 0.02), 1.1)
            dx, dy = 1.0, 0.0
            for _ in range(4):
                s = speed * t
                rx = tx - mx
                ry = ty - my - curv_k * s * s
                L = math.hypot(rx, ry)
                if L < 1e-3:
                    break
                dx, dy = rx / L, ry / L
                t = min(max((L - 21.0) / speed, 0.02), 1.1)

            hit_wall, hit_t, hx, hy = geom.trace_projectile_arc(
                mx, my, dx, dy, speed, curv, t + 0.06, dt=0.02
            )

            mate_blast = False
            for p in players:
                if p.id == me.id or not p.alive or p.team != me.team:
                    continue
                if math.hypot(p.x - mx, p.y - my) < 135.0:
                    d2, param = point_to_segment_dist_sq(mx, my, hx, hy, p.x, p.y)
                    if 0.05 < param < 0.95 and d2 < 484.0:
                        mate_blast = True
                        break
            if mate_blast:
                continue

            if hit_wall and hit_t < t - 0.025:
                bx, by = hx, hy
                pred_ex, pred_ey = self._predict_target(enemy, hit_t)
            else:
                bx, by = tx, ty
                pred_ex, pred_ey = self._predict_target(enemy, t)

            self_d = math.hypot(bx - mx, by - my)
            self_risk = self_d < SELF_SAFE_EXPLOSION_DIST
            if self_risk and (self_d < 78.0 or is_carrier or me.health <= 5):
                continue

            en_d = math.hypot(bx - pred_ex, by - pred_ey)
            if en_d >= EXPLOSION_RADIUS:
                continue
            factor = 1.0 - max(0.0, min(1.0, (en_d - 48.0) / (EXPLOSION_RADIUS - 48.0)))
            dmg = int(factor * 6.0)
            if dmg < 2:
                continue

            if dmg > best_dmg or (best is not None and dmg == best_dmg and not self_risk and best[3]):
                best_dmg = dmg
                best = (dx, dy, dmg, self_risk)
                if dmg >= 6 and not self_risk:
                    return best

        return best

    def _find_laser_bank(self, me, enemy, players) -> tuple[float, float] | None:
        geom = self.geom
        mx, my = me.x, me.y
        ex, ey = self._predict_target(enemy, 0.16)

        base_ang = math.atan2(ey - my, ex - mx)
        for off in (-0.35, 0.35, -0.65, 0.65, -1.0, 1.0, -1.35, 1.35):
            ang = base_ang + off
            dx, dy = math.cos(ang), math.sin(ang)
            d1, hx, hy, tile, nx, ny = geom.raycast(mx, my, dx, dy, LASER_REACH - 60.0)
            if tile not in (TILE_SOLID, TILE_UNHOOKABLE) or d1 < 32.0:
                continue
            rem = LASER_REACH - d1
            if rem < 40.0:
                continue
            dot = dx * nx + dy * ny
            rx = dx - 2.0 * dot * nx
            ry = dy - 2.0 * dot * ny
            bx = hx + nx * 2.0
            by = hy + ny * 2.0
            d2, _, _, _, _, _ = geom.raycast(bx, by, rx, ry, rem)
            end_x = bx + rx * d2
            end_y = by + ry * d2
            dist2, param = point_to_segment_dist_sq(bx, by, end_x, end_y, ex, ey)
            if 0.02 < param < 0.99 and dist2 < 324.0:
                if not self._teammate_blocks_line(me, players, hx, hy, 18.0):
                    return dx, dy
        return None

    def _handle_ninja_combat(
        self, me, enemies, goal: tuple[float, float], priority_enemy_id: int, action: Input
    ) -> None:
        geom = self.geom
        best_e = None
        best_score = -1e9
        for e in enemies:
            d = math.hypot(e.x - me.x, e.y - me.y)
            if d > 490.0:
                continue
            if not geom.map.line_of_sight((me.x, me.y), (e.x, e.y)):
                continue
            ux = (e.x - me.x) / max(d, 1.0)
            uy = (e.y - me.y) / max(d, 1.0)
            if geom.has_death and geom.is_pit_below(me.x + ux * 460.0, me.y + uy * 460.0):
                continue
            score = (100.0 if e.id == priority_enemy_id else 0.0) + 500.0 - d
            if score > best_score:
                best_score = score
                best_e = e

        if best_e is not None:
            action.aim_x = best_e.x - me.x
            action.aim_y = best_e.y - me.y
            action.fire = 1
            return

        self._ninja_mobility_dash(me, goal, action)

    def _ninja_mobility_dash(self, me, goal: tuple[float, float], action: Input) -> None:
        geom = self.geom
        if me.reload_ticks > 0:
            return
        here = (me.x, me.y)
        if geom.distance(here, goal) < 10.0:
            return
        wp = geom.waypoint(here, goal, 14)
        dx = wp[0] - me.x
        dy = wp[1] - me.y
        d = math.hypot(dx, dy)
        if d < 180.0:
            return
        ux, uy = dx / d, dy / d
        rdist, _, _, rtile, _, _ = geom.raycast(me.x, me.y, ux, uy, 460.0)
        if rdist > 220.0 and rtile != 2:
            end_x = me.x + ux * min(rdist - 20.0, 440.0)
            end_y = me.y + uy * min(rdist - 20.0, 440.0)
            if not geom.is_pit_below(end_x, end_y):
                action.aim_x = ux
                action.aim_y = uy
                action.fire = 1
