"""Team-level CTF planner: high-tempo relay chains, cliff-edge hook-swing escapes, rotating
active defense, multi-lane exploration, and SkillPolicyNet override integration."""

from __future__ import annotations

import math
from dataclasses import dataclass

from arena import FlagStatus, PickupType, Weapon

from _geom import MapGeometry
from _params import Params

WEAPON_PICKUP_MAP = {
    PickupType.GRENADE: Weapon.GRENADE,
    PickupType.SHOTGUN: Weapon.SHOTGUN,
    PickupType.LASER: Weapon.LASER,
}


@dataclass
class Assignment:
    role: str
    goal: tuple[float, float]
    urgency: float
    priority_enemy_id: int = -1
    allow_player_hook_enemy: bool = True
    goal_is_flag: bool = False
    edge_escape_mode: bool = False
    rocket_cmd: int = -1  # -1=auto, 0=RL_off, 1=speed_boost, 2=unhookable_climb
    move_style: int = 0   # 0=fast_sling, 1=edge_swing_evade, 2=combat_hook_kite
    combat_mode: int = 1  # 0=evade_run, 1=optimal, 2=aggressive_finish


class TacticalPlanner:
    """Coordinated multi-agent CTF planner with relay chains, edge-escapes, and RL skill hooks."""

    def __init__(self, team: int, team_size: int, geom: MapGeometry, params: Params):
        self.team = team
        self.team_size = team_size
        self.geom = geom
        self.params = params
        self._defender_ids: set[int] = set()
        self._flanker_state: dict[int, int] = {}

    def plan(
        self,
        state,
        players,
        player_ids: range,
        enemy_ids: range,
        skill_cmds: dict[int, tuple[int, int, int, int, int]] | None = None,
    ) -> dict[int, Assignment]:
        """Computes team assignments, optionally guided by SkillPolicyNet 5-head actions."""
        geom = self.geom
        P = self.params
        geom.init_landmarks(state, self.team)

        own_flag = state.flags[self.team]
        enemy_flag = state.flags[1 - self.team]
        own_stand = geom.own_stand
        enemy_stand = geom.enemy_stand

        allies = [players[i] for i in player_ids if players[i].alive]
        enemies = [players[i] for i in enemy_ids if players[i].alive]

        alive_ids = {p.id for p in allies}
        self._defender_ids &= alive_ids
        for dead_id in [pid for pid in self._flanker_state if pid not in alive_ids]:
            del self._flanker_state[dead_id]

        if not allies:
            return {}

        own_status = own_flag.status
        enemy_status = enemy_flag.status
        we_carry = enemy_status == FlagStatus.CARRIED and enemy_flag.carrier in player_ids
        they_carry = own_status == FlagStatus.CARRIED and own_flag.carrier in enemy_ids

        our_carrier_id = enemy_flag.carrier if we_carry else -1
        enemy_carrier_id = own_flag.carrier if they_carry else -1
        enemy_carrier = (
            players[enemy_carrier_id]
            if (they_carry and players[enemy_carrier_id].alive)
            else None
        )

        self._defender_ids.discard(our_carrier_id)

        ally_to_own_flag = {
            p.id: geom.distance((p.x, p.y), (own_flag.x, own_flag.y)) for p in allies
        }
        ally_to_own_stand = {
            p.id: geom.distance((p.x, p.y), own_stand) for p in allies
        }
        ally_to_enemy_flag = {
            p.id: geom.distance((p.x, p.y), (enemy_flag.x, enemy_flag.y)) for p in allies
        }

        assignments: dict[int, Assignment] = {}
        unassigned = [p for p in allies]
        claimed_pickups: set[int] = set()

        # ------------------------------------------------------------------
        # 1. HANDLE OUR FLAG CARRIER (WITH EDGE-DROP HOOK ESCAPE!)
        # ------------------------------------------------------------------
        if we_carry and our_carrier_id >= 0 and players[our_carrier_id].alive:
            carrier = players[our_carrier_id]
            unassigned = [p for p in unassigned if p.id != carrier.id]
            c_pos = (carrier.x, carrier.y)
            sc = skill_cmds.get(carrier.id) if skill_cmds else None

            if own_status == FlagStatus.AT_STAND:
                goal, edge_mode = self._carrier_escape_goal(
                    carrier, enemies, own_stand, skill_cmd=sc
                )
                home_d = ally_to_own_stand[carrier.id]
                urgency = 1.0 if home_d < 36.0 else 0.92
                if sc is not None:
                    detour_mode = sc[3]
                    if detour_mode == 0:
                        urgency = 1.0
                    elif detour_mode == 2 and home_d > 16.0:
                        urgency = 0.72
                # Zero resupply detours for carrier unless critically hurt & far from home (or RL detour=2)
                detour_goal = (
                    goal
                    if (urgency >= 0.99 or (carrier.health > 5 and (sc is None or sc[3] != 2)))
                    else self._maybe_pickup_detour(
                        state, carrier, goal, urgency, claimed_pickups, is_carrier=True
                    )
                )
                assignments[carrier.id] = Assignment(
                    role="carrier",
                    goal=detour_goal,
                    urgency=urgency,
                    priority_enemy_id=self._nearest_threat_to(c_pos, enemies, 440.0),
                    allow_player_hook_enemy=False,
                    goal_is_flag=(detour_goal == own_stand),
                    edge_escape_mode=edge_mode or (sc is not None and sc[2] == 1),
                    rocket_cmd=sc[1] if sc is not None else -1,
                    move_style=sc[2] if sc is not None else (1 if edge_mode else 0),
                    combat_mode=sc[4] if sc is not None else 0,
                )
            elif self.team_size == 1:
                if own_status == FlagStatus.DROPPED:
                    goal = (own_flag.x, own_flag.y)
                    urgency = 0.96
                else:
                    goal = self._intercept_point(carrier, enemy_carrier, enemy_stand, 0.25)
                    urgency = 0.88
                # Zero resupply detours for carrier unless critically hurt & far from home (or RL detour=2)
                detour_goal = (
                    goal
                    if (urgency >= 0.99 or (carrier.health > 5 and (sc is None or sc[3] != 2)))
                    else self._maybe_pickup_detour(
                        state, carrier, goal, urgency, claimed_pickups, is_carrier=True
                    )
                )
                assignments[carrier.id] = Assignment(
                    role="stale_carrier",
                    goal=detour_goal,
                    urgency=urgency,
                    priority_enemy_id=enemy_carrier_id,
                    allow_player_hook_enemy=True,
                    goal_is_flag=(own_status == FlagStatus.DROPPED and detour_goal == goal),
                    rocket_cmd=sc[1] if sc is not None else -1,
                    move_style=sc[2] if sc is not None else 0,
                    combat_mode=sc[4] if sc is not None else 1,
                )
            else:
                if (
                    own_status == FlagStatus.DROPPED
                    and ally_to_own_flag[carrier.id] < 18.0
                    and carrier.health + carrier.armor >= 8
                ):
                    goal = (own_flag.x, own_flag.y)
                    urgency = 0.96
                    detour_goal = goal
                    is_fl = True
                    edge_mode = False
                else:
                    # Bring flag toward home first via safe/edge route if still far from home!
                    if ally_to_own_stand[carrier.id] > 32.0:
                        goal, edge_mode = self._carrier_escape_goal(
                            carrier, enemies, own_stand, skill_cmd=sc
                        )
                        urgency = 0.85
                    else:
                        goal = self._choose_stalemate_hold_spot(
                            state, carrier, enemies, own_stand
                        )
                        edge_mode = False
                        urgency = 0.55
                    detour_goal = self._maybe_pickup_detour(
                        state, carrier, goal, urgency, claimed_pickups, is_carrier=True
                    )
                    is_fl = False
                assignments[carrier.id] = Assignment(
                    role="stale_carrier",
                    goal=detour_goal,
                    urgency=urgency,
                    priority_enemy_id=enemy_carrier_id
                    if (
                        enemy_carrier is not None
                        and math.hypot(enemy_carrier.x - carrier.x, enemy_carrier.y - carrier.y) < 600.0
                    )
                    else self._nearest_threat_to(c_pos, enemies, 500.0),
                    allow_player_hook_enemy=False,
                    goal_is_flag=is_fl,
                    edge_escape_mode=edge_mode,
                    rocket_cmd=sc[1] if sc is not None else -1,
                    move_style=sc[2] if sc is not None else (1 if edge_mode else 0),
                    combat_mode=sc[4] if sc is not None else 0,
                )

        # ------------------------------------------------------------------
        # 2. OWN FLAG NOT AT STAND (ENEMY CARRIED OR DROPPED)
        # ------------------------------------------------------------------
        if own_status == FlagStatus.CARRIED and enemy_carrier is not None:
            ec_pos = (enemy_carrier.x, enemy_carrier.y)
            ec_to_cap = geom.distance(ec_pos, enemy_stand)

            # Capture-denial grab!
            if not we_carry and enemy_status != FlagStatus.CARRIED and len(unassigned) >= 1:
                best_blocker = min(unassigned, key=lambda p: ally_to_enemy_flag[p.id])
                b_dist_ef = ally_to_enemy_flag[best_blocker.id]
                b_dist_ec = ally_to_own_flag[best_blocker.id]
                if (
                    b_dist_ef < ec_to_cap + 8.0
                    and b_dist_ef < 38.0
                    and (b_dist_ef + 6.0 < b_dist_ec or (len(unassigned) >= 2 and b_dist_ef < 24.0))
                ):
                    unassigned.remove(best_blocker)
                    sc = skill_cmds.get(best_blocker.id) if skill_cmds else None
                    assignments[best_blocker.id] = Assignment(
                        role="deny_grab",
                        goal=(enemy_flag.x, enemy_flag.y),
                        urgency=1.0,
                        priority_enemy_id=enemy_carrier_id,
                        allow_player_hook_enemy=True,
                        goal_is_flag=True,
                        rocket_cmd=sc[1] if sc is not None else -1,
                        move_style=sc[2] if sc is not None else 0,
                        combat_mode=sc[4] if sc is not None else 1,
                    )

            # If we ALSO carry, commit ALL non-carriers to hunt the enemy carrier so we score!
            # If we do NOT carry, send only half (nearest 1-2) to recover while keeping forward
            # attackers on the enemy flag for instant counter-capture pressure!
            if we_carry:
                num_hunters = len(unassigned)
            else:
                num_hunters = max(1, (len(unassigned) + 1) // 2)

            unassigned.sort(key=lambda p: ally_to_own_flag[p.id])
            hunters = unassigned[:num_hunters]
            unassigned = unassigned[num_hunters:]

            for idx, p in enumerate(hunters):
                sc = skill_cmds.get(p.id) if skill_cmds else None
                if idx == 0:
                    goal = self._intercept_point(p, enemy_carrier, enemy_stand, 0.14)
                elif idx == 1:
                    goal = self._intercept_point(p, enemy_carrier, enemy_stand, 0.55)
                else:
                    goal = self._intercept_point(p, enemy_carrier, enemy_stand, 0.35)
                urgency = 1.0 if (ec_to_cap < 55.0 or enemy_status != FlagStatus.AT_STAND) else 0.96
                if sc is not None and sc[3] == 2 and ec_to_cap > 45.0 and enemy_status == FlagStatus.AT_STAND:
                    urgency = 0.72
                detour_goal = (
                    goal
                    if urgency >= 0.99
                    else self._maybe_pickup_detour(
                        state, p, goal, urgency, claimed_pickups, is_carrier=False
                    )
                )
                assignments[p.id] = Assignment(
                    role="intercept",
                    goal=detour_goal,
                    urgency=urgency,
                    priority_enemy_id=enemy_carrier_id,
                    allow_player_hook_enemy=True,
                    rocket_cmd=sc[1] if sc is not None else -1,
                    move_style=sc[2] if sc is not None else 0,
                    combat_mode=sc[4] if sc is not None else 2,
                )

        elif own_status == FlagStatus.DROPPED:
            own_f_pos = (own_flag.x, own_flag.y)
            enemy_near_drop = min(
                (geom.distance((e.x, e.y), own_f_pos) for e in enemies),
                default=999.0,
            )
            auto_return_dist_equiv = own_flag.return_ticks / 4.0
            unassigned.sort(key=lambda p: ally_to_own_flag[p.id])
            need_returners = 0
            if unassigned:
                closest_d = ally_to_own_flag[unassigned[0].id]
                if enemy_near_drop < 45.0 or closest_d < auto_return_dist_equiv + 8.0 or we_carry:
                    need_returners = 2 if (enemy_near_drop < 28.0 and len(unassigned) >= 2) else 1
            for p in unassigned[:need_returners]:
                sc = skill_cmds.get(p.id) if skill_cmds else None
                urgency = 1.0 if (we_carry or enemy_near_drop < 30.0) else 0.90
                detour_goal = self._maybe_pickup_detour(
                    state, p, own_f_pos, urgency, claimed_pickups, is_carrier=False
                )
                assignments[p.id] = Assignment(
                    role="return",
                    goal=detour_goal,
                    urgency=urgency,
                    priority_enemy_id=self._nearest_threat_to(own_f_pos, enemies, 420.0),
                    allow_player_hook_enemy=True,
                    goal_is_flag=(detour_goal == own_f_pos),
                    rocket_cmd=sc[1] if sc is not None else -1,
                    move_style=sc[2] if sc is not None else 0,
                    combat_mode=sc[4] if sc is not None else 2,
                )
            unassigned = unassigned[need_returners:]

        # ------------------------------------------------------------------
        # 3. TIGHT MULTI-STAGE RELAY ESCORT FOR OUR CARRIER
        # ------------------------------------------------------------------
        if we_carry and own_status == FlagStatus.AT_STAND and unassigned:
            carrier = players[our_carrier_id]
            c_pos = (carrier.x, carrier.y)

            closest_en_home = min(
                (geom.distance((e.x, e.y), own_stand) for e in enemies),
                default=999.0,
            )
            # Only anchor 1 defender home if an enemy is genuinely close to stealing our flag!
            if len(unassigned) >= 2 and closest_en_home < 26.0:
                defender = min(
                    unassigned,
                    key=lambda p: ally_to_own_stand[p.id]
                    - (P.def_sticky_bonus if p.id in self._defender_ids else 0.0),
                )
                unassigned.remove(defender)
                self._defender_ids.add(defender.id)
                sc = skill_cmds.get(defender.id) if skill_cmds else None
                d_goal, d_pri = self._defender_goal(
                    state,
                    defender,
                    enemies,
                    allies,
                    own_stand,
                    claimed_pickups,
                    closest_en_home,
                )
                assignments[defender.id] = Assignment(
                    role="defender",
                    goal=d_goal,
                    urgency=0.90,
                    priority_enemy_id=d_pri,
                    allow_player_hook_enemy=True,
                    rocket_cmd=sc[1] if sc is not None else -1,
                    move_style=sc[2] if sc is not None else 0,
                    combat_mode=sc[4] if sc is not None else 1,
                )

            # Sort remaining allies closest to carrier -> form TIGHT RELAY SWEEP AHEAD OF CARRIER!
            unassigned.sort(key=lambda p: geom.distance((p.x, p.y), c_pos))
            for idx, p in enumerate(unassigned):
                sc = skill_cmds.get(p.id) if skill_cmds else None
                threat_id = self._nearest_threat_to(c_pos, enemies, 460.0)
                if idx == 0:
                    # Primary relay partner: sweep 6 tiles ahead of carrier along escape path
                    # to clear blockers and INSTANTLY scoop the flag if dropped!
                    goal = geom.waypoint(c_pos, own_stand, 6)
                    urgency = 1.0
                elif threat_id >= 0:
                    threat = players[threat_id]
                    goal = (
                        0.55 * threat.x + 0.45 * carrier.x,
                        0.55 * threat.y + 0.45 * carrier.y,
                    )
                    urgency = 1.0
                else:
                    goal = geom.waypoint(c_pos, own_stand, 9)
                    urgency = 1.0
                if sc is not None and sc[3] == 2 and p.health + p.armor <= 6:
                    urgency = 0.70
                detour_goal = (
                    goal
                    if urgency >= 0.99
                    else self._maybe_pickup_detour(
                        state, p, goal, urgency, claimed_pickups, is_carrier=False
                    )
                )
                assignments[p.id] = Assignment(
                    role="escort",
                    goal=detour_goal,
                    urgency=urgency,
                    priority_enemy_id=threat_id,
                    allow_player_hook_enemy=True,
                    rocket_cmd=sc[1] if sc is not None else -1,
                    move_style=sc[2] if sc is not None else 0,
                    combat_mode=sc[4] if sc is not None else 2,
                )
            unassigned = []

        # ------------------------------------------------------------------
        # 4. DROPPED ENEMY FLAG SWARM (KEY TO HIGH CAPTURE CONVERSION!)
        # ------------------------------------------------------------------
        if enemy_status == FlagStatus.DROPPED and unassigned:
            ef_pos = (enemy_flag.x, enemy_flag.y)
            unassigned.sort(key=lambda p: ally_to_enemy_flag[p.id])
            # Send closest 2 allies straight onto the dropped enemy flag for relay chain!
            swarm_n = min(2, len(unassigned))
            for idx, p in enumerate(unassigned[:swarm_n]):
                sc = skill_cmds.get(p.id) if skill_cmds else None
                assignments[p.id] = Assignment(
                    role="attack",
                    goal=ef_pos,
                    urgency=1.0,
                    priority_enemy_id=self._nearest_threat_to(ef_pos, enemies, 440.0),
                    allow_player_hook_enemy=(ally_to_enemy_flag[p.id] > 18.0),
                    goal_is_flag=True,
                    rocket_cmd=sc[1] if sc is not None else -1,
                    move_style=sc[2] if sc is not None else 0,
                    combat_mode=sc[4] if sc is not None else 1,
                )
            unassigned = unassigned[swarm_n:]

        # ------------------------------------------------------------------
        # 5. NORMAL PLAY: ROTATING ACTIVE DEFENSE + HIGH-TEMPO MULTI-LANE ATTACK
        # ------------------------------------------------------------------
        if unassigned:
            score_diff = state.score[self.team] - state.score[1 - self.team]
            late_protect = state.ticks_left < 450 and score_diff > 0 and score_diff <= 105
            late_desperate = state.ticks_left < 400 and score_diff <= 0
            closest_en_home = min(
                (geom.distance((e.x, e.y), own_stand) for e in enemies),
                default=999.0,
            )

            if self.team_size == 1:
                p0 = unassigned[0]
                if own_status == FlagStatus.AT_STAND and (
                    late_protect
                    or (
                        closest_en_home < 26.0
                        and closest_en_home + 6.0 < ally_to_enemy_flag[p0.id]
                    )
                ):
                    num_defenders = 1
                else:
                    num_defenders = 0
            elif late_desperate and score_diff <= -100:
                num_defenders = 0
            elif late_protect:
                num_defenders = max(1, (len(unassigned) + 1) // 2)
            elif self.team_size <= 3:
                # High-tempo group-relay defense: anchor 1 defender when an enemy crosses into our
                # third of the map (stopping ctf5/ctf8 fast-sling steals) OR when RL requests defense;
                # otherwise ALL 3 players push together as a tight relay wave!
                threat_r = min(44.0, geom.flag_dist * 0.30)
                if own_status != FlagStatus.AT_STAND:
                    num_defenders = 0
                elif closest_en_home < threat_r:
                    num_defenders = 1
                elif skill_cmds is not None:
                    want_def = any(
                        skill_cmds.get(p.id, (0, 0, 0, 0, 0))[0] == 4 for p in unassigned
                    )
                    num_defenders = 1 if want_def else 0
                else:
                    num_defenders = 0
            else:
                threat_r = min(46.0, geom.flag_dist * 0.30)
                if own_status != FlagStatus.AT_STAND:
                    num_defenders = 0
                elif closest_en_home < threat_r:
                    num_defenders = min(2, max(1, self.team_size // 3))
                elif skill_cmds is not None and any(
                    skill_cmds.get(p.id, (0, 0, 0, 0, 0))[0] == 4 for p in unassigned
                ):
                    num_defenders = 1
                else:
                    num_defenders = 0

            num_defenders = min(num_defenders, len(unassigned))

            if num_defenders > 0:
                def def_key(p):
                    sticky = -P.def_sticky_bonus if p.id in self._defender_ids else 0.0
                    weapon_bonus = (
                        -5.0
                        if (p.has_weapon[Weapon.LASER] and p.ammo[Weapon.LASER] > 0)
                        else -3.0
                        if (p.has_weapon[Weapon.GRENADE] and p.ammo[Weapon.GRENADE] > 0)
                        else 0.0
                    )
                    # Allow SkillPolicyNet to bias who plays defense vs attack!
                    rl_bias = 0.0
                    if skill_cmds and p.id in skill_cmds:
                        if skill_cmds[p.id][0] == 4:
                            rl_bias = -14.0
                        elif skill_cmds[p.id][0] in (0, 1, 2):
                            rl_bias = 8.0
                    return ally_to_own_stand[p.id] + sticky + weapon_bonus + rl_bias

                unassigned.sort(key=def_key)
                chosen_defs = unassigned[:num_defenders]
                self._defender_ids = {d.id for d in chosen_defs}
                for d_idx, defender in enumerate(chosen_defs):
                    sc = skill_cmds.get(defender.id) if skill_cmds else None
                    d_goal, d_pri = self._defender_goal(
                        state,
                        defender,
                        enemies,
                        allies,
                        own_stand,
                        claimed_pickups,
                        closest_en_home,
                        secondary=(d_idx > 0),
                    )
                    assignments[defender.id] = Assignment(
                        role="defender",
                        goal=d_goal,
                        urgency=0.82,
                        priority_enemy_id=d_pri,
                        allow_player_hook_enemy=True,
                        rocket_cmd=sc[1] if sc is not None else -1,
                        move_style=sc[2] if sc is not None else 0,
                        combat_mode=sc[4] if sc is not None else 1,
                    )
                unassigned = unassigned[num_defenders:]
            else:
                self._defender_ids.clear()

            # Remaining allies are ATTACKERS — HIGH-TEMPO MULTI-LANE + RELAY PAIR!
            ef_pos = (enemy_flag.x, enemy_flag.y)
            unassigned.sort(key=lambda p: ally_to_enemy_flag[p.id])

            power_pickup_idx = self._find_power_objective(state, unassigned, claimed_pickups)
            used_flank = False

            for a_idx, attacker in enumerate(unassigned):
                sc = skill_cmds.get(attacker.id) if skill_cmds else None
                d_ef = ally_to_enemy_flag[attacker.id]
                ehp = attacker.health + attacker.armor
                edge_mode = False
                goal = ef_pos
                goal_is_flag = True

                # Apply SkillPolicyNet tactical route choice when loaded!
                if sc is not None:
                    role_cmd, rocket_cmd, move_style, detour_mode, combat_mode = sc
                    if role_cmd == 1 and geom.high_flank is not None and d_ef > 20.0:
                        fpt = geom.high_flank
                        if geom.distance((attacker.x, attacker.y), fpt) > 7.5 and d_ef > geom.distance(fpt, ef_pos) + 5.0:
                            goal = fpt
                            goal_is_flag = False
                    elif role_cmd == 2 and geom.edge_escape_waypoints and d_ef > 20.0:
                        ept = self._best_edge_waypoint((attacker.x, attacker.y), ef_pos)
                        if ept is not None:
                            goal = ept
                            goal_is_flag = False
                            edge_mode = True
                    elif role_cmd == 3 and a_idx > 0:
                        # Tight relay partner behind the lead attacker!
                        lead = unassigned[0]
                        goal = geom.waypoint((lead.x, lead.y), ef_pos, 4)
                        goal_is_flag = False
                    elif role_cmd == 5 and power_pickup_idx is not None and d_ef > 26.0:
                        pk = state.pickups[power_pickup_idx]
                        claimed_pickups.add(power_pickup_idx)
                        goal = (pk.x, pk.y)
                        goal_is_flag = False
                        power_pickup_idx = None

                    if detour_mode == 0 or late_desperate or d_ef < 18.0:
                        urgency = 1.0
                    elif detour_mode == 2:
                        urgency = 0.45
                    else:
                        urgency = 0.85
                else:
                    rocket_cmd = -1
                    move_style = 0
                    combat_mode = 1
                    # High-tempo heuristic (also BC warm-start teacher for Colab RL!)
                    if (
                        power_pickup_idx is not None
                        and a_idx == len(unassigned) - 1
                        and len(unassigned) >= 2
                        and d_ef > 32.0
                    ):
                        pk = state.pickups[power_pickup_idx]
                        claimed_pickups.add(power_pickup_idx)
                        goal = (pk.x, pk.y)
                        urgency = 0.78
                        goal_is_flag = False
                    else:
                        # Keep lead attacker DIRECT for high capture tempo & relay chain;
                        # split 2nd attacker on high flank or true pit edge-swing route!
                        flank_idx = self._flanker_state.get(attacker.id, -2)
                        if flank_idx == -2:
                            if a_idx % 2 == 1 and (geom.high_flank or (geom.has_death and geom.edge_escape_waypoints)):
                                flank_idx = 2 if (geom.has_death and geom.edge_escape_waypoints and (state.tick // 900) % 2 == 1) else 1
                            else:
                                flank_idx = 0
                            self._flanker_state[attacker.id] = flank_idx

                        if not used_flank and not late_desperate and d_ef > 24.0:
                            if flank_idx == 1 and geom.high_flank is not None:
                                fpt = geom.high_flank
                                if geom.distance((attacker.x, attacker.y), fpt) > 7.5 and d_ef > geom.distance(fpt, ef_pos) + 6.0:
                                    goal = fpt
                                    goal_is_flag = False
                                    used_flank = True
                                else:
                                    self._flanker_state[attacker.id] = 0
                            elif flank_idx == 2 and geom.edge_escape_waypoints:
                                ept = self._best_edge_waypoint((attacker.x, attacker.y), ef_pos)
                                if ept is not None:
                                    goal = ept
                                    goal_is_flag = False
                                    edge_mode = True
                                    used_flank = True
                                else:
                                    self._flanker_state[attacker.id] = 0

                        # Tighter detour discipline than v1 -> WAY higher flag pressure & capture rate!
                        has_power = (
                            (attacker.has_weapon[Weapon.GRENADE] and attacker.ammo[Weapon.GRENADE] >= 2)
                            or (attacker.has_weapon[Weapon.LASER] and attacker.ammo[Weapon.LASER] >= 2)
                            or (attacker.has_weapon[Weapon.SHOTGUN] and attacker.ammo[Weapon.SHOTGUN] >= 2)
                        )
                        if late_desperate or d_ef < 18.0:
                            urgency = 1.0
                        elif ehp <= 5:
                            urgency = 0.56
                        elif not has_power and d_ef > 30.0:
                            urgency = 0.60
                        else:
                            urgency = 0.88

                detour_goal = self._maybe_pickup_detour(
                    state, attacker, goal, urgency, claimed_pickups, is_carrier=False
                )
                assignments[attacker.id] = Assignment(
                    role="attack",
                    goal=detour_goal,
                    urgency=urgency,
                    priority_enemy_id=self._nearest_threat_to(ef_pos, enemies, 440.0),
                    allow_player_hook_enemy=(d_ef > 20.0),
                    goal_is_flag=(goal_is_flag and detour_goal == goal),
                    edge_escape_mode=edge_mode or (move_style == 1),
                    rocket_cmd=rocket_cmd,
                    move_style=move_style,
                    combat_mode=combat_mode,
                )

        return assignments

    def _best_edge_waypoint(
        self, start: tuple[float, float], target: tuple[float, float]
    ) -> tuple[float, float] | None:
        """Selects an intermediate cliff-edge / under-island hook-swing waypoint toward `target`."""
        geom = self.geom
        direct = geom.distance(start, target)
        best = None
        best_cost = direct * 1.48
        for ept in geom.edge_escape_waypoints:
            ds = geom.distance(start, ept)
            dt = geom.distance(ept, target)
            if ds < 8.0 or dt >= direct - 4.0:
                continue
            if ds + dt < best_cost:
                best_cost = ds + dt
                best = ept
        return best

    def _carrier_escape_goal(
        self,
        carrier,
        enemies,
        own_stand: tuple[float, float],
        skill_cmd: tuple[int, int, int, int, int] | None = None,
    ) -> tuple[tuple[float, float], bool]:
        """Chooses fastest/safest carrier escape route: direct, high-flank, or CLIFF-EDGE HOOK SWING!"""
        geom = self.geom
        c_pos = (carrier.x, carrier.y)
        home_d = geom.distance(c_pos, own_stand)
        if home_d < 20.0:
            return own_stand, False

        # Explicit RL policy route command (0=direct, 1=high_flank, 2=edge_drop_swing)
        if skill_cmd is not None:
            role_cmd = skill_cmd[0]
            if role_cmd == 0:
                return own_stand, False
            if role_cmd == 2 and geom.edge_escape_waypoints:
                ept = self._best_edge_waypoint(c_pos, own_stand)
                if ept is not None:
                    return ept, True
            elif role_cmd == 1 and geom.high_flank is not None:
                fpt = geom.high_flank
                df = geom.distance(c_pos, fpt)
                fh = geom.distance(fpt, own_stand)
                if df > 8.0 and fh < home_d - 4.0 and (df + fh) < home_d * 1.38:
                    return fpt, False
            return own_stand, False

        # Heuristic threat-aware escape: if chased closely or direct path is blockaded,
        # drop down the cliff edge (e.g. ctf5 underside!) and hook-swing away from chasers!
        wp_ahead = geom.waypoint(c_pos, own_stand, 10)
        chased_or_blocked = any(
            math.hypot(e.x - wp_ahead[0], e.y - wp_ahead[1]) < 260.0
            or (
                math.hypot(e.x - carrier.x, e.y - carrier.y) < 380.0
                and geom.map.line_of_sight(c_pos, (e.x, e.y))
            )
            for e in enemies
        )
        if not chased_or_blocked:
            return own_stand, False

        # Prefer clear cliff-edge hook-swing route when chased on maps with drop edges (ctf5/ctf6)!
        if geom.edge_escape_waypoints:
            best_edge = None
            best_score = -1e9
            for ept in geom.edge_escape_waypoints:
                df = geom.distance(c_pos, ept)
                fh = geom.distance(ept, own_stand)
                if df < 8.0 or fh >= home_d - 4.0 or (df + fh) > home_d * 1.48:
                    continue
                min_en = min((math.hypot(e.x - ept[0], e.y - ept[1]) for e in enemies), default=999.0)
                if min_en > 220.0:
                    sc = min(min_en, 600.0) * 0.2 - (df + fh - home_d) * 2.5
                    if sc > best_score:
                        best_score = sc
                        best_edge = ept
            if best_edge is not None:
                return best_edge, True

        # Fallback: clear high/low flank
        best_flank = None
        best_cost = home_d * 1.30
        for fpt in geom.flank_waypoints:
            df = geom.distance(c_pos, fpt)
            fh = geom.distance(fpt, own_stand)
            if df < 8.0 or fh >= home_d - 4.0 or (df + fh) > best_cost:
                continue
            if all(math.hypot(e.x - fpt[0], e.y - fpt[1]) > 250.0 for e in enemies):
                best_cost = df + fh
                best_flank = fpt
        return (best_flank or own_stand), False

    def _intercept_point(
        self, chaser, carrier, target_stand: tuple[float, float], lead_frac: float
    ) -> tuple[float, float]:
        geom = self.geom
        c_pos = (carrier.x, carrier.y)
        p_pos = (chaser.x, chaser.y)
        direct_d = geom.distance(p_pos, c_pos)
        if direct_d < 10.0:
            return c_pos

        ec_rem = geom.distance(c_pos, target_stand)
        if ec_rem < 6.0:
            return target_stand

        target_step = max(3, min(int(ec_rem * lead_frac), 36))
        wp = geom.waypoint(c_pos, target_stand, target_step)
        my_to_wp = geom.distance(p_pos, wp)
        car_to_wp = geom.distance(c_pos, wp)
        if my_to_wp <= car_to_wp + 10.0:
            return wp
        wp2 = geom.waypoint(c_pos, target_stand, min(int(ec_rem * 0.8), 48))
        if geom.distance(p_pos, wp2) <= geom.distance(c_pos, wp2) + 8.0:
            return wp2
        return c_pos

    def _defender_goal(
        self,
        state,
        defender,
        enemies,
        allies,
        own_stand: tuple[float, float],
        claimed_pickups: set[int],
        closest_en_home: float,
        secondary: bool = False,
    ) -> tuple[tuple[float, float], int]:
        geom = self.geom
        P = self.params
        d_pos = (defender.x, defender.y)

        hard_threat_r = min(P.def_hard_threat_cap, geom.flag_dist * P.def_hard_threat_frac)
        intruders = []
        for e in enemies:
            ed = geom.distance((e.x, e.y), own_stand)
            if ed < hard_threat_r:
                intruders.append((ed, e))
        intruders.sort(key=lambda item: item[0])

        if intruders:
            ed, closest_e = intruders[0]
            e_pos = (closest_e.x, closest_e.y)
            if ed < 16.0:
                goal = geom.waypoint(e_pos, own_stand, 2) if ed > 4.0 else e_pos
            else:
                goal = geom.waypoint(own_stand, e_pos, max(3, int(ed * 0.45)))
            goal = self._maybe_pickup_detour(
                state,
                defender,
                goal,
                0.94 if ed < 18.0 else 0.78,
                claimed_pickups,
                is_carrier=False,
            )
            return goal, closest_e.id

        # No enemy in our half! Push forward actively into midfield/attack support!
        power_play = len(allies) > len(enemies) and closest_en_home > geom.flag_dist * 0.34
        max_frac = P.def_power_play_frac if power_play else (
            min(0.72, P.def_sweeper_frac + 0.10) if secondary else min(0.64, P.def_sweeper_frac + 0.05)
        )
        safe_forward_limit = max(
            18.0,
            min(closest_en_home - P.def_recall_margin, geom.flag_dist * max_frac),
        )

        best_pk_idx = -1
        best_pk_score = -1e9
        for idx, pk in enumerate(state.pickups):
            if idx in claimed_pickups:
                continue
            hd = geom.pickup_home_dist[idx]
            if hd > safe_forward_limit:
                continue
            if not pk.available:
                if pk.type not in (PickupType.LASER, PickupType.GRENADE, PickupType.NINJA):
                    continue
                if pk.respawn_ticks > 65:
                    continue
            val = self._pickup_value(defender, pk.type)
            if val <= 0.0:
                continue
            dist = geom.distance(d_pos, (pk.x, pk.y))
            score = val * 12.0 - dist * 1.15 - hd * 0.20
            if not pk.available:
                score -= pk.respawn_ticks * 0.12
            if score > best_pk_score:
                best_pk_score = score
                best_pk_idx = idx

        if best_pk_idx >= 0 and best_pk_score > 7.0:
            claimed_pickups.add(best_pk_idx)
            pk = state.pickups[best_pk_idx]
            return (pk.x, pk.y), -1

        has_power = (
            (defender.has_weapon[Weapon.LASER] and defender.ammo[Weapon.LASER] > 0)
            or (defender.has_weapon[Weapon.GRENADE] and defender.ammo[Weapon.GRENADE] > 0)
            or (defender.has_weapon[Weapon.SHOTGUN] and defender.ammo[Weapon.SHOTGUN] > 0)
        )
        if has_power and (closest_en_home > geom.flag_dist * 0.44 or power_play):
            if power_play and safe_forward_limit > geom.flag_dist * 0.52:
                step = max(12, int(safe_forward_limit * 0.90))
                return geom.waypoint(own_stand, geom.enemy_stand, step), -1
            if geom.distance(geom.mid_sweeper_spot, own_stand) <= safe_forward_limit:
                return geom.mid_sweeper_spot, -1
            step = max(8, int(safe_forward_limit * 0.85))
            return geom.waypoint(own_stand, geom.enemy_stand, step), -1

        if secondary:
            return geom.waypoint(own_stand, geom.enemy_stand, min(16, int(geom.flag_dist * 0.25))), -1
        return geom.defender_perch, -1

    def _choose_stalemate_hold_spot(
        self, state, carrier, enemies, own_stand: tuple[float, float]
    ) -> tuple[float, float]:
        geom = self.geom
        c_pos = (carrier.x, carrier.y)
        own_flag = state.flags[self.team]
        near_stand_bonus = 20.0 if own_flag.status == FlagStatus.DROPPED else 0.0

        candidates = [own_stand] + geom.stalemate_spots
        best_spot = own_stand
        best_score = -1e9
        for spot in candidates:
            hd = geom.distance(spot, own_stand)
            cd = geom.distance(c_pos, spot)
            min_ed = min((geom.distance((e.x, e.y), spot) for e in enemies), default=60.0)
            score = min(min_ed, 40.0) * 1.8 - hd * 1.1 - cd * 0.35
            if spot == own_stand:
                score += near_stand_bonus
            if carrier.health < 10 or carrier.armor < 8:
                for pk in state.pickups:
                    if pk.available and pk.type in (PickupType.HEALTH, PickupType.ARMOR):
                        if math.hypot(pk.x - spot[0], pk.y - spot[1]) < 48.0:
                            score += 14.0 if (pk.type == PickupType.HEALTH and carrier.health < 8) else 7.0
            if score > best_score:
                best_score = score
                best_spot = spot
        return best_spot

    def _find_power_objective(self, state, attackers, claimed_pickups: set[int]) -> int | None:
        geom = self.geom
        best_idx = None
        best_score = 0.0
        for idx, pk in enumerate(state.pickups):
            if idx in claimed_pickups:
                continue
            if pk.type not in (PickupType.NINJA, PickupType.LASER):
                continue
            max_wait = 90 if pk.type == PickupType.NINJA else 35
            if not pk.available and pk.respawn_ticks > max_wait:
                continue
            for a in attackers:
                if pk.type == PickupType.LASER and a.has_weapon[Weapon.LASER] and a.ammo[Weapon.LASER] >= 5:
                    continue
                if pk.type == PickupType.NINJA and a.weapon == Weapon.NINJA:
                    continue
                d = geom.distance((a.x, a.y), (pk.x, pk.y))
                if d > 28.0:
                    continue
                base = 52.0 if pk.type == PickupType.NINJA else 22.0
                score = base - d * 1.05 - (pk.respawn_ticks * 0.25 if not pk.available else 0.0)
                if score > best_score:
                    best_score = score
                    best_idx = idx
        return best_idx

    def _pickup_value(self, player, ptype: int) -> float:
        P = self.params
        if ptype == PickupType.NINJA:
            return 5.5 if player.weapon != Weapon.NINJA else 0.0
        if ptype == PickupType.HEALTH:
            if player.health >= 10:
                return 0.0
            if player.health <= 4:
                return P.val_health_low
            if player.health <= 7:
                return P.val_health_mid
            return 1.2
        if ptype == PickupType.ARMOR:
            if player.armor >= 10:
                return 0.0
            if player.armor < 4:
                return min(P.val_armor_low, 3.0)
            if player.armor < 7:
                return min(P.val_armor_mid, 1.8)
            return 0.8
        weapon = WEAPON_PICKUP_MAP.get(ptype)
        if weapon is not None:
            got = bool(player.has_weapon[weapon])
            ammo = int(player.ammo[weapon])
            if weapon == Weapon.LASER:
                if not got or ammo <= 1:
                    return P.val_laser
                return 1.8 if ammo < 5 else 0.0
            if weapon == Weapon.GRENADE:
                if not got or ammo <= 1:
                    return P.val_grenade + 0.5  # Extra value for Grenade rocket-boosting & unhookable climbing!
                return 1.8 if ammo < 5 else 0.0
            if weapon == Weapon.SHOTGUN:
                if not got or ammo <= 1:
                    return P.val_shotgun
                return 1.0 if ammo < 4 else 0.0
        return 0.0

    def _maybe_pickup_detour(
        self,
        state,
        player,
        goal: tuple[float, float],
        urgency: float,
        claimed_pickups: set[int],
        is_carrier: bool,
    ) -> tuple[float, float]:
        geom = self.geom
        P = self.params
        here = (player.x, player.y)
        direct_d = geom.distance(here, goal)

        if direct_d < 6.0:
            return goal

        ehp = player.health + player.armor
        low_hp = player.health <= 5 or ehp <= 8
        if is_carrier:
            max_detour = P.carrier_detour_low if (low_hp and direct_d > 14.0) else P.carrier_detour_hi
            max_direct = 12.0 if low_hp else 8.0
        else:
            if urgency >= 0.94:
                max_detour = 2.4 if low_hp else 1.2
                max_direct = 9.0
            else:
                max_detour = (9.0 if low_hp else 6.5) * (1.18 - urgency) * min(P.attacker_detour_scale, 1.05)
                max_direct = 13.0 if low_hp else 10.5

        if max_detour < 1.1:
            return goal

        best_idx = -1
        best_score = 0.0
        for idx, pk in enumerate(state.pickups):
            if idx in claimed_pickups or not pk.available:
                continue
            edist = math.hypot(pk.x - player.x, pk.y - player.y)
            if edist > max_direct * 38.0:
                continue
            val = self._pickup_value(player, pk.type)
            if val <= 0.0:
                continue
            if is_carrier and pk.type in (PickupType.HEALTH, PickupType.ARMOR) and ehp <= 9:
                val *= 1.4
            pk_pos = (pk.x, pk.y)
            d_me_pk = geom.distance(here, pk_pos)
            if d_me_pk > max_direct:
                continue
            d_pk_goal = geom.distance(pk_pos, goal)
            detour_cost = d_me_pk + d_pk_goal - direct_d
            allowed = max_detour * (0.38 + 0.22 * val)
            if detour_cost > allowed:
                continue
            score = val * 3.5 - detour_cost * 1.35 - d_me_pk * 0.20
            if score > best_score:
                best_score = score
                best_idx = idx

        if best_idx >= 0:
            claimed_pickups.add(best_idx)
            pk = state.pickups[best_idx]
            return (pk.x, pk.y)
        return goal

    @staticmethod
    def _nearest_threat_to(point: tuple[float, float], enemies, max_dist: float) -> int:
        best_id = -1
        best_d = max_dist
        px, py = point
        for e in enemies:
            d = math.hypot(e.x - px, e.y - py)
            if d < best_d:
                best_d = d
                best_id = e.id
        return best_id
