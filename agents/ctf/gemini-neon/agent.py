"""Gemini Neon CTF agent for Teeworlds Arena.

Hybrid Neural-Guided + Exact 50Hz Physics Policy:
- Colab-trained SkillPolicyNet (policy_net.npz): 10 Hz multi-head RL controller choosing
  multi-lane route exploration, cliff-edge hook-swing escapes, grenade rocket-boost speed
  bursts, unhookable-wall rocket-climbs, relay/defense roles, and detour tempo.
- Colab-trained MotionPredictor (motion_net.npz): 5-horizon nonlinear enemy trajectory
  correction network for surgical aiming against erratic RL and hooking opponents.
- Exact 50Hz Teeworlds 0.7.5 physics engine: horizontal hook-slinging, overhang climbing,
  edge-drop Tarzan hook-swinging, grenade rocket-boosts & unhookable-wall climbing,
  simultaneous hook+shoot, 1-bounce laser banks, corner-splash grenades, and relay chains.
"""

from __future__ import annotations

import math

import numpy as np

from arena import Context, FlagStatus, Input, State

from _combat import CombatController
from _geom import MapGeometry
from _movement import MovementController
from _nn import (
    POLICY_FRAME_SKIP,
    POLICY_OBS_DIM,
    MotionPredictor,
    SkillPolicyNet,
    extract_skill_obs,
)
from _params import Params, load_params
from _tactics import TacticalPlanner


class Agent:
    def __init__(
        self,
        context: Context,
        params: Params | None = None,
        motion_net: MotionPredictor | None = None,
        policy_net: SkillPolicyNet | None = None,
    ):
        self.context = context
        self.params = params if params is not None else load_params()
        self.geom = MapGeometry(context.map)
        self.motion_net = motion_net if motion_net is not None else MotionPredictor()
        self.policy_net = policy_net if policy_net is not None else SkillPolicyNet()
        self.planner = TacticalPlanner(context.team, context.team_size, self.geom, self.params)
        self.movement = MovementController(self.geom, self.params)
        self.combat = CombatController(context.team, self.geom, self.params, self.motion_net)
        self._cached_skills: dict[int, tuple[int, int, int, int, int]] = {}
        self._last_skill_tick: int = -999
        self.last_rocket_events: dict[int, tuple[bool, bool]] = {}

    def observe_skills(self, state: State) -> tuple[np.ndarray, list[int]]:
        """Computes batched (team_size, POLICY_OBS_DIM) observations for SkillPolicyNet."""
        players = state.players
        player_ids = self.context.players
        enemy_ids = self.context.enemies
        self.geom.init_landmarks(state, self.context.team)

        allies = [players[i] for i in player_ids if players[i].alive]
        enemies = [players[i] for i in enemy_ids if players[i].alive]
        own_f = state.flags[self.context.team]
        en_f = state.flags[1 - self.context.team]

        obs = np.zeros((self.context.team_size, POLICY_OBS_DIM), dtype=np.float32)
        pids = list(player_ids)
        for idx, pid in enumerate(pids):
            me = players[pid]
            if not me.alive:
                continue
            am_carrier = en_f.status == FlagStatus.CARRIED and en_f.carrier == pid
            primary = self.geom.own_stand if am_carrier else (en_f.x, en_f.y)
            wp9 = self.geom.waypoint((me.x, me.y), primary, 9)
            cur_dir = 1 if (wp9[0] - me.x) >= 0.0 else -1
            can_rs = self.combat.find_rocket_speed_aim(me, cur_dir) is not None
            can_rc = self.combat.find_rocket_climb_aim(me, wp9[0] - me.x) is not None
            can_ed = bool(self.geom.edge_escape_waypoints) and (
                self.geom.is_pit_below(me.x, me.y)
                or any(
                    self.geom.distance((me.x, me.y), ept) < 42.0
                    for ept in self.geom.edge_escape_waypoints
                )
            )
            obs[idx] = extract_skill_obs(
                state=state,
                players=players,
                me=me,
                allies=allies,
                enemies=enemies,
                team=self.context.team,
                team_size=self.context.team_size,
                geom=self.geom,
                can_rocket_speed=can_rs,
                can_rocket_climb=can_rc,
                can_edge_drop=can_ed,
            )
        return obs, pids

    def act(self, state: State) -> list[Input]:
        skill_cmds = None
        if self.policy_net is not None and self.policy_net.loaded:
            if state.tick - self._last_skill_tick >= POLICY_FRAME_SKIP or not self._cached_skills:
                obs, pids = self.observe_skills(state)
                acts = self.policy_net.act_batch(obs)
                self._cached_skills = {
                    pid: (
                        int(acts[idx, 0]),
                        int(acts[idx, 1]),
                        int(acts[idx, 2]),
                        int(acts[idx, 3]),
                        int(acts[idx, 4]),
                    )
                    for idx, pid in enumerate(pids)
                }
                self._last_skill_tick = state.tick
            skill_cmds = self._cached_skills
        return self.act_with_skills(state, skill_cmds)

    def act_with_skills(
        self,
        state: State,
        skill_cmds: dict[int, tuple[int, int, int, int, int]] | None,
    ) -> list[Input]:
        """Executes one 50 Hz tick given optional per-player skill commands."""
        players = state.players
        player_ids = self.context.players
        enemy_ids = self.context.enemies

        enemies = [players[i] for i in enemy_ids if players[i].alive]
        self.combat.begin_tick(state, enemies)
        assignments = self.planner.plan(
            state, players, player_ids, enemy_ids, skill_cmds=skill_cmds
        )
        self.last_rocket_events.clear()

        inputs: list[Input] = []
        for pid in player_ids:
            me = players[pid]
            if not me.alive:
                self.movement.mark_dead(pid)
                self.combat.mark_dead(pid)
                inputs.append(Input())
                continue

            assignment = assignments.get(pid)
            if assignment is None:
                inputs.append(Input())
                continue

            action = Input()
            is_carrier = assignment.role in ("carrier", "stale_carrier")

            # 1. Predict incoming grenades & reactive reload-timed shot jukes
            dodge_dir, dodge_jump = self.combat.compute_dodge(state, me, enemies, is_carrier)

            # 2. Movement + terrain hook-slinging / edge-drop swings / unhookable climb detection
            launched_terrain_hook, emergency_pit, want_rocket_climb, hook_is_critical = (
                self.movement.compute(
                    state=state,
                    players=players,
                    enemies=enemies,
                    me=me,
                    goal=assignment.goal,
                    dodge_dir=dodge_dir,
                    dodge_jump=dodge_jump,
                    allow_terrain_hook=True,
                    goal_is_flag=assignment.goal_is_flag,
                    edge_escape_mode=assignment.edge_escape_mode,
                    move_style=assignment.move_style,
                    action=action,
                )
            )

            # 3. Offensive player-hooking (enemy carrier stop, pit pulls, defender peels)
            launched_player_hook = self.combat.handle_player_hook(
                state=state,
                players=players,
                me=me,
                enemies=enemies,
                role=assignment.role,
                allow_hook_enemy=assignment.allow_player_hook_enemy,
                emergency_pit=emergency_pit,
                launched_terrain_hook=launched_terrain_hook,
                move_style=assignment.move_style,
                action=action,
            )

            # 4. Combat + rocket-boost speed + unhookable-wall rocket-climb
            # Give ready lethal shots priority over non-critical routine horizontal sling hooks!
            aim_locked = (launched_terrain_hook and hook_is_critical) or launched_player_hook
            did_rs, did_rc = self.combat.fight(
                state=state,
                players=players,
                me=me,
                enemies=enemies,
                goal=assignment.goal,
                role=assignment.role,
                priority_enemy_id=assignment.priority_enemy_id,
                aim_locked_for_hook=aim_locked,
                is_carrier=is_carrier,
                emergency_pit=emergency_pit,
                want_rocket_climb=want_rocket_climb,
                rocket_cmd=assignment.rocket_cmd,
                combat_mode=assignment.combat_mode,
                action=action,
            )
            self.movement.sync_jump(pid, action.jump)
            if (did_rs or did_rc) and action.fire == 1:
                self.last_rocket_events[pid] = (did_rs, did_rc)

            if not (math.isfinite(action.aim_x) and math.isfinite(action.aim_y)) or (
                abs(action.aim_x) < 1e-4 and abs(action.aim_y) < 1e-4
            ):
                action.aim_x = 1.0
                action.aim_y = 0.0

            inputs.append(action)

        return inputs
