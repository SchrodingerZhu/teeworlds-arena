"""Gemini team CTF agent for Teeworlds Arena.

Coordinated multi-agent policy combining:
- Exact Teeworlds 0.7.5 physics (horizontal hook-slinging, overhang climbing,
  Tarzan pit-crossing, zero-latency double-jump, death-pit recovery, stall guard,
  and flag-carrier grenade rocket-jump escape bursts)
- Simultaneous hook + independent aiming/firing while swinging or holding enemies
- Exact ballistic leading (21u muzzle offset, curvature, target gravity, arc
  clearance), indirect corner-splash & over-hill grenades, 1-bounce laser bank
  shots, armor-piercing weapon selection with zero-latency switch-and-fire &
  gun ammo-regen discipline, and reactive reload-timed shot juking
- Dynamic team-wide CTF tactics for 1v1 through 8v8 across all CTF maps
  (hysteresis-stabilized elastic power-play defense, multi-lane flank discovery,
  wave-sync breaching, tight carrier relay escort, capture-denial grabs, split
  interception, stalemate holding, and league-optimized tactical parameters).
"""

from __future__ import annotations

import math

from arena import Context, Input, State

from _combat import CombatController
from _geom import MapGeometry
from _movement import MovementController
from _params import Params, load_params
from _tactics import TacticalPlanner


class Agent:
    def __init__(self, context: Context, params: Params | None = None):
        self.context = context
        self.params = params if params is not None else load_params()
        self.geom = MapGeometry(context.map)
        self.planner = TacticalPlanner(context.team, context.team_size, self.geom, self.params)
        self.movement = MovementController(self.geom, self.params)
        self.combat = CombatController(context.team, self.geom, self.params)

    def act(self, state: State) -> list[Input]:
        players = state.players
        player_ids = self.context.players
        enemy_ids = self.context.enemies

        enemies = [players[i] for i in enemy_ids if players[i].alive]
        assignments = self.planner.plan(state, players, player_ids, enemy_ids)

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

            # 2. Movement + terrain hook-slinging / climbing / pit crossing & recovery
            launched_terrain_hook, emergency_pit = self.movement.compute(
                state=state,
                players=players,
                enemies=enemies,
                me=me,
                goal=assignment.goal,
                dodge_dir=dodge_dir,
                dodge_jump=dodge_jump,
                allow_terrain_hook=True,
                goal_is_flag=assignment.goal_is_flag,
                action=action,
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
                action=action,
            )

            # 4. Combat + carrier rocket-jump escape (independent aim while hook is flying/attached!)
            aim_locked = launched_terrain_hook or launched_player_hook
            self.combat.fight(
                state=state,
                players=players,
                me=me,
                enemies=enemies,
                goal=assignment.goal,
                priority_enemy_id=assignment.priority_enemy_id,
                aim_locked_for_hook=aim_locked,
                is_carrier=is_carrier,
                action=action,
            )

            # Sanitize aim vector against zero/NaN
            if not (math.isfinite(action.aim_x) and math.isfinite(action.aim_y)) or (
                abs(action.aim_x) < 1e-4 and abs(action.aim_y) < 1e-4
            ):
                action.aim_x = 1.0
                action.aim_y = 0.0

            inputs.append(action)

        return inputs
