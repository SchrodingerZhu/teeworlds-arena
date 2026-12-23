"""Solofng agent: a learned policy moves the player, and exact rules aim the laser."""

from math import hypot
from pathlib import Path

import numpy as np
from features import HAMMER_NEAR, HAMMER_REACH, HOOK_NEAR, RAY_ANGLES, RAYS, Memory, enemy_features, own_features
from geometry import World
from policy import HEADS, Policy
from shots import bounce_shot, direct_shot

from arena.solofng import Context, HookState, Input, State, Weapon

DECISION_TICKS = 2
TEMPERATURE = 0.6  # below 1, the agent takes the best choices more often than in the training
HOOK_START, HOOK_SPEED = 42, 80
MOVE, JUMP, HOOK, HAMMER, BOUNCE = range(len(HEADS))


class PlayerView:
    """The values of one player as Python numbers. Access to the state is slower."""

    __slots__ = (
        "index alive x y vx vy frozen touched_by weapon laser_reload hammer_reload grounded air_jump_used "
        "hook_state hook_x hook_y hooked"
    ).split()

    def __init__(self, p):
        self.index, self.alive = p.id, p.alive
        self.x, self.y, self.vx, self.vy = p.x, p.y, p.vx, p.vy
        self.frozen, self.touched_by, self.weapon = p.frozen_ticks, p.last_touched_by, p.weapon
        reload = p.reload_ticks
        self.laser_reload, self.hammer_reload = reload[Weapon.LASER], reload[Weapon.HAMMER]
        self.grounded, self.air_jump_used = p.grounded, p.air_jump_used
        self.hook_state, self.hook_x, self.hook_y = p.hook_state, p.hook_x, p.hook_y
        self.hooked = p.hooked_player


class Decision:
    """The choices of the policy. They stay the same until the next decision."""

    def __init__(self, choices, target, aim, bounce):
        self.choices = choices
        self.target = target  # index of the enemy for the hook, or None
        self.aim = aim  # direction of the hook if there is no target
        self.bounce = bounce


IDLE = Decision([1, 0, 0, 0, 0], None, 0, None)


class Agent:
    def __init__(self, context: Context):
        self.context = context
        self.world = World(context.map)
        self.world.prepare_paths()
        self.policy = Policy(Path(__file__).parent / "weights.npz", self.world)
        self.random = np.random.default_rng([context.seed, context.player])
        self.memory = Memory()
        self.decision = IDLE

    def act(self, state: State) -> Input:
        players = [PlayerView(p) for p in state.players]
        me = players[self.context.player]
        memory = self.memory
        memory.hook_ticks = memory.hook_ticks + 1 if me.hook_state != HookState.IDLE else 0
        action = Input(weapon=Weapon.LASER, aim_x=1)
        if me.alive and not me.frozen:
            decide = state.tick % DECISION_TICKS == 0
            shot = None if me.laser_reload else direct_shot(self.world, me, players)
            if decide:
                self.decision = self.decide(me, players, shot)
            self.follow(self.decision, me, players, shot, decide, action)
        else:
            self.decision = IDLE
        memory.jump, memory.direction = action.jump, action.direction
        return action

    def decide(self, me, players, shot) -> Decision:
        bounce = None
        if not me.laser_reload and me.weapon == Weapon.LASER and shot is None:
            bounce = bounce_shot(self.world, me, players)
        enemies = [p for p in players if p.alive and p is not me]
        own = own_features(self.world, me, enemies, players, bounce, self.memory)
        fixed, pointer = self.policy(
            self.world.tile_index(me.x, me.y), own, enemy_features(self.world, me, enemies, players, bounce)
        )
        choices, start = [], 0
        for size in HEADS:
            choices.append(self.choose(fixed[start : start + size]))
            start += size
        near = [hypot(e.x - me.x, e.y - me.y) for e in enemies]
        choices[HAMMER] &= any(away < HAMMER_NEAR for away in near)
        choices[BOUNCE] &= bounce is not None
        target, aim = None, 0
        if choices[HOOK] and me.hook_state == HookState.IDLE:
            pointer[[away >= HOOK_NEAR for away in near]] = -np.inf
            aim = self.choose(np.concatenate([fixed[start:], pointer]))
            if aim >= RAYS:
                target, aim = enemies[aim - RAYS].index, 0
        return Decision(choices, target, RAY_ANGLES[aim], bounce)

    def choose(self, values: np.ndarray) -> int:
        """A random choice with the probabilities of the policy."""
        if TEMPERATURE == 0:
            return int(values.argmax())
        sums = np.exp((values - values.max()) / TEMPERATURE).cumsum()
        return int(sums.searchsorted(self.random.random() * sums[-1], "right"))

    def follow(self, decision: Decision, me, players, shot, first_tick: bool, action: Input) -> None:
        """Fills in the input. The laser comes before the hammer, and the hammer before the hook."""
        choices = decision.choices
        action.direction = choices[MOVE] - 1
        action.jump = choices[JUMP]
        action.hook = choices[HOOK]
        if decision.target is None:
            action.aim_x, action.aim_y = np.cos(decision.aim), np.sin(decision.aim)
        else:  # to the place where the hook meets the enemy
            enemy = players[decision.target]
            ticks = max(0, hypot(enemy.x - me.x, enemy.y - me.y) - HOOK_START) / HOOK_SPEED
            action.aim_x = enemy.x + enemy.vx * ticks - me.x
            action.aim_y = enemy.y + enemy.vy * ticks - me.y

        if shot:
            if me.weapon == Weapon.LASER:
                self.fire(me, shot, action)
        elif choices[BOUNCE] and first_tick:
            self.fire(me, decision.bounce[1], action)
        elif choices[HAMMER]:
            action.weapon = Weapon.HAMMER
            self.swing(me, players, action)

    def swing(self, me, players, action: Input) -> None:
        """Hits a player near this one. A frozen player comes first."""
        near = [
            (not p.frozen, away, p.index)
            for p in players
            if p is not me and p.alive and (away := hypot(p.x - me.x, p.y - me.y)) < HAMMER_REACH
        ]
        if near and me.weapon == Weapon.HAMMER and not me.hammer_reload:
            target = players[min(near)[2]]
            self.fire(me, (target.x - me.x + 1e-3, target.y - me.y), action)

    def fire(self, me, aim, action: Input) -> None:
        action.fire = 1
        action.aim_x, action.aim_y = aim
        if me.hook_state == HookState.IDLE:
            action.hook = 0  # the hook uses the same aim, so it waits for the next tick
