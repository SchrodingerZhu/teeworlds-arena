"""Smallest useful agent: it runs to the nearest enemy and shoots.

Copy this folder to agents/solofng/<your-name> and change it.
"""

import math

from arena.solofng import Context, Input, State, Weapon


class Agent:
    def __init__(self, context: Context):
        self.context = context

    def act(self, state: State) -> Input:
        me = state.players[self.context.player]
        enemies = [state.players[i] for i in self.context.enemies]
        targets = [p for p in enemies if p.alive and not p.frozen_ticks]
        if not me.alive or not targets:
            return Input()

        here = me.x, me.y
        enemy = min(targets, key=lambda p: math.dist(here, (p.x, p.y)))
        goal = enemy.x, enemy.y
        x, y = self.context.map.waypoint(here, goal)
        dx, dy = x - me.x, y - me.y
        margin = 1 if me.grounded and dy > 0 else 8  # to go down, the player must leave the edge completely
        return Input(
            direction=(dx > margin) - (dx < -margin),
            jump=dy < -16 and state.tick % 10 < 5,
            fire=self.context.map.line_of_sight(here, goal),
            weapon=Weapon.LASER,
            aim_x=enemy.x - me.x,
            aim_y=enemy.y - me.y,
        )
