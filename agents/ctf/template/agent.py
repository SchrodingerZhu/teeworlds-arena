"""Smallest useful agent: everybody runs to the enemy flag and brings it home.

Copy this folder to agents/<your-name> and change it.
"""

from arena.ctf import Context, FlagStatus, Input, State


class Agent:
    def __init__(self, context: Context):
        self.context = context

    def act(self, state: State) -> list[Input]:
        return [self.control(state, i) for i in self.context.players]

    def control(self, state: State, index: int) -> Input:
        me = state.players[index]
        if not me.alive:
            return Input()

        own_flag = state.flags[self.context.team]
        enemy_flag = state.flags[1 - self.context.team]
        if enemy_flag.status == FlagStatus.CARRIED and enemy_flag.carrier == index:
            goal = own_flag.stand_x, own_flag.stand_y
        else:
            goal = enemy_flag.x, enemy_flag.y

        x, y = self.context.map.waypoint((me.x, me.y), goal)
        dx, dy = x - me.x, y - me.y
        return Input(
            direction=(dx > 8) - (dx < -8),
            jump=dy < -16 and state.tick % 10 < 5,
            aim_x=dx,
            aim_y=dy,
        )
