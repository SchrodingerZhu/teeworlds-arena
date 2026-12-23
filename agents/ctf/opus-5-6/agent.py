"""Policy trained with self-play. arena/ctf/train.py writes policy.npz."""

from contextlib import closing
from pathlib import Path

import numpy as np

from arena.ctf import Context, Input, State
from arena.ctf.match import Match
from arena.ctf.policy import FRAME_SKIP, Policy, decode, observe


class Agent:
    def __init__(self, context: Context):
        self.context = context
        self.policy = Policy(Path(__file__).parent / "policy.npz")
        self.random = np.random.default_rng([context.seed, context.team])
        self.actions = None
        self.next_decision = 0
        # The first look at a map finds its routes. On a large map this takes longer than a turn.
        with closing(Match(context.map, context.team_size, context.seed, 1)) as match:
            observe(context.map, match.state, context.players)

    def act(self, state: State) -> list[Input]:
        players = self.context.players
        # The clock starts again when a live server starts a new match.
        if self.actions is None or not 0 < self.next_decision - state.tick <= FRAME_SKIP:
            self.actions = self.policy.sample(observe(self.context.map, state, players), self.random)
            self.next_decision = state.tick + FRAME_SKIP
        return [decode(self.context.map, state, p, a) for p, a in zip(players, self.actions)]
