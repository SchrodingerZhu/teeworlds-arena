"""Run with python -m pytest agents/relay."""

from contextlib import closing

import pytest

from arena import BLUE, RED, Context, FlagStatus, Map
from arena.match import Match
from agents.relay.agent import Agent


@pytest.mark.parametrize("team", [RED, BLUE])
def test_solo_round_trip(team):
    arena_map = Map("ctf1")
    agent = Agent(Context(team, 1, arena_map, 1))
    with closing(Match(arena_map, 1, 1, 1500)) as game:
        while game.state.ticks_left and not game.state.players[team].flag_captures:
            (game.inputs[team],) = agent.act(game.state)
            game.step()
        assert game.state.players[team].flag_captures


@pytest.mark.parametrize("size", [1, 3])
def test_recover_own_flag_when_both_are_taken(size):
    arena_map = Map("ctf3")
    agent = Agent(Context(RED, size, arena_map, 1))
    with closing(Match(arena_map, size, 1, 100)) as game:
        own, other = game.state.flags
        players = game.state.players
        own.status = other.status = FlagStatus.CARRIED
        own.carrier, other.carrier = size, 0
        own.x, own.y = players[size].x, players[size].y
        other.x, other.y = players[0].x, players[0].y
        goals = agent.assign(players[:size], players[size:], own, other)
        if size > 1:
            assert goals.pop(0) == (own.stand_x, own.stand_y)
        assert set(goals.values()) == {(own.x, own.y)}
