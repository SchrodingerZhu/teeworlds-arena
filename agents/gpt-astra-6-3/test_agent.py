"""Run with python -m pytest agents/gpt-astra-6-3."""

from contextlib import closing
from pathlib import Path

import pytest

from arena import BLUE, RED, Context, FlagStatus, Map, Weapon
from arena.agent import load_agent_class
from arena.match import Match

Agent = load_agent_class(Path(__file__).parent)


@pytest.mark.parametrize("team", [RED, BLUE])
@pytest.mark.parametrize("map_name", [f"ctf{i}" for i in range(1, 9)])
def test_solo_round_trip(team, map_name):
    arena_map = Map(map_name)
    agent = Agent(Context(team, 1, arena_map, 1))
    with closing(Match(arena_map, 1, 1, 3000)) as game:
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


def test_motion_prediction_reflects_horizontal_velocity():
    # Use a stretch of open air so the wall probes are symmetric.
    arena_map = Map("ctf1")
    agent = Agent(Context(RED, 1, arena_map, 1))
    with closing(Match(arena_map, 1, 1, 100)) as game:
        players = game.state.players
        for p, direction in zip(players, [-1, 1]):
            p.x, p.y = 16 * 32, 10 * 32
            p.vx, p.vy = 10 * direction, -2
            p.aim_x, p.aim_y = direction, 0
            p.grounded = 0
        agent.motion.observe(players)
        left = agent.motion.displacement(players[0], 5)
        right = agent.motion.displacement(players[1], 5)
        assert right[0] > 0
        assert left == pytest.approx((-right[0], right[1]))


def test_escort_moves_ahead_of_the_carrier():
    arena_map = Map("ctf1")
    agent = Agent(Context(BLUE, 2, arena_map, 1))
    with closing(Match(arena_map, 2, 1, 100)) as game:
        other, own = game.state.flags
        carrier, escort = game.state.players[2:]
        other.status, other.carrier = FlagStatus.CARRIED, carrier.id
        carrier.x, carrier.y = other.x, other.y
        goals = agent.assign([carrier, escort], [], own, other)
        home = own.stand_x, own.stand_y
        assert goals[carrier.id] == home
        assert goals[escort.id] == arena_map.waypoint((carrier.x, carrier.y), home, 8)


def test_dodge_only_incoming_enemy_fire():
    arena_map = Map("ctf1")
    agent = Agent(Context(RED, 1, arena_map, 1))
    with closing(Match(arena_map, 1, 1, 100)) as game:
        state = game.state
        me, enemy = state.players
        me.x, me.y = 30 * 32, 41 * 32
        me.grounded = 1
        enemy.alive = 0
        state.num_projectiles = 1
        shot = state.projectiles[0]
        shot.weapon = Weapon.GUN
        shot.x, shot.y = me.x + 220, me.y
        shot.vx, shot.vy = -44, 0
        shot.team = BLUE
        assert agent.act(state)[0].jump
        shot.team = RED
        assert not agent.act(state)[0].jump
        shot.team, shot.vx = BLUE, 44
        assert not agent.act(state)[0].jump
