"""Run with python -m pytest agents/ctf/gpt-astra-6-3."""

import os
from contextlib import closing
from pathlib import Path

import pytest

from arena import BLUE, RED, Context, FlagStatus, HookState, Input, Map, Weapon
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
        lead = round(agent.mobility.params.escort_lead)
        assert 4 <= lead <= 14
        start = carrier.x, carrier.y
        assert goals[escort.id] == arena_map.waypoint(start, home, lead)
        assert arena_map.distance(goals[escort.id], home) < arena_map.distance(start, home)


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


def test_boost_safety_and_reset():
    arena_map = Map("ctf5")
    agent = Agent(Context(RED, 1, arena_map, 1))
    with closing(Match(arena_map, 1, 1, 100)) as game:
        me, enemy = game.state.players
        me.x, me.y = 89.5 * 32, 56.5 * 32
        me.grounded, me.weapon, me.ammo[Weapon.GRENADE] = 1, Weapon.GRENADE, 2
        goal = 106.5 * 32, 30.5 * 32
        move = Input(direction=1)
        mobility = agent.mobility
        # Make the model favor a vertical jump regardless of its training stage.
        mobility.net[-1][0] = 1000
        me.health = 3
        assert mobility.launch(me, goal, move, 0, False, []) is move
        me.health, me.reload_ticks = 10, 2
        assert mobility.launch(me, goal, move, 1, False, []) is move
        me.reload_ticks = 0
        enemy.x, enemy.y = me.x + 100, me.y
        assert mobility.launch(me, goal, move, 2, False, [enemy]) is move
        jump = mobility.launch(me, goal, move, 3, False, [])
        assert jump.jump and not jump.fire
        me.vy = -12
        shot = mobility.launch(me, goal, move, 4, False, [])
        assert shot.fire and shot.weapon == Weapon.GRENADE and shot.aim_y > 0
        assert mobility.launch(me, goal, move, 5, False, []) is move
        mobility.reset(me.id)
        assert mobility.launch(me, goal, move, 6, False, []).jump
        me.health = 2
        assert mobility.launch(me, goal, move, 7, False, []) is move


@pytest.fixture(scope="module")
def place():
    """Start a physics test at a known point without changing the arena."""
    path = os.environ.get("ASTRA_HELPER")
    if not path:
        pytest.skip("Set ASTRA_HELPER to the compiled scenarios.cpp library")
    from train_boost import placement

    return placement(path)


@pytest.mark.parametrize("team", [RED, BLUE])
def test_rocket_climb_to_laser(place, team):
    arena_map = Map("ctf5")
    agent = Agent(Context(team, 1, arena_map, 1))
    with closing(Match(arena_map, 1, 1, 320)) as game:
        place(game._handle, team, (196.5 if team else 72.5) * 32, 74.5 * 32,
              0, Weapon.GRENADE, False)
        place(game._handle, 1 - team, 134.5 * 32, 70.5 * 32, 10, Weapon.GUN, False)
        game.step()
        me = game.state.players[team]
        shots = []
        while game.state.ticks_left and not me.ammo[Weapon.LASER]:
            move, = agent.act(game.state)
            if move.fire and move.weapon == Weapon.GRENADE:
                shots.append(me.y / 32)
            game.inputs[team] = move
            game.step()
            assert me.alive
        assert len(shots) == 2 and shots[0] > 55 and shots[1] < 38
        assert me.ammo[Weapon.LASER] and me.y < 32 * 32


@pytest.mark.parametrize("team", [RED, BLUE])
def test_drop_hook_and_capture(place, team):
    arena_map = Map("ctf5")
    agent = Agent(Context(team, 1, arena_map, 1))
    with closing(Match(arena_map, 1, 1, 1200)) as game:
        flag = game.state.flags[1 - team]
        place(game._handle, team, flag.stand_x, flag.stand_y, 10, Weapon.GRENADE, True)
        place(game._handle, 1 - team, (48 if team else 221) * 32, 61.5 * 32,
              0, Weapon.GUN, False)
        game.step()
        me = game.state.players[team]
        hooked_below = False
        while game.state.ticks_left and not me.flag_captures:
            game.inputs[team], = agent.act(game.state)
            if me.y > 68 * 32 and me.hook_state == HookState.ATTACHED and me.hooked_player < 0:
                hooked_below = True
            game.step()
            assert me.alive
        assert hooked_below and me.flag_captures
