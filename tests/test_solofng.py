from contextlib import closing
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest

from arena.agent import load_agent_class
from arena.solofng import SPIKE_POINTS, Context, Input, Map, Tile, Weapon
from arena.solofng.game import SoloFng
from arena.solofng.match import Match

AGENTS = Path(__file__).parent.parent / "agents" / "solofng"
MAP = "ctf5_solofng"


def random_match(seed: int, ticks: int = 400) -> bytes:
    random = np.random.default_rng(seed)
    with closing(Match(Map(MAP), 4, seed, 10_000)) as match:
        for _ in range(ticks):
            for i in range(4):
                direction, jump, hook, fire, weapon = random.integers([-1, 0, 0, 0, 0], [2, 2, 2, 2, 6])
                match.inputs[i] = Input(direction, jump, hook, fire, weapon, *random.normal(size=2))
            match.step()
        return bytes(match.state)


def test_players_start_alive_with_laser():
    with closing(Match(Map(MAP), 5, 1, 100)) as match:
        assert match.state.ticks_left == 100
        assert len(match.state.players) == 5
        assert all(p.alive and not p.frozen_ticks and p.weapon == Weapon.LASER for p in match.state.players)


def test_same_seed_gives_same_match():
    assert random_match(3) == random_match(3)
    assert random_match(3) != random_match(4)


def test_player_can_shoot_at_the_start():
    with closing(Match(Map(MAP), 2, 1, 100)) as match:
        match.inputs[0] = Input(fire=1, weapon=Weapon.LASER, aim_x=1)
        match.step()  # the server does not shoot on the first input of a player
        assert match.step().players[0].reload_ticks[Weapon.LASER]


def first_frozen_players(seed: int) -> list[int]:
    arena_map = Map(MAP)
    agents = [load_agent_class(AGENTS / "template")(Context(i, 2, arena_map, seed)) for i in range(2)]
    with closing(Match(arena_map, 2, seed, 3000)) as match:
        while match.state.ticks_left and not any(p.frozen_ticks for p in match.state.players):
            match.inputs[:] = [agent.act(match.state) for agent in agents]
            match.step()
        return [p.id for p in match.state.players if p.frozen_ticks]


def test_index_does_not_decide_who_shoots_first():
    assert {i for seed in range(12) for i in first_frozen_players(seed)} == {0, 1}


def test_schedule_gives_each_pair_of_agents_both_orders():
    agents = [Path(name) for name in "abc"]
    orders = [order for order, _, _ in SoloFng().schedule(agents, [MAP], 6)]
    for a, b in permutations(agents, 2):
        assert sum(order.index(a) < order.index(b) for order in orders) == 3


def test_only_one_match_at_a_time():
    with closing(Match(Map(MAP), 2, 1, 100)), pytest.raises(RuntimeError):
        Match(Map(MAP), 2, 1, 100)


def test_map_shows_spikes_and_paths_avoid_them():
    arena_map = Map(MAP)
    rows, columns = np.nonzero(np.isin(arena_map.tiles, list(SPIKE_POINTS)))
    assert len(rows) > 200
    spike = columns[0] * 32 + 16, rows[0] * 32 + 16
    x, y = arena_map.waypoint((spike[0] + 640, spike[1]), spike, 1)
    assert arena_map.tiles[int(y // 32), int(x // 32)] == Tile.EMPTY


def test_agents_freeze_each_other():
    agents = (AGENTS / "scripted", AGENTS / "template", AGENTS / "scripted", AGENTS / "template")
    result = SoloFng().play(agents, MAP, 60, 1)
    assert result.error is None
    assert max(seat.score for seat in result.seats) > 0


def test_failed_agent_is_last_and_others_play_on(tmp_path):
    (tmp_path / "agent.py").write_text(
        "class Agent:\n"
        "    def __init__(self, context): pass\n"
        "    def act(self, state): raise RuntimeError('broken')\n"
    )
    result = SoloFng().play((tmp_path, AGENTS / "scripted", AGENTS / "template"), MAP, 90, 1)
    assert [seat.error is None for seat in result.seats] == [False, True, True]
    assert result.seats[0].place == 3
    assert any(seat.score or seat.deaths for seat in result.seats[1:])
