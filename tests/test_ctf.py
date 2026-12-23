import ctypes
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from arena.ctf import FlagStatus, Input, Map, Weapon, native
from arena.ctf.game import CaptureTheFlag
from arena.ctf.match import Match
from arena.native import pointer

AGENTS = Path(__file__).parent.parent / "agents" / "ctf"


def random_match(seed: int, ticks: int = 400) -> bytes:
    random = np.random.default_rng(seed)
    with closing(Match(Map("ctf1"), 2, seed, 10_000)) as match:
        for _ in range(ticks):
            for i in range(4):
                direction, jump, hook, fire, weapon = random.integers([-1, 0, 0, 0, 0], [2, 2, 2, 2, 6])
                match.inputs[i] = Input(direction, jump, hook, fire, weapon, *random.normal(size=2))
            match.step()
        return bytes(match.state)


def test_players_start_alive_with_flags_at_stand():
    with closing(Match(Map("ctf1"), 3, 1, 100)) as match:
        assert [p.team for p in match.state.players] == [0, 0, 0, 1, 1, 1]
        assert all(p.alive and p.health == 10 and p.weapon == Weapon.GUN for p in match.state.players)
        assert all(f.status == FlagStatus.AT_STAND for f in match.state.flags)


def test_same_seed_gives_same_match():
    assert random_match(3) == random_match(3)
    assert random_match(3) != random_match(4)


def test_path_leads_to_goal():
    with closing(Match(Map("ctf1"), 1, 1, 100)) as match:
        red, blue = ((f.stand_x, f.stand_y) for f in match.state.flags)
    arena_map = Map("ctf1")
    total = arena_map.distance(red, blue)
    assert 10 < total < 300
    assert arena_map.distance(arena_map.waypoint(red, blue, 5), blue) < total
    assert arena_map.waypoint(red, blue, 1000) == pytest.approx(blue)


def test_decoded_aim_hits_the_side_of_the_enemy():
    lib = native.library()
    arena_map = Map("ctf1")
    with closing(Match(arena_map, 1, 1, 100)) as match:
        me, enemy = match.state.players
        action = np.array([1, 0, 0, 1, 0, 32], np.int32)
        decoded = Input()
        lib.arena_policy_decode(arena_map.handle, match.state, 0, pointer(action, ctypes.c_int32), decoded)
        assert decoded.fire and np.sign(decoded.aim_x) == np.sign(enemy.x - me.x)


def test_scripted_agent_captures_flags():
    result = CaptureTheFlag(team_size=2).play((AGENTS / "scripted", AGENTS / "template"), "ctf1", 90, 1)
    assert result.error is None
    assert result.winner == 0


def test_failing_agent_loses(tmp_path):
    (tmp_path / "agent.py").write_text(
        "class Agent:\n"
        "    def __init__(self, context): pass\n"
        "    def act(self, state): raise RuntimeError('broken')\n"
    )
    result = CaptureTheFlag(team_size=1).play((AGENTS / "template", tmp_path), "ctf1", 5, 1)
    assert result.winner == 0 and result.error
