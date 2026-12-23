"""Compares the agent with the training library on states from matches with random input.

    python check_parity.py <librollout.so> <map>...
"""

import ctypes
import sys
from contextlib import closing
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

import agent as agent_module  # noqa: E402
import features  # noqa: E402
from export import NAMES  # noqa: E402

from arena.solofng import Context, Input, Map  # noqa: E402
from arena.solofng.match import Match  # noqa: E402
from arena.solofng.native import data_dir  # noqa: E402

PLAYERS = 8


def flat_weights() -> np.ndarray:
    with np.load(Path(agent_module.__file__).parent / "weights.npz") as file:
        return np.concatenate([file[f"{name}_{kind}"].ravel() for name in NAMES for kind in ("weight", "bias")])


def check(library, weights, map_name: str, ticks: int) -> None:
    arena_map = Map(map_name)
    library.world_create.restype = ctypes.c_void_p
    world = ctypes.c_void_p(library.world_create(data_dir().encode(), map_name.encode()))
    ours = agent_module.World(arena_map)
    spikes = np.zeros((2, arena_map.tiles.size, 4), np.float32)
    library.world_spikes(world, spikes.ctypes.data_as(ctypes.c_void_p))
    goals = np.zeros(arena_map.tiles.size, np.int32)
    library.world_goals(world, goals.ctypes.data_as(ctypes.c_void_p))
    spike_error = abs(np.concatenate(spikes, 1) - ours.spikes).max()
    print(f"{map_name}: spikes {spike_error:.1e}, goals {(goals != ours.goals).sum()}")

    captured = {}

    def capture(tile, own, enemies):
        captured["values"] = np.concatenate([own, enemies.ravel()])
        captured["logits"] = policy(tile, own, enemies)
        return captured["logits"][0].copy(), captured["logits"][1].copy()

    random = np.random.default_rng(1)
    agents = [agent_module.Agent(Context(i, PLAYERS, arena_map, 1)) for i in range(PLAYERS)]
    policy = agents[0].policy
    for agent in agents:
        agent.policy = capture
    count = different = 0
    worst = np.zeros(2)
    size = features.OWN_FEATURES + 3 * features.RAYS
    with closing(Match(arena_map, PLAYERS, 1, ticks)) as match:
        for tick in range(ticks):
            for i, agent in enumerate(agents):
                player = match.state.players[i]
                captured.clear()
                memory = (ctypes.c_int * 3)(agent.memory.jump, agent.memory.direction, agent.memory.hook_ticks)
                memory[2] = memory[2] + 1 if player.hook_state else 0
                answer = agent.act(match.state)
                if captured:
                    own, enemies = np.zeros(size, np.float32), np.zeros((15, features.ENEMY_FEATURES), np.float32)
                    masks, logits, expected = (ctypes.c_int * 3)(), np.zeros(58, np.float32), Input()
                    pointers = [a.ctypes.data_as(ctypes.c_void_p) for a in (weights, own, enemies)]
                    library.check_decision(
                        world,
                        ctypes.byref(match.state),
                        i,
                        memory,
                        *pointers,
                        masks,
                        logits.ctypes.data_as(ctypes.c_void_p),
                        ctypes.byref(expected),
                    )
                    slots = [s for s in range(15) if masks[0] >> s & 1]
                    values = np.concatenate([own, enemies[slots].ravel()])
                    errors = abs(values - captured["values"]).reshape(-1)
                    fixed, pointer = captured["logits"]
                    near = [masks[1] >> s & 1 for s in slots]
                    used = [*range(43), *(43 + s for s in slots)]
                    logit_errors = abs(np.concatenate([fixed, pointer]) - logits[used])
                    logit_errors[43:][np.array(near) == 0] = 0
                    same = all(
                        abs(getattr(answer, f) - getattr(expected, f)) < 2e-3 * (1 + abs(getattr(expected, f)))
                        for f, _ in Input._fields_
                    )
                    count += 1
                    different += errors.max() > 1e-3 or logit_errors.max() > 1e-2 or not same
                    worst = np.maximum(worst, [errors.max(), logit_errors.max()])
                    if different <= 3 and (errors.max() > 1e-3 or not same):
                        wrong = np.flatnonzero(errors > 1e-3)
                        print(f"  different at tick {tick}, player {i}: features {wrong[:8]}, same input: {same}")
                match.inputs[i] = answer
                if random.random() < 0.5:
                    direction, jump, hook = random.integers([-1, 0, 0], 2)
                    aim = answer.aim_x, answer.aim_y
                    match.inputs[i] = Input(direction, jump, hook, answer.fire, answer.weapon, *aim)
                    agent.memory.jump, agent.memory.direction = int(jump), int(direction)
            match.step()
    print(f"  {count} decisions, {different} different, largest errors: features {worst[0]:.1e}, logits {worst[1]:.1e}")


if __name__ == "__main__":
    agent_module.TEMPERATURE = 0
    library = ctypes.CDLL(sys.argv[1])
    for name in sys.argv[2:]:
        check(library, flat_weights(), name, 700)
