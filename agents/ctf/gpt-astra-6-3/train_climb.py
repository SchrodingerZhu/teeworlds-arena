"""Search for a second grenade shot to clear the unhookable shaft on ctf5."""

import argparse
from contextlib import closing
from itertools import product
from pathlib import Path

import numpy as np

from agent import Agent
from arena import Context, Input, Map, Weapon
from arena.match import Match
from mobility import boost_input
from train_boost import placement


def rollout(agent, start, x, direction, run, delay, angle):
    """Steer toward the laser after lifting off, then fire into the side wall."""
    mirror = 0 if direction == 1 else 269
    goal = (mirror + direction * 106.5) * 32, 30.5 * 32
    with closing(Match(agent.map, 1, 1, 150)) as game:
        p = game.state.players[0]
        start(game._handle, 0, (mirror + x * direction) * 32, 56.5 * 32,
              0, Weapon.GRENADE, False)
        for movement in (0, 0, 0, 0, run * direction):
            game.inputs[0] = Input(direction=movement, weapon=Weapon.GRENADE, aim_y=1)
            game.step()
        for t in range(135):
            if t < 2:
                move = boost_input(0, direction, t)
            else:
                move = agent.control(p, goal, [], [], -1, False, t)
                move.weapon = Weapon.GRENADE
                if t == delay:
                    move.fire, move.hook = 1, 0
                    move.aim_x, move.aim_y = angle * direction, 1
            game.inputs[0] = move
            game.step()
            if p.ammo[Weapon.LASER]:
                return 1, p.health, t
        return 0, p.health, 135


def search(helper, output):
    start = placement(helper)
    agent = Agent(Context(0, 1, Map("ctf5"), 1))
    cases = list(product(np.arange(89.25, 93, 0.5), (-1, 1), (-1, 0, 1)))
    results = []
    for delay, angle in product(range(48, 65, 2), (0.8, 1.1, 1.3, 1.45, 1.6, 2.0)):
        scores = np.array([rollout(agent, start, *case, delay, angle) for case in cases])
        success = scores[:, 0].astype(bool)
        if success.any():
            health, ticks = scores[success, 1:].mean(0)
            results.append((success.sum(), health, -ticks, delay, angle))
    wins, hp, speed, delay, angle = max(results)
    print(f"delay={delay} angle={angle} success={wins}/{len(cases)} "
          f"health={hp:.2f} ticks={-speed:.1f}")
    np.savez(output, wall=np.array([delay, angle]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--helper", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    search(args.helper, args.output)
