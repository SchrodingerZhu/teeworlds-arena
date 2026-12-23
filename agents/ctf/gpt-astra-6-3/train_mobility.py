"""Distill physics rollouts, then optimize team decisions by cross-entropy search."""

import argparse
import multiprocessing as mp
import time
from contextlib import closing
from functools import cache
from pathlib import Path

import numpy as np

from agent import Agent
from arena import Context, Map
from arena.agent import load_agent_class
from arena.match import Match
from mobility import ROOT
from train_boost import collect, fit

# Minimum boost gain, weapon/armor values, defense radius, escort lead,
# minimum pursuers, alternate route value and focus fire weight.
INITIAL = np.array([1.3, 14, 20, 26, 8, 1, 1.4, 27], np.float64)
LOW = [0.5, 8, 9, 12, 4, 1, 0.25, 10]
HIGH = [3.5, 26, 27, 38, 14, 2, 4, 45]
SPREAD = np.array([0.65, 4, 4, 5, 2, 0.6, 0.9, 7])
OPPONENTS = ("scripted", "gemini-neon", "opus-5-6", "self")


@cache
def rival_class(name):
    return Agent if name == "self" else load_agent_class(ROOT.parent / name)


def match(config):
    weights, rival, index, side, size, seed, ticks = config
    m = Map(f"ctf{index}")
    context = Context(side, size, m, seed)
    ours = Agent(context, weights)
    opponent = rival_class(rival)
    theirs = opponent(Context(1 - side, size, m, seed))
    red, blue = (theirs, ours) if side else (ours, theirs)
    with closing(Match(m, size, seed, ticks)) as game:
        state = game.state
        stands = [(f.stand_x, f.stand_y) for f in state.flags]
        full = max(1, m.distance(*stands))
        progress = 0
        for tick in range(ticks):
            game.inputs[:] = red.act(state) + blue.act(state)
            game.step()
            if tick % 25 == 0:
                for team, sign in ((side, 1), (1 - side, -1)):
                    flag = state.flags[1 - team]
                    if flag.carrier >= 0:
                        progress += sign * (1 - m.distance((flag.x, flag.y), stands[team]) / full)
        delta = state.score[side] - state.score[1 - side]
        combat = sum((1 if p.team == side else -1) * p.damage_dealt for p in state.players)
        # A completed capture dominates partial carries and combat.
        return (4 * np.sign(delta) + np.clip(delta, -300, 300) / 25
                + 30 * progress / ticks + np.tanh(combat / 100))


def generation(pool, weights, mean, spread, rng, step, ticks):
    noise = rng.standard_normal((4, len(mean)))
    population = (mean + np.vstack((noise, -noise)) * spread).clip(LOW, HIGH)
    population[:, 5] = np.round(population[:, 5])
    scenarios = [
        (OPPONENTS[step % 4], step % 8 + 1, step % 2, 3),
        (OPPONENTS[(step + 1) % 4], int(rng.integers(1, 9)), 1 - step % 2, 2),
        ("self" if step % 2 else "scripted", 5, step % 2, 3),
    ]
    jobs = [(dict(weights, params=p), *scenario, step + 1, ticks)
            for p in population for scenario in scenarios]
    scores = np.array(pool.map(match, jobs)).reshape(len(population), -1)
    normalized = (scores - scores.mean(0)) / (scores.std(0) + 0.5)
    elite = population[normalized.mean(1).argsort()[-3:]]
    mean = 0.7 * mean + 0.3 * elite.mean(0)
    spread = np.maximum(0.3 * SPREAD, 0.8 * spread + 0.2 * elite.std(0))
    return mean, spread


def save(path, weights, mean):
    temp = path.with_suffix(".tmp.npz")
    params = mean.copy()
    params[5] = round(params[5])
    np.savez(temp, **weights, params=params)
    temp.replace(path)


def main(args):
    started = time.monotonic()
    rng = np.random.default_rng(63)
    mean, spread = INITIAL.copy(), SPREAD.copy()
    with np.load(args.wall) as wall_data:
        wall = wall_data["wall"]
    data = []
    best = -np.inf
    step = 0
    with mp.get_context("spawn").Pool(args.jobs) as pool:
        while time.monotonic() - started < args.seconds:
            if step < 4 or step % 3 == 0:
                cfg = [(args.helper, 1000 + step * 8 + i, i, args.samples) for i in range(1, 9)]
                parts = pool.map(collect, cfg)
                # Hold out complete scenarios, including every candidate shot.
                if not data:
                    holdout = max(1, args.samples // 4)
                    validation = [np.concatenate([a[:holdout] for a in arrays]) for arrays in zip(*parts)]
                    parts = [(x[holdout:], y[holdout:]) for x, y in parts]
                data.extend(parts)
                x, y = (np.concatenate(t) for t in zip(*data))
                proposal, value = fit(x, y, validation)
                if value > best:
                    best, weights = value, dict(proposal, wall=wall)
                    save(args.output, weights, mean)
            if time.monotonic() - started >= args.seconds:
                break
            mean, spread = generation(pool, weights, mean, spread, rng, step, args.ticks)
            save(args.output, weights, mean)
            step += 1
            if step == 1 or step % 4 == 0:
                save(args.output.with_suffix(f".{step}.npz"), weights, mean)
            print(f"generation={step} elapsed={time.monotonic()-started:.1f} "
                  f"best={best:.3f} mean={mean.round(3).tolist()}", flush=True)
    print("Training complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--helper", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wall", type=Path, default=ROOT / "mobility.npz")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--ticks", type=int, default=2600)
    parser.add_argument("--seconds", type=int, default=3300)
    main(parser.parse_args())
