"""Fit the shot lead predictor from offline matches. See README.md for usage."""

import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from pathlib import Path

import numpy as np

from arena import Context, Map
from arena.agent import load_agent_class
from arena.match import Match
from relay_motion import HORIZON, SPEED_SCALE, TIME_SCALE, features, pulls

TICKS = 3000


def collect(config):
    index, size, red, blue = config
    arena_map = Map(f"ctf{index}")
    agents = [
        load_agent_class(path)(Context(team, size, arena_map, 1))
        for team, path in enumerate((red, blue))
    ]
    x, y = [], []
    rng = np.random.default_rng(100 * index + size)
    with closing(Match(arena_map, size, 1, TICKS)) as game:
        # The engine reuses its state. Retain only scalar data until the label is known.
        pending = [[] for _ in range(TICKS + HORIZON)]
        previous = {}
        for tick in range(TICKS):
            players = game.state.players
            for who, start_x, start_y, side, sample, horizon in pending[tick]:
                p = players[who]
                if p.alive:
                    dx, dy = p.x - start_x, p.y - start_y
                    x.append((*sample, horizon / TIME_SCALE))
                    y.append((side * dx / horizon / SPEED_SCALE, dy / horizon / SPEED_SCALE))

            pull = pulls(players)
            for p in players:
                if not p.alive:
                    continue
                sample = features(arena_map, p, previous.get(p.id), pull.get(p.id, (0, 0)))
                horizon = int(rng.integers(2, HORIZON + 1))
                side = 1 if p.vx >= 0 else -1
                pending[tick + horizon].append((p.id, p.x, p.y, side, sample, horizon))
            previous = {p.id: (p.vx, p.vy) for p in players if p.alive}
            game.inputs[:] = agents[0].act(game.state) + agents[1].act(game.state)
            game.step()
    return np.array(x, np.float32), np.array(y, np.float32)


def report(pred, y, x):
    errors = np.linalg.norm((pred - y) * (x[:, -1:] * TIME_SCALE * SPEED_SCALE), axis=1)
    print(f"Mean error {errors.mean():.2f} units, within 34 units {(errors < 34).mean():.2%}", flush=True)


def fit(x, y, xt, yt, output):
    rng = np.random.default_rng(42)
    shapes = [(x.shape[1], 48), (48,), (48, 32), (32,), (32, 2), (2,)]
    weights = [rng.normal(0, 0.15, shape).astype(np.float32) for shape in shapes]
    w1, b1, w2, b2, w3, b3 = weights
    first = [np.zeros_like(w) for w in weights]
    second = [np.zeros_like(w) for w in weights]

    baseline = xt[:, :2].copy()
    baseline[:, 1] += (1 - xt[:, 4]) * xt[:, -1] * TIME_SCALE * 0.25 / SPEED_SCALE
    print("Constant velocity with gravity")
    report(baseline, yt, xt)
    for epoch in range(30):
        for idx in np.array_split(rng.permutation(len(x)), len(x) // 1024):
            inputs = x[idx]
            h1 = np.tanh(inputs @ w1 + b1)
            h2 = np.tanh(h1 @ w2 + b2)
            # Smooth the Euclidean loss near zero to bound each sample's gradient.
            error = h2 @ w3 + b3 - y[idx]
            delta = error / np.sqrt((error ** 2).sum(axis=1, keepdims=True) + 0.005)
            dh2 = (delta @ w3.T) * (1 - h2 ** 2)
            dh1 = (dh2 @ w2.T) * (1 - h1 ** 2)
            grads = (inputs.T @ dh1, dh1.sum(0), h1.T @ dh2, dh2.sum(0), h2.T @ delta, delta.sum(0))
            # Adam updates without bias correction. Decay the learning rate near the end.
            for w, g, m, v in zip(weights, grads, first, second):
                m *= 0.9
                m += 0.1 * g
                v *= 0.999
                v += 0.001 * g * g
                w -= (0.002 if epoch < 22 else 0.0004) * m / (np.sqrt(v) + 1e-7)

    print("Learned predictor")
    pred = np.tanh(np.tanh(xt @ w1 + b1) @ w2 + b2) @ w3 + b3
    report(pred, yt, xt)
    np.savez(output, w1=w1, b1=b1, w2=w2, b2=b2, w3=w3, b3=b3)


def concatenate(matches):
    return tuple(np.concatenate(parts) for parts in zip(*matches))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher", type=Path, help="Agent folder to use when generating matches")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    scripted = Path(__file__).resolve().parents[1] / "scripted"
    teacher = args.teacher.resolve()
    pairs = [(3, scripted), (3, teacher), (2, teacher), (4, teacher), (1, teacher), (5, scripted)]
    configs = [(i, size, teacher, blue) for i in range(1, 9) for size, blue in pairs]
    with ProcessPoolExecutor(args.jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        matches = list(pool.map(collect, configs))
    # Keep every match on ctf8 out of training.
    split = len(matches) - len(pairs)
    train = concatenate(matches[:split])
    test = concatenate(matches[split:])
    print(f"{len(train[0])} training examples and {len(test[0])} validation examples")
    fit(*train, *test, args.output)
