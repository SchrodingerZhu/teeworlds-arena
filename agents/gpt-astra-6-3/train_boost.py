"""Compare grenade jumps to ordinary movement in matched offline scenarios."""

import ctypes as ct
from contextlib import closing
from pathlib import Path

import numpy as np

from agent import Agent
from arena import Context, Input, Map, Tile, Weapon
from arena.match import Match
from mobility import SHOTS, boost_input, terrain

# A candidate shot must gain more tiles than this health penalty to be useful.
HEALTH_COST = 0.85


def placement(path):
    helper = ct.CDLL(str(Path(path).resolve()))
    helper.start.argtypes = [ct.c_void_p, ct.c_int, ct.c_float, ct.c_float] + [ct.c_int] * 3
    helper.start.restype = None
    return helper.start


def candidates(m):
    floor = (m.tiles[1:] == Tile.SOLID) | (m.tiles[1:] == Tile.UNHOOKABLE)
    rows, cols = np.where(floor & (m.tiles[:-1] == Tile.EMPTY))
    return list(zip(cols.tolist(), rows.tolist()))


def trial(agent, start, location, goal, warmup):
    """Same initial state and feedback controller for each choice, including no shot."""
    m = agent.map
    results = []
    for kind in range(-1, len(SHOTS)):
        with closing(Match(m, 1, 1, 64)) as g:
            s = g.state
            p = s.players[0]
            start(g._handle, 0, *location, 0, Weapon.GRENADE, False)
            for direction in warmup:
                g.inputs[0] = Input(direction=direction, weapon=Weapon.GRENADE, aim_y=1)
                g.step()
            if not p.alive or not p.grounded or p.weapon != Weapon.GRENADE:
                return None
            if kind < 0:
                side, features = terrain(m, p, goal)
                if features[0] < -0.25 or features[3] > 0.4:
                    return None
            reward = 0
            for age in range(40):
                if kind >= 0 and age <= SHOTS[kind][1]:
                    move = boost_input(kind, side, age)
                else:
                    move = agent.control(p, goal, [], [], -1, False, s.tick)
                g.inputs[0] = move
                g.step()
                if not p.alive:
                    reward = -m.distance(location, goal) - 25
                    break
                if age in (19, 39):
                    distance = m.distance((p.x, p.y), goal)
                    reward -= distance * (0.3 if age == 19 else 0.7)
            reward -= HEALTH_COST * max(0, 10 - p.health)
            results.append(reward)
    return features, np.clip(np.subtract(results[1:], results[0]), -12, 12)


def collect(config):
    helper_path, seed, index, count = config
    rng = np.random.default_rng(seed)
    start = placement(helper_path)
    m = Map(f"ctf{index}")
    agent = Agent(Context(0, 1, m, seed))
    points = candidates(m)
    with closing(Match(m, 1, seed, 5)) as g:
        goals = [(f.stand_x, f.stand_y) for f in g.state.flags]
        goals += [(p.x, p.y) for p in g.state.pickups]
    rows = []
    for _ in range(count * 5):
        x, y = points[rng.integers(len(points))]
        location = 32 * x + rng.uniform(6, 26), 32 * y + 16
        goal = goals[rng.integers(len(goals))]
        distance = m.distance(location, goal)
        if not 12 < distance < 450:
            continue
        near = m.waypoint(location, goal, 5)
        direction = 1 if near[0] > location[0] else -1
        warmup = [0] * 4 + [direction] * int(rng.integers(0, 7))
        sample = trial(agent, start, location, goal, warmup)
        if sample:
            rows.append(sample)
        if len(rows) == count:
            break
    return tuple(np.asarray(z, np.float32) for z in zip(*rows))


def fit(x, y, validation, seed=42):
    """Fit the value advantage over ordinary movement for each possible shot."""
    rng = np.random.default_rng(seed)
    weights = {k: rng.normal(0, 0.15, shape).astype(np.float32) for k, shape in (
        ("w", (x.shape[1], 48)), ("b", (48,)), ("out", (48, len(SHOTS))), ("bias", (len(SHOTS),))
    )}
    w, b, out, bias = weights.values()
    first = [np.zeros_like(v) for v in weights.values()]
    second = [np.zeros_like(v) for v in weights.values()]
    for epoch in range(50):
        for batch in np.array_split(rng.permutation(len(x)), max(1, len(x) // 256)):
            inp = x[batch]
            h = np.tanh(inp @ w + b)
            dy = (h @ out + bias - y[batch]).clip(-5, 5)
            dh = (dy @ out.T) * (1 - h * h)
            grads = (inp.T @ dh, dh.sum(0), h.T @ dy, dy.sum(0))
            for p, grad, m, v in zip(weights.values(), grads, first, second):
                m *= 0.9
                m += 0.1 * grad
                v *= 0.999
                v += 0.001 * grad**2
                p -= (0.003 if epoch < 40 else 0.001) * m / (np.sqrt(v) + 1e-7)
    xv, yv = validation
    pred = np.tanh(xv @ w + b) @ out + bias
    chosen = pred.argmax(1)
    gains = yv[np.arange(len(yv)), chosen]
    active = pred.max(1) > 1.0
    value = float(np.where(active, gains, 0).mean())
    print(f"boost train={len(x)} test={len(xv)} rate={active.mean():.2%} net_gain={value:.4f}", flush=True)
    return weights, value
