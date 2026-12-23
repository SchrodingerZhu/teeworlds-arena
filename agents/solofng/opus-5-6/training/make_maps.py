"""Makes solofng maps for training: real layouts with random changes and spikes, and random layouts.

    python make_maps.py <output data folder> <folder with .map files>... --count 400

The output folder must have the name `data`, because the server looks for that name. Maps for solofng are
copied without changes.

Some real layouts go only into the validation maps, so that the results on them show how well the agent
plays on maps that it did not see.
"""

import argparse
from collections import deque
from pathlib import Path

import numpy as np
from mapfile import read_game_layer, write_game_layer

EMPTY, SOLID, DEATH, UNHOOKABLE = 0, 1, 2, 3
SPIKE, GOLD, GREEN, PURPLE, TEAM = 8, 7, 14, 15, 9
SPAWN = 192
SPAWNS = (192, 193, 194)
VALIDATION_LAYOUTS = ("ctf4", "ctf7", "dm2", "lms1")
MIN_SPAWNS = 20


def is_wall(tiles: np.ndarray) -> np.ndarray:
    return (tiles == SOLID) | (tiles == UNHOOKABLE)


def shifted(mask: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """`mask` at the neighbor in the direction (dy, dx). Outside the map everything is wall."""
    padded = np.pad(mask, 1, constant_values=True)
    return padded[1 + dy : padded.shape[0] - 1 + dy, 1 + dx : padded.shape[1] - 1 + dx]


def largest_region(free: np.ndarray) -> np.ndarray:
    labels = np.zeros(free.shape, int)
    sizes = [0]
    for start in zip(*np.nonzero(free)):
        if labels[start]:
            continue
        sizes.append(0)
        labels[start] = len(sizes) - 1
        queue = deque([start])
        while queue:
            y, x = queue.popleft()
            sizes[-1] += 1
            for ny, nx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= ny < free.shape[0] and 0 <= nx < free.shape[1] and free[ny, nx] and not labels[ny, nx]:
                    labels[ny, nx] = len(sizes) - 1
                    queue.append((ny, nx))
    return labels == int(np.argmax(sizes))


def stretch(tiles: np.ndarray, random: np.random.Generator, low: float, high: float) -> np.ndarray:
    """Repeats or removes some rows and columns."""
    for axis in (0, 1):
        size = tiles.shape[axis]
        wanted = int(np.clip(size * random.uniform(low, high), 36, 300))
        positions = np.sort(random.choice(size, wanted, replace=wanted > size))
        if wanted > size:  # keep every original row or column
            positions = np.sort(np.concatenate([np.arange(size), random.choice(size, wanted - size)]))
        tiles = np.take(tiles, positions, axis)
    return tiles


def real_layout(tiles: np.ndarray, random: np.random.Generator) -> np.ndarray:
    tiles = np.where(np.isin(tiles, (SOLID, DEATH, UNHOOKABLE)), tiles, EMPTY).astype(np.uint8)
    if random.random() < 0.5:
        tiles = tiles[:, ::-1]
    if random.random() < 0.6:
        tiles = stretch(tiles, random, 0.8, 1.25)
    return tiles.copy()


def cave_layout(random: np.random.Generator) -> np.ndarray:
    """Rooms and tunnels in solid ground."""
    height, width = int(random.integers(45, 110)), int(random.integers(70, 240))
    tiles = np.full((height, width), SOLID, np.uint8)
    margin = 5
    rooms = []
    for _ in range(int(height * width / random.integers(350, 800)) + 3):
        h, w = int(random.integers(6, 20)), int(random.integers(8, 36))
        y, x = int(random.integers(margin, max(margin + 1, height - h - margin))), int(
            random.integers(margin, max(margin + 1, width - w - margin))
        )
        tiles[y : min(y + h, height - margin), x : min(x + w, width - margin)] = EMPTY
        rooms.append((min(y + h // 2, height - margin - 2), min(x + w // 2, width - margin - 2)))
    for (y0, x0), (y1, x1) in zip(rooms, rooms[1:] + rooms[:1]):
        size = int(random.integers(3, 7))
        tiles[y0 : y0 + size, min(x0, x1) : max(x0, x1) + size] = EMPTY
        tiles[min(y0, y1) : max(y0, y1) + size, x1 : x1 + size] = EMPTY
    tiles[:margin], tiles[-margin:], tiles[:, :margin], tiles[:, -margin:] = SOLID, SOLID, SOLID, SOLID
    add_blocks(tiles, random, height * width // 900)
    return tiles


def open_layout(random: np.random.Generator) -> np.ndarray:
    """One large room with platforms."""
    height, width = int(random.integers(40, 80)), int(random.integers(60, 180))
    tiles = np.full((height, width), SOLID, np.uint8)
    margin = 5
    tiles[margin:-margin, margin:-margin] = EMPTY
    add_blocks(tiles, random, height * width // int(random.integers(90, 200)))
    return tiles


def add_blocks(tiles: np.ndarray, random: np.random.Generator, count: int) -> None:
    height, width = tiles.shape
    for _ in range(count):
        long, thin = int(random.integers(3, 18)), int(random.integers(1, 5))
        h, w = (thin, long) if random.random() < 0.7 else (long, thin)
        y, x = int(random.integers(5, height - 5)), int(random.integers(5, width - 5))
        tiles[y : min(y + h, height - 5), x : min(x + w, width - 5)] = SOLID


def make_unhookable(tiles: np.ndarray, random: np.random.Generator) -> None:
    for _ in range(int(random.integers(0, 25))):
        h, w = int(random.integers(3, 14)), int(random.integers(3, 30))
        y, x = int(random.integers(0, tiles.shape[0])), int(random.integers(0, tiles.shape[1]))
        part = tiles[y : y + h, x : x + w]
        part[part == SOLID] = UNHOOKABLE


def add_strips(tiles: np.ndarray, random: np.random.Generator, count: int, kinds: list[int], weights) -> None:
    """Puts strips of a dangerous tile on floors, ceilings, and walls, until `count` tiles are placed."""
    placed = attempts = 0
    while placed < count and attempts < 4000:
        attempts += 1
        wall = is_wall(tiles)
        dy, dx = [(1, 0), (1, 0), (1, 0), (-1, 0), (0, 1), (0, -1)][random.integers(6)]
        surface = (tiles == EMPTY) & shifted(wall, dy, dx)
        spots = np.argwhere(surface)
        if not len(spots):
            return
        kind = int(random.choice(kinds, p=weights))
        length = int(random.integers(2, 5)) if kind != SPIKE else int(random.integers(3, 16))
        y, x = spots[random.integers(len(spots))]
        for _ in range(length):
            if not (0 <= y < tiles.shape[0] and 0 <= x < tiles.shape[1] and surface[y, x]):
                break
            tiles[y, x] = kind
            placed += 1
            y, x = y + abs(dx), x + abs(dy)


def add_spawns(tiles: np.ndarray, random: np.random.Generator) -> bool:
    """Puts spawns on safe floors in the largest region. Returns False if there is not enough space."""
    region = largest_region(tiles == EMPTY)
    if region.sum() < 700:
        return False
    # Row by row from below: is the first thing under this tile a floor, and how far away is it?
    height = np.zeros(tiles.shape[1])
    safe = np.zeros(tiles.shape, bool)
    for row in range(tiles.shape[0] - 1, -1, -1):
        wall, empty = is_wall(tiles[row]), tiles[row] == EMPTY
        height = np.where(wall, 1, np.where(empty, height + 1, np.inf))
        safe[row] = empty & (height <= 6)
    near_spike = np.isin(tiles, (SPIKE, GOLD, GREEN, PURPLE, TEAM, DEATH))
    for _ in range(3):
        near_spike |= np.roll(near_spike, 1, 1) | np.roll(near_spike, -1, 1)
    spots = np.argwhere(region & safe & ~near_spike & ~is_wall(np.roll(tiles, 1, 0)))
    if len(spots) < 4 * MIN_SPAWNS:
        return False
    for y, x in spots[random.choice(len(spots), int(random.integers(MIN_SPAWNS, 33)), replace=False)]:
        tiles[y, x] = SPAWN
    return True


def make_map(layout: np.ndarray | None, random: np.random.Generator) -> np.ndarray:
    while True:
        if layout is not None:
            tiles = real_layout(layout, random)
        else:
            tiles = cave_layout(random) if random.random() < 0.6 else open_layout(random)
        make_unhookable(tiles, random)
        region = int(largest_region(tiles == EMPTY).sum())
        kinds, weights = [SPIKE, GOLD, GREEN, PURPLE, TEAM], [0.72, 0.1, 0.08, 0.04, 0.06]
        if random.random() < 0.3:
            kinds, weights = [SPIKE], [1.0]
        add_strips(tiles, random, int(region * random.uniform(0.012, 0.06)) + 8, kinds, weights)
        if random.random() < 0.3:
            add_strips(tiles, random, int(region * random.uniform(0, 0.01)), [DEATH], [1.0])
        if add_spawns(tiles, random):
            return tiles


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument("--count", type=int, default=400)
    parser.add_argument("--validation", type=int, default=24)
    parser.add_argument("--random-share", type=float, default=0.35, help="share of maps without a real layout")
    args = parser.parse_args()

    (args.output / "mapres").mkdir(parents=True, exist_ok=True)  # the server looks for this folder
    (args.output / "maps").mkdir(exist_ok=True)
    (args.output / "maps7").symlink_to("maps")
    layouts = {}
    for folder in args.sources:
        for path in folder.glob("*solofng*.map"):
            write_game_layer(args.output / "maps" / path.name, read_game_layer(path))
        for path in sorted(folder.glob("*tf*.map")) + sorted(folder.glob("*m*.map")):
            if path.stem.startswith(("ctf", "dm", "lms")) and "solofng" not in path.stem:
                layouts.setdefault(path.stem, read_game_layer(path))
    held_out = {name: layouts.pop(name) for name in VALIDATION_LAYOUTS}

    for prefix, count, group in (("train", args.count, layouts), ("check", args.validation, held_out)):
        names = sorted(group)
        for index in range(count):
            random = np.random.default_rng([prefix == "check", index])
            use_real = random.random() >= args.random_share
            name = names[index % len(names)] if use_real else None
            tiles = make_map(group[name] if use_real else None, random)
            write_game_layer(args.output / "maps" / f"{prefix}{index:03}.map", tiles)
    print(f"{args.count} maps from {len(layouts)} layouts, {args.validation} validation maps from {sorted(held_out)}")


if __name__ == "__main__":
    main()
