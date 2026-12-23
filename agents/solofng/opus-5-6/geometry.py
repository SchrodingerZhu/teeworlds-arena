"""What the agent calculates from a map before the match. training/world.h has the same calculations."""

import numpy as np

from arena.solofng import SPIKE_POINTS, Map, Tile

TILE = 32
PADDING = 64  # tiles around the map, so that a ray needs no check of the border
SIGHT = np.linspace(0, 1, 48, dtype=np.float32)
PATH_STEPS = 4
GOAL_BLOCK = 4
PATH_LIMIT = 200_000_000  # goals * tiles: more needs too much time and memory
UNREACHABLE = 1_000_000
COST_FOR_EACH_POINT = 40
STEPS = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1))
STEP_COSTS = np.array([10] * 4 + [14] * 4)
NEAR_X, NEAR_Y, FAR_X, FAR_Y = 6, 5, 7, 6


def shifted(array: np.ndarray, dx: int, dy: int, outside) -> np.ndarray:
    """The value of the neighbor in direction (dx, dy) for each tile."""
    padded = np.pad(array, 1, constant_values=outside)
    height, width = array.shape
    return padded[1 + dy : 1 + dy + height, 1 + dx : 1 + dx + width]


class World:
    def __init__(self, arena_map: Map):
        self.map = arena_map
        self.tiles = arena_map.tiles
        self.height, self.width = self.tiles.shape
        points = np.zeros(max(Tile) + 1, int)
        points[list(SPIKE_POINTS)] = list(SPIKE_POINTS.values())
        self.points = points[self.tiles]
        self.empty = self.tiles == Tile.EMPTY

        padded = np.pad(self.tiles, PADDING, mode="edge")
        self.row = padded.shape[1]  # tiles in one row of the padded arrays
        self.solid = (padded == Tile.SOLID).ravel()
        self.wall = self.solid | (padded == Tile.UNHOOKABLE).ravel()
        self.danger = np.isin(padded, [Tile.DEATH, *SPIKE_POINTS]).ravel()
        self.padded = padded.ravel()
        # Two rows for each tile: the way to the nearest spike, and to the best spike.
        self.spikes = np.concatenate([self.find_spikes(0), self.find_spikes(COST_FOR_EACH_POINT)], 1)
        block = GOAL_BLOCK
        self.goals = self.find_goals(block)
        while len(np.unique(self.goals)) * self.tiles.size > PATH_LIMIT:
            block += 2
            self.goals = self.find_goals(block)

    def padded_index(self, x, y):
        """Index of the tiles at arrays of positions, for the padded arrays."""
        column = (x * (1 / TILE) + PADDING).astype(np.int32)
        return (y * (1 / TILE) + PADDING).astype(np.int32) * self.row + column

    def tile_index(self, x: float, y: float) -> int:
        column = min(max(int(x // TILE), 0), self.width - 1)
        return min(max(int(y // TILE), 0), self.height - 1) * self.width + column

    def is_wall(self, x: float, y: float) -> bool:
        return self.wall[(int(y // TILE) + PADDING) * self.row + int(x // TILE) + PADDING]

    def sight(self, lines: np.ndarray) -> np.ndarray:
        """For rows of (x0, y0, x1, y1), True where no wall is on the line."""
        start, change = lines[:, :2, None], (lines[:, 2:] - lines[:, :2])[:, :, None]
        points = start + change * SIGHT
        return ~self.wall[self.padded_index(points[:, 0], points[:, 1])].any(1)

    def laser_path(self, x0: float, y0: float, x1: float, y1: float) -> bool:
        """The check that the server uses for lasers: one point for each unit of length."""
        end = int(np.hypot(x1 - x0, y1 - y0) + 1)
        t = np.arange(end + 1, dtype=np.float32) / end
        x, y = np.floor(x0 + (x1 - x0) * t + 0.5), np.floor(y0 + (y1 - y0) * t + 0.5)
        return not self.wall[self.padded_index(x, y)].any()

    def center(self, index: int) -> tuple[float, float]:
        return (index % self.width + 0.5) * TILE, (index // self.width + 0.5) * TILE

    def path(self, start, goal) -> tuple[float, float, float]:
        """Length of the path in tiles, and its first direction."""
        block = self.goals[self.tile_index(*goal)]
        if block >= 0:
            goal = self.center(int(block))
        length = self.map.distance(start, goal)
        x, y = self.map.waypoint(start, goal, PATH_STEPS)
        dx, dy = x - start[0], y - start[1]
        away = (dx * dx + dy * dy) ** 0.5 + 1e-3
        return length, dx / away, dy / away

    def prepare_paths(self) -> None:
        """The map calculates the paths to a goal on first use. That is too slow during a match."""
        for goal in np.unique(self.goals[self.goals >= 0]):
            center = self.center(int(goal))
            self.map.distance(center, center)

    def find_spikes(self, point_cost: int) -> np.ndarray:
        """For each tile: distance to a spike, direction of the path, and points of the spike."""
        spike = self.points > 0
        cost = np.where(spike, (10 - self.points) * point_cost, UNREACHABLE)
        usable = []
        for dx, dy in STEPS:
            mask = self.empty & shifted(self.empty | spike, dx, dy, False)
            if dx and dy:
                mask &= shifted(self.empty, dx, 0, False) & shifted(self.empty, 0, dy, False)
            usable.append(mask)
        while True:
            options = np.stack(
                [
                    np.where(mask, shifted(cost, dx, dy, UNREACHABLE) + step, UNREACHABLE)
                    for (dx, dy), mask, step in zip(STEPS, usable, STEP_COSTS)
                ]
            )
            smaller = np.minimum(cost, options.min(0))
            if (smaller == cost).all():
                break
            cost = smaller

        index = np.arange(cost.size)
        offsets = np.array([dy * self.width + dx for dx, dy in STEPS])
        best = options.argmin(0).ravel()
        following = np.where(options.min(0).ravel() < UNREACHABLE, index + offsets[best], index)
        ahead = index
        for _ in range(PATH_STEPS):
            ahead = following[ahead]
        end = following
        for _ in range(16):
            end = end[end]
        points = self.points.ravel()[end]
        length = np.where(points > 0, cost.ravel() - (10 - points) * point_cost, UNREACHABLE)
        dx = (ahead % self.width - index % self.width) * float(TILE)
        dy = (ahead // self.width - index // self.width) * float(TILE)
        away = np.hypot(dx, dy) + 1e-3
        return np.stack([np.minimum(length / 300, 3), dx / away, dy / away, points / 10], 1).astype(np.float32)

    def find_goals(self, size: int) -> np.ndarray:
        """For each empty tile, the tile near the center of its block that is connected to it in the block."""
        y, x = np.mgrid[: self.height, : self.width]
        by, bx = y % size, x % size
        cells = size * size
        from_center = (2 * bx - size + 1) ** 2 + (2 * by - size + 1) ** 2
        outside = 2 * cells * cells
        key = np.where(self.empty, from_center * cells + by * size + bx, outside)
        while True:
            smallest = key
            for dx, dy, inside in (
                (-1, 0, bx > 0),
                (1, 0, bx < size - 1),
                (0, -1, by > 0),
                (0, 1, by < size - 1),
            ):
                neighbor = np.where(inside, shifted(key, dx, dy, outside), outside)
                smallest = np.minimum(smallest, neighbor)
            smallest = np.where(self.empty, smallest, outside)
            if (smallest == key).all():
                break
            key = smallest
        cell = key % cells
        goal = (y - by + cell // size) * self.width + x - bx + cell % size
        return np.where(self.empty, goal, -1).ravel()

    def patches(self, indices: np.ndarray) -> np.ndarray:
        """The tiles around each tile, as input for the policy."""
        channels = np.zeros((max(Tile) + 1, 4), np.float32)
        channels[Tile.SOLID, 0] = channels[Tile.UNHOOKABLE, 1] = channels[Tile.DEATH, 2] = 1
        for tile, points in SPIKE_POINTS.items():
            channels[tile, 3] = points / 5
        base = (indices // self.width + PADDING) * self.row + indices % self.width + PADDING
        y, x = np.mgrid[-NEAR_Y : NEAR_Y + 1, -NEAR_X : NEAR_X + 1]
        near = channels[self.padded[base[:, None] + (y * self.row + x).ravel()]]
        y, x = np.mgrid[-FAR_Y:FAR_Y, -FAR_X:FAR_X]
        steps = (2 * y * self.row + 2 * x).ravel()
        far = sum(channels[self.padded[base[:, None] + steps + corner]] for corner in (0, 1, self.row, self.row + 1))
        return np.concatenate([near, far / 4], 1).reshape(len(indices), -1)
