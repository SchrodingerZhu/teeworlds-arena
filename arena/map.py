"""Map geometry and path search."""

from ctypes import byref, c_float, c_int32, c_uint8

import numpy as np

from .native import pointer

TILE_SIZE = 32
Point = tuple[float, float]


class Map:
    """A map. Positions are in the same units as `State`; a tile is 32 units."""

    def __init__(self, name: str, library, data_dir: str):
        self.name = name
        self._lib = library
        self.handle = library.arena_map_load(data_dir.encode(), name.encode())
        if not self.handle:
            raise ValueError(f"cannot load map {name!r}")
        width, height = c_int32(), c_int32()
        self._lib.arena_map_size(self.handle, byref(width), byref(height))
        self.width, self.height = width.value, height.value
        #: Tile values, indexed as tiles[row, column].
        self.tiles = np.zeros((self.height, self.width), np.uint8)
        self._lib.arena_map_tiles(self.handle, pointer(self.tiles, c_uint8))

    def distance(self, start: Point, goal: Point) -> float:
        """Length in tiles of the path from `start` to `goal`."""
        return self._lib.arena_map_distance(self.handle, *start, *goal)

    def waypoint(self, start: Point, goal: Point, steps: int = 3) -> Point:
        """The point that is `steps` tiles along the path from `start` to `goal`."""
        x, y = c_float(), c_float()
        self._lib.arena_map_waypoint(self.handle, *start, *goal, steps, byref(x), byref(y))
        return x.value, y.value

    def line_of_sight(self, a: Point, b: Point) -> bool:
        """True when no solid tile is between the two points."""
        return bool(self._lib.arena_map_line_of_sight(self.handle, *a, *b))
