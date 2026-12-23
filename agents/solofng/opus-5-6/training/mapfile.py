"""Reads the game layer of a Teeworlds map, and writes maps that contain only a game layer."""

import struct
import zlib
from pathlib import Path

import numpy as np

ITEM_VERSION, ITEM_INFO, ITEM_GROUP, ITEM_LAYER = 0, 1, 4, 5
LAYER_TILES = 2
LAYER_FLAG_GAME = 1
HEADER = struct.Struct("<4s8i")


def _read_items(raw: bytes):
    """Returns the items as (type, values), and a function that unpacks a data block."""
    magic, version, _, _, num_types, num_items, num_data, item_size, _ = HEADER.unpack_from(raw)
    if magic not in (b"DATA", b"ATAD") or version != 4:
        raise ValueError("not a map of version 4")
    position = HEADER.size + num_types * 12
    item_offsets = struct.unpack_from(f"<{num_items}i", raw, position)
    position += num_items * 4
    data_offsets = struct.unpack_from(f"<{num_data}i", raw, position)
    position += num_data * 8  # the offsets, and then the sizes before compression
    items_start = position
    data_start = items_start + item_size

    items = []
    for offset in item_offsets:
        type_and_id, size = struct.unpack_from("<Ii", raw, items_start + offset)
        items.append((type_and_id >> 16, struct.unpack_from(f"<{size // 4}i", raw, items_start + offset + 8)))
    return items, lambda index: zlib.decompressobj().decompress(raw[data_start + data_offsets[index] :])


def read_game_layer(path: Path) -> np.ndarray:
    """Tile numbers of the game layer, indexed as [row, column]."""
    items, data = _read_items(path.read_bytes())
    for kind, values in items:
        if kind != ITEM_LAYER or values[1] != LAYER_TILES or not values[6] & LAYER_FLAG_GAME:
            continue
        version, width, height, block = values[3], values[4], values[5], values[14]
        tiles = np.frombuffer(data(block), np.uint8).reshape(-1, 4)
        if version >= 4:  # each tile has the number of equal tiles that follow it
            tiles = np.repeat(tiles, tiles[:, 2].astype(int) + 1, axis=0)
        return tiles[: width * height, 0].reshape(height, width).copy()
    raise ValueError(f"{path} has no game layer")


def _name(text: str) -> list[int]:
    """A name as three integers, in the format of the game."""
    padded = [ord(c) + 128 for c in text.ljust(11, "\0")] + [0]
    return list(struct.unpack(">3i", bytes(padded)))


def write_game_layer(path: Path, tiles: np.ndarray) -> None:
    height, width = tiles.shape
    block = np.zeros((height * width, 4), np.uint8)
    block[:, 0] = tiles.ravel()
    data = zlib.compress(block.tobytes())
    items = [
        (ITEM_VERSION, 0, [1]),
        (ITEM_INFO, 0, [1, -1, -1, -1, -1]),
        (ITEM_GROUP, 0, [3, 0, 0, 100, 100, 0, 1, 0, 0, 0, 0, 0, *_name("Game")]),
        (
            ITEM_LAYER,
            0,
            [0, LAYER_TILES, 0, 3, width, height, LAYER_FLAG_GAME, 255, 255, 255, 255, -1, 0, -1, 0]
            + _name("Game")
            + [-1] * 5,
        ),
    ]
    packed, offsets, types = b"", [], []
    for index, (kind, identity, values) in enumerate(items):
        offsets.append(len(packed))
        types.append((kind, index, 1))
        packed += struct.pack(f"<Ii{len(values)}i", kind << 16 | identity, len(values) * 4, *values)
    body = b"".join(struct.pack("<3i", *kind) for kind in types)
    body += struct.pack(f"<{len(items)}i", *offsets) + struct.pack("<ii", 0, len(block.tobytes()))
    size = HEADER.size + len(body) + len(packed) + len(data)
    swapped = size - len(data)
    header = HEADER.pack(b"DATA", 4, size - 16, swapped - 16, len(types), len(items), 1, len(packed), len(data))
    path.write_bytes(header + body + packed + data)
