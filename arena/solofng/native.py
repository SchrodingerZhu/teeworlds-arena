"""The library for solofng."""

import ctypes
from ctypes import POINTER, c_char_p, c_int, c_uint64, c_void_p
from functools import cache
from pathlib import Path

from .. import native
from ..types import Input
from .types import State

TICK_CALLBACK = ctypes.CFUNCTYPE(c_int, POINTER(State), POINTER(Input), c_void_p)

_SIGNATURES = {
    "arena_match_create": (c_void_p, [c_char_p, c_char_p, c_char_p, c_int, c_uint64, c_int]),
    "arena_match_destroy": (None, [c_void_p]),
    "arena_match_step": (None, [c_void_p, POINTER(Input)]),
    "arena_match_state": (None, [c_void_p, POINTER(State)]),
    "arena_live_run": (
        c_int,
        [c_char_p, c_char_p, c_char_p, c_int, c_uint64, c_int, c_int]
        + [POINTER(c_char_p), POINTER(c_char_p), c_int, TICK_CALLBACK, c_void_p],
    ),
}


def data_dir() -> str:
    return native.environment("ARENA_SOLOFNG_DATA")


def server_data_dir() -> str:
    """The data folder, after a check that the server can use it."""
    path = Path(data_dir())
    if path.name != "data" or not all((path / folder).is_dir() for folder in ("maps", "mapres")):
        raise RuntimeError(
            f"ARENA_SOLOFNG_DATA is {path}, but the server needs a folder with the name `data` "
            "that contains the folders `maps` and `mapres`"
        )
    return str(path)


@cache
def library() -> ctypes.CDLL:
    return native.load("ARENA_SOLOFNG_LIBRARY", _SIGNATURES, State)
