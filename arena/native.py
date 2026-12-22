"""Loads the arena library."""

import ctypes
import os
from ctypes import POINTER, c_char_p, c_float, c_int, c_int32, c_uint8, c_uint64, c_void_p
from functools import cache

from .types import Input, State

TICK_CALLBACK = ctypes.CFUNCTYPE(c_int, POINTER(State), POINTER(Input), c_void_p)

_FLOATS = POINTER(c_float)
_INTS = POINTER(c_int32)
_BYTES = POINTER(c_uint8)

_SIGNATURES = {
    "arena_state_size": (c_int, []),
    "arena_map_load": (c_void_p, [c_char_p, c_char_p]),
    "arena_map_size": (None, [c_void_p, _INTS, _INTS]),
    "arena_map_tiles": (None, [c_void_p, _BYTES]),
    "arena_map_distance": (c_float, [c_void_p] + [c_float] * 4),
    "arena_map_waypoint": (c_int, [c_void_p] + [c_float] * 4 + [c_int, _FLOATS, _FLOATS]),
    "arena_map_line_of_sight": (c_int, [c_void_p] + [c_float] * 4),
    "arena_match_create": (c_void_p, [c_void_p, c_int, c_uint64, c_int]),
    "arena_match_destroy": (None, [c_void_p]),
    "arena_match_step": (None, [c_void_p, POINTER(Input)]),
    "arena_match_state": (None, [c_void_p, POINTER(State)]),
    "arena_live_run": (
        c_int,
        [c_char_p, c_char_p, c_char_p, c_int, c_int, c_int]
        + [POINTER(c_char_p), POINTER(c_char_p), c_int, TICK_CALLBACK, c_void_p],
    ),
    "arena_policy_observation_size": (c_int, []),
    "arena_policy_team_view_size": (c_int, []),
    "arena_policy_team_view": (None, [c_void_p, POINTER(State), c_int, _FLOATS]),
    "arena_policy_num_heads": (c_int, []),
    "arena_policy_head_sizes": (None, [_INTS]),
    "arena_policy_observe": (None, [c_void_p, POINTER(State), c_int, _FLOATS]),
    "arena_policy_decode": (None, [c_void_p, POINTER(State), c_int, _INTS, POINTER(Input)]),
    "arena_vector_num_signals": (c_int, []),
    "arena_vector_create": (
        c_void_p,
        [POINTER(c_void_p)] + [c_int] * 4 + [c_uint64, c_int, c_int, c_float],
    ),
    "arena_vector_destroy": (None, [c_void_p]),
    "arena_vector_observe": (None, [c_void_p, _FLOATS, _FLOATS, _BYTES]),
    "arena_vector_step": (None, [c_void_p, _INTS, _FLOATS, _FLOATS, _BYTES, _FLOATS, _BYTES]),
}


def _environment(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"{name} is not set. Use `nix run` or `nix develop`.")
    return value


def data_dir() -> str:
    return _environment("ARENA_DATA")


@cache
def library() -> ctypes.CDLL:
    lib = ctypes.CDLL(_environment("ARENA_LIBRARY"))
    for name, (result, arguments) in _SIGNATURES.items():
        function = getattr(lib, name)
        function.restype = result
        function.argtypes = arguments
    if lib.arena_state_size() != ctypes.sizeof(State):
        raise RuntimeError("The arena library and arena/types.py have different versions")
    return lib


def pointer(array, kind=c_float):
    return array.ctypes.data_as(POINTER(kind))
