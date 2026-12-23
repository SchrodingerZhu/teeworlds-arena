"""Loads the library of a game."""

import ctypes
import os
from ctypes import POINTER, c_char_p, c_float, c_int, c_int32, c_uint8, c_void_p

FLOATS = POINTER(c_float)
INTS = POINTER(c_int32)
BYTES = POINTER(c_uint8)

_SHARED_SIGNATURES = {
    "arena_state_size": (c_int, []),
    "arena_map_load": (c_void_p, [c_char_p, c_char_p]),
    "arena_map_size": (None, [c_void_p, INTS, INTS]),
    "arena_map_tiles": (None, [c_void_p, BYTES]),
    "arena_map_distance": (c_float, [c_void_p] + [c_float] * 4),
    "arena_map_waypoint": (c_int, [c_void_p] + [c_float] * 4 + [c_int, FLOATS, FLOATS]),
    "arena_map_line_of_sight": (c_int, [c_void_p] + [c_float] * 4),
}


def environment(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"{name} is not set. Use `nix run` or `nix develop`.")
    return value


def load(variable: str, signatures: dict, state: type[ctypes.Structure]) -> ctypes.CDLL:
    """Loads the library that the environment variable names, and checks the state layout."""
    lib = ctypes.CDLL(environment(variable))
    for name, (result, arguments) in (_SHARED_SIGNATURES | signatures).items():
        function = getattr(lib, name)
        function.restype = result
        function.argtypes = arguments
    if lib.arena_state_size() != ctypes.sizeof(state):
        raise RuntimeError(f"{variable} and the Python package have different versions")
    return lib


def pointer(array, kind=c_float):
    return array.ctypes.data_as(POINTER(kind))
