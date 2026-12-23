"""The library for capture the flag."""

import ctypes
from ctypes import POINTER, c_char_p, c_float, c_int, c_uint64, c_void_p
from functools import cache

from .. import native
from ..native import BYTES, FLOATS, INTS
from ..types import Input
from .types import State

TICK_CALLBACK = ctypes.CFUNCTYPE(c_int, POINTER(State), POINTER(Input), c_void_p)

_SIGNATURES = {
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
    "arena_policy_team_view": (None, [c_void_p, POINTER(State), c_int, FLOATS]),
    "arena_policy_num_heads": (c_int, []),
    "arena_policy_head_sizes": (None, [INTS]),
    "arena_policy_observe": (None, [c_void_p, POINTER(State), c_int, FLOATS]),
    "arena_policy_decode": (None, [c_void_p, POINTER(State), c_int, INTS, POINTER(Input)]),
    "arena_vector_num_signals": (c_int, []),
    "arena_vector_create": (
        c_void_p,
        [POINTER(c_void_p)] + [c_int] * 4 + [c_uint64, c_int, c_int, c_float],
    ),
    "arena_vector_destroy": (None, [c_void_p]),
    "arena_vector_observe": (None, [c_void_p, FLOATS, FLOATS, BYTES]),
    "arena_vector_step": (None, [c_void_p, INTS, FLOATS, FLOATS, BYTES, FLOATS, BYTES]),
}


def data_dir() -> str:
    return native.environment("ARENA_CTF_DATA")


@cache
def library() -> ctypes.CDLL:
    return native.load("ARENA_CTF_LIBRARY", _SIGNATURES, State)
