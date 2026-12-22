"""Tunable tactical, combat, and movement parameters with optional weights.npz loading."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np


@dataclass
class Params:
    # Defense & power-play elasticity
    def_hard_threat_frac: float = 0.42
    def_hard_threat_cap: float = 46.0
    def_power_play_frac: float = 0.70
    def_sweeper_frac: float = 0.56
    def_recall_margin: float = 11.0
    def_sticky_bonus: float = 24.0

    # Offense, wave sync, & flanking
    wave_sync_enable: float = 0.4
    wave_sync_min_d: float = 22.0
    wave_sync_max_d: float = 44.0
    wave_sync_gap_max: float = 22.0
    attack_commit_dist: float = 15.0
    attack_low_ehp: float = 6.0
    escort_weak_ehp: float = 7.0
    flank_enable: float = 1.0

    # Pickup routing & survival
    val_health_low: float = 5.5
    val_health_mid: float = 3.4
    val_armor_low: float = 3.4
    val_armor_mid: float = 2.1
    val_laser: float = 4.4
    val_grenade: float = 4.2
    val_shotgun: float = 2.8
    carrier_detour_low: float = 5.5
    carrier_detour_hi: float = 2.0
    attacker_detour_scale: float = 1.0

    # Movement & hook-slinging
    sling_trigger_speed: float = 13.0
    sling_release_speed: float = 14.4
    sling_min_score: float = 44.0
    climb_min_score: float = 14.0

    # Combat, shot-timing jukes, rocket jump, & player hooking
    weapon_laser_bias: float = 80.0
    weapon_grenade_bias: float = 64.0
    weapon_shotgun_bias: float = 84.0
    weapon_gun_bias: float = 52.0
    focus_fire_bonus: float = 24.0
    defender_target_bonus: float = 42.0
    hook_carrier_thresh: float = 42.0
    juke_enable: float = 0.6
    rocket_jump_enable: float = 0.6
    rocket_jump_min_ehp: float = 11.0
    carrier_boost_enable: float = 0.4


PARAM_NAMES: tuple[str, ...] = tuple(f.name for f in fields(Params))

# Safe search bounds (min, max) for each parameter
PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    "def_hard_threat_frac": (0.30, 0.56),
    "def_hard_threat_cap": (32.0, 62.0),
    "def_power_play_frac": (0.50, 0.85),
    "def_sweeper_frac": (0.40, 0.70),
    "def_recall_margin": (6.0, 20.0),
    "def_sticky_bonus": (12.0, 36.0),
    "wave_sync_enable": (0.0, 1.0),
    "wave_sync_min_d": (14.0, 32.0),
    "wave_sync_max_d": (32.0, 60.0),
    "wave_sync_gap_max": (8.0, 34.0),
    "attack_commit_dist": (10.0, 26.0),
    "attack_low_ehp": (3.0, 9.0),
    "escort_weak_ehp": (4.0, 11.0),
    "flank_enable": (0.0, 1.0),
    "val_health_low": (3.0, 8.0),
    "val_health_mid": (1.8, 5.0),
    "val_armor_low": (1.8, 5.5),
    "val_armor_mid": (1.0, 3.5),
    "val_laser": (2.5, 6.5),
    "val_grenade": (2.5, 6.0),
    "val_shotgun": (1.5, 4.5),
    "carrier_detour_low": (2.0, 8.5),
    "carrier_detour_hi": (0.8, 4.0),
    "attacker_detour_scale": (0.55, 1.50),
    "sling_trigger_speed": (10.5, 14.2),
    "sling_release_speed": (13.0, 14.9),
    "sling_min_score": (32.0, 56.0),
    "climb_min_score": (6.0, 24.0),
    "weapon_laser_bias": (65.0, 98.0),
    "weapon_grenade_bias": (52.0, 82.0),
    "weapon_shotgun_bias": (68.0, 100.0),
    "weapon_gun_bias": (40.0, 65.0),
    "focus_fire_bonus": (8.0, 44.0),
    "defender_target_bonus": (0.0, 90.0),
    "hook_carrier_thresh": (30.0, 56.0),
    "juke_enable": (0.0, 1.0),
    "rocket_jump_enable": (0.0, 1.0),
    "rocket_jump_min_ehp": (8.0, 16.0),
    "carrier_boost_enable": (0.0, 1.0),
}


def params_to_vector(p: Params) -> np.ndarray:
    return np.array([float(getattr(p, name)) for name in PARAM_NAMES], dtype=np.float64)


def vector_to_params(vec: np.ndarray) -> Params:
    kwargs = {}
    for i, name in enumerate(PARAM_NAMES):
        lo, hi = PARAM_BOUNDS[name]
        v = float(vec[i])
        if v < lo:
            v = lo
        elif v > hi:
            v = hi
        kwargs[name] = v
    return Params(**kwargs)


def load_params(weights_file: Path | None = None) -> Params:
    """Loads weights.npz from the agent folder if present; otherwise returns defaults."""
    path = weights_file or (Path(__file__).parent / "weights.npz")
    if not path.is_file():
        return Params()
    data = np.load(path)
    p = Params()
    if "values" in data and "names" in data:
        names = [str(x) for x in data["names"].tolist()]
        vals = data["values"].tolist()
        for name, val in zip(names, vals):
            if name in PARAM_BOUNDS:
                lo, hi = PARAM_BOUNDS[name]
                setattr(p, name, max(lo, min(hi, float(val))))
    else:
        for name in PARAM_NAMES:
            if name in data:
                lo, hi = PARAM_BOUNDS[name]
                setattr(p, name, max(lo, min(hi, float(data[name]))))
    return p


def save_params(p: Params, weights_file: Path) -> None:
    np.savez(
        weights_file,
        names=np.array(PARAM_NAMES),
        values=params_to_vector(p),
    )
