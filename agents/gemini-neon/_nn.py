"""Pure-NumPy inference and shared feature extractors for Colab-trained neural models:
1. MotionPredictor (motion_net.npz): Nonlinear enemy trajectory correction at 5 horizons.
2. SkillPolicyNet (policy_net.npz): Multi-head skill-conditioned tactical & mechanical RL policy
   (controlling route exploration, edge-drop hook escapes, rocket-boost speed/climb, relays, & tempo).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from arena import FlagStatus, HookState, Weapon

from _geom import MapGeometry

# ------------------------------------------------------------------
# 1. NONLINEAR ENEMY MOTION PREDICTOR
# ------------------------------------------------------------------
MOTION_HORIZONS = (4.0, 8.0, 12.0, 18.0, 25.0)
MOTION_FEAT_DIM = 24
_TILE_ENC = (0.0, 1.0, -1.0, 0.6)
_PROBE_OFFS = (
    (32.0, 0.0),
    (-32.0, 0.0),
    (0.0, 32.0),
    (0.0, -32.0),
    (32.0, 32.0),
    (-32.0, 32.0),
    (32.0, -32.0),
    (-32.0, -32.0),
)


def extract_motion_features(
    e, ax: float, ay: float, carrying: bool, geom: MapGeometry
) -> np.ndarray:
    """24-dim local physics & geometry feature vector for one enemy player."""
    out = np.zeros(MOTION_FEAT_DIM, dtype=np.float32)
    out[0] = max(-2.0, min(2.0, e.vx / 15.0))
    out[1] = max(-2.0, min(2.0, e.vy / 15.0))
    out[2] = max(-2.0, min(2.0, ax / 5.0))
    out[3] = max(-2.0, min(2.0, ay / 5.0))
    out[4] = 1.0 if e.grounded else 0.0
    out[5] = 1.0 if e.air_jump_used else 0.0
    hs = int(e.hook_state)
    if 0 <= hs < 4:
        out[6 + hs] = 1.0
    if hs in (HookState.FLYING, HookState.ATTACHED):
        out[10] = max(-1.2, min(1.2, (e.hook_x - e.x) / 380.0))
        out[11] = max(-1.2, min(1.2, (e.hook_y - e.y) / 380.0))
    out[12] = 1.0 if carrying else 0.0
    out[13] = geom.ceil_clearance_tiles(e.x, e.y) / 15.0
    out[14] = 1.0 if geom.is_pit_below(e.x, e.y) else 0.0
    out[15] = min(max(0.0, geom.floor_y_at(e.x, e.y) - e.y) / 200.0, 2.0)
    ex, ey = e.x, e.y
    for i, (ox, oy) in enumerate(_PROBE_OFFS):
        out[16 + i] = _TILE_ENC[geom.tile_at(ex + ox, ey + oy)]
    return out


class MotionPredictor:
    """Fast NumPy MLP (LayerNorm + SiLU) predicting residual (ddx, ddy) at 5 horizons."""

    def __init__(self, path: Path | None = None):
        p = path or (Path(__file__).parent / "motion_net.npz")
        self.loaded = False
        self.layers: list[dict[str, np.ndarray]] = []
        self.head_w: np.ndarray | None = None
        self.head_b: np.ndarray | None = None
        if not p.is_file():
            return
        with np.load(p) as data:
            depth = int(data["depth"])
            for i in range(depth):
                self.layers.append(
                    {
                        "w": data[f"{i}.weight"].astype(np.float32),
                        "b": data[f"{i}.bias"].astype(np.float32),
                        "s": data[f"{i}.scale"].astype(np.float32),
                        "sh": data[f"{i}.shift"].astype(np.float32),
                    }
                )
            self.head_w = data["head.weight"].astype(np.float32)
            self.head_b = data["head.bias"].astype(np.float32)
        self.loaded = True

    def forward_batch(self, x: np.ndarray) -> np.ndarray:
        """x: (B, 24) -> (B, 10) residual displacements in world units."""
        h = x
        for lay in self.layers:
            h = h @ lay["w"].T + lay["b"]
            mean = h.mean(axis=-1, keepdims=True)
            var = h.var(axis=-1, keepdims=True)
            h = (h - mean) / np.sqrt(var + 1e-5)
            h = h * lay["s"] + lay["sh"]
            # SiLU: x * sigmoid(x)
            h = h / (1.0 + np.exp(-np.clip(h, -12.0, 12.0)))
        return (h @ self.head_w.T + self.head_b) * 100.0

    def predict_correction(
        self, preds_10: np.ndarray, ticks: float
    ) -> tuple[float, float]:
        """Linearly interpolates residual (ddx, ddy) at `ticks` from 5-horizon output."""
        if ticks <= 0.5:
            return 0.0, 0.0
        if ticks <= MOTION_HORIZONS[0]:
            alpha = ticks / MOTION_HORIZONS[0]
            return float(preds_10[0] * alpha), float(preds_10[1] * alpha)
        for i in range(len(MOTION_HORIZONS) - 1):
            t0, t1 = MOTION_HORIZONS[i], MOTION_HORIZONS[i + 1]
            if ticks <= t1:
                alpha = (ticks - t0) / (t1 - t0)
                dx = preds_10[2 * i] * (1.0 - alpha) + preds_10[2 * i + 2] * alpha
                dy = preds_10[2 * i + 1] * (1.0 - alpha) + preds_10[2 * i + 3] * alpha
                return float(dx), float(dy)
        return float(preds_10[8]), float(preds_10[9])


# ------------------------------------------------------------------
# 2. SKILL-CONDITIONED MULTI-HEAD TACTICAL & MECHANICAL RL POLICY
# ------------------------------------------------------------------
# Heads:
#   0: role_mode   (6) -> 0=direct, 1=high_flank, 2=edge_drop_swing, 3=relay_escort, 4=defend_intercept, 5=power_armup
#   1: rocket_mode (3) -> 0=off, 1=speed_boost, 2=unhookable_climb
#   2: move_style  (3) -> 0=fast_sling, 1=edge_swing_evade, 2=combat_hook_kite
#   3: detour_mode (3) -> 0=zero_detour, 1=on_path_only, 2=armup_heal
#   4: combat_mode (3) -> 0=evade_run, 1=optimal, 2=aggressive_finish
SKILL_HEAD_SIZES = (6, 3, 3, 3, 3)
POLICY_OBS_DIM = 96
TEAM_VIEW_DIM = 32
POLICY_FRAME_SKIP = 5  # 10 Hz high-level skill + macro decisions


def extract_skill_obs(
    state,
    players,
    me,
    allies,
    enemies,
    team: int,
    team_size: int,
    geom: MapGeometry,
    can_rocket_speed: bool,
    can_rocket_climb: bool,
    can_edge_drop: bool,
) -> np.ndarray:
    """96-dim mirrored player observation for SkillPolicyNet (own stand always left)."""
    out = np.zeros(POLICY_OBS_DIM, dtype=np.float32)
    if not me.alive:
        return out

    side = geom.stand_dir_x  # +1 if enemy stand right of own stand, else -1
    own_f = state.flags[team]
    en_f = state.flags[1 - team]
    own_stand = geom.own_stand
    en_stand = geom.enemy_stand
    fdist = max(geom.flag_dist, 10.0)
    here = (me.x, me.y)

    we_carry_id = en_f.carrier if (en_f.status == FlagStatus.CARRIED) else -1
    en_carry_id = own_f.carrier if (own_f.status == FlagStatus.CARRIED) else -1
    am_carrier = (we_carry_id == me.id)

    # 0..23: Self physics & inventory
    out[0] = max(-2.0, min(2.0, me.vx * side / 15.0))
    out[1] = max(-2.0, min(2.0, me.vy / 15.0))
    out[2] = min(2.0, math.hypot(me.vx, me.vy) / 15.0)
    out[3] = me.health / 10.0
    out[4] = me.armor / 10.0
    out[5] = 1.0 if me.grounded else 0.0
    out[6] = 1.0 if me.air_jump_used else 0.0
    out[7] = min(2.0, me.reload_ticks / 25.0)
    out[8] = 1.0 if me.has_weapon[Weapon.GRENADE] else 0.0
    out[9] = max(0.0, me.ammo[Weapon.GRENADE]) / 10.0
    out[10] = 1.0 if me.has_weapon[Weapon.LASER] else 0.0
    out[11] = max(0.0, me.ammo[Weapon.LASER]) / 10.0
    out[12] = 1.0 if me.has_weapon[Weapon.SHOTGUN] else 0.0
    out[13] = max(0.0, me.ammo[Weapon.SHOTGUN]) / 10.0
    out[14] = 1.0 if me.weapon == Weapon.NINJA else 0.0
    out[15] = me.hook_state / 3.0
    out[16] = 1.0 if am_carrier else 0.0
    out[17] = geom.ceil_clearance_tiles(me.x, me.y) / 15.0
    pit_now = geom.is_pit_below(me.x, me.y)
    out[18] = 1.0 if pit_now else 0.0
    d_clear = (geom.floor_y_at(me.x, me.y) - me.y) if pit_now else 800.0
    out[19] = min(2.0, max(0.0, d_clear) / 400.0)
    out[20] = 1.0 if geom.is_unhookable_near(me.x, me.y) else 0.0
    out[21] = 1.0 if geom.solid_hook_reachable(me.x, me.y, 350.0) else 0.0
    out[22] = 1.0 if can_rocket_speed else 0.0
    out[23] = 1.0 if can_rocket_climb else 0.0

    # 24..45: Map & Route topology
    d_os = geom.distance(here, own_stand)
    d_es = geom.distance(here, en_stand)
    d_of = geom.distance(here, (own_f.x, own_f.y))
    d_ef = geom.distance(here, (en_f.x, en_f.y))
    out[24] = min(2.0, d_os / fdist)
    out[25] = min(2.0, d_es / fdist)
    out[26] = min(2.0, d_of / fdist)
    out[27] = min(2.0, d_ef / fdist)
    out[28] = min(2.0, fdist / 200.0)
    out[29] = 1.0 if geom.has_death else 0.0
    out[30] = 1.0 if geom.has_unhookable else 0.0
    out[31] = 1.0 if geom.edge_escape_waypoints else 0.0

    primary_goal = own_stand if am_carrier else (en_f.x, en_f.y)
    wp5 = geom.waypoint(here, primary_goal, 5)
    wp9 = geom.waypoint(here, primary_goal, 9)
    out[32] = max(-2.0, min(2.0, (wp5[0] - me.x) * side / 200.0))
    out[33] = max(-2.0, min(2.0, (wp5[1] - me.y) / 200.0))
    out[34] = max(-2.0, min(2.0, (wp9[0] - me.x) * side / 300.0))
    out[35] = max(-2.0, min(2.0, (wp9[1] - me.y) / 300.0))

    out[36] = min(2.0, geom.distance(here, geom.high_flank) / fdist) if geom.high_flank else 2.0
    out[37] = min(2.0, geom.distance(here, geom.low_flank) / fdist) if geom.low_flank else 2.0
    if geom.edge_escape_waypoints:
        best_ed = min(geom.distance(here, ept) for ept in geom.edge_escape_waypoints)
        out[38] = min(2.0, best_ed / fdist)
    else:
        out[38] = 2.0
    out[39] = 1.0 if can_edge_drop else 0.0

    os_idx = int(own_f.status)
    es_idx = int(en_f.status)
    if 0 <= os_idx < 3:
        out[40 + os_idx] = 1.0
    if 0 <= es_idx < 3:
        out[43 + es_idx] = 1.0

    # 46..59: Macro / Score / Team context
    score_diff = state.score[team] - state.score[1 - team]
    out[46] = max(-2.0, min(2.0, score_diff / 200.0))
    out[47] = min(1.5, state.ticks_left / 9000.0)
    out[48] = team_size / 4.0
    out[49] = (len(allies) - len(enemies)) / max(team_size, 1)

    # Distance rank among alive allies (gives clear role differentiation!)
    rank_own = sum(1 for a in allies if geom.distance((a.x, a.y), own_stand) < d_os)
    rank_ef = sum(1 for a in allies if geom.distance((a.x, a.y), (en_f.x, en_f.y)) < d_ef)
    out[50] = rank_own / max(team_size, 1)
    out[51] = rank_ef / max(team_size, 1)

    if we_carry_id >= 0 and players[we_carry_id].alive:
        wc = players[we_carry_id]
        out[52] = (wc.health + wc.armor) / 20.0
        out[53] = max(0.0, min(1.0, 1.0 - geom.distance((wc.x, wc.y), own_stand) / fdist))
    if en_carry_id >= 0 and players[en_carry_id].alive:
        ec = players[en_carry_id]
        out[54] = (ec.health + ec.armor) / 20.0
        out[55] = max(0.0, min(1.0, 1.0 - geom.distance((ec.x, ec.y), en_stand) / fdist))

    other_allies = [a for a in allies if a.id != me.id]
    if other_allies:
        cd = min(math.hypot(a.x - me.x, a.y - me.y) for a in other_allies)
        out[56] = min(2.0, cd / 500.0)
    else:
        out[56] = 2.0

    if enemies:
        min_eh = min(geom.distance((e.x, e.y), own_stand) for e in enemies)
        out[57] = min(2.0, min_eh / fdist)
    else:
        out[57] = 2.0

    # Enemies blocking direct escape/attack ahead and chasing closely
    blk = 0
    chase = 0
    for e in enemies:
        if math.hypot(e.x - wp9[0], e.y - wp9[1]) < 260.0:
            blk += 1
        if math.hypot(e.x - me.x, e.y - me.y) < 420.0:
            chase += 1
    out[58] = min(1.5, blk / 3.0)
    out[59] = min(1.5, chase / 3.0)

    # 60..83: Nearest 3 enemies (3 x 8)
    en_sorted = sorted(enemies, key=lambda e: (e.x - me.x) ** 2 + (e.y - me.y) ** 2)[:3]
    for i, e in enumerate(en_sorted):
        base = 60 + i * 8
        out[base] = 1.0
        out[base + 1] = max(-3.0, min(3.0, (e.x - me.x) * side / 600.0))
        out[base + 2] = max(-3.0, min(3.0, (e.y - me.y) / 600.0))
        out[base + 3] = max(-2.0, min(2.0, (e.vx - me.vx) * side / 15.0))
        out[base + 4] = max(-2.0, min(2.0, (e.vy - me.vy) / 15.0))
        out[base + 5] = (e.health + e.armor) / 20.0
        out[base + 6] = 1.0 if geom.map.line_of_sight(here, (e.x, e.y)) else 0.0
        out[base + 7] = 1.0 if e.id == en_carry_id else 0.0

    # 84..95: Nearest 2 teammates (2 x 6)
    al_sorted = sorted(other_allies, key=lambda a: (a.x - me.x) ** 2 + (a.y - me.y) ** 2)[:2]
    for i, a in enumerate(al_sorted):
        base = 84 + i * 6
        out[base] = 1.0
        out[base + 1] = max(-3.0, min(3.0, (a.x - me.x) * side / 600.0))
        out[base + 2] = max(-3.0, min(3.0, (a.y - me.y) / 600.0))
        out[base + 3] = (a.health + a.armor) / 20.0
        out[base + 4] = 1.0 if a.id == we_carry_id else 0.0
        out[base + 5] = min(2.0, geom.distance((a.x, a.y), (en_f.x, en_f.y)) / fdist)

    return out


def extract_team_view(
    state, players, allies, enemies, team: int, team_size: int, geom: MapGeometry
) -> np.ndarray:
    """32-dim global centralized critic view (used only during Colab MAPPO training)."""
    out = np.zeros(TEAM_VIEW_DIM, dtype=np.float32)
    own_f = state.flags[team]
    en_f = state.flags[1 - team]
    fdist = max(geom.flag_dist, 10.0)
    out[0] = max(-2.0, min(2.0, (state.score[team] - state.score[1 - team]) / 200.0))
    out[1] = min(1.5, state.ticks_left / 9000.0)
    out[2] = len(allies) / max(team_size, 1)
    out[3] = len(enemies) / max(team_size, 1)
    out[4] = float(own_f.status) / 2.0
    out[5] = float(en_f.status) / 2.0
    out[6] = min(2.0, geom.distance((own_f.x, own_f.y), geom.enemy_stand) / fdist)
    out[7] = min(2.0, geom.distance((en_f.x, en_f.y), geom.own_stand) / fdist)
    out[8] = own_f.return_ticks / 1500.0
    out[9] = en_f.return_ticks / 1500.0
    # Aggregate ally and enemy health/weapons/positions (slots 10..31)
    if allies:
        out[10] = sum(a.health + a.armor for a in allies) / (20.0 * team_size)
        out[11] = min(geom.distance((a.x, a.y), (en_f.x, en_f.y)) for a in allies) / fdist
        out[12] = min(geom.distance((a.x, a.y), geom.own_stand) for a in allies) / fdist
        out[13] = sum(1 for a in allies if a.has_weapon[Weapon.GRENADE] and a.ammo[Weapon.GRENADE] > 0) / max(team_size, 1)
        out[14] = sum(1 for a in allies if a.has_weapon[Weapon.LASER] and a.ammo[Weapon.LASER] > 0) / max(team_size, 1)
        out[15] = sum(1 for a in allies if geom.is_pit_below(a.x, a.y)) / max(team_size, 1)
    if enemies:
        out[16] = sum(e.health + e.armor for e in enemies) / (20.0 * team_size)
        out[17] = min(geom.distance((e.x, e.y), (own_f.x, own_f.y)) for e in enemies) / fdist
        out[18] = min(geom.distance((e.x, e.y), geom.enemy_stand) for e in enemies) / fdist
        out[19] = sum(1 for e in enemies if e.has_weapon[Weapon.GRENADE] and e.ammo[Weapon.GRENADE] > 0) / max(team_size, 1)
        out[20] = sum(1 for e in enemies if e.has_weapon[Weapon.LASER] and e.ammo[Weapon.LASER] > 0) / max(team_size, 1)
    out[21] = min(2.0, fdist / 200.0)
    out[22] = 1.0 if geom.has_death else 0.0
    out[23] = 1.0 if geom.has_unhookable else 0.0
    out[24] = team_size / 4.0
    return out


class SkillPolicyNet:
    """Fast NumPy inference for Colab-trained multi-head SkillPolicyNet (policy_net.npz)."""

    def __init__(self, path: Path | None = None):
        p = path or (Path(__file__).parent / "policy_net.npz")
        self.loaded = False
        self.layers: list[dict[str, np.ndarray]] = []
        self.head_w: np.ndarray | None = None
        self.head_b: np.ndarray | None = None
        if not p.is_file():
            return
        with np.load(p) as data:
            depth = int(data["depth"])
            for i in range(depth):
                self.layers.append(
                    {
                        "w": data[f"{i}.weight"].astype(np.float32),
                        "b": data[f"{i}.bias"].astype(np.float32),
                        "s": data[f"{i}.scale"].astype(np.float32),
                        "sh": data[f"{i}.shift"].astype(np.float32),
                    }
                )
            self.head_w = data["head.weight"].astype(np.float32)
            self.head_b = data["head.bias"].astype(np.float32)
        if self.layers[0]["w"].shape[1] != POLICY_OBS_DIM or len(self.head_b) != sum(SKILL_HEAD_SIZES):
            return
        self.loaded = True

    def act_batch(
        self, obs: np.ndarray, rng: np.random.Generator | None = None, temperature: float = 0.0
    ) -> np.ndarray:
        """obs: (N, POLICY_OBS_DIM) -> (N, 5) int32 skill actions."""
        h = obs
        for lay in self.layers:
            h = h @ lay["w"].T + lay["b"]
            mean = h.mean(axis=-1, keepdims=True)
            var = h.var(axis=-1, keepdims=True)
            h = (h - mean) / np.sqrt(var + 1e-5)
            h = np.maximum(h * lay["s"] + lay["sh"], 0.0)
        logits = h @ self.head_w.T + self.head_b
        if rng is not None and temperature > 0.0:
            logits = logits / temperature + rng.gumbel(size=logits.shape).astype(np.float32)
        splits = np.split(logits, np.cumsum(SKILL_HEAD_SIZES)[:-1], axis=-1)
        return np.stack([part.argmax(axis=-1) for part in splits], axis=-1).astype(np.int32)
