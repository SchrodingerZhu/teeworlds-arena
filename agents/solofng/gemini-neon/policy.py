"""Map-agnostic parameterized & neural Actor-Critic policy (NumPy-only inference).

All 48 observation features are strictly relative, dimensionless physics/game-state
quantities (zero absolute coordinates, zero map dimensions, zero player index), so
learned weights generalize cleanly across arbitrary maps and 2..16 players.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

# Carefully engineered physical & tactical baseline parameters
DEFAULT_PARAMS: dict[str, float] = {
    "spike_pt_weight": 1.0,
    "spike_time_bias": 0.90,
    "spike_ceiling_penalty": 0.85,
    "spike_over_death_penalty": 1.25,
    "spike_greed_1v1": 1.15,
    "spike_tempo_crowd": 0.85,
    "spike_dsafe_penalty": 0.42,
    "steal_value_mult": 1.75,
    "own_victim_bonus": 0.35,
    "victim_threat_penalty": 0.25,
    "victim_min_margin_ticks": 28.0,
    "crowd_max_carry_4p": 5.2,
    "crowd_max_carry_large": 3.4,
    "hunt_near_spike_w": 1.8,
    "shot_armed_threat_w": 5.2,
    "shot_over_spike_w": 6.5,
    "shot_carrier_w": 3.4,
    "shot_leader_w": 1.4,
    "shot_dist_w": 1.6,
    "bounce_shot_min_conf": 0.45,
    "cover_retreat_thresh": 7.0,
    "cover_aggro_reloading_enemy": 1.4,
    "hook_boost_min_dist": 240.0,
    "hook_release_speed": 13.8,
    "hot_steal_dist": 370.0,
    "unfrozen_knock_enable": 1.0,
}

PARAM_KEYS = tuple(DEFAULT_PARAMS.keys())

# Neural Actor-Critic architecture constants (pure NumPy inference)
OBS_DIM = 48
HIDDEN1 = 192
HIDDEN2 = 192
# Factored 4-head tactical action space:
#   Head 0 (5): Macro Tactical Mode  [0=BALANCED, 1=COMMIT_SACRIFICE, 2=AGRO_HUNT, 3=EVADE_COVER, 4=SPIKE_VULTURE]
#   Head 1 (6): Combat Micro-Move    [0=DIRECT, 1=STRAFE_L_JUKE, 2=STRAFE_R_JUKE, 3=KITE_RANGE, 4=HIGH_GROUND, 5=BAIT_SPIKE]
#   Head 2 (3): Spike Tier Greed     [0=FAST_TEMPO, 1=BALANCED, 2=HIGH_VALUE_GREED]
#   Head 3 (3): Laser/Hunt Focus     [0=THREAT_FIRST, 1=CARRIER_STEAL, 2=LEADER_TEMPO]
HEAD_DIMS = (5, 6, 3, 3)
TOTAL_LOGITS = sum(HEAD_DIMS)  # 17
DEFAULT_ACTIONS = (0, 0, 1, 0)  # Exact handcrafted baseline behavior
DECISION_STRIDE = 4  # Query neural tactical head every 4 ticks (80 ms); micro physics/laser/safety run at 50 Hz


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def build_observation(
    me,
    state,
    intel,
    num_players: int,
    enemies: list,
    unfrozen: list,
    frozen: list,
    armed_threats: list,
    leader_score: int,
    second_score: int,
    best_victim,
    best_victim_plan,
) -> np.ndarray:
    """Extracts a 48-dim strictly map-invariant, seat-invariant observation vector."""
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    mx, my = me.x, me.y

    # [0..12] Self physical & safety state
    obs[0] = _clamp(me.vx / 15.0, -2.0, 2.0)
    obs[1] = _clamp(me.vy / 15.0, -2.0, 2.0)
    obs[2] = 1.0 if me.grounded else 0.0
    obs[3] = 1.0 if me.air_jump_used else 0.0
    obs[4] = min(me.reload_ticks[4], 50) / 40.0  # Weapon.LASER == 4
    obs[5] = min(me.reload_ticks[0], 20) / 15.0  # Weapon.HAMMER == 0
    obs[6] = 1.0 if me.weapon == 4 else 0.0
    obs[7] = 1.0 if me.hook_state == 0 else 0.0  # HookState.IDLE == 0
    obs[8] = 1.0 if (me.hook_state == 2 and me.hooked_player == -1) else 0.0  # ATTACHED wall
    obs[9] = 1.0 if me.hooked_player >= 0 else 0.0
    obs[10] = 1.0 if intel.is_safe_tile(mx, my) else 0.0
    my_hd, my_hp = intel.fall_hazard_info(mx, my)
    obs[11] = (min(my_hd, 25) / 25.0) if my_hd < 255 else 1.0
    obs[12] = 1.0 if (my_hd < 255 and my_hp == 255) else ((my_hp / 10.0) if my_hd < 255 else 0.0)

    # [13..19] Match context
    obs[13] = num_players / 16.0
    obs[14] = 1.0 if num_players == 2 else 0.0
    obs[15] = 1.0 if num_players >= 8 else 0.0
    obs[16] = min(state.ticks_left, 9000) / 9000.0
    obs[17] = _clamp((me.score - leader_score) / 25.0, -2.0, 2.0)
    obs[18] = _clamp((me.score - second_score) / 25.0, -2.0, 2.0)
    obs[19] = len(frozen) / max(1, len(enemies))

    # [20..35] Nearest two unfrozen enemies (sorted by distance)
    if unfrozen:
        # Fast O(N) top-2 selection without full sort
        e1 = None
        d1 = 1e9
        e2 = None
        d2 = 1e9
        for e in unfrozen:
            d = math.hypot(e.x - mx, e.y - my)
            if d < d1:
                e2, d2 = e1, d1
                e1, d1 = e, d
            elif d < d2:
                e2, d2 = e, d

        if e1 is not None:
            e1_los = d1 < 860.0 and intel.map.line_of_sight((mx, my), (e1.x, e1.y))
            e1_hd, e1_hp = intel.fall_hazard_info(e1.x, e1.y)
            e1_fc, _ = intel.frozen_cost_at(0, e1.x, e1.y)
            obs[20] = 1.0
            obs[21] = _clamp((e1.x - mx) / 800.0, -2.0, 2.0)
            obs[22] = _clamp((e1.y - my) / 800.0, -2.0, 2.0)
            obs[23] = min(d1, 1600.0) / 800.0
            obs[24] = 1.0 if e1_los else 0.0
            obs[25] = min(e1.reload_ticks[4], 50) / 40.0
            obs[26] = _clamp((e1.reload_ticks[4] - me.reload_ticks[4]) / 40.0, -1.5, 1.5)
            obs[27] = 1.0 if (e1_hd < 255 and 0 < e1_hp < 255) else 0.0
            obs[28] = 1.0 if e1.hooked_player >= 0 else 0.0
            obs[29] = min(e1_fc, 300) / 300.0

        if e2 is not None:
            e2_los = d2 < 860.0 and intel.map.line_of_sight((mx, my), (e2.x, e2.y))
            obs[30] = 1.0
            obs[31] = min(d2, 1600.0) / 800.0
            obs[32] = 1.0 if e2_los else 0.0
            obs[33] = min(e2.reload_ticks[4], 50) / 40.0

    obs[34] = min(len(armed_threats), 4) / 4.0
    obs[35] = min(len(unfrozen), 8) / 8.0

    # [36..47] Best frozen victim context (falls back to closest frozen enemy if none selected)
    fv = best_victim
    if fv is None and frozen:
        fv = min(frozen, key=lambda f: math.hypot(f.x - mx, f.y - my))
    if fv is not None:
        dfv = math.hypot(fv.x - mx, fv.y - my)
        fc0, gpts0 = intel.frozen_cost_at(0, fv.x, fv.y)
        _, _, oh_pts = intel.overhead_spike_at(fv.x, fv.y)
        best_pts = best_victim_plan[3] if best_victim_plan is not None else max(gpts0, oh_pts)
        armed_near_v = 0
        for ue in unfrozen:
            if math.hypot(ue.x - fv.x, ue.y - fv.y) < 500.0 and ue.reload_ticks[4] < 20:
                armed_near_v += 1
        obs[36] = 1.0
        obs[37] = _clamp((fv.x - mx) / 800.0, -2.0, 2.0)
        obs[38] = _clamp((fv.y - my) / 800.0, -2.0, 2.0)
        obs[39] = min(dfv, 1600.0) / 800.0
        obs[40] = min(fv.frozen_ticks, 500) / 500.0
        obs[41] = 1.0 if fv.last_touched_by == me.id else 0.0
        obs[42] = 1.0 if (fv.last_touched_by >= 0 and fv.last_touched_by != me.id) else 0.0
        obs[43] = 1.0 if me.hooked_player == fv.id else 0.0
        obs[44] = min(fc0, 300) / 300.0
        obs[45] = min(best_pts, 10) / 10.0
        obs[46] = 1.0 if oh_pts > 0 else 0.0
        obs[47] = min(armed_near_v, 4) / 4.0

    return obs


class TacticalPolicy:
    """Fast map-agnostic Actor-Critic tactical policy (pure NumPy inference)."""

    def __init__(self, weights_path: Path | None = None) -> None:
        self.params = dict(DEFAULT_PARAMS)
        self.has_actor = False
        self.w1: np.ndarray | None = None
        self.b1: np.ndarray | None = None
        self.w2: np.ndarray | None = None
        self.b2: np.ndarray | None = None
        self.w_act: np.ndarray | None = None
        self.b_act: np.ndarray | None = None
        self.obs_mean: np.ndarray | None = None
        self.obs_inv_std: np.ndarray | None = None

        if weights_path is not None and weights_path.is_file():
            self.load(weights_path)

    def load(self, path: Path) -> None:
        data = np.load(path, allow_pickle=False)
        if "param_vec" in data and "param_keys" in data:
            keys = [str(k) for k in data["param_keys"].tolist()]
            vec = data["param_vec"].tolist()
            for k, v in zip(keys, vec):
                if k in self.params:
                    self.params[k] = float(v)
        if "w1" in data and "w2" in data and "w_act" in data:
            self.load_actor_dict(
                w1=data["w1"],
                b1=data["b1"],
                w2=data["w2"],
                b2=data["b2"],
                w_act=data["w_act"],
                b_act=data["b_act"],
                obs_mean=data["obs_mean"] if "obs_mean" in data else None,
                obs_std=data["obs_std"] if "obs_std" in data else None,
            )

    def load_actor_dict(
        self,
        w1: np.ndarray,
        b1: np.ndarray,
        w2: np.ndarray,
        b2: np.ndarray,
        w_act: np.ndarray,
        b_act: np.ndarray,
        obs_mean: np.ndarray | None = None,
        obs_std: np.ndarray | None = None,
    ) -> None:
        self.w1 = np.ascontiguousarray(w1, dtype=np.float32)
        self.b1 = np.ascontiguousarray(b1, dtype=np.float32)
        self.w2 = np.ascontiguousarray(w2, dtype=np.float32)
        self.b2 = np.ascontiguousarray(b2, dtype=np.float32)
        self.w_act = np.ascontiguousarray(w_act, dtype=np.float32)
        self.b_act = np.ascontiguousarray(b_act, dtype=np.float32)
        if obs_mean is not None and obs_std is not None:
            self.obs_mean = np.ascontiguousarray(obs_mean, dtype=np.float32)
            self.obs_inv_std = np.ascontiguousarray(1.0 / np.maximum(obs_std, 1e-3), dtype=np.float32)
        else:
            self.obs_mean = None
            self.obs_inv_std = None
        self.has_actor = True

    def forward_logits(self, obs: np.ndarray) -> np.ndarray:
        x = obs
        if self.obs_mean is not None:
            x = np.clip((x - self.obs_mean) * self.obs_inv_std, -5.0, 5.0)
        h1 = np.tanh(x @ self.w1 + self.b1)
        h2 = np.tanh(h1 @ self.w2 + self.b2)
        return h2 @ self.w_act + self.b_act

    def act_greedy(self, obs: np.ndarray) -> tuple[int, int, int, int]:
        if not self.has_actor:
            return DEFAULT_ACTIONS
        logits = self.forward_logits(obs)
        return (
            int(np.argmax(logits[0:5])),
            int(np.argmax(logits[5:11])),
            int(np.argmax(logits[11:14])),
            int(np.argmax(logits[14:17])),
        )

    def act_sample_heads(self, obs: np.ndarray, rng: np.random.Generator) -> tuple[tuple[int, int, int, int], tuple[float, float, float, float]]:
        """Samples factored discrete actions and returns (actions_tuple, per_head_logps)."""
        logits = self.forward_logits(obs)
        actions = []
        logps = []
        off = 0
        for dim in HEAD_DIMS:
            seg = logits[off : off + dim].astype(np.float64)
            m = float(np.max(seg))
            ex = np.exp(seg - m)
            s = float(np.sum(ex))
            probs = ex / s
            a = int(rng.choice(dim, p=probs))
            actions.append(a)
            logps.append(float((seg[a] - m) - math.log(s)))
            off += dim
        return (actions[0], actions[1], actions[2], actions[3]), (logps[0], logps[1], logps[2], logps[3])
