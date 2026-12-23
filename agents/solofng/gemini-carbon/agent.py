"""gemini-carbon: Hybrid Physics-Search + GPU-PPO Neural Tactical Agent for SoloFNG.

Architecture:
1. Map-agnostic topology & fall-cone point-of-no-return trap analysis (`topology.py`).
2. Sub-millisecond inlined C++-matched ballistic simulation (`physics.py`) for:
   - 5-angle steered hammer knockback search (curves victims around lips/into spikes),
   - Exact ballistic hook-release & floor-pit slingshot throws,
   - Stalled-drag & wall-spike leapfrog-hammer transitions,
   - Opportunistic kill-stealing ("vulture tap") up to 376 units away,
   - Mandatory 20-tick self-safety & abyss-chasm shield.
3. 3-ray (center + shoulder-clipping) hitscan laser combat with frozen-body occlusion
   avoidance, entity-order `frozen_ticks==1` instant re-freeze, off-angle shooting while
   dragging hooked victims, and 1-tick weapon pre-switching.
4. Pure-NumPy inference of a GPU-PPO trained 2-layer (`24 -> 64 -> 64 -> 1`) Residual
   Tactical Policy Network (`weights.npz`), scoring macro-action candidates (Aggressive
   Duel, Cooldown Kite/Cover, and per-victim Spike Sacrifices) in ~0.025 ms/tick.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from arena.solofng import Context, HookState, Input, State, Weapon
from physics import (
    HAMMER_REACH,
    predict_hammer_vel,
    ray_blocked_by_frozen,
    simulate_frozen_ballistic,
    simulate_self_hazard,
)
from topology import TILE, Topology

LASER_REACH = 800.0
HOOK_REACH = 376.0
HOOK_FIRE_SPEED = 80.0
MAX_PLAYER_HOOK_TICKS = 55  # Refresh 1 tick before DDNet's 62-tick (1.25s) forced retract

POLICY_IN = 24
POLICY_HID = 64
LASER_IN = 12
LASER_HID = 32
MAX_CANDIDATES = 8

SCALAR_KEYS = (
    "bonus_scale",
    "victim_me_dist_cost",
    "victim_spike_dist_cost",
    "threat_drag_penalty",
    "steal_bonus",
    "own_touch_bonus",
    "min_victim_utility",
    "slingshot_dist_tiles",
    "kiting_reload_gap",
    "leader_snipe_bonus",
    "nn_scale",
)

DEFAULT_SCALARS: dict[str, float] = {
    "bonus_scale": 1.0,
    "victim_me_dist_cost": 0.40,
    "victim_spike_dist_cost": 0.42,
    "threat_drag_penalty": 0.14,
    "steal_bonus": 2.6,
    "own_touch_bonus": 1.0,
    "min_victim_utility": -7.5,
    "slingshot_dist_tiles": 7.0,
    "kiting_reload_gap": 12.0,
    "leader_snipe_bonus": 18.0,
    "nn_scale": 1.0,
}

_HAMMER_ANGLES = (
    (1.0, 0.0),
    (0.9063078, -0.4226183),
    (0.9063078, 0.4226183),
    (0.6691306, -0.7431448),
    (0.6691306, 0.7431448),
)


def default_model_arrays() -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {k: np.array(v, dtype=np.float32) for k, v in DEFAULT_SCALARS.items()}
    # 2-hidden-layer Tactical Policy MLP (24 -> 64 -> 64 -> 1), zero-initialized last layer for exact residual start
    rng = np.random.default_rng(42)
    arrays["p_w1"] = (rng.standard_normal((POLICY_IN, POLICY_HID)) * (1.0 / math.sqrt(POLICY_IN))).astype(np.float32)
    arrays["p_b1"] = np.zeros(POLICY_HID, dtype=np.float32)
    arrays["p_w2"] = (rng.standard_normal((POLICY_HID, POLICY_HID)) * (1.0 / math.sqrt(POLICY_HID))).astype(np.float32)
    arrays["p_b2"] = np.zeros(POLICY_HID, dtype=np.float32)
    arrays["p_w3"] = np.zeros((POLICY_HID, 1), dtype=np.float32)
    arrays["p_b3"] = np.zeros(1, dtype=np.float32)

    # Laser target residual scorer (12 -> 32 -> 1)
    arrays["l_w1"] = (rng.standard_normal((LASER_IN, LASER_HID)) * (1.0 / math.sqrt(LASER_IN))).astype(np.float32)
    arrays["l_b1"] = np.zeros(LASER_HID, dtype=np.float32)
    arrays["l_w2"] = np.zeros((LASER_HID, 1), dtype=np.float32)
    arrays["l_b2"] = np.zeros(1, dtype=np.float32)
    return arrays


def load_model(override: dict[str, np.ndarray] | None = None) -> tuple[dict[str, float], dict[str, np.ndarray], bool]:
    arrays = default_model_arrays()
    if override is not None:
        for k, v in override.items():
            if k in arrays and np.asarray(v).shape == arrays[k].shape:
                arrays[k] = np.asarray(v, dtype=np.float32)
    else:
        path = Path(__file__).parent / "weights.npz"
        if path.is_file():
            with np.load(path) as data:
                for k in arrays:
                    if k in data and np.asarray(data[k]).shape == arrays[k].shape:
                        arrays[k] = np.asarray(data[k], dtype=np.float32)

    scalars = {k: float(arrays[k]) for k in SCALAR_KEYS}
    has_nn = bool(
        scalars["nn_scale"] != 0.0
        and (
            np.any(arrays["p_w3"] != 0.0)
            or np.any(arrays["p_b3"] != 0.0)
            or np.any(arrays["l_w2"] != 0.0)
        )
    )
    return scalars, arrays, has_nn


def _norm_dir(x0: float, y0: float, x1: float, y1: float) -> tuple[float, float]:
    dx = x1 - x0
    dy = y1 - y0
    d = math.hypot(dx, dy)
    if d < 1e-5:
        return 1.0, 0.0
    return dx / d, dy / d


class Agent:
    def __init__(
        self,
        context: Context,
        weights_override: dict[str, np.ndarray] | None = None,
        explore: bool = False,
    ):
        self.context = context
        self.map = context.map
        self.rng = np.random.default_rng(context.seed + context.player * 1009)
        self.topo = Topology(context.map)
        self.w, self.net, self.has_nn = load_model(weights_override)
        self.explore = explore
        self.num_p_norm = context.num_players / 16.0

        self.was_alive = False
        self.prev_jump = 0
        self.player_hook_ticks = 0
        self.stuck_anchor = (0.0, 0.0)
        self.stuck_timer = 0
        self.unstuck_ticks = 0
        self.unstuck_dir = 1
        self.ignore_victim_id = -1
        self.ignore_until_tick = -1

        self.drag_victim_id = -1
        self.drag_anchor = (0.0, 0.0)
        self.drag_stall_ticks = 0
        self.force_hammer_victim_id = -1
        self.force_hammer_until = -1

        # Optional hook used by GPU PPO rollout collector (`last_step_info`)
        self.last_step_info: tuple[np.ndarray, np.ndarray, int, float, np.ndarray] | None = None

    def act(self, state: State) -> Input:
        self.last_step_info = None
        players = state.players
        me = players[self.context.player]

        if not me.alive:
            self.was_alive = False
            self.prev_jump = 0
            self.player_hook_ticks = 0
            self.unstuck_ticks = 0
            return Input()

        just_spawned = not self.was_alive
        self.was_alive = True

        if me.frozen_ticks > 0:
            self.prev_jump = 0
            self.player_hook_ticks = 0
            return Input()

        if me.hook_state == HookState.ATTACHED and me.hooked_player >= 0:
            self.player_hook_ticks += 1
            hp = players[me.hooked_player] if me.hooked_player < len(players) else None
            if hp is not None and hp.alive:
                if self.drag_victim_id != hp.id:
                    self.drag_victim_id = hp.id
                    self.drag_anchor = (hp.x, hp.y)
                    self.drag_stall_ticks = 0
                elif math.hypot(hp.x - self.drag_anchor[0], hp.y - self.drag_anchor[1]) > 22.0:
                    self.drag_anchor = (hp.x, hp.y)
                    self.drag_stall_ticks = 0
                else:
                    self.drag_stall_ticks += 1
                    if self.drag_stall_ticks >= 20:
                        self.force_hammer_victim_id = hp.id
                        self.force_hammer_until = state.tick + 95
                        self.drag_stall_ticks = 0
        else:
            self.player_hook_ticks = 0
            self.drag_victim_id = -1
            self.drag_stall_ticks = 0

        unfrozen = []
        frozen = []
        frozen_positions: list[tuple[float, float]] = []
        unfreezing_soon = []
        max_enemy_score = -9999

        for idx in self.context.enemies:
            p = players[idx]
            if p.score > max_enemy_score:
                max_enemy_score = p.score
            if not p.alive:
                continue
            if p.frozen_ticks > 0:
                if p.frozen_ticks == 1 and p.id > me.id:
                    unfrozen.append(p)
                else:
                    frozen.append(p)
                    frozen_positions.append((p.x, p.y))
                    if p.frozen_ticks <= 22:
                        unfreezing_soon.append(p)
            else:
                unfrozen.append(p)

        nearby_threats = 0
        imminent_duelists: set[int] = set()
        for p in unfrozen:
            d = math.hypot(p.x - me.x, p.y - me.y)
            if d <= 840.0 and self.topo.fast_los(me.x, me.y, p.x, p.y):
                nearby_threats += 1
                if p.reload_ticks[Weapon.LASER] <= 12:
                    imminent_duelists.add(p.id)

        action = Input(
            direction=0,
            jump=0,
            hook=0,
            fire=0,
            weapon=Weapon.LASER,
            aim_x=me.aim_x or 1.0,
            aim_y=me.aim_y,
        )

        # 1. Check moving frozen players for guaranteed ballistic spike hits or vulture steals
        guaranteed_own_victims: set[int] = set()
        vulture_target = None
        vulture_ticks_left = 999

        for v in frozen:
            if -0.25 < v.vx < 0.25 and -0.55 < v.vy < 0.55 and v.grounded:
                continue
            sim_ticks = min(36, v.frozen_ticks)
            outcome, pts, hit_t, _, _ = simulate_frozen_ballistic(
                self.topo, v.x, v.y, v.vx, v.vy, sim_ticks
            )
            if outcome == 1:
                if v.last_touched_by == me.id:
                    guaranteed_own_victims.add(v.id)
                else:
                    d_v = math.hypot(v.x - me.x, v.y - me.y)
                    if d_v <= HOOK_REACH and hit_t < vulture_ticks_left:
                        vulture_target = (v, hit_t, d_v, pts)
                        vulture_ticks_left = hit_t

        if me.hooked_player in guaranteed_own_victims:
            action.hook = 0

        # 2. Tactical Mode & Target Selection (Physics Prior + Residual PPO Policy MLP)
        did_vulture = False
        if vulture_target is not None:
            v, hit_t, d_v, _ = vulture_target
            did_vulture = self._try_vulture_steal(me, v, hit_t, d_v, action)

        sac_victim = None
        if not did_vulture:
            sac_victim = self._select_and_execute_tactical_action(
                state,
                me,
                unfrozen,
                frozen,
                guaranteed_own_victims,
                imminent_duelists,
                nearby_threats,
                max_enemy_score,
                action,
            )

        # 3. Close-range hammer on UNFROZEN enemy while our laser is reloading
        if (
            action.fire == 0
            and me.reload_ticks[Weapon.LASER] > 7
            and me.reload_ticks[Weapon.HAMMER] == 0
            and unfrozen
        ):
            self._try_unfrozen_hammer(me, unfrozen, action)

        # 4. Wake-up safety & pre-aim when an enemy is about to unfreeze (`frozen_ticks <= 22`)
        if unfreezing_soon:
            for uf in unfreezing_soon:
                d_uf = math.hypot(uf.x - me.x, uf.y - me.y)
                if d_uf <= LASER_REACH and self.topo.fast_los(me.x, me.y, uf.x, uf.y):
                    if uf.id < me.id and uf.frozen_ticks <= 18:
                        if d_uf <= HAMMER_REACH and me.reload_ticks[Weapon.HAMMER] == 0 and uf.frozen_ticks >= 6:
                            action.weapon = Weapon.HAMMER
                            action.aim_x, action.aim_y = uf.x - me.x, uf.y - me.y
                            action.fire = 1 if me.weapon == Weapon.HAMMER else 0
                            action.hook = 0
                            break
                        if me.grounded and uf.frozen_ticks <= 8:
                            action.jump = 1
                    if me.reload_ticks[Weapon.LASER] <= 3 and uf.frozen_ticks <= 5 and action.fire == 0:
                        action.weapon = Weapon.LASER
                        action.hook = 0
                        action.aim_x = uf.x - me.x
                        action.aim_y = uf.y - me.y
                    break

        # 5. Priority Hitscan Laser Sniper!
        launching_new_hook = me.hook_state == HookState.IDLE and action.hook == 1
        doing_hammer_swing = action.weapon == Weapon.HAMMER and action.fire == 1
        fired_laser_now = False
        if not doing_hammer_swing and not just_spawned:
            fired_laser_now = self._try_laser_snipe(
                me,
                unfrozen,
                frozen,
                frozen_positions,
                sac_victim,
                imminent_duelists,
                max_enemy_score,
                launching_new_hook,
                action,
            )

        # 6. Weapon-switch safety & spawn fire-latch reset
        if just_spawned:
            action.fire = 0
            fired_laser_now = False
        elif action.fire and action.weapon not in (Weapon.NONE, me.weapon):
            action.fire = 0
            fired_laser_now = False

        if (
            me.reload_ticks[Weapon.LASER] == 1
            and me.weapon != Weapon.LASER
            and not (action.weapon == Weapon.HAMMER and action.fire == 1)
        ):
            action.weapon = Weapon.LASER
            action.fire = 0

        if self.player_hook_ticks >= MAX_PLAYER_HOOK_TICKS:
            action.hook = 0

        # 7. Mandatory 20-tick ballistic self-safety shield
        self._enforce_self_safety(players, me, fired_laser_now, action)

        # 8. Crisp jump edge-triggering (`0 -> 1` required for air-jump in Teeworlds)
        if action.jump and not me.grounded and self.prev_jump:
            action.jump = 0
        self.prev_jump = int(bool(action.jump))

        return action

    # ------------------------------------------------------------------
    # Batched Residual Tactical Policy (`24 -> 64 -> 64 -> 1`)
    # ------------------------------------------------------------------

    def _eval_policy_mlp(self, feat_mat: np.ndarray) -> np.ndarray:
        h1 = np.tanh(feat_mat @ self.net["p_w1"] + self.net["p_b1"])
        h2 = np.tanh(h1 @ self.net["p_w2"] + self.net["p_b2"])
        out = (h2 @ self.net["p_w3"] + self.net["p_b3"]).ravel()
        return out * self.w["nn_scale"]

    def _eval_laser_mlp(self, feats: list[list[float]]) -> np.ndarray:
        x = np.asarray(feats, dtype=np.float32)
        h = np.tanh(x @ self.net["l_w1"] + self.net["l_b1"])
        return (h @ self.net["l_w2"] + self.net["l_b2"]).ravel() * (40.0 * self.w["nn_scale"])

    def _select_and_execute_tactical_action(
        self,
        state: State,
        me,
        unfrozen: list,
        frozen: list,
        guaranteed_own_victims: set[int],
        imminent_duelists: set[int],
        nearby_threats: int,
        max_enemy_score: int,
        action: Input,
    ):
        """Builds tactical macro-action candidates, scores with Physics Prior + Policy MLP, and executes."""
        # Fast path when neural residual is zero and not exploring: exact physics decision!
        use_nn_branch = self.has_nn or self.explore

        # Find best live enemy for Duel / Kite candidates
        best_live = None
        best_live_score = -1e9
        best_live_dist = 9999.0
        best_live_near_f = False
        for p in unfrozen:
            d = math.hypot(p.x - me.x, p.y - me.y)
            nf = any(math.hypot(p.x - fv.x, p.y - fv.y) < 320.0 for fv in frozen)
            sc = -d + (180.0 if nf else 0.0)
            if sc > best_live_score:
                best_live_score = sc
                best_live = p
                best_live_dist = d
                best_live_near_f = nf

        # Gather candidate frozen victims (up to 6 best by fast lower bound)
        victim_cands = self._gather_victim_candidates(
            state, me, frozen, guaranteed_own_victims, nearby_threats, not bool(unfrozen)
        )

        if not use_nn_branch:
            if victim_cands and (victim_cands[0][0] > self.w["min_victim_utility"] or not unfrozen):
                _, v, sp_info, _ = victim_cands[0]
                self._execute_sacrifice(state, me, v, sp_info, nearby_threats, action)
                return v
            if best_live is not None:
                self._execute_duel_or_kite(state, me, best_live, best_live_dist, imminent_duelists, False, action)
            elif frozen:
                nf = min(frozen, key=lambda p: math.hypot(p.x - me.x, p.y - me.y))
                self._smart_move(state, me, (nf.x, nf.y), False, action)
            return None

        # Build global 8-dim context vector
        score_diff_norm = math.tanh((me.score - max(0, max_enemy_score)) / 15.0)
        ticks_norm = min(state.ticks_left, 4500) / 4500.0
        my_rel_norm = me.reload_ticks[Weapon.LASER] / 40.0
        grounded_f = 1.0 if me.grounded else -1.0
        threats_f = min(nearby_threats, 6) / 3.0 - 1.0
        duel_f = 1.0 if imminent_duelists else -1.0
        froz_cnt_f = min(len(frozen), 6) / 3.0 - 1.0
        g_ctx = [
            self.num_p_norm,
            ticks_norm,
            score_diff_norm,
            my_rel_norm,
            grounded_f,
            threats_f,
            duel_f,
            froz_cnt_f,
        ]

        # Build candidate list: each entry is (kind_str, payload, prior_logit, feat_24)
        cand_specs = []
        min_u = self.w["min_victim_utility"]

        if best_live is not None:
            en_rel = best_live.reload_ticks[Weapon.LASER]
            my_rel = me.reload_ticks[Weapon.LASER]
            wants_kite_prior = (
                my_rel > 8
                and (my_rel - en_rel) >= self.w["kiting_reload_gap"]
                and 260.0 < best_live_dist < 860.0
            )
            has_los_live = best_live_dist <= 860.0 and self.topo.fast_los(me.x, me.y, best_live.x, best_live.y)
            hg_norm = max(-1.0, min(1.0, (best_live.y - me.y) / 320.0))
            rel_adv = (en_rel - my_rel) / 40.0
            d_tiles_live = min(30.0, best_live_dist / TILE) / 15.0 - 1.0

            # Baseline logit for roaming/dueling corresponds to `min_victim_utility` threshold!
            duel_prior = min_u + (0.0 if not wants_kite_prior else -1.4)
            kite_prior = min_u + (0.8 if wants_kite_prior else -1.6)

            cand_specs.append((
                "duel",
                (best_live, best_live_dist),
                duel_prior,
                g_ctx + [
                    1.0, 0.0, 0.0,
                    duel_prior / 10.0,
                    d_tiles_live,
                    0.0,
                    0.15 + (0.15 if best_live_near_f else 0.0),
                    1.0 if has_los_live else -1.0,
                    -1.0,
                    hg_norm,
                    en_rel / 40.0,
                    rel_adv,
                    0.0,
                    -1.0,
                    0.0,
                    0.0,
                ],
            ))
            cand_specs.append((
                "kite",
                (best_live, best_live_dist),
                kite_prior,
                g_ctx + [
                    0.0, 1.0, 0.0,
                    kite_prior / 10.0,
                    d_tiles_live,
                    0.0,
                    0.0,
                    1.0 if has_los_live else -1.0,
                    -1.0,
                    hg_norm,
                    en_rel / 40.0,
                    rel_adv,
                    0.0,
                    -1.0,
                    0.0,
                    0.0,
                ],
            ))

        for prior_u, v, sp_info, v_subfeats in victim_cands[: MAX_CANDIDATES - len(cand_specs)]:
            eff_prior = max(prior_u, min_u + 1.0) if not unfrozen else prior_u
            cand_specs.append((
                "sac",
                (v, sp_info),
                eff_prior,
                g_ctx + [0.0, 0.0, 1.0, eff_prior / 10.0] + v_subfeats,
            ))

        if not cand_specs:
            if frozen:
                nf = min(frozen, key=lambda p: math.hypot(p.x - me.x, p.y - me.y))
                self._smart_move(state, me, (nf.x, nf.y), False, action)
            return None

        feat_mat = np.asarray([c[3] for c in cand_specs], dtype=np.float32)
        priors_arr = np.asarray([c[2] for c in cand_specs], dtype=np.float32)
        deltas = self._eval_policy_mlp(feat_mat) if self.has_nn else np.zeros(len(cand_specs), dtype=np.float32)
        logits = priors_arr + deltas

        if self.explore:
            shifted = logits - float(logits.max())
            probs = np.exp(shifted)
            probs /= float(probs.sum())
            chosen_idx = int(self.rng.choice(len(cand_specs), p=probs))
            log_prob = float(math.log(max(1e-8, float(probs[chosen_idx]))))
            # Summary state vector for Value Critic (16-dim: 8 global + max/mean prior & top cand features)
            best_sac_u = max((c[2] for c in cand_specs if c[0] == "sac"), default=-10.0)
            critic_state = np.asarray(
                g_ctx + [
                    float(priors_arr.max()) / 10.0,
                    float(priors_arr.mean()) / 10.0,
                    best_sac_u / 10.0,
                    1.0 if me.hooked_player >= 0 else -1.0,
                    me.vx / 15.0,
                    me.vy / 15.0,
                    (me.y / max(1.0, self.topo.height * TILE)) * 2.0 - 1.0,
                    float(len(cand_specs)) / MAX_CANDIDATES,
                ],
                dtype=np.float32,
            )
            self.last_step_info = (feat_mat, priors_arr, chosen_idx, log_prob, critic_state)
        else:
            chosen_idx = int(np.argmax(logits))

        kind_str, payload, _, _ = cand_specs[chosen_idx]
        if kind_str == "sac":
            v, sp_info = payload
            self._execute_sacrifice(state, me, v, sp_info, nearby_threats, action)
            return v
        if kind_str == "kite":
            target_p, d_t = payload
            self._execute_duel_or_kite(state, me, target_p, d_t, imminent_duelists, True, action)
            return None
        target_p, d_t = payload
        self._execute_duel_or_kite(state, me, target_p, d_t, imminent_duelists, False, action)
        return None

    def _gather_victim_candidates(
        self,
        state: State,
        me,
        frozen: list,
        guaranteed_own_victims: set[int],
        nearby_threats: int,
        all_enemies_frozen: bool,
    ) -> list[tuple[float, object, tuple, list[float]]]:
        if not frozen or len(self.topo.spike_xy) == 0:
            return []

        me_pos = (me.x, me.y)
        bonus_scale = self.w["bonus_scale"]
        threat_mult = 1.0 + self.w["threat_drag_penalty"] * min(4, nearby_threats)
        c_me = self.w["victim_me_dist_cost"]
        c_sp = self.w["victim_spike_dist_cost"] * threat_mult
        min_u = -999.0 if all_enemies_frozen else (self.w["min_victim_utility"] - (4.5 if (self.has_nn or self.explore) else 0.0))

        results = []
        best_so_far = min_u

        for v in frozen:
            if v.id in guaranteed_own_victims:
                continue
            if v.id == self.ignore_victim_id and state.tick < self.ignore_until_tick:
                continue

            euclid_mv = math.hypot(v.x - me.x, v.y - me.y)
            if nearby_threats >= 2 and euclid_mv > 660.0 and me.hooked_player != v.id:
                continue

            sx, sy, s_pts, s_idx, d_v_s = self.topo.choose_spike_for_victim(v.x, v.y, bonus_scale)
            if s_idx < 0:
                continue

            can_hook_now = euclid_mv <= HOOK_REACH and self.topo.fast_los(me.x, me.y, v.x, v.y)
            lb_me_v = (euclid_mv / TILE) * (0.5 if can_hook_now else 0.9)
            extra = (
                (self.w["steal_bonus"] if (v.last_touched_by != me.id and d_v_s < 6.0) else 0.0)
                + (self.w["own_touch_bonus"] if v.last_touched_by == me.id else 0.0)
                + (3.0 if me.hooked_player == v.id else 0.0)
            )
            if not all_enemies_frozen and len(results) >= 2:
                if s_pts + extra - c_me * lb_me_v - c_sp * d_v_s <= best_so_far - 4.5:
                    continue

            d_me_v = lb_me_v if can_hook_now else self.map.distance((v.x, v.y), me_pos)
            if d_me_v > 55.0:
                continue

            est_ticks = (2.0 if can_hook_now else d_me_v * 3.0) + d_v_s * 3.5 + 12.0
            if not all_enemies_frozen and est_ticks >= v.frozen_ticks - 8:
                continue

            prior_util = s_pts + extra - c_me * d_me_v - c_sp * d_v_s
            if prior_util > best_so_far:
                best_so_far = prior_util

            euclid_vs = math.hypot(sx - v.x, sy - v.y)
            direct_los = euclid_vs < 8.0 * TILE and self.topo.fast_los(v.x, v.y, sx, sy)
            px_d, py_d = _norm_dir(v.x, v.y, sx, sy)
            ax_d, ay_d = _norm_dir(me.x, me.y, v.x, v.y)
            dot_b = ax_d * px_d + ay_d * py_d
            sk = self.topo.spike_kind_list[s_idx]
            touch_code = 1.0 if v.last_touched_by == me.id else (-1.0 if v.last_touched_by >= 0 else 0.0)

            subfeats = [
                min(d_me_v, 30.0) / 15.0 - 1.0,
                min(d_v_s, 30.0) / 15.0 - 1.0,
                s_pts / 10.0,
                1.0 if can_hook_now else -1.0,
                1.0 if direct_los else -1.0,
                dot_b,
                min(v.frozen_ticks, 500) / 500.0,
                min(1.5, est_ticks / max(1.0, float(v.frozen_ticks))) - 0.5,
                touch_code,
                1.0 if me.hooked_player == v.id else -1.0,
                1.0 if sk == 0 else 0.0,
                1.0 if sk == 1 else 0.0,
            ]
            results.append((prior_util, v, (sx, sy, s_pts, s_idx, d_v_s), subfeats))

        results.sort(key=lambda item: item[0], reverse=True)
        return results

    # ------------------------------------------------------------------
    # Laser Combat (3-ray shoulder clipping + frozen occlusion avoidance)
    # ------------------------------------------------------------------

    def _find_laser_aim(
        self,
        mx: float,
        my: float,
        tx: float,
        ty: float,
        frozen_positions: list[tuple[float, float]],
    ) -> tuple[float, float] | None:
        dx = tx - mx
        dy = ty - my
        dist = math.hypot(dx, dy)
        if dist > LASER_REACH + 22.0 or dist < 1e-3:
            return None

        if (
            dist <= LASER_REACH
            and self.topo.fast_los(mx, my, tx, ty, 10.0)
            and not ray_blocked_by_frozen(mx, my, tx, ty, frozen_positions)
        ):
            return dx, dy

        px = -dy / dist
        py = dx / dist
        for offset in (20.0, -20.0, 12.0, -12.0):
            sx = tx + px * offset
            sy = ty + py * offset
            s_dist = math.hypot(sx - mx, sy - my)
            if s_dist <= LASER_REACH and self.topo.fast_los(mx, my, sx, sy, 10.0):
                if not ray_blocked_by_frozen(mx, my, sx, sy, frozen_positions):
                    return sx - mx, sy - my
        return None

    def _try_laser_snipe(
        self,
        me,
        unfrozen: list,
        frozen: list,
        frozen_positions: list[tuple[float, float]],
        sac_victim,
        imminent_duelists: set[int],
        max_enemy_score: int,
        launching_new_hook: bool,
        action: Input,
    ) -> bool:
        if not unfrozen:
            return False
        laser_reload = me.reload_ticks[Weapon.LASER]
        if laser_reload > 1:
            return False

        owned_victims = [
            v for v in frozen if v.last_touched_by == me.id or (sac_victim and v.id == sac_victim.id)
        ]

        candidates = []
        nn_feats = []

        for p in unfrozen:
            aim = self._find_laser_aim(me.x, me.y, p.x, p.y, frozen_positions)
            if aim is None:
                continue

            d = math.hypot(p.x - me.x, p.y - me.y)
            score = 200.0 - 0.16 * d

            auto_kill = 0.0
            auto_pts = 0.0
            if not p.grounded or abs(p.vx) > 2.0 or abs(p.vy) > 1.0:
                outcome, pts, _, _, _ = simulate_frozen_ballistic(
                    self.topo, p.x, p.y, p.vx, p.vy, 32
                )
                if outcome == 1:
                    auto_kill = 1.0
                    auto_pts = float(pts)
                    score += 1200.0 + 120.0 * pts

            in_duel = 1.0 if p.id in imminent_duelists else 0.0
            if in_duel:
                score += 340.0

            near_owned = 0.0
            for ov in owned_victims:
                if math.hypot(p.x - ov.x, p.y - ov.y) < 390.0:
                    near_owned = 1.0
                    score += 280.0
                    break

            hdist = 12
            r_p, c_p = int(p.y // 32.0), int(p.x // 32.0)
            if 0 <= r_p < self.topo.height and 0 <= c_p < self.topo.width:
                hdist = min(12, int(self.topo.hazard_dist_2d[r_p, c_p]))
                if hdist < 10:
                    score += (10 - hdist) * 14.0

            is_leader = 1.0 if (p.score >= max_enemy_score and max_enemy_score > 0) else 0.0
            if is_leader:
                score += self.w["leader_snipe_bonus"]

            candidates.append((score, aim))
            if self.has_nn:
                nn_feats.append([
                    d / LASER_REACH,
                    auto_kill,
                    auto_pts / 10.0,
                    in_duel,
                    p.reload_ticks[Weapon.LASER] / 40.0,
                    near_owned,
                    hdist / 12.0,
                    is_leader,
                    max(-1.0, min(1.0, (p.score - me.score) / 15.0)),
                    1.0 if p.grounded else -1.0,
                    min(1.5, math.hypot(p.vx, p.vy) / 15.0),
                    self.num_p_norm,
                ])

        if not candidates:
            return False

        if self.has_nn and np.any(self.net["l_w2"] != 0.0):
            deltas = self._eval_laser_mlp(nn_feats)
            best_idx = max(range(len(candidates)), key=lambda i: candidates[i][0] + float(deltas[i]))
        else:
            best_idx = max(range(len(candidates)), key=lambda i: candidates[i][0])

        best_aim = candidates[best_idx][1]
        action.weapon = Weapon.LASER
        if laser_reload == 0 and me.weapon == Weapon.LASER:
            action.aim_x, action.aim_y = best_aim
            action.fire = 1
            if launching_new_hook:
                action.hook = 0
            return True
        return False

    # ------------------------------------------------------------------
    # 5-Angle Steered Hammer Search, Kill-Stealing & Sacrifice Execution
    # ------------------------------------------------------------------

    def _find_best_hammer_aim(
        self,
        mx: float,
        my: float,
        victim,
        push_x: float,
        push_y: float,
    ) -> tuple[int, tuple[float, float], float]:
        base_dx = victim.x - mx
        base_dy = victim.y - my
        bl = math.hypot(base_dx, base_dy)
        if bl < 1e-4:
            ux, uy = push_x, push_y
        else:
            ux, uy = base_dx / bl, base_dy / bl

        best_kill_score = -1e9
        best_kill_aim = None
        best_adv = -1e9
        best_adv_aim = None
        sim_ticks = min(40, max(1, victim.frozen_ticks))

        for ca, sa in _HAMMER_ANGLES:
            ax = ux * ca - uy * sa
            ay = ux * sa + uy * ca
            hx = mx + ax * 21.0
            hy = my + ay * 21.0
            if math.hypot(victim.x - hx, victim.y - hy) > 41.2:
                continue

            hvx, hvy = predict_hammer_vel(mx, my, ax, ay, victim.x, victim.y, victim.vx, victim.vy)
            out, pts, hit_t, end_x, end_y = simulate_frozen_ballistic(
                self.topo, victim.x, victim.y, hvx, hvy, sim_ticks
            )
            if out == 1:
                k_score = pts * 100.0 - hit_t
                if k_score > best_kill_score:
                    best_kill_score = k_score
                    best_kill_aim = (ax * 100.0, ay * 100.0)
            elif out == 0:
                adv = (end_x - victim.x) * push_x + (end_y - victim.y) * push_y
                if adv > best_adv:
                    best_adv = adv
                    best_adv_aim = (ax * 100.0, ay * 100.0)

        if best_kill_aim is not None:
            return 2, best_kill_aim, 999.0
        if best_adv_aim is not None:
            return 1, best_adv_aim, best_adv
        return 0, (base_dx, base_dy), -999.0

    def _try_vulture_steal(self, me, victim, hit_t: int, dist: float, action: Input) -> bool:
        if dist <= HAMMER_REACH and me.reload_ticks[Weapon.HAMMER] == 0:
            mode, aim, _ = self._find_best_hammer_aim(me.x, me.y, victim, 1.0, 0.0)
            if mode == 2:
                action.weapon = Weapon.HAMMER
                action.aim_x, action.aim_y = aim
                action.fire = 1 if me.weapon == Weapon.HAMMER else 0
                return True

        travel_ticks = max(0.0, (dist - 24.0) / HOOK_FIRE_SPEED)
        if travel_ticks + 1.0 < hit_t and me.hook_state in (HookState.IDLE, HookState.FLYING):
            lead_x = victim.x + victim.vx * travel_ticks
            lead_y = victim.y + victim.vy * travel_ticks + 0.25 * travel_ticks * travel_ticks
            if math.hypot(lead_x - me.x, lead_y - me.y) <= HOOK_REACH and self.topo.fast_los(
                me.x, me.y, lead_x, lead_y
            ):
                action.aim_x = lead_x - me.x
                action.aim_y = lead_y - me.y
                action.hook = 1
                action.fire = 0
                return True
        return False

    def _try_unfrozen_hammer(self, me, unfrozen: list, action: Input) -> None:
        for p in unfrozen:
            d = math.hypot(p.x - me.x, p.y - me.y)
            if d <= HAMMER_REACH:
                action.weapon = Weapon.HAMMER
                action.aim_x = p.x - me.x
                action.aim_y = p.y - me.y
                action.fire = 1 if me.weapon == Weapon.HAMMER else 0
                return

    def _can_pull_across_spike(self, vx: float, sx: float, sy: float) -> tuple[bool, tuple[float, float]]:
        side = 1.0 if sx >= vx else -1.0
        W, H = self.topo.width, self.topo.height
        for fx, fy in ((sx + side * 64.0, sy - 56.0), (sx, sy - 68.0)):
            c = int(fx // TILE)
            r = int(fy // TILE)
            if 0 <= r < H and 0 <= c < W:
                idx = r * W + c
                if (
                    not self.topo.wall_flat[idx]
                    and not self.topo.spike_flat[idx]
                    and not self.topo.trap_flat[idx]
                    and not self.topo.drop_to_death_flat[idx]
                ):
                    return True, (fx, fy)
        return False, (sx, sy)

    def _execute_sacrifice(
        self,
        state: State,
        me,
        victim,
        spike_info: tuple[float, float, float, int, float],
        nearby_threats: int,
        action: Input,
    ) -> None:
        sx, sy, _, s_idx, d_v_s = spike_info
        vx, vy = victim.x, victim.y
        mx, my = me.x, me.y
        apart = math.hypot(vx - mx, vy - my)
        euclid_vs = math.hypot(sx - vx, sy - vy)
        spike_kind = self.topo.spike_kind_list[s_idx] if s_idx >= 0 else 0

        direct_spike_los = euclid_vs < 8.0 * TILE and self.topo.fast_los(vx, vy, sx, sy)
        if direct_spike_los:
            push_x, push_y = _norm_dir(vx, vy, sx, sy)
        else:
            wp_x, wp_y = self.map.waypoint((vx, vy), (sx, sy), 4)
            push_x, push_y = _norm_dir(vx, vy, wp_x, wp_y)

        aim_vx, aim_vy = _norm_dir(mx, my, vx, vy)
        dot_behind = aim_vx * push_x + aim_vy * push_y
        behind = dot_behind > 0.24
        holds_victim = me.hooked_player == victim.id

        if apart <= HAMMER_REACH:
            h_mode, h_aim, h_adv = self._find_best_hammer_aim(mx, my, victim, push_x, push_y)
            if h_mode == 2 or (h_mode == 1 and behind and h_adv > 30.0):
                action.weapon = Weapon.HAMMER
                action.aim_x, action.aim_y = h_aim
                action.fire = 1 if me.weapon == Weapon.HAMMER else 0
                action.hook = 0
                action.direction = (push_x > 0.15) - (push_x < -0.15)
                return

        if behind and apart < 112.0 and (nearby_threats == 0 or me.reload_ticks[Weapon.LASER] > 4):
            action.weapon = Weapon.HAMMER

        can_sling, sling_goal = self._can_pull_across_spike(vx, sx, sy)
        force_hammer = (
            victim.id == self.force_hammer_victim_id and state.tick < self.force_hammer_until
        )

        if holds_victim:
            rel_out, _, _, _, _ = simulate_frozen_ballistic(
                self.topo, vx, vy, victim.vx, victim.vy, min(35, max(1, victim.frozen_ticks))
            )
            if rel_out != -1 and (
                force_hammer
                or (behind and d_v_s < 5.5)
                or (not can_sling and d_v_s < 3.8 and apart < 120.0)
            ):
                action.hook = 0
                action.weapon = Weapon.HAMMER
                target_spot = (vx - push_x * 42.0, vy - push_y * 28.0)
                self._smart_move(state, me, target_spot, False, action, allow_grapple=False)
                if not behind and (me.grounded or not me.air_jump_used):
                    action.jump = 1
                    action.direction = -1 if push_x > 0 else 1
                return

            if d_v_s <= self.w["slingshot_dist_tiles"] and direct_spike_los and can_sling:
                if spike_kind == 2 or sy < vy - 28.0:
                    self._smart_move(state, me, (sx, sy - 48.0), False, action, allow_grapple=False)
                    if me.grounded or (me.vy > -1.0 and not me.air_jump_used):
                        action.jump = 1
                else:
                    self._smart_move(state, me, sling_goal, False, action, allow_grapple=False)
                    if math.hypot(mx - sx, my - sy) < 150.0 and (
                        me.grounded or (me.vy > 1.0 and not me.air_jump_used)
                    ):
                        action.jump = 1
            else:
                self._smart_move(state, me, (sx, sy), False, action, allow_grapple=False)

            action.hook = 1
            return

        travel_t = max(0.0, (apart - 24.0) / HOOK_FIRE_SPEED)
        lead_vx = vx + victim.vx * travel_t
        lead_vy = vy + victim.vy * travel_t + (0.25 * travel_t * travel_t if abs(victim.vy) > 0.5 else 0.0)
        can_hook_victim = (
            apart <= HOOK_REACH
            and math.hypot(lead_vx - mx, lead_vy - my) <= HOOK_REACH
            and self.topo.fast_los(mx, my, lead_vx, lead_vy)
        )

        need_claim = victim.last_touched_by != me.id and (d_v_s < 5.0 or victim.frozen_ticks < 90)
        closed_wall_near = force_hammer or ((not can_sling) and d_v_s < 3.8 and apart < 130.0)

        if can_hook_victim and (need_claim or (not behind and not closed_wall_near)):
            if d_v_s <= self.w["slingshot_dist_tiles"] and direct_spike_los and can_sling:
                self._smart_move(state, me, sling_goal, False, action, allow_grapple=False)
            else:
                self._smart_move(state, me, (sx, sy), False, action, allow_grapple=False)

            if me.hook_state in (HookState.IDLE, HookState.FLYING):
                action.aim_x = lead_vx - mx
                action.aim_y = lead_vy - my
                action.hook = 1
            else:
                action.hook = 0
            return

        if spike_kind == 2 and direct_spike_los and sy < vy - 20.0 and abs(sx - vx) < 84.0:
            hammer_spot = (vx, vy + 36.0)
        else:
            hammer_spot = (vx - push_x * 40.0, vy - push_y * 36.0)

        if self.topo.is_wall_px(*hammer_spot) or self.topo.is_trap_px(*hammer_spot):
            hammer_spot = (vx, vy - 20.0)

        self._smart_move(state, me, hammer_spot, True, action, allow_grapple=(apart > 190.0))
        if not behind and apart < 110.0 and me.grounded:
            action.jump = 1
            action.direction = -1 if push_x > 0 else 1

    # ------------------------------------------------------------------
    # Tactical Duel Positioning, Kiting & Fast Grapple Navigation
    # ------------------------------------------------------------------

    def _execute_duel_or_kite(
        self,
        state: State,
        me,
        best_target,
        d_t: float,
        imminent_duelists: set[int],
        force_kite: bool,
        action: Input,
    ) -> None:
        my_rel = me.reload_ticks[Weapon.LASER]
        en_rel = best_target.reload_ticks[Weapon.LASER]
        auto_kite = (
            my_rel > 8
            and (my_rel - en_rel) >= self.w["kiting_reload_gap"]
            and 260.0 < d_t < 860.0
        )

        if force_kite or (auto_kite and not self.has_nn and not self.explore):
            away_x = me.x - (best_target.x - me.x) * 0.55
            away_y = me.y - 48.0
            away_x = max(64.0, min(self.topo.width * TILE - 64.0, away_x))
            if not self.topo.is_trap_px(away_x, me.y):
                self._smart_move(state, me, (away_x, away_y), False, action, allow_grapple=False)
                if best_target.id in imminent_duelists and me.grounded:
                    action.jump = 1
                return

        goal = (best_target.x, best_target.y)
        allow_grapple = d_t > 420.0 and not imminent_duelists
        self._smart_move(state, me, goal, True, action, allow_grapple=allow_grapple)

    def _smart_move(
        self,
        state: State,
        me,
        goal: tuple[float, float],
        reset_stuck_ok: bool,
        action: Input,
        allow_grapple: bool = True,
    ) -> None:
        here = (me.x, me.y)
        dist_goal = math.hypot(goal[0] - me.x, goal[1] - me.y)

        if dist_goal > 64.0:
            if math.hypot(me.x - self.stuck_anchor[0], me.y - self.stuck_anchor[1]) > 44.0:
                self.stuck_anchor = here
                self.stuck_timer = 0
            else:
                self.stuck_timer += 1
                if self.stuck_timer > 36:
                    self.unstuck_ticks = 18
                    self.unstuck_dir = 1 if int(self.rng.integers(0, 2)) == 1 else -1
                    self.stuck_timer = 0
                    if reset_stuck_ok:
                        self.ignore_until_tick = state.tick + 75
        else:
            self.stuck_timer = 0

        if self.unstuck_ticks > 0:
            self.unstuck_ticks -= 1
            action.direction = self.unstuck_dir
            if me.grounded or (me.vy > 0.0 and not me.air_jump_used):
                action.jump = 1
            anchor = self.topo.find_hook_anchor(
                me.x, me.y, me.x + self.unstuck_dir * 180.0, me.y - 200.0, emergency=True
            )
            if anchor and me.hook_state == HookState.IDLE:
                action.aim_x, action.aim_y = anchor
                action.hook = 1
            return

        near = self.map.waypoint(here, goal, 2)
        far = self.map.waypoint(here, goal, 6)

        if self.topo.is_trap_px(*near):
            action.direction = -1 if near[0] > me.x else 1
            if me.vy > 0 and not me.grounded and not me.air_jump_used:
                action.jump = 1
            return

        dx = near[0] - me.x
        dy = near[1] - me.y
        margin = 1.5 if (me.grounded and dy > 4.0) else 6.0
        direction = (dx > margin) - (dx < -margin)

        if dy < -18.0 and (
            self.topo.is_wall_px(me.x, me.y - 28.0) or self.topo.is_wall_px(me.x, me.y - 52.0)
        ):
            open_left = not self.topo.is_wall_px(me.x - 40.0, me.y - 36.0) and not self.topo.is_wall_px(
                me.x - 32.0, me.y
            )
            open_right = not self.topo.is_wall_px(me.x + 40.0, me.y - 36.0) and not self.topo.is_wall_px(
                me.x + 32.0, me.y
            )
            if open_left and not open_right:
                direction = -1
            elif open_right and not open_left:
                direction = 1
            elif direction == 0:
                direction = 1 if far[0] >= me.x else -1

        action.direction = direction
        climbing = far[1] < me.y - 36.0 or dy < -18.0
        wall_ahead = direction != 0 and self.topo.is_wall_px(me.x + direction * 24.0, me.y)
        wants_jump = dy < -18.0 or (me.grounded and (climbing or wall_ahead))

        if wants_jump:
            if me.grounded:
                action.jump = 1
            elif me.vy > -1.5 and not me.air_jump_used and dy < -22.0:
                action.jump = 1

        if not allow_grapple:
            return

        sprinting = abs(far[0] - me.x) > 150.0 and abs(far[1] - me.y) < 96.0
        use_hook_move = climbing or sprinting

        if me.hook_state in (HookState.FLYING, HookState.ATTACHED) and me.hooked_player < 0:
            hook_dist = math.hypot(me.hook_x - me.x, me.hook_y - me.y)
            passed_climb = climbing and (me.hook_y - me.y > -16.0 or hook_dist < 56.0)
            passed_sprint = (not climbing) and (
                (far[0] - me.x) * (me.hook_x - me.x) < 0.0 or hook_dist < 64.0
            )
            stalled = math.hypot(me.vx, me.vy) < 2.5 and me.hook_state == HookState.ATTACHED
            keep = me.hook_state == HookState.FLYING or (
                use_hook_move and not passed_climb and not passed_sprint and not stalled
            )
            action.hook = 1 if keep else 0
        elif me.hook_state == HookState.IDLE and use_hook_move:
            aim_target_y = far[1] - 72.0 if sprinting else far[1]
            anchor = self.topo.find_hook_anchor(me.x, me.y, far[0], aim_target_y, emergency=False)
            if anchor is not None:
                action.aim_x, action.aim_y = anchor
                action.hook = 1

    # ------------------------------------------------------------------
    # Mandatory 20-Tick Ballistic Self-Safety Shield
    # ------------------------------------------------------------------

    def _enforce_self_safety(self, players: list, me, fired_laser_now: bool, action: Input) -> None:
        if abs(me.vx) <= 10.5 and abs(me.vy) <= 3.5 and self.topo.is_fast_safe_px(me.x, me.y):
            return

        can_jump_this_tick = bool(me.grounded or (not me.air_jump_used and not self.prev_jump))
        hook_mode = 0
        hx, hy = me.hook_x, me.hook_y
        if me.hook_state == HookState.ATTACHED and bool(action.hook):
            if me.hooked_player < 0:
                hook_mode = 1
            elif me.hooked_player < len(players) and players[me.hooked_player].alive:
                hook_mode = 2
                hp = players[me.hooked_player]
                hx, hy = hp.x, hp.y

        in_danger, hit_tick, _, _ = simulate_self_hazard(
            self.topo,
            me.x,
            me.y,
            me.vx,
            me.vy,
            action.direction,
            bool(action.jump) and can_jump_this_tick,
            bool(me.air_jump_used),
            hook_mode,
            hx,
            hy,
            ticks=20,
        )
        if not in_danger:
            return

        # If a wall grapple hook (`hook_mode == 1`) is pulling us into ceiling/wall spikes, test releasing it immediately!
        if hook_mode == 1:
            rel_haz, _, _, _ = simulate_self_hazard(
                self.topo,
                me.x,
                me.y,
                me.vx,
                me.vy,
                action.direction,
                False,
                bool(me.air_jump_used),
                0,
                hx,
                hy,
                ticks=20,
            )
            if not rel_haz:
                action.hook = 0
                return
            # If rising toward ceiling spikes (`me.vy < -2`), definitely release upward grapple!
            if me.vy < -2.0:
                action.hook = 0
                hook_mode = 0

        if hook_mode == 2 and hit_tick <= 11:
            no_hk_haz, _, _, _ = simulate_self_hazard(
                self.topo,
                me.x,
                me.y,
                me.vx,
                me.vy,
                action.direction,
                bool(action.jump) and can_jump_this_tick,
                bool(me.air_jump_used),
                0,
                hx,
                hy,
                ticks=20,
            )
            if not no_hk_haz:
                action.hook = 0
                return
            hook_mode = 0

        r0 = max(0, min(self.topo.height - 1, int(me.y // TILE)))
        c0 = max(0, min(self.topo.width - 1, int(me.x // TILE)))
        preferred_side = 0
        W = self.topo.width
        dth = self.topo.drop_to_hazard_flat
        wf = self.topo.wall_flat
        sf = self.topo.spike_flat
        df = self.topo.death_flat

        blocked_side = {-1: False, 1: False}
        for dc in range(1, 16):
            for side in (-1, 1):
                if blocked_side[side]:
                    continue
                cc = c0 + side * dc
                if not (0 <= cc < W):
                    blocked_side[side] = True
                    continue
                idx_c = r0 * W + cc
                if sf[idx_c] or df[idx_c] or wf[idx_c]:
                    blocked_side[side] = True
                    continue
                if not dth[idx_c]:
                    preferred_side = side
                    break
            if preferred_side != 0:
                break
        if preferred_side == 0:
            preferred_side = -1 if (not blocked_side[-1] and (blocked_side[1] or me.x > W * TILE * 0.5)) else 1

        ceiling_spike_above = False
        for dr in range(1, 4):
            rr = r0 - dr
            if rr >= 0:
                for dc in (-1, 0, 1):
                    cc = c0 + dc
                    if 0 <= cc < W and sf[rr * W + cc]:
                        ceiling_spike_above = True
                        break

        dir_order = (preferred_side, 0, -preferred_side) if not me.grounded else (0, preferred_side, -preferred_side)
        if ceiling_spike_above:
            jump_order = (False, True)
        elif me.vy > -1.0 or hit_tick <= 10:
            jump_order = (True, False) if not me.grounded else (False, True)
        else:
            jump_order = (False, True)

        best_survival_ticks = hit_tick
        best_choice = None

        for j_try in jump_order:
            if j_try and not can_jump_this_tick:
                continue
            for d_try in dir_order:
                haz, t_hit, _, _ = simulate_self_hazard(
                    self.topo,
                    me.x,
                    me.y,
                    me.vx,
                    me.vy,
                    d_try,
                    j_try,
                    bool(me.air_jump_used),
                    hook_mode,
                    hx,
                    hy,
                    ticks=22,
                )
                if not haz:
                    action.direction = d_try
                    action.jump = 1 if j_try else 0
                    return
                if t_hit > best_survival_ticks or best_choice is None:
                    best_survival_ticks = t_hit
                    best_choice = (d_try, j_try)

        if best_choice is not None:
            action.direction = best_choice[0]
            action.jump = 1 if best_choice[1] else 0
        else:
            action.direction = preferred_side
            if not ceiling_spike_above:
                if not me.grounded and not me.air_jump_used:
                    action.jump = 0 if self.prev_jump else 1
                elif me.grounded:
                    action.jump = 1
            else:
                action.jump = 0

        if fired_laser_now and best_survival_ticks > 6:
            return

        if hook_mode == 1 and me.hook_y < me.y:
            action.hook = 1
            return

        if me.hook_state != HookState.RETRACTED:
            anchor = self.topo.find_hook_anchor(
                me.x,
                me.y,
                me.x + preferred_side * 140.0,
                me.y - 240.0,
                emergency=True,
            )
            if anchor is not None:
                if me.hook_state == HookState.ATTACHED and me.hooked_player >= 0:
                    action.hook = 0
                else:
                    action.aim_x, action.aim_y = anchor
                    action.hook = 1
                    if me.hook_state == HookState.IDLE:
                        action.fire = 0
            elif me.hook_state == HookState.ATTACHED and me.hooked_player >= 0 and me.vy > 3.5:
                action.hook = 0
