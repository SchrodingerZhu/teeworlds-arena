"""GPU-accelerated Self-Play + League PPO Actor-Critic trainer for gemini-neon.

Trains a 100% map-invariant, seat-invariant factored Actor-Critic policy (`48 -> 192 -> 192 -> 17`)
on CUDA GPU (e.g. NVIDIA GB10 on spark) while 16-18 parallel CPU worker processes run fast
in-process `arena.solofng.match.Match` rollouts across 2, 4, 8, and 16 players.

Only the compact pure-NumPy Actor weights (~200 KB) and observation normalizer are exported to
`weights.npz`, keeping live inference < 0.35 ms/tick across 16-player matches with zero PyTorch
runtime dependency in the arena.

Example usage on spark (<= 20 minutes on GPU):
  python agents/solofng/gemini-neon/train.py \\
      --iters 140 --workers 18 --matches-per-iter 36 --seconds 90 --max-minutes 17
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import importlib.util
import math
from pathlib import Path
import sys
import time

import numpy as np

AGENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = AGENT_DIR.parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

from arena.solofng import Context, Map
from arena.types import TICKS_PER_SECOND
from arena.solofng.match import Match
from policy import (
    DEFAULT_ACTIONS,
    DEFAULT_PARAMS,
    HEAD_DIMS,
    HIDDEN1,
    HIDDEN2,
    OBS_DIM,
    PARAM_KEYS,
    TOTAL_LOGITS,
    TacticalPolicy,
)


# --- Worker-side lazy module cache ---
_WORKER_CACHE: dict[str, object] = {}


def _get_worker_classes(map_name: str):
    if "map" not in _WORKER_CACHE:
        _WORKER_CACHE["map"] = Map(map_name)
        from agent import Agent as GeminiAgent
        _WORKER_CACHE["gemini"] = GeminiAgent

        for name in ("scripted", "template"):
            folder = REPO_ROOT / "agents" / "solofng" / name
            spec = importlib.util.spec_from_file_location(f"opp_{name}", folder / "agent.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _WORKER_CACHE[name] = mod.Agent
    return _WORKER_CACHE


def _make_gemini(cls, ctx: Context, actor_weights: dict[str, np.ndarray] | None, sample_seed: int | None):
    ag = cls(ctx, weights_path=None)
    if actor_weights is not None:
        ag.policy.load_actor_dict(
            w1=actor_weights["w1"],
            b1=actor_weights["b1"],
            w2=actor_weights["w2"],
            b2=actor_weights["b2"],
            w_act=actor_weights["w_act"],
            b_act=actor_weights["b_act"],
            obs_mean=actor_weights.get("obs_mean"),
            obs_std=actor_weights.get("obs_std"),
        )
    if sample_seed is not None:
        ag.sample_rng = np.random.default_rng(sample_seed)
    return ag


def _rollout_match_worker(task: tuple) -> dict:
    """Runs one Match and collects decision trajectories for all 'learner' seats."""
    map_name, roster_kinds, learner_weights, hof_weights, seed, seconds, sample_seed_base = task
    cache = _get_worker_classes(map_name)
    arena_map = cache["map"]
    n = len(roster_kinds)
    ticks = seconds * TICKS_PER_SECOND

    agents = []
    learner_seats = []
    for i, kind in enumerate(roster_kinds):
        ctx = Context(player=i, num_players=n, map=arena_map, seed=seed)
        if kind == "learner":
            agents.append(_make_gemini(cache["gemini"], ctx, learner_weights, sample_seed_base + i * 31))
            learner_seats.append(i)
        elif kind == "hof" and hof_weights is not None:
            agents.append(_make_gemini(cache["gemini"], ctx, hof_weights, None))
        elif kind == "baseline" or kind == "hof":
            agents.append(_make_gemini(cache["gemini"], ctx, None, None))
        else:
            agents.append(cache[kind](ctx))

    intel = agents[learner_seats[0]].intel

    # Per-learner trajectory buffers
    traj_obs: dict[int, list[np.ndarray]] = {i: [] for i in learner_seats}
    traj_act: dict[int, list[tuple[int, int, int, int]]] = {i: [] for i in learner_seats}
    traj_hlogp: dict[int, list[tuple[float, float, float, float]]] = {i: [] for i in learner_seats}
    traj_mask: dict[int, list[list[float]]] = {i: [] for i in learner_seats}
    traj_rew: dict[int, list[float]] = {i: [] for i in learner_seats}

    prev_scores = [0] * n
    prev_frozen = [0] * n
    prev_touched = [-1] * n
    prev_vic_cost: dict[int, dict[int, float]] = {i: {} for i in learner_seats}

    with closing(Match(arena_map, n, seed, ticks)) as match:
        while match.state.ticks_left > 0:
            st = match.state
            for i in range(n):
                match.inputs[i] = agents[i].act(st)

            # Record new decision points and update active-head mask for learners
            for i in learner_seats:
                ag = agents[i]
                if ag.did_query_this_tick:
                    traj_obs[i].append(ag.last_decision_obs)
                    traj_act[i].append(ag.last_decision_actions)
                    traj_hlogp[i].append(ag.last_decision_head_logps)
                    traj_mask[i].append([float(m) for m in ag.stride_head_mask])
                    traj_rew[i].append(0.0)
                elif traj_mask[i]:
                    tm = traj_mask[i][-1]
                    sm = ag.stride_head_mask
                    if sm[1]:
                        tm[1] = 1.0
                    if sm[2]:
                        tm[2] = 1.0
                    if sm[3]:
                        tm[3] = 1.0

            match.step()
            st_next = match.state
            players = st_next.players

            # Compute exact dense reward deltas for each learner
            for i in learner_seats:
                if not traj_rew[i]:
                    continue
                pi = players[i]
                r = 0.0
                d_sc = pi.score - prev_scores[i]
                if d_sc != 0:
                    r += 0.35 * d_sc
                # Penalize getting frozen (incentivizes dodging, cover, high-ground!)
                if prev_frozen[i] == 0 and pi.frozen_ticks > 0:
                    r -= 0.22
                # Reward claiming steals & progressing frozen victims toward spikes!
                for j in range(n):
                    if j == i:
                        continue
                    pj = players[j]
                    if pj.alive and pj.frozen_ticks > 0:
                        if prev_frozen[j] > 0:
                            if prev_touched[j] >= 0 and prev_touched[j] != i and pj.last_touched_by == i:
                                r += 0.25  # Stole credit on enemy's frozen victim!
                            elif prev_touched[j] == i and pj.last_touched_by >= 0 and pj.last_touched_by != i:
                                r -= 0.20  # Our victim was stolen!
                        # Potential-based carry progress when actively near/holding our victim
                        if pj.last_touched_by == i and pi.alive and not pi.frozen_ticks:
                            if pi.hooked_player == j or (abs(pi.x - pj.x) < 140.0 and abs(pi.y - pj.y) < 140.0):
                                c_now = intel.frozen_cost_at(0, pj.x, pj.y)[0] / 10.0
                                if c_now < 6000.0:
                                    c_prev = prev_vic_cost[i].get(j)
                                    if c_prev is not None:
                                        dc = c_prev - c_now
                                        if -5.0 <= dc <= 5.0:
                                            r += 0.012 * dc
                                    prev_vic_cost[i][j] = c_now
                        else:
                            prev_vic_cost[i].pop(j, None)
                    else:
                        prev_vic_cost[i].pop(j, None)

                traj_rew[i][-1] += r

            for j in range(n):
                pj = players[j]
                prev_scores[j] = pj.score
                prev_frozen[j] = pj.frozen_ticks
                prev_touched[j] = pj.last_touched_by

        final_players = [(p.score, p.kills, p.deaths) for p in match.state.players]

    scores = [sc for sc, _, _ in final_players]
    mean_score = sum(scores) / n

    out_trajs = []
    places = []
    sc_list = []
    k_list = []
    d_list = []
    for i in learner_seats:
        sc, kills, deaths = final_players[i]
        place = 1 + sum(other_sc > sc for other_sc in scores)
        norm_place = (place - 1.0) / max(1.0, n - 1.0)
        rank_score = 1.0 - 2.0 * norm_place  # +1.0 for 1st, -1.0 for last
        places.append(place)
        sc_list.append(sc)
        k_list.append(kills)
        d_list.append(deaths)

        if traj_obs[i]:
            traj_rew[i][-1] += 4.0 * rank_score + 0.08 * (sc - mean_score)
            hlogp_arr = np.asarray(traj_hlogp[i], dtype=np.float32)
            mask_arr = np.asarray(traj_mask[i], dtype=np.float32)
            old_logp_arr = (hlogp_arr * mask_arr).sum(axis=1)
            out_trajs.append((
                np.asarray(traj_obs[i], dtype=np.float32),
                np.asarray(traj_act[i], dtype=np.int64),
                old_logp_arr.astype(np.float32),
                mask_arr,
                np.asarray(traj_rew[i], dtype=np.float32),
            ))

    return {
        "n": n,
        "trajs": out_trajs,
        "place": sum(places) / len(places),
        "score": sum(sc_list) / len(sc_list),
        "kills": sum(k_list) / len(k_list),
        "deaths": sum(d_list) / len(d_list),
    }


def _eval_validation_worker(task: tuple) -> tuple[str, float, float, float, float, np.ndarray]:
    """Deterministic held-out evaluation of candidate vs baseline + scripted + template."""
    tag, roster_kinds, cand_weights, eval_indices, seed, seconds, map_name = task
    cache = _get_worker_classes(map_name)
    arena_map = cache["map"]
    n = len(roster_kinds)
    ticks = seconds * TICKS_PER_SECOND

    agents = []
    for i, kind in enumerate(roster_kinds):
        ctx = Context(player=i, num_players=n, map=arena_map, seed=seed)
        if kind == "cand":
            agents.append(_make_gemini(cache["gemini"], ctx, cand_weights, None))
        elif kind == "baseline":
            agents.append(_make_gemini(cache["gemini"], ctx, None, None))
        else:
            agents.append(cache[kind](ctx))

    head_counts = np.zeros(TOTAL_LOGITS, dtype=np.int64)
    with closing(Match(arena_map, n, seed, ticks)) as match:
        while match.state.ticks_left > 0:
            st = match.state
            for i in range(n):
                match.inputs[i] = agents[i].act(st)
            for idx in eval_indices:
                ag = agents[idx]
                if ag.did_query_this_tick:
                    a0, a1, a2, a3 = ag.cur_actions
                    head_counts[a0] += 1
                    head_counts[5 + a1] += 1
                    head_counts[11 + a2] += 1
                    head_counts[14 + a3] += 1
            match.step()
        players = [(p.score, p.kills, p.deaths) for p in match.state.players]

    scores = [sc for sc, _, _ in players]
    pl_sum = sc_sum = k_sum = d_sum = 0.0
    for idx in eval_indices:
        sc, kills, deaths = players[idx]
        pl_sum += 1 + sum(other_sc > sc for other_sc in scores)
        sc_sum += sc
        k_sum += kills
        d_sum += deaths
    m = len(eval_indices)
    return tag, pl_sum / m, sc_sum / m, k_sum / m, d_sum / m, head_counts


def run_heldout_validation(
    pool: ProcessPoolExecutor,
    cand_weights: dict[str, np.ndarray] | None,
    map_name: str,
    val_games: int = 8,
    seconds: int = 120,
) -> tuple[dict[str, dict[str, float]], np.ndarray]:
    """Held-out multi-player-count head-to-head validation on unseen seeds 7000..7000+val_games."""
    tasks = []
    for k in range(val_games):
        seed = 7000 + k
        # 2p: cand vs baseline (seat-rotated!)
        r2 = ["cand", "baseline"]
        rot = k % 2
        tasks.append(("2p", r2[rot:] + r2[:rot], cand_weights, [(0 - rot) % 2], seed, seconds, map_name))

        # 4p: cand vs baseline + scripted + template
        r4 = ["cand", "baseline", "scripted", "template"]
        rot = k % 4
        tasks.append(("4p", r4[rot:] + r4[:rot], cand_weights, [(0 - rot) % 4], seed, seconds, map_name))

        # 8p: 2 cand vs 2 baseline + 3 scripted + 1 template
        r8 = ["cand", "baseline", "scripted", "scripted", "cand", "baseline", "scripted", "template"]
        rot = k % 8
        tasks.append(("8p", r8[rot:] + r8[:rot], cand_weights, [(0 - rot) % 8, (4 - rot) % 8], seed, seconds, map_name))

        # 16p: 4 cand vs 4 baseline + 6 scripted + 2 template
        r16 = [
            "cand", "baseline", "scripted", "scripted",
            "cand", "baseline", "scripted", "template",
            "cand", "baseline", "scripted", "scripted",
            "cand", "baseline", "scripted", "template",
        ]
        rot = k % 16
        tasks.append(("16p", r16[rot:] + r16[:rot], cand_weights, [(i - rot) % 16 for i in (0, 4, 8, 12)], seed, seconds, map_name))

    # Schedule longest matches (16p, then 8p, then 4p, then 2p) FIRST to eliminate worker tail-latency!
    tasks.sort(key=lambda t: -len(t[1]))

    agg: dict[str, list[tuple[float, float, float, float]]] = {}
    total_counts = np.zeros(TOTAL_LOGITS, dtype=np.int64)
    for tag, pl, sc, kl, dt, hc in pool.map(_eval_validation_worker, tasks):
        agg.setdefault(tag, []).append((pl, sc, kl, dt))
        total_counts += hc

    summary: dict[str, dict[str, float]] = {}
    for tag, rows in agg.items():
        m = len(rows)
        summary[tag] = {
            "place": sum(r[0] for r in rows) / m,
            "score": sum(r[1] for r in rows) / m,
            "kills": sum(r[2] for r in rows) / m,
            "deaths": sum(r[3] for r in rows) / m,
        }
    return summary, total_counts


def norm_place_from_val(val: dict[str, dict[str, float]]) -> float:
    return (
        (val["2p"]["place"] - 1.0) / 1.0
        + (val["4p"]["place"] - 1.0) / 3.0
        + (val["8p"]["place"] - 1.0) / 7.0
        + (val["16p"]["place"] - 1.0) / 15.0
    ) / 4.0


def build_training_rosters(
    rng: np.random.Generator,
    num_matches: int,
    has_hof: bool,
) -> list[list[str]]:
    """Creates a balanced self-play + league roster mix across 2p, 4p, 8p, and 16p."""
    rosters: list[list[str]] = []
    # Ratio per 12 matches: 4x 2p, 3x 4p, 3x 8p, 2x 16p -> balanced coverage across all player counts!
    pattern = [2, 2, 2, 2, 4, 4, 4, 8, 8, 8, 16, 16]
    for m_idx in range(num_matches):
        n = pattern[m_idx % len(pattern)]
        opp_pool = ["baseline", "hof"] if has_hof else ["baseline"]
        if n == 2:
            mode = m_idx % 4
            if mode == 0:
                r = ["learner", "learner"]  # Pure self-play 1v1
            elif mode == 1:
                r = ["learner", "baseline"]  # Beat v14 head-to-head
            elif mode == 2 and has_hof:
                r = ["learner", "hof"]  # Beat Hall-of-Fame snapshot
            else:
                r = ["learner", "scripted"]
        elif n == 4:
            opp = opp_pool[int(rng.integers(0, len(opp_pool)))]
            r = ["learner", "learner", opp, "scripted"] if (m_idx % 2 == 0) else ["learner", opp, "scripted", "template"]
        elif n == 8:
            opp = opp_pool[int(rng.integers(0, len(opp_pool)))]
            r = ["learner", "learner", "learner", opp, "baseline", "scripted", "scripted", "template"]
        else:
            opp = opp_pool[int(rng.integers(0, len(opp_pool)))]
            r = [
                "learner", "learner", "learner", "learner", "learner", "learner",
                opp, opp, "baseline", "baseline",
                "scripted", "scripted", "scripted", "scripted", "template", "template",
            ]
        # Randomize seat order so seat index is never correlated with role
        perm = rng.permutation(n).tolist()
        rosters.append([r[p] for p in perm])
    # Schedule largest matches (16p -> 8p -> 4p -> 2p) FIRST so all workers finish together!
    rosters.sort(key=lambda r: -len(r))
    return rosters


def save_actor_npz(weights: dict[str, np.ndarray], path: Path) -> None:
    payload = {
        "param_keys": np.array(PARAM_KEYS),
        "param_vec": np.array([DEFAULT_PARAMS[k] for k in PARAM_KEYS], dtype=np.float32),
        "w1": weights["w1"].astype(np.float32),
        "b1": weights["b1"].astype(np.float32),
        "w2": weights["w2"].astype(np.float32),
        "b2": weights["b2"].astype(np.float32),
        "w_act": weights["w_act"].astype(np.float32),
        "b_act": weights["b_act"].astype(np.float32),
        "obs_mean": weights["obs_mean"].astype(np.float32),
        "obs_std": weights["obs_std"].astype(np.float32),
    }
    np.savez(path, **payload)


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU Self-Play + League PPO trainer for gemini-neon.")
    parser.add_argument("--map", default="ctf5_solofng")
    parser.add_argument("--iters", type=int, default=60)
    parser.add_argument("--workers", type=int, default=18)
    parser.add_argument("--matches-per-iter", type=int, default=48)
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--gamma", type=float, default=0.992)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--ppo-epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--ent-coef-start", type=float, default=0.015)
    parser.add_argument("--ent-coef-end", type=float, default=0.002)
    parser.add_argument("--prior-kl-start", type=float, default=0.004)
    parser.add_argument("--prior-kl-end", type=float, default=0.0)
    parser.add_argument("--val-every", type=int, default=6)
    parser.add_argument("--val-games", type=int, default=6)
    parser.add_argument("--max-minutes", type=float, default=17.5, help="Hard GPU wall-clock cap in minutes (<= 20)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-cpu", action="store_true", help="Only for local smoke tests; GPU is required by default.")
    parser.add_argument("--out", type=Path, default=AGENT_DIR / "weights.npz")
    args = parser.parse_args()

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError(
            "CUDA GPU is NOT available! Refusing to train on CPU. "
            "Run inside the CUDA PyTorch Nix environment on spark (or pass --allow-cpu for smoke testing)."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[ppo] torch={torch.__version__} cuda={torch.version.cuda} device={device} "
        f"({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})",
        flush=True,
    )
    print(
        f"[ppo] arch=Actor({OBS_DIM}->{HIDDEN1}->{HIDDEN2}->{TOTAL_LOGITS}) + Critic({OBS_DIM}->256->256->1) | "
        f"workers={args.workers} matches/iter={args.matches_per_iter} iters={args.iters} budget={args.max_minutes}m",
        flush=True,
    )

    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    rng = np.random.default_rng(args.seed)

    def _ortho_init(layer: nn.Linear, gain: float) -> nn.Linear:
        nn.init.orthogonal_(layer.weight, gain=gain)
        nn.init.constant_(layer.bias, 0.0)
        return layer

    class ActorCritic(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a_fc1 = _ortho_init(nn.Linear(OBS_DIM, HIDDEN1), math.sqrt(2.0))
            self.a_fc2 = _ortho_init(nn.Linear(HIDDEN1, HIDDEN2), math.sqrt(2.0))
            self.a_out = _ortho_init(nn.Linear(HIDDEN2, TOTAL_LOGITS), 0.01)
            # Gentle warm-start bias toward exact v14 baseline action (0, 0, 1, 0) so iter 0 starts elite
            # while allowing state-dependent PPO logits to cleanly flip when advantageous!
            with torch.no_grad():
                off = 0
                for dim, def_a in zip(HEAD_DIMS, DEFAULT_ACTIONS):
                    self.a_out.bias[off + def_a] = 0.35
                    off += dim

            self.c_fc1 = _ortho_init(nn.Linear(OBS_DIM, 256), math.sqrt(2.0))
            self.c_fc2 = _ortho_init(nn.Linear(256, 256), math.sqrt(2.0))
            self.c_out = _ortho_init(nn.Linear(256, 1), 1.0)

        def actor_logits(self, x: torch.Tensor) -> torch.Tensor:
            h = torch.tanh(self.a_fc1(x))
            h = torch.tanh(self.a_fc2(h))
            return self.a_out(h)

        def value(self, x: torch.Tensor) -> torch.Tensor:
            h = torch.tanh(self.c_fc1(x))
            h = torch.tanh(self.c_fc2(h))
            return self.c_out(h).squeeze(-1)

    net = ActorCritic().to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4, eps=1e-5)

    # Prior anchor logits on GPU for gentle initial regularization relative to v14 baseline
    prior_logits_list = []
    for dim, def_a in zip(HEAD_DIMS, DEFAULT_ACTIONS):
        pl = torch.zeros(dim, dtype=torch.float32, device=device)
        pl[def_a] = 0.35
        prior_logits_list.append(F.log_softmax(pl, dim=-1))

    # Fixed exact physical scaling (obs_mean=0, obs_std=1) so features are 100% map-invariant & stationary!
    obs_mean = np.zeros(OBS_DIM, dtype=np.float32)
    obs_std = np.ones(OBS_DIM, dtype=np.float32)

    def export_actor_numpy() -> dict[str, np.ndarray]:
        return {
            "w1": net.a_fc1.weight.detach().cpu().numpy().T.copy(),
            "b1": net.a_fc1.bias.detach().cpu().numpy().copy(),
            "w2": net.a_fc2.weight.detach().cpu().numpy().T.copy(),
            "b2": net.a_fc2.bias.detach().cpu().numpy().copy(),
            "w_act": net.a_out.weight.detach().cpu().numpy().T.copy(),
            "b_act": net.a_out.bias.detach().cpu().numpy().copy(),
            "obs_mean": obs_mean.copy(),
            "obs_std": obs_std.copy(),
        }

    def eval_heads(logits: torch.Tensor, actions: torch.Tensor, masks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Computes active-head-masked factored logp, entropy, and KL-to-prior across all 4 heads on GPU."""
        logp_sum = torch.zeros(logits.shape[0], dtype=torch.float32, device=logits.device)
        ent_sum = torch.zeros(logits.shape[0], dtype=torch.float32, device=logits.device)
        kl_sum = torch.zeros(logits.shape[0], dtype=torch.float32, device=logits.device)
        off = 0
        for h_idx, dim in enumerate(HEAD_DIMS):
            seg = logits[:, off : off + dim]
            log_probs = F.log_softmax(seg, dim=-1)
            probs = log_probs.exp()
            a_h = actions[:, h_idx]
            m_h = masks[:, h_idx]
            logp_sum = logp_sum + m_h * log_probs.gather(1, a_h.unsqueeze(1)).squeeze(1)
            ent_sum = ent_sum - m_h * (probs * log_probs).sum(dim=-1)
            kl_sum = kl_sum + m_h * (probs * (log_probs - prior_logits_list[h_idx].unsqueeze(0))).sum(dim=-1)
            off += dim
        return logp_sum, ent_sum, kl_sum

    hof_pool: list[dict[str, np.ndarray]] = []
    best_weights: dict[str, np.ndarray] | None = None
    best_val_np = 1e9

    t_start = time.monotonic()
    deadline = t_start + args.max_minutes * 60.0
    total_steps = 0

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        # Measure exact baseline reference on held-out seeds
        base_val, _ = run_heldout_validation(pool, None, args.map, val_games=args.val_games, seconds=120)
        base_np = norm_place_from_val(base_val)
        best_val_np = base_np
        print(
            f"[val iter=  0 BASELINE] norm_place={base_np:.4f} | "
            f"2p={base_val['2p']['place']:.2f}({base_val['2p']['score']:.1f}) "
            f"4p={base_val['4p']['place']:.2f}({base_val['4p']['score']:.1f}) "
            f"8p={base_val['8p']['place']:.2f}({base_val['8p']['score']:.1f}) "
            f"16p={base_val['16p']['place']:.2f}({base_val['16p']['score']:.1f})",
            flush=True,
        )

        for it in range(1, args.iters + 1):
            if time.monotonic() > deadline - 55.0:
                print(f"[ppo] stopping before iter {it} to stay strictly within --max-minutes {args.max_minutes}", flush=True)
                break

            it_t0 = time.monotonic()
            prog = (it - 1) / max(1, args.iters - 1)
            # Cosine LR + annealed entropy & prior-KL
            cur_lr = args.lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            ent_coef = args.ent_coef_start * (1.0 - prog) + args.ent_coef_end * prog
            prior_kl_coef = args.prior_kl_start * (1.0 - prog) + args.prior_kl_end * prog

            cur_actor = export_actor_numpy()
            hof_snap = hof_pool[int(rng.integers(0, len(hof_pool)))] if hof_pool else None
            rosters = build_training_rosters(rng, args.matches_per_iter, has_hof=(hof_snap is not None))

            tasks = [
                (
                    args.map,
                    rosters[m],
                    cur_actor,
                    hof_snap,
                    int(rng.integers(100, 500000)),
                    args.seconds,
                    int(rng.integers(1, 2000000000)),
                )
                for m in range(args.matches_per_iter)
            ]

            roll_t0 = time.monotonic()
            results = list(pool.map(_rollout_match_worker, tasks))
            roll_dt = time.monotonic() - roll_t0

            # Aggregate trajectories
            all_trajs = []
            sc_sum = k_sum = d_sum = pl_sum = 0.0
            for res in results:
                all_trajs.extend(res["trajs"])
                sc_sum += res["score"]
                k_sum += res["kills"]
                d_sum += res["deaths"]
                pl_sum += res["place"]

            obs_list = [tr[0] for tr in all_trajs]
            act_list = [tr[1] for tr in all_trajs]
            logp_list = [tr[2] for tr in all_trajs]
            mask_list = [tr[3] for tr in all_trajs]
            rew_list = [tr[4] for tr in all_trajs]

            flat_obs_raw = np.concatenate(obs_list, axis=0)
            flat_act = np.concatenate(act_list, axis=0)
            flat_old_logp = np.concatenate(logp_list, axis=0)
            flat_mask = np.concatenate(mask_list, axis=0)
            n_trans = flat_obs_raw.shape[0]
            total_steps += n_trans

            # Use the exact obs_mean/obs_std that the workers used during THIS rollout for PPO logp consistency!
            cur_mean_t = torch.tensor(cur_actor["obs_mean"], dtype=torch.float32, device=device)
            cur_inv_std_t = torch.tensor(1.0 / np.maximum(cur_actor["obs_std"], 1e-3), dtype=torch.float32, device=device)

            gpu_t0 = time.monotonic()
            obs_raw_t = torch.tensor(flat_obs_raw, dtype=torch.float32, device=device)
            obs_norm_t = torch.clamp((obs_raw_t - cur_mean_t) * cur_inv_std_t, -5.0, 5.0)
            act_t = torch.tensor(flat_act, dtype=torch.long, device=device)
            old_logp_t = torch.tensor(flat_old_logp, dtype=torch.float32, device=device)
            mask_t = torch.tensor(flat_mask, dtype=torch.float32, device=device)

            # Compute Critic values & exact GAE per trajectory on GPU!
            with torch.no_grad():
                old_vals_t = net.value(obs_norm_t)
                vals_np = old_vals_t.cpu().numpy()

            adv_chunks = []
            ret_chunks = []
            cursor = 0
            gamma = args.gamma
            lam = args.gae_lambda
            for rews in rew_list:
                L = len(rews)
                v_seq = vals_np[cursor : cursor + L]
                cursor += L
                adv = np.empty(L, dtype=np.float32)
                gae = 0.0
                next_v = 0.0
                for t in range(L - 1, -1, -1):
                    delta = rews[t] + gamma * next_v - v_seq[t]
                    gae = delta + gamma * lam * gae
                    adv[t] = gae
                    next_v = v_seq[t]
                adv_chunks.append(adv)
                ret_chunks.append(adv + v_seq)

            adv_t = torch.tensor(np.concatenate(adv_chunks, axis=0), dtype=torch.float32, device=device)
            ret_t = torch.tensor(np.concatenate(ret_chunks, axis=0), dtype=torch.float32, device=device)
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

            # Batched PPO-Clip epochs on CUDA GPU
            bs = min(args.batch_size, n_trans)
            approx_kl_val = 0.0
            pg_loss_val = 0.0
            vf_loss_val = 0.0
            ent_val = 0.0
            n_updates = 0
            stopped_early = False

            for ep in range(args.ppo_epochs):
                perm = torch.randperm(n_trans, device=device)
                ep_kl = 0.0
                ep_batches = 0
                for start in range(0, n_trans, bs):
                    idx = perm[start : start + bs]
                    if idx.numel() < 64:
                        continue
                    mb_obs = obs_norm_t[idx]
                    mb_act = act_t[idx]
                    mb_old_lp = old_logp_t[idx]
                    mb_mask = mask_t[idx]
                    mb_adv = adv_t[idx]
                    mb_ret = ret_t[idx]
                    mb_old_v = old_vals_t[idx]

                    logits = net.actor_logits(mb_obs)
                    new_lp, ent, kl_prior = eval_heads(logits, mb_act, mb_mask)
                    log_ratio = new_lp - mb_old_lp
                    ratio = torch.exp(torch.clamp(log_ratio, -10.0, 10.0))

                    pg1 = -mb_adv * ratio
                    pg2 = -mb_adv * torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps)
                    pg_loss = torch.max(pg1, pg2).mean()

                    new_v = net.value(mb_obs)
                    v_clipped = mb_old_v + torch.clamp(new_v - mb_old_v, -0.5, 0.5)
                    vf_loss = 0.5 * torch.max((new_v - mb_ret).pow(2), (v_clipped - mb_ret).pow(2)).mean()

                    loss = pg_loss + 0.5 * vf_loss - ent_coef * ent.mean() + prior_kl_coef * kl_prior.mean()

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                    optimizer.step()

                    with torch.no_grad():
                        kl_b = ((ratio - 1.0) - log_ratio).mean().item()
                    ep_kl += kl_b
                    ep_batches += 1
                    pg_loss_val += pg_loss.item()
                    vf_loss_val += vf_loss.item()
                    ent_val += ent.mean().item()
                    n_updates += 1

                approx_kl_val = ep_kl / max(1, ep_batches)
                if approx_kl_val > 0.035:
                    stopped_early = True
                    break

            if device.type == "cuda":
                torch.cuda.synchronize()
            gpu_dt = time.monotonic() - gpu_t0

            m_cnt = len(results)
            elapsed_m = (time.monotonic() - t_start) / 60.0
            print(
                f"[iter {it:3d}/{args.iters}] steps={n_trans:6d} (tot={total_steps/1e6:.2f}M) | "
                f"sc={sc_sum/m_cnt:5.1f} k={k_sum/m_cnt:4.2f} d={d_sum/m_cnt:4.2f} | "
                f"pg={pg_loss_val/max(1,n_updates):+.3f} vf={vf_loss_val/max(1,n_updates):.3f} "
                f"ent={ent_val/max(1,n_updates):.2f} kl={approx_kl_val:.4f}{'*' if stopped_early else ''} | "
                f"roll={roll_dt:.1f}s gpu={gpu_dt:.2f}s ({elapsed_m:.1f}m)",
                flush=True,
            )

            # Periodic strict held-out validation against v14 baseline + scripted + template!
            if it % args.val_every == 0 or it == args.iters or time.monotonic() > deadline - 95.0:
                cand_w = export_actor_numpy()
                val, h_counts = run_heldout_validation(pool, cand_w, args.map, val_games=args.val_games, seconds=120)
                val_np = norm_place_from_val(val)
                improved = val_np < best_val_np - 0.002
                mark = " *** NEW BEST ***" if improved else ""

                # Summarize deterministic action distribution per head
                h0 = h_counts[0:5] / max(1, h_counts[0:5].sum())
                h1 = h_counts[5:11] / max(1, h_counts[5:11].sum())
                h2 = h_counts[11:14] / max(1, h_counts[11:14].sum())
                h3 = h_counts[14:17] / max(1, h_counts[14:17].sum())
                print(
                    f"[val iter={it:3d}] norm_place={val_np:.4f} (best={best_val_np:.4f}, base={base_np:.4f}) | "
                    f"2p={val['2p']['place']:.2f}({val['2p']['score']:.1f},k={val['2p']['kills']:.1f}) "
                    f"4p={val['4p']['place']:.2f}({val['4p']['score']:.1f},k={val['4p']['kills']:.1f}) "
                    f"8p={val['8p']['place']:.2f}({val['8p']['score']:.1f},k={val['8p']['kills']:.1f}) "
                    f"16p={val['16p']['place']:.2f}({val['16p']['score']:.1f},k={val['16p']['kills']:.1f}){mark}",
                    flush=True,
                )
                print(
                    f"   [heads] mode={[round(float(x),2) for x in h0]} "
                    f"combat={[round(float(x),2) for x in h1]} "
                    f"greed={[round(float(x),2) for x in h2]} "
                    f"focus={[round(float(x),2) for x in h3]}",
                    flush=True,
                )
                if improved:
                    best_val_np = val_np
                    best_weights = {k: v.copy() for k, v in cand_w.items()}
                    hof_pool.append({k: v.copy() for k, v in cand_w.items()})
                    if len(hof_pool) > 5:
                        hof_pool.pop(0)
                    save_actor_npz(best_weights, args.out)

    if best_weights is not None and best_val_np < base_np - 0.002:
        save_actor_npz(best_weights, args.out)
        print(
            f"[ppo] DONE! Promoted GPU-trained weights to {args.out} "
            f"(norm_place {base_np:.4f} -> {best_val_np:.4f}, total_steps={total_steps:,})",
            flush=True,
        )
    else:
        print(f"[ppo] DONE! No checkpoint beat baseline ({base_np:.4f}); weights not promoted.", flush=True)


if __name__ == "__main__":
    main()
