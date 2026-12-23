"""GPU Clipped-PPO + GAE(lambda) Residual Tactical Actor-Critic Trainer for `gemini-carbon`.

Trains the 2-layer (`24 -> 64 -> 64 -> 1`) Residual Tactical Policy Network and
(`16 -> 128 -> 128 -> 1`) Value Critic on GPU (`cuda`) from parallel `arena.solofng.match.Match`
rollouts across 2, 4, 6, 8, 12, and 16 players against an evolving Hall-of-Fame self-play
league + `scripted` + `template`. Exports pure-NumPy weights into `weights.npz`.

Usage:
    python agents/solofng/gemini-carbon/train.py --iterations 28 --episodes-per-iter 16 \
        --seconds 75 --ppo-epochs 12 --batch-size 2048 --jobs 8 --max-minutes 15
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import importlib.util
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent.parent
for p in (str(REPO_ROOT), str(THIS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from arena.solofng import Context, Map, TICKS_PER_SECOND
from arena.solofng.match import Match
from agent import (
    Agent as CarbonAgent,
    MAX_CANDIDATES,
    POLICY_HID,
    POLICY_IN,
    default_model_arrays,
)

CRITIC_IN = 16
CRITIC_HID = 128


def _load_external_agent_cls(name: str):
    folder = REPO_ROOT / "agents" / "solofng" / name
    spec = importlib.util.spec_from_file_location(f"ext_{name}", folder / "agent.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Agent


class TacticalActorCritic(nn.Module):
    """Residual Candidate-Scoring Actor (`24 -> 64 -> 64 -> 1`) + State Value Critic (`16 -> 128 -> 128 -> 1`)."""

    def __init__(self, init_arrays: dict[str, np.ndarray]):
        super().__init__()
        self.actor_fc1 = nn.Linear(POLICY_IN, POLICY_HID)
        self.actor_fc2 = nn.Linear(POLICY_HID, POLICY_HID)
        self.actor_fc3 = nn.Linear(POLICY_HID, 1)

        self.critic_fc1 = nn.Linear(CRITIC_IN, CRITIC_HID)
        self.critic_fc2 = nn.Linear(CRITIC_HID, CRITIC_HID)
        self.critic_fc3 = nn.Linear(CRITIC_HID, 1)

        with torch.no_grad():
            self.actor_fc1.weight.copy_(torch.from_numpy(init_arrays["p_w1"].T))
            self.actor_fc1.bias.copy_(torch.from_numpy(init_arrays["p_b1"]))
            self.actor_fc2.weight.copy_(torch.from_numpy(init_arrays["p_w2"].T))
            self.actor_fc2.bias.copy_(torch.from_numpy(init_arrays["p_b2"]))
            self.actor_fc3.weight.copy_(torch.from_numpy(init_arrays["p_w3"].T))
            self.actor_fc3.bias.copy_(torch.from_numpy(init_arrays["p_b3"]))

    def forward_actor(self, cand_feats: torch.Tensor, priors: torch.Tensor, valid_mask: torch.Tensor, nn_scale: float = 1.0) -> torch.Tensor:
        # cand_feats: (B, K, 24), priors: (B, K), valid_mask: (B, K) bool
        h1 = torch.tanh(self.actor_fc1(cand_feats))
        h2 = torch.tanh(self.actor_fc2(h1))
        delta = self.actor_fc3(h2).squeeze(-1) * nn_scale
        logits = priors + delta
        return logits.masked_fill(~valid_mask, -1e9)

    def forward_critic(self, critic_state: torch.Tensor) -> torch.Tensor:
        h1 = F.silu(self.critic_fc1(critic_state))
        h2 = F.silu(self.critic_fc2(h1))
        return self.critic_fc3(h2).squeeze(-1)

    def export_numpy(self, base_arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        out = {k: np.array(v, copy=True) for k, v in base_arrays.items()}
        with torch.no_grad():
            out["p_w1"] = self.actor_fc1.weight.detach().cpu().numpy().T.astype(np.float32)
            out["p_b1"] = self.actor_fc1.bias.detach().cpu().numpy().astype(np.float32)
            out["p_w2"] = self.actor_fc2.weight.detach().cpu().numpy().T.astype(np.float32)
            out["p_b2"] = self.actor_fc2.bias.detach().cpu().numpy().astype(np.float32)
            out["p_w3"] = self.actor_fc3.weight.detach().cpu().numpy().T.astype(np.float32)
            out["p_b3"] = self.actor_fc3.bias.detach().cpu().numpy().astype(np.float32)
        return out


def _collect_episode_worker(task: tuple) -> dict:
    """Runs one offline SoloFNG match (1 open Match per worker process) and collects PPO trajectory."""
    policy_arrays, hof_list, map_name, num_players, seat, seed, seconds, explore = task
    scripted_cls = _load_external_agent_cls("scripted")
    template_cls = _load_external_agent_cls("template")

    arena_map = Map(map_name)
    ticks = int(seconds * TICKS_PER_SECOND)
    rng = np.random.default_rng(seed * 7919 + num_players * 31 + seat)
    mode = seed % 3

    agents = []
    for i in range(num_players):
        ctx = Context(player=i, num_players=num_players, map=arena_map, seed=seed)
        if i == seat:
            agents.append(CarbonAgent(ctx, weights_override=policy_arrays, explore=explore))
        else:
            roll = float(rng.random())
            if mode == 0 and hof_list and roll < 0.80:
                opp_w = hof_list[int(rng.integers(0, len(hof_list)))]
                agents.append(CarbonAgent(ctx, weights_override=opp_w, explore=False))
            elif mode == 1 and hof_list and roll < 0.45:
                opp_w = hof_list[int(rng.integers(0, len(hof_list)))]
                agents.append(CarbonAgent(ctx, weights_override=opp_w, explore=False))
            elif roll < 0.85:
                agents.append(scripted_cls(ctx))
            else:
                agents.append(template_cls(ctx))

    my_agent: CarbonAgent = agents[seat]

    # Recorded decision transitions (subsampled every 2 active decision ticks to keep batches high-variance & rich)
    feats_buf = []
    priors_buf = []
    mask_buf = []
    act_buf = []
    logp_buf = []
    cstate_buf = []
    rew_buf = []

    acc_reward = 0.0
    prev_score = 0
    prev_frozen = 0

    with closing(Match(arena_map, num_players, seed, ticks)) as match:
        step_counter = 0
        while match.state.ticks_left > 0:
            st = match.state
            for i in range(num_players):
                match.inputs[i] = agents[i].act(st)

            info = my_agent.last_step_info
            match.step()

            me_after = match.state.players[seat]
            d_score = int(me_after.score) - prev_score
            prev_score = int(me_after.score)
            newly_frozen = (me_after.frozen_ticks > 0 and prev_frozen == 0)
            prev_frozen = int(me_after.frozen_ticks)

            acc_reward += 0.22 * d_score - (0.18 if newly_frozen else 0.0)

            if explore and info is not None:
                step_counter += 1
                if step_counter % 2 == 1:
                    f_mat, p_arr, chosen, lp, c_st = info
                    k_len = len(p_arr)
                    pad_f = np.zeros((MAX_CANDIDATES, POLICY_IN), dtype=np.float32)
                    pad_p = np.zeros(MAX_CANDIDATES, dtype=np.float32)
                    pad_m = np.zeros(MAX_CANDIDATES, dtype=bool)
                    pad_f[:k_len] = f_mat
                    pad_p[:k_len] = p_arr
                    pad_m[:k_len] = True

                    if rew_buf is not None and len(feats_buf) > 0:
                        rew_buf.append(acc_reward)
                        acc_reward = 0.0
                    else:
                        acc_reward = 0.0

                    feats_buf.append(pad_f)
                    priors_buf.append(pad_p)
                    mask_buf.append(pad_m)
                    act_buf.append(chosen)
                    logp_buf.append(lp)
                    cstate_buf.append(c_st)

        players = match.state.players
        my_p = players[seat]
        my_score = int(my_p.score)
        other_scores = [int(players[i].score) for i in range(num_players) if i != seat]

    place = 1 + sum(s > my_score for s in other_scores)
    norm_place_reward = 1.0 - (place - 1.0) / max(1.0, float(num_players - 1))
    best_other = max(other_scores) if other_scores else 0
    margin_bonus = float(np.tanh((my_score - best_other) / 12.0)) * 0.20
    fitness = float(norm_place_reward + margin_bonus + min(my_p.kills, 8) * 0.015 - min(my_p.deaths, 6) * 0.02)

    terminal_bonus = 2.4 * (2.0 * norm_place_reward - 1.0) + 0.5 * float(np.tanh((my_score - best_other) / 10.0))
    if explore and len(feats_buf) > 0:
        rew_buf.append(acc_reward + terminal_bonus)

    return {
        "fitness": fitness,
        "place": place,
        "num_players": num_players,
        "score": my_score,
        "kills": int(my_p.kills),
        "deaths": int(my_p.deaths),
        "feats": np.asarray(feats_buf, dtype=np.float32) if feats_buf else None,
        "priors": np.asarray(priors_buf, dtype=np.float32) if priors_buf else None,
        "masks": np.asarray(mask_buf, dtype=bool) if mask_buf else None,
        "actions": np.asarray(act_buf, dtype=np.int64) if act_buf else None,
        "logps": np.asarray(logp_buf, dtype=np.float32) if logp_buf else None,
        "cstates": np.asarray(cstate_buf, dtype=np.float32) if cstate_buf else None,
        "rewards": np.asarray(rew_buf, dtype=np.float32) if rew_buf else None,
    }


def compute_gae_episodes(
    model: TacticalActorCritic,
    episodes: list[dict],
    device: torch.device,
    gamma: float = 0.993,
    gae_lambda: float = 0.95,
) -> tuple[torch.Tensor, ...]:
    """Computes GAE(lambda) advantages and TD(lambda) returns across variable-length episodes on GPU."""
    all_f, all_p, all_m, all_a, all_lp, all_cs, all_adv, all_ret = [], [], [], [], [], [], [], []

    model.eval()
    with torch.no_grad():
        for ep in episodes:
            if ep["feats"] is None or len(ep["feats"]) < 2:
                continue
            cs_t = torch.from_numpy(ep["cstates"]).to(device)
            vals = model.forward_critic(cs_t).cpu().numpy()
            rews = ep["rewards"]
            T = len(rews)
            adv = np.zeros(T, dtype=np.float32)
            last_gae = 0.0
            for t in range(T - 1, -1, -1):
                next_v = 0.0 if t == T - 1 else vals[t + 1]
                delta = rews[t] + gamma * next_v - vals[t]
                last_gae = delta + gamma * gae_lambda * last_gae
                adv[t] = last_gae
            ret = adv + vals

            all_f.append(ep["feats"])
            all_p.append(ep["priors"])
            all_m.append(ep["masks"])
            all_a.append(ep["actions"])
            all_lp.append(ep["logps"])
            all_cs.append(ep["cstates"])
            all_adv.append(adv)
            all_ret.append(ret)

    return (
        torch.from_numpy(np.concatenate(all_f)).to(device),
        torch.from_numpy(np.concatenate(all_p)).to(device),
        torch.from_numpy(np.concatenate(all_m)).to(device),
        torch.from_numpy(np.concatenate(all_a)).to(device),
        torch.from_numpy(np.concatenate(all_lp)).to(device),
        torch.from_numpy(np.concatenate(all_cs)).to(device),
        torch.from_numpy(np.concatenate(all_adv)).to(device),
        torch.from_numpy(np.concatenate(all_ret)).to(device),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU PPO Residual Tactical Trainer for gemini-carbon.")
    parser.add_argument("--map", default="ctf5_solofng", help="comma-separated training maps")
    parser.add_argument("--iterations", type=int, default=26)
    parser.add_argument("--episodes-per-iter", type=int, default=16)
    parser.add_argument("--seconds", type=int, default=75)
    parser.add_argument("--ppo-epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.012)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--target-kl", type=float, default=0.025)
    parser.add_argument("--max-minutes", type=float, default=15.0, help="hard wall-clock limit (<20 min)")
    parser.add_argument("--jobs", type=int, default=8, help="parallel Match rollout workers")
    parser.add_argument("--allow-cpu", action="store_true", help="only for local unit smoke-testing; require CUDA by default")
    parser.add_argument("--seed", type=int, default=20261223)
    parser.add_argument("--output", type=Path, default=THIS_DIR / "weights.npz")
    args = parser.parse_args()

    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("CUDA GPU is required for training! Pass --allow-cpu only for quick unit tests.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    maps = [m.strip() for m in args.map.split(",") if m.strip()]
    base_arrays = default_model_arrays()
    if args.output.is_file():
        with np.load(args.output) as data:
            for k in base_arrays:
                if k in data and np.asarray(data[k]).shape == base_arrays[k].shape:
                    base_arrays[k] = np.asarray(data[k], dtype=np.float32)

    model = TacticalActorCritic(base_arrays).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    nn_scale = float(base_arrays["nn_scale"])

    baseline_arrays = default_model_arrays()
    hall_of_fame: list[dict[str, np.ndarray]] = [baseline_arrays]

    def evaluate_holdout(cand_arrays: dict[str, np.ndarray]) -> tuple[float, float]:
        tasks = []
        idx = 0
        for np_c in (2, 4, 8, 16):
            for rep in range(3):
                m_name = maps[(idx + rep) % len(maps)]
                h_seed = 900000 + np_c * 100 + rep
                h_seat = rep % np_c
                tasks.append((cand_arrays, [baseline_arrays, *hall_of_fame[-2:]], m_name, np_c, h_seat, h_seed, args.seconds, False))
                idx += 1
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(tasks)), max_tasks_per_child=1) as pool:
            outs = list(pool.map(_collect_episode_worker, tasks))
        mean_fit = float(np.mean([o["fitness"] for o in outs]))
        mean_norm_place = float(np.mean([(o["place"] - 1.0) / max(1, o["num_players"] - 1) for o in outs]))
        return mean_fit, mean_norm_place

    start_wall = time.monotonic()
    print(
        f"[ppo-gpu] device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}) "
        f"jobs={args.jobs} episodes/iter={args.episodes_per_iter} ppo_epochs={args.ppo_epochs} "
        f"max_minutes={args.max_minutes}",
        flush=True,
    )

    best_holdout_fit, base_norm_place = evaluate_holdout(model.export_numpy(base_arrays))
    best_arrays = model.export_numpy(base_arrays)
    np.savez(args.output, **best_arrays)
    print(
        f"[ppo-gpu] Initial baseline holdout fitness={best_holdout_fit:.4f} (norm_place={base_norm_place:.4f})",
        flush=True,
    )

    player_counts = (2, 4, 6, 8, 12, 16)

    for it in range(1, args.iterations + 1):
        elapsed_min = (time.monotonic() - start_wall) / 60.0
        if elapsed_min >= args.max_minutes:
            print(f"[ppo-gpu] Reached max_minutes={args.max_minutes} ({elapsed_min:.2f}m), finishing.", flush=True)
            break

        it_t0 = time.monotonic()
        cur_arrays = model.export_numpy(base_arrays)
        hof_snap = hall_of_fame[-5:]

        rollout_tasks = []
        for ep_i in range(args.episodes_per_iter):
            np_c = player_counts[(it + ep_i) % len(player_counts)]
            m_name = maps[(it + ep_i) % len(maps)]
            ep_seed = int(args.seed + it * 1009 + ep_i * 37)
            ep_seat = int((it + ep_i) % np_c)
            rollout_tasks.append((cur_arrays, hof_snap, m_name, np_c, ep_seat, ep_seed, args.seconds, True))

        with ProcessPoolExecutor(max_workers=args.jobs, max_tasks_per_child=1) as pool:
            episodes = list(pool.map(_collect_episode_worker, rollout_tasks))

        feats_t, priors_t, masks_t, acts_t, old_lp_t, cs_t, adv_t, ret_t = compute_gae_episodes(
            model, episodes, device
        )
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
        n_samples = feats_t.shape[0]

        # Multi-epoch GPU minibatch Clipped-PPO update
        model.train()
        approx_kl = 0.0
        last_pg_loss = 0.0
        last_vf_loss = 0.0
        last_ent = 0.0

        for _ in range(args.ppo_epochs):
            perm = torch.randperm(n_samples, device=device)
            kl_accum = 0.0
            n_mb = 0
            for start in range(0, n_samples, args.batch_size):
                mb = perm[start : start + args.batch_size]
                logits = model.forward_actor(feats_t[mb], priors_t[mb], masks_t[mb], nn_scale)
                dist = torch.distributions.Categorical(logits=logits)
                new_lp = dist.log_prob(acts_t[mb])
                entropy = dist.entropy().mean()

                log_ratio = new_lp - old_lp_t[mb]
                ratio = torch.exp(log_ratio)
                mb_adv = adv_t[mb]

                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * mb_adv
                pg_loss = -torch.min(surr1, surr2).mean()

                v_pred = model.forward_critic(cs_t[mb])
                vf_loss = F.smooth_l1_loss(v_pred, ret_t[mb])

                loss = pg_loss + args.vf_coef * vf_loss - args.ent_coef * entropy
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                with torch.no_grad():
                    kl_accum += float(((ratio - 1.0) - log_ratio).mean().item())
                    n_mb += 1
                    last_pg_loss = float(pg_loss.item())
                    last_vf_loss = float(vf_loss.item())
                    last_ent = float(entropy.item())

            approx_kl = kl_accum / max(1, n_mb)
            if approx_kl > 1.5 * args.target_kl:
                break

        rollout_fit = float(np.mean([e["fitness"] for e in episodes]))
        updated_arrays = model.export_numpy(base_arrays)

        # Evaluate deterministic greedy policy on holdout every 2 iterations (or final iter)
        hold_str = ""
        if it % 2 == 0 or it == args.iterations:
            h_fit, h_np = evaluate_holdout(updated_arrays)
            hold_str = f" holdout={h_fit:.4f}(np={h_np:.3f})"
            if h_fit >= best_holdout_fit:
                best_holdout_fit = h_fit
                best_arrays = updated_arrays
                hall_of_fame.append(updated_arrays)
                np.savez(args.output, **best_arrays)
                hold_str += " *NEW BEST*"
        else:
            hall_of_fame.append(updated_arrays)

        dt = time.monotonic() - it_t0
        print(
            f"[iter {it:02d}/{args.iterations}] steps={n_samples} rollout_fit={rollout_fit:.4f} "
            f"pg={last_pg_loss:.3f} vf={last_vf_loss:.3f} ent={last_ent:.2f} kl={approx_kl:.4f}"
            f"{hold_str} dt={dt:.1f}s elapsed={(time.monotonic()-start_wall)/60.0:.1f}m",
            flush=True,
        )

    np.savez(args.output, **best_arrays)
    print(f"[ppo-gpu] Saved best GPU-PPO weights (holdout={best_holdout_fit:.4f}) -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
