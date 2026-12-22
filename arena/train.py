"""Trains the opus-5-6 agent with multi-agent PPO and self-play. See docs/training.md."""

import argparse
import ctypes
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import native
from .map import Map
from .policy import FRAME_SKIP, head_sizes, observation_size
from .types import TICKS_PER_SECOND

# Reward for each signal, in the order of native/vector.cpp.
REWARDS = {
    "kill": 0.1,
    "death": -0.1,
    "damage_dealt": 0.01,
    "damage_taken": -0.007,
    "flag_grab": 0.3,
    "flag_return": 0.5,
    "flag_capture": 1.0,
    "team_capture": 5.0,
    "enemy_capture": -5.0,
    "team_carry": 2.0,
    "enemy_carry": -2.0,
    "to_enemy_flag": 0.015,
    "to_own_flag": 0.015,
    "healing": 0.01,
    "boost": 0.1,
}
# These rewards help to find a skill. They fade out during the run.
TEMPORARY = {"boost"}
SIGNALS = list(REWARDS)


class Envs:
    """Matches of several team sizes. All players form one flat batch."""

    def __init__(self, maps: list[str], team_sizes: list[int], matches: int, threads: int, seconds: int, seed: int):
        self.lib = native.library()
        assert self.lib.arena_vector_num_signals() == len(SIGNALS)
        handles = (ctypes.c_void_p * len(maps))(*(Map(m).handle for m in maps))
        self.parts = []
        self.team, self.match = [], []
        players = first_match = 0
        for i, size in enumerate(team_sizes):
            count = matches // len(team_sizes)
            handle = self.lib.arena_vector_create(
                handles, len(maps), count, size, threads, seed + i, seconds * TICKS_PER_SECOND, FRAME_SKIP, 0.6
            )
            rows = slice(players, players + count * size * 2)
            self.parts.append((handle, rows, slice(first_match, first_match + count)))
            self.team.append(np.tile(np.repeat([0, 1], size), count))
            self.match.append(np.repeat(np.arange(first_match, first_match + count), size * 2))
            players, first_match = rows.stop, first_match + count
        self.players, self.matches = players, first_match
        self.team, self.match = np.concatenate(self.team), np.concatenate(self.match)
        self.observations = np.zeros((players, observation_size()), np.float32)
        self.views = np.zeros((players, self.lib.arena_policy_team_view_size()), np.float32)
        self.alive = np.zeros(players, np.uint8)
        self.signals = np.zeros((players, len(SIGNALS)), np.float32)
        self.done = np.zeros(first_match, np.uint8)
        for handle, rows, _ in self.parts:
            self.lib.arena_vector_observe(
                handle,
                native.pointer(self.observations[rows]),
                native.pointer(self.views[rows]),
                native.pointer(self.alive[rows], ctypes.c_uint8),
            )

    def step(self, actions: np.ndarray) -> None:
        actions = np.ascontiguousarray(actions, np.int32)
        for handle, rows, matches in self.parts:
            self.lib.arena_vector_step(
                handle,
                native.pointer(actions[rows], ctypes.c_int32),
                native.pointer(self.observations[rows]),
                native.pointer(self.views[rows]),
                native.pointer(self.alive[rows], ctypes.c_uint8),
                native.pointer(self.signals[rows]),
                native.pointer(self.done[matches], ctypes.c_uint8),
            )


def trunk(size: int, width: int, depth: int) -> nn.Sequential:
    layers = []
    for _ in range(depth):
        layers += [nn.Linear(size, width), nn.LayerNorm(width), nn.ReLU()]
        size = width
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """The actor sees what one player sees. The critic also sees the full game, and only training uses it."""

    def __init__(self, width: int, depth: int):
        super().__init__()
        self.depth = depth
        self.actor, self.critic = (
            trunk(observation_size(), width, depth),
            trunk(observation_size() + native.library().arena_policy_team_view_size(), width, depth),
        )
        self.head, self.value = nn.Linear(width, sum(head_sizes())), nn.Linear(width, 1)
        nn.init.orthogonal_(self.head.weight, 0.01)
        nn.init.zeros_(self.head.bias)

    def log_probs(self, x: torch.Tensor) -> list[torch.Tensor]:
        return [p.log_softmax(-1) for p in self.head(self.actor(x)).float().split(head_sizes(), -1)]

    def policy_state(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.state_dict().items() if is_policy(k)}

    def values(self, x: torch.Tensor, view: torch.Tensor) -> torch.Tensor:
        return self.value(self.critic(torch.cat([x, view], -1))).float().squeeze(-1)

    def act(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        heads = self.log_probs(x)
        actions = torch.stack([(p - torch.empty_like(p).exponential_().log()).argmax(-1) for p in heads], -1)
        return actions, chosen(heads, actions)

    def export(self, path: Path) -> None:
        arrays = {"depth": np.array(self.depth)}
        for i in range(self.depth):
            linear, norm = self.actor[3 * i], self.actor[3 * i + 1]
            for name, value in (
                ("weight", linear.weight),
                ("bias", linear.bias),
                ("scale", norm.weight),
                ("shift", norm.bias),
            ):
                arrays[f"{i}.{name}"] = value.detach().cpu().numpy().astype(np.float16)
        arrays["head.weight"] = self.head.weight.detach().cpu().numpy().astype(np.float16)
        arrays["head.bias"] = self.head.bias.detach().cpu().numpy().astype(np.float16)
        temporary = path.with_suffix(".tmp.npz")
        np.savez(temporary, **arrays)
        temporary.replace(path)


def is_policy(name: str) -> bool:
    return name.startswith(("actor.", "head."))


def fit(saved: dict, model: nn.Module) -> dict:
    """Extends the weights of a smaller network with neutral values for new observations and actions."""
    result = {}
    old_size, view_size = saved["actor.0.weight"].shape[1], native.library().arena_policy_team_view_size()
    for name, new in model.state_dict().items():
        old = saved.get(name)
        if old is None:
            continue
        if old.shape != new.shape:
            wide = torch.zeros_like(new)
            if name in ("actor.0.weight", "critic.0.weight"):
                wide[:, :old_size] = old[:, :old_size]
                if name == "critic.0.weight":
                    wide[:, -view_size:] = old[:, -view_size:]
            else:  # New aim choices are at the end. They start as unlikely as an average angle.
                wide[: len(old)] = old
                wide[len(old) :] = old[-len(old) + sum(head_sizes()[:-1]) :].mean(0)
            old = wide
        result[name] = old
    return result


def chosen(heads: list[torch.Tensor], actions: torch.Tensor) -> torch.Tensor:
    return sum(p.gather(-1, actions[:, i : i + 1]).squeeze(-1) for i, p in enumerate(heads))


def train(args) -> None:
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)

    envs = Envs(args.maps.split(","), args.team_sizes, args.matches, args.threads, args.match_seconds, args.seed)
    model = ActorCritic(args.width, args.depth).to(device)
    rival = ActorCritic(args.width, args.depth).to(device)
    optimizer = torch.optim.Adam(model.parameters(), args.learning_rate, eps=1e-5)
    pool: list[dict] = []
    iteration = 0
    if args.resume:
        saved = torch.load(args.resume, map_location=device)
        pool, iteration = [fit(state, model) for state in saved["pool"]], saved["iteration"]
        model.load_state_dict(fit(saved["model"], model))
        if not args.weights_only:
            optimizer.load_state_dict(saved["optimizer"])
    first_iteration = iteration
    mixed = torch.autocast(device.type, torch.bfloat16)

    # In some matches one team uses an earlier version of the policy.
    past_match = envs.match % 100 < 100 * args.past_share
    past = past_match & (envs.team == envs.match // 100 % 2)
    past_rows = torch.from_numpy(np.flatnonzero(past)).to(device)
    learner = torch.from_numpy(~past).to(device)
    versus_past = past_match & ~past

    steps, players = args.horizon, envs.players
    observations = torch.zeros((steps, players, observation_size()), dtype=torch.float16, device=device)
    views = torch.zeros((steps, *envs.views.shape), dtype=torch.float16, device=device)
    actions = torch.zeros((steps, players, len(head_sizes())), dtype=torch.long, device=device)
    old_log_probs, values, rewards, alive, done = (torch.zeros((steps, players), device=device) for _ in range(5))
    weights = torch.tensor(list(REWARDS.values()), device=device)
    temporary = torch.tensor([name in TEMPORARY for name in REWARDS], device=device)
    log = (args.out / "log.jsonl").open("a")
    start = time.monotonic()
    print(f"{players} players in {envs.matches} matches", flush=True)

    while (elapsed := time.monotonic() - start) < args.minutes * 60:
        rate = args.learning_rate * max(0.05, 1 - elapsed / (args.minutes * 60))
        for group in optimizer.param_groups:
            group["lr"] = rate
        fade = max(0.0, 1 - elapsed / (args.minutes * 60 * 0.7))
        current_weights = torch.where(temporary, weights * fade, weights)
        if iteration % args.snapshot_every == 0:
            pool.append(model.policy_state())
            # Keep the newest versions and a sample of the old ones.
            if len(pool) > 24:
                pool.pop(random.randrange(len(pool) - 8))
        rival.load_state_dict({k: v for k, v in random.choice(pool).items() if is_policy(k)}, strict=False)

        began = time.monotonic()
        totals = np.zeros(len(SIGNALS))
        past_captures = 0
        for t in range(steps):
            observations[t] = torch.from_numpy(envs.observations).to(device)
            views[t] = torch.from_numpy(envs.views).to(device)
            alive[t] = torch.from_numpy(envs.alive).to(device)
            with torch.no_grad(), mixed:
                x = observations[t].float()
                action, log_prob = model.act(x)
                values[t] = model.values(x, views[t].float())
                if len(past_rows):
                    action[past_rows] = rival.act(x[past_rows])[0]
            actions[t], old_log_probs[t] = action, log_prob
            envs.step(action.cpu().numpy())
            rewards[t] = torch.from_numpy(envs.signals).to(device) @ current_weights
            done[t] = torch.from_numpy(envs.done[envs.match]).to(device)
            totals += envs.signals[~past].sum(0)
            past_captures += envs.signals[versus_past, SIGNALS.index("flag_capture")].sum()
        collected = time.monotonic()

        with torch.no_grad(), mixed:
            following = model.values(
                torch.from_numpy(envs.observations).to(device), torch.from_numpy(envs.views).to(device)
            )
        advantages = torch.zeros_like(rewards)
        gain = torch.zeros(players, device=device)
        for t in reversed(range(steps)):
            # A match ends because time is up, so the value of the last state stands for the rest.
            after = torch.where(done[t] > 0, values[t], following)
            delta = rewards[t] + args.discount * after - values[t]
            gain = delta + args.discount * args.trace * (1 - done[t]) * gain
            advantages[t], following = gain, values[t]
        targets = advantages + values

        flat = lambda x: x.flatten(0, 1)  # noqa: E731
        keep = learner.repeat(steps)
        rows = keep.nonzero().squeeze(-1)
        data = [flat(x) for x in (observations, actions, old_log_probs, advantages, targets, alive, views)]
        playing = data[5].bool() & keep
        mean, std = data[3][playing].mean(), data[3][playing].std()
        sums = torch.zeros(4, device=device)
        batches = 0
        for _ in range(args.epochs):
            for index in rows[torch.randperm(len(rows), device=device)].split(args.batch):
                x, a, old, advantage, target, mask, view = (d[index] for d in data)
                x = x.float()
                with mixed:
                    heads = model.log_probs(x)
                    value = model.values(x, view.float())
                difference = chosen(heads, a) - old
                ratio = difference.exp()
                advantage = (advantage - mean) / (std + 1e-8)
                gains = torch.min(ratio * advantage, ratio.clamp(1 - args.clip, 1 + args.clip) * advantage)
                entropy = -sum((p.exp() * p).sum(-1) for p in heads)
                count = mask.sum().clamp(min=1)
                policy_loss = -(gains * mask).sum() / count
                entropy = (entropy * mask).sum() / count
                value_loss = nn.functional.smooth_l1_loss(value, target)
                loss = args.value_weight * value_loss
                # After a change, the critic learns alone at first, because its advice is still wrong.
                if not (args.weights_only and iteration - first_iteration < 10):
                    loss = loss + policy_loss - args.entropy * entropy
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                with torch.no_grad():
                    kl = ((ratio - 1 - difference) * mask).sum() / count
                    sums += torch.stack([entropy, value_loss, kl, ((ratio - 1).abs() > args.clip).float().mean()])
                batches += 1

        iteration += 1
        entropy, value_loss, kl, clipped = (sums / batches).tolist()
        finished = time.monotonic()
        # Rates are for each team and minute of game time.
        minutes = steps * FRAME_SKIP / TICKS_PER_SECOND / 60 * envs.matches
        record = {
            "iteration": iteration,
            "minutes": round((finished - start) / 60, 1),
            "samples_per_second": round(steps * players / (finished - began)),
            "collect_share": round((collected - began) / (finished - began), 2),
            "entropy": round(entropy, 3),
            "value_loss": round(value_loss, 4),
            "kl": round(kl, 4),
            "clipped": round(clipped, 3),
            "captures": round(float(totals[SIGNALS.index("flag_capture")]) / minutes / (2 - args.past_share), 3),
            "grabs": round(float(totals[SIGNALS.index("flag_grab")]) / minutes / (2 - args.past_share), 3),
            "kills": round(float(totals[SIGNALS.index("kill")]) / minutes / (2 - args.past_share), 2),
            "deaths": round(float(totals[SIGNALS.index("death")]) / minutes / (2 - args.past_share), 2),
            "boosts": round(float(totals[SIGNALS.index("boost")]) / minutes / (2 - args.past_share), 3),
            "captures_vs_past": round(float(past_captures) / minutes / max(args.past_share, 1e-6), 3),
        }
        log.write(json.dumps(record) + "\n")
        log.flush()
        if iteration % 10 == 0:
            print(json.dumps(record), flush=True)
        if iteration % args.save_every == 0:
            save(args.out, model, optimizer, pool, iteration)
    save(args.out, model, optimizer, pool, iteration)


def save(folder: Path, model, optimizer, pool, iteration: int) -> None:
    model.export(folder / "policy.npz")
    temporary = folder / "checkpoint.tmp"
    torch.save(
        {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "pool": pool, "iteration": iteration},
        temporary,
    )
    temporary.replace(folder / "checkpoint.pt")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("runs/train"))
    parser.add_argument("--resume", type=Path, help="checkpoint.pt of an earlier run")
    parser.add_argument("--weights-only", action="store_true", help="continue from --resume after a change of the network or rewards")
    parser.add_argument("--minutes", type=float, default=120)
    parser.add_argument("--maps", default="ctf1,ctf2,ctf3,ctf4,ctf5,ctf6,ctf7")
    parser.add_argument("--team-sizes", type=int, nargs="+", default=[2, 3, 4, 5])
    parser.add_argument("--matches", type=int, default=1200)
    parser.add_argument("--match-seconds", type=int, default=120)
    parser.add_argument("--threads", type=int, default=os.cpu_count())
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--horizon", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch", type=int, default=32768)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--discount", type=float, default=0.998)
    parser.add_argument("--trace", type=float, default=0.95)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--entropy", type=float, default=0.005)
    parser.add_argument("--value-weight", type=float, default=0.5)
    parser.add_argument("--past-share", type=float, default=0.2, help="share of matches against earlier versions")
    parser.add_argument("--snapshot-every", type=int, default=25)
    parser.add_argument("--save-every", type=int, default=25)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
