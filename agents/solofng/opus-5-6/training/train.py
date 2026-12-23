"""Trains the policy with proximal policy optimization and self-play.

    python train.py <data folder of make_maps.py> <run folder> --library <librollout.so>
"""

import argparse
import json
import signal
import time
from pathlib import Path

import numpy as np
import torch
from network import MAX_ENEMIES, Patches, Policy, Value, evaluate
from workers import Settings, Workers, map_names

from arena.solofng import Map


def parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=19)
    parser.add_argument("--steps", type=int, default=8000, help="decisions of each worker for each update")
    parser.add_argument("--minutes", type=float, default=18.5, help="the training stops after this time")
    parser.add_argument("--batch", type=int, default=16384)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--final-learning-rate", type=float, default=5e-5)
    parser.add_argument("--entropy", type=float, default=0.01)
    parser.add_argument("--final-entropy", type=float, default=0.001)
    parser.add_argument("--gamma", type=float, default=0.998, help="for each tick")
    parser.add_argument("--lam", type=float, default=0.95)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--others", type=float, default=0.7)
    parser.add_argument("--carry", type=float, default=2.0, help="first value of the reward that ends at --carry-until")
    parser.add_argument("--carry-until", type=float, default=0.5, help="as a part of the training time")
    parser.add_argument("--home-share", type=float, default=0.2, help="share of matches on maps named *solofng*")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--seed", type=int, default=1)
    return parser.parse_args()


class Trainer:
    def __init__(self, args):
        self.args = args
        self.begin = time.time()
        self.names = [n for n in map_names(args.data) if not n.startswith("check")]
        home = np.array(["solofng" in n for n in self.names])
        weights = np.where(home, args.home_share / max(home.sum(), 1), (1 - args.home_share) / (~home).sum())
        maps = [Map(name).tiles for name in self.names]
        self.workers = Workers(
            args.library.resolve(), args.data.resolve(), self.names, weights, args.workers, args.steps, args.seed
        )
        sizes = self.workers.sizes
        self.patches = Patches(maps).cuda()
        self.policy = Policy(sizes.patch, sizes.own, sizes.enemy).cuda()
        self.value = Value(sizes.patch, sizes.own, sizes.enemy).cuda()
        assert len(self.policy.flat()) == sizes.weights
        self.parameters = [*self.policy.parameters(), *self.value.parameters()]
        self.optimizer = torch.optim.Adam(self.parameters, args.learning_rate, eps=1e-5, fused=True)
        self.iteration = 0
        self.old = []  # weights of older policies
        self.versions = [None] * sizes.actors
        self.random = np.random.default_rng(args.seed)
        if args.resume:
            state = torch.load(args.resume, map_location="cuda", weights_only=False)
            self.policy.load_state_dict(state["policy"])
            self.value.load_state_dict(state["value"])
            self.optimizer.load_state_dict(state["optimizer"])
            self.iteration, self.old = state["iteration"], state["old"]
            self.begin -= 60 * state["minutes"]
        args.run.mkdir(parents=True, exist_ok=True)
        self.log = (args.run / "log.jsonl").open("a")

    @property
    def minutes(self) -> float:
        """Training time, also from before a restart."""
        return (time.time() - self.begin) / 60

    @property
    def progress(self) -> float:
        return min(1.0, self.minutes / self.args.minutes)

    def settings(self) -> Settings:
        args = self.args
        return Settings(
            gamma=args.gamma,
            others_weight=args.others,
            carry_reward=args.carry * max(0.0, 1 - self.progress / args.carry_until),
            old_share=0.15,
            scripted_share=0.1,
            temperature=1.0,
            num_old=min(len(self.old), len(self.versions) - 1),
            min_ticks=1000,
            max_ticks=4500,
        )

    def publish(self) -> None:
        """Gives the current policy, and some older ones, to the workers."""
        weights = self.policy.flat()
        self.workers.weights[0] = weights
        self.versions[0] = self.iteration
        if self.iteration % 25 == 0:
            self.old.append(weights)
            if len(self.old) > 60:  # keep the newest ones, and fewer of the first ones
                del self.old[int(self.random.integers(0, 40))]
        if self.iteration % 10 == 0:
            slots = min(len(self.old), len(self.versions) - 1)
            for slot, index in enumerate(self.random.choice(len(self.old), slots, replace=False)):
                self.workers.weights[slot + 1] = self.old[index]
                self.versions[slot + 1] = self.iteration

    def load(self, parts) -> dict[str, torch.Tensor]:
        data = {name: torch.from_numpy(np.concatenate([p[name] for p in parts])).cuda() for name in parts[0]}
        bits = torch.arange(MAX_ENEMIES, device="cuda")
        for name in ("alive", "hookable"):
            data[name] = (data[name].int()[:, None] >> bits & 1).bool()
        data["used"] = (data["used"].int()[:, None] >> torch.arange(6, device="cuda") & 1).bool()
        data["actions"] = data["actions"].long()
        data["patch"] = self.patches(data.pop("map").long(), data.pop("tile").long())
        return data

    def advantages(self, data, parts) -> None:
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            values = []
            for start in range(0, len(data["patch"]), 1 << 16):
                d = {name: array[start : start + (1 << 16)] for name, array in data.items()}
                values.append(self.value(d["patch"].float(), d["own"], d["enemies"], d["alive"]).float())
        values = torch.cat(values).cpu().numpy()
        advantages = np.zeros_like(values)
        offset = 0
        for part in parts:
            count = len(part["tile"])
            part_values = values[offset : offset + count]
            reward = part["reward"] * self.REWARD_SCALE
            self.workers.library.rollout_advantages(
                count,
                part_values.ctypes.data,
                reward.ctypes.data,
                part["discount"].ctypes.data,
                part["last"].ctypes.data,
                self.args.lam,
                advantages[offset:].ctypes.data,
            )
            offset += count
        data["advantage"] = torch.from_numpy(advantages).cuda()
        data["target"] = data["advantage"] + torch.from_numpy(values).cuda()

    REWARD_SCALE = 0.3

    def update(self, data) -> dict[str, float]:
        args = self.args
        rate = args.learning_rate + (args.final_learning_rate - args.learning_rate) * self.progress
        entropy_weight = args.entropy + (args.final_entropy - args.entropy) * self.progress
        for group in self.optimizer.param_groups:
            group["lr"] = rate
        steps = torch.nonzero(data["last"] == 0)[:, 0]
        advantage = data["advantage"][steps]
        mean, deviation = advantage.mean(), advantage.std() + 1e-6
        sums = torch.zeros(6, device="cuda")
        count = 0
        for _ in range(args.epochs):
            order = steps[torch.randperm(len(steps), device="cuda")]
            for rows in order.split(args.batch):
                if len(rows) < args.batch // 2:
                    continue
                d = {name: array[rows] for name, array in data.items()}
                with torch.autocast("cuda", torch.bfloat16):
                    patch = d["patch"].float()
                    logits = self.policy(patch, d["own"], d["enemies"], d["alive"], d["hookable"])
                    values = self.value(patch, d["own"], d["enemies"], d["alive"]).float()
                log_prob, entropy = evaluate(logits, d["actions"], d["used"])
                change = log_prob - d["log_prob"]
                ratio = change.exp()
                scaled = (d["advantage"] - mean) / deviation
                gain = torch.min(ratio * scaled, ratio.clamp(1 - args.clip, 1 + args.clip) * scaled).mean()
                value_loss = (values - d["target"]).square().mean()
                loss = -gain - entropy_weight * entropy.mean() + 0.5 * value_loss
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(self.parameters, 0.5)
                self.optimizer.step()
                with torch.no_grad():
                    kl = (ratio - 1 - change).mean()
                    clipped = ((ratio - 1).abs() > args.clip).float().mean()
                    sums += torch.stack([entropy.mean(), value_loss, kl, clipped, norm, ratio.mean()])
                count += 1
        explained = 1 - (data["advantage"][steps].var() / data["target"][steps].var())
        names = "entropy value_loss kl clipped norm ratio".split()
        return dict(zip(names, (sums / count).tolist())) | {"explained": explained.item(), "steps": len(steps)}

    def save(self) -> None:
        state = {
            "policy": self.policy.state_dict(),
            "value": self.value.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "iteration": self.iteration,
            "minutes": self.minutes,
            "old": self.old,
        }
        torch.save(state, self.args.run / "checkpoint.tmp")
        (self.args.run / "checkpoint.tmp").replace(self.args.run / "checkpoint.pt")
        np.save(self.args.run / f"policy{self.iteration:06}.npy", self.policy.flat())

    def report(self, stats, result, seconds) -> None:
        minutes = stats["learner_ticks"] / 3000  # of all learning players together
        line = {
            "iteration": self.iteration,
            "minutes": round(self.minutes, 2),
            "seconds": round(seconds, 2),
            "score": stats["score"] / minutes,
            "kills": stats["kills"] / minutes,
            "deaths": stats["deaths"] / minutes,
            "frozen": stats["frozen_ticks"] / stats["learner_ticks"],
            "bounces": stats["bounces"] / minutes,
            "bounce_hits": stats["bounce_hits"] / max(stats["bounces"], 1),
            "behind_scripted": stats["scripted_place"] / max(stats["scripted_matches"], 1),
            "behind_old": stats["old_place"] / max(stats["old_matches"], 1),
        } | result
        self.log.write(json.dumps(line) + "\n")
        self.log.flush()
        if self.iteration % 10 == 0:
            print(" ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in line.items()), flush=True)

    def run(self) -> None:
        stopping = []
        signal.signal(signal.SIGTERM, lambda *_: stopping.append(True))
        slot = 0
        self.publish()
        self.workers.start(slot, list(self.versions), self.settings())
        while self.progress < 1 and not stopping:
            start = time.time()
            parts, stats = self.workers.finish(slot)
            # The workers play the next matches during the update, with the policy from before the update.
            self.publish()
            self.workers.start(1 - slot, list(self.versions), self.settings())
            data = self.load(parts)
            self.advantages(data, parts)
            result = self.update(data)
            self.iteration += 1
            slot = 1 - slot
            self.report(stats, result, time.time() - start)
            if self.iteration % 100 == 0:
                self.save()
        self.workers.finish(slot)
        self.save()


if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")
    trainer = Trainer(parse())
    try:
        trainer.run()
    finally:
        trainer.workers.close()
