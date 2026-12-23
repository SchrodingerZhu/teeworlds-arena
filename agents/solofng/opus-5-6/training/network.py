"""The policy and the value network for PyTorch. actor.h has the same policy for the rollouts."""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

NEAR_X, NEAR_Y, FAR_X, FAR_Y = 6, 5, 7, 6
MARGIN = 2 * FAR_X + 2
MAX_ENEMIES = 15
HEADS = (3, 2, 2, 2, 2, 32 + MAX_ENEMIES)
SPIKE_POINTS = {4: 3, 5: 6, 6: 8, 7: 10, 8: 5}


class Patches(nn.Module):
    """Looks up the tiles around a player. The maps stay on the GPU."""

    def __init__(self, maps: list[np.ndarray]):
        super().__init__()
        channels = np.zeros((9, 4), np.float32)
        channels[1, 0] = channels[3, 1] = channels[2, 2] = 1
        for tile, points in SPIKE_POINTS.items():
            channels[tile, 3] = points / 5
        height = max(m.shape[0] for m in maps) + 2 * MARGIN
        width = max(m.shape[1] for m in maps) + 2 * MARGIN
        near = np.zeros((len(maps), height, width, 4), np.float16)
        for index, tiles in enumerate(maps):
            padded = np.pad(tiles, MARGIN, mode="edge")
            near[index, : padded.shape[0], : padded.shape[1]] = channels[padded]
        near = torch.from_numpy(near)
        far = near.clone().float()
        far = far + far.roll(-1, 2)
        far = (far + far.roll(-1, 1)) / 4
        self.register_buffer("near", near.view(-1, 4), persistent=False)
        self.register_buffer("far", far.half().view(-1, 4), persistent=False)
        self.register_buffer("widths", torch.tensor([m.shape[1] for m in maps]), persistent=False)
        self.height, self.width = height, width
        y, x = np.mgrid[-NEAR_Y : NEAR_Y + 1, -NEAR_X : NEAR_X + 1]
        self.register_buffer("near_steps", torch.from_numpy((y * width + x).ravel()), persistent=False)
        y, x = np.mgrid[-FAR_Y:FAR_Y, -FAR_X:FAR_X]
        self.register_buffer("far_steps", torch.from_numpy((2 * y * width + 2 * x).ravel()), persistent=False)

    def forward(self, map_index, tile):
        map_width = self.widths[map_index]
        y, x = tile // map_width + MARGIN, tile % map_width + MARGIN
        base = (map_index * self.height + y) * self.width + x
        near = self.near[base[:, None] + self.near_steps]
        far = self.far[base[:, None] + self.far_steps]
        return torch.cat([near.flatten(1), far.flatten(1)], 1)


def dot(one, many):
    """Product of a vector with each enemy. Batched matrix products need ldconfig here, which NixOS does not have."""
    return (one[:, None] * many).sum(2)


class Body(nn.Module):
    """Tiles, the state of the player, and all enemies become one vector."""

    def __init__(self, patch_size, self_features, enemy_features, patch_units, self_units, enemy_units, trunk_units):
        super().__init__()
        self.patch = nn.Linear(patch_size, patch_units)
        self.own = nn.Linear(self_features + patch_units, self_units)
        self.enemy1 = nn.Linear(enemy_features, enemy_units)
        self.enemy2 = nn.Linear(enemy_units, enemy_units)
        self.query = nn.Linear(self_units, enemy_units)
        self.key = nn.Linear(enemy_units, enemy_units)
        self.trunk1 = nn.Linear(self_units + 2 * enemy_units, trunk_units)
        self.trunk2 = nn.Linear(trunk_units, trunk_units)
        for layer in self.children():
            nn.init.orthogonal_(layer.weight, 2**0.5)
            nn.init.zeros_(layer.bias)

    def forward(self, patch, own, enemies, alive):
        s = F.relu(self.own(torch.cat([own, F.relu(self.patch(patch))], 1)))
        e = F.relu(self.enemy2(F.relu(self.enemy1(enemies)))) * alive[..., None]
        scores = dot(self.query(s), self.key(e)) / 8
        weights = torch.softmax(scores.masked_fill(~alive, -1e9), 1) * alive
        mean = (weights[..., None] * e).sum(1)
        h = torch.cat([s, mean, e.amax(1)], 1)
        return F.relu(self.trunk2(F.relu(self.trunk1(h)))), e


class Policy(nn.Module):
    def __init__(self, patch_size, self_features, enemy_features):
        super().__init__()
        self.body = Body(patch_size, self_features, enemy_features, 128, 192, 64, 256)
        self.logits = nn.Linear(256, sum(HEADS) - MAX_ENEMIES)
        self.pointer = nn.Linear(256, 64)
        for layer in (self.logits, self.pointer):
            nn.init.orthogonal_(layer.weight, 0.01)
            nn.init.zeros_(layer.bias)

    def forward(self, patch, own, enemies, alive, hookable):
        h, e = self.body(patch, own, enemies, alive)
        pointer = dot(self.pointer(h), e) / 8
        return torch.cat([self.logits(h), pointer.masked_fill(~hookable, -1e9)], 1)

    def flat(self) -> np.ndarray:
        """All weights in the order of actor.h."""
        body = self.body
        layers = [body.patch, body.own, body.enemy1, body.enemy2, body.query, body.key, body.trunk1, body.trunk2]
        parts = []
        for layer in (*layers, self.logits, self.pointer):
            parts += [layer.weight.detach().T.reshape(-1), layer.bias.detach()]
        return torch.cat(parts).float().cpu().numpy()


class Value(nn.Module):
    def __init__(self, patch_size, self_features, enemy_features):
        super().__init__()
        self.body = Body(patch_size, self_features, enemy_features, 128, 256, 96, 384)
        self.out = nn.Linear(384, 1)
        nn.init.zeros_(self.out.weight)

    def forward(self, patch, own, enemies, alive):
        return self.out(self.body(patch, own, enemies, alive)[0])[:, 0]


def evaluate(logits, actions, used):
    """Log probability and entropy of the heads that had an effect."""
    log_prob = entropy = 0
    for head, part in enumerate(logits.float().split(HEADS, 1)):
        log_p = F.log_softmax(part, 1)
        mask = used[:, head]
        log_prob = log_prob + log_p.gather(1, actions[:, head : head + 1])[:, 0] * mask
        entropy = entropy - (log_p.exp() * log_p).sum(1) * mask
    return log_prob, entropy
