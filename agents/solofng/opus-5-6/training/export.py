"""Writes the weights of a policy for the agent: python export.py <policy.npy> <weights.npz>"""

import sys

import numpy as np

NAMES = "patch own enemy1 enemy2 query key trunk1 trunk2 logits pointer".split()


# Inputs and outputs of each layer, as in actor.h.
SHAPES = (
    [(1244, 128), (260, 192), (46, 64), (64, 64), (192, 64), (64, 64)]
    + [(320, 256), (256, 256), (256, 43), (256, 64)]
)


def split(flat: np.ndarray) -> dict[str, np.ndarray]:
    out, position = {}, 0
    for name, (inputs, outputs) in zip(NAMES, SHAPES):
        out[f"{name}_weight"] = flat[position : position + inputs * outputs].reshape(inputs, outputs)
        position += inputs * outputs
        out[f"{name}_bias"] = flat[position : position + outputs]
        position += outputs
    assert position == len(flat)
    return out


if __name__ == "__main__":
    np.savez(sys.argv[2], **split(np.load(sys.argv[1]).astype(np.float32)))
