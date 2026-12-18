#!/usr/bin/env python3
"""Held-out loss of a layered network on datagen records.

usage: scripts/valloss_layered.py [--four | --eight | --sixteen] <net.bin> <heldout.bin> [max_positions]
                                  [--l1 N] [--l2 N]

The network is a file of `trainer/src/bin/layered.rs` (second and third
layer 16 and 32 wide unless given), with one set of first-layer weights
unless a layout of king buckets is given (the trainer's `--layout`, the
engine's TABX_NET_LAYOUT; the tables are those of `scripts/valloss.py`).
It is evaluated the way the engine does it: whole numbers in the first
layer, pairwise products rounded to 0..127, second-layer weights in 8 bits
with a step of its own for each output (as build.rs chooses it), the rest
in floating point. So the figures include what the quantisation costs, and
`evals` can serve as a reference for the engine's own evaluation.

Prints the same three errors as `scripts/valloss.py`.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import valloss as v


def quantise_rows(weights):
    """Second-layer weights [buckets, outputs, inputs] in 8 bits, each output with the
    finest step its largest weight allows, and what a sum is then worth: the same
    arithmetic, in double precision, as `quantise_row` in build.rs."""
    w = weights.astype(np.float64)
    largest = np.abs(w).max(axis=2, keepdims=True)
    scale = np.where(largest > 0, 127.0 / np.where(largest > 0, largest, 1.0), 1.0)
    steps = np.copysign(np.floor(np.abs(w * scale) + 0.5), w)
    unit = (512.0 / (255.0 * 255.0) / scale[:, :, 0]).astype(np.float32)
    return steps.astype(np.float32), unit


def load(path, l1, l2, in_buckets=1):
    """Returns hidden size, first layer (weights, bias), second layer (8-bit weights as
    floats, units, bias), third layer (weights, bias), output (weights, bias). The
    first layer's weights are 768 rows (inputs) per king bucket, bucket by bucket."""
    raw = np.fromfile(path, dtype=np.uint8)
    inputs = 768 * in_buckets
    # bytes = H * (inputs * 2 + 2 + 8 * l1 * 4) + tail
    tail = 8 * l1 * 4 + 8 * l2 * l1 * 4 + 8 * l2 * 4 + 8 * l2 * 4 + 8 * 4
    per_hidden = inputs * 2 + 2 + 8 * l1 * 4
    hidden = (raw.size - tail) // per_hidden
    while (hidden * per_hidden + tail + 63) // 64 * 64 != raw.size:
        hidden -= 1
        assert hidden > 0, "file size does not match the layout"
    at = 0

    def take(count, dtype):
        nonlocal at
        size = count * np.dtype(dtype).itemsize
        out = raw[at:at + size].view(dtype)
        at += size
        return out

    w0 = take(inputs * hidden, "<i2").reshape(inputs, hidden).astype(np.float32)
    b0 = take(hidden, "<i2").astype(np.float32)
    w1, unit = quantise_rows(take(8 * l1 * hidden, "<f4").reshape(8, l1, hidden))
    b1 = take(8 * l1, "<f4").reshape(8, l1)
    w2 = take(8 * l2 * l1, "<f4").reshape(8, l2, l1)
    b2 = take(8 * l2, "<f4").reshape(8, l2)
    w3 = take(8 * l2, "<f4").reshape(8, l2)
    b3 = take(8, "<f4")
    return hidden, w0, b0, w1, unit, b1, w2, b2, w3, b3


def products(net, records):
    """The pairwise products of both sides (the side to move's first), as the engine computes them."""
    hidden, w0, b0 = net[0], net[1], net[2]
    in_buckets = w0.shape[0] // 768
    if in_buckets > 1 and len(records) > 10_000 // in_buckets:
        # The input matrices grow with the buckets: keep them as small as with one.
        step = 10_000 // in_buckets
        return np.concatenate([products(net, records[at:at + step]) for at in range(0, len(records), step)])
    half = hidden // 2
    parts = []
    for x in v.features(records, True, in_buckets):
        a = np.clip(x @ w0 + b0, 0, 255).astype(np.int64)
        parts.append((a[:, :half] * a[:, half:] + 256) >> 9)
    return np.concatenate(parts, axis=1)


def evals(net, data):
    """The network's evaluations in centipawns (scale 400), before the engine cuts off the fraction."""
    hidden, w0, b0, w1, unit, b1, w2, b2, w3, b3 = net
    out = []
    for start in range(0, len(data), 10_000):
        chunk = data[start:start + 10_000]
        p = products(net, chunk).astype(np.float32)
        bucket = (np.unpackbits(chunk["occ"], axis=1).sum(axis=1) - 2) // 4
        # Whole numbers below 2^24, so the float sums are exact.
        z1 = np.einsum("ni,nji->nj", p, w1[bucket]) * unit[bucket] + b1[bucket]
        h1 = np.clip(z1, 0, 1) ** 2
        z2 = np.einsum("ni,nji->nj", h1, w2[bucket]) + b2[bucket]
        h2 = np.clip(z2, 0, 1) ** 2
        out.append((h2 * w3[bucket]).sum(axis=1) + b3[bucket])
    return np.concatenate(out) * v.SCALE


if __name__ == "__main__":
    opts = {"--l1": 16, "--l2": 32}
    args = sys.argv[1:]
    in_buckets = v.take_layout(args)
    for key in list(opts):
        if key in args:
            i = args.index(key)
            opts[key] = int(args[i + 1])
            del args[i:i + 2]
    net = load(args[0], opts["--l1"], opts["--l2"], in_buckets)
    data = np.fromfile(args[1], dtype=v.REC)[:int(args[2]) if len(args) > 2 else 400_000]
    pred = 1 / (1 + np.exp(-evals(net, data) / v.SCALE))
    result = data["result"].astype(np.float32) / 2
    score = 1 / (1 + np.exp(-data["score"].astype(np.float32) / v.SCALE))
    print(f"{args[0]}: hidden {net[0]}, {len(data)} positions | mse vs result {np.mean((pred - result) ** 2):.5f} | "
          f"vs score {np.mean((pred - score) ** 2):.5f} | vs blend {np.mean((pred - (result + score) / 2) ** 2):.5f}")
