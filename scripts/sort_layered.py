#!/usr/bin/env python3
"""Reorders the hidden units of a layered network so that it evaluates faster.

usage: scripts/sort_layered.py [--four | --eight | --sixteen] <net.bin> <records.bin> <out.bin>
                               [--l1 N] [--l2 N]

A network with king buckets needs its layout, as for `scripts/valloss_layered.py`.

The engine's second layer takes its inputs, the pairwise products of the
first layer, in groups of four and skips a group that is all zero. How many
groups it can skip depends on which products share a group: a product that
is almost always there spoils the group for three that are rarely there.
This puts the products in the order of how often they are not zero on the
positions of `records.bin` (datagen records), so the busy ones share
groups and the quiet ones do too.

A product is one unit of the first half of the hidden layer times one of
the second half, so the two move together, as do their weights in the
first layer (for every input of every king bucket, and the bias) and in the
second layer for both sides. The network computes exactly what it did
before: the engine's evaluations and bench do not change, only its speed.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import valloss as v
import valloss_layered as vl

POSITIONS = 100_000


def activity(net, data):
    """For each pair, the share of (position, side) cases in which its product is not zero."""
    half = net[0] // 2
    count = np.zeros(half)
    for start in range(0, len(data), 10_000):
        p = vl.products(net, data[start:start + 10_000]) > 0
        count += p[:, :half].sum(axis=0) + p[:, half:].sum(axis=0)
    return count / (2 * len(data))


def live_groups(net, data, order):
    """Mean number of groups of four that are not all zero in a position, with the pairs in `order`."""
    half = net[0] // 2
    units = np.concatenate([order, half + order])
    total = 0
    for start in range(0, len(data), 10_000):
        p = vl.products(net, data[start:start + 10_000])[:, units]
        total += p.reshape(len(p), -1, 4).any(axis=2).sum()
    return total / len(data)


def main():
    opts = {"--l1": 16, "--l2": 32}
    args = sys.argv[1:]
    in_buckets = v.take_layout(args)
    for key in list(opts):
        if key in args:
            i = args.index(key)
            opts[key] = int(args[i + 1])
            del args[i:i + 2]
    if len(args) != 3:
        sys.exit(__doc__)
    net_path, data_path, out_path = args
    l1 = opts["--l1"]
    net = vl.load(net_path, l1, opts["--l2"], in_buckets)
    hidden = net[0]
    half = hidden // 2
    data = np.fromfile(data_path, dtype=v.REC)
    rng = np.random.default_rng(1)
    data = data[rng.choice(len(data), min(POSITIONS, len(data)), replace=False)]
    # The order is found on one half of the positions and judged on the other.
    fit, check = data[: len(data) // 2], data[len(data) // 2:]
    share = activity(net, fit)
    order = np.argsort(-share, kind="stable")
    before = live_groups(net, check, np.arange(half))
    after = live_groups(net, check, order)
    print(f"{net_path}: hidden {hidden}, {100 * share.mean():.1f}% of the products not zero; "
          f"live groups a position (of {hidden // 4}): {before:.1f} as trained, {after:.1f} reordered")

    raw = np.fromfile(net_path, dtype=np.uint8)
    out = raw.copy()
    units = np.concatenate([order, half + order])          # both halves of the hidden layer alike
    rows = 768 * in_buckets + 1                             # 768 inputs per king bucket, and the bias
    first = raw[: 2 * rows * hidden].view("<i2").reshape(rows, hidden)
    out[: 2 * rows * hidden] = first[:, units].reshape(-1).view(np.uint8)
    at = 2 * rows * hidden
    size = 4 * 8 * l1 * hidden
    second = raw[at: at + size].view("<f4").reshape(8 * l1, hidden)      # the side to move's products, then the other's
    out[at: at + size] = second[:, units].reshape(-1).view(np.uint8)
    out.tofile(out_path)

    same = vl.load(out_path, l1, opts["--l2"], in_buckets)
    sample = check[:2000]
    assert np.array_equal(vl.evals(net, sample), vl.evals(same, sample)), "the reordered network evaluates differently"
    print(f"wrote {out_path}; evaluations unchanged on {len(sample)} positions")


if __name__ == "__main__":
    main()
