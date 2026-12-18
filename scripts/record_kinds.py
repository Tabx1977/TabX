#!/usr/bin/env python3
"""How far a network's evaluation is from the search score, by kind of record.

usage: scripts/record_kinds.py <net.bin> <records.bin>

The network is the mirrored layout with one set of input weights and 8
output buckets. The records are datagen records with their marks: positions
of games, positions of side-line games (`--side-lines`) and probes
(`--probes`, `tabx probes`). For each kind, and for bands of the search
score, this prints the squared error of the win probability, the mean
error in centipawns and the correlation between evaluation and score. A
kind of position the network judges much worse than the positions of games
is one it has something to learn from.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import valloss as v


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    net, path = sys.argv[1], sys.argv[2]
    _hidden, w0, b0, w1, b1 = v.load_net(net, True, 1)
    data = np.fromfile(path, dtype=v.REC)
    preds = []
    for start in range(0, len(data), 10_000):
        chunk = data[start:start + 10_000]
        stm, ntm = v.features(chunk, True, 1)
        a = np.clip(stm @ w0 + b0, 0, v.QA)
        b = np.clip(ntm @ w0 + b0, 0, v.QA)
        bucket = (np.unpackbits(chunk["occ"], axis=1).sum(axis=1) - 2) // 4
        out = np.einsum("ij,ij->i", np.concatenate([a * a, b * b], axis=1), w1[bucket]) / v.QA + b1[bucket]
        preds.append(out * v.SCALE / (v.QA * v.QB))
    cp = np.concatenate(preds)
    score = data["score"].astype(np.float64)
    marks = data["extra"][:, 2]
    probe, side = (marks >> 3) & 1 == 1, (marks >> 2) & 1 == 1
    kinds = (("game", ~probe & ~side), ("side-line game", ~probe & side), ("probe", probe))
    sig = lambda x: 1 / (1 + np.exp(-x / v.SCALE))
    print(f"{os.path.basename(net)} on {len(data)} records: " + ", ".join(f"{name} {mask.mean():.1%}" for name, mask in kinds))
    print("band of |search score|   kind             n      mse(prob)   mean |cp error|   corr")
    for lo, hi in [(0, 100), (100, 300), (300, 1000), (0, 1000), (0, 100000)]:
        for name, kind in kinds:
            m = kind & (np.abs(score) >= lo) & (np.abs(score) < hi)
            if m.sum() < 200:
                continue
            print(f"  {lo:5d}-{hi:<7d}       {name:15s} {m.sum():6d}   {((sig(cp[m]) - sig(score[m])) ** 2).mean():.5f}    "
                  f"{np.abs(cp[m] - score[m]).mean():7.1f}        {np.corrcoef(cp[m], score[m])[0, 1]:.3f}")


if __name__ == "__main__":
    main()
