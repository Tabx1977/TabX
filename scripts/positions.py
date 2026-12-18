#!/usr/bin/env python3
"""Repeated positions in files of datagen records.

usage: scripts/positions.py count <records.bin>...
       scripts/positions.py split <records.bin> <training.bin> <unseen.bin> <seen.bin>

`count` prints for every file how many of its positions are different ones
and how many of its records are of a position that is there several times.
Games that start alike are played alike, so copies show how often the
generator played a game twice.

`split` writes the records of the first file whose position is in the
training file to <seen.bin> and the others to <unseen.bin>: what is left
of a held-out set once the positions a network was trained on are taken
out.

A position is the board and the side to move (a record holds no castling
rights or en passant square), compared by 64-bit hashes. A file of a
billion records takes about 9 GB of memory to count.
"""
import sys

import numpy as np

M1, M2, M3, M4 = (np.uint64(x) for x in (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0xD6E8FEB86659FD93))
CHUNK = 8_000_000


def hashes(raw):
    """A 64-bit hash of board and side to move for every 32-byte record of `raw`."""
    a = np.ascontiguousarray(raw[:, :24]).view("<u8")
    h = a[:, 0] * M1
    h ^= h >> np.uint64(29)
    h = (h + a[:, 1]) * M2
    h ^= h >> np.uint64(31)
    h = (h + a[:, 2]) * M3
    h ^= h >> np.uint64(30)
    h = (h + (raw[:, 31] & 1).astype(np.uint64)) * M4
    h ^= h >> np.uint64(32)
    return h


def chunks(path):
    with open(path, "rb") as f:
        while True:
            raw = np.frombuffer(f.read(32 * CHUNK), dtype=np.uint8).reshape(-1, 32)
            if not len(raw):
                return
            yield raw


def count(path):
    h = np.concatenate([hashes(raw) for raw in chunks(path)])
    n = len(h)
    h.sort()
    new = np.empty(n, dtype=bool)
    new[0] = True
    np.not_equal(h[1:], h[:-1], out=new[1:])
    starts = np.flatnonzero(new)
    counts = np.diff(np.append(starts, n))
    print(f"{path}: {n} records, {len(starts)} different positions ({100 * len(starts) / n:.1f}%); "
          f"records of a position that is there more than once {100 * counts[counts > 1].sum() / n:.1f}%, "
          f"three times or more {100 * counts[counts > 2].sum() / n:.1f}%, "
          f"ten times or more {100 * counts[counts > 9].sum() / n:.1f}%", flush=True)


def split(src, train, out_unseen, out_seen):
    raw = np.fromfile(src, dtype=np.uint8).reshape(-1, 32)
    h = hashes(raw)
    order = np.argsort(h, kind="stable")
    hs = h[order]
    found = np.zeros(len(hs), dtype=bool)
    for chunk in chunks(train):
        t = hashes(chunk)
        i = np.searchsorted(hs, t)
        i[i == len(hs)] = 0
        found[np.unique(i[hs[i] == t])] = True
    # Equal hashes sit side by side in `hs`; the first of them carries the mark.
    seen = np.empty(len(h), dtype=bool)
    seen[order] = found[np.searchsorted(hs, hs)]
    raw[~seen].tofile(out_unseen)
    raw[seen].tofile(out_seen)
    print(f"{src}: {len(raw)} records, {seen.sum()} ({100 * seen.mean():.1f}%) of a position that is in {train}, "
          f"{(~seen).sum()} not")


def main():
    args = sys.argv[1:]
    if len(args) >= 2 and args[0] == "count":
        for path in args[1:]:
            count(path)
    elif len(args) == 5 and args[0] == "split":
        split(*args[1:])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
