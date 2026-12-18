#!/usr/bin/env python3
"""Fits a network's `.norm` table (see build.rs) to games.

usage: scripts/norm_table.py <games.pgn>... > nets/NAME.norm

The games must carry each side's score after every move in the trainer's
centipawns, which is what an engine built without a `.norm` file (or with
`TABX_EVAL_NORM=none`) reports, and their results must be trustworthy:
played out, or ended by a resign rule that both sides' scores agreed on.

For every number of pieces on the board, followed through the captures in
the move text, this finds the score at which the side ahead went on to win
half the games, and puts a parabola through those numbers, each weighted
by the moves behind it. The table is the parabola from six pieces up, flat
below, and never rises with more pieces (past its lowest point it stays
there). How large the numbers come out depends on how deep the games
were searched: deeper games are won from smaller scores, so fit to games at
the time control the engine is to be judged at.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adjudication

WINDOW = 0.3          # a score counts towards the win rate at x if it is within this share of x
LOWEST = 6            # fewest pieces the parabola is fitted to


def crossing(scores, wins):
    """The score at which half the games are won by the side ahead, or None."""
    order = np.argsort(scores)
    scores, wins = scores[order], wins[order]
    total = np.concatenate([[0.0], np.cumsum(wins)])
    last = None
    for x in np.arange(20.0, 1500.0, 5.0):
        lo, hi = np.searchsorted(scores, [x * (1 - WINDOW), x * (1 + WINDOW)])
        if hi - lo < 200:
            last = None
            continue
        rate = (total[hi] - total[lo]) / (hi - lo)
        if rate >= 0.5:
            if last is None:
                return None
            x0, r0 = last
            return x0 + (0.5 - r0) / (rate - r0) * (x - x0)
        last = (x, rate)
    return None


def main():
    paths = sys.argv[1:]
    if not paths or paths[0].startswith("-"):
        sys.exit(__doc__)
    rows, games = [], 0
    for path in paths:
        for result, moves in adjudication.games(path):
            games += 1
            for _number, pieces, score, white in moves:
                if abs(score) >= 100000:
                    continue
                mover = result if white else 1 - result
                rows.append((pieces, abs(score), (mover == 1.0) if score >= 0 else (mover == 0.0)))
    data = np.array(rows, dtype=float)
    points = []
    for pieces in range(LOWEST, 33):
        m = data[:, 0] == pieces
        x = crossing(data[m, 1], data[m, 2]) if m.sum() >= 2000 else None
        if x is not None:
            points.append((pieces, x, m.sum()))
    if len(points) < 8:
        sys.exit(f"too few games: a score at which half are won for only {len(points)} piece counts")
    n, x, w = (np.array(c, dtype=float) for c in zip(*points))
    curve = np.polyfit(n, x, 2, w=np.sqrt(w))
    table = [max(int(round(np.polyval(curve, max(pieces, LOWEST)))), 1) for pieces in range(2, 33)]
    for i in range(1, len(table)):
        table[i] = min(table[i], table[i - 1])
    print("# The trainer's centipawns at which the side ahead wins half its games, for")
    print("# 2, 3, ..., 32 pieces on the board: what the engine reports as 100.")
    print(f"# Fitted by scripts/norm_table.py to {games} games, {len(data)} scored moves:")
    print("# pieces: half won at (fitted)")
    for pieces, value, _ in points:
        print(f"#   {int(pieces):2d}: {value:5.0f} ({table[int(pieces) - 2]})")
    for start in range(0, 31, 16):
        print(", ".join(str(t) for t in table[start:start + 16]) + ("," if start == 0 else ""))


if __name__ == "__main__":
    main()
