#!/usr/bin/env python3
"""What the saved games of a spar say about how the engine's points were lost.

usage: scripts/spar_games.py [--scores 3,4.5,6] [--detail] <games.pgn>...

`scripts/spar.sh` saves its games with each side's score for every move
(`OUT=dir`). For every file this prints one line: the engine's result, and
for each score in `--scores` (pawns, 3 by default) in how many games its own
score reached it and how many of those it then failed to win. With
`--detail` it adds how the lost games were lost, where the draws had stood,
how the games that came down to few pieces ended, and how the scores stand
against the results by the number of pieces on the board.

The engine is the player that is not called "stockfish". Piece counts are
followed through the captures in the move text. A loss is called sudden if
the engine's score was at least -0.5 two of its moves before it first fell
to -1.5 or lower.
"""
import math
import re
import sys

TOKEN = re.compile(r"\{([^}]*)\}|(\d+\.+)|([^\s{}]+)")
START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


def games(path):
    """Yields (engine's result, [(pieces before its move, its score in pawns)], pieces at the end)."""
    text = open(path, encoding="utf-8", errors="replace").read()
    for block in text.split("[Event ")[1:]:
        head, _, moves = block.partition("\n\n")
        tags = dict(re.findall(r'\[(\w+) "([^"]*)"\]', "[Event " + head))
        result = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}.get(tags.get("Result"))
        if result is None:
            continue
        white = tags.get("White", "").lower() != "stockfish"
        fen = tags.get("FEN", START)
        pieces = sum(c.isalpha() for c in fen.split()[0])
        white_to_move = fen.split()[1] == "w"
        rows, last = [], None
        for comment, _number, san in TOKEN.findall(moves):
            if san:
                if san in ("1-0", "0-1", "1/2-1/2", "*"):
                    break
                last = (white_to_move == white, pieces)
                if "x" in san:
                    pieces -= 1
                white_to_move = not white_to_move
            elif comment and last is not None:
                mine, before = last
                last = None
                found = re.match(r"([+-]?)(M?)([\d.]+)", comment.strip())
                if mine and found:
                    sign = -1 if found.group(1) == "-" else 1
                    rows.append((before, sign * (100.0 if found.group(2) else float(found.group(3)))))
        yield (result if white else 1 - result), rows, pieces


def share(part, whole):
    return f"{100 * part / whole:.1f}%" if whole else "-"


def bucket(pieces):
    return (min(max(pieces, 2), 32) - 2) // 4


def report(path, scores, detail):
    played = list(games(path))
    if not played:
        print(f"{path}: no finished games")
        return
    total = len(played)
    wins = sum(result == 1 for result, _, _ in played)
    draws = sum(result == 0.5 for result, _, _ in played)
    losses = total - wins - draws
    best = [max((score for _, score in rows), default=0.0) for _, rows, _ in played]
    worst = [min((score for _, score in rows), default=0.0) for _, rows, _ in played]
    line = f"{path}: {total} games, {share(wins + draws / 2, total)} ({wins} / {losses} / {draws})"
    for score in scores:
        reached = [result for (result, _, _), top in zip(played, best) if top >= score]
        line += f" | reached +{score:g}: {len(reached)}, not won {share(sum(r < 1 for r in reached), len(reached))}"
    print(line)
    if not detail:
        return

    sudden = gradual = led = 0
    for result, rows, _ in played:
        if result != 0:
            continue
        values = [score for _, score in rows]
        fell = next((i for i, score in enumerate(values) if score <= -1.5), None)
        if fell is None:
            continue
        if values[max(fell - 2, 0)] >= -0.5:
            sudden += 1
        else:
            gradual += 1
        led += max(values[:fell], default=0.0) >= 1.0
    print(f"  losses: {sudden} sudden, {gradual} gradual, {losses - sudden - gradual} without a score of -1.5; "
          f"{led} after the engine's score had been +1.0 or more")
    drawn = [(top, low) for (result, _, _), top, low in zip(played, best, worst) if result == 0.5]
    print(f"  draws: {sum(top >= 3 for top, _ in drawn)} after +3.0 or more, "
          f"{sum(1 <= top < 3 for top, _ in drawn)} after +1.0 to +3.0, "
          f"{sum(low <= -3 for _, low in drawn)} after -3.0 or less, "
          f"{sum(-3 < low <= -1 for _, low in drawn)} after -1.0 to -3.0")
    few = [result for result, _, pieces in played if pieces <= 5]
    print(f"  ended with five pieces or fewer: {len(few)} games, {share(sum(few), len(few))}")
    print("  the engine's score at its moves against the final result, by pieces on the board:")
    print("    pieces   moves   squared error   result at +1 to +3   at -3 to -1")
    for b in range(8):
        rows = [(score, result) for result, moves, _ in played for pieces, score in moves if bucket(pieces) == b]
        if len(rows) < 500:
            continue
        error = sum((1 / (1 + math.exp(-score / 4)) - result) ** 2 for score, result in rows) / len(rows)
        up = [result for score, result in rows if 1 <= score < 3]
        down = [result for score, result in rows if -3 < score <= -1]
        mean = lambda xs: f"{sum(xs) / len(xs):.3f}" if len(xs) >= 50 else "  -  "
        print(f"    {2 + 4 * b:2d}-{min(5 + 4 * b, 32):2d}  {len(rows):6d}   {error:.4f}          {mean(up)}                {mean(down)}")


def main():
    args = sys.argv[1:]
    scores, detail, paths = [3.0], False, []
    while args:
        arg = args.pop(0)
        if arg == "--scores" and args:
            scores = [float(x) for x in args.pop(0).split(",")]
        elif arg == "--detail":
            detail = True
        elif arg.startswith("--"):
            sys.exit(__doc__)
        else:
            paths.append(arg)
    if not paths:
        sys.exit(__doc__)
    for path in paths:
        report(path, scores, detail)


if __name__ == "__main__":
    main()
