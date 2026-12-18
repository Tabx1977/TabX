#!/usr/bin/env python3
"""What a resign and a draw rule would have done to games that were played out.

usage: scripts/adjudication.py [--norm FILE] [--resign 600] [--draw 10] [--one-sided] <games.pgn>...

The games must have been played without adjudication, with each side's
score after every move (fastchess saves them so). For every file this
applies the two rules the test scripts use,

    resign: both sides' scores say the same side is `--resign` centipawns
            or more ahead, for three moves each
    draw:   from move 40 on, both sides' scores are within `--draw`
            centipawns of nothing, for eight moves each

and prints how many games each rule would have ended and how many of those
ended otherwise when played out. With `--one-sided` the resign rule goes by
the losing side's scores alone, three of its moves in a row, which is how
some testers set it.

With `--norm FILE` the scores are taken for the trainer's centipawns and
turned into reported ones first, with the table of a `.norm` file (see
build.rs) and the number of pieces on the board, followed through the
captures in the move text: what the rules would do to an engine that
reports its scores by the usual convention.
"""
import re
import sys

TOKEN = re.compile(r"\{([^}]*)\}|(\d+\.+)|([^\s{}]+)")
START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
RESULTS = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}


def games(path):
    """Yields (result for White, [(move number, pieces before the move, mover's score in centipawns, White moved)])."""
    text = open(path, encoding="utf-8", errors="replace").read()
    for block in text.split("[Event ")[1:]:
        head, _, body = block.partition("\n\n")
        tags = dict(re.findall(r'\[(\w+) "([^"]*)"\]', "[Event " + head))
        result = RESULTS.get(tags.get("Result"))
        if result is None:
            continue
        fen = tags.get("FEN", START).split()
        pieces = sum(c.isalpha() for c in fen[0])
        white_to_move = fen[1] == "w"
        number = int(fen[5]) if len(fen) > 5 else 1
        rows, last = [], None
        for comment, _number, san in TOKEN.findall(body):
            if san:
                if san in RESULTS or san == "*":
                    break
                last = (number, pieces, white_to_move)
                if "x" in san:
                    pieces -= 1
                if not white_to_move:
                    number += 1
                white_to_move = not white_to_move
            elif comment and last is not None:
                found = re.match(r"([+-]?)(M?)([\d.]+)", comment.strip())
                if found:
                    sign = -1 if found.group(1) == "-" else 1
                    cp = 100000.0 if found.group(2) else 100 * float(found.group(3))
                    rows.append((last[0], last[1], sign * cp, last[2]))
                last = None
        yield result, rows


def rules(rows, table, resign, draw, one_sided):
    """The result the resign rule and the draw rule would have given (None: not triggered), whichever comes first."""
    run_white = run_black = run_draw = 0
    own = {True: 0, False: 0}        # moves in a row with the mover's own score at -resign or worse
    for number, pieces, score, white in rows:
        if table and abs(score) < 100000:
            score = 100 * score / table[min(max(pieces, 2), 32)]
        for_white = score if white else -score
        run_white = run_white + 1 if for_white >= resign else 0
        run_black = run_black + 1 if for_white <= -resign else 0
        run_draw = run_draw + 1 if number >= 40 and abs(score) <= draw else 0
        own[white] = own[white] + 1 if score <= -resign else 0
        if one_sided:
            if own[white] >= 3:
                return "resign", 0.0 if white else 1.0, pieces
        elif run_white >= 6:
            return "resign", 1.0, pieces
        elif run_black >= 6:
            return "resign", 0.0, pieces
        if run_draw >= 16:
            return "draw", 0.5, pieces
    return None, None, None


def main():
    args = sys.argv[1:]
    table, resign, draw, one_sided, paths = None, 600.0, 10.0, False, []
    while args:
        arg = args.pop(0)
        if arg == "--norm" and args:
            numbers = [int(w) for line in open(args.pop(0)) if not line.lstrip().startswith("#")
                       for w in re.split(r"[,\s]+", line) if w]
            table = [numbers[0]] * 2 + numbers
        elif arg == "--resign" and args:
            resign = float(args.pop(0))
        elif arg == "--draw" and args:
            draw = float(args.pop(0))
        elif arg == "--one-sided":
            one_sided = True
        elif arg.startswith("--"):
            sys.exit(__doc__)
        else:
            paths.append(arg)
    if not paths:
        sys.exit(__doc__)
    for path in paths:
        played = list(games(path))
        if not played:
            print(f"{path}: no finished games")
            continue
        total = len(played)
        decisive = sum(result != 0.5 for result, _ in played)
        ended = {"resign": [0, 0, 0, 0], "draw": [0, 0, 0, 0]}   # games, ended otherwise, with 12 pieces or fewer, of those otherwise
        points = 0.0
        for result, rows in played:
            rule, given, pieces = rules(rows, table, resign, draw, one_sided)
            points += abs((given if rule else result) - result)
            if rule:
                tally = ended[rule]
                tally[0] += 1
                tally[1] += given != result
                if pieces <= 12:
                    tally[2] += 1
                    tally[3] += given != result
        unit = "reported centipawns by the table" if table else "centipawns as saved"
        print(f"{path}: {total} games played out, {decisive} decisive; rules in {unit}"
              + (", resign by the losing side's scores alone" if one_sided else ""))
        for rule, limit in (("resign", resign), ("draw", draw)):
            games_, wrong, few, few_wrong = ended[rule]
            share = f"{100 * wrong / games_:.1f}%" if games_ else "-"
            few_share = f"{100 * few_wrong / few:.1f}%" if few else "-"
            print(f"  {rule} at {limit:g}: would end {games_} games, {wrong} of them ({share}) ended otherwise; "
                  f"with 12 pieces or fewer {few} games, {few_wrong} otherwise ({few_share})")
        print(f"  points moved by the rules: {points:.1f} of {total}")


if __name__ == "__main__":
    main()
