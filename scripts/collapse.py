#!/usr/bin/env python3
"""What the engine's sudden losses in a spar looked like to deeper searches.

usage: [NODES=35250] [CPUS=22-27] [FACTORS=1,4,16,64] scripts/collapse.py \
           <games.pgn> <engine name in the PGN> <engine binary> [other binary]...

The games must have their moves in UCI notation (fastchess: `-pgnout
notation=uci`) and each side's score after every move, as `scripts/spar.sh`
saves them. A loss is sudden if the engine's own score was at least -0.5
two of its moves before it first fell to -1.5 or lower. For each such game
the position before the engine's move two moves ahead of the fall, where it
still saw nothing, is searched again by the engine binary with NODES times
each of FACTORS nodes, and by every other binary given with NODES nodes.
Printed are the mean scores, how often a search already has the position
at -1.0 or -0.5 or worse, and the static evaluations (the binaries' `eval`
command). The searches run six at a time on CPUS.
"""
import os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

TOKEN = re.compile(r"\{([^}]*)\}|(\d+\.+)|([^\s{}]+)")
START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
NODES = int(os.environ.get("NODES", 35250))
CPUS = os.environ.get("CPUS", "22-27")

def games(path, engine):
    text = open(path, encoding="utf-8", errors="replace").read()
    for block in text.split("[Event ")[1:]:
        head, _, body = block.partition("\n\n")
        tags = dict(re.findall(r'\[(\w+) "([^"]*)"\]', "[Event " + head))
        result = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}.get(tags.get("Result"))
        if result is None:
            continue
        white = tags.get("White") == engine
        fen = tags.get("FEN", START)
        white_to_move = fen.split()[1] == "w"
        moves, own = [], []          # all moves; (index into moves, score) for the engine's
        for comment, _number, move in TOKEN.findall(body):
            if move:
                if move in ("1-0", "0-1", "1/2-1/2", "*"):
                    break
                moves.append(move)
                mine = (white_to_move == white)
                white_to_move = not white_to_move
                last = len(moves) - 1 if mine else None
            elif comment and moves and last is not None:
                found = re.match(r"([+-]?)(M?)([\d.]+)", comment.strip())
                if found:
                    sign = -1 if found.group(1) == "-" else 1
                    own.append((last, sign * (100.0 if found.group(2) else float(found.group(3)))))
                last = None
        yield (result if white else 1 - result), fen, moves, own

class Engine:
    def __init__(self, binary):
        self.p = subprocess.Popen(["taskset", "-c", CPUS, binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.send("uci"); self.wait("uciok")
        self.send("setoption name Hash value 64"); self.send("isready"); self.wait("readyok")
    def send(self, line):
        self.p.stdin.write(line + "\n"); self.p.stdin.flush()
    def wait(self, word):
        lines = []
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("engine ended")
            lines.append(line.strip())
            if line.startswith(word):
                return lines
    def search(self, fen, moves, nodes):
        self.send("ucinewgame"); self.send("isready"); self.wait("readyok")
        self.send(f"position fen {fen} moves {' '.join(moves)}" if moves else f"position fen {fen}")
        self.send(f"go nodes {nodes}")
        score = None
        for line in self.wait("bestmove"):
            found = re.search(r"score (cp|mate) (-?\d+)", line)
            if found:
                score = int(found.group(2)) / 100 if found.group(1) == "cp" else (100.0 if int(found.group(2)) > 0 else -100.0)
        return score
    def static(self, fen, moves):
        self.send(f"position fen {fen} moves {' '.join(moves)}" if moves else f"position fen {fen}")
        self.send("eval"); self.send("isready")
        for line in self.wait("readyok"):
            found = re.match(r"eval: (-?\d+) cp", line)
            if found:
                return int(found.group(1)) / 100
        return None
    def close(self):
        self.send("quit"); self.p.wait()

def main():
    path, name, binary, others = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
    cases = []
    lost = 0
    for result, fen, moves, own in games(path, name):
        if result != 0:
            continue
        lost += 1
        fell = next((i for i, (_, s) in enumerate(own) if s <= -1.5), None)
        if fell is None or fell < 2 or own[fell - 2][1] < -0.5:
            continue
        index = own[fell - 2][0]                # the engine's move two of its moves before the fall
        cases.append((fen, moves[:index], own[fell - 2][1], own[fell - 1][1], own[fell][1]))
    print(f"{path}: {lost} losses, {len(cases)} sudden ones looked at; the engine's score there: mean {sum(c[2] for c in cases) / max(len(cases), 1):+.2f}, a move later {sum(c[3] for c in cases) / max(len(cases), 1):+.2f}")
    factors = tuple(int(f) for f in os.environ.get("FACTORS", "1,4,16,64").split(","))
    def work(chunk):
        main_engine = Engine(binary)
        rest = [Engine(b) for b in others]
        rows = []
        for fen, moves, *_ in chunk:
            row = [main_engine.static(fen, moves)] + [main_engine.search(fen, moves, NODES * f) for f in factors]
            for e in rest:
                row += [e.static(fen, moves), e.search(fen, moves, NODES)]
            rows.append(row)
        main_engine.close()
        for e in rest:
            e.close()
        return rows
    workers = 6
    chunks = [cases[i::workers] for i in range(workers)]
    with ThreadPoolExecutor(workers) as pool:
        rows = [r for part in pool.map(work, chunks) for r in part]
    n = len(rows)
    col = lambda k: [r[k] for r in rows if r[k] is not None]
    mean = lambda xs: sum(xs) / max(len(xs), 1)
    share = lambda xs, limit: 100 * sum(x <= limit for x in xs) / max(len(xs), 1)
    print(f"{os.path.basename(binary)}: static evaluation there: mean {mean(col(0)):+.2f}")
    for i, f in enumerate(factors):
        xs = col(1 + i)
        print(f"  search with {NODES * f:>8} nodes: mean {mean(xs):+.2f}, at -1.0 or worse {share(xs, -1.0):4.1f}%, at -0.5 or worse {share(xs, -0.5):4.1f}%")
    for j, b in enumerate(others):
        st, se = col(1 + len(factors) + 2 * j), col(2 + len(factors) + 2 * j)
        print(f"{os.path.basename(b)}: static mean {mean(st):+.2f} (at -0.5 or worse {share(st, -0.5):.1f}%); search with {NODES} nodes: mean {mean(se):+.2f}, at -1.0 or worse {share(se, -1.0):.1f}%, at -0.5 or worse {share(se, -0.5):.1f}%")

if __name__ == "__main__":
    main()
