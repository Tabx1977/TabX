#!/usr/bin/env bash
# Plays two engine binaries against each other, each with its own fixed
# number of nodes per move.
#
#   scripts/match.sh <new binary> <new nodes> <old binary> <old nodes>
#
# With the same number of nodes for both this compares what two networks or
# two searches are worth per node. With the numbers in the ratio of the two
# engines' speeds (their bench speeds on the same quiet core) it compares
# them at equal time without a clock, so the machine may be busy and any
# cores will do: that is how a slower, larger network is judged. A larger
# network gains on a smaller one as the searches deepen, so play such a pair
# at several depths (both node counts times 4, times 16) before deciding.
#
# The games use the book and the resign rule of scripts/sprt.sh and are
# saved; the last line printed is the result.
#
# Environment overrides (defaults in brackets):
#   GAMES [2000]   CONC [6]   CPUS [unset: no pinning]   HASH [16]
#   SRAND [20261130]  seed of the opening order; another seed, other openings
#   BOOK [tools/books/UHO_Lichess_4852_v1.epd]   FASTCHESS
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -ne 4 ]]; then
    awk 'NR > 1 { if (!/^#/) exit; sub(/^# ?/, ""); print }' "${BASH_SOURCE[0]}"
    exit 1
fi
FASTCHESS="$(realpath "${FASTCHESS:-$ROOT/tools/fastchess/fastchess}")"
BOOK="$(realpath "${BOOK:-$ROOT/tools/books/UHO_Lichess_4852_v1.epd}")"
GAMES="${GAMES:-2000}"
CONC="${CONC:-6}"
HASH="${HASH:-16}"
NEW="$(realpath "$1")" NEW_NODES="$2" OLD="$(realpath "$3")" OLD_NODES="$4"
for file in "$FASTCHESS" "$BOOK" "$NEW" "$OLD"; do
    if [[ ! -e "$file" ]]; then
        echo "missing: $file" >&2
        exit 1
    fi
done
PIN=()
if [[ -n "${CPUS:-}" ]]; then
    PIN=(taskset -c "$CPUS")
fi

mkdir -p "$ROOT/target/spar"
RUN_DIR="$(mktemp -d "$ROOT/target/spar/match-XXXXXX")"
cd "$RUN_DIR"
echo "$(basename "$NEW") at $NEW_NODES nodes against $(basename "$OLD") at $OLD_NODES nodes, $GAMES games, saved in $RUN_DIR/games.pgn"
"${PIN[@]}" "$FASTCHESS" \
    -engine cmd="$NEW" name="new-$(basename "$NEW")" nodes="$NEW_NODES" \
    -engine cmd="$OLD" name="old-$(basename "$OLD")" nodes="$OLD_NODES" \
    -each tc=inf option.Hash="$HASH" option.Threads=1 \
    -openings file="$BOOK" format=epd order=random -srand "${SRAND:-20261130}" \
    -rounds $((GAMES / 2)) -repeat -concurrency "$CONC" \
    -resign movecount=3 score=600 twosided=true \
    -recover -ratinginterval 0 -autosaveinterval 0 \
    -pgnout file=games.pgn > match.log 2>&1 || true
echo "$(basename "$NEW") at $NEW_NODES against $(basename "$OLD") at $OLD_NODES: $(grep -E '^(Elo|Games|Ptnml)' match.log | tail -n 3 | tr '\n' ' ')"
