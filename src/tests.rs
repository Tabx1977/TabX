//! Correctness tests for the board representation and move generator, and
//! for the use of endgame tablebases.
//!
//! Besides the classic perft positions, the generator is checked against an
//! independent implementation (the `shakmaty` crate, which the engine
//! otherwise only uses to hand positions to the tablebase prober) on
//! thousands of random positions, including Chess960 castling setups.

use crate::attacks::*;
use crate::movegen::*;
use crate::position::*;
use crate::types::*;
use shakmaty::{CastlingMode, Chess, fen::Fen};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn legal_moves(pos: &Position) -> MoveList {
    let mut list = MoveList::new();
    generate_all(pos, &mut list);
    list
}

/// Plays random moves from `pos`, calling `visit` on every position reached.
fn random_playout(mut pos: Position, rng: &mut Rng, plies: usize, visit: &mut dyn FnMut(&Position)) {
    for _ in 0..plies {
        visit(&pos);
        let list = legal_moves(&pos);
        if list.is_empty() || pos.halfmove() >= 100 {
            break;
        }
        pos.make_move(list[rng.below(list.len())]);
    }
}

fn reference_perft(fen: &str, depth: u32) -> Option<u64> {
    let parsed: Fen = fen.parse().ok()?;
    // Random test setups can contain checks no real game could produce; the
    // reference library flags those as errors, which we deliberately ignore.
    let pos: Chess = parsed
        .into_position(CastlingMode::Chess960)
        .or_else(|e| e.ignore_impossible_check())
        .or_else(|e| e.ignore_too_much_material())
        .ok()?;
    Some(shakmaty::perft(&pos, depth))
}

#[test]
fn perft_known_positions() {
    let cases: [(&str, &[u64]); 6] = [
        (START_FEN, &[20, 400, 8902, 197_281, 4_865_609]),
        (
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            &[48, 2039, 97_862, 4_085_603],
        ),
        ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", &[14, 191, 2812, 43_238, 674_624, 11_030_083]),
        (
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            &[6, 264, 9467, 422_333, 15_833_292],
        ),
        ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", &[44, 1486, 62_379, 2_103_487]),
        (
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
            &[46, 2079, 89_890, 3_894_594],
        ),
    ];
    for (fen, counts) in cases {
        let pos = Position::from_fen(fen).unwrap();
        for (i, &expected) in counts.iter().enumerate() {
            assert_eq!(perft(&pos, i as u32 + 1), expected, "perft {} of {fen}", i + 1);
        }
        // The published counts above are also confirmed by the reference library.
        assert_eq!(reference_perft(fen, 3), Some(counts[2]), "reference perft 3 of {fen}");
    }
}

#[test]
fn fen_round_trip() {
    for fen in [
        START_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 3",
    ] {
        assert_eq!(Position::from_fen(fen).unwrap().fen(false), fen);
    }
    // An en passant square that cannot be captured on is dropped.
    let pos = Position::from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1").unwrap();
    assert_eq!(pos.ep(), Square::NONE);
    assert!(Position::from_fen("8/8/8/8/8/8/8/K7 w - - 0 1").is_err());
    assert!(Position::from_fen("k7/8/8/8/8/8/8/KR6 w - - 0 1").is_ok());
    assert!(Position::from_fen("k7/8/8/8/8/8/8/KR6 b - - 0 1").is_ok());
    assert!(Position::from_fen("kR6/8/8/8/8/8/8/K7 w - - 0 1").is_err());
}

#[test]
fn chess960_start_positions() {
    assert_eq!(Position::frc(518, 518).fen(false), START_FEN);
    assert_eq!(Position::frc(518, 518).hash(), Position::startpos().hash());
    for n in 0..960 {
        let rank = frc_backrank(n);
        let files = |pt| (0..8).filter(|&f| rank[f] == pt).collect::<Vec<_>>();
        let (bishops, rooks, king) = (files(PieceType::Bishop), files(PieceType::Rook), files(PieceType::King));
        assert_eq!(bishops.len(), 2);
        assert_ne!(bishops[0] % 2, bishops[1] % 2, "bishops on opposite colours");
        assert!(rooks[0] < king[0] && king[0] < rooks[1], "king between the rooks");
        let pos = Position::frc(n, n);
        assert_eq!(pos.castling(), 0b1111);
        assert_eq!(perft(&pos, 2), reference_perft(&pos.fen(true), 2).unwrap());
    }
}

#[test]
fn slider_attacks_match_ray_walk() {
    fn slow(sq: Square, occ: Bitboard, dirs: [(i32, i32); 4]) -> Bitboard {
        let mut attacks = Bitboard::EMPTY;
        for (dr, df) in dirs {
            let (mut r, mut f) = (sq.rank() as i32 + dr, sq.file() as i32 + df);
            while (0..8).contains(&r) && (0..8).contains(&f) {
                let s = Square::from_fr(f as u8, r as u8);
                attacks |= s.bb();
                if occ.contains(s) {
                    break;
                }
                r += dr;
                f += df;
            }
        }
        attacks
    }
    let mut rng = Rng(0xA5A5_1234_DEAD_BEEF);
    for i in 0..64 {
        let sq = Square(i);
        for round in 0..2000 {
            // Mix dense and sparse occupancies.
            let occ = match round % 3 {
                0 => Bitboard(rng.next()),
                1 => Bitboard(rng.next() & rng.next()),
                _ => Bitboard(rng.next() & rng.next() & rng.next()),
            };
            assert_eq!(rook_attacks(sq, occ), slow(sq, occ, [(1, 0), (-1, 0), (0, 1), (0, -1)]));
            assert_eq!(bishop_attacks(sq, occ), slow(sq, occ, [(1, 1), (1, -1), (-1, 1), (-1, -1)]));
        }
    }
}

/// Checks everything that must hold in any reachable position.
fn check_invariants(pos: &Position) {
    let all = legal_moves(pos);

    // Incremental hashes match a from-scratch computation.
    let incremental = (
        pos.hash(),
        pos.pawn_hash(),
        [pos.non_pawn_hash(Color::White), pos.non_pawn_hash(Color::Black)],
    );
    assert_eq!(incremental, pos.compute_hash(), "hash of {}", pos.fen(true));

    // FEN round trip preserves the position.
    let reparsed = Position::from_fen(&pos.fen(true)).unwrap();
    assert_eq!(reparsed.hash(), pos.hash(), "FEN round trip of {}", pos.fen(true));
    assert_eq!(reparsed.fen(true), pos.fen(true));

    // The staged generators partition the full move list.
    let (mut noisy, mut quiet) = (MoveList::new(), MoveList::new());
    generate_noisy(pos, &mut noisy);
    generate_quiet(pos, &mut quiet);
    assert_eq!(noisy.len() + quiet.len(), all.len());
    assert!(noisy.iter().all(|m| m.is_noisy() && all.contains(m)));
    assert!(quiet.iter().all(|m| m.is_quiet() && all.contains(m)));

    // `is_legal` agrees with the generator for every possible 16-bit move.
    for raw in 0..=u16::MAX {
        let mv = Move(raw);
        assert_eq!(pos.is_legal(mv), all.contains(&mv), "is_legal({mv:?}) in {}", pos.fen(true));
    }

    // `gives_check` predicts what making the move shows.
    for &mv in all.iter() {
        let mut next = *pos;
        next.make_move(mv);
        assert_eq!(pos.gives_check(mv), next.in_check(), "gives_check({}) in {}", mv.to_uci(true), pos.fen(true));
    }

    // UCI move text parses back to the same move in both notations.
    for &mv in all.iter() {
        assert_eq!(parse_uci_move(pos, &mv.to_uci(true)), Some(mv));
        if !mv.is_castle() {
            assert_eq!(parse_uci_move(pos, &mv.to_uci(false)), Some(mv));
        }
    }
}

#[test]
fn invariants_on_random_games() {
    let mut rng = Rng(0x1357_9BDF_0246_8ACE);
    for game in 0..60 {
        let start = if game % 3 == 0 {
            Position::startpos()
        } else {
            Position::frc(rng.below(960), rng.below(960))
        };
        random_playout(start, &mut rng, 80, &mut check_invariants);
    }
}

#[test]
fn movegen_matches_reference_on_random_games() {
    let mut rng = Rng(0x0F1E_2D3C_4B5A_6978);
    let mut positions = 0;
    for game in 0..400 {
        let start = if game % 4 == 0 {
            Position::startpos()
        } else {
            Position::frc(rng.below(960), rng.below(960))
        };
        random_playout(start, &mut rng, 120, &mut |pos| {
            let fen = pos.fen(true);
            let expected = reference_perft(&fen, 2).unwrap_or_else(|| panic!("reference rejects {fen}"));
            assert_eq!(perft(pos, 2), expected, "perft 2 of {fen}");
            positions += 1;
        });
    }
    assert!(positions > 10_000);
}

/// Random positions built to stress castling: kings and rooks on their back
/// ranks (Chess960 style) with assorted pieces scattered around them.
#[test]
fn castling_matches_reference_on_random_setups() {
    let mut rng = Rng(0xC0FF_EE00_BAAD_F00D);
    let mut tested = 0;
    let mut with_castling = 0;
    while tested < 30_000 {
        let mut board = [['.'; 8]; 8]; // board[rank][file]
        let mut castling = String::new();
        for (rank, upper) in [(0usize, true), (7usize, false)] {
            // King somewhere on b..g with a rook on each side.
            let king = 1 + rng.below(6);
            let left = rng.below(king);
            let right = king + 1 + rng.below(7 - king);
            let case = |c: char| if upper { c.to_ascii_uppercase() } else { c };
            board[rank][king] = case('k');
            for (file, present) in [(right, rng.below(8) > 0), (left, rng.below(8) > 0)] {
                if present {
                    board[rank][file] = case('r');
                    castling.push(case((b'a' + file as u8) as char));
                }
            }
        }
        for _ in 0..rng.below(10) {
            let (rank, file) = (rng.below(8), rng.below(8));
            let piece = ['q', 'r', 'b', 'n', 'p', 'Q', 'R', 'B', 'N', 'P'][rng.below(10)];
            let is_pawn = piece.eq_ignore_ascii_case(&'p');
            if board[rank][file] == '.' && !(is_pawn && (rank == 0 || rank == 7)) {
                board[rank][file] = piece;
            }
        }
        let mut fen = String::new();
        for rank in (0..8).rev() {
            let mut empty = 0;
            for file in 0..8 {
                if board[rank][file] == '.' {
                    empty += 1;
                } else {
                    if empty > 0 {
                        fen.push_str(&empty.to_string());
                        empty = 0;
                    }
                    fen.push(board[rank][file]);
                }
            }
            if empty > 0 {
                fen.push_str(&empty.to_string());
            }
            if rank > 0 {
                fen.push('/');
            }
        }
        let stm = if rng.below(2) == 0 { 'w' } else { 'b' };
        let castling = if castling.is_empty() { "-".to_string() } else { castling };
        let fen = format!("{fen} {stm} {castling} - 0 1");

        // Skip setups where the side not to move is in check; both
        // implementations must agree on which positions are valid.
        let ours = Position::from_fen(&fen);
        let reference = reference_perft(&fen, 2);
        assert_eq!(ours.is_ok(), reference.is_some(), "validity of {fen}");
        let Ok(pos) = ours else { continue };
        assert_eq!(perft(&pos, 2), reference.unwrap(), "perft 2 of {fen}");
        assert_eq!(perft(&pos, 1), reference_perft(&fen, 1).unwrap(), "perft 1 of {fen}");
        for &mv in legal_moves(&pos).iter() {
            let mut next = pos;
            next.make_move(mv);
            assert_eq!(pos.gives_check(mv), next.in_check(), "gives_check({}) in {fen}", mv.to_uci(true));
        }
        if legal_moves(&pos).iter().any(|m| m.is_castle()) {
            with_castling += 1;
        }
        tested += 1;
    }
    assert!(with_castling > 3_000, "only {with_castling} positions allowed castling");
}

#[test]
fn bench_positions_are_valid() {
    for fen in crate::bench::POSITIONS {
        let pos = Position::from_fen(fen).unwrap_or_else(|e| panic!("{e}"));
        assert!(reference_perft(&pos.fen(true), 1).is_some(), "reference rejects {fen}");
        assert_eq!(perft(&pos, 2), reference_perft(&pos.fen(true), 2).unwrap(), "perft 2 of {fen}");
    }
}

/// Exact static exchange value computed with the classic "swap list"
/// algorithm, as an independent reference for `Position::see_ge`.
fn see_value(pos: &Position, mv: Move) -> i32 {
    use PieceType::*;
    let (from, to) = (mv.from(), mv.to());
    let value = |pt: PieceType| SEE_VALUES[pt.idx()];
    let mut gain = [0i32; 40];
    let mut depth = 0;
    let mut occ = (pos.occupied() ^ from.bb()) | to.bb();
    let mut on_square = pos.piece_on(from).piece_type();
    if mv.is_en_passant() {
        gain[0] = value(Pawn);
        occ ^= Square(to.0 ^ 8).bb();
    } else if mv.is_capture() {
        gain[0] = value(pos.piece_on(to).piece_type());
    }
    if mv.is_promo() {
        on_square = mv.promo_type();
        gain[0] += value(on_square) - value(Pawn);
    }
    let diagonal = pos.by_type(Bishop) | pos.by_type(Queen);
    let straight = pos.by_type(Rook) | pos.by_type(Queen);
    let mut attackers = pos.attackers_to(to, occ) & occ;
    let mut side = !pos.stm();
    loop {
        let ours = attackers & pos.by_color(side);
        let Some(pt) = PieceType::ALL.into_iter().find(|&pt| (ours & pos.by_type(pt)).any()) else { break };
        if pt == King && (attackers & pos.by_color(!side)).any() {
            break;
        }
        depth += 1;
        gain[depth] = value(on_square) - gain[depth - 1];
        on_square = pt;
        occ ^= (ours & pos.by_type(pt)).lsb().bb();
        attackers |= (bishop_attacks(to, occ) & diagonal) | (rook_attacks(to, occ) & straight);
        attackers &= occ;
        side = !side;
    }
    while depth > 0 {
        gain[depth - 1] = -(-gain[depth - 1]).max(gain[depth]);
        depth -= 1;
    }
    gain[0]
}

#[test]
fn static_exchange_evaluation() {
    // Hand-checked cases: (position, move, exact exchange value).
    let cases = [
        ("1k1r4/1pp4p/p7/4p3/8/P5P1/1PP4P/2K1R3 w - - 0 1", "e1e5", 100),
        ("1k1r3q/1ppn3p/p4b2/4p3/8/P2N2P1/1PP1R1BP/2K1Q3 w - - 0 1", "d3e5", -200),
        ("k7/8/8/3p4/4P3/8/8/K7 w - - 0 1", "e4d5", 100),
        ("k7/8/2p5/3p4/4P3/8/8/K7 w - - 0 1", "e4d5", 0),
        ("k7/8/8/3q4/8/8/3R4/K7 w - - 0 1", "d2d5", 900),
        ("k2r4/8/8/3p4/8/8/3Q4/K7 w - - 0 1", "d2d5", -800),
        ("k7/8/8/3p4/8/8/8/K2R4 w - - 0 1", "d1d4", 0),
        ("k7/8/2p5/8/3P4/8/8/K7 b - - 0 1", "c6c5", -100),
    ];
    for (fen, text, expected) in cases {
        let pos = Position::from_fen(fen).unwrap();
        let mv = parse_uci_move(&pos, text).unwrap();
        assert_eq!(see_value(&pos, mv), expected, "reference SEE of {text} in {fen}");
        assert!(pos.see_ge(mv, expected), "see_ge({text}, {expected}) in {fen}");
        assert!(!pos.see_ge(mv, expected + 1), "see_ge({text}, {}) in {fen}", expected + 1);
    }

    // The threshold test must agree with the exact value for every move of
    // many random positions and every threshold.
    let mut rng = Rng(0x5EE5_EE5E_E5EE_5EE5);
    let mut checked = 0u64;
    for _ in 0..300 {
        let start = Position::frc(rng.below(960), rng.below(960));
        random_playout(start, &mut rng, 100, &mut |pos| {
            for &mv in legal_moves(pos).iter() {
                let exact = see_value(pos, mv);
                for threshold in [-900, -500, -300, -200, -100, -1, 0, 1, 100, 200, 300, 500, 900] {
                    assert_eq!(
                        pos.see_ge(mv, threshold),
                        exact >= threshold,
                        "see_ge({}, {threshold}) with exact value {exact} in {}",
                        mv.to_uci(true),
                        pos.fen(true)
                    );
                    checked += 1;
                }
            }
        });
    }
    assert!(checked > 1_000_000);
}

#[test]
fn accumulator_updates_match_refresh() {
    use crate::nnue::{Accumulator, RefreshCache};
    let mut rng = Rng(0xACC0_ACC0_1357_2468);
    let mut checked = 0;
    // One cache for all the games: rebuilds then start from positions of
    // other games as well, with any number of pieces more or less.
    let mut cache = RefreshCache::new();
    for _ in 0..200 {
        let mut pos = Position::frc(rng.below(960), rng.below(960));
        let mut acc = Accumulator::new(&pos);
        for _ in 0..150 {
            let list = legal_moves(&pos);
            if list.is_empty() || pos.halfmove() >= 100 {
                break;
            }
            let mv = list[rng.below(list.len())];
            let mut child = acc;
            child.update(&acc, &pos, mv, &mut cache);
            pos.make_move(mv);
            assert!(child == Accumulator::new(&pos), "after {} to reach {}", mv.to_uci(true), pos.fen(true));
            assert_eq!(child.evaluate(&pos), crate::nnue::evaluate(&pos));
            acc = child;
            checked += 1;
        }
    }
    assert!(checked > 10_000);
}

/// A king that changes bucket or crosses the mirror line has its side's half
/// of the accumulator rebuilt, by way of the refresh cache, while the other
/// half is updated as usual. Here the kings walk at random over the whole
/// board, castling whenever they can, among a few other pieces: at every
/// step the accumulator and the evaluation must be those of a fresh one, and
/// both sides' kings must have been in every king bucket of the network
/// built in.
#[test]
fn accumulator_follows_kings_across_buckets() {
    use crate::nnue::{Accumulator, KING_BUCKET_COUNT, RefreshCache, king_bucket};
    let starts = [
        "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
        "r3k2r/pp3ppp/8/8/8/8/PP3PPP/R3K2R w KQkq - 0 1",
        "r3k2r/pp3ppp/8/8/8/8/PP3PPP/R3K2R b KQkq - 0 1",
        "4k3/2n5/8/3p4/3P4/8/2N5/4K3 w - - 0 1",
        "8/2b2k2/8/1p6/1P6/8/2B2K2/8 b - - 0 1",
        "2r3k1/5ppp/8/8/8/8/5PPP/2R3K1 w - - 0 1",
    ];
    let mut rng = Rng(0x0C0F_FEE0_4B1D_2468);
    let mut cache = RefreshCache::new();
    let mut seen = [[false; KING_BUCKET_COUNT]; 2];
    let (mut checked, mut bucket_changes, mut mirror_crossings, mut castles) = (0, 0, 0, 0);
    for fen in starts {
        let mut pos = Position::from_fen(fen).unwrap();
        let mut acc = Accumulator::new(&pos);
        for _ in 0..3000 {
            for color in [Color::White, Color::Black] {
                seen[color.idx()][king_bucket(color, pos.king_sq(color))] = true;
            }
            let list = legal_moves(&pos);
            if list.is_empty() {
                break;
            }
            let moves: Vec<Move> = list.iter().copied().collect();
            let castling: Vec<Move> = moves.iter().copied().filter(|mv| mv.is_castle()).collect();
            let king_moves: Vec<Move> = moves
                .iter()
                .copied()
                .filter(|mv| pos.piece_on(mv.from()).piece_type() == PieceType::King)
                .collect();
            let mv = if !castling.is_empty() {
                castling[rng.below(castling.len())]
            } else if !king_moves.is_empty() && rng.below(8) != 0 {
                king_moves[rng.below(king_moves.len())]
            } else {
                moves[rng.below(moves.len())]
            };

            let us = pos.stm();
            let mut child = acc;
            child.update(&acc, &pos, mv, &mut cache);
            let mut next = pos;
            next.make_move(mv);
            let (from, to) = (pos.king_sq(us), next.king_sq(us));
            if from != to {
                bucket_changes += (king_bucket(us, from) != king_bucket(us, to)) as usize;
                mirror_crossings += ((from.file() > 3) != (to.file() > 3)) as usize;
                castles += mv.is_castle() as usize;
            }
            pos = next;
            assert!(child == Accumulator::new(&pos), "after {} to reach {}", mv.to_uci(true), pos.fen(true));
            assert_eq!(child.evaluate(&pos), crate::nnue::evaluate(&pos), "{}", pos.fen(true));
            acc = child;
            checked += 1;
        }
    }
    eprintln!(
        "{checked} moves, {bucket_changes} king moves to another of {KING_BUCKET_COUNT} buckets, \
         {mirror_crossings} across the mirror line, {castles} castlings"
    );
    assert!(checked > 10_000);
    assert!(mirror_crossings > 500 && castles >= 4);
    if KING_BUCKET_COUNT > 1 {
        assert!(bucket_changes > 500);
    }
    assert!(seen.iter().all(|side| side.iter().all(|&s| s)), "king buckets never visited: {seen:?}");
}

/// A layered network's vector code (AVX2, or SSE2 and SSSE3, whichever the
/// build has) against plain arithmetic: the pairwise products of an
/// accumulator, and the second layer's sums.
#[cfg(layered)]
#[test]
fn layered_network_matches_plain_arithmetic() {
    use crate::nnue::{HIDDEN, L1_WIDTH, Products, l1_sums, l1_sums_plain, pairwise, pairwise_plain};
    let mut rng = Rng(0x1A7E_4ED0_2468_1357);
    let both = |acc: &[i16; HIDDEN]| {
        let (mut fast, mut plain) = ([0u8; HIDDEN / 2], [1u8; HIDDEN / 2]);
        pairwise(acc, &mut fast);
        pairwise_plain(acc, &mut plain);
        assert_eq!(fast, plain);
        fast
    };
    // The ends of the range: products of 127, and nothing below zero.
    assert_eq!(both(&[i16::MAX; HIDDEN]), [127; HIDDEN / 2]);
    assert_eq!(both(&[255; HIDDEN]), [127; HIDDEN / 2]);
    assert_eq!(both(&[i16::MIN; HIDDEN]), [0; HIDDEN / 2]);
    let mut mixed = [i16::MAX; HIDDEN];
    mixed[HIDDEN / 2..].fill(i16::MIN);
    assert_eq!(both(&mixed), [0; HIDDEN / 2]);
    mixed.reverse();
    assert_eq!(both(&mixed), [0; HIDDEN / 2]);
    for _ in 0..2000 {
        let mut acc = [0i16; HIDDEN];
        for value in acc.iter_mut() {
            // Values on both sides of the clipping.
            *value = rng.below(1200) as i16 - 600;
        }
        both(&acc);
    }

    let mut weights = [[0i8; 4 * L1_WIDTH]; HIDDEN / 4];
    // The largest sums: every input and every weight at its limit.
    for weight in [127, -127] {
        for group in weights.iter_mut() {
            group.fill(weight);
        }
        let inputs = Products([127; HIDDEN]);
        let sums = l1_sums(&inputs, &weights);
        assert_eq!(sums, l1_sums_plain(&inputs, &weights));
        assert_eq!(sums, [HIDDEN as i32 * 127 * weight as i32; L1_WIDTH]);
    }
    for round in 0..600 {
        for group in weights.iter_mut() {
            for weight in group.iter_mut() {
                *weight = (rng.below(255) as i32 - 127) as i8;
            }
        }
        // From no inputs at all to every one of them, with single ones in between.
        let mut inputs = Products([0; HIDDEN]);
        let density = round % 6;
        for value in inputs.0.iter_mut() {
            if rng.below(5) < density {
                *value = rng.below(128) as u8;
            }
        }
        if density == 0 && round > 0 {
            inputs.0[rng.below(HIDDEN)] = 1 + rng.below(127) as u8;
        }
        assert_eq!(l1_sums(&inputs, &weights), l1_sums_plain(&inputs, &weights));
    }

    // The floating-point end, with the network's own weights: sums of every
    // size, most of them where the second layer's outputs are not clipped.
    use crate::nnue::{finish, finish_plain, layers_of};
    for round in 0..40_000 {
        let layers = layers_of(round % 8);
        let mut sums = [0i32; L1_WIDTH];
        let spread = [2_000, 10_000, 40_000, 1_000_000][round / 8 % 4];
        for sum in sums.iter_mut() {
            *sum = rng.below(2 * spread + 1) as i32 - spread as i32;
        }
        assert_eq!(finish(&sums, layers, 400), finish_plain(&sums, layers, 400));
    }
}

/// The output layer's vector code (AVX2 or SSE2, whichever the build has)
/// against plain arithmetic. `cargo test` checks the AVX2 version on a
/// processor that has it; `RUSTFLAGS="-C target-cpu=x86-64-v2" cargo test`
/// checks the SSE2 version.
#[cfg(not(layered))]
#[test]
fn output_layer_matches_plain_arithmetic() {
    use crate::nnue::{HIDDEN, screlu_dot, screlu_dot_plain};
    let mut rng = Rng(0x0DD5_EED5_2468_1357);
    // The largest sums, which the 32-bit lanes must hold: every value clamped
    // to the top and every weight at the trainer's limit.
    for weight in [127, -127] {
        let (acc, weights) = ([i16::MAX; HIDDEN], [weight; HIDDEN]);
        assert_eq!(screlu_dot(&acc, &weights), screlu_dot_plain(&acc, &weights));
    }
    for _ in 0..2000 {
        let mut acc = [0i16; HIDDEN];
        let mut weights = [0i16; HIDDEN];
        for i in 0..HIDDEN {
            // Values on both sides of the clamp, weights within the trainer's limit.
            acc[i] = rng.below(1200) as i16 - 600;
            weights[i] = rng.below(255) as i16 - 127;
        }
        assert_eq!(screlu_dot(&acc, &weights), screlu_dot_plain(&acc, &weights));
    }
}

#[test]
fn move_picker_yields_every_legal_move_once() {
    use crate::history::History;
    use crate::movepick::MovePicker;
    let history = History::new();
    let mut rng = Rng(0x9199_0000_FFFF_1234);
    // Separate generator for use inside the playout callback.
    let mut pick = Rng(0x0BAD_5EED_600D_F00D);
    let mut positions = 0;
    for _ in 0..150 {
        let start = Position::frc(rng.below(960), rng.below(960));
        random_playout(start, &mut rng, 120, &mut |pos| {
            let legal = legal_moves(pos);
            // Hash move and killers may be legal moves, stale moves, or garbage.
            let random_move = |rng: &mut Rng| match rng.below(4) {
                0 => Move::NONE,
                1 => Move(rng.next() as u16),
                _ if legal.is_empty() => Move::NONE,
                _ => legal[rng.below(legal.len())],
            };
            let tt_move = random_move(&mut pick);
            let killers = [random_move(&mut pick), random_move(&mut pick)];

            let mut picker = MovePicker::new(tt_move, killers);
            let mut seen: Vec<Move> = Vec::new();
            while let Some(mv) = picker.next(pos, &history, [crate::history::NO_CONT; 2]) {
                assert!(!seen.contains(&mv), "{} yielded twice in {}", mv.to_uci(true), pos.fen(true));
                assert!(legal.contains(&mv), "illegal {} in {}", mv.to_uci(true), pos.fen(true));
                seen.push(mv);
            }
            assert_eq!(seen.len(), legal.len(), "missing moves in {}", pos.fen(true));
            if legal.contains(&tt_move) {
                assert_eq!(seen[0], tt_move);
            }

            // Quiescence mode: exactly the noisy moves that do not lose material.
            let mut picker = MovePicker::new_noisy(tt_move);
            let mut noisy: Vec<Move> = Vec::new();
            while let Some(mv) = picker.next(pos, &history, [crate::history::NO_CONT; 2]) {
                assert!(!noisy.contains(&mv) && legal.contains(&mv) && mv.is_noisy());
                noisy.push(mv);
            }
            for &mv in legal.iter() {
                if mv.is_noisy() && pos.see_ge(mv, 0) {
                    assert!(noisy.contains(&mv), "{} missing in {}", mv.to_uci(true), pos.fen(true));
                }
            }
            // Anything else it yields can only be the hash move.
            assert!(noisy.iter().all(|&mv| pos.see_ge(mv, 0) || mv == tt_move));

            // Skipping quiets part-way still yields every noisy move exactly once.
            let mut picker = MovePicker::new(tt_move, killers);
            let mut partial: Vec<Move> = Vec::new();
            let cutoff = pick.below(legal.len() + 1);
            while let Some(mv) = picker.next(pos, &history, [crate::history::NO_CONT; 2]) {
                assert!(!partial.contains(&mv));
                partial.push(mv);
                if partial.len() == cutoff {
                    picker.skip_quiets();
                }
            }
            for &mv in legal.iter() {
                if mv.is_noisy() {
                    assert!(partial.contains(&mv), "{} lost after skip_quiets in {}", mv.to_uci(true), pos.fen(true));
                }
            }
            positions += 1;
        });
    }
    assert!(positions > 5_000);
}

/// Rough timings of the hot paths. Run with:
/// `cargo test --release hot_path_timings -- --ignored --nocapture`
#[test]
#[ignore]
fn hot_path_timings() {
    use crate::nnue::{Accumulator, Delta, RefreshCache};
    use std::hint::black_box;
    use std::time::Instant;

    let pos = Position::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1").unwrap();
    let moves = legal_moves(&pos);
    let acc = Accumulator::new(&pos);
    let mut cache = RefreshCache::new();
    let n = 2_000_000u32;

    let start = Instant::now();
    let mut sum = 0i64;
    for _ in 0..n {
        sum += black_box(&acc).evaluate(black_box(&pos)) as i64;
    }
    println!("evaluate:        {:6.1} ns", start.elapsed().as_nanos() as f64 / n as f64);

    let start = Instant::now();
    let mut child = acc;
    for i in 0..n {
        let mv = moves[i as usize % moves.len()];
        let delta = Delta::from_move(black_box(&pos), mv);
        child.apply(black_box(&acc), &delta, &pos, &mut cache);
    }
    println!("delta + apply:   {:6.1} ns", start.elapsed().as_nanos() as f64 / n as f64);

    let start = Instant::now();
    for _ in 0..n / 20 {
        let mut fresh = acc;
        fresh.refresh(black_box(&pos));
        sum += black_box(&fresh).evaluate(&pos) as i64;
    }
    println!("refresh + eval:  {:6.1} ns", start.elapsed().as_nanos() as f64 / (n / 20) as f64);

    let start = Instant::now();
    for i in 0..n {
        let mut next = *black_box(&pos);
        next.make_move(moves[i as usize % moves.len()]);
        sum += next.hash() as i64 & 1;
    }
    println!("copy + make:     {:6.1} ns", start.elapsed().as_nanos() as f64 / n as f64);

    let start = Instant::now();
    for _ in 0..n {
        let list = legal_moves(black_box(&pos));
        sum += list.len() as i64;
    }
    println!("generate all:    {:6.1} ns", start.elapsed().as_nanos() as f64 / n as f64);

    let start = Instant::now();
    for i in 0..n {
        sum += black_box(&pos).see_ge(moves[i as usize % moves.len()], 0) as i64;
    }
    println!("see_ge:          {:6.1} ns", start.elapsed().as_nanos() as f64 / n as f64);
    black_box(sum);
}

/// The table holds what is stored in it and nothing else, at every size, also
/// after it was cleared or made anew; and where huge pages are asked for, a
/// table that is large enough for one starts on the boundary of one.
#[test]
fn transposition_table_at_every_size() {
    use crate::tt::{Bound, TranspositionTable};
    let mut rng = Rng(0x7AB1E);
    let mut table = TranspositionTable::new(1);
    for megabytes in [1, 2, 3, 16, 5, 1, 64] {
        table.resize(megabytes);
        let (start, clusters) = table.memory();
        assert_eq!(clusters, megabytes * 1024 * 1024 / 32);
        if cfg!(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64"))) && megabytes >= 2 {
            assert_eq!(start % (2 << 20), 0, "{megabytes} MB");
        }
        assert_eq!(table.hashfull(), 0);
        // Fewer positions than a hundredth of the slots, so that hardly any is pushed out by another.
        let hashes: Vec<u64> = (0..clusters / 100).map(|_| rng.next()).collect();
        assert!(hashes.iter().all(|&hash| table.probe(hash).is_none()), "{megabytes} MB: a new table is not empty");
        // What is stored for each of them: a move, a score and a depth.
        let stored = |i: usize| (Move(1 + i as u16 % 4000), i as i32 % 2000 - 1000, 1 + i as i32 % 60);
        for (i, &hash) in hashes.iter().enumerate() {
            let (mv, score, depth) = stored(i);
            table.store(hash, mv, score, 7, depth, Bound::Exact, false);
        }
        let is_there = |(i, &hash): (usize, &u64)| {
            let (mv, score, depth) = stored(i);
            table.probe(hash).is_some_and(|e| e.mv == mv && e.score == score && e.eval == 7 && e.depth == depth)
        };
        let found = hashes.iter().enumerate().filter(|&at| is_there(at)).count();
        assert!(found * 100 >= hashes.len() * 99, "{megabytes} MB: {found} of {} entries found", hashes.len());
        table.clear();
        assert!(hashes.iter().all(|&hash| table.probe(hash).is_none()), "{megabytes} MB: not empty after clearing");
    }
}

// ------------------------------------------------------------ tablebases

/// The Syzygy tables for the tests: the directory `TABX_SYZYGY` names, or
/// else `tools/syzygy/3-4-5` in the repository (the 3-4-5 piece set, which
/// is not part of it). `None`, with a note, if there are none, and the tests
/// that need them pass without checking anything.
fn test_tablebases() -> Option<crate::tablebase::Tablebases> {
    let dir = std::env::var("TABX_SYZYGY")
        .unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/tools/syzygy/3-4-5").to_string());
    if !std::path::Path::new(&dir).is_dir() {
        eprintln!("skipped: no Syzygy tables in {dir} (TABX_SYZYGY can name another directory)");
        return None;
    }
    let tables = crate::tablebase::Tablebases::load(&dir, &mut |_| {});
    assert!(tables.as_ref().is_some_and(|t| t.max_pieces() == 5), "{dir} does not have the 3-4-5 piece tables");
    tables
}

/// The value of the position after `mv` for the side that played it, by the
/// tables (5-valued, as after a capture or pawn move), a mate or stalemate
/// included.
fn wdl_after(tables: &crate::tablebase::Tablebases, pos: &Position, mv: Move) -> i32 {
    let mut child = *pos;
    child.make_move(mv);
    if legal_moves(&child).is_empty() {
        return if child.in_check() { 2 } else { 0 };
    }
    -tables.probe_wdl(&child).unwrap_or_else(|| panic!("no value for {}", child.fen(false)))
}

#[test]
fn tablebase_probes_of_known_positions() {
    let Some(tables) = test_tablebases() else { return };
    let wdl = |fen: &str| tables.probe_wdl(&Position::from_fen(fen).unwrap());
    let dtz = |fen: &str| tables.probe_dtz(&Position::from_fen(fen).unwrap());
    // King and queen against king, either side to move.
    assert_eq!(wdl("8/8/8/8/8/2k5/8/KQ6 w - - 0 1"), Some(2));
    assert_eq!(wdl("8/8/8/8/8/2k5/8/KQ6 b - - 0 1"), Some(-2));
    // Bishop and knight win, rook against rook is a draw, bare kings too.
    assert_eq!(wdl("8/8/8/4k3/8/8/8/KBN5 w - - 0 1"), Some(2));
    assert_eq!(wdl("8/8/4k3/8/8/2K5/R7/7r w - - 0 1"), Some(0));
    assert_eq!(wdl("8/8/8/8/8/8/8/K6k w - - 0 1"), Some(0));
    // Two bishops against a pawn about to promote: Black loses unless it
    // promotes to a knight, and then the fifty-move rule saves it.
    assert_eq!(wdl("8/6B1/8/8/B7/8/K1pk4/8 b - - 0 1"), Some(-1));
    // After the knight promotion: a win that the fifty-move rule spoils.
    assert_eq!(wdl("8/6B1/8/8/B7/8/K2k4/2n5 w - - 0 1"), Some(1));
    // Distances to zeroing: a mated side has -1, a quick win little more
    // than its mate, a cursed win over 100.
    assert_eq!(dtz("k7/1Q6/1K6/8/8/8/8/8 b - - 0 1"), Some(-1));
    let quick = dtz("8/8/8/8/8/2k5/8/KQ6 w - - 0 1").unwrap();
    assert!((1..=30).contains(&quick), "{quick}");
    let cursed = dtz("8/6B1/8/8/B7/8/K2k4/2n5 w - - 0 1").unwrap();
    assert!(cursed > 100, "{cursed}");
    // Not probed: castling rights, and more pieces than the tables have.
    assert_eq!(wdl("r3k3/8/8/8/8/8/8/4K3 b q - 0 1"), None);
    assert_eq!(wdl("r3k3/8/8/8/8/8/8/4K3 b - - 0 1"), Some(2));
    assert_eq!(wdl("4k3/p7/8/7r/8/5Q2/8/3KN3 w - - 0 1"), None);
}

/// The score the search gives a tablebase result, with and without the
/// fifty-move rule.
#[test]
fn tablebase_scores() {
    use crate::search::{MATE_BOUND, TB_VALUE, TB_WIN_BOUND, wdl_score};
    use crate::tt::Bound;
    let draw = 3;
    assert_eq!(wdl_score(2, true, 7, draw), (TB_VALUE - 7, Bound::Lower));
    assert_eq!(wdl_score(-2, true, 7, draw), (-(TB_VALUE - 7), Bound::Upper));
    assert_eq!(wdl_score(0, true, 7, draw), (draw, Bound::Exact));
    // Cursed wins and blessed losses: draws by the rule, else wins and losses.
    assert_eq!(wdl_score(1, true, 7, draw), (draw + 2, Bound::Exact));
    assert_eq!(wdl_score(-1, true, 7, draw), (draw - 2, Bound::Exact));
    assert_eq!(wdl_score(1, false, 7, draw), (TB_VALUE - 7, Bound::Lower));
    assert_eq!(wdl_score(-1, false, 7, draw), (-(TB_VALUE - 7), Bound::Upper));
    assert_eq!(wdl_score(0, false, 7, draw), (draw, Bound::Exact));
    // The band lies above every evaluation and below every mate, at any ply.
    for ply in 0..crate::search::MAX_PLY {
        let (score, _) = wdl_score(2, true, ply, 0);
        assert!((TB_WIN_BOUND..MATE_BOUND).contains(&score));
    }
    const { assert!(TB_WIN_BOUND > 30_000 + 192 + 900 + 350, "an evaluation and the margins added to it") };
}

/// Thousands of random positions of up to five pieces: the value the
/// tables give each (win, draw or loss, the fifty-move rule aside) must be
/// the best of the values of its moves, which the search finds by probing
/// the positions after them, from smaller tables after captures. This
/// checks the tables and how positions are handed to the prober, en passant
/// captures included, against each other.
#[test]
fn tablebase_values_agree_with_their_moves() {
    let Some(tables) = test_tablebases() else { return };
    let mut rng = Rng(0x7AB1_EBA5_E5EE_D123);
    let (mut checked, mut with_en_passant, mut decisive) = (0, 0, 0);
    while checked < 4000 {
        // Two kings and one to three other pieces anywhere, pawns not on the
        // first or last rank. Every fourth position starts with a pawn that
        // can move two squares next to an enemy pawn that can then take it
        // en passant, and the pawn moves.
        let mut board = [None; 64];
        let white = rng.below(2) == 0;
        let (us, them) = if white { (Color::White, Color::Black) } else { (Color::Black, Color::White) };
        let mut double_push = None;
        if checked % 4 == 0 {
            let file = rng.below(8);
            let beside = if file == 0 || (file < 7 && rng.below(2) == 0) { file + 1 } else { file - 1 };
            let (from, to, enemy) = if white { (8 + file, 24 + file, 24 + beside) } else { (48 + file, 32 + file, 32 + beside) };
            board[from] = Some(Piece::new(us, PieceType::Pawn));
            board[enemy] = Some(Piece::new(them, PieceType::Pawn));
            double_push = Some((Square(from as u8), Square(to as u8)));
        }
        let mut pieces = vec![Piece::new(Color::White, PieceType::King), Piece::new(Color::Black, PieceType::King)];
        let others = board.iter().filter(|p| p.is_some()).count();
        for _ in 0..1 + rng.below(3 - others.min(2)) {
            let pt = [PieceType::Pawn, PieceType::Pawn, PieceType::Knight, PieceType::Bishop, PieceType::Rook, PieceType::Queen]
                [rng.below(6)];
            pieces.push(Piece::new(if rng.below(2) == 0 { Color::White } else { Color::Black }, pt));
        }
        for piece in pieces {
            loop {
                let sq = rng.below(64);
                let back_rank = !(8..56).contains(&sq);
                if board[sq].is_none() && !(piece.piece_type() == PieceType::Pawn && back_rank) {
                    board[sq] = Some(piece);
                    break;
                }
            }
        }
        let mut fen = String::new();
        for rank in (0..8).rev() {
            let mut empty = 0;
            for file in 0..8 {
                match board[rank * 8 + file] {
                    None => empty += 1,
                    Some(piece) => {
                        if empty > 0 {
                            fen.push_str(&empty.to_string());
                            empty = 0;
                        }
                        fen.push(piece.to_char());
                    }
                }
            }
            if empty > 0 {
                fen.push_str(&empty.to_string());
            }
            if rank > 0 {
                fen.push('/');
            }
        }
        fen.push_str(if white { " w - - 0 1" } else { " b - - 0 1" });
        let Ok(mut pos) = Position::from_fen(&fen) else { continue };
        if let Some((from, to)) = double_push {
            let Some(&mv) = legal_moves(&pos).iter().find(|mv| mv.from() == from && mv.to() == to) else { continue };
            pos.make_move(mv);
        }
        let moves = legal_moves(&pos);
        if moves.is_empty() {
            continue;
        }
        // The prober sees the same moves.
        use shakmaty::Position as _;
        let chess = crate::tablebase::to_chess(&pos).unwrap_or_else(|| panic!("not converted: {}", pos.fen(false)));
        assert_eq!(chess.legal_moves().len(), moves.len(), "moves of {}", pos.fen(false));

        let value = tables.probe_wdl(&pos).unwrap_or_else(|| panic!("no value for {}", pos.fen(false))).signum();
        let best = moves.iter().map(|&mv| wdl_after(&tables, &pos, mv).signum()).max().unwrap();
        assert_eq!(value, best, "{}", pos.fen(false));
        with_en_passant += (pos.ep() != Square::NONE) as usize;
        decisive += (value != 0) as usize;
        checked += 1;
    }
    eprintln!("{checked} positions, {with_en_passant} with en passant, {decisive} won or lost");
    assert!(with_en_passant >= 50 && decisive >= 1000, "{with_en_passant} {decisive}");
}

/// Searches `fen` to `depth` with the tables and `threads` threads.
fn search_with_tables(
    tables: Option<crate::tablebase::Tablebases>,
    settings: crate::tablebase::Settings,
    fen: &str,
    depth: i32,
    threads: usize,
) -> (crate::search::SearchResult, u64) {
    use crate::search::{self, Limits, Report, Shared, ThreadData};
    use std::sync::atomic::Ordering;
    let mut shared = Shared::new(16);
    shared.tablebases = tables;
    shared.tb_settings = settings;
    let mut threads: Vec<ThreadData> = (0..threads).map(|_| ThreadData::new()).collect();
    let mut limits = Limits::new();
    limits.depth = depth;
    let report = Report { chess960: false, print: false, multipv: 1 };
    let pos = Position::from_fen(fen).unwrap();
    let result = search::run(&shared, &mut threads, &pos, &[], &limits, report);
    (result, shared.tb_hits.load(Ordering::Relaxed))
}

/// At a root in the tables the search keeps the result the tables promise:
/// it does not throw a win away, also not by taking the last pawn of a king
/// and two knights against king and pawn, which a search without the tables
/// likes to do here; and it does not lose a draw.
#[test]
fn tablebase_root_keeps_the_result() {
    let Some(tables) = test_tablebases() else { return };
    let positions = [
        // Wins, some where taking the pawn would draw.
        "K7/p1N3N1/8/8/8/8/8/1k6 w - - 0 1",
        "2k5/8/3K4/3NN3/5p2/8/8/8 w - - 0 1",
        "7K/k7/8/5p2/8/4N2N/8/8 w - - 0 1",
        "8/8/4N3/5K2/2p4k/8/N7/8 w - - 0 1",
        "8/8/8/8/8/2k5/8/KQ6 w - - 0 1",
        "8/8/8/4k3/8/8/8/KBN5 w - - 0 1",
        // Draws that some moves lose.
        "8/k5p1/4N3/8/2K5/8/2N5/8 b - - 0 1",
        "4R3/8/8/8/7K/4P3/7k/6r1 b - - 0 1",
        "8/4p3/1N4N1/7K/8/8/8/3k4 b - - 0 1",
        "8/8/4k3/8/8/2K5/R7/7r w - - 0 1",
    ];
    for (i, fen) in positions.into_iter().enumerate() {
        let pos = Position::from_fen(fen).unwrap();
        let expected = tables.probe_wdl(&pos).unwrap();
        let tables = test_tablebases().unwrap();
        let threads = 1 + i % 2;
        let (result, _) = search_with_tables(Some(tables), crate::tablebase::Settings::DEFAULT, fen, 10, threads);
        let kept = wdl_after(&test_tablebases().unwrap(), &pos, result.best_move);
        assert_eq!(kept, expected, "{} in {fen}", result.best_move.to_uci(false));
    }
}

/// Inside the search, positions after a capture into the tables are probed:
/// here the queen takes a rook and the rest is a won ending of five pieces,
/// as many as the largest tables have. The win is found at once, one ply
/// from the root, and keeps that distance.
#[test]
fn tablebase_probes_inside_the_search() {
    use crate::search::{TB_VALUE, TB_WIN_BOUND};
    use crate::tablebase::Settings;
    if test_tablebases().is_none() {
        return;
    }
    let fen = "4k3/p7/8/7r/8/5Q2/8/3KN3 w - - 0 1";
    for depth in [2, 8] {
        let (result, hits) = search_with_tables(test_tablebases(), Settings::DEFAULT, fen, depth, 1);
        assert!(hits > 0, "depth {depth}");
        assert_eq!(result.score, TB_VALUE - 1, "depth {depth}");
        assert_eq!(result.best_move.to_uci(false), "f3h5", "depth {depth}");
    }
    // No probes with the limit at 0, nor without the tables.
    let no_probes = Settings { probe_limit: 0, ..Settings::DEFAULT };
    let (result, hits) = search_with_tables(test_tablebases(), no_probes, fen, 8, 1);
    assert!(hits == 0 && result.score < TB_WIN_BOUND, "{hits} {}", result.score);
    let (result, hits) = search_with_tables(None, Settings::DEFAULT, fen, 8, 1);
    assert!(hits == 0 && result.score < TB_WIN_BOUND, "{hits} {}", result.score);
}

/// The ranking of the root moves, with and without the fifty-move rule, and
/// from the WDL tables alone.
#[test]
fn tablebase_root_ranking() {
    use crate::search::TB_VALUE;
    use crate::tablebase::{Settings, Tablebases, rank_root_moves};
    let Some(tables) = test_tablebases() else { return };
    let rank = |tables: &Tablebases, fen: &str, rule50: bool| {
        let settings = Settings { rule50, ..Settings::DEFAULT };
        rank_root_moves(Some(tables), settings, &Position::from_fen(fen).unwrap(), &[])
    };
    let half_pawn = crate::search::from_centipawns(50);

    // A win: the ranking decides, the search need not probe.
    let tb = rank(&tables, "8/8/8/8/8/2k5/8/KQ6 w - - 0 1", true);
    assert!(tb.root_in_tb && tb.cardinality == 0);
    assert_eq!(tb.moves[0].score, TB_VALUE);
    assert!(tb.moves.windows(2).all(|pair| pair[0].rank >= pair[1].rank));
    // The blessed loss: only the knight promotion saves Black, by the rule.
    let blessed = "8/6B1/8/8/B7/8/K1pk4/8 b - - 0 1";
    let tb = rank(&tables, blessed, true);
    assert_eq!(tb.moves[0].mv.to_uci(false), "c2c1n");
    assert!(tb.moves[0].score < 0 && tb.moves[0].score >= -half_pawn, "{}", tb.moves[0].score);
    assert!(tb.moves[1].rank < tb.moves[0].rank && tb.moves[1].score == -TB_VALUE);
    assert_eq!(rank(&tables, blessed, false).moves[0].score, -TB_VALUE);
    // The cursed win after it.
    let cursed = "8/6B1/8/8/B7/8/K2k4/2n5 w - - 0 1";
    let tb = rank(&tables, cursed, true);
    assert!(tb.moves[0].score > 0 && tb.moves[0].score <= half_pawn, "{}", tb.moves[0].score);
    assert_eq!(rank(&tables, cursed, false).moves[0].score, TB_VALUE);
    // A win with 80 plies gone without a capture or pawn move is still one if
    // it can be completed in time, and its moves are told apart by the time it takes.
    let tb = rank(&tables, "8/8/8/8/8/2k5/8/KQ6 w - - 80 41", true);
    assert_eq!(tb.moves[0].score, TB_VALUE);
    // At 90 there is no longer time to mate: a win spoiled by the rule. At
    // 99 every move completes the hundred plies, and all of them draw.
    let tb = rank(&tables, "8/8/8/8/8/2k5/8/KQ6 w - - 90 46", true);
    assert!(tb.moves[0].score > 0 && tb.moves[0].score <= half_pawn, "{}", tb.moves[0].score);
    let tb = rank(&tables, "8/8/8/8/8/2k5/8/KQ6 w - - 99 50", true);
    assert!(tb.moves.iter().all(|m| m.rank == 0 && m.score == 0), "{tb:?}");
    // Bishop and knight: with three or four pieces and neither queen nor rook
    // the moves are ranked by their distance to mate, the shortest first. At
    // 60 the mate takes too long.
    let kbnk = "8/8/8/4k3/8/8/8/KBN5 w - - 0 1";
    let tb = rank(&tables, kbnk, true);
    let root = Position::from_fen(kbnk).unwrap();
    let child_dtz = |mv: Move| {
        let mut child = root;
        child.make_move(mv);
        tables.probe_dtz(&child).unwrap()
    };
    let winning: Vec<_> = tb.moves.iter().filter(|m| wdl_after(&tables, &root, m.mv) == 2).collect();
    assert!(winning.windows(2).any(|pair| pair[0].rank > pair[1].rank), "{tb:?}");
    let shortest = winning.iter().map(|m| child_dtz(m.mv)).max().unwrap();
    assert_eq!(child_dtz(tb.moves[0].mv), shortest);
    let tb = rank(&tables, "8/8/8/4k3/8/8/8/KBN5 w - - 60 31", true);
    assert!(tb.moves[0].score > 0 && tb.moves[0].score <= half_pawn, "{}", tb.moves[0].score);
    // A win the rule spoils is never reported as a draw, also when the
    // count is nearly used up (two knights against a pawn, spoilt at any count).
    for count in [0, 62, 90] {
        let tb = rank(&tables, &format!("8/8/8/2k5/3p4/8/5NN1/2K5 w - - {count} 70"), true);
        assert!(tb.moves[0].score > 0 && tb.moves[0].score <= half_pawn, "{count}: {}", tb.moves[0].score);
    }
    // Castling rights, or too many pieces: the root is not in the tables.
    assert!(!rank(&tables, "r3k3/8/8/8/8/8/8/4K3 b q - 0 1", true).root_in_tb);
    let tb = rank(&tables, "4k3/p7/8/7r/8/5Q2/8/3KN3 w - - 0 1", true);
    assert!(!tb.root_in_tb && tb.cardinality == 5 && tb.probe_depth == 0);

    // With the WDL tables only, the moves are ranked by them, and a win
    // still needs the probes in the search to be converted.
    #[cfg(unix)]
    {
        let dir = std::env::temp_dir().join(format!("tabx-wdl-only-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let source = std::env::var("TABX_SYZYGY")
            .unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/tools/syzygy/3-4-5").to_string());
        for entry in std::fs::read_dir(&source).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_some_and(|e| e == "rtbw") {
                std::os::unix::fs::symlink(&path, dir.join(path.file_name().unwrap())).unwrap();
            }
        }
        let wdl_only = Tablebases::load(dir.to_str().unwrap(), &mut |_| {}).unwrap();
        let tb = rank(&wdl_only, "8/8/8/8/8/2k5/8/KQ6 w - - 0 1", true);
        assert!(tb.root_in_tb && tb.cardinality == 5, "{tb:?}");
        assert_eq!(tb.moves[0].score, TB_VALUE);
        let root = Position::from_fen("8/8/8/8/8/2k5/8/KQ6 w - - 0 1").unwrap();
        let winning: Vec<_> = tb.moves.iter().take_while(|m| m.rank == tb.moves[0].rank).collect();
        assert!(winning.len() >= 10);
        assert!(winning.iter().all(|m| wdl_after(&tables, &root, m.mv) == 2));
        // A drawn root: the search does not probe.
        assert_eq!(rank(&wdl_only, "8/8/4k3/8/8/2K5/R7/7r w - - 0 1", true).cardinality, 0);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

/// Mate and tablebase scores in the transposition table are relative to the
/// node they were found in, and a result further away than the fifty-move
/// count of the node leaves room for is no longer decisive. For mates that
/// holds only while tables are loaded (see `score_from_tt`).
#[test]
fn decisive_scores_in_the_transposition_table() {
    use crate::search::{MATE, TB_VALUE, TB_WIN_BOUND, score_from_tt, score_to_tt};
    // A tablebase win found 10 plies from the root, 30 plies from the probe:
    // 20 plies from the node that stores it.
    let stored = score_to_tt(TB_VALUE - 30, 10);
    assert_eq!(stored, TB_VALUE - 20);
    assert_eq!(score_to_tt(-(TB_VALUE - 30), 10), -stored);
    for mates_too in [false, true] {
        // Read 4 plies from the root, with time enough left.
        assert_eq!(score_from_tt(stored, 4, 0, mates_too), TB_VALUE - 24);
        assert_eq!(score_from_tt(-stored, 4, 0, mates_too), -(TB_VALUE - 24));
        assert_eq!(score_from_tt(stored, 4, 80, mates_too), TB_VALUE - 24);
        // 20 plies do not fit in what is left of the hundred.
        assert_eq!(score_from_tt(stored, 4, 81, mates_too), TB_WIN_BOUND - 1);
        assert_eq!(score_from_tt(-stored, 4, 81, mates_too), -TB_WIN_BOUND + 1);
    }
    // The same for a mate 20 plies from the node, with tables loaded only.
    let mate = score_to_tt(MATE - 30, 10);
    assert_eq!(mate, MATE - 20);
    assert_eq!(score_from_tt(mate, 4, 81, false), MATE - 24);
    assert_eq!(score_from_tt(-mate, 4, 81, false), -(MATE - 24));
    assert_eq!(score_from_tt(mate, 4, 80, true), MATE - 24);
    assert_eq!(score_from_tt(mate, 4, 81, true), TB_WIN_BOUND - 1);
    assert_eq!(score_from_tt(-mate, 4, 81, true), -TB_WIN_BOUND + 1);
    // Anything else is stored as it is.
    for score in [0, 1234, -1234, TB_WIN_BOUND - 1, -TB_WIN_BOUND + 1] {
        assert_eq!(score_to_tt(score, 9), score);
        assert_eq!(score_from_tt(score, 9, 99, true), score);
    }
}

/// Searches `fen` to `depth` with one thread and the shared state `shared`
/// (its tables, settings and transposition table), `contempt` and the
/// positions of the game before it.
fn search_shared(
    shared: &crate::search::Shared,
    threads: &mut [crate::search::ThreadData],
    fen: &str,
    game_keys: &[u64],
    depth: i32,
    contempt: i32,
) -> crate::search::SearchResult {
    use crate::search::{self, Limits, Report};
    let mut limits = Limits::new();
    limits.depth = depth;
    limits.contempt = contempt;
    let report = Report { chess960: false, print: false, multipv: 1 };
    // As the UCI loop does: the previous search left the stop flag set.
    shared.stop.store(false, std::sync::atomic::Ordering::SeqCst);
    search::run(shared, threads, &Position::from_fen(fen).unwrap(), game_keys, &limits, report)
}

/// What the probes inside the search score, in positions of six pieces
/// whose moves lead into the tables.
#[test]
fn tablebase_probe_scores_in_the_search() {
    use crate::search::{Shared, TB_VALUE, TB_WIN_BOUND, ThreadData, from_centipawns};
    use crate::tablebase::Settings;
    let Some(tables) = test_tablebases() else { return };
    let mut shared = Shared::new(16);
    shared.tablebases = Some(tables);
    let mut threads = [ThreadData::new()];
    let mut search = |shared: &mut Shared, rule50: bool, fen: &str, depth: i32, contempt: i32| {
        shared.tb_settings = Settings { rule50, ..Settings::DEFAULT };
        shared.tt.clear();
        search_shared(shared, &mut threads, fen, &[], depth, contempt)
    };

    // Black must take the queen, and the rooks then win: a win the probe
    // finds one ply from the root, for the side to move there. In a
    // principal variation the search keeps it while it looks for a mate.
    let forced = "7k/8/8/r6Q/8/1K6/8/5RR1 b - - 0 1";
    for depth in [2, 3] {
        let result = search(&mut shared, true, forced, depth, 0);
        assert_eq!(result.score, -(TB_VALUE - 1), "depth {depth}");
    }

    // Taking the queen leaves a win that the fifty-move rule spoils (Black
    // promotes to a knight): a draw by the rule, a win without it.
    let cursed = "7B/6q1/8/8/B7/8/K1pk4/8 w - - 0 1";
    for depth in [2, 4] {
        let result = search(&mut shared, true, cursed, depth, 0);
        assert_eq!(result.best_move.to_uci(false), "h8g7");
        assert!(result.score.abs() <= from_centipawns(5), "depth {depth}: {}", result.score);
        let result = search(&mut shared, false, cursed, depth, 0);
        assert_eq!(result.best_move.to_uci(false), "h8g7");
        assert_eq!(result.score, TB_VALUE - 1, "depth {depth}");
    }

    // White must take the queen, and rook and pawn against rook is a draw,
    // worth the contempt like every draw.
    let drawn = "1k4r1/8/8/8/R6q/8/P7/7K w - - 0 1";
    let contempt = from_centipawns(20);
    for depth in [2, 4] {
        assert_eq!(search(&mut shared, true, drawn, depth, contempt).score, -contempt, "depth {depth}");
    }

    // Castling rights keep the root out of the tables, so the search probes;
    // but only right after a capture or pawn move. Here every king move
    // leaves rook and rook against king, a win by the tables, yet with 95
    // plies gone the fifty-move rule comes first.
    let late = "8/8/8/3k4/8/8/8/R3K2R w KQ - 95 100";
    for depth in [4, 8] {
        let result = search(&mut shared, true, late, depth, 0);
        assert!(result.score < TB_WIN_BOUND, "depth {depth}: {}", result.score);
    }
}

/// The game before the root counts: a threefold repetition draws, and a
/// position that occurred before makes the side that wins hurry.
#[test]
fn tablebase_root_and_the_game_history() {
    use crate::search::{Shared, TB_VALUE, ThreadData};
    use crate::tablebase::{Settings, rank_root_moves};
    let Some(tables) = test_tablebases() else { return };
    // The queen and the king go back and forth.
    let mut pos = Position::from_fen("8/8/8/8/8/5k2/8/KQ6 w - - 0 1").unwrap();
    let mut keys = Vec::new();
    let play = |pos: &mut Position, keys: &mut Vec<u64>, moves: &[&str]| {
        for text in moves {
            keys.push(pos.hash());
            let mv = parse_uci_move(pos, text).unwrap();
            pos.make_move(mv);
        }
    };

    // White to move in the starting position again: the wins rank lower
    // than sure wins, ordered by how long they take, so that the search
    // makes progress. They still are wins.
    play(&mut pos, &mut keys, &["b1b2", "f3f4", "b2b1", "f4f3"]);
    let fresh = rank_root_moves(Some(&tables), Settings::DEFAULT, &pos, &[]);
    let repeated = rank_root_moves(Some(&tables), Settings::DEFAULT, &pos, &keys);
    assert!(repeated.moves[0].rank < fresh.moves[0].rank, "{repeated:?}");
    assert_eq!(repeated.moves[0].score, TB_VALUE);

    // Black to move, and Kf3 repeats the position for the third time: the
    // only move that does not lose.
    play(&mut pos, &mut keys, &["b1b2", "f3f4", "b2b1"]);
    let tb = rank_root_moves(Some(&tables), Settings::DEFAULT, &pos, &keys);
    assert_eq!(tb.moves[0].mv.to_uci(false), "f4f3");
    assert_eq!((tb.moves[0].rank, tb.moves[0].score), (0, 0));
    assert!(tb.moves[1..].iter().all(|m| m.score == -TB_VALUE), "{tb:?}");
    let mut shared = Shared::new(16);
    shared.tablebases = Some(tables);
    let mut threads = [ThreadData::new()];
    // The search agrees; from depth 2 on it sees the repetition itself (the
    // quiescence search at depth 1 does not look for repetitions).
    for depth in [1, 2, 6] {
        let result = search_shared(&shared, &mut threads, &pos.fen(false), &keys, depth, 0);
        assert_eq!(result.best_move.to_uci(false), "f4f3", "depth {depth}");
        assert!(depth == 1 || result.score == 0, "depth {depth}: {}", result.score);
    }
}

/// A mate found for a position with a low fifty-move count does not hold
/// when the same position comes back with a high one. Searched first at 0,
/// then at 96, Black has to see that only Qd4+ still wins: after the
/// rook check Ra3+ White gets away with Kb4 until the count runs out. The
/// limit of four pieces stands in for a root with more pieces than the
/// tables.
#[test]
fn tablebase_mates_from_a_lower_count() {
    use crate::search::{Shared, ThreadData};
    use crate::tablebase::Settings;
    let Some(tables) = test_tablebases() else { return };
    let mut shared = Shared::new(16);
    shared.tablebases = Some(tables);
    shared.tb_settings = Settings { probe_limit: 4, ..Settings::DEFAULT };
    let mut threads = [ThreadData::new()];
    for count in [0, 96] {
        let fen = format!("7k/8/1R6/4q3/K7/3r4/8/8 b - - {count} 60");
        let result = search_shared(&shared, &mut threads, &fen, &[], 9, 0);
        if count == 96 {
            assert_eq!(result.best_move.to_uci(false), "e5d4");
        }
    }
}
