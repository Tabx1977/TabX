//! Probes from stored positions: `tabx probes`.
//!
//! A probe is the position after one random move, searched once (see
//! `datagen`): what a search evaluates most of the time and what games
//! between equals hardly contain. `tabx datagen --probes` makes them beside
//! the games it plays. This makes them from positions that are there
//! already, the records of earlier games, so that every search goes into a
//! probe:
//!
//!     tabx probes --in FILE --out FILE [--skip N] [--positions N]
//!                 [--threads N] [--nodes N] [--hash MB] [--seed N] [--moves 0]
//!                 [--screen N] [--audit FILE]
//!
//! Every record of the input (from the `--skip`-th on, so that several runs
//! can share a file) is set up as a position, one of its legal moves is
//! played at random, and if the position after it is quiet (not in check, and
//! the search's best move there is no capture or promotion) it is written as
//! a record with the search's score, bit 3 of the marks set and a result
//! drawn from the score.
//!
//! About half of the positions are not quiet, and nearly all of those are
//! known for it after a few hundred nodes: the random move left something to
//! be taken. A first look with `--screen` nodes (1/32 of `--nodes` unless
//! given, 0 for none) is taken before the search and drops them there,
//! which makes a probe cost 9,200 nodes instead of 15,500. It also drops
//! one probe in nineteen: positions where a full search plays a quiet move
//! although a capture looked best at first (see `datagen::probe`). With
//! `--audit FILE` it drops nothing: every position is searched in full, and
//! the probes the first look would have cost are written to FILE instead,
//! to see what they are.
//!
//! With `--moves 0` no move is played: the stored position itself is
//! searched again, with whatever `--nodes` says, and written with the new
//! score and the result and marks it had. That gives a position of a real
//! game the label of a deeper search than the game could afford. A probe
//! (bit 3 of the marks) has no game whose result it could keep: its result
//! was drawn from its old score, so it gets one drawn from the new score.
//! A position that is not quiet at the new depth is left out.
//!
//! A record does not say who may still castle, where a pawn could be taken
//! en passant or what went before. The position is set up with the castling
//! rights that a king and a rook on their home squares suggest, without en
//! passant and without history. A network does not see these things either,
//! so the score is what it would be asked to learn for the position in the
//! commonest of the cases it stands for.

use crate::datagen::{self, ProbeBudget, RECORD_SIZE, Rng};
use crate::movegen::{MoveList, generate_all};
use crate::position::Position;
use crate::search::{Report, Shared, ThreadData};
use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

pub struct Config {
    pub input: String,
    pub out: String,
    /// Records to pass over at the start of the input.
    pub skip: u64,
    /// Stop once this many probes have been written.
    pub positions: u64,
    pub threads: usize,
    /// Node budget of a probe's search (it finishes its current iteration).
    pub nodes: u64,
    pub hash_mb: usize,
    pub seed: u64,
    /// Random moves played before the search: 1 for a probe, 0 to search the
    /// stored position itself again.
    pub moves: u8,
    /// Node budget of the first look, 0 for none.
    pub screen: u64,
    /// Where the probes go that the first look would have dropped; if this
    /// is not empty the first look drops nothing.
    pub audit: String,
}

type Record = [u8; RECORD_SIZE];

/// Records a thread takes from the input at a time. Its searcher's hash
/// table and move statistics are cleared between two such lots.
const LOT: usize = 64;

/// The position of a record, with White to move: a record shows the board
/// from the mover's side, so the mover becomes White. `None` if the record
/// does not hold a legal position.
/// What a stored record searched again (`--moves 0`) keeps of the original
/// besides its position: its marks, and the result of its game. A probe has
/// no game; its result was drawn from its old score, so it keeps the one
/// that `datagen::probe` drew from the new score instead.
pub fn keep_marks(old: &Record, again: &mut Record) {
    if old[31] & 1 << 3 == 0 {
        again[26] = old[26];
    }
    again[29..32].copy_from_slice(&old[29..32]);
}

pub fn position_of(record: &Record) -> Option<Position> {
    let mut occupied = u64::from_le_bytes(record[0..8].try_into().unwrap());
    let mut board = [' '; 64];
    let mut index = 0;
    while occupied != 0 {
        if index == 32 {
            return None;
        }
        let sq = occupied.trailing_zeros() as usize;
        occupied &= occupied - 1;
        let nibble = (record[8 + index / 2] >> (4 * (index & 1))) & 15;
        let letter = *['p', 'n', 'b', 'r', 'q', 'k'].get((nibble & 7) as usize)?;
        board[sq] = if nibble & 8 != 0 { letter } else { letter.to_ascii_uppercase() };
        index += 1;
    }
    let mut fen = String::with_capacity(90);
    for rank in (0..8).rev() {
        let mut empty = 0;
        for file in 0..8 {
            match board[rank * 8 + file] {
                ' ' => empty += 1,
                piece => {
                    if empty > 0 {
                        fen.push(char::from(b'0' + empty));
                        empty = 0;
                    }
                    fen.push(piece);
                }
            }
        }
        if empty > 0 {
            fen.push(char::from(b'0' + empty));
        }
        if rank > 0 {
            fen.push('/');
        }
    }
    // Castling as far as kings and rooks on their home squares allow it.
    let mut rights = String::new();
    for (king, rook, letter) in [(4, 7, 'K'), (4, 0, 'Q'), (60, 63, 'k'), (60, 56, 'q')] {
        let (k, r) = if letter.is_ascii_uppercase() { ('K', 'R') } else { ('k', 'r') };
        if board[king] == k && board[rook] == r {
            rights.push(letter);
        }
    }
    if rights.is_empty() {
        rights.push('-');
    }
    fen.push_str(" w ");
    fen.push_str(&rights);
    fen.push_str(" - 0 1");
    Position::from_fen(&fen).ok()
}

pub fn run(cfg: Config) {
    let mut input = match File::open(&cfg.input) {
        Ok(file) => file,
        Err(e) => {
            eprintln!("cannot open {}: {e}", cfg.input);
            return;
        }
    };
    if let Err(e) = input.seek(SeekFrom::Start(cfg.skip * RECORD_SIZE as u64)) {
        eprintln!("cannot skip {} records of {}: {e}", cfg.skip, cfg.input);
        return;
    }
    let out = match OpenOptions::new().create(true).append(true).open(&cfg.out) {
        Ok(file) => BufWriter::with_capacity(1 << 20, file),
        Err(e) => {
            eprintln!("cannot open {}: {e}", cfg.out);
            return;
        }
    };
    let audit = if cfg.audit.is_empty() {
        None
    } else {
        match OpenOptions::new().create(true).append(true).open(&cfg.audit) {
            Ok(file) => Some(Mutex::new(BufWriter::with_capacity(1 << 20, file))),
            Err(e) => {
                eprintln!("cannot open {}: {e}", cfg.audit);
                return;
            }
        }
    };
    let first_look = match (cfg.screen, &audit) {
        (0, _) => "no first look".to_string(),
        (screen, None) => format!("a first look of {screen} nodes"),
        (screen, Some(_)) => format!("a first look of {screen} nodes that drops nothing (what it would cost goes to {})", cfg.audit),
    };
    println!(
        "probes: {} threads, {} nodes a search, {first_look}, {}, target {} records, from {} (record {} on), writing to {}",
        cfg.threads,
        cfg.nodes,
        if cfg.moves == 0 { "the stored positions themselves" } else { "one random move off the stored positions" },
        cfg.positions,
        cfg.input,
        cfg.skip,
        cfg.out
    );
    let budget = ProbeBudget { nodes: cfg.nodes, screen: cfg.screen, audit: audit.is_some() };
    let reader = Mutex::new(BufReader::with_capacity(1 << 20, input));
    let writer = Mutex::new(out);
    let (read, written) = (AtomicU64::new(0), AtomicU64::new(0));
    // Nodes searched, positions the first look found not quiet, and the probes among them (with `--audit`).
    let (nodes, screened, lost) = (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
    let done = AtomicBool::new(false);
    let start = Instant::now();

    std::thread::scope(|scope| {
        for id in 0..cfg.threads {
            let (cfg, reader, writer, read, written, done) = (&cfg, &reader, &writer, &read, &written, &done);
            let (audit, nodes, screened, lost) = (&audit, &nodes, &screened, &lost);
            std::thread::Builder::new()
                .stack_size(crate::uci::SEARCH_STACK_SIZE)
                .spawn_scoped(scope, move || {
                    let mut rng = Rng::new(cfg.seed, id);
                    let mut shared = Shared::new(cfg.hash_mb);
                    let mut td = ThreadData::new();
                    let report = Report { chess960: true, print: false, multipv: 1 };
                    let mut lot = vec![0u8; LOT * RECORD_SIZE];
                    let mut legal = MoveList::new();
                    let mut probes: Vec<Record> = Vec::with_capacity(LOT);
                    // With `--audit`, the probes the first look would have dropped.
                    let mut costs: Vec<Record> = Vec::new();
                    while !done.load(Ordering::Relaxed) {
                        // Whole records only: a partial read at the end of the file ends the run.
                        let got = {
                            let mut reader = reader.lock().unwrap();
                            let mut got = 0;
                            while got < lot.len() {
                                match reader.read(&mut lot[got..]) {
                                    Ok(0) => break,
                                    Ok(n) => got += n,
                                    Err(e) => panic!("failed to read {}: {e}", cfg.input),
                                }
                            }
                            got / RECORD_SIZE
                        };
                        if got == 0 {
                            done.store(true, Ordering::Relaxed);
                            break;
                        }
                        read.fetch_add(got as u64, Ordering::Relaxed);
                        shared.tt.clear();
                        td.clear();
                        probes.clear();
                        costs.clear();
                        let (mut lot_nodes, mut lot_screened) = (0, 0);
                        for record in lot[..got * RECORD_SIZE].chunks_exact(RECORD_SIZE) {
                            let Some(pos) = position_of(record.try_into().unwrap()) else { continue };
                            legal.clear();
                            generate_all(&pos, &mut legal);
                            if legal.is_empty() {
                                continue;
                            }
                            let probed = if cfg.moves == 0 {
                                let mut probed =
                                    datagen::probe(budget, &mut rng, &mut shared, &mut td, &pos, &[], report);
                                if let Some(again) = &mut probed.record {
                                    keep_marks(record.try_into().unwrap(), again);
                                }
                                probed
                            } else {
                                let mut next = pos;
                                next.make_move(legal[rng.below(legal.len())]);
                                let keys = [pos.hash()];
                                let mut probed =
                                    datagen::probe(budget, &mut rng, &mut shared, &mut td, &next, &keys, report);
                                if let Some(record) = &mut probed.record {
                                    // Black is to move after White's random move; a probe.
                                    record[31] = 1 | 1 << 3;
                                }
                                probed
                            };
                            lot_nodes += probed.nodes;
                            lot_screened += probed.screened as u64;
                            match probed.record {
                                Some(record) if probed.screened => costs.push(record),
                                Some(record) => probes.push(record),
                                None => {}
                            }
                        }
                        nodes.fetch_add(lot_nodes, Ordering::Relaxed);
                        screened.fetch_add(lot_screened, Ordering::Relaxed);
                        if let Some(audit) = audit {
                            let mut audit = audit.lock().unwrap();
                            for record in &costs {
                                audit.write_all(record).expect("failed to write the first look's costs");
                            }
                            lost.fetch_add(costs.len() as u64, Ordering::Relaxed);
                        }
                        let mut out = writer.lock().unwrap();
                        if done.load(Ordering::Relaxed) {
                            break;
                        }
                        for record in &probes {
                            out.write_all(record).expect("failed to write probes");
                        }
                        let total = written.fetch_add(probes.len() as u64, Ordering::Relaxed) + probes.len() as u64;
                        if total >= cfg.positions {
                            done.store(true, Ordering::Relaxed);
                        }
                    }
                })
                .expect("failed to spawn a probe thread");
        }

        // Progress report from the calling thread.
        let mut last = Instant::now();
        while !done.load(Ordering::Relaxed) {
            std::thread::sleep(Duration::from_millis(200));
            if last.elapsed() >= Duration::from_secs(30) {
                last = Instant::now();
                let (r, w) = (read.load(Ordering::Relaxed), written.load(Ordering::Relaxed));
                let secs = start.elapsed().as_secs_f64();
                println!(
                    "{w} probes from {r} positions (the input is at record {}), {:.0} probes/s, {:.0} nodes a probe, {:.1} min elapsed",
                    cfg.skip + r,
                    w as f64 / secs,
                    nodes.load(Ordering::Relaxed) as f64 / w.max(1) as f64,
                    secs / 60.0
                );
            }
        }
    });

    writer.into_inner().unwrap().flush().expect("failed to write probes");
    if let Some(audit) = audit {
        audit.into_inner().unwrap().flush().expect("failed to write the first look's costs");
    }
    let (r, w) = (read.load(Ordering::Relaxed), written.load(Ordering::Relaxed));
    let (nodes, screened, lost) =
        (nodes.load(Ordering::Relaxed), screened.load(Ordering::Relaxed), lost.load(Ordering::Relaxed));
    println!(
        "done: {w} probes from {r} positions (the input is at record {}) in {:.1} min, {:.0} nodes a probe",
        cfg.skip + r,
        start.elapsed().as_secs_f64() / 60.0,
        nodes as f64 / w.max(1) as f64
    );
    if cfg.screen > 0 && cfg.audit.is_empty() {
        println!("the first look dropped {screened} positions");
    } else if cfg.screen > 0 {
        println!(
            "the first look would have dropped {screened} positions, {lost} of them probes ({:.1}% of the {} probes of both files)",
            100.0 * lost as f64 / (w + lost).max(1) as f64,
            w + lost
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Color;

    /// A record set up again is the position it was made from, seen from the
    /// mover's side, with the castling rights its kings and rooks suggest.
    #[test]
    fn a_record_becomes_its_position_again() {
        for fen in [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 10",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 10",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 11",
            "4k2r/1pb2ppp/1p2p3/1R1p4/3P4/2r1PN2/P4PPP/1R4K1 b k - 3 22",
        ] {
            let pos = Position::from_fen(fen).unwrap();
            let record = datagen::pack(&pos, 0, 1);
            let again = position_of(&record).expect("a legal position");
            assert_eq!(again.stm(), Color::White);
            // Packing the position again gives the same record: the same
            // pieces on the same squares from the mover's side.
            assert_eq!(datagen::pack(&again, 0, 1)[..29], record[..29], "{fen}");
            let rights = again.fen(false);
            let rights = rights.split(' ').nth(2).unwrap();
            let expected = match fen {
                f if f.contains("KQkq") => "KQkq",
                // Black to move with only the k right: it is the mover's, so White's here.
                f if f.contains(" b k ") => "K",
                _ => "-",
            };
            assert_eq!(rights, expected, "{fen}");
        }
        // Not a position: two kings of the same side and none of the other.
        let mut broken = datagen::pack(&Position::startpos(), 0, 1);
        broken[8..24].fill(0x55);
        assert!(position_of(&broken).is_none());
    }

    /// Searched again, a game's position keeps the game's result and a
    /// probe keeps the result drawn from its new score; both keep their marks.
    #[test]
    fn a_probe_searched_again_takes_its_result_from_the_new_score() {
        let pos = Position::startpos();
        for (marks, kept) in [(0u8, 1u8), (1 | 1 << 1, 1), (1 << 2, 1), (1 << 3, 2), (1 | 1 << 3, 2)] {
            let mut old = datagen::pack(&pos, -350, 1);
            old[29..31].copy_from_slice(&17u16.to_le_bytes());
            old[31] = marks;
            // The new search: a better score and a result drawn from it, no marks.
            let mut again = datagen::pack(&pos, 420, 2);
            keep_marks(&old, &mut again);
            assert_eq!(again[26], kept, "marks {marks:#b}");
            assert_eq!(again[24..26], 420i16.to_le_bytes(), "the new score");
            assert_eq!(again[29..32], old[29..32], "the ply and the marks");
            assert_eq!(again[..24], old[..24], "the position");
        }
    }
}
