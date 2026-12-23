//! Self-play training data generation for the neural network evaluation.
//!
//! Every thread plays games against itself from randomised openings with a
//! small fixed node budget per move, and records quiet positions together with
//! the search score and the final game result.
//!
//! An opening is either a number of random moves from the start position
//! (the default: 8 or 9) or a position from a file of openings (`--book`),
//! followed by at most a few random moves. Random moves alone give positions
//! that look nothing like the ones that come up in real games: pieces and
//! kings wander, nobody castles. A network trained only on such games has
//! seen little normal development, and it showed in its play.
//!
//! A game is played with a searcher that starts empty, so the same start
//! gives the same game, move for move. A start is therefore used once in a
//! run: if it comes up again, another line of the same book or other random
//! moves are drawn. (A book of 88,609 lines had each of its lines played six
//! times over in a round of three million games, wherever no random move
//! followed, and a sixth of the round's positions were copies.) A book
//! without random moves after it has one game for each of its lines and no
//! more. The starts are kept in a file beside the output (`FILE.starts`,
//! eight bytes each), so a run that goes on writing to a file after another
//! was stopped does not play that one's games again; delete it together
//! with the output. Runs that write at the same time do not know of each
//! other; give each a part of the books with `--book-part I/N`, the lines
//! whose number leaves the remainder I - 1 when divided by N.
//!
//! Output format: a flat file of 32-byte records (little endian), always from
//! the point of view of the side to move ("us"). If Black is to move the
//! board is mirrored vertically so that "us" always plays up the board.
//!
//! | bytes | field                                                            |
//! |-------|------------------------------------------------------------------|
//! | 0..8  | occupancy bitboard (after mirroring)                             |
//! | 8..24 | one nibble per occupied square in ascending square order:        |
//! |       | bit 3 = piece belongs to the opponent, bits 0-2 = piece type     |
//! | 24..26| search score in centipawns (i16), from our point of view         |
//! | 26    | game result from our point of view: 0 loss, 1 draw, 2 win        |
//! | 27    | our king square                                                  |
//! | 28    | opponent king square, as seen from the opponent's side (^ 56)    |
//! | 29..31| plies played in the game before this position (u16)              |
//! | 31    | bit 0 = Black is to move (the board was mirrored),               |
//! |       | bit 1 = first record of its game,                                |
//! |       | bit 2 = the game is a side line (see below),                     |
//! |       | bit 3 = the position is a probe (see below)                      |
//!
//! The last three bytes are spare in the trainer's format and ignored by it,
//! except the probe mark with `layered --probe-score-only`. A game's records
//! are written together and in order: unshuffled, these bytes tell games apart.
//!
//! With `--side-lines PERCENT` every position of a game has that chance of
//! starting a side line: a random move other than the one played, and from
//! there a game of its own with its own result. Games between equal sides
//! from level openings stay level for long; a search spends most of its
//! time behind a move nobody would play, and these games show what stands
//! there. Most random moves simply lose a piece, which teaches little; with
//! `--side-max-loss CENTIPAWNS` a side line is dropped if its first search
//! says the random move cost more than that (against the score the game had
//! there), and what stays are the plausible mistakes.
//!
//! With `--probes PERCENT` every position of a game has that chance of
//! adding a probe: the position after a random move other than the one
//! played, searched once and not played on. A search evaluates mostly
//! positions like these, a move or two off anything a game would reach, and
//! a probe costs one search where a side line costs a game. Probes are
//! written after their game's own records, if they are quiet, whatever the
//! random move cost: where it cost much and the reply is a quiet move, the
//! search has found something the evaluation should have known (on a sample
//! the network's evaluation was 2.6 times further from the search's score on
//! such probes than on the positions of games, and no further at all on
//! probes whose move cost at most 200). Nobody plays them out, so their
//! result is drawn from their score: a win with the probability the score
//! stands for, a loss otherwise. On average that makes the score the whole
//! of their training target, whatever weight the trainer gives results.
//!
//! With `--second-out` a second searcher with a node budget of its own
//! (`--second-nodes`) looks at every position of the game as well, and the
//! same records are written to a second file with its scores: the same
//! positions and results, labelled by a shallower or a deeper search, to
//! measure what the depth of the labels is worth.

use crate::movegen::{MoveList, generate_all};
use crate::position::Position;
use crate::search::{self, Limits, MATE_BOUND, Report, Shared, ThreadData};
use crate::types::*;
use std::collections::HashSet;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

pub const RECORD_SIZE: usize = 32;

pub struct Config {
    pub out: String,
    pub threads: usize,
    /// Stop once this many positions have been written.
    pub positions: u64,
    /// Node budget per move (the search finishes its current iteration).
    pub nodes: u64,
    /// Start games from double Fischer random positions instead of the standard one.
    pub dfrc: bool,
    /// Opening positions (FEN or EPD lines), one list per `--book` file. A
    /// game then starts from a random line of a random list.
    pub books: Vec<Vec<String>>,
    /// Random moves played before the engine takes over: a number from the
    /// first value to the second, drawn for every game.
    pub random_plies: (usize, usize),
    pub seed: u64,
    /// Transposition table size per thread in MB. Searches here are tiny, so
    /// a small table that stays in the CPU cache is faster than a large one.
    pub hash_mb: usize,
    /// Chance (0 to 1) for every position of a game to start a side line.
    pub side_lines: f64,
    /// A side line whose random move cost more than this many centipawns,
    /// going by its first search, is not played.
    pub side_max_loss: i32,
    /// Chance (0 to 1) for every position of a game to add a probe.
    pub probes: f64,
    /// If set, the records are written to this file as well, with the scores
    /// of a second searcher.
    pub second_out: Option<String>,
    /// Node budget per move of the second searcher.
    pub second_nodes: u64,
    /// Transposition table size of the second searcher in MB.
    pub second_hash_mb: usize,
}

/// The samples of one game, and the same samples with the second searcher's
/// scores (empty without one).
type Samples = (Vec<[u8; RECORD_SIZE]>, Vec<[u8; RECORD_SIZE]>);

/// Openings whose first search score exceeds this are thrown away as too one-sided.
const MAX_OPENING_SCORE: i32 = 1000;
/// A score beyond this for `WIN_PLIES` plies in a row ends the game as a win.
const WIN_SCORE: i32 = 2500;
const WIN_PLIES: u32 = 4;
/// A score within this for `DRAW_PLIES` plies in a row (after move 40) ends the game as a draw.
const DRAW_SCORE: i32 = 8;
const DRAW_PLIES: u32 = 12;
const DRAW_MIN_MOVE: u16 = 40;
const MAX_GAME_PLIES: usize = 800;

pub struct Rng(u64);

impl Rng {
    /// The generator of thread `id` of a run with `seed`.
    pub fn new(seed: u64, id: usize) -> Rng {
        let mut rng = Rng((seed ^ 0x9E37_79B9_7F4A_7C15)
            .wrapping_mul(id as u64 * 2 + 1)
            .wrapping_add(0x1234_5678_9ABC_DEF1 * (id as u64 + 1)));
        for _ in 0..16 {
            rng.next();
        }
        rng
    }

    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    pub fn below(&mut self, n: usize) -> usize {
        ((self.next() >> 16) % n as u64) as usize
    }

    pub fn chance(&mut self, probability: f64) -> bool {
        ((self.next() >> 11) as f64) < probability * (1u64 << 53) as f64
    }
}

/// Where a game begins: the position, the hashes of the positions before
/// it, and for a side line the score its game had before the random move,
/// from the point of view of the side that made it.
type Start = (Position, Vec<u64>, Option<i32>);

/// Packs a position into the 32-byte record described in the module docs.
/// `result` is from our (the side to move's) point of view.
pub fn pack(pos: &Position, score: i32, result: u8) -> [u8; RECORD_SIZE] {
    let us = pos.stm();
    let flip = if us == Color::Black { 56 } else { 0 };
    let mut squares = [(0u8, 0u8); 32];
    let mut count = 0;
    for sq in pos.occupied() {
        let piece = pos.piece_on(sq);
        let theirs = (piece.color() != us) as u8;
        squares[count] = (sq.0 ^ flip, theirs << 3 | piece.piece_type() as u8);
        count += 1;
    }
    // Mirroring reverses the rank order, so sort back into ascending squares.
    squares[..count].sort_unstable();

    let mut record = [0u8; RECORD_SIZE];
    let mut occ = 0u64;
    for (i, &(sq, nibble)) in squares[..count].iter().enumerate() {
        occ |= 1u64 << sq;
        record[8 + i / 2] |= nibble << (4 * (i & 1));
    }
    record[0..8].copy_from_slice(&occ.to_le_bytes());
    let score = score.clamp(i16::MIN as i32 + 1, i16::MAX as i32) as i16;
    record[24..26].copy_from_slice(&score.to_le_bytes());
    record[26] = result;
    record[27] = pos.king_sq(us).0 ^ flip;
    record[28] = pos.king_sq(!us).0 ^ flip ^ 56;
    record
}

/// How often a start that has been used already is drawn again before the
/// opening is given up.
const START_TRIES: usize = 16;

/// The starts of the games played so far, and the file that keeps them for
/// the runs to come.
struct Starts {
    seen: HashSet<u64>,
    file: Option<File>,
}

impl Starts {
    /// No starts yet and no file.
    #[cfg(test)]
    fn new() -> Starts {
        Starts { seen: HashSet::new(), file: None }
    }

    /// The starts in the file at `path`, which further ones are added to.
    fn open(path: &str) -> std::io::Result<Starts> {
        let seen = match std::fs::read(path) {
            Ok(bytes) => bytes.chunks_exact(8).map(|key| u64::from_le_bytes(key.try_into().unwrap())).collect(),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => HashSet::new(),
            Err(e) => return Err(e),
        };
        let file = OpenOptions::new().create(true).append(true).open(path)?;
        Ok(Starts { seen, file: Some(file) })
    }

    /// True if no game has started from the position with this key yet; it
    /// counts as played from now on. Written at once, a start at a time: a
    /// run is ended by killing it.
    fn take(&mut self, key: u64) -> bool {
        if !self.seen.insert(key) {
            return false;
        }
        if let Some(file) = &mut self.file {
            file.write_all(&key.to_le_bytes()).expect("failed to write the starts");
        }
        true
    }
}

/// Draws an opening that has not been played yet, or `None` if it came to
/// nothing. `used` holds the starts of the games so far.
fn opening(cfg: &Config, rng: &mut Rng, used: &Mutex<Starts>) -> Option<Start> {
    let book = (!cfg.books.is_empty()).then(|| &cfg.books[rng.below(cfg.books.len())]);
    for _ in 0..START_TRIES {
        let start = draw(cfg, rng, book)?;
        if used.lock().unwrap().take(start.0.hash()) {
            return Some(start);
        }
    }
    None
}

/// One start: a line of `book`, or without one a start position, and the
/// random moves after it.
fn draw(cfg: &Config, rng: &mut Rng, book: Option<&Vec<String>>) -> Option<Start> {
    let mut pos = if let Some(book) = book {
        Position::from_fen(&book[rng.below(book.len())]).ok()?
    } else if cfg.dfrc {
        Position::frc(rng.below(960), rng.below(960))
    } else {
        Position::startpos()
    };
    let mut keys: Vec<u64> = Vec::with_capacity(256);
    let mut legal = MoveList::new();

    // Random moves. From the start position: 8 or 9 by default, so both sides
    // get to move first equally often.
    let (fewest, most) = cfg.random_plies;
    let random_plies = fewest + rng.below(most - fewest + 1);
    for _ in 0..random_plies {
        legal.clear();
        generate_all(&pos, &mut legal);
        if legal.is_empty() {
            return None;
        }
        keys.push(pos.hash());
        pos.make_move(legal[rng.below(legal.len())]);
    }
    Some((pos, keys, None))
}

/// Plays one game from `start` and returns its samples, or `None` if the
/// start was too one-sided or, for a side line, its random move too costly.
/// With `side_lines`, the starts of this game's side lines are added to it;
/// without, the game is a side line itself.
fn play_game(
    cfg: &Config,
    rng: &mut Rng,
    shared: &mut Shared,
    td: &mut ThreadData,
    mut second: Option<&mut (Shared, ThreadData)>,
    mut prober: Option<&mut (Shared, ThreadData)>,
    start: Start,
    mut side_lines: Option<&mut Vec<Start>>,
) -> Option<Samples> {
    let (mut pos, mut keys, before) = start;
    let side_line = side_lines.is_none() as u8;
    let mut legal = MoveList::new();

    shared.tt.clear();
    td.clear();
    for (shared, td) in second.as_deref_mut().into_iter().chain(prober.as_deref_mut()) {
        shared.tt.clear();
        td.clear();
    }
    let report = Report { chess960: true, print: false, multipv: 1 };
    // (record, side to move) for every sampled position; results are filled in at the end.
    let mut samples: Vec<([u8; RECORD_SIZE], Color)> = Vec::with_capacity(128);
    let mut second_samples: Vec<[u8; RECORD_SIZE]> = Vec::new();
    let mut probes: Vec<[u8; RECORD_SIZE]> = Vec::new();
    let (mut win_plies, mut draw_plies) = (0u32, 0u32);
    let mut first = true;

    // Final result from White's point of view: 0 loss, 1 draw, 2 win.
    let white_result: u8 = loop {
        legal.clear();
        generate_all(&pos, &mut legal);
        let us = pos.stm();
        let loss_for_us = if us == Color::White { 0 } else { 2 };
        if legal.is_empty() {
            break if pos.in_check() { loss_for_us } else { 1 };
        }
        let window = pos.repetition_window().min(keys.len());
        let repeated = keys[keys.len() - window..].iter().any(|&k| k == pos.hash());
        if pos.halfmove() >= 100
            || pos.is_insufficient_material()
            || repeated
            || keys.len() >= MAX_GAME_PLIES
        {
            break 1;
        }

        let mut limits = Limits::new();
        limits.soft_nodes = cfg.nodes;
        limits.nodes = cfg.nodes * 8;
        shared.stop.store(false, Ordering::Relaxed);
        let result = search::run(shared, std::slice::from_mut(td), &pos, &keys, &limits, report);
        let score = search::to_centipawns(result.score);

        if first {
            if score.abs() > MAX_OPENING_SCORE {
                return None;
            }
            // The side that made the random move stood at `before`; now the
            // other side stands at `score`.
            if before.is_some_and(|before| before.saturating_add(score) > cfg.side_max_loss) {
                return None;
            }
        }
        first = false;

        // Adjudication keeps games short and the results reliable.
        if score.abs() >= MATE_BOUND {
            break if score > 0 { 2 - loss_for_us } else { loss_for_us };
        }
        win_plies = if score.abs() >= WIN_SCORE { win_plies + 1 } else { 0 };
        if win_plies >= WIN_PLIES {
            break if score > 0 { 2 - loss_for_us } else { loss_for_us };
        }
        draw_plies =
            if pos.fullmove() >= DRAW_MIN_MOVE && score.abs() <= DRAW_SCORE { draw_plies + 1 } else { 0 };
        if draw_plies >= DRAW_PLIES {
            break 1;
        }

        // The second searcher looks at every position, sampled or not, so
        // that its hash table and histories are what they would be if it
        // were playing the game.
        let second_score = second.as_deref_mut().map(|(shared, td)| {
            let mut limits = Limits::new();
            limits.soft_nodes = cfg.second_nodes;
            limits.nodes = cfg.second_nodes * 8;
            shared.stop.store(false, Ordering::Relaxed);
            search::to_centipawns(search::run(shared, std::slice::from_mut(td), &pos, &keys, &limits, report).score)
        });

        // Only quiet positions make good training targets for a static evaluation.
        let best = result.best_move;
        if !pos.in_check() && !best.is_capture() && !best.is_promo() {
            let ply = keys.len().min(u16::MAX as usize) as u16;
            let flags = (us == Color::Black) as u8 | (samples.is_empty() as u8) << 1 | side_line << 2;
            let mark = |mut record: [u8; RECORD_SIZE]| {
                record[29..31].copy_from_slice(&ply.to_le_bytes());
                record[31] = flags;
                record
            };
            samples.push((mark(pack(&pos, score, 1)), us));
            if let Some(second_score) = second_score {
                second_samples.push(mark(pack(&pos, second_score, 1)));
            }
        }

        keys.push(pos.hash());
        if let Some(starts) = side_lines.as_deref_mut()
            && cfg.side_lines > 0.0
            && legal.len() > 1
            && rng.chance(cfg.side_lines)
        {
            // Any move but the one played.
            let mut other = legal[rng.below(legal.len() - 1)];
            if other == best {
                other = legal[legal.len() - 1];
            }
            let mut next = pos;
            next.make_move(other);
            starts.push((next, keys.clone(), Some(score)));
        }
        if let Some((shared, td)) = prober.as_deref_mut()
            && legal.len() > 1
            && rng.chance(cfg.probes)
        {
            let mut other = legal[rng.below(legal.len() - 1)];
            if other == best {
                other = legal[legal.len() - 1];
            }
            let mut next = pos;
            next.make_move(other);
            let budget = ProbeBudget { nodes: cfg.nodes, screen: cfg.nodes / PROBE_SCREEN, audit: false };
            if let Some(mut record) = probe(budget, rng, shared, td, &next, &keys, report).record {
                let ply = keys.len().min(u16::MAX as usize) as u16;
                record[29..31].copy_from_slice(&ply.to_le_bytes());
                // The other side is to move now.
                record[31] = (us == Color::White) as u8 | side_line << 2 | 1 << 3;
                probes.push(record);
            }
        }
        pos.make_move(best);
    };

    let records: Vec<[u8; RECORD_SIZE]> = samples
        .into_iter()
        .map(|(mut record, us)| {
            record[26] = if us == Color::White { white_result } else { 2 - white_result };
            record
        })
        .collect();
    for (second, record) in second_samples.iter_mut().zip(&records) {
        second[26] = record[26];
    }
    let mut records = records;
    if second.is_some() {
        // The second file has the same records in the same order.
        second_samples.extend_from_slice(&probes);
    }
    records.append(&mut probes);
    Some((records, second_samples))
}

/// A probe's first look gets this part of its node budget.
pub const PROBE_SCREEN: u64 = 32;

/// How a probe is searched.
#[derive(Clone, Copy)]
pub struct ProbeBudget {
    /// Node budget of the search (it finishes its current iteration).
    pub nodes: u64,
    /// Node budget of the first look, 0 for none.
    pub screen: u64,
    /// The first look decides nothing: what it would drop is searched in
    /// full all the same, to see what it costs.
    pub audit: bool,
}

/// What `probe` found.
pub struct Probed {
    /// The position's record (without the marks) if the search found it quiet.
    pub record: Option<[u8; RECORD_SIZE]>,
    /// The first look found it not quiet.
    pub screened: bool,
    /// Nodes searched.
    pub nodes: u64,
}

/// Searches `next`, a position one random move off its game, and returns
/// its record if it is quiet: not in check, and the search's best move is
/// no capture or promotion and no mate.
///
/// Half of all random moves leave something to be taken, and a search that
/// ends on a capture has mostly begun with it. So a first look with a small
/// budget is taken before the search itself, and what it finds not quiet is
/// dropped for that price. The search then starts from what the first look
/// left in the hash table.
///
/// Measured on 42,000 positions with 5,000 nodes a search and 156 for the
/// first look (236 as it turns out, since it finishes its iteration): the
/// first look drops 47% of the positions, and a probe costs 9,200 nodes
/// instead of 15,500. Of the positions it drops, 6% would have been quiet
/// for the full search, one probe in nineteen. In those the capture mostly
/// wins material all the same (its score is 270 above the static evaluation
/// on average) and the full search only prefers to make a quiet move first,
/// so they are not what a quiet position is wanted for.
pub fn probe(
    budget: ProbeBudget,
    rng: &mut Rng,
    shared: &mut Shared,
    td: &mut ThreadData,
    next: &Position,
    keys: &[u64],
    report: Report,
) -> Probed {
    let mut probed = Probed { record: None, screened: false, nodes: 0 };
    if next.in_check() {
        return probed;
    }
    let mut legal = MoveList::new();
    generate_all(next, &mut legal);
    if legal.is_empty() {
        return probed;
    }
    // A search with a budget of `nodes`: is the position quiet, its score, the nodes it took.
    let mut search = |nodes: u64| {
        let mut limits = Limits::new();
        limits.soft_nodes = nodes;
        limits.nodes = nodes * 8;
        shared.stop.store(false, Ordering::Relaxed);
        let result = search::run(shared, std::slice::from_mut(td), next, keys, &limits, report);
        let score = search::to_centipawns(result.score);
        let best = result.best_move;
        (score.abs() < MATE_BOUND && !best.is_capture() && !best.is_promo(), score, result.nodes)
    };
    if budget.screen > 0 {
        let (quiet, _, nodes) = search(budget.screen);
        probed.nodes += nodes;
        probed.screened = !quiet;
        if probed.screened && !budget.audit {
            return probed;
        }
    }
    let (quiet, score, nodes) = search(budget.nodes);
    probed.nodes += nodes;
    if quiet {
        // Nobody plays the position out: its result is drawn from its score.
        let wins = 1.0 / (1.0 + (-score as f64 / 400.0).exp());
        probed.record = Some(pack(next, score, if rng.chance(wins) { 2 } else { 0 }));
    }
    probed
}

pub fn run(cfg: Config) {
    let open = |path: &str| match OpenOptions::new().create(true).append(true).open(path) {
        Ok(file) => Some(BufWriter::with_capacity(1 << 20, file)),
        Err(e) => {
            eprintln!("cannot open {path}: {e}");
            None
        }
    };
    let Some(file) = open(&cfg.out) else { return };
    let second_file = match &cfg.second_out {
        Some(path) => match open(path) {
            Some(file) => Some(file),
            None => return,
        },
        None => None,
    };
    let has_second = second_file.is_some();
    // Both files behind one lock: their records stay in the same order.
    let writer = Mutex::new((file, second_file));
    let written = AtomicU64::new(0);
    let games = AtomicU64::new(0);
    let discarded = AtomicU64::new(0);
    let done = AtomicBool::new(false);
    // The starts of the games played so far, those of earlier runs into the same file too.
    let starts_path = format!("{}.starts", cfg.out);
    let used = match Starts::open(&starts_path) {
        Ok(starts) => starts,
        Err(e) => {
            eprintln!("cannot open {starts_path}: {e}");
            return;
        }
    };
    let earlier = used.seen.len();
    let used = Mutex::new(used);
    let start = Instant::now();
    let openings = if !cfg.books.is_empty() {
        format!("{} book", cfg.books.iter().map(Vec::len).sum::<usize>())
    } else if cfg.dfrc {
        "DFRC".to_string()
    } else {
        "standard".to_string()
    };
    println!(
        "datagen: {} threads, {} nodes/move, target {} positions, {openings} openings with {} to {} random moves, writing to {}",
        cfg.threads, cfg.nodes, cfg.positions, cfg.random_plies.0, cfg.random_plies.1, cfg.out
    );
    if let Some(path) = &cfg.second_out {
        println!("second searcher: {} nodes/move, writing to {path}", cfg.second_nodes);
    }
    if earlier > 0 {
        println!("{earlier} starts of earlier runs in {starts_path} are not played again");
    }

    std::thread::scope(|scope| {
        for id in 0..cfg.threads {
            let (cfg, writer, written, games, discarded, done, used) =
                (&cfg, &writer, &written, &games, &discarded, &done, &used);
            std::thread::Builder::new()
                .stack_size(crate::uci::SEARCH_STACK_SIZE)
                .spawn_scoped(scope, move || {
                    let mut rng = Rng::new(cfg.seed, id);
                    let mut shared = Shared::new(cfg.hash_mb);
                    let mut td = ThreadData::new();
                    let mut second = has_second.then(|| (Shared::new(cfg.second_hash_mb), ThreadData::new()));
                    // A searcher of their own for the probes, so that they leave the game's alone.
                    let mut prober = (cfg.probes > 0.0).then(|| (Shared::new(cfg.hash_mb), ThreadData::new()));
                    // Side lines of the games played, still to be played themselves.
                    let mut starts: Vec<Start> = Vec::new();
                    while !done.load(Ordering::Relaxed) {
                        let game = match starts.pop() {
                            Some(start) => {
                                play_game(cfg, &mut rng, &mut shared, &mut td, second.as_mut(), prober.as_mut(), start, None)
                            }
                            None => opening(cfg, &mut rng, used).and_then(|start| {
                                let side_lines = Some(&mut starts);
                                play_game(cfg, &mut rng, &mut shared, &mut td, second.as_mut(), prober.as_mut(), start, side_lines)
                            }),
                        };
                        let Some((samples, second_samples)) = game else {
                            discarded.fetch_add(1, Ordering::Relaxed);
                            continue;
                        };
                        let mut out = writer.lock().unwrap();
                        if done.load(Ordering::Relaxed) {
                            break;
                        }
                        for record in &samples {
                            out.0.write_all(record).expect("failed to write training data");
                        }
                        if let Some(file) = out.1.as_mut() {
                            for record in &second_samples {
                                file.write_all(record).expect("failed to write training data");
                            }
                        }
                        games.fetch_add(1, Ordering::Relaxed);
                        let total = written.fetch_add(samples.len() as u64, Ordering::Relaxed)
                            + samples.len() as u64;
                        if total >= cfg.positions {
                            done.store(true, Ordering::Relaxed);
                        }
                    }
                })
                .expect("failed to spawn datagen thread");
        }

        // Progress report from the calling thread.
        let mut last = Instant::now();
        while !done.load(Ordering::Relaxed) {
            std::thread::sleep(Duration::from_millis(200));
            if last.elapsed() >= Duration::from_secs(30) {
                last = Instant::now();
                let n = written.load(Ordering::Relaxed);
                let secs = start.elapsed().as_secs_f64();
                println!(
                    "{n} positions, {} games ({} openings discarded), {:.0} positions/s, {:.1} min elapsed",
                    games.load(Ordering::Relaxed),
                    discarded.load(Ordering::Relaxed),
                    n as f64 / secs,
                    secs / 60.0
                );
            }
        }
    });

    let mut out = writer.lock().unwrap();
    out.0.flush().expect("failed to flush training data");
    if let Some(file) = out.1.as_mut() {
        file.flush().expect("failed to flush training data");
    }
    drop(out);
    let n = written.load(Ordering::Relaxed);
    println!(
        "done: {n} positions from {} games in {:.1} min",
        games.load(Ordering::Relaxed),
        start.elapsed().as_secs_f64() / 60.0
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A queen left to be taken is not a quiet position, and the first look
    /// says so; the starting position is quiet for both searches.
    #[test]
    fn the_first_look_sees_what_is_there_to_take() {
        let mut rng = Rng::new(1, 0);
        let mut shared = Shared::new(1);
        let mut td = ThreadData::new();
        let report = Report { chess960: false, print: false, multipv: 1 };
        let mut probe = |fen: &str, audit: bool| {
            let pos = Position::from_fen(fen).unwrap();
            let budget = ProbeBudget { nodes: 2000, screen: 125, audit };
            shared.tt.clear();
            td.clear();
            super::probe(budget, &mut rng, &mut shared, &mut td, &pos, &[], report)
        };
        let hanging = "rnb1kbnr/pppp1ppp/8/4p3/4P2q/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 1";
        let dropped = probe(hanging, false);
        assert!(dropped.screened && dropped.record.is_none());
        assert!(dropped.nodes < 2000, "the first look took {} nodes", dropped.nodes);
        let audited = probe(hanging, true);
        assert!(audited.screened && audited.record.is_none());
        assert!(audited.nodes >= 2000);
        let start = probe("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", false);
        assert!(!start.screened && start.record.is_some());
        assert!(start.nodes >= 2000);
    }

    /// The starts outlast the run: opened again, their file refuses the ones
    /// it holds and takes new ones.
    #[test]
    fn starts_are_remembered_between_runs() {
        let path = std::env::temp_dir().join(format!("tabx-starts-test-{}", std::process::id()));
        let path = path.to_str().unwrap();
        let _ = std::fs::remove_file(path);
        {
            let mut starts = Starts::open(path).unwrap();
            assert!(starts.take(11));
            assert!(starts.take(u64::MAX));
            assert!(!starts.take(11));
        }
        let mut starts = Starts::open(path).unwrap();
        assert_eq!(starts.seen.len(), 2);
        assert!(!starts.take(11));
        assert!(!starts.take(u64::MAX));
        assert!(starts.take(12));
        drop(starts);
        assert_eq!(std::fs::read(path).unwrap().len(), 24);
        std::fs::remove_file(path).unwrap();
    }

    /// A start is drawn once in a run: three book lines without random moves
    /// are three games, and with a random move after them there are more.
    #[test]
    fn an_opening_is_not_drawn_twice() {
        let lines = [
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
            "rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq - 0 1",
            "rnbqkbnr/pppppppp/8/8/2P5/8/PP1PPPPP/RNBQKBNR b KQkq - 0 1",
        ];
        let mut cfg = Config {
            out: String::new(),
            threads: 1,
            positions: 0,
            nodes: 1,
            dfrc: false,
            books: vec![lines.iter().map(|line| line.to_string()).collect()],
            random_plies: (0, 0),
            seed: 1,
            hash_mb: 1,
            side_lines: 0.0,
            side_max_loss: i32::MAX,
            probes: 0.0,
            second_out: None,
            second_nodes: 1,
            second_hash_mb: 1,
        };
        let mut rng = Rng::new(cfg.seed, 0);
        let used = Mutex::new(Starts::new());
        let mut seen = HashSet::new();
        while let Some((pos, _, _)) = opening(&cfg, &mut rng, &used) {
            assert!(seen.insert(pos.hash()), "a start came up twice");
        }
        assert_eq!(seen.len(), lines.len());
        // One random move after a line: twenty more starts for each.
        cfg.random_plies = (1, 1);
        for _ in 0..200 {
            if let Some((pos, _, _)) = opening(&cfg, &mut rng, &used) {
                assert!(seen.insert(pos.hash()), "a start came up twice");
            }
        }
        assert_eq!(seen.len(), lines.len() * 21);
    }
}
