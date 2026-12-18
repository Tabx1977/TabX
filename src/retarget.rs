//! Rewrites the scores of training records using the rest of their game.
//!
//! The score of a record comes from a small search. The positions that
//! followed in the game were searched as well, each a move or two further
//! on, so their scores say what a deeper search of the first position would
//! have seen along the line that was played. Here the score of every record
//! is replaced by a weighted mean of its own score and those of the records
//! after it in the same game, taken as winning probabilities; beyond the
//! last record of a game stands the game's result.
//!
//! It works on the unshuffled files of `datagen`, in which a game's records
//! lie together and in order. Files written since the records carry a mark
//! for the start of a game and the side to move are split by those marks;
//! in older files consecutive records are compared: a game goes on as long
//! as no piece appears, few squares change and the results agree.

use crate::datagen::RECORD_SIZE;
use std::cmp::Ordering;
use std::fs::File;
use std::io::{BufReader, BufWriter, ErrorKind, Read, Write};

pub struct Config {
    pub inputs: Vec<String>,
    pub out: String,
    /// The weight of a record's own score, of the next record's, and so on.
    pub weights: Vec<f64>,
}

/// Centipawns per unit of the sigmoid, as in the trainer.
const SCALE: f64 = 400.0;
/// More changed squares than this between two consecutive records, and they
/// are from different games. Inside a game up to 17 were seen (several
/// captures and checks in a row are not recorded), between games 20 and more.
const MAX_SQUARES_CHANGED: u32 = 19;
/// Bit of the flags byte that marks the first record of a game.
const FIRST_OF_GAME: u8 = 2;
/// Bit of the flags byte that is set if Black is to move.
const BLACK_TO_MOVE: u8 = 1;
/// Bit of the flags byte that marks a probe: a position one move off its
/// game, written after the game's records. It has no later positions, so it
/// is written back as it is.
const PROBE: u8 = 8;

type Record = [u8; RECORD_SIZE];

/// How a record relates to the one before it in the file.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Link {
    NewGame,
    SameSide,
    OtherSide,
}

/// The piece on every square from the mover's side: 0 for none, otherwise
/// the record's nibble plus one (1-6 the mover's, 9-14 the opponent's).
fn board(record: &Record) -> [u8; 64] {
    let mut occupied = u64::from_le_bytes(record[0..8].try_into().unwrap());
    let mut squares = [0u8; 64];
    let mut index = 0;
    while occupied != 0 && index < 32 {
        let sq = occupied.trailing_zeros() as usize;
        occupied &= occupied - 1;
        squares[sq] = ((record[8 + index / 2] >> (4 * (index & 1))) & 15) + 1;
        index += 1;
    }
    squares
}

/// Compares two consecutive records of an unmarked file.
fn infer_link(previous: &Record, previous_board: &[u8; 64], record: &Record, board: &[u8; 64]) -> Link {
    let pieces = |r: &Record| u64::from_le_bytes(r[0..8].try_into().unwrap()).count_ones();
    if pieces(record) > pieces(previous) {
        return Link::NewGame;
    }
    let (mut same, mut other) = (0, 0);
    for sq in 0..64 {
        same += (board[sq] != previous_board[sq]) as u32;
        // The previous board as the other side sees it.
        let piece = previous_board[sq ^ 56];
        let seen = if piece == 0 { 0 } else { ((piece - 1) ^ 8) + 1 };
        other += (board[sq] != seen) as u32;
    }
    let link = match other.cmp(&same) {
        Ordering::Less => Link::OtherSide,
        Ordering::Greater => Link::SameSide,
        // A position that is its own mirror image looks the same from both
        // sides. A decided game tells by its result who is to move; in a
        // drawn one the other side is to move if only its opponent's pieces
        // have moved. (After three plies that guess is wrong, and a few
        // records of that game get the later scores the wrong way round.)
        Ordering::Equal if record[26] != previous[26] => Link::OtherSide,
        Ordering::Equal if record[26] != 1 => Link::SameSide,
        Ordering::Equal => {
            let only_theirs =
                (0..64).all(|sq| board[sq] == previous_board[sq] || board[sq] == 0 || board[sq] >= 9);
            if only_theirs { Link::OtherSide } else { Link::SameSide }
        }
    };
    let result = if link == Link::OtherSide { 2 - previous[26] } else { previous[26] };
    if other.min(same) > MAX_SQUARES_CHANGED || record[26] != result { Link::NewGame } else { link }
}

fn probability(record: &Record) -> f64 {
    let score = i16::from_le_bytes([record[24], record[25]]) as f64;
    1.0 / (1.0 + (-score / SCALE).exp())
}

/// Replaces the scores of one game's records. `same_side[i]` says whether
/// record `i` has the same side to move as the game's first record.
fn retarget_game(game: &mut [Record], same_side: &[bool], weights: &[f64]) {
    let values: Vec<f64> = game.iter().map(probability).collect();
    let total: f64 = weights.iter().sum();
    for i in 0..game.len() {
        let result = game[i][26] as f64 / 2.0;
        let mut target = 0.0;
        for (k, weight) in weights.iter().enumerate() {
            target += weight
                * match values.get(i + k) {
                    Some(&value) if same_side[i + k] == same_side[i] => value,
                    Some(&value) => 1.0 - value,
                    None => result,
                };
        }
        let target = (target / total).clamp(1e-15, 1.0 - 1e-15);
        let score = (SCALE * (target / (1.0 - target)).ln()).round().clamp(-32000.0, 32000.0) as i16;
        game[i][24..26].copy_from_slice(&score.to_le_bytes());
    }
}

/// Reads one record; `false` at the end of the file.
fn read_record(reader: &mut impl Read, record: &mut Record) -> std::io::Result<bool> {
    match reader.read_exact(record) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == ErrorKind::UnexpectedEof => Ok(false),
        Err(e) => Err(e),
    }
}

pub fn run(cfg: Config) {
    if cfg.weights.is_empty() || cfg.weights.iter().any(|&w| w < 0.0) || cfg.weights[0] <= 0.0 {
        eprintln!("--weights takes positive numbers such as 0.6,0.2,0.1,0.1");
        return;
    }
    let out = match File::create(&cfg.out) {
        Ok(file) => file,
        Err(e) => {
            eprintln!("cannot create {}: {e}", cfg.out);
            return;
        }
    };
    let mut out = BufWriter::with_capacity(1 << 24, out);
    let (mut records, mut games, mut moved) = (0u64, 0u64, 0u64);
    for path in &cfg.inputs {
        let file = match File::open(path) {
            Ok(file) => file,
            Err(e) => {
                eprintln!("cannot open {path}: {e}");
                return;
            }
        };
        let mut reader = BufReader::with_capacity(1 << 24, file);
        let mut record = [0u8; RECORD_SIZE];
        let mut game: Vec<Record> = Vec::with_capacity(512);
        let mut probes: Vec<Record> = Vec::new();
        let mut same_side: Vec<bool> = Vec::with_capacity(512);
        let mut previous_board = [0u8; 64];
        // A file with marks starts with the first record of a game.
        let mut marked = None;
        loop {
            let more = read_record(&mut reader, &mut record).expect("failed to read training data");
            if more && record[31] & PROBE != 0 {
                probes.push(record);
                continue;
            }
            let link = if !more {
                Link::NewGame
            } else {
                let marked = *marked.get_or_insert(record[31] & FIRST_OF_GAME != 0);
                match game.last() {
                    None => Link::NewGame,
                    Some(previous) if marked => {
                        if record[31] & FIRST_OF_GAME != 0 {
                            Link::NewGame
                        } else if (record[31] ^ previous[31]) & BLACK_TO_MOVE != 0 {
                            Link::OtherSide
                        } else {
                            Link::SameSide
                        }
                    }
                    Some(previous) => infer_link(previous, &previous_board, &record, &board(&record)),
                }
            };
            if link == Link::NewGame && !game.is_empty() {
                let before: Vec<i16> = game.iter().map(|r| i16::from_le_bytes([r[24], r[25]])).collect();
                retarget_game(&mut game, &same_side, &cfg.weights);
                for (record, before) in game.iter().zip(before) {
                    moved += (i16::from_le_bytes([record[24], record[25]]) as i64 - before as i64).unsigned_abs();
                    out.write_all(record).expect("failed to write training data");
                }
                records += game.len() as u64;
                games += 1;
                game.clear();
                same_side.clear();
            }
            if link == Link::NewGame {
                // With or without a game before them (`tabx probes` writes probes alone).
                for probe in &probes {
                    out.write_all(probe).expect("failed to write training data");
                }
                records += probes.len() as u64;
                probes.clear();
            }
            if !more {
                break;
            }
            let side = match link {
                Link::NewGame => true,
                Link::SameSide => *same_side.last().unwrap(),
                Link::OtherSide => !*same_side.last().unwrap(),
            };
            if !marked.unwrap_or(false) {
                previous_board = board(&record);
            }
            game.push(record);
            same_side.push(side);
        }
        println!("{path}: {records} records in {games} games so far");
    }
    out.flush().expect("failed to write training data");
    println!(
        "done: {records} records, {games} games ({:.1} records per game), scores moved by {:.1} centipawns on average",
        records as f64 / games.max(1) as f64,
        moved as f64 / records.max(1) as f64
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::datagen::pack;
    use crate::movegen::{MoveList, generate_all};
    use crate::position::Position;
    use crate::types::Color;

    /// Records of a game of pseudo-random moves, every `step`-th position,
    /// with the given result for White.
    fn game(seed: u64, plies: usize, step: usize, white_result: u8) -> (Vec<Record>, Vec<Color>) {
        let mut pos = Position::startpos();
        let mut state = seed;
        let (mut records, mut sides) = (Vec::new(), Vec::new());
        for ply in 0..plies {
            let mut legal = MoveList::new();
            generate_all(&pos, &mut legal);
            if legal.is_empty() {
                break;
            }
            if ply % step == 0 {
                let result = if pos.stm() == Color::White { white_result } else { 2 - white_result };
                records.push(pack(&pos, 20 * ply as i32 - 300, result));
                sides.push(pos.stm());
            }
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            pos.make_move(legal[(state >> 33) as usize % legal.len()]);
        }
        (records, sides)
    }

    #[test]
    fn consecutive_records_are_linked_by_their_boards() {
        // The games begin with the start position, which is its own mirror
        // image: a drawn game leaves the side to move open after three plies.
        for (step, white_result) in [(1, 2), (2, 2), (3, 2), (1, 1), (2, 1), (3, 0)] {
            let (first, first_sides) = game(1, 80, step, white_result);
            let (second, _) = game(2, 80, step, 0);
            for (pair, sides) in first.windows(2).zip(first_sides.windows(2)) {
                let link = infer_link(&pair[0], &board(&pair[0]), &pair[1], &board(&pair[1]));
                let expected = if sides[0] == sides[1] { Link::SameSide } else { Link::OtherSide };
                assert_eq!(link, expected);
            }
            // The next game starts from the full board again.
            let last = first.last().unwrap();
            assert_eq!(infer_link(last, &board(last), &second[0], &board(&second[0])), Link::NewGame);
        }
    }

    #[test]
    fn a_record_of_its_own_keeps_its_score() {
        let (mut records, _) = game(3, 40, 1, 1);
        let before = records.clone();
        let same_side: Vec<bool> = (0..records.len()).map(|i| i % 2 == 0).collect();
        retarget_game(&mut records, &same_side, &[1.0]);
        assert_eq!(records, before);
    }

    #[test]
    fn later_records_and_the_result_enter_the_score() {
        // White to move, Black to move, White to move: +100, -200 (so +200
        // for White), +400, and White won.
        let pos = Position::startpos();
        let mut records = vec![pack(&pos, 100, 2), pack(&pos, -200, 0), pack(&pos, 400, 2)];
        retarget_game(&mut records, &[true, false, true], &[2.0, 1.0, 1.0]);
        let sigmoid = |score: f64| 1.0 / (1.0 + (-score / SCALE).exp());
        let score = |target: f64| (SCALE * (target / (1.0 - target)).ln()).round() as i16;
        let read = |r: &Record| i16::from_le_bytes([r[24], r[25]]);
        assert_eq!(read(&records[0]), score((2.0 * sigmoid(100.0) + sigmoid(200.0) + sigmoid(400.0)) / 4.0));
        // Seen by Black: its own score, White's turned around, and then the lost game.
        assert_eq!(read(&records[1]), score((2.0 * sigmoid(-200.0) + sigmoid(-400.0) + 0.0) / 4.0));
        assert_eq!(read(&records[2]), score((2.0 * sigmoid(400.0) + 1.0 + 1.0) / 4.0));
        // Nothing but the score changes.
        assert_eq!(records[0][..24], pack(&pos, 100, 2)[..24]);
        assert_eq!(records[0][26..], pack(&pos, 100, 2)[26..]);
    }
}
