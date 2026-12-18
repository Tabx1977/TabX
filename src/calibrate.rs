//! Rewrites the scores of training records so that they say what the games said.
//!
//! The trainer turns a search score into a winning probability with one
//! curve, sigmoid(score / 400), whatever is on the board. The games do not
//! agree with it: in TabX's own games a score of +250 scored 53% for the
//! better side with five pieces or fewer on the board, where the curve says
//! 65%, and 71% with all the pieces still there. A network trained on such
//! scores takes an advantage in the endgame for more than it is, and one in
//! the opening for less, and round after round its searches hand the same
//! bias on.
//!
//! Here the results of the games are tallied by the number of pieces (the
//! network's output buckets) and by the size of the score. Every score is
//! then replaced by the one whose probability on the trainer's curve is the
//! mean result of its like: positions with as many pieces and as large a
//! score. The order of the scores within a bucket stays as it was.
//!
//! The records need not be in any order, and nothing but their own results
//! is used. Files whose scores come from different networks should be
//! tallied apart, each network's searches having their own bias: `--next`
//! between the `--in` options starts a new group with its own tally.
//!
//! That sets the scores right on average, bucket by bucket. It does not
//! tell a drawn ending from a won one that the search scored alike; only
//! the result of the game does. `--result-weights` (eight numbers, from the
//! fewest pieces to the most) mixes the record's own result into its score:
//! the trainer does that too, but with one weight for every position, and
//! the fewer pieces are left, the sooner and the surer the result follows
//! from the position. With this option the trainer's own weight must be 0.
//! `--keep-scores` leaves the scores as they are but for that mixing.

use crate::datagen::RECORD_SIZE;
use std::fs::File;
use std::io::{BufReader, BufWriter, ErrorKind, Read, Write};

pub struct Config {
    /// Groups of files; every group is tallied and rewritten by itself.
    pub groups: Vec<Vec<String>>,
    pub out: String,
    /// Weight of the record's own result in its new score, by output bucket.
    pub result_weights: Option<[f64; BUCKETS]>,
    /// Do not correct the scores by the tallies (only mix in the results).
    pub keep_scores: bool,
}

/// Centipawns per unit of the sigmoid, as in the trainer.
const SCALE: f64 = 400.0;
/// Output buckets of the network: by the number of pieces, four at a time.
pub const BUCKETS: usize = 8;
/// Score bins: steps of 10 centipawns up to 1000, of 50 up to 3000, and one
/// for everything beyond.
const BINS: usize = 141;
/// Bins with fewer records than this are left out: their neighbours speak for them.
const MIN_COUNT: u64 = 500;

type Record = [u8; RECORD_SIZE];

fn bucket(record: &Record) -> usize {
    let pieces = u64::from_le_bytes(record[0..8].try_into().unwrap()).count_ones() as usize;
    (pieces.clamp(2, 32) - 2) / 4
}

fn bin(score: u32) -> usize {
    if score < 1000 {
        (score / 10) as usize
    } else if score < 3000 {
        100 + ((score - 1000) / 50) as usize
    } else {
        BINS - 1
    }
}

/// What was seen in one bin: records, the sum of their results for the side
/// the score favours (0, 1 or 2 each), and the sum of their scores.
#[derive(Clone, Copy, Default)]
struct Tally {
    count: u64,
    results: u64,
    scores: u64,
}

pub struct Tallies(Box<[[Tally; BINS]; BUCKETS]>);

impl Tallies {
    pub fn new() -> Tallies {
        Tallies(Box::new([[Tally::default(); BINS]; BUCKETS]))
    }

    pub fn add(&mut self, record: &Record) {
        let score = i16::from_le_bytes([record[24], record[25]]) as i32;
        // A probe (bit 3 of the marks) was not played out: its result is
        // drawn from its score and says nothing about what the score is worth.
        if score == 0 || record[26] > 2 || record[31] & 8 != 0 {
            return;
        }
        // Seen from the side the score favours.
        let result = if score < 0 { 2 - record[26] } else { record[26] };
        let tally = &mut self.0[bucket(record)][bin(score.unsigned_abs())];
        tally.count += 1;
        tally.results += result as u64;
        tally.scores += score.unsigned_abs() as u64;
    }
}

/// For one bucket: sizes of score in rising order, each with the mean result
/// of the better side, which never falls from one to the next.
type Curve = Vec<(f64, f64)>;

pub struct Table(Vec<Curve>);

impl Table {
    pub fn new(tallies: &Tallies) -> Table {
        Table(
            tallies
                .0
                .iter()
                .map(|bins| {
                    let seen: Vec<&Tally> = bins.iter().filter(|t| t.count >= MIN_COUNT).collect();
                    // Pool neighbours until the mean result rises with the score:
                    // (sum of results, records, bins pooled).
                    let mut pools: Vec<(f64, f64, usize)> = Vec::new();
                    for tally in &seen {
                        pools.push((tally.results as f64 / 2.0, tally.count as f64, 1));
                        while pools.len() > 1 {
                            let (last, before) = (pools[pools.len() - 1], pools[pools.len() - 2]);
                            if before.0 / before.1 <= last.0 / last.1 {
                                break;
                            }
                            pools.pop();
                            *pools.last_mut().unwrap() = (before.0 + last.0, before.1 + last.1, before.2 + last.2);
                        }
                    }
                    let means = pools.iter().flat_map(|&(sum, count, bins)| std::iter::repeat_n(sum / count, bins));
                    seen.iter()
                        .zip(means)
                        .map(|(tally, mean)| (tally.scores as f64 / tally.count as f64, mean.clamp(0.5, 1.0 - 1e-6)))
                        .collect()
                })
                .collect(),
        )
    }

    /// The expected result for the better side of a position with a score of
    /// this size: 0.5 at nothing, between the bins a straight line, and
    /// beyond the last bin what was found there.
    pub fn expected(&self, bucket: usize, size: f64) -> f64 {
        let curve = &self.0[bucket];
        let (mut x0, mut p0) = (0.0, 0.5);
        for &(x1, p1) in curve {
            if size <= x1 {
                return p0 + (p1 - p0) * (size - x0) / (x1 - x0);
            }
            (x0, p0) = (x1, p1);
        }
        match curve.is_empty() {
            // Nothing known about this bucket: the trainer's curve.
            true => 1.0 / (1.0 + (-size / SCALE).exp()),
            false => p0,
        }
    }

    /// The score that stands for this record's expected result on the trainer's curve.
    pub fn score(&self, record: &Record) -> i16 {
        let score = i16::from_le_bytes([record[24], record[25]]) as i32;
        if score == 0 {
            return 0;
        }
        let expected = self.expected(bucket(record), score.unsigned_abs() as f64);
        let size = (SCALE * (expected / (1.0 - expected)).ln()).round().clamp(0.0, 32000.0) as i16;
        if score < 0 { -size } else { size }
    }
}

/// The score for a mix of what `score` says on the trainer's curve and the
/// record's own result, with this weight for the result.
fn mixed(score: i16, result: u8, weight: f64) -> i16 {
    let said = 1.0 / (1.0 + (-(score as f64) / SCALE).exp());
    // A game that was won is not a certainty for the next one like it.
    let target = ((1.0 - weight) * said + weight * result as f64 / 2.0).clamp(1e-6, 1.0 - 1e-6);
    (SCALE * (target / (1.0 - target)).ln()).round().clamp(-32000.0, 32000.0) as i16
}

/// Calls `visit` with every record of the files.
fn for_each_record(paths: &[String], mut visit: impl FnMut(&mut Record)) -> std::io::Result<()> {
    for path in paths {
        let file = File::open(path).map_err(|e| std::io::Error::new(e.kind(), format!("cannot open {path}: {e}")))?;
        let mut reader = BufReader::with_capacity(1 << 24, file);
        let mut record = [0u8; RECORD_SIZE];
        loop {
            match reader.read_exact(&mut record) {
                Ok(()) => visit(&mut record),
                Err(e) if e.kind() == ErrorKind::UnexpectedEof => break,
                Err(e) => return Err(e),
            }
        }
    }
    Ok(())
}

pub fn run(cfg: Config) {
    let out = match File::create(&cfg.out) {
        Ok(file) => file,
        Err(e) => {
            eprintln!("cannot create {}: {e}", cfg.out);
            return;
        }
    };
    let mut out = BufWriter::with_capacity(1 << 24, out);
    let (mut records, mut moved) = (0u64, 0u64);
    for inputs in &cfg.groups {
        let mut tallies = Tallies::new();
        if let Err(e) = for_each_record(inputs, |record| tallies.add(record)) {
            eprintln!("{e}");
            return;
        }
        let table = Table::new(&tallies);

        println!("{}:", inputs.join(", "));
        println!("expected result of the better side by pieces on the board and size of the score");
        println!("(the trainer's curve says 0.562, 0.651, 0.777 and 0.924):");
        println!("pieces    records    +100   +250   +500  +1000");
        for (index, bins) in tallies.0.iter().enumerate() {
            let count: u64 = bins.iter().map(|t| t.count).sum();
            let at = |size: f64| table.expected(index, size);
            println!(
                "{:2}-{:2} {count:10}   {:.3}  {:.3}  {:.3}  {:.3}",
                2 + 4 * index,
                (5 + 4 * index).min(32),
                at(100.0),
                at(250.0),
                at(500.0),
                at(1000.0)
            );
        }

        let written = for_each_record(inputs, |record| {
            let before = i16::from_le_bytes([record[24], record[25]]);
            let mut after = if cfg.keep_scores { before } else { table.score(record) };
            if let Some(weights) = &cfg.result_weights
                && record[26] <= 2
            {
                after = mixed(after, record[26], weights[bucket(record)]);
            }
            record[24..26].copy_from_slice(&after.to_le_bytes());
            out.write_all(record).expect("failed to write training data");
            records += 1;
            moved += (after as i64 - before as i64).unsigned_abs();
        });
        if let Err(e) = written {
            eprintln!("{e}");
            return;
        }
    }
    out.flush().expect("failed to write training data");
    println!(
        "done: {records} records, scores moved by {:.1} centipawns on average",
        moved as f64 / records.max(1) as f64
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::datagen::pack;
    use crate::position::Position;

    fn sigmoid(score: f64) -> f64 {
        1.0 / (1.0 + (-score / SCALE).exp())
    }

    /// `count` records of `fen` with this score, `wins` of them won by the
    /// side to move and the rest drawn.
    fn records(fen: &str, score: i32, count: usize, wins: usize) -> Vec<Record> {
        let pos = Position::from_fen(fen).unwrap();
        (0..count).map(|i| pack(&pos, score, if i < wins { 2 } else { 1 })).collect()
    }

    const PAWN_ENDING: &str = "8/8/4k3/8/8/4K3/4P3/8 w - - 0 1";
    const START: &str = "rnbqkbnr/pppppppp/8/8/8/PPPPPPPP/8/RNBQKBNR w KQkq - 0 1";

    #[test]
    fn scores_follow_the_results_of_their_bucket() {
        let mut tallies = Tallies::new();
        // Three pieces: +200 is a draw nineteen times in twenty, +600 wins half the time.
        // All pieces: +200 wins half the time.
        let mut all = records(PAWN_ENDING, 200, 1000, 50);
        all.extend(records(PAWN_ENDING, 600, 1000, 500));
        all.extend(records(START, 200, 1000, 500));
        // The same seen by the other side: the score and the result turned around.
        all.extend(records(PAWN_ENDING, -200, 1000, 0).into_iter().map(|mut r| {
            r[26] = 1;
            r
        }));
        for record in &all {
            tallies.add(record);
        }
        let table = Table::new(&tallies);
        // 2,000 records at 200 in the ending: 50 wins, the rest drawn.
        assert!((table.expected(0, 200.0) - 0.5125).abs() < 1e-9);
        assert!((table.expected(0, 600.0) - 0.75).abs() < 1e-9);
        // Half way between the two bins, and half way down to nothing.
        assert!((table.expected(0, 400.0) - (0.5125 + 0.75) / 2.0).abs() < 1e-9);
        assert!((table.expected(0, 100.0) - (0.5 + 0.5125) / 2.0).abs() < 1e-9);
        // Beyond the last bin: what was found there.
        assert!((table.expected(0, 5000.0) - 0.75).abs() < 1e-9);
        assert!((table.expected(7, 200.0) - 0.75).abs() < 1e-9);

        let ending = records(PAWN_ENDING, 200, 1, 0)[0];
        let start = records(START, 200, 1, 0)[0];
        // A draw nearly always: next to nothing. Three wins in four draws: more than it said.
        assert_eq!(table.score(&ending), (SCALE * (0.5125f64 / 0.4875).ln()).round() as i16);
        assert_eq!(table.score(&start), (SCALE * 3f64.ln()).round() as i16);
        assert!(sigmoid(table.score(&start) as f64) > sigmoid(200.0));
        // The other side's view of the same: the same size, the other sign.
        let mut mirrored = ending;
        mirrored[24..26].copy_from_slice(&(-200i16).to_le_bytes());
        assert_eq!(table.score(&mirrored), -table.score(&ending));
        // A level score stays level.
        let mut level = ending;
        level[24..26].copy_from_slice(&0i16.to_le_bytes());
        assert_eq!(table.score(&level), 0);
    }

    #[test]
    fn the_result_is_mixed_in_by_its_weight() {
        // No weight: the score as it was. All the weight: the result alone,
        // a little short of certain.
        assert_eq!(mixed(250, 2, 0.0), 250);
        assert_eq!(mixed(250, 1, 1.0), 0);
        assert_eq!(mixed(250, 2, 1.0), (SCALE * (999_999f64).ln()).round() as i16);
        assert_eq!(mixed(250, 0, 1.0), -mixed(250, 2, 1.0));
        // Half and half of 65.1% and a draw: 57.6%.
        let half = (sigmoid(250.0) + 0.5) / 2.0;
        assert_eq!(mixed(250, 1, 0.5), (SCALE * (half / (1.0 - half)).ln()).round() as i16);
        // Seen from the other side everything turns around.
        assert_eq!(mixed(-250, 1, 0.5), -mixed(250, 1, 0.5));
        assert_eq!(mixed(-250, 0, 0.3), -mixed(250, 2, 0.3));
    }

    #[test]
    fn a_larger_score_never_expects_less() {
        let mut tallies = Tallies::new();
        // The bin of 300 scored worse than the bin of 200: both get their common mean.
        for record in records(START, 200, 1000, 600).iter().chain(&records(START, 300, 1000, 400)) {
            tallies.add(record);
        }
        let table = Table::new(&tallies);
        assert!((table.expected(7, 200.0) - 0.75).abs() < 1e-9);
        assert!((table.expected(7, 300.0) - 0.75).abs() < 1e-9);
    }

    #[test]
    fn bins_with_few_records_are_left_out() {
        let mut tallies = Tallies::new();
        for record in records(START, 200, 1000, 500).iter().chain(&records(START, 400, 10, 0)) {
            tallies.add(record);
        }
        let table = Table::new(&tallies);
        assert!((table.expected(7, 400.0) - 0.75).abs() < 1e-9);
    }

    #[test]
    fn an_empty_bucket_keeps_the_trainers_curve() {
        let table = Table::new(&Tallies::new());
        assert!((table.expected(3, 250.0) - sigmoid(250.0)).abs() < 1e-12);
        let record = records(START, 250, 1, 0)[0];
        assert_eq!(table.score(&record), 250);
    }
}
