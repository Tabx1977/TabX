//! Training data from several files at once.
//!
//! The main files are read from start to end, again and again, the way
//! bullet's own loader reads them. Each extra file is mixed into that
//! stream so that it is read a given number of times, which need not be
//! whole, in every pass over the main files: its records are taken in the
//! file's order and placed at random among the others.
//!
//! A mixture of the rounds of games with a few million positions of another
//! kind so needs no copy of the games on disk, and the weight of the other
//! kind is an option of the training run instead of a property of a file.
//!
//! Every file must be shuffled already: nothing is reordered within a file.

use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    sync::mpsc,
};

use bullet_lib::value::loader::CanBeDirectlySequentiallyLoaded;
use bullet_trainer::reader::DataReader;

/// Bytes of a training record.
pub const RECORD_SIZE: usize = 32;
/// Records of the main files that are read, and mixed with their share of
/// the extra files, at a time.
const CHUNK: usize = 1 << 20;

/// Number of whole records in a file.
pub fn records(path: &str) -> u64 {
    let bytes = std::fs::metadata(path).unwrap_or_else(|e| panic!("{path}: {e}")).len();
    assert!(bytes.is_multiple_of(RECORD_SIZE as u64), "{path} is not a whole number of records");
    bytes / RECORD_SIZE as u64
}

/// Batches of `batch` records in a superbatch when the run is to make
/// `passes` passes, of `a_pass` records each, in `superbatches` superbatches.
pub fn batches_per_superbatch(a_pass: u64, passes: f64, superbatches: usize, batch: usize) -> usize {
    (a_pass as f64 * passes / (batch as f64 * superbatches as f64)) as usize
}

#[derive(Clone)]
pub struct MixedLoader {
    main: Vec<String>,
    /// Each extra file with the number of times it is read in a pass over the main files.
    extras: Vec<(String, f64)>,
    seed: u64,
    chunk: usize,
}

impl MixedLoader {
    /// `extras` are given as `FILE:TIMES`, or `FILE` alone for once.
    pub fn new(main: &[String], extras: &[String], seed: u64) -> MixedLoader {
        assert!(!main.is_empty(), "no main file");
        let extras: Vec<(String, f64)> = extras
            .iter()
            .map(|spec| match spec.rsplit_once(':') {
                Some((path, times)) => {
                    (path.to_string(), times.parse().unwrap_or_else(|_| panic!("{spec}: FILE:TIMES expected")))
                }
                None => (spec.clone(), 1.0),
            })
            .collect();
        for (path, times) in &extras {
            assert!(*times > 0.0 && times.is_finite(), "{path}: the number of times must be positive");
            assert!(records(path) > 0, "{path} is empty");
        }
        let loader = MixedLoader { main: main.to_vec(), extras, seed, chunk: CHUNK };
        assert!(loader.main_records() > 0, "the main files are empty");
        loader
    }

    fn main_records(&self) -> u64 {
        self.main.iter().map(|path| records(path)).sum()
    }

    /// Records delivered in one pass over the main files, the extra files' share included.
    pub fn records_per_pass(&self) -> u64 {
        self.main_records() + self.extras.iter().map(|(path, times)| share(path, *times)).sum::<u64>()
    }

    /// One line a file for the training log.
    pub fn describe(&self) -> String {
        let total = self.records_per_pass() as f64;
        let mut text = format!(
            "mixed data, {} records a pass: {} of {} ({:.1}%)",
            self.records_per_pass(),
            self.main_records(),
            self.main.join(" + "),
            100.0 * self.main_records() as f64 / total
        );
        for (path, times) in &self.extras {
            let n = records(path);
            text += &format!("\n  + {n} of {path} x {times} ({:.1}%)", 100.0 * share(path, *times) as f64 / total);
        }
        text
    }

    /// Makes the stream chunk by chunk and hands each to `send` until that returns false.
    fn produce<T: CanBeDirectlySequentiallyLoaded>(
        &self,
        mut buffer: impl FnMut() -> Vec<T>,
        mut send: impl FnMut(Vec<T>) -> bool,
    ) {
        let main_records = self.main_records();
        let mut extras: Vec<Extra<T>> = self
            .extras
            .iter()
            .map(|(path, times)| Extra {
                file: File::open(path).unwrap_or_else(|e| panic!("{path}: {e}")),
                a_pass: share(path, *times),
                given: 0,
                buf: Vec::new(),
                len: 0,
            })
            .collect();
        // Records of the main files so far, over all passes.
        let mut seen = 0u64;
        let mut rng = Rng::new(self.seed);
        let mut main: Vec<T> = vec![zeroed(); self.chunk];
        let mut left = vec![0usize; extras.len() + 1];
        loop {
            for path in &self.main {
                let mut file = File::open(path).unwrap_or_else(|e| panic!("{path}: {e}"));
                loop {
                    let n = read_records(&mut file, &mut main);
                    if n == 0 {
                        break;
                    }
                    let mut out = buffer();
                    out.clear();
                    seen += n as u64;
                    left[0] = n;
                    for (extra, left) in extras.iter_mut().zip(&mut left[1..]) {
                        extra.take(seen, main_records);
                        *left = extra.len;
                    }
                    // Every order of the chunk's records that keeps each
                    // file's own order is equally likely: the next record
                    // comes from a file with the chance of what that file
                    // still has to give.
                    let mut total: usize = left.iter().sum();
                    out.reserve(total);
                    let mut at = vec![0usize; left.len()];
                    while total > 0 {
                        let mut pick = rng.below(total as u64) as usize;
                        let mut source = 0;
                        while pick >= left[source] {
                            pick -= left[source];
                            source += 1;
                        }
                        out.push(if source == 0 { main[at[0]] } else { extras[source - 1].buf[at[source]] });
                        at[source] += 1;
                        left[source] -= 1;
                        total -= 1;
                    }
                    if !send(out) {
                        return;
                    }
                }
            }
        }
    }
}

impl<T: CanBeDirectlySequentiallyLoaded> DataReader<T> for MixedLoader {
    fn read_chunks<F: FnMut(&[T]) -> bool>(&self, skip: usize, mut f: F) {
        assert_eq!(std::mem::size_of::<T>(), RECORD_SIZE, "the record size is not the one the files are counted with");
        assert_eq!(skip, 0, "the mixed loader reads from the start only");
        // The stream is made on a thread of its own, a chunk or two ahead of
        // the training; the chunks' buffers come back to be filled again.
        let (full, chunks) = mpsc::sync_channel::<Vec<T>>(1);
        let (used, empty) = mpsc::channel::<Vec<T>>();
        std::thread::scope(|scope| {
            scope.spawn(move || {
                let buffer = || empty.try_recv().unwrap_or_default();
                self.produce(buffer, |chunk| full.send(chunk).is_ok())
            });
            let chunks = chunks;
            while let Ok(chunk) = chunks.recv() {
                let stop = f(&chunk);
                let _ = used.send(chunk);
                if stop {
                    break;
                }
            }
            // Dropping the receiver here ends the other thread at its next chunk.
        });
    }
}

/// Records of an extra file in one pass over the main files.
fn share(path: &str, times: f64) -> u64 {
    (times * records(path) as f64).round() as u64
}

/// An extra file and its share of the chunk at hand.
struct Extra<T> {
    file: File,
    /// Its records in one pass over the main files.
    a_pass: u64,
    /// Its records so far.
    given: u64,
    buf: Vec<T>,
    len: usize,
}

impl<T: CanBeDirectlySequentiallyLoaded> Extra<T> {
    /// Reads what the file is owed once `seen` records of the main files,
    /// which hold `main_records`, have been read: its share of them in whole
    /// records, less what it has given. It goes on where the last chunk
    /// stopped and starts over at the file's end.
    fn take(&mut self, seen: u64, main_records: u64) {
        let due = (seen as u128 * self.a_pass as u128 / main_records as u128) as u64;
        let n = (due - self.given) as usize;
        self.given = due;
        if self.buf.len() < n {
            self.buf.resize(n, zeroed());
        }
        let mut filled = 0;
        while filled < n {
            let read = read_records(&mut self.file, &mut self.buf[filled..n]);
            if read == 0 {
                self.file.seek(SeekFrom::Start(0)).unwrap();
            }
            filled += read;
        }
        self.len = n;
    }
}

/// A record of zero bytes.
fn zeroed<T: CanBeDirectlySequentiallyLoaded>() -> T {
    // The trait promises that any bytes are a valid record.
    unsafe { std::mem::zeroed() }
}

/// Fills `buf` from the file as far as the file goes; returns the number of records read.
fn read_records<T: CanBeDirectlySequentiallyLoaded>(file: &mut File, buf: &mut [T]) -> usize {
    let size = std::mem::size_of::<T>();
    // The trait promises that any bytes are a valid record.
    let bytes = unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(buf)) };
    let mut filled = 0;
    while filled < bytes.len() {
        match file.read(&mut bytes[filled..]).expect("reading training data") {
            0 => break,
            n => filled += n,
        }
    }
    assert!(filled % size == 0, "the file ends within a record");
    filled / size
}

/// xorshift64*, which is plenty for placing records.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// A number below `n`.
    fn below(&mut self, n: u64) -> u64 {
        ((self.next() as u128 * n as u128) >> 64) as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[derive(Clone, Copy)]
    #[repr(C)]
    struct Record {
        file: u64,
        index: u64,
        rest: [u64; 2],
    }
    unsafe impl CanBeDirectlySequentiallyLoaded for Record {}

    /// Writes a file of `n` records that say which file they are from and where in it.
    fn write(dir: &std::path::Path, file: u64, n: u64) -> String {
        let path = dir.join(format!("{file}.bin"));
        let mut out = std::io::BufWriter::new(File::create(&path).unwrap());
        for index in 0..n {
            for word in [file, index, 0, 0] {
                out.write_all(&word.to_le_bytes()).unwrap();
            }
        }
        path.to_str().unwrap().to_string()
    }

    /// The first `want` records of the stream.
    fn stream(loader: &MixedLoader, want: usize) -> Vec<Record> {
        let mut got: Vec<Record> = Vec::new();
        loader.read_chunks(0, |chunk: &[Record]| {
            got.extend_from_slice(chunk);
            got.len() >= want
        });
        got.truncate(want);
        got
    }

    fn scratch(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("tabx-mix-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn a_pass_holds_the_main_file_once_and_each_extra_file_its_number_of_times() {
        let dir = scratch("pass");
        let main = [write(&dir, 0, 10_000), write(&dir, 1, 5_000)];
        let extras = [format!("{}:3", write(&dir, 2, 700)), format!("{}:0.5", write(&dir, 3, 1_000))];
        let mut loader = MixedLoader::new(&main, &extras, 1);
        loader.chunk = 1_000; // several chunks a file, and one that is cut short by the end of a file
        let pass = loader.records_per_pass() as usize;
        assert_eq!(pass, 15_000 + 2_100 + 500);

        let got = stream(&loader, 2 * pass);
        for (number, part) in got.chunks(pass).enumerate() {
            // The main files' records come once each and in their order.
            let from_main: Vec<(u64, u64)> = part.iter().filter(|r| r.file < 2).map(|r| (r.file, r.index)).collect();
            let expected: Vec<(u64, u64)> = (0..10_000).map(|i| (0, i)).chain((0..5_000).map(|i| (1, i))).collect();
            assert_eq!(from_main, expected, "pass {number}");
            // The first extra file comes three times over, in its order, and goes on where it was.
            let from_first: Vec<u64> = part.iter().filter(|r| r.file == 2).map(|r| r.index).collect();
            assert_eq!(from_first, (0..2_100).map(|i| i % 700).collect::<Vec<u64>>(), "pass {number}");
            // Half of the second one, and the other half in the next pass.
            let from_second: Vec<u64> = part.iter().filter(|r| r.file == 3).map(|r| r.index).collect();
            assert_eq!(from_second, (0..500).map(|i| i + 500 * number as u64).collect::<Vec<u64>>(), "pass {number}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The speed of the stream on real files, and what part of it is marked
    /// as probes (bit 3 of a record's last byte):
    /// `MIX_MAIN=FILE MIX_EXTRA=FILE:TIMES cargo test --release -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn speed_on_real_files() {
        let main = [std::env::var("MIX_MAIN").expect("MIX_MAIN")];
        let extras: Vec<String> = std::env::var("MIX_EXTRA").into_iter().filter(|spec| !spec.is_empty()).collect();
        let want: usize = std::env::var("MIX_RECORDS").map(|n| n.parse().unwrap()).unwrap_or(60_000_000);
        let loader = MixedLoader::new(&main, &extras, 1);
        println!("{}", loader.describe());
        let start = std::time::Instant::now();
        let (mut seen, mut probes, mut parts) = (0usize, 0usize, Vec::new());
        loader.read_chunks(0, |chunk: &[Record]| {
            let here = chunk.iter().filter(|r| r.rest[1] >> 59 & 1 == 1).count();
            parts.push(100.0 * here as f64 / chunk.len() as f64);
            probes += here;
            seen += chunk.len();
            seen >= want
        });
        let time = start.elapsed().as_secs_f64();
        let (low, high) = parts.iter().fold((f64::MAX, f64::MIN), |(low, high), &x| (low.min(x), high.max(x)));
        println!(
            "{seen} records in {time:.1} s: {:.1}M a second; marked as probes {:.2}% (a chunk: {low:.2}% to {high:.2}%)",
            seen as f64 / time / 1e6,
            100.0 * probes as f64 / seen as f64
        );
    }

    #[test]
    fn the_extra_records_are_spread_evenly_and_not_in_a_pattern() {
        let dir = scratch("spread");
        let main = [write(&dir, 0, 200_000)];
        let extras = [format!("{}:1", write(&dir, 1, 20_000))];
        let mut loader = MixedLoader::new(&main, &extras, 7);
        loader.chunk = 50_000;
        let got = stream(&loader, 220_000);
        // In every stretch of 2,200 records about 200 are extra ones (the
        // spread of a count like that is 13).
        let counts: Vec<usize> = got.chunks(2_200).map(|part| part.iter().filter(|r| r.file == 1).count()).collect();
        assert_eq!(counts.iter().sum::<usize>(), 20_000);
        assert!(counts.iter().all(|&n| (130..=270).contains(&n)), "{counts:?}");
        // The distances between them vary as chance has it: one in eleven
        // follows another directly, and some stretch of sixty has none.
        let places: Vec<usize> = (0..got.len()).filter(|&i| got[i].file == 1).collect();
        let adjacent = places.windows(2).filter(|w| w[1] == w[0] + 1).count();
        assert!((1_400..=2_200).contains(&adjacent), "{adjacent}");
        assert!(places.windows(2).any(|w| w[1] - w[0] > 60));
        // Another seed places them elsewhere, the same seed in the same places.
        let again = stream(&loader, 220_000);
        assert!(got.iter().zip(&again).all(|(a, b)| a.file == b.file && a.index == b.index));
        loader.seed = 8;
        let other = stream(&loader, 220_000);
        assert!(got.iter().zip(&other).any(|(a, b)| a.file != b.file));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
