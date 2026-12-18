//! Build script: precomputes attack lookup tables so the engine can embed them
//! as plain `static` data (no runtime initialisation, no lazy-init checks).
//!
//! Outputs into `$OUT_DIR`:
//!   * `magics.rs`   - `ROOK_MAGICS` / `BISHOP_MAGICS` constants and the table length
//!   * `sliders.bin` - shared rook/bishop attack table ("fancy" magic bitboards)
//!   * `leapers.bin` - pawn (2x64), knight (64) and king (64) attacks
//!   * `lines.bin`   - BETWEEN (64x64) followed by LINE (64x64)
//!   * `net.bin`     - the evaluation network compiled into the engine
//!   * `net.rs`      - its shape: hidden layer width and king buckets
//!
//! Squares are numbered a1 = 0, b1 = 1, ..., h8 = 63.
//!
//! The network is `nets/gen15k4.bin`, a layered one 1024 wide with four king
//! buckets, unless the environment says otherwise:
//!
//!     TABX_NET=nets/other.bin TABX_NET_HIDDEN=768 TABX_NET_LAYOUT=four cargo build --release
//!
//! `TABX_NET` is the file (relative to this directory, or absolute),
//! `TABX_NET_HIDDEN` the width of its hidden layer and `TABX_NET_LAYOUT` its
//! king buckets: "single" (one set of input weights), "four", "eight" or
//! "sixteen" (see `LAYOUT_FOUR`, `LAYOUT_EIGHT` and `LAYOUT_SIXTEEN`, which
//! must match `trainer/src/layouts.rs`). `TABX_NET_LAYERS` says what
//! follows the hidden layer: "none" for the output weights alone, or the
//! widths of two further layers such as "16,32" (a network of
//! `trainer/src/bin/layered.rs`; the build then sets the `layered` cfg, and
//! `net.bin` is the file rearranged for the engine, see `layered_network`).
//! Any layout goes with either. They have to describe the file: if they do
//! not, its size does not fit and the build fails.
//! For a network that `TABX_NET` names, what is left out is taken as 768
//! wide, "single" and "none", whatever the built-in network's shape is.
//!
//! The evaluation scale is the number of centipawns the network's output is
//! multiplied by for the search. The trainer's is 400; another value
//! stretches or shrinks every evaluation against the margins of the search,
//! and which one suits depends on the network: the margins were tuned with
//! one network, and another's evaluations may be larger or less reliable.
//! It is taken from `TABX_EVAL_SCALE` if that is set, else from a file
//! beside the network with the extension `.scale` (`nets/gen15k4.scale`), else
//! it is 400. Eight numbers separated by commas give each output bucket its
//! own, from the fewest pieces to the most. Whatever the scale, the engine
//! reports scores in the trainer's centipawns.

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

const ROOK_DIRS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const BISHOP_DIRS: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
const KNIGHT_STEPS: [(i32, i32); 8] =
    [(2, 1), (2, -1), (-2, 1), (-2, -1), (1, 2), (1, -2), (-1, 2), (-1, -2)];
const KING_STEPS: [(i32, i32); 8] =
    [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)];

/// The network compiled in when the environment names no other (see above),
/// and its shape.
const DEFAULT_NET: &str = "nets/gen15k4.bin";
const DEFAULT_NET_HIDDEN: usize = 1024;
const DEFAULT_NET_LAYOUT: &str = "four";
const DEFAULT_NET_LAYERS: &str = "16,32";
/// The shape of a network that the environment names, where it says nothing.
const DEFAULT_HIDDEN: usize = 768;
const DEFAULT_LAYOUT: &str = "single";
const DEFAULT_LAYERS: &str = "none";
/// Output buckets of every network.
const OUTPUT_BUCKETS: usize = 8;
const DEFAULT_EVAL_SCALE: [i32; 8] = [400; 8];
/// King bucket of each king square on files a-d, rank 1 first, for the
/// "four" layout: the corner, the rest of the back rank, the second rank, and
/// anywhere further up the board. Files e-h are mirrored.
#[rustfmt::skip]
const LAYOUT_FOUR: [usize; 32] = [
    0, 0, 1, 1,
    2, 2, 2, 2,
    3, 3, 3, 3,
    3, 3, 3, 3,
    3, 3, 3, 3,
    3, 3, 3, 3,
    3, 3, 3, 3,
    3, 3, 3, 3,
];
/// The "eight" layout: each square of the back rank by itself, the second
/// rank in two halves, the third rank, and anywhere further up the board.
#[rustfmt::skip]
const LAYOUT_EIGHT: [usize; 32] = [
    0, 1, 2, 3,
    4, 4, 5, 5,
    6, 6, 6, 6,
    7, 7, 7, 7,
    7, 7, 7, 7,
    7, 7, 7, 7,
    7, 7, 7, 7,
    7, 7, 7, 7,
];
/// The "sixteen" layout: each square of the first two ranks by itself, the
/// third rank in two halves and the fourth in two halves, ranks 5 and 6
/// together in two halves, and ranks 7 and 8 together in two halves.
#[rustfmt::skip]
const LAYOUT_SIXTEEN: [usize; 32] = [
     0,  1,  2,  3,
     4,  5,  6,  7,
     8,  8,  9,  9,
    10, 10, 11, 11,
    12, 12, 13, 13,
    12, 12, 13, 13,
    14, 14, 15, 15,
    14, 14, 15, 15,
];

const FILE_A: u64 = 0x0101_0101_0101_0101;
const FILE_H: u64 = FILE_A << 7;
const RANK_1: u64 = 0xFF;
const RANK_8: u64 = 0xFF << 56;

fn on_board(rank: i32, file: i32) -> bool {
    (0..8).contains(&rank) && (0..8).contains(&file)
}

/// Attacks of a sliding piece on `sq` with blockers `occ`. The first blocker
/// in each direction is included in the attack set.
fn ray_attacks(sq: usize, occ: u64, dirs: &[(i32, i32); 4]) -> u64 {
    let (r0, f0) = ((sq / 8) as i32, (sq % 8) as i32);
    let mut attacks = 0u64;
    for &(dr, df) in dirs {
        let (mut r, mut f) = (r0 + dr, f0 + df);
        while on_board(r, f) {
            let bit = 1u64 << (r * 8 + f);
            attacks |= bit;
            if occ & bit != 0 {
                break;
            }
            r += dr;
            f += df;
        }
    }
    attacks
}

fn step_attacks(sq: usize, steps: &[(i32, i32)]) -> u64 {
    let (r0, f0) = ((sq / 8) as i32, (sq % 8) as i32);
    let mut attacks = 0u64;
    for &(dr, df) in steps {
        let (r, f) = (r0 + dr, f0 + df);
        if on_board(r, f) {
            attacks |= 1u64 << (r * 8 + f);
        }
    }
    attacks
}

/// xorshift64* generator; deterministic so builds are reproducible.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Random number with few bits set; good magic candidates are sparse.
    fn sparse(&mut self) -> u64 {
        self.next() & self.next() & self.next()
    }
}

struct Magic {
    mask: u64,
    magic: u64,
    shift: u32,
    offset: u32,
}

/// Finds a magic multiplier for every square and appends the corresponding
/// attack sets to `table`.
fn build_magics(dirs: &[(i32, i32); 4], rng: &mut Rng, table: &mut Vec<u64>) -> Vec<Magic> {
    let mut out = Vec::with_capacity(64);
    for sq in 0..64usize {
        // Board edges never change the attack set, unless the piece is on that edge.
        let rank_bb = 0xFFu64 << (8 * (sq / 8));
        let file_bb = FILE_A << (sq % 8);
        let edges = ((RANK_1 | RANK_8) & !rank_bb) | ((FILE_A | FILE_H) & !file_bb);
        let mask = ray_attacks(sq, 0, dirs) & !edges;
        let bits = mask.count_ones();
        let size = 1usize << bits;
        let shift = 64 - bits;

        // Enumerate every blocker subset of the mask (carry-rippler trick).
        let mut occs = Vec::with_capacity(size);
        let mut refs = Vec::with_capacity(size);
        let mut subset = 0u64;
        loop {
            occs.push(subset);
            refs.push(ray_attacks(sq, subset, dirs));
            subset = subset.wrapping_sub(mask) & mask;
            if subset == 0 {
                break;
            }
        }

        let offset = table.len();
        table.resize(offset + size, 0);
        let mut epoch = vec![0u32; size];
        let mut attempt = 0u32;
        let magic = loop {
            let candidate = rng.sparse();
            if (candidate.wrapping_mul(mask) >> 56).count_ones() < 6 {
                continue;
            }
            attempt += 1;
            let slots = &mut table[offset..offset + size];
            let mut ok = true;
            for (&occ, &att) in occs.iter().zip(&refs) {
                let idx = (occ.wrapping_mul(candidate) >> shift) as usize;
                if epoch[idx] < attempt {
                    epoch[idx] = attempt;
                    slots[idx] = att;
                } else if slots[idx] != att {
                    ok = false;
                    break;
                }
            }
            if ok {
                break candidate;
            }
        };
        out.push(Magic { mask, magic, shift, offset: offset as u32 });
    }
    out
}

fn to_bytes(values: &[u64]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_ne_bytes()).collect()
}

/// Rearranges a layered network from the trainer's file for the engine.
///
/// The trainer writes: first-layer weights and biases (16 bit), then for all
/// output buckets together the second layer's weights (by bucket, output and
/// input) and biases, the third layer's weights (by bucket, output and input)
/// and biases, the output weights and the output biases (all 32-bit floats),
/// and padding to a multiple of 64 bytes.
///
/// The engine wants the first layer as it is, and then bucket by bucket,
/// each padded to a multiple of 64 bytes:
///   * second-layer weights in 8 bits, by groups of four inputs, and in a
///     group by output: 4 x `l1` bytes a group, so that a group whose inputs
///     are all zero can be skipped and the others take one instruction per
///     eight outputs
///   * for each output of the second layer, what one step of its weights is
///     worth (see `quantise_row`)
///   * second-layer biases
///   * third-layer weights by input and then by output, so that the layer is
///     a sum of weight columns
///   * third-layer biases, output weights, output bias
fn layered_network(bytes: &[u8], inputs: usize, hidden: usize, l1: usize, l2: usize) -> Vec<u8> {
    let ob = OUTPUT_BUCKETS;
    assert!(hidden.is_multiple_of(64), "a layered network's hidden layer must be a multiple of 64 wide");
    assert!(l1.is_multiple_of(8) && l2.is_multiple_of(8), "a layered network's small layers must be multiples of 8 wide");
    let first = 2 * (inputs + 1) * hidden;
    let sizes = [4 * ob * l1 * hidden, 4 * ob * l1, 4 * ob * l2 * l1, 4 * ob * l2, 4 * ob * l2, 4 * ob];
    let expected = (first + sizes.iter().sum::<usize>()).next_multiple_of(64);
    assert!(
        bytes.len() == expected,
        "the network file has {} bytes, but a layered network with a hidden layer of {hidden} and layers of {l1} \
         and {l2} has {expected}",
        bytes.len()
    );
    let mut starts = [first; 6];
    for i in 1..6 {
        starts[i] = starts[i - 1] + sizes[i - 1];
    }
    let [l1w, l1b, l2w, l2b, l3w, l3b] = starts;
    let float = |at: usize| f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    let mut out = bytes[..first].to_vec();
    for b in 0..ob {
        let rows: Vec<(Vec<i8>, f32)> = (0..l1)
            .map(|output| {
                let row: Vec<f32> = (0..hidden).map(|i| float(l1w + 4 * ((b * l1 + output) * hidden + i))).collect();
                quantise_row(&row)
            })
            .collect();
        for group in 0..hidden / 4 {
            for (weights, _) in &rows {
                out.extend(weights[4 * group..4 * group + 4].iter().map(|&w| w as u8));
            }
        }
        for (_, unit) in &rows {
            out.extend_from_slice(&unit.to_le_bytes());
        }
        out.extend_from_slice(&bytes[l1b + 4 * b * l1..l1b + 4 * (b + 1) * l1]);
        for input in 0..l1 {
            for output in 0..l2 {
                let at = l2w + 4 * ((b * l2 + output) * l1 + input);
                out.extend_from_slice(&bytes[at..at + 4]);
            }
        }
        out.extend_from_slice(&bytes[l2b + 4 * b * l2..l2b + 4 * (b + 1) * l2]);
        out.extend_from_slice(&bytes[l3w + 4 * b * l2..l3w + 4 * (b + 1) * l2]);
        out.extend_from_slice(&bytes[l3b + 4 * b..l3b + 4 * (b + 1)]);
        out.resize(out.len().next_multiple_of(64), 0);
    }
    out
}

/// One output's second-layer weights in 8 bits, and what the engine has to
/// multiply that output's sum by to get the trainer's number.
///
/// Most of these weights are small (half of them below 1/128 in a trained
/// network) and a few are large, and how large differs from output to
/// output. So each output gets the finest steps its own largest weight
/// allows: that weight becomes 127. The inputs are the pairwise products,
/// where 1 is stored as 255 * 255 / 512 (see `pairwise` in src/nnue.rs).
/// `scripts/valloss_layered.py` does the same arithmetic, in double
/// precision like this, so that it arrives at the same numbers.
fn quantise_row(row: &[f32]) -> (Vec<i8>, f32) {
    let largest = row.iter().fold(0f64, |max, &w| max.max((w as f64).abs()));
    let scale = if largest > 0.0 { 127.0 / largest } else { 1.0 };
    let weights = row.iter().map(|&w| ((w as f64 * scale).abs() + 0.5).floor().copysign(w as f64) as i8).collect();
    (weights, (512.0 / (255.0 * 255.0) / scale) as f32)
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let out_dir = env::var("OUT_DIR").expect("OUT_DIR not set");
    let out = Path::new(&out_dir);

    // --- sliders -----------------------------------------------------------
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut table = Vec::new();
    let rook = build_magics(&ROOK_DIRS, &mut rng, &mut table);
    let bishop = build_magics(&BISHOP_DIRS, &mut rng, &mut table);

    let mut src = String::new();
    writeln!(src, "pub const SLIDER_TABLE_LEN: usize = {};", table.len()).unwrap();
    for (name, magics) in [("ROOK_MAGICS", &rook), ("BISHOP_MAGICS", &bishop)] {
        writeln!(src, "pub static {name}: [Magic; 64] = [").unwrap();
        for m in magics {
            writeln!(
                src,
                "    Magic {{ mask: {:#018x}, magic: {:#018x}, shift: {}, offset: {} }},",
                m.mask, m.magic, m.shift, m.offset
            )
            .unwrap();
        }
        writeln!(src, "];").unwrap();
    }
    fs::write(out.join("magics.rs"), src).unwrap();
    fs::write(out.join("sliders.bin"), to_bytes(&table)).unwrap();

    // --- leapers -----------------------------------------------------------
    let mut leapers = Vec::with_capacity(256);
    for sq in 0..64 {
        leapers.push(step_attacks(sq, &[(1, -1), (1, 1)])); // white pawn
    }
    for sq in 0..64 {
        leapers.push(step_attacks(sq, &[(-1, -1), (-1, 1)])); // black pawn
    }
    for sq in 0..64 {
        leapers.push(step_attacks(sq, &KNIGHT_STEPS));
    }
    for sq in 0..64 {
        leapers.push(step_attacks(sq, &KING_STEPS));
    }
    fs::write(out.join("leapers.bin"), to_bytes(&leapers)).unwrap();

    // --- between / line ----------------------------------------------------
    let mut between = vec![0u64; 64 * 64];
    let mut line = vec![0u64; 64 * 64];
    for a in 0..64usize {
        for b in 0..64usize {
            if a == b {
                continue;
            }
            for dirs in [&ROOK_DIRS, &BISHOP_DIRS] {
                if ray_attacks(a, 0, dirs) & (1u64 << b) != 0 {
                    between[a * 64 + b] =
                        ray_attacks(a, 1u64 << b, dirs) & ray_attacks(b, 1u64 << a, dirs);
                    line[a * 64 + b] = (ray_attacks(a, 0, dirs) & ray_attacks(b, 0, dirs))
                        | (1u64 << a)
                        | (1u64 << b);
                }
            }
        }
    }
    between.extend_from_slice(&line);
    fs::write(out.join("lines.bin"), to_bytes(&between)).unwrap();

    // --- network -------------------------------------------------------------
    for name in ["TABX_NET", "TABX_NET_HIDDEN", "TABX_NET_LAYOUT", "TABX_NET_LAYERS", "TABX_EVAL_SCALE"] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    let manifest = env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR not set");
    let net = env::var("TABX_NET").unwrap_or_else(|_| DEFAULT_NET.to_string());
    // The built-in network has its own shape; a named one has the plain shape unless told.
    let (default_hidden, default_layout, default_layers) = if env::var("TABX_NET").is_ok() {
        (DEFAULT_HIDDEN, DEFAULT_LAYOUT, DEFAULT_LAYERS)
    } else {
        (DEFAULT_NET_HIDDEN, DEFAULT_NET_LAYOUT, DEFAULT_NET_LAYERS)
    };
    // An absolute path stays as it is; a relative one is taken from here.
    let net_path = Path::new(&manifest).join(&net);
    println!("cargo:rerun-if-changed={}", net_path.display());
    let bytes = fs::read(&net_path).unwrap_or_else(|e| panic!("cannot read the network {}: {e}", net_path.display()));
    let hidden = match env::var("TABX_NET_HIDDEN") {
        Ok(text) => text.parse().unwrap_or_else(|_| panic!("TABX_NET_HIDDEN must be a number, not {text:?}")),
        Err(_) => default_hidden,
    };
    let layout = env::var("TABX_NET_LAYOUT").unwrap_or_else(|_| default_layout.to_string());
    let buckets = match layout.as_str() {
        "single" => [0; 32],
        "four" => LAYOUT_FOUR,
        "eight" => LAYOUT_EIGHT,
        "sixteen" => LAYOUT_SIXTEEN,
        other => panic!("TABX_NET_LAYOUT must be \"single\", \"four\", \"eight\" or \"sixteen\", not {other:?}"),
    };
    let layers_text = env::var("TABX_NET_LAYERS").unwrap_or_else(|_| default_layers.to_string());
    let layers: Option<(usize, usize)> = if layers_text == "none" {
        None
    } else {
        let widths: Vec<usize> = layers_text.split(',').filter_map(|n| n.trim().parse().ok()).collect();
        match widths[..] {
            [l1, l2] if layers_text.matches(',').count() == 1 => Some((l1, l2)),
            _ => panic!("TABX_NET_LAYERS must be \"none\" or two widths such as \"16,32\", not {layers_text:?}"),
        }
    };
    println!("cargo:rustc-check-cfg=cfg(layered)");
    let bytes = match layers {
        Some((l1, l2)) => {
            println!("cargo:rustc-cfg=layered");
            let inputs = 768 * (buckets.iter().max().unwrap() + 1);
            layered_network(&bytes, inputs, hidden, l1, l2)
        }
        None => bytes,
    };
    let mut src = String::new();
    if let Some((l1, l2)) = layers {
        writeln!(src, "/// Widths of the two layers between the hidden layer and the output.").unwrap();
        writeln!(src, "const L1: usize = {l1};").unwrap();
        writeln!(src, "const L2: usize = {l2};").unwrap();
    }
    writeln!(src, "/// Width of the network's hidden layer.").unwrap();
    writeln!(src, "pub const HIDDEN: usize = {hidden};").unwrap();
    writeln!(src, "/// King bucket for each king square on files a-d, from the viewer's point of").unwrap();
    writeln!(src, "/// view, rank 1 first. Files e-h use the mirrored square.").unwrap();
    writeln!(src, "const BUCKET_LAYOUT: [usize; 32] = {buckets:?};").unwrap();
    // The scale: the environment, else the file beside the network, else 400.
    let scale_file = net_path.with_extension("scale");
    if scale_file.exists() {
        println!("cargo:rerun-if-changed={}", scale_file.display());
    } else if let Some(folder) = scale_file.parent() {
        // So that the file is noticed once it is there.
        println!("cargo:rerun-if-changed={}", folder.display());
    }
    let scale: [i32; 8] = match env::var("TABX_EVAL_SCALE").ok().or_else(|| fs::read_to_string(&scale_file).ok()) {
        Some(text) => {
            let numbers: Vec<i32> = text
                .trim()
                .split(',')
                .map(|n| n.trim().parse().unwrap_or_else(|_| panic!("the evaluation scale must be numbers, not {text:?}")))
                .collect();
            match numbers.len() {
                1 => [numbers[0]; 8],
                8 => numbers.try_into().unwrap(),
                _ => panic!("the evaluation scale must be one number or eight, not {text:?}"),
            }
        }
        None => DEFAULT_EVAL_SCALE,
    };
    writeln!(src, "/// Centipawns per unit of the network's output, for each output bucket.").unwrap();
    writeln!(src, "const SCALE: [i32; 8] = {scale:?};").unwrap();
    let stem = net_path.file_stem().and_then(|s| s.to_str()).unwrap_or("network");
    writeln!(src, "/// Name of the network file, for `uci` and `bench` output.").unwrap();
    writeln!(src, "pub const NET_NAME: &str = {stem:?};").unwrap();
    fs::write(out.join("net.rs"), src).unwrap();
    fs::write(out.join("net.bin"), bytes).unwrap();
}
