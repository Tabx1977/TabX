//! NNUE evaluation: a `(768 x INPUT_BUCKETS -> HIDDEN) x 2 -> OUTPUT_BUCKETS`
//! network, or a layered one with two small layers before the output (see
//! below; the build decides, with the `layered` cfg).
//!
//! Inputs are one bit per (piece colour, piece type, square), seen once from
//! each side's point of view. Optionally the board is mirrored so that the
//! viewer's own king is always on files a-d, and a separate set of input
//! weights is used depending on where that king stands ("king buckets").
//!
//! The first layer's output for both points of view (the "accumulator") is
//! updated incrementally as moves are made: a move only changes a few inputs,
//! so only a few weight columns are added or subtracted. Only when a king
//! changes bucket or crosses the mirror line is that side's half rebuilt, and
//! a `RefreshCache` keeps that cheap as well.
//!
//! The output layer applies a squared clipped ReLU to both accumulators (side
//! to move first) and takes a dot product with one of several weight sets,
//! chosen by the number of pieces on the board ("output buckets").
//!
//! The layered network, `(768 x INPUT_BUCKETS -> HIDDEN) x 2 -> L1 -> L2 -> 1`
//! with the last three layers once per output bucket, treats the accumulators differently:
//! each one's values are clipped to 0..1 and multiplied in pairs, the first
//! half with the second, which leaves `HIDDEN / 2` products a side. Most of
//! them are zero, and the second layer only looks at the ones that are not.
//! Its `L1` sums are whole numbers; the rest is small and done in floating
//! point, with the squared clipped activation after each layer.
//!
//! Weights are trained with the `trainer/` crate and stored quantised: first
//! layer times `QA`, the plain network's output weights times `QB`. A
//! layered network's second-layer weights are 8 bits wide with a step of
//! their own for each output, chosen by build.rs; its last two layers are
//! floats. The constants below must match the trainer.

use crate::position::Position;
use crate::types::*;

// HIDDEN, BUCKET_LAYOUT, SCALE and NET_NAME (and L1 and L2 for a layered
// network), written by build.rs for the network it compiles in
// (`nets/gen15k4.bin` unless the environment names another).
include!(concat!(env!("OUT_DIR"), "/net.rs"));
const OUTPUT_BUCKETS: usize = 8;
/// Mirror the board horizontally when the viewer's king is on files e-h.
const MIRRORED: bool = true;
const INPUT_BUCKETS: usize = max_bucket(&BUCKET_LAYOUT) + 1;

const QA: i32 = 255;
#[cfg(not(layered))]
const QB: i32 = 64;
/// The scale the search works with for a full board (`SCALE` comes from
/// build.rs). The trainer's is 400, and that is what scores are reported in:
/// see `search::to_centipawns`.
pub const SCORE_UNIT: i32 = SCALE[OUTPUT_BUCKETS - 1];

/// Largest evaluation the network may return; keeps evaluations clear of mate scores.
const MAX_EVAL: i32 = 30_000;

const fn max_bucket(layout: &[usize; 32]) -> usize {
    let mut max = 0;
    let mut i = 0;
    while i < 32 {
        if layout[i] > max {
            max = layout[i];
        }
        i += 1;
    }
    max
}

/// `BUCKET_LAYOUT` expanded to all 64 squares.
const KING_BUCKETS: [usize; 64] = {
    let mut table = [0; 64];
    let mut sq = 0;
    while sq < 64 {
        let file = sq % 8;
        let mirrored_file = if file > 3 { 7 - file } else { file };
        table[sq] = BUCKET_LAYOUT[(sq / 8) * 4 + mirrored_file];
        sq += 1;
    }
    table
};

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Column([i16; HIDDEN]);

/// Layout of the network file written by the trainer (a layered network's
/// as build.rs rearranges it).
#[repr(C)]
struct Network {
    /// One column per input feature, king bucket by king bucket.
    feature_weights: [Column; 768 * INPUT_BUCKETS],
    feature_bias: Column,
    /// Per output bucket: weights for the side to move's accumulator, then the opponent's.
    #[cfg(not(layered))]
    output_weights: [[Column; 2]; OUTPUT_BUCKETS],
    #[cfg(not(layered))]
    output_bias: [i16; OUTPUT_BUCKETS],
    #[cfg(layered)]
    layers: [Layers; OUTPUT_BUCKETS],
}

/// What follows the accumulators in a layered network, for one output bucket.
#[cfg(layered)]
#[repr(C, align(64))]
pub(crate) struct Layers {
    /// Second layer: for each group of four inputs, each output's four weights.
    l1_weights: [[i8; 4 * L1]; HIDDEN / 4],
    /// What each output's sum has to be multiplied by: build.rs gives every
    /// output's weights the finest steps they fit into.
    l1_unit: [f32; L1],
    l1_bias: [f32; L1],
    /// Third layer: for each input, its weight for every output.
    l2_weights: [[f32; L2]; L1],
    l2_bias: [f32; L2],
    l3_weights: [f32; L2],
    l3_bias: f32,
}

// SAFETY: `Network` consists only of integers, floats and padding, the file
// has exactly its size (checked at compile time by `transmute`), and any bit
// pattern is a valid value of each.
static NET: Network = unsafe {
    std::mem::transmute(*include_bytes!(concat!(env!("OUT_DIR"), "/net.bin")))
};

/// Number of ways one side can view the board: each king bucket, mirrored or not.
const VIEWS: usize = 2 * INPUT_BUCKETS;

/// Number of king buckets, for the tests.
#[cfg(test)]
pub(crate) const KING_BUCKET_COUNT: usize = INPUT_BUCKETS;

/// The king bucket of `perspective` with its king on `king_sq`, for the tests.
#[cfg(test)]
pub(crate) fn king_bucket(perspective: Color, king_sq: Square) -> usize {
    View::new(perspective, king_sq).bucket_offset / 768
}

/// How one side views the board: which input weights to use and whether
/// squares are mirrored. Depends only on that side's king square.
#[derive(Clone, Copy, PartialEq, Eq)]
struct View {
    /// Offset of the king bucket's block of feature weights.
    bucket_offset: usize,
    /// XOR mask applied to squares: 56 flips ranks (Black), 7 mirrors files.
    square_flip: usize,
}

impl View {
    #[inline(always)]
    fn new(perspective: Color, king_sq: Square) -> View {
        let mut flip = if perspective == Color::White { 0 } else { 56 };
        let relative_king = king_sq.idx() ^ flip;
        if MIRRORED && relative_king % 8 > 3 {
            flip ^= 7;
        }
        View { bucket_offset: 768 * KING_BUCKETS[relative_king], square_flip: flip }
    }

    /// Number of this view among the `VIEWS` one side can have.
    #[inline(always)]
    fn index(self) -> usize {
        self.bucket_offset / 768 * 2 + (self.square_flip & 7 != 0) as usize
    }

    /// Weight column of the input feature for `piece` on `sq`: own pieces
    /// first, then the opponent's.
    #[inline(always)]
    fn weights(self, perspective: Color, piece: Piece, sq: Square) -> &'static [i16; HIDDEN] {
        let theirs = (piece.color() != perspective) as usize;
        let index =
            self.bucket_offset + theirs * 384 + piece.piece_type().idx() * 64 + (sq.idx() ^ self.square_flip);
        &NET.feature_weights[index].0
    }
}

/// The pieces a move puts on the board and takes off it: everything needed
/// to update an accumulator later, without the position the move was made in.
#[derive(Clone, Copy)]
pub struct Delta {
    adds: [(Piece, Square); 2],
    subs: [(Piece, Square); 2],
    add_count: u8,
    sub_count: u8,
    /// King squares after the move, White's then Black's.
    kings: [Square; 2],
    /// Whether each side's half has to be rebuilt because its king changed
    /// bucket or crossed the mirror line.
    refresh: [bool; 2],
}

impl Delta {
    /// A null move changes nothing.
    pub const NULL: Delta = Delta {
        adds: [(Piece::NONE, Square::NONE); 2],
        subs: [(Piece::NONE, Square::NONE); 2],
        add_count: 0,
        sub_count: 0,
        kings: [Square::NONE; 2],
        refresh: [false; 2],
    };

    /// Piece changes of `mv`, played in `pos`.
    #[inline]
    pub fn from_move(pos: &Position, mv: Move) -> Delta {
        let us = pos.stm();
        let (from, to) = (mv.from(), mv.to());
        let piece = pos.piece_on(from);
        let mut delta = Delta {
            adds: [(piece, to); 2],
            subs: [(piece, from); 2],
            add_count: 1,
            sub_count: 1,
            kings: [pos.king_sq(Color::White), pos.king_sq(Color::Black)],
            refresh: [false; 2],
        };
        if mv.is_castle() {
            let kingside = to.file() > from.file();
            let rook = Piece::new(us, PieceType::Rook);
            delta.adds[0] = (piece, Square::from_fr(if kingside { 6 } else { 2 }, from.rank()));
            delta.adds[1] = (rook, Square::from_fr(if kingside { 5 } else { 3 }, from.rank()));
            delta.subs[1] = (rook, to);
            (delta.add_count, delta.sub_count) = (2, 2);
        } else {
            if mv.is_promo() {
                delta.adds[0] = (Piece::new(us, mv.promo_type()), to);
            }
            if mv.is_capture() {
                let cap_sq = if mv.is_en_passant() { Square(to.0 ^ 8) } else { to };
                delta.subs[1] = (pos.piece_on(cap_sq), cap_sq);
                delta.sub_count = 2;
            }
        }
        if piece.piece_type() == PieceType::King {
            let king_to = delta.adds[0].1;
            delta.refresh[us.idx()] = View::new(us, from) != View::new(us, king_to);
            delta.kings[us.idx()] = king_to;
        }
        delta
    }

    /// True if applying this delta needs the position after the move.
    #[inline(always)]
    pub fn needs_position(&self) -> bool {
        self.refresh[0] | self.refresh[1]
    }
}

/// One side's half of an accumulator, with the pieces it was computed for.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct CacheEntry {
    vals: [i16; HIDDEN],
    /// The pieces the values stand for, by colour and by type.
    colors: [Bitboard; 2],
    pieces: [Bitboard; 6],
}

/// For each side and each of its views of the board, the half-accumulator
/// last rebuilt through that view. When a king changes bucket or crosses the
/// mirror line, the rebuild starts from there: the position it was made for
/// is usually a close relative in the search tree, so a few pieces have to
/// be added and taken off instead of every piece on the board. An entry
/// describes its own position, so the cache never has to be cleared. One per
/// search thread.
pub struct RefreshCache {
    /// By side, then by `View::index`.
    entries: Box<[[CacheEntry; VIEWS]; 2]>,
}

impl RefreshCache {
    pub fn new() -> RefreshCache {
        // No pieces: the bias alone.
        let empty =
            CacheEntry { vals: NET.feature_bias.0, colors: [Bitboard::EMPTY; 2], pieces: [Bitboard::EMPTY; 6] };
        RefreshCache { entries: Box::new([[empty; VIEWS]; 2]) }
    }
}

/// First-layer outputs from White's and Black's point of view.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(C, align(64))]
pub struct Accumulator {
    vals: [[i16; HIDDEN]; 2],
}

impl Accumulator {
    pub fn new(pos: &Position) -> Accumulator {
        let mut acc = Accumulator { vals: [[0; HIDDEN]; 2] };
        acc.refresh(pos);
        acc
    }

    /// Recomputes both halves from scratch.
    pub fn refresh(&mut self, pos: &Position) {
        self.refresh_side(pos, Color::White);
        self.refresh_side(pos, Color::Black);
    }

    /// Recomputes one side's half from scratch.
    fn refresh_side(&mut self, pos: &Position, perspective: Color) {
        let view = View::new(perspective, pos.king_sq(perspective));
        let vals = &mut self.vals[perspective.idx()];
        *vals = NET.feature_bias.0;
        for sq in pos.occupied() {
            let weights = view.weights(perspective, pos.piece_on(sq), sq);
            for i in 0..HIDDEN {
                vals[i] = vals[i].wrapping_add(weights[i]);
            }
        }
    }

    /// Rebuilds both halves for `pos` by way of `cache`, which leaves the
    /// cache ready for the positions near `pos`.
    pub fn refresh_cached(&mut self, pos: &Position, cache: &mut RefreshCache) {
        self.refresh_side_cached(pos, Color::White, cache);
        self.refresh_side_cached(pos, Color::Black, cache);
    }

    /// Rebuilds one side's half for `pos`: takes the half last rebuilt
    /// through the same view from `cache`, and adds and takes off the pieces
    /// that differ. The result is the same as `refresh_side`'s.
    fn refresh_side_cached(&mut self, pos: &Position, perspective: Color, cache: &mut RefreshCache) {
        let view = View::new(perspective, pos.king_sq(perspective));
        let entry = &mut cache.entries[perspective.idx()][view.index()];
        let mut adds = [&NET.feature_bias.0; 32];
        let mut subs = [&NET.feature_bias.0; 32];
        let (mut add_count, mut sub_count) = (0, 0);
        for color in [Color::White, Color::Black] {
            for pt in PieceType::ALL {
                let now = pos.pieces(color, pt);
                let before = entry.colors[color.idx()] & entry.pieces[pt.idx()];
                let piece = Piece::new(color, pt);
                for sq in now & !before {
                    adds[add_count] = view.weights(perspective, piece, sq);
                    add_count += 1;
                }
                for sq in before & !now {
                    subs[sub_count] = view.weights(perspective, piece, sq);
                    sub_count += 1;
                }
            }
        }
        let vals = &mut entry.vals;
        if sub_count > pos.occupied().count() as usize {
            // The cached position has little in common with this one (it had
            // many more pieces): adding up the board is less work.
            *vals = NET.feature_bias.0;
            for sq in pos.occupied() {
                let weights = view.weights(perspective, pos.piece_on(sq), sq);
                for i in 0..HIDDEN {
                    vals[i] = vals[i].wrapping_add(weights[i]);
                }
            }
        } else {
            let paired = add_count.min(sub_count);
            for (add, sub) in adds[..paired].iter().zip(&subs[..paired]) {
                for i in 0..HIDDEN {
                    vals[i] = vals[i].wrapping_add(add[i]).wrapping_sub(sub[i]);
                }
            }
            for add in &adds[paired..add_count] {
                for i in 0..HIDDEN {
                    vals[i] = vals[i].wrapping_add(add[i]);
                }
            }
            for sub in &subs[paired..sub_count] {
                for i in 0..HIDDEN {
                    vals[i] = vals[i].wrapping_sub(sub[i]);
                }
            }
        }
        entry.colors = [pos.by_color(Color::White), pos.by_color(Color::Black)];
        entry.pieces = PieceType::ALL.map(|pt| pos.by_type(pt));
        self.vals[perspective.idx()] = entry.vals;
    }

    /// Sets `self` to `parent` with the move `mv` applied; `pos` is the position before the move.
    #[cfg(test)]
    pub fn update(&mut self, parent: &Accumulator, pos: &Position, mv: Move, cache: &mut RefreshCache) {
        let mut next = *pos;
        next.make_move(mv);
        self.apply(parent, &Delta::from_move(pos, mv), &next, cache);
    }

    /// Sets `self` to `parent` with the piece changes in `delta` applied.
    /// `after` is the position after the move; it is only read when
    /// `delta.needs_position()`, to rebuild a half by way of `cache`.
    pub fn apply(&mut self, parent: &Accumulator, delta: &Delta, after: &Position, cache: &mut RefreshCache) {
        let (adds, subs) = (&delta.adds, &delta.subs);
        for perspective in [Color::White, Color::Black] {
            if delta.refresh[perspective.idx()] {
                self.refresh_side_cached(after, perspective, cache);
                continue;
            }
            let input = &parent.vals[perspective.idx()];
            let output = &mut self.vals[perspective.idx()];
            if delta.add_count == 0 {
                *output = *input;
                continue;
            }
            let view = View::new(perspective, delta.kings[perspective.idx()]);
            let weights = |(piece, sq): (Piece, Square)| view.weights(perspective, piece, sq);
            match (delta.add_count, delta.sub_count) {
                (1, 1) => {
                    let (a0, s0) = (weights(adds[0]), weights(subs[0]));
                    for i in 0..HIDDEN {
                        output[i] = input[i].wrapping_add(a0[i]).wrapping_sub(s0[i]);
                    }
                }
                (1, _) => {
                    let (a0, s0, s1) = (weights(adds[0]), weights(subs[0]), weights(subs[1]));
                    for i in 0..HIDDEN {
                        output[i] = input[i].wrapping_add(a0[i]).wrapping_sub(s0[i]).wrapping_sub(s1[i]);
                    }
                }
                _ => {
                    let (a0, a1) = (weights(adds[0]), weights(adds[1]));
                    let (s0, s1) = (weights(subs[0]), weights(subs[1]));
                    for i in 0..HIDDEN {
                        output[i] = input[i]
                            .wrapping_add(a0[i])
                            .wrapping_add(a1[i])
                            .wrapping_sub(s0[i])
                            .wrapping_sub(s1[i]);
                    }
                }
            }
        }
    }

    /// Evaluation of `pos` in centipawns from the side to move's point of view.
    /// The accumulator must belong to `pos`.
    #[inline]
    pub fn evaluate(&self, pos: &Position) -> i32 {
        let stm = pos.stm();
        let bucket = if OUTPUT_BUCKETS > 1 {
            (pos.occupied().count() as usize - 2) / 32usize.div_ceil(OUTPUT_BUCKETS)
        } else {
            0
        };
        output(&self.vals[stm.idx()], &self.vals[(!stm).idx()], bucket).clamp(-MAX_EVAL, MAX_EVAL)
    }
}

/// The network's output for the two accumulators (the side to move's first),
/// times the scale of the output bucket.
#[cfg(not(layered))]
#[inline(always)]
fn output(ours: &[i16; HIDDEN], theirs: &[i16; HIDDEN], bucket: usize) -> i32 {
    let weights = &NET.output_weights[bucket];
    let sum = screlu_dot(ours, &weights[0].0) + screlu_dot(theirs, &weights[1].0);
    // The activation is squared, so the sum carries a factor of QA * QA * QB.
    ((sum / QA as i64 + NET.output_bias[bucket] as i64) * SCALE[bucket] as i64 / (QA * QB) as i64) as i32
}

/// The inputs of a layered network's second layer: the pairwise products of
/// the side to move's accumulator, then the opponent's.
#[cfg(layered)]
#[repr(C, align(64))]
pub(crate) struct Products(pub(crate) [u8; HIDDEN]);

/// The network's output for the two accumulators (the side to move's first),
/// times the scale of the output bucket.
#[cfg(layered)]
#[inline(always)]
fn output(ours: &[i16; HIDDEN], theirs: &[i16; HIDDEN], bucket: usize) -> i32 {
    let layers = &NET.layers[bucket];
    let mut products = Products([0; HIDDEN]);
    let (first, second) = products.0.split_at_mut(HIDDEN / 2);
    pairwise(ours, first.try_into().unwrap());
    pairwise(theirs, second.try_into().unwrap());
    let sums = l1_sums(&products, &layers.l1_weights);
    finish(&sums, layers, SCALE[bucket])
}

/// The floating-point end of a layered network: from the second layer's
/// sums to the output times `scale`. The same additions in the same order
/// as `finish_plain`, eight values at a time, so the result is the same to
/// the last bit.
#[cfg(all(layered, target_feature = "avx2"))]
#[inline(always)]
pub(crate) fn finish(sums: &[i32; L1], layers: &Layers, scale: i32) -> i32 {
    use std::arch::x86_64::*;
    const _: () = assert!(L1.is_multiple_of(8) && L2.is_multiple_of(8));
    // SAFETY: AVX2 is enabled at compile time (checked by the `cfg`), and
    // every load and store stays inside its array because L1 and L2 are
    // multiples of 8.
    unsafe {
        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);
        let mut out1 = [0f32; L1];
        for n in 0..L1 / 8 {
            let sum = _mm256_cvtepi32_ps(_mm256_loadu_si256(sums.as_ptr().add(8 * n).cast()));
            let unit = _mm256_loadu_ps(layers.l1_unit.as_ptr().add(8 * n));
            let x = _mm256_add_ps(_mm256_mul_ps(sum, unit), _mm256_loadu_ps(layers.l1_bias.as_ptr().add(8 * n)));
            let x = _mm256_min_ps(_mm256_max_ps(x, zero), one);
            _mm256_storeu_ps(out1.as_mut_ptr().add(8 * n), _mm256_mul_ps(x, x));
        }
        let mut out2 = [zero; L2 / 8];
        for (n, out) in out2.iter_mut().enumerate() {
            *out = _mm256_loadu_ps(layers.l2_bias.as_ptr().add(8 * n));
        }
        for j in 0..L1 {
            let x = _mm256_set1_ps(out1[j]);
            let weights = layers.l2_weights[j].as_ptr();
            for (n, out) in out2.iter_mut().enumerate() {
                *out = _mm256_add_ps(*out, _mm256_mul_ps(x, _mm256_loadu_ps(weights.add(8 * n))));
            }
        }
        let mut partial = zero;
        for (n, out) in out2.iter().enumerate() {
            let x = _mm256_min_ps(_mm256_max_ps(*out, zero), one);
            let weights = _mm256_loadu_ps(layers.l3_weights.as_ptr().add(8 * n));
            partial = _mm256_add_ps(partial, _mm256_mul_ps(_mm256_mul_ps(x, x), weights));
        }
        let mut p = [0f32; 8];
        _mm256_storeu_ps(p.as_mut_ptr(), partial);
        let sum = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
        ((sum + layers.l3_bias) * scale as f32) as i32
    }
}

#[cfg(all(layered, not(target_feature = "avx2")))]
#[inline(always)]
pub(crate) fn finish(sums: &[i32; L1], layers: &Layers, scale: i32) -> i32 {
    finish_plain(sums, layers, scale)
}

/// `finish` in plain arithmetic: for builds without AVX2, and for the tests
/// to check the vector version against.
#[cfg(all(layered, any(test, not(target_feature = "avx2"))))]
pub(crate) fn finish_plain(sums: &[i32; L1], layers: &Layers, scale: i32) -> i32 {
    let mut out1 = [0f32; L1];
    for j in 0..L1 {
        let x = (sums[j] as f32 * layers.l1_unit[j] + layers.l1_bias[j]).clamp(0.0, 1.0);
        out1[j] = x * x;
    }
    let mut out2 = layers.l2_bias;
    for j in 0..L1 {
        for k in 0..L2 {
            out2[k] += out1[j] * layers.l2_weights[j][k];
        }
    }
    // Floating-point sums depend on the order of the additions: eight
    // partial sums, added up in a fixed order, give every build the same
    // result.
    let mut partial = [0f32; 8];
    for k in 0..L2 {
        let x = out2[k].clamp(0.0, 1.0);
        partial[k % 8] += x * x * layers.l3_weights[k];
    }
    let sum = ((partial[0] + partial[1]) + (partial[2] + partial[3]))
        + ((partial[4] + partial[5]) + (partial[6] + partial[7]));
    ((sum + layers.l3_bias) * scale as f32) as i32
}

/// The layers of each output bucket, for the tests.
#[cfg(all(layered, test))]
pub(crate) fn layers_of(bucket: usize) -> &'static Layers {
    &NET.layers[bucket]
}

/// Clips both halves of an accumulator to 0..QA and multiplies them value by
/// value: `out[i] = clip(acc[i]) * clip(acc[i + HIDDEN / 2]) / 512`, rounded
/// to the nearest whole number, which is at most 127. (Rounding down instead
/// would turn the many small products into nothing, and cost a network
/// about a hundredth of its accuracy.)
#[cfg(all(layered, target_feature = "avx2"))]
#[inline(always)]
pub(crate) fn pairwise(acc: &[i16; HIDDEN], out: &mut [u8; HIDDEN / 2]) {
    use std::arch::x86_64::*;
    const _: () = assert!(HIDDEN.is_multiple_of(64));
    // SAFETY: AVX2 is enabled at compile time (checked by the `cfg`), and all
    // loads and stores stay inside the arrays because HIDDEN is a multiple of 64.
    unsafe {
        let zero = _mm256_setzero_si256();
        let qa = _mm256_set1_epi16(QA as i16);
        let product = |at: usize| {
            let a = _mm256_loadu_si256(acc.as_ptr().add(at).cast());
            let b = _mm256_loadu_si256(acc.as_ptr().add(at + HIDDEN / 2).cast());
            let a = _mm256_min_epi16(_mm256_max_epi16(a, zero), qa);
            // The rounding multiply gives ((a << 6) * b + (1 << 14)) >> 15,
            // which is (a * b + 256) >> 9. A negative b makes it zero or
            // negative, and the packing below turns negative into 0.
            _mm256_mulhrs_epi16(_mm256_slli_epi16(a, 6), _mm256_min_epi16(b, qa))
        };
        for i in (0..HIDDEN / 2).step_by(32) {
            let packed = _mm256_packus_epi16(product(i), product(i + 16));
            // The packing works on each half of the vectors by itself.
            let ordered = _mm256_permute4x64_epi64(packed, 0b11_01_10_00);
            _mm256_storeu_si256(out.as_mut_ptr().add(i).cast(), ordered);
        }
    }
}

/// The same with SSSE3, for builds without AVX2 (`x86-64-v2`).
#[cfg(all(layered, target_arch = "x86_64", not(target_feature = "avx2"), target_feature = "ssse3"))]
#[inline(always)]
pub(crate) fn pairwise(acc: &[i16; HIDDEN], out: &mut [u8; HIDDEN / 2]) {
    use std::arch::x86_64::*;
    const _: () = assert!(HIDDEN.is_multiple_of(64));
    // SAFETY: SSSE3 is enabled at compile time (checked by the `cfg`), and
    // all loads and stores stay inside the arrays because HIDDEN is a
    // multiple of 64.
    unsafe {
        let zero = _mm_setzero_si128();
        let qa = _mm_set1_epi16(QA as i16);
        let product = |at: usize| {
            let a = _mm_loadu_si128(acc.as_ptr().add(at).cast());
            let b = _mm_loadu_si128(acc.as_ptr().add(at + HIDDEN / 2).cast());
            let a = _mm_min_epi16(_mm_max_epi16(a, zero), qa);
            _mm_mulhrs_epi16(_mm_slli_epi16(a, 6), _mm_min_epi16(b, qa))
        };
        for i in (0..HIDDEN / 2).step_by(16) {
            let packed = _mm_packus_epi16(product(i), product(i + 8));
            _mm_storeu_si128(out.as_mut_ptr().add(i).cast(), packed);
        }
    }
}

#[cfg(all(layered, not(any(target_feature = "avx2", all(target_arch = "x86_64", target_feature = "ssse3")))))]
#[inline(always)]
pub(crate) fn pairwise(acc: &[i16; HIDDEN], out: &mut [u8; HIDDEN / 2]) {
    pairwise_plain(acc, out)
}

/// `pairwise` without vector instructions: for other processors, and for the
/// tests to check the vector versions against.
#[cfg(all(layered, any(test, not(any(target_feature = "avx2", all(target_arch = "x86_64", target_feature = "ssse3"))))))]
pub(crate) fn pairwise_plain(acc: &[i16; HIDDEN], out: &mut [u8; HIDDEN / 2]) {
    for i in 0..HIDDEN / 2 {
        let a = (acc[i] as i32).clamp(0, QA);
        let b = (acc[i + HIDDEN / 2] as i32).clamp(0, QA);
        out[i] = ((a * b + 256) >> 9) as u8;
    }
}

/// For every 8-bit number, the positions of its set bits, lowest first.
#[cfg(layered)]
static BIT_POSITIONS: [[u16; 8]; 256] = {
    let mut table = [[0u16; 8]; 256];
    let mut mask = 0;
    while mask < 256 {
        let (mut bit, mut count) = (0, 0);
        while bit < 8 {
            if mask >> bit & 1 != 0 {
                table[mask][count] = bit as u16;
                count += 1;
            }
            bit += 1;
        }
        mask += 1;
    }
    table
};

/// One bit for each of the eight groups of four inputs from group `first`
/// on: set if the group is not all zero.
#[cfg(all(layered, target_feature = "avx2"))]
#[inline(always)]
fn live_mask(inputs: &Products, first: usize) -> usize {
    use std::arch::x86_64::*;
    // SAFETY: AVX2 is enabled at compile time (checked by the `cfg`), and
    // the caller's `first` leaves 32 inputs to load.
    unsafe {
        let block = _mm256_loadu_si256(inputs.0[4 * first..4 * first + 32].as_ptr().cast());
        // As a 32-bit number a group is positive unless it is all zero,
        // since no input exceeds 127.
        _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(block, _mm256_setzero_si256()))) as usize
    }
}

#[cfg(all(layered, target_arch = "x86_64", not(target_feature = "avx2")))]
#[inline(always)]
fn live_mask(inputs: &Products, first: usize) -> usize {
    use std::arch::x86_64::*;
    // SAFETY: SSE2 is part of x86-64, and the caller's `first` leaves 32
    // inputs to load.
    unsafe {
        let at = inputs.0[4 * first..4 * first + 32].as_ptr();
        let zero = _mm_setzero_si128();
        let low = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpgt_epi32(_mm_loadu_si128(at.cast()), zero)));
        let high = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpgt_epi32(_mm_loadu_si128(at.add(16).cast()), zero)));
        (low | high << 4) as usize
    }
}

#[cfg(all(layered, not(target_arch = "x86_64")))]
#[inline(always)]
fn live_mask(inputs: &Products, first: usize) -> usize {
    let mut mask = 0;
    for group in 0..8 {
        let at = 4 * (first + group);
        mask |= ((inputs.0[at..at + 4] != [0; 4]) as usize) << group;
    }
    mask
}

/// The groups of four inputs that are not all zero: their numbers in the
/// first part of the array, and how many there are. Most groups are all
/// zero, and finding the others first, without a branch that depends on the
/// inputs, is what makes the second layer cheap.
#[cfg(layered)]
#[inline(always)]
fn live_groups(inputs: &Products) -> ([u16; HIDDEN / 4 + 8], usize) {
    const _: () = assert!(HIDDEN.is_multiple_of(64) && HIDDEN / 4 <= u16::MAX as usize);
    let mut live = [0u16; HIDDEN / 4 + 8];
    let mut count = 0;
    for first in (0..HIDDEN / 4).step_by(8) {
        let mask = live_mask(inputs, first);
        // All eight positions are written; the ones past the set bits are
        // overwritten by the next block or lie beyond `count`.
        let slots: &mut [u16; 8] = (&mut live[count..count + 8]).try_into().unwrap();
        for (slot, position) in slots.iter_mut().zip(&BIT_POSITIONS[mask]) {
            *slot = first as u16 + position;
        }
        count += mask.count_ones() as usize;
    }
    (live, count)
}

/// The second layer's sums: for each of its outputs, the inputs times that
/// output's weights. Inputs are at most 127 and weights at least -127, which
/// the vector versions rely on. Only the groups of four inputs that are not
/// all zero are looked at.
#[cfg(all(layered, target_feature = "avx2"))]
#[inline(always)]
pub(crate) fn l1_sums(inputs: &Products, weights: &[[i8; 4 * L1]; HIDDEN / 4]) -> [i32; L1] {
    use std::arch::x86_64::*;
    const _: () = assert!(L1.is_multiple_of(8));
    let (live, count) = live_groups(inputs);
    // SAFETY: AVX2 is enabled at compile time (checked by the `cfg`). The
    // four inputs of a group are read through a slice of that length; loads
    // of weights and the final stores stay inside their arrays because L1
    // is a multiple of 8.
    unsafe {
        let ones = _mm256_set1_epi16(1);
        let mut sums = [_mm256_setzero_si256(); L1 / 8];
        for &group in &live[..count] {
            let group = group as usize;
            let four = _mm256_set1_epi32(inputs.0[4 * group..4 * group + 4].as_ptr().cast::<i32>().read_unaligned());
            let w = weights[group].as_ptr();
            for (n, sum) in sums.iter_mut().enumerate() {
                // Input times weight, added up in pairs (at most
                // 2 * 127 * 127, which fits in 16 bits) and then in fours.
                let pairs = _mm256_maddubs_epi16(four, _mm256_loadu_si256(w.add(32 * n).cast()));
                *sum = _mm256_add_epi32(*sum, _mm256_madd_epi16(pairs, ones));
            }
        }
        let mut out = [0i32; L1];
        for (n, sum) in sums.iter().enumerate() {
            _mm256_storeu_si256(out.as_mut_ptr().add(8 * n).cast(), *sum);
        }
        out
    }
}

/// The same with SSSE3, for builds without AVX2 (`x86-64-v2`).
#[cfg(all(layered, target_arch = "x86_64", not(target_feature = "avx2"), target_feature = "ssse3"))]
#[inline(always)]
pub(crate) fn l1_sums(inputs: &Products, weights: &[[i8; 4 * L1]; HIDDEN / 4]) -> [i32; L1] {
    use std::arch::x86_64::*;
    const _: () = assert!(L1.is_multiple_of(8));
    let (live, count) = live_groups(inputs);
    // SAFETY: SSSE3 is enabled at compile time (checked by the `cfg`). The
    // four inputs of a group are read through a slice of that length; loads
    // of weights and the final stores stay inside their arrays because L1
    // is a multiple of 8.
    unsafe {
        let ones = _mm_set1_epi16(1);
        let mut sums = [_mm_setzero_si128(); L1 / 4];
        for &group in &live[..count] {
            let group = group as usize;
            let four = _mm_set1_epi32(inputs.0[4 * group..4 * group + 4].as_ptr().cast::<i32>().read_unaligned());
            let w = weights[group].as_ptr();
            for (n, sum) in sums.iter_mut().enumerate() {
                let pairs = _mm_maddubs_epi16(four, _mm_loadu_si128(w.add(16 * n).cast()));
                *sum = _mm_add_epi32(*sum, _mm_madd_epi16(pairs, ones));
            }
        }
        let mut out = [0i32; L1];
        for (n, sum) in sums.iter().enumerate() {
            _mm_storeu_si128(out.as_mut_ptr().add(4 * n).cast(), *sum);
        }
        out
    }
}

#[cfg(all(layered, not(any(target_feature = "avx2", all(target_arch = "x86_64", target_feature = "ssse3")))))]
#[inline(always)]
pub(crate) fn l1_sums(inputs: &Products, weights: &[[i8; 4 * L1]; HIDDEN / 4]) -> [i32; L1] {
    l1_sums_plain(inputs, weights)
}

/// `l1_sums` without vector instructions: for other processors, and for the
/// tests to check the vector versions against.
#[cfg(all(layered, any(test, not(any(target_feature = "avx2", all(target_arch = "x86_64", target_feature = "ssse3"))))))]
pub(crate) fn l1_sums_plain(inputs: &Products, weights: &[[i8; 4 * L1]; HIDDEN / 4]) -> [i32; L1] {
    let mut sums = [0i32; L1];
    for group in 0..HIDDEN / 4 {
        for j in 0..L1 {
            for t in 0..4 {
                sums[j] += inputs.0[4 * group + t] as i32 * weights[group][4 * j + t] as i32;
            }
        }
    }
    sums
}

/// Widths of a layered network's second layer and of its groups of weights,
/// for the tests.
#[cfg(all(layered, test))]
pub(crate) const L1_WIDTH: usize = L1;

/// Largest `clamp(acc[i], 0, QA)^2 * |weights[i]|`: the trainer clips output
/// weights to 127. The vector versions of `screlu_dot` add such products up
/// in 32-bit lanes, and check that a lane cannot overflow.
#[cfg(all(not(layered), target_arch = "x86_64"))]
const LARGEST_PRODUCT: usize = (QA * QA * 127) as usize;

/// Sum over `i` of `clamp(acc[i], 0, QA)^2 * weights[i]`.
#[cfg(all(not(layered), target_feature = "avx2"))]
#[inline(always)]
pub(crate) fn screlu_dot(acc: &[i16; HIDDEN], weights: &[i16; HIDDEN]) -> i64 {
    use std::arch::x86_64::*;
    const _: () = assert!(HIDDEN.is_multiple_of(16));
    // Each of the 8 lanes adds up HIDDEN / 8 products.
    const _: () = assert!(HIDDEN / 8 * LARGEST_PRODUCT <= i32::MAX as usize);
    // SAFETY: AVX2 is enabled at compile time (checked by the `cfg`), and all
    // loads stay inside the two arrays because HIDDEN is a multiple of 16.
    unsafe {
        let zero = _mm256_setzero_si256();
        let qa = _mm256_set1_epi16(QA as i16);
        let mut sum = _mm256_setzero_si256();
        for i in (0..HIDDEN).step_by(16) {
            let v = _mm256_loadu_si256(acc.as_ptr().add(i).cast());
            let w = _mm256_loadu_si256(weights.as_ptr().add(i).cast());
            let v = _mm256_min_epi16(_mm256_max_epi16(v, zero), qa);
            // v * w fits in 16 bits because |w| <= 127 (the trainer clips
            // output weights), so (v * w) * v can use the widening multiply-add.
            let product = _mm256_madd_epi16(_mm256_mullo_epi16(v, w), v);
            sum = _mm256_add_epi32(sum, product);
        }
        let mut lanes = [0i32; 8];
        _mm256_storeu_si256(lanes.as_mut_ptr().cast(), sum);
        lanes.iter().map(|&x| x as i64).sum()
    }
}

/// The same with SSE2, which every x86-64 processor has, for builds without
/// AVX2 (`x86-64-v2` and older).
#[cfg(all(not(layered), target_arch = "x86_64", not(target_feature = "avx2")))]
#[inline(always)]
pub(crate) fn screlu_dot(acc: &[i16; HIDDEN], weights: &[i16; HIDDEN]) -> i64 {
    use std::arch::x86_64::*;
    const _: () = assert!(HIDDEN.is_multiple_of(8));
    // Each of the 4 lanes adds up HIDDEN / 4 products.
    const _: () = assert!(HIDDEN / 4 * LARGEST_PRODUCT <= i32::MAX as usize);
    // SAFETY: SSE2 is part of x86-64, and all loads stay inside the two
    // arrays because HIDDEN is a multiple of 8.
    unsafe {
        let zero = _mm_setzero_si128();
        let qa = _mm_set1_epi16(QA as i16);
        let mut sum = _mm_setzero_si128();
        for i in (0..HIDDEN).step_by(8) {
            let v = _mm_loadu_si128(acc.as_ptr().add(i).cast());
            let w = _mm_loadu_si128(weights.as_ptr().add(i).cast());
            let v = _mm_min_epi16(_mm_max_epi16(v, zero), qa);
            let product = _mm_madd_epi16(_mm_mullo_epi16(v, w), v);
            sum = _mm_add_epi32(sum, product);
        }
        let mut lanes = [0i32; 4];
        _mm_storeu_si128(lanes.as_mut_ptr().cast(), sum);
        lanes.iter().map(|&x| x as i64).sum()
    }
}

#[cfg(all(not(layered), not(target_arch = "x86_64")))]
#[inline(always)]
pub(crate) fn screlu_dot(acc: &[i16; HIDDEN], weights: &[i16; HIDDEN]) -> i64 {
    screlu_dot_plain(acc, weights)
}

/// `screlu_dot` without vector instructions: for other processors, and for
/// the tests to check the vector versions against.
#[cfg(all(not(layered), any(test, not(target_arch = "x86_64"))))]
pub(crate) fn screlu_dot_plain(acc: &[i16; HIDDEN], weights: &[i16; HIDDEN]) -> i64 {
    let mut sum = 0i64;
    for i in 0..HIDDEN {
        let v = (acc[i] as i32).clamp(0, QA);
        sum += (v * v * weights[i] as i32) as i64;
    }
    sum
}

/// Evaluates a position from scratch (no incremental state needed).
pub fn evaluate(pos: &Position) -> i32 {
    Accumulator::new(pos).evaluate(pos)
}
