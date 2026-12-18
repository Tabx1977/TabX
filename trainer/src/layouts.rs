//! King bucket layouts: which set of first-layer weights a side uses,
//! chosen by where its own king stands.
//!
//! A layout gives the bucket of each king square on files a-d, rank 1
//! first, from the side's own point of view; files e-h use the mirrored
//! square (the board is mirrored so that the king is on files a-d). The
//! tables must match `build.rs` in the engine and `scripts/valloss.py`.

use bullet_lib::game::inputs::get_num_buckets;

/// The names `--layout` accepts, for messages.
pub const NAMES: &str = "single|four|eight|sixteen";

/// `single`: mirroring only, one set of input weights.
pub const LAYOUT_SINGLE: [usize; 32] = [0; 32];

/// `four`: separate weights for a king in the corner, on the rest of the back
/// rank, on the second rank, and anywhere further up the board.
#[rustfmt::skip]
pub const LAYOUT_FOUR: [usize; 32] = [
    0, 0, 1, 1,
    2, 2, 2, 2,
    3, 3, 3, 3,
    3, 3, 3, 3,
    3, 3, 3, 3,
    3, 3, 3, 3,
    3, 3, 3, 3,
    3, 3, 3, 3,
];

/// `eight`: each square of the back rank by itself, the second rank in two
/// halves, the third rank, and anywhere further up the board.
#[rustfmt::skip]
pub const LAYOUT_EIGHT: [usize; 32] = [
    0, 1, 2, 3,
    4, 4, 5, 5,
    6, 6, 6, 6,
    7, 7, 7, 7,
    7, 7, 7, 7,
    7, 7, 7, 7,
    7, 7, 7, 7,
    7, 7, 7, 7,
];

/// `sixteen`: each square of the first two ranks by itself,
/// the third rank in two halves and the fourth in two halves, ranks 5 and 6
/// together in two halves, and ranks 7 and 8 together in two halves.
#[rustfmt::skip]
pub const LAYOUT_SIXTEEN: [usize; 32] = [
     0,  1,  2,  3,
     4,  5,  6,  7,
     8,  8,  9,  9,
    10, 10, 11, 11,
    12, 12, 13, 13,
    12, 12, 13, 13,
    14, 14, 15, 15,
    14, 14, 15, 15,
];

/// The layout called `name`, or `None` if there is none of that name.
pub fn by_name(name: &str) -> Option<[usize; 32]> {
    match name {
        "single" => Some(LAYOUT_SINGLE),
        "four" => Some(LAYOUT_FOUR),
        "eight" => Some(LAYOUT_EIGHT),
        "sixteen" => Some(LAYOUT_SIXTEEN),
        _ => None,
    }
}

/// The layout called `name`; panics with the names there are if there is none.
pub fn parse(name: &str) -> [usize; 32] {
    by_name(name).unwrap_or_else(|| panic!("unknown layout {name}: the layouts are {NAMES}"))
}

/// Number of king buckets, that is of sets of input weights, in `layout`.
pub fn buckets(layout: &[usize; 32]) -> usize {
    get_num_buckets(layout)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every bucket of a layout is used, so that the number of buckets is
    /// also the number of sets of weights that are trained.
    #[test]
    fn layouts_use_every_bucket() {
        for name in NAMES.split('|') {
            let layout = parse(name);
            let n = buckets(&layout);
            for bucket in 0..n {
                assert!(layout.contains(&bucket), "{name}: bucket {bucket} is not used");
            }
        }
        assert_eq!(buckets(&LAYOUT_SINGLE), 1);
        assert_eq!(buckets(&LAYOUT_FOUR), 4);
        assert_eq!(buckets(&LAYOUT_EIGHT), 8);
        assert_eq!(buckets(&LAYOUT_SIXTEEN), 16);
    }
}
