//! Transposition table shared by all search threads.
//!
//! Entries are 10 bytes, three to a 32-byte cluster. Everything is stored in
//! atomics and accessed with relaxed ordering: on x86 that compiles to plain
//! loads and stores, and it keeps concurrent access free of data races. A
//! reader can still see an entry that another thread overwrote for a different
//! position (the 16-bit key check is not perfect), so the search treats every
//! entry as a hint: moves from the table are validated before use.

use crate::types::Move;
use std::alloc::{Layout, alloc, alloc_zeroed, dealloc, handle_alloc_error};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicI16, AtomicU8, AtomicU64, Ordering::Relaxed};

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Bound {
    None = 0,
    /// The true score is at most the stored score (search failed low).
    Upper = 1,
    /// The true score is at least the stored score (search failed high).
    Lower = 2,
    Exact = 3,
}

/// Stored instead of a static evaluation when there is none (e.g. in check).
pub const NO_EVAL: i32 = i16::MIN as i32;

/// Search depths are stored with this offset so that 0 can mean "empty slot".
const DEPTH_OFFSET: i32 = 2;
const AGE_BITS: u32 = 5;
const AGE_MASK: u8 = (1 << AGE_BITS) - 1;
const ENTRIES_PER_CLUSTER: usize = 3;

#[derive(Copy, Clone)]
pub struct TtEntry {
    pub mv: Move,
    pub score: i32,
    pub eval: i32,
    pub depth: i32,
    pub bound: Bound,
}

/// Packed entry word: key (16) | move (16) | score (16) | depth (8) | flags (8),
/// where flags = bound (2) | was-on-principal-variation (1, stored but not
/// used by the search yet) | age (5).
#[repr(C, align(32))]
struct Cluster {
    data: [AtomicU64; ENTRIES_PER_CLUSTER],
    evals: [AtomicI16; ENTRIES_PER_CLUSTER],
    _pad: [u8; 2],
}

const _: () = assert!(std::mem::size_of::<Cluster>() == 32);

#[inline(always)]
fn depth8(data: u64) -> u8 {
    (data >> 48) as u8
}

#[inline(always)]
fn flags(data: u64) -> u8 {
    (data >> 56) as u8
}

pub struct TranspositionTable {
    clusters: Clusters,
    age: AtomicU8,
}

impl TranspositionTable {
    pub fn new(megabytes: usize) -> TranspositionTable {
        TranspositionTable { clusters: Clusters::new(megabytes), age: AtomicU8::new(0) }
    }

    pub fn resize(&mut self, megabytes: usize) {
        // Free the old table first so both never exist at the same time.
        self.clusters = Clusters::none();
        self.clusters = Clusters::new(megabytes);
        self.age.store(0, Relaxed);
    }

    pub fn clear(&mut self) {
        for cluster in self.clusters.iter_mut() {
            for i in 0..ENTRIES_PER_CLUSTER {
                *cluster.data[i].get_mut() = 0;
                *cluster.evals[i].get_mut() = 0;
            }
        }
        self.age.store(0, Relaxed);
    }

    /// Marks the start of a new search; older entries become preferred replacement victims.
    pub fn new_search(&self) {
        self.age.store((self.age.load(Relaxed) + 1) & AGE_MASK, Relaxed);
    }

    #[inline(always)]
    fn cluster(&self, hash: u64) -> &Cluster {
        // Maps the hash uniformly onto the table without a modulo.
        let index = ((hash as u128 * self.clusters.len() as u128) >> 64) as usize;
        // SAFETY: the product of a 64-bit hash and `len`, shifted right by 64, is below `len`.
        unsafe { self.clusters.get_unchecked(index) }
    }

    /// Hints the CPU to load the cluster for `hash` into cache.
    #[inline(always)]
    pub fn prefetch(&self, hash: u64) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: prefetching is a hint and never faults, whatever the address.
        unsafe {
            use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
            _mm_prefetch::<_MM_HINT_T0>(self.cluster(hash) as *const Cluster as *const i8);
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = hash;
    }

    pub fn probe(&self, hash: u64) -> Option<TtEntry> {
        let cluster = self.cluster(hash);
        let key = hash as u16;
        for i in 0..ENTRIES_PER_CLUSTER {
            let data = cluster.data[i].load(Relaxed);
            if data as u16 == key && depth8(data) != 0 {
                let entry_flags = flags(data);
                // Refresh the age so entries that are still useful are kept.
                let age = self.age.load(Relaxed);
                if entry_flags >> 3 != age {
                    let refreshed = (entry_flags & 7) | (age << 3);
                    cluster.data[i].store((data & !(0xFF << 56)) | (refreshed as u64) << 56, Relaxed);
                }
                return Some(TtEntry {
                    mv: Move((data >> 16) as u16),
                    score: (data >> 32) as u16 as i16 as i32,
                    eval: cluster.evals[i].load(Relaxed) as i32,
                    depth: depth8(data) as i32 - DEPTH_OFFSET,
                    bound: match entry_flags & 3 {
                        1 => Bound::Upper,
                        2 => Bound::Lower,
                        3 => Bound::Exact,
                        _ => Bound::None,
                    },
                });
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    pub fn store(&self, hash: u64, mv: Move, score: i32, eval: i32, depth: i32, bound: Bound, pv: bool) {
        let cluster = self.cluster(hash);
        let key = hash as u16;
        let age = self.age.load(Relaxed);

        // Use the slot already holding this position, else an empty one, else
        // the least valuable one (shallow and old entries go first).
        let worth = |data: u64| {
            let relative_age = (age.wrapping_sub(flags(data) >> 3)) & AGE_MASK;
            depth8(data) as i32 - 8 * relative_age as i32
        };
        let mut slot = 0;
        let mut old = cluster.data[0].load(Relaxed);
        for (i, entry) in cluster.data.iter().enumerate() {
            let data = entry.load(Relaxed);
            if depth8(data) == 0 || data as u16 == key {
                slot = i;
                old = data;
                break;
            }
            if worth(data) < worth(old) {
                slot = i;
                old = data;
            }
        }

        let same_position = depth8(old) != 0 && old as u16 == key;
        // Keep the old best move if this search did not find one.
        let mv = if mv.is_none() && same_position { Move((old >> 16) as u16) } else { mv };
        let new_depth8 = (depth + DEPTH_OFFSET).clamp(1, 255);

        // Do not let a shallow non-exact result overwrite a much deeper one for the same position.
        let overwrite = bound == Bound::Exact
            || !same_position
            || new_depth8 + 2 * pv as i32 > depth8(old) as i32 - 4
            || flags(old) >> 3 != age;
        if overwrite {
            let new_flags = bound as u8 | (pv as u8) << 2 | age << 3;
            let data = key as u64
                | (mv.0 as u64) << 16
                | (score as i16 as u16 as u64) << 32
                | (new_depth8 as u64) << 48
                | (new_flags as u64) << 56;
            cluster.data[slot].store(data, Relaxed);
            cluster.evals[slot].store(eval as i16, Relaxed);
        } else if (old >> 16) as u16 != mv.0 {
            cluster.data[slot].store((old & !(0xFFFF << 16)) | (mv.0 as u64) << 16, Relaxed);
        }
    }

    /// Where the table's memory starts and how many clusters it holds, for the tests.
    #[cfg(test)]
    pub(crate) fn memory(&self) -> (usize, usize) {
        (self.clusters.ptr.as_ptr() as usize, self.clusters.count)
    }

    /// Approximate fill level in permille, for the UCI `hashfull` info field.
    pub fn hashfull(&self) -> usize {
        let age = self.age.load(Relaxed);
        let sample = self.clusters.len().min(1000);
        let mut used = 0;
        for cluster in &self.clusters[..sample] {
            for slot in &cluster.data {
                let data = slot.load(Relaxed);
                if depth8(data) != 0 && flags(data) >> 3 == age {
                    used += 1;
                }
            }
        }
        used * 1000 / (sample * ENTRIES_PER_CLUSTER).max(1)
    }
}

/// Size of a huge page, and where one may start.
const HUGE_PAGE: usize = 2 << 20;

/// Whether the system gives out huge pages for the asking (`madvise`).
const HUGE_PAGES: bool = cfg!(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")));

/// The table's memory.
///
/// A probe goes to a random place in the table. With pages of 4 KB a table
/// of any size has far more pages than the processor remembers the addresses
/// of, and nearly every probe first waits for its address to be looked up.
/// Where huge pages are to be had, the table starts on the boundary of one
/// and the system is asked to use them for it: with a table of 256 MB a
/// search is 7% faster for it, with 64 MB 2%, with 16 MB 1%.
struct Clusters {
    ptr: NonNull<Cluster>,
    count: usize,
    /// What the memory was asked for with, and is given back with.
    layout: Layout,
}

// SAFETY: `Clusters` owns its memory the way a `Box<[Cluster]>` would, and a
// `Cluster` is atomics and padding.
unsafe impl Send for Clusters {}
unsafe impl Sync for Clusters {}

impl Clusters {
    /// A table of `megabytes`, all zero.
    fn new(megabytes: usize) -> Clusters {
        let count = (megabytes.max(1) * 1024 * 1024 / std::mem::size_of::<Cluster>()).max(1);
        let plain = Layout::array::<Cluster>(count).expect("transposition table size overflows");
        let bytes = plain.size();
        let huge = HUGE_PAGES && bytes >= HUGE_PAGE;
        let layout = if huge { plain.align_to(HUGE_PAGE).expect("transposition table size overflows") } else { plain };
        // SAFETY: the layout has non-zero size. Zeroed memory is a valid
        // `Cluster`. On the huge-page path the memory is `bytes` long, ours,
        // and starts on a page boundary, which is all the advice needs; it is
        // zeroed after the advice because the system hands out a page when it
        // is first written to, and that is when the advice counts.
        let ptr = unsafe {
            if huge {
                let ptr = alloc(layout);
                if !ptr.is_null() {
                    advise_huge_pages(ptr, bytes);
                    ptr.write_bytes(0, bytes);
                }
                ptr
            } else {
                alloc_zeroed(layout)
            }
        };
        let Some(ptr) = NonNull::new(ptr.cast::<Cluster>()) else { handle_alloc_error(layout) };
        Clusters { ptr, count, layout }
    }

    /// No table: holds no memory.
    fn none() -> Clusters {
        Clusters { ptr: NonNull::dangling(), count: 0, layout: Layout::new::<Cluster>() }
    }
}

impl Drop for Clusters {
    fn drop(&mut self) {
        if self.count > 0 {
            // SAFETY: the memory came from the global allocator with this layout.
            unsafe { dealloc(self.ptr.as_ptr().cast(), self.layout) };
        }
    }
}

impl std::ops::Deref for Clusters {
    type Target = [Cluster];

    #[inline(always)]
    fn deref(&self) -> &[Cluster] {
        // SAFETY: `ptr` is aligned and points at `count` clusters that were
        // set to zero when the table was made (none if `count` is 0).
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.count) }
    }
}

impl std::ops::DerefMut for Clusters {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [Cluster] {
        // SAFETY: as in `deref`, and the borrow of `self` is exclusive.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.count) }
    }
}

/// Asks the system to back `len` bytes from `addr`, the start of a page,
/// with huge pages. It is a hint: nothing depends on its being followed.
///
/// # Safety
/// The range must belong to the caller.
#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
unsafe fn advise_huge_pages(addr: *mut u8, len: usize) {
    unsafe extern "C" {
        fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: std::ffi::c_int) -> std::ffi::c_int;
    }
    /// `MADV_HUGEPAGE` of Linux on these processors.
    const MADV_HUGEPAGE: std::ffi::c_int = 14;
    // SAFETY: the caller owns the range, and the call changes nothing in it.
    unsafe {
        madvise(addr.cast(), len, MADV_HUGEPAGE);
    }
}

#[cfg(not(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64"))))]
unsafe fn advise_huge_pages(_addr: *mut u8, _len: usize) {}
