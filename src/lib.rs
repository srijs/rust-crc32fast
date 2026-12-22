//! Fast, SIMD-accelerated CRC32 (IEEE) checksum computation.
//!
//! ## Usage
//!
//! ### Simple usage
//!
//! For simple use-cases, you can call the [`hash()`] convenience function to
//! directly compute the CRC32 checksum for a given byte slice:
//!
//! ```rust
//! let checksum = crc32fast::hash(b"foo bar baz");
//! ```
//!
//! ### Advanced usage
//!
//! For use-cases that require more flexibility or performance, for example when
//! processing large amounts of data, you can create and manipulate a [`Hasher`]:
//!
//! ```rust
//! use crc32fast::Hasher;
//!
//! let mut hasher = Hasher::new();
//! hasher.update(b"foo bar baz");
//! let checksum = hasher.finalize();
//! ```
//!
//! ## Performance
//!
//! This crate contains multiple CRC32 implementations:
//!
//! - A fast baseline implementation: slicing-by-16, and from 640 bytes on most targets a
//!   table-free XOR fold
//! - An optimized implementation for modern `x86` using `sse` and `pclmulqdq` instructions
//! - Wider `x86` implementations using `vpclmulqdq` on 256-bit (`avx2`) and 512-bit (`avx512f`)
//!   registers (available when built with Rust 1.89 or newer)
//! - An optimized implementation for `aarch64` using `crc32` instructions, interleaving three
//!   chains on larger inputs, and from 64 bytes on CPUs with `pmull` (the `aes` feature), one that
//!   folds 4 to 16 independent streams with carry-less multiplies
//!
//! Calling the [`Hasher::new`] constructor at runtime will perform a feature detection to select the most
//! optimal implementation for the current CPU feature set.

#![cfg_attr(not(feature = "std"), no_std)]
#![deny(missing_docs)]
#![deny(unsafe_code)]
use core::fmt;
use core::hash;

mod baseline;
mod combine;
mod specialized;
mod table;

/// Computes the CRC32 hash of a byte slice.
///
/// Check out [`Hasher`] for more advanced use-cases.
#[inline]
pub fn hash(buf: &[u8]) -> u32 {
    use specialized::State;

    // What a new `Hasher` does with its first input, without the copies of the `Hasher` that an
    // unoptimized program makes.
    let init = DEFAULT_INIT_STATE;
    match State::new() {
        None => baseline::update_fast_16(init, buf),
        #[allow(clippy::absurd_extreme_comparisons)] // without a kernel that folds
        Some(spec) if FOLDS && buf.len() >= State::MIN_FOLD_BYTES => spec.eager(init, buf),
        Some(spec) => spec.update_short(init, buf),
    }
}

#[derive(Clone)]
/// Represents an in-progress CRC32 computation.
// In this order, the accumulator in `mode` sits 16 bytes in, where `_align` keeps it within one
// cache line: loading and storing one that straddles two costs more than deferring saves.
#[repr(C)]
pub struct Hasher {
    amount: u64,
    /// The CRC of the input so far, unless `mode` is `Folding`.
    state: u32,
    spec: Option<specialized::State>,
    _pad: [u8; 2],
    mode: Mode,
    _align: [specialized::Acc; 0],
}

const DEFAULT_INIT_STATE: u32 = 0;

/// The padding of a `Hasher`. Written in place, it costs a call to `memset` at opt-level 0.
const PAD: [u8; 2] = [0; 2];

/// Whether this build has a kernel that folds. Without one, `mode` stays `Fresh`.
const FOLDS: bool = specialized::State::MIN_FOLD_BYTES != usize::MAX;

/// An accumulator next to a one-byte tag: at its own alignment, `Mode` would take 32 bytes.
#[derive(Clone, Copy)]
#[repr(packed)]
struct Packed {
    acc: specialized::Acc,
}

impl Packed {
    /// The CRC of the input that the accumulator holds.
    #[cfg_attr(not(dev_profile), inline(always))]
    fn crc(self, spec: specialized::State) -> u32 {
        spec.update(specialized::Sum::Acc(self.acc), &[], false)
            .crc()
    }
}

/// How a `Hasher` takes its next long input.
#[derive(Clone, Copy)]
#[repr(u8)]
enum Mode {
    /// No long input yet. It runs straight to a CRC.
    Fresh,
    /// One long input came. The next gets folded, if the CPU can.
    Primed,
    /// The accumulator holds the input so far, and `state` is out of date: a hardware kernel has
    /// folded the input into 128 bits, and nothing has reduced them to a CRC.
    Folding(Packed),
}

/// `Mode::Fresh` and `Mode::Primed`. Written in place, each costs a stalled load at opt-level 0.
/// From a constant, each costs a longer store at the others.
#[cfg(dev_profile)]
const FRESH: Mode = Mode::Fresh;
#[cfg(dev_profile)]
const PRIMED: Mode = Mode::Primed;
#[cfg(not(dev_profile))]
use Mode::{Fresh as FRESH, Primed as PRIMED};

/// Folds `buf` into `acc`.
#[cfg(folding_first)]
#[cfg_attr(not(dev_profile), inline(always))]
fn fold(spec: specialized::State, acc: specialized::Acc, buf: &[u8]) -> specialized::Acc {
    match spec.update(specialized::Sum::Acc(acc), buf, true) {
        specialized::Sum::Acc(acc) => acc,
        // Never happens: an accumulator stays one.
        specialized::Sum::Crc(_) => acc,
    }
}

/// Adds `buf` to `sum`, which becomes an accumulator if the CPU can fold.
#[cfg_attr(not(dev_profile), inline(always))]
fn start(spec: specialized::State, sum: specialized::Sum, buf: &[u8]) -> specialized::Sum {
    spec.update(sum, buf, true)
}

/// Marks the path that calls it as the unlikely one, which the compiler then moves out of the
/// way of the likely one.
#[cold]
#[inline]
fn unlikely() {}

impl Hasher {
    /// Create a new `Hasher`.
    ///
    /// This will perform a CPU feature detection at runtime to select the most
    /// optimal implementation for the current processor architecture.
    #[inline]
    pub fn new() -> Self {
        Self::new_with_initial(DEFAULT_INIT_STATE)
    }

    /// Create a new `Hasher` with an initial CRC32 state.
    ///
    /// This works just like `Hasher::new`, except that it allows for an initial
    /// CRC32 state to be passed in.
    #[inline]
    pub fn new_with_initial(init: u32) -> Self {
        Self::new_with_initial_len(init, 0)
    }

    /// Create a new `Hasher` with an initial CRC32 state.
    ///
    /// As `new_with_initial`, but also accepts a length (in bytes). The
    /// resulting object can then be used with `combine` to compute `crc(a ||
    /// b)` from `crc(a)`, `crc(b)`, and `len(b)`.
    #[inline]
    pub fn new_with_initial_len(init: u32, amount: u64) -> Self {
        Hasher {
            amount,
            state: init,
            spec: specialized::State::new(),
            _pad: PAD,
            mode: FRESH,
            _align: [],
        }
    }

    #[doc(hidden)]
    // Internal-only API. Don't use.
    #[inline]
    pub fn internal_new_baseline(init: u32, amount: u64) -> Self {
        Hasher {
            amount,
            state: init,
            spec: None,
            _pad: PAD,
            mode: FRESH,
            _align: [],
        }
    }

    #[doc(hidden)]
    // Internal-only API. Don't use.
    #[inline]
    pub fn internal_new_specialized(init: u32, amount: u64) -> Option<Self> {
        Some(Hasher {
            amount,
            state: init,
            spec: Some(specialized::State::new()?),
            _pad: PAD,
            mode: FRESH,
            _align: [],
        })
    }

    /// Process the given byte slice and update the hash state.
    // Always inlined: only then does the compiler see which path a new `Hasher` takes, and keep
    // it out of memory.
    #[inline(always)]
    pub fn update(&mut self, buf: &[u8]) {
        use specialized::{State, Sum};

        self.amount += buf.len() as u64;
        let spec = match self.spec {
            None => {
                self.state = baseline::update_fast_16(self.state, buf);
                return;
            }
            Some(spec) => spec,
        };
        let short = !FOLDS || buf.len() < State::MIN_FOLD_BYTES;
        // An accumulator takes input of any length. This test comes first in a dev build, for the
        // least work, and at opt-levels 1 and `s`, where the compiler then keeps the accumulator
        // in a register through a loop of updates. It also comes first where an accumulator passes
        // as two halves: the compiler would otherwise load both at once, which waits for their
        // stores.
        #[cfg(folding_first)]
        {
            if let Mode::Folding(packed) = &mut self.mode {
                #[allow(unreachable_code)] // without a kernel that folds
                {
                    packed.acc = fold(spec, packed.acc, buf);
                }
                return;
            }
            if short {
                self.state = spec.update_short(self.state, buf);
                return;
            }
        }
        // Where an accumulator takes short input too, it takes all input.
        let folds = !short || (State::FOLDS_SHORT && matches!(self.mode, Mode::Folding(_)));
        if !folds {
            if let Mode::Folding(Packed { acc }) = self.mode {
                // Too short for the kernel: reduce, and go on from the CRC.
                unlikely();
                self.mode = PRIMED;
                self.state = spec.update(Sum::Acc(acc), buf, false).crc();
                return;
            }
            self.state = spec.update_short(self.state, buf);
        } else if let Mode::Fresh = self.mode {
            // The first long input runs straight to a CRC: one `update` and `finalize` is the
            // common use.
            self.state = spec.eager(self.state, buf);
            self.mode = PRIMED;
        } else {
            // Long input after the first is folded into an accumulator, which nothing reduces
            // to a CRC until something asks for the CRC: more input only needs the accumulator.
            let sum = match self.mode {
                Mode::Folding(Packed { acc }) => Sum::Acc(acc),
                _ => Sum::Crc(self.state),
            };
            match start(spec, sum, buf) {
                Sum::Acc(acc) => self.mode = Mode::Folding(Packed { acc }),
                // The CPU can't fold.
                Sum::Crc(state) => self.state = state,
            }
        }
    }

    /// The CRC of the input so far.
    #[inline(always)]
    fn current(&self) -> u32 {
        match (self.spec, &self.mode) {
            (Some(spec), Mode::Folding(packed)) => packed.crc(spec),
            _ => self.state,
        }
    }

    /// Returns the total number of bytes represented by this hash state.
    ///
    /// This includes the length passed to [`Hasher::new_with_initial_len`] and
    /// the lengths of any hash states added with [`Hasher::combine`].
    /// [`Hasher::reset`] sets the length back to zero.
    ///
    /// A state created with [`Hasher::new_with_initial`] starts with a length
    /// of zero because the length of the initial state is not known.
    ///
    /// ```
    /// use crc32fast::Hasher;
    ///
    /// let mut hasher = Hasher::new();
    /// hasher.update(b"hello");
    /// hasher.update(b" world");
    /// assert_eq!(hasher.total_len(), 11);
    /// ```
    #[inline]
    pub fn total_len(&self) -> u64 {
        self.amount
    }

    /// Finalize the hash state and return the computed CRC32 value.
    #[inline]
    pub fn finalize(self) -> u32 {
        self.current()
    }

    /// Reset the hash state.
    #[inline]
    pub fn reset(&mut self) {
        self.state = 0;
        self.amount = 0;
        self.mode = FRESH;
    }

    /// Combine the hash state with the hash state for the subsequent block of bytes.
    pub fn combine(&mut self, other: &Self) {
        self.amount += other.amount;
        self.state = combine::combine(self.current(), other.current(), other.amount);
        if let Mode::Folding(_) = self.mode {
            self.mode = PRIMED;
        }
    }
}

impl fmt::Debug for Hasher {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.debug_struct("crc32fast::Hasher").finish()
    }
}

impl Default for Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl hash::Hasher for Hasher {
    fn write(&mut self, bytes: &[u8]) {
        self.update(bytes)
    }

    fn finish(&self) -> u64 {
        u64::from(self.clone().finalize())
    }
}

#[cfg(test)]
mod test {
    use super::Hasher;

    #[test]
    fn total_len_tracks_resumed_and_combined_blocks() {
        let prefix = b"hello";
        let suffix = b" world";
        let mut hasher = Hasher::new_with_initial_len(super::hash(prefix), prefix.len() as u64);
        assert_eq!(hasher.total_len(), 5);
        hasher.update(b" ");
        assert_eq!(hasher.total_len(), 6);

        let mut remaining = Hasher::new();
        remaining.update(&suffix[1..]);
        hasher.combine(&remaining);
        assert_eq!(hasher.total_len(), 11);
        assert_eq!(hasher.clone().finalize(), super::hash(b"hello world"));
        assert_eq!(remaining.total_len(), 5);

        hasher.reset();
        assert_eq!(hasher.total_len(), 0);
        hasher.update(b"again");
        assert_eq!(hasher.total_len(), 5);
        assert_eq!(hasher.finalize(), super::hash(b"again"));
    }

    #[test]
    fn total_len_for_empty_and_unknown_initial_length() {
        let mut hasher = Hasher::new();
        assert_eq!(hasher.total_len(), 0);
        hasher.update(b"");
        hasher.combine(&Hasher::new());
        assert_eq!(hasher.total_len(), 0);
        assert_eq!(
            Hasher::new_with_initial(super::hash(b"prefix")).total_len(),
            0
        );
        assert_eq!(
            Hasher::new_with_initial_len(0, u64::MAX).total_len(),
            u64::MAX
        );
    }

    /// Every way of feeding the input gives the CRC that one call gives.
    #[test]
    fn check_updates_in_pieces_against_one_call() {
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let data: Vec<u8> = (0..20_000).map(|_| next() as u8).collect();
        let hashers: [fn() -> Option<Hasher>; 2] = [
            || Hasher::internal_new_specialized(0x1234_5678, 0),
            || Some(Hasher::internal_new_baseline(0x1234_5678, 0)),
        ];
        for new in hashers {
            let one_call = |bytes: &[u8]| crate::baseline::update_slow(0x1234_5678, bytes);
            // Fixed piece sizes.
            for size in (1..200).chain([255, 256, 257, 1000, 2047, 2048, 2049, 4096, 5000]) {
                let total = (size * 9).min(data.len());
                let mut hasher = match new() {
                    Some(hasher) => hasher,
                    None => continue,
                };
                let mut done = 0;
                for piece in data[..total].chunks(size) {
                    hasher.update(piece);
                    done += piece.len();
                    assert_eq!(
                        hasher.clone().finalize(),
                        one_call(&data[..done]),
                        "size {}",
                        size
                    );
                }
            }
            // Random piece sizes, with a reset and a combine along the way.
            for round in 0..300 {
                let mut hasher = match new() {
                    Some(hasher) => hasher,
                    None => continue,
                };
                let limit = [3, 20, 70, 300, 5000][round % 5];
                let mut done = 0;
                while done < 6000 {
                    let n = (next() % limit) as usize;
                    hasher.update(&data[done..done + n]);
                    done += n;
                    if next() % 16 == 0 {
                        assert_eq!(hasher.clone().finalize(), one_call(&data[..done]));
                    }
                }
                assert_eq!(hasher.total_len(), done as u64);
                let mut other = Hasher::new();
                other.update(&data[done..done + 100]);
                other.update(&data[done + 100..done + 333]);
                hasher.combine(&other);
                hasher.update(&data[done + 333..done + 400]);
                assert_eq!(hasher.clone().finalize(), one_call(&data[..done + 400]));
                hasher.reset();
                hasher.update(&data[..5]);
                hasher.update(&data[5..90]);
                assert_eq!(
                    hasher.finalize(),
                    crate::baseline::update_slow(0, &data[..90])
                );
            }
        }
    }

    quickcheck::quickcheck! {
        fn combine(bytes_1: Vec<u8>, bytes_2: Vec<u8>) -> bool {
            let mut hash_a = Hasher::new();
            hash_a.update(&bytes_1);
            hash_a.update(&bytes_2);
            let mut hash_b = Hasher::new();
            hash_b.update(&bytes_2);
            let mut hash_c = Hasher::new();
            hash_c.update(&bytes_1);
            hash_c.combine(&hash_b);

            hash_a.finalize() == hash_c.finalize()
        }

        fn combine_from_len(bytes_1: Vec<u8>, bytes_2: Vec<u8>) -> bool {
            let mut hash_a = Hasher::new();
            hash_a.update(&bytes_1);

            let mut hash_b = Hasher::new();
            hash_b.update(&bytes_2);

            let mut hash_ab = Hasher::new();
            hash_ab.update(&bytes_1);
            hash_ab.update(&bytes_2);
            let ab = hash_ab.finalize();

            hash_a.combine(&hash_b);
            hash_a.finalize() == ab
        }
    }
}
