//! Folds input into the accumulator of a `Hasher` that takes its input in pieces.
//!
//! Such a `Hasher` doesn't reduce its input to a CRC after each piece: the next piece would wait
//! for the folds that halve the streams and for two `crc32x`. Its accumulator holds the input so
//! far as 128 unreduced bits instead. `fold_into` folds the accumulator and each new vector
//! straight to the end of the new input, each with the keys for its own distance, so no fold
//! waits for another: the next piece waits for one multiply and two XORs. Up to `TAIL` bytes, the
//! work is the same for each length, so the CPU has no branch to guess wrong when lengths vary.
//!
//! Every function here is safe. From Rust 1.87, an intrinsic is safe to call in a function that
//! enables its target features, and `build.rs` compiles this module only from there. Calling one
//! of these functions from outside is still unsafe, as the CPU might lack its features:
//! `State::update` does that.
//!
//! Little-endian only: a vector is the bytes it was loaded from, in order.
#![forbid(unsafe_code)]
// `build.rs` gates this module to rustc >= 1.87, past the `crc32` intrinsics of 1.80.
#![allow(clippy::incompatible_msrv)]

use super::arch;
use super::{FOLD_1024, FOLD_128, FOLD_2048, FOLD_256, FOLD_512};
use crate::combine::{fold_keys, next_fold_keys};
use crate::specialized::Aligned;

/// The most whole vectors that go straight to the end of an input, each with its own keys. More
/// take the streams of `fold_long`.
const MAX_SHORT: usize = 16;

/// The most bytes that `fold_tail` takes: four vectors.
const TAIL: usize = 64;

/// The entries of `KEYS` for one remainder of a byte count by 16.
const ROW: usize = MAX_SHORT + 4;

/// The keys that fold a vector forward by each count of bytes, from 1 to 15 more than `MAX_SHORT`
/// vectors, where `keys_at` finds them. A row holds the counts with one remainder by 16, from the
/// most bytes down, then zeros: the keys for `n` bytes are followed by those for 16 bytes fewer,
/// then 32 and so on, which are zero from no bytes down. An entry is both keys as one value, the
/// low key in the low half. The last `MAX_SHORT` entries only pad: with them, the compiler can
/// tell that every index is inside.
static KEYS: [u128; 16 * ROW + MAX_SHORT] = {
    let mut keys = [0; 16 * ROW + MAX_SHORT];
    let mut k = fold_keys(8);
    let mut n = 1;
    while n < 16 * (MAX_SHORT + 1) {
        keys[ROW * (n % 16) + MAX_SHORT - n / 16] = k[0] as u128 | (k[1] as u128) << 64;
        k = next_fold_keys(k);
        n += 1;
    }
    keys
};

/// `KEEP[n..][..16]` is the mask that keeps the top `n` bytes of a vector, 0 to 16.
static KEEP: Aligned<[u8; 32]> = Aligned({
    let mut mask = [0xFF; 32];
    let mut i = 0;
    while i < 16 {
        mask[i] = 0;
        i += 1;
    }
    mask
});

/// `GATHER[n]` is the `TBL` index that moves the `n` bytes that `fold_tiny` loads to the top of a
/// vector, in their order, and zeroes the rest, as indexes outside the vector give zero.
static GATHER: Aligned<[[u8; 16]; 16]> = Aligned({
    let mut index = [[0xFF; 16]; 16];
    let mut n = 0;
    while n < 16 {
        let mut i = 0;
        while i < n {
            // `fold_tiny` loads 8 bytes to 0, then 4 to 8, 2 to 12 and 1 to 14: each count that
            // `n` has in binary.
            index[n][16 - n + i] = if i < n & 8 {
                i
            } else if i < n & 12 {
                8 + i - (n & 8)
            } else if i < n & 14 {
                12 + i - (n & 12)
            } else {
                14
            } as u8;
            i += 1;
        }
        n += 1;
    }
    index
});

/// The first 16 bytes of `bytes` as a vector: one load.
#[inline]
#[target_feature(enable = "aes")]
fn load(bytes: &[u8]) -> arch::uint64x2_t {
    let bytes: [u8; 16] = bytes[..16].try_into().unwrap();
    arch::vreinterpretq_u64_p128(u128::from_le_bytes(bytes))
}

/// Loads the next 16 bytes of `data` and advances `data` past them.
#[inline]
#[target_feature(enable = "aes")]
fn get(data: &mut &[u8]) -> arch::uint64x2_t {
    let v = load(data);
    *data = &data[16..];
    v
}

/// The two fold constants as a vector, low lane first.
#[inline]
#[target_feature(enable = "aes")]
fn keys(k: [u64; 2]) -> arch::uint64x2_t {
    arch::vreinterpretq_u64_p128(u128::from(k[0]) | u128::from(k[1]) << 64)
}

/// Where `KEYS` holds the keys that fold a vector to the end of `n` more bytes, up to `MAX_SHORT`
/// vectors and 15 bytes. The entries after it are for a vector 16 bytes further on, then 32 and
/// so on, and zero for one at the end or past it.
#[inline]
fn keys_at(n: usize) -> usize {
    debug_assert!(n < 16 * (MAX_SHORT + 1));
    ROW * (n % 16) + MAX_SHORT - n / 16
}

/// The keys at `at` in `KEYS` as a vector.
#[inline]
#[target_feature(enable = "aes")]
fn keys_from(at: usize) -> arch::uint64x2_t {
    arch::vreinterpretq_u64_p128(KEYS[at])
}

/// Folds `a` forward by the distance `k` is for and adds it to `b`: `a.lo * k.lo + a.hi * k.hi +
/// b`, carry-less.
#[inline]
#[target_feature(enable = "aes")]
fn fold(a: arch::uint64x2_t, b: arch::uint64x2_t, k: arch::uint64x2_t) -> arch::uint64x2_t {
    let lo = arch::vmull_p64(arch::vgetq_lane_u64::<0>(a), arch::vgetq_lane_u64::<0>(k));
    let hi = arch::vmull_high_p64(
        arch::vreinterpretq_p64_u64(a),
        arch::vreinterpretq_p64_u64(k),
    );
    arch::veorq_u64(
        b,
        arch::veorq_u64(
            arch::vreinterpretq_u64_p128(lo),
            arch::vreinterpretq_u64_p128(hi),
        ),
    )
}

/// The `N` bytes of `data` from `at`, or zeros where `data` ends before them. Choosing where to
/// load from takes no branch.
#[inline]
fn chunk<const N: usize>(data: &[u8], at: usize) -> [u8; N] {
    // `KEEP` starts with zeros.
    let bytes = data.get(at..at + N).unwrap_or(&KEEP.0[..N]);
    bytes.try_into().unwrap()
}

/// `fold_into` for fewer than 16 bytes of `data`, which no vector load can take. The work is the
/// same for each length, as it is in `fold_tail`.
#[inline]
#[target_feature(enable = "aes")]
fn fold_tiny(x: arch::uint64x2_t, data: &[u8]) -> arch::uint64x2_t {
    let n = data.len();
    debug_assert!(n < 16);
    if n == 0 {
        return x;
    }
    // A load for each count that `n` has in binary.
    let low = u64::from_le_bytes(chunk(data, 0));
    let high = u64::from(u32::from_le_bytes(chunk(data, n & 8)))
        | u64::from(u16::from_le_bytes(chunk(data, n & 12))) << 32
        | u64::from(u8::from_le_bytes(chunk(data, n & 14))) << 48;
    let loaded = arch::vreinterpretq_u64_p128(u128::from(low) | u128::from(high) << 64);
    let bytes = arch::vqtbl1q_u8(
        arch::vreinterpretq_u8_u64(loaded),
        arch::vreinterpretq_u8_u64(load(&GATHER.0[n])),
    );
    fold(x, arch::vreinterpretq_u64_u8(bytes), keys_from(keys_at(n)))
}

/// Folds the last `n` bytes of `data`, 1 to `TAIL`, into the accumulator `x`, whose keys are at
/// `at` in `KEYS`. Those for the first vector of the `n` bytes are at `after`. `data` has 16
/// bytes or more, of which the bytes before those are only loaded. `sum` is what the bytes
/// before them fold to.
///
/// The work is the same for each `n`. Three vectors start 0, 16 and 32 bytes into the `n` bytes,
/// and each that would pass the end of `data` moves back to end there, where its keys are zero.
/// A last one ends `data`, with only the bytes that no other vector folds. Each folds straight
/// to the end with the keys for its distance in bytes.
#[inline]
#[target_feature(enable = "aes")]
fn fold_tail(
    x: arch::uint64x2_t,
    mut sum: arch::uint64x2_t,
    data: &[u8],
    n: usize,
    at: usize,
    after: usize,
) -> arch::uint64x2_t {
    debug_assert!((1..=TAIL).contains(&n) && n <= data.len() && data.len() >= 16);
    let (from, last) = (data.len() - n, data.len() - 16);
    let keep = load(&KEEP.0[(n - 1) % 16 + 1..]);
    sum = arch::veorq_u64(sum, arch::vandq_u64(load(&data[last..]), keep));
    for i in 0..3 {
        let vector = load(&data[(from + 16 * i).min(last)..]);
        sum = fold(vector, sum, keys_from(after + i));
    }
    // Last, so that the next call waits for one multiply.
    fold(x, sum, keys_from(at))
}

/// Returns the sum of the whole blocks of `TAIL` bytes in `data`, up to four, with each vector
/// folded forward by its keys in `k`, which holds four for each block.
///
/// Straight-line code for each block: a loop would end in one more branch for the CPU to guess,
/// which an Apple M4 gets wrong often enough to double the time for two blocks.
#[inline]
#[target_feature(enable = "aes")]
#[allow(unused_assignments)] // of the last block
fn fold_blocks(mut data: &[u8], mut k: &[u128]) -> arch::uint64x2_t {
    let mut sum = arch::vdupq_n_u64(0);
    'done: {
        each!(_block in 0..4 {
            let (Some((block, rest)), Some((four, more))) =
                (data.split_first_chunk::<TAIL>(), k.split_first_chunk::<4>())
            else {
                break 'done;
            };
            each!(i in 0..4 {
                let vector = load(&block[16 * i..]);
                sum = fold(vector, sum, arch::vreinterpretq_u64_p128(four[i]));
            });
            (data, k) = (rest, more);
        });
    }
    sum
}

/// Returns the accumulator `x` with `data` added: the input it holds, without reducing it to a
/// CRC.
///
/// The C calling convention passes and returns a vector in a register. Rust's own passes it in
/// memory here, which the next call would wait for.
#[target_feature(enable = "crc", enable = "aes")]
#[allow(improper_ctypes_definitions)] // only Rust calls this
pub(super) extern "C-unwind" fn fold_into(x: arch::uint64x2_t, data: &[u8]) -> arch::uint64x2_t {
    let n = data.len();
    if n <= 16 {
        if n == 16 {
            // One whole vector, which input often comes in: no key to look up.
            fold(x, load(data), keys(FOLD_128))
        } else {
            fold_tiny(x, data)
        }
    } else if n <= TAIL {
        let at = keys_at(n);
        fold_tail(x, arch::vdupq_n_u64(0), data, n, at, at + 1)
    } else if n < 16 * (MAX_SHORT + 1) {
        fold_many(x, data)
    } else {
        fold_far(x, data)
    }
}

/// `fold_into` after the CRC `crc` of the input so far, where no accumulator exists yet: `first`,
/// the 16 bytes before `data`, makes one that holds that input too. As `fold_streams` starts: the
/// inverse of the CRC goes onto the first four bytes.
#[target_feature(enable = "crc", enable = "aes")]
#[allow(improper_ctypes_definitions)] // only Rust calls this
pub(super) extern "C-unwind" fn fold_from(
    crc: u32,
    first: &[u8; 16],
    data: &[u8],
) -> arch::uint64x2_t {
    let crc = arch::vsetq_lane_u64::<0>(u64::from(!crc), arch::vdupq_n_u64(0));
    fold_into(arch::veorq_u64(load(first), crc), data)
}

/// `fold_into` for more than `TAIL` bytes, up to `MAX_SHORT` vectors and 15 bytes: whole blocks
/// of `TAIL` bytes, then the last 1 to `TAIL`.
#[inline]
#[target_feature(enable = "aes")]
fn fold_many(x: arch::uint64x2_t, data: &[u8]) -> arch::uint64x2_t {
    let n = data.len();
    debug_assert!(n > TAIL && n < 16 * (MAX_SHORT + 1));
    // The tail takes a byte or more, so the blocks are the whole ones before the last byte.
    // `KEYS` has the keys for the accumulator, then for each vector of the blocks, then for
    // those of the tail.
    let (at, vectors) = (keys_at(n), 4 * ((n - 1) / TAIL));
    let sum = fold_blocks(&data[..n - 1], &KEYS[at + 1..at + 1 + vectors]);
    fold_tail(x, sum, data, n - 16 * vectors, at, at + 1 + vectors)
}

/// `fold_into` for more than `MAX_SHORT` vectors: streams, then the bytes that those leave. A
/// function of its own, so that shorter input doesn't pay for the registers it saves.
#[target_feature(enable = "crc", enable = "aes")]
#[allow(improper_ctypes_definitions)] // only Rust calls this
#[inline(never)]
extern "C-unwind" fn fold_far(x: arch::uint64x2_t, data: &[u8]) -> arch::uint64x2_t {
    // One check here spares the bounds checks below.
    assert!(data.len() >= 16 * (MAX_SHORT + 1));
    // 16 streams from 4096 bytes, as `calculate_pmull` has them.
    let (x, rest) = if data.len() < 4096 {
        fold_long::<8>(x, data, FOLD_1024)
    } else {
        fold_long::<16>(x, data, FOLD_2048)
    };
    fold_into(x, rest)
}

/// Folds whole rounds of `N` vectors of `data` into the accumulator `x` with `N` streams, 8 or
/// 16, as `fold_streams` does, and returns it with the rest of `data`, which is less than 8
/// vectors. `k` folds a vector `N` vectors forward. `data` has at least `N` vectors.
///
/// The accumulator is `N` vectors before the last stream's first vector, so it folds onto that
/// one with `k`. The streams then halve towards the last one, with one key for each level as
/// in `fold_streams`: a key for each stream costs more, as the compiler builds every key in
/// general registers. The last stream only takes XORs on the way, so the next call waits for
/// one multiply here, and for one in each round.
#[inline]
#[target_feature(enable = "aes")]
fn fold_long<const N: usize>(
    x: arch::uint64x2_t,
    mut data: &[u8],
    k: [u64; 2],
) -> (arch::uint64x2_t, &[u8]) {
    debug_assert!((N == 8 || N == 16) && data.len() >= 16 * N);
    let k = keys(k);
    let mut first = [x; N];
    for s in first.iter_mut() {
        *s = get(&mut data);
    }
    // The compiler can keep this copy in registers where it doesn't unroll the loop above.
    let mut v = first;
    v[N - 1] = fold(x, v[N - 1], k);

    // A load for each index: with `get` for each stream in turn, the compiler orders the loop of
    // 8 streams another way on Linux, which a Neoverse N2 runs 8% slower.
    while data.len() >= 16 * N {
        each!(i in 0..16 {
            if i < N {
                v[i] = fold(v[i], load(&data[16 * i..]), k);
            }
        });
        data = &data[16 * N..];
    }

    // 16 streams halve to the last 8, which take 8 more vectors if `data` has them.
    if N == 16 {
        let k = keys(FOLD_1024);
        each!(i in 0..8 { v[i + 8] = fold(v[i], v[i + 8], k) });
        if data.len() >= 16 * 8 {
            each!(i in 0..8 { v[i + 8] = fold(v[i + 8], get(&mut data), k) });
        }
    }

    // The 8 halve to the last one. What the others fold to goes onto it in one XOR.
    let v = &v[N - 8..];
    let k = keys(FOLD_512);
    let (a, b, c) = (
        fold(v[0], v[4], k),
        fold(v[1], v[5], k),
        fold(v[2], v[6], k),
    );
    let sum = fold(v[3], arch::vdupq_n_u64(0), k);
    let k = keys(FOLD_256);
    let (a, sum) = (fold(a, c, k), fold(b, sum, k));
    let sum = fold(a, sum, keys(FOLD_128));
    (arch::veorq_u64(v[7], sum), data)
}

/// Returns the CRC of the input that the accumulator `x` holds: the CRC of its 16 bytes from a
/// zero state.
#[inline]
#[target_feature(enable = "crc", enable = "neon")]
#[allow(improper_ctypes_definitions)] // only Rust calls this
pub(super) extern "C-unwind" fn finish(x: arch::uint64x2_t) -> u32 {
    let c = arch::__crc32d(0, arch::vgetq_lane_u64::<0>(x));
    !arch::__crc32d(c, arch::vgetq_lane_u64::<1>(x))
}
