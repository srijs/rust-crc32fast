//! Folds input into the accumulator of a `Hasher` that takes its input in pieces.
//!
//! Such a `Hasher` doesn't reduce its input to a CRC after each piece: that costs three multiplies
//! in series, and the next piece waits for them. Its accumulator holds the input so far as 128
//! unreduced bits instead. `fold_into` folds the accumulator and each new vector straight to the
//! end of the new input, each with the keys for its own distance, so no fold waits for another:
//! the next piece waits for one multiply and the XORs after it.
//!
//! Every function here is safe. From Rust 1.87, an intrinsic is safe to call in a function that
//! enables its target features, and `build.rs` compiles this module only from there. Calling one
//! of these functions from outside is still unsafe, as the CPU might lack its features:
//! `State::update` does that.
#![forbid(unsafe_code)]
// `build.rs` gates the `VPCLMULQDQ` intrinsics to rustc >= 1.89.
#![allow(clippy::incompatible_msrv)]

use super::arch;
use super::{K1, K2};
#[cfg(stable_vpclmulqdq)]
use super::{K_1024_HIGH, K_1024_LOW, K_2048_HIGH, K_2048_LOW, MIN_AVX512_BYTES};
use crate::combine::{fold_keys, next_fold_keys};
use crate::specialized::Aligned;

/// The most whole vectors that go straight to the end of an input, each with its own keys. More
/// take the kernel that folds four vectors at a time.
const SHORT: usize = 16;

/// The most bytes that `fold_tail` takes: four vectors.
const TAIL: usize = 64;

/// The entries of `KEYS` for one remainder of a byte count by 16.
const ROW: usize = SHORT + 4;

/// The keys that fold a vector forward by each count of bytes, from 1 to 15 more than `SHORT`
/// vectors, where `keys_at` finds them. A row holds the counts with one remainder by 16, from the
/// most bytes down, then zeros: the keys for `n` bytes are followed by those for 16 bytes fewer,
/// then 32 and so on, which are zero from no bytes down. The last `SHORT` entries only pad: with
/// them, the compiler can tell that every index is inside.
static KEYS: [[u64; 2]; 16 * ROW + SHORT] = {
    let mut keys = [[0; 2]; 16 * ROW + SHORT];
    let mut k = fold_keys(8);
    let mut n = 1;
    while n < 16 * (SHORT + 1) {
        keys[ROW * (n % 16) + SHORT - n / 16] = k;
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

/// `GATHER[n]` is the `pshufb` mask that moves the `n` bytes that `fold_tiny` loads to the top of
/// a vector, in their order, and zeroes the rest.
static GATHER: Aligned<[[u8; 16]; 16]> = Aligned({
    let mut masks = [[0x80; 16]; 16];
    let mut n = 0;
    while n < 16 {
        let mut i = 0;
        while i < n {
            // `fold_tiny` loads 8 bytes to 0, then 4 to 8, 2 to 12 and 1 to 14: each count that
            // `n` has in binary.
            masks[n][16 - n + i] = if i < n & 8 {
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
    masks
});

/// The first 16 bytes of `bytes` as a vector: one load.
#[inline]
#[target_feature(enable = "sse2")]
fn load(bytes: &[u8]) -> arch::__m128i {
    let bytes: [u8; 16] = bytes[..16].try_into().unwrap();
    let v = u128::from_le_bytes(bytes);
    arch::_mm_set_epi64x((v >> 64) as i64, v as i64)
}

/// Loads the next 16 bytes of `data` and advances `data` past them.
#[inline]
#[target_feature(enable = "sse2")]
fn get(data: &mut &[u8]) -> arch::__m128i {
    let v = load(data);
    *data = &data[16..];
    v
}

/// A pair of keys as a vector.
#[inline]
#[target_feature(enable = "sse2")]
fn keys(k: [u64; 2]) -> arch::__m128i {
    arch::_mm_set_epi64x(k[1] as i64, k[0] as i64)
}

/// The keys that fold a vector `i` vectors forward, 1 to `SHORT`.
#[inline]
#[target_feature(enable = "sse2")]
fn forward(i: usize) -> arch::__m128i {
    keys(KEYS[SHORT - i])
}

/// Multiplies both halves of `a` by `keys` and adds the products: `a` folded forward.
#[inline]
#[target_feature(enable = "pclmulqdq", enable = "sse2")]
fn fold128(a: arch::__m128i, keys: arch::__m128i) -> arch::__m128i {
    arch::_mm_xor_si128(
        arch::_mm_clmulepi64_si128(a, keys, 0x00),
        arch::_mm_clmulepi64_si128(a, keys, 0x11),
    )
}

/// `a` folded forward by `keys`, onto `b`.
#[inline]
#[target_feature(enable = "pclmulqdq", enable = "sse2")]
fn fold_onto(a: arch::__m128i, b: arch::__m128i, keys: arch::__m128i) -> arch::__m128i {
    let t1 = arch::_mm_clmulepi64_si128(a, keys, 0x00);
    let t2 = arch::_mm_clmulepi64_si128(a, keys, 0x11);
    arch::_mm_xor_si128(arch::_mm_xor_si128(b, t1), t2)
}

/// Starts a fold from the CRC `crc` of the input so far: returns `first`, the 16 bytes that
/// follow, as an accumulator that holds that input too. As `calculate` starts: the inverse of the
/// CRC goes onto the first four bytes.
#[inline]
#[target_feature(enable = "sse2")]
pub(super) fn start(crc: u32, first: &[u8; 16]) -> arch::__m128i {
    arch::_mm_xor_si128(load(first), arch::_mm_cvtsi32_si128(!crc as i32))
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
#[target_feature(enable = "pclmulqdq", enable = "sse2", enable = "ssse3")]
fn fold_tiny(x: arch::__m128i, data: &[u8]) -> arch::__m128i {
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
    let bytes = arch::_mm_shuffle_epi8(
        arch::_mm_set_epi64x(high as i64, low as i64),
        load(&GATHER.0[n]),
    );
    arch::_mm_xor_si128(bytes, fold128(x, keys(KEYS[keys_at(n)])))
}

/// Where `KEYS` holds the keys that fold a vector to the end of `n` more bytes, up to `SHORT`
/// vectors and 15 bytes. The entries after it are for a vector 16 bytes further on, then 32 and
/// so on, and zero for one at the end or past it.
#[inline]
fn keys_at(n: usize) -> usize {
    debug_assert!(n < 16 * (SHORT + 1));
    ROW * (n % 16) + SHORT - n / 16
}

/// The vectors that hold the last `n` bytes of `data`, 1 to `TAIL`, where `data` has 16 bytes or
/// more. The first three start 0, 16 and 32 bytes into them, and each that would pass the end of
/// `data` moves back to end there, where its keys are zero. The last one ends `data`, with only
/// the bytes that no other vector folds.
#[inline]
#[target_feature(enable = "sse2")]
fn tail_vectors(data: &[u8], n: usize) -> [arch::__m128i; 4] {
    debug_assert!((1..=TAIL).contains(&n) && n <= data.len() && data.len() >= 16);
    let (from, last) = (data.len() - n, data.len() - 16);
    let vector = |i: usize| load(&data[(from + 16 * i).min(last)..]);
    let keep = load(&KEEP.0[(n - 1) % 16 + 1..]);
    [
        vector(0),
        vector(1),
        vector(2),
        arch::_mm_and_si128(load(&data[last..]), keep),
    ]
}

/// Folds the last `n` bytes of `data`, as `tail_vectors` takes them, into the accumulator `x`,
/// with the keys `k` for it and for each of the first three vectors. `sum` is what the bytes
/// before them fold to.
///
/// The work is the same for each count of bytes, so the CPU has no branch to guess wrong when lengths vary.
/// Each vector folds straight to the end of `data` with the keys for its distance in bytes, so
/// no fold waits for another: the next call waits for one multiply and the XORs.
#[inline]
#[target_feature(enable = "pclmulqdq", enable = "sse2")]
fn fold_tail(
    x: arch::__m128i,
    sum: arch::__m128i,
    data: &[u8],
    n: usize,
    k: [[u64; 2]; 4],
) -> arch::__m128i {
    let v = tail_vectors(data, n);
    let sum = arch::_mm_xor_si128(
        arch::_mm_xor_si128(sum, v[3]),
        arch::_mm_xor_si128(
            fold128(v[0], keys(k[1])),
            arch::_mm_xor_si128(fold128(v[1], keys(k[2])), fold128(v[2], keys(k[3]))),
        ),
    );
    arch::_mm_xor_si128(sum, fold128(x, keys(k[0])))
}

/// `fold_tail` that multiplies two of the vectors at a time, on a CPU that multiplies wide
/// vectors and mostly waits for the multiplier. The accumulator stays on its own: packed with a
/// vector, its product would wait to be taken out of the pair, and the next call waits for it.
#[cfg(stable_vpclmulqdq)]
#[inline]
#[target_feature(
    enable = "pclmulqdq",
    enable = "sse2",
    enable = "avx",
    enable = "avx2",
    enable = "vpclmulqdq"
)]
fn fold_tail_avx2(
    x: arch::__m128i,
    sum: arch::__m128i,
    data: &[u8],
    n: usize,
    k: [[u64; 2]; 4],
) -> arch::__m128i {
    let v = tail_vectors(data, n);
    let far = fold256(arch::_mm256_set_m128i(v[2], v[1]), keys256(k[2], k[3]));
    let rest = arch::_mm_xor_si128(
        arch::_mm_xor_si128(sum, v[3]),
        arch::_mm_xor_si128(
            arch::_mm_xor_si128(
                arch::_mm256_castsi256_si128(far),
                arch::_mm256_extracti128_si256(far, 1),
            ),
            fold128(v[0], keys(k[1])),
        ),
    );
    arch::_mm_xor_si128(rest, fold128(x, keys(k[0])))
}

/// Generates `fold_into` for one kernel. `$tail` is its `fold_tail` and `$many` its `fold_many`.
/// `$long` folds whole vectors, more than `SHORT`, and leaves at most `SHORT`.
macro_rules! fold_into {
    ($(#[$attr:meta])* $name:ident, $tail:ident, $many:ident, $far:ident, $long:ident) => {
        /// Returns the accumulator `x` with `data` added: the input it holds, without reducing it
        /// to a CRC.
        $(#[$attr])*
        pub(super) fn $name(x: arch::__m128i, data: &[u8]) -> arch::__m128i {
            let n = data.len();
            if n <= 16 {
                if n == 16 {
                    // One whole vector, which input often comes in: no key to look up.
                    arch::_mm_xor_si128(load(data), fold128(x, forward(1)))
                } else {
                    fold_tiny(x, data)
                }
            } else if n <= TAIL {
                let at = keys_at(n);
                let k = [KEYS[at], KEYS[at + 1], KEYS[at + 2], KEYS[at + 3]];
                $tail(x, arch::_mm_setzero_si128(), data, n, k)
            } else if n < 16 * (SHORT + 1) {
                $many(x, data)
            } else {
                $far(x, data)
            }
        }

        /// The same for more than `SHORT` vectors. A function of its own, as `$many` is, so
        /// that shorter input doesn't pay for the registers it saves.
        $(#[$attr])*
        #[inline(never)]
        fn $far(x: arch::__m128i, mut data: &[u8]) -> arch::__m128i {
            let x = $long(x, &mut data);
            $name(x, data)
        }
    };
}

fold_into!(
    #[target_feature(
        enable = "pclmulqdq",
        enable = "sse2",
        enable = "sse4.1",
        enable = "ssse3"
    )]
    fold_into,
    fold_tail,
    fold_many,
    fold_far,
    fold_long
);
#[cfg(stable_vpclmulqdq)]
fold_into!(
    #[target_feature(
        enable = "pclmulqdq",
        enable = "sse2",
        enable = "sse4.1",
        enable = "ssse3",
        enable = "avx",
        enable = "avx2",
        enable = "vpclmulqdq"
    )]
    fold_into_avx2,
    fold_tail_avx2,
    fold_many_avx2,
    fold_far_avx2,
    fold_long_avx2
);

/// `fold_into_avx2` for `MIN_AVX512_BYTES` or more, with four 512-bit vectors.
#[cfg(stable_vpclmulqdq)]
#[target_feature(
    enable = "pclmulqdq",
    enable = "sse2",
    enable = "sse4.1",
    enable = "ssse3",
    enable = "avx",
    enable = "avx2",
    enable = "vpclmulqdq",
    enable = "avx512f"
)]
pub(super) fn fold_into_avx512(x: arch::__m128i, mut data: &[u8]) -> arch::__m128i {
    // An accumulator that starts with this input takes its first 16 bytes.
    debug_assert!(data.len() >= MIN_AVX512_BYTES - 16);
    let x = fold_long_avx512(x, &mut data);
    fold_into_avx2(x, data)
}

/// Generates `fold_many`, which is `fold_into` for more than `TAIL` bytes, up to `SHORT` vectors
/// and 15 bytes: whole blocks of `TAIL` bytes with `$blocks`, then the last 1 to `TAIL` with
/// `$tail`. A function of its own, so that shorter input doesn't pay for the registers it saves.
macro_rules! fold_many {
    ($(#[$attr:meta])* $name:ident, $blocks:ident, $tail:ident) => {
        $(#[$attr])*
        #[inline(never)]
        fn $name(x: arch::__m128i, data: &[u8]) -> arch::__m128i {
            let n = data.len();
            debug_assert!(n > TAIL && n < 16 * (SHORT + 1));
            // The tail takes a byte or more, so the blocks are the whole ones before the last
            // byte. `KEYS` has the keys for the accumulator, then for each vector of the
            // blocks, then for those of the tail.
            let (at, vectors) = (keys_at(n), 4 * ((n - 1) / TAIL));
            let sum = $blocks(&data[..n - 1], &KEYS[at + 1..at + 1 + vectors]);
            let after = at + 1 + vectors;
            let k = [KEYS[at], KEYS[after], KEYS[after + 1], KEYS[after + 2]];
            // The tail's vectors are all in the last `TAIL` bytes. An array of them needs no
            // bounds checks.
            let end = data.last_chunk::<TAIL>().unwrap();
            $tail(x, sum, end, n - 16 * vectors, k)
        }
    };
}

fold_many!(
    #[target_feature(enable = "pclmulqdq", enable = "sse2")]
    fold_many,
    fold_blocks,
    fold_tail
);
#[cfg(stable_vpclmulqdq)]
fold_many!(
    #[target_feature(
        enable = "pclmulqdq",
        enable = "sse2",
        enable = "avx",
        enable = "avx2",
        enable = "vpclmulqdq"
    )]
    fold_many_avx2,
    fold_blocks_avx2,
    fold_tail_avx2
);

/// Returns the sum of the whole blocks of `TAIL` bytes in `data`, up to four, with each vector
/// folded forward by its keys in `k`, which holds four for each block.
///
/// Straight-line code for each block: a loop would end in one more branch for the CPU to guess.
#[inline]
#[target_feature(enable = "pclmulqdq", enable = "sse2")]
fn fold_blocks(data: &[u8], k: &[[u64; 2]]) -> arch::__m128i {
    let mut blocks = data.chunks_exact(TAIL).zip(k.chunks_exact(4));
    let mut sum = arch::_mm_setzero_si128();
    for _ in 0..SHORT / 4 {
        let Some((block, k)) = blocks.next() else {
            break;
        };
        for i in 0..4 {
            sum = arch::_mm_xor_si128(sum, fold128(load(&block[16 * i..]), keys(k[i])));
        }
    }
    sum
}

/// `fold_blocks` that folds the vectors two at a time.
#[cfg(stable_vpclmulqdq)]
#[inline]
#[target_feature(
    enable = "pclmulqdq",
    enable = "sse2",
    enable = "avx",
    enable = "avx2",
    enable = "vpclmulqdq"
)]
fn fold_blocks_avx2(data: &[u8], k: &[[u64; 2]]) -> arch::__m128i {
    let mut blocks = data.chunks_exact(TAIL).zip(k.chunks_exact(4));
    let mut pairs = arch::_mm256_setzero_si256();
    for _ in 0..SHORT / 4 {
        let Some((block, k)) = blocks.next() else {
            break;
        };
        for i in 0..2 {
            let pair = fold256(load256(&block[32 * i..]), keys256(k[2 * i], k[2 * i + 1]));
            pairs = arch::_mm256_xor_si256(pairs, pair);
        }
    }
    arch::_mm_xor_si128(
        arch::_mm256_castsi256_si128(pairs),
        arch::_mm256_extracti128_si256(pairs, 1),
    )
}

/// The keys for two vectors in a row as one.
#[cfg(stable_vpclmulqdq)]
#[inline]
#[target_feature(enable = "avx")]
fn keys256(first: [u64; 2], second: [u64; 2]) -> arch::__m256i {
    arch::_mm256_set_epi64x(
        second[1] as i64,
        second[0] as i64,
        first[1] as i64,
        first[0] as i64,
    )
}

/// `fold128` for two vectors at a time.
#[cfg(stable_vpclmulqdq)]
#[inline]
#[target_feature(enable = "avx2", enable = "vpclmulqdq")]
fn fold256(a: arch::__m256i, keys: arch::__m256i) -> arch::__m256i {
    arch::_mm256_xor_si256(
        arch::_mm256_clmulepi64_epi128(a, keys, 0x00),
        arch::_mm256_clmulepi64_epi128(a, keys, 0x11),
    )
}

/// Folds whole vectors of `data`, more than `SHORT`, into the accumulator `x` four at a time,
/// and leaves up to three in `data`.
#[inline]
#[target_feature(
    enable = "pclmulqdq",
    enable = "sse2",
    enable = "sse4.1",
    enable = "ssse3"
)]
fn fold_long(x: arch::__m128i, data: &mut &[u8]) -> arch::__m128i {
    let mut x3 = arch::_mm_xor_si128(get(data), fold128(x, forward(1)));
    let mut x2 = get(data);
    let mut x1 = get(data);
    let mut x0 = get(data);
    let k1k2 = arch::_mm_set_epi64x(K2, K1);
    while data.len() >= 64 {
        x3 = fold_onto(x3, get(data), k1k2);
        x2 = fold_onto(x2, get(data), k1k2);
        x1 = fold_onto(x1, get(data), k1k2);
        x0 = fold_onto(x0, get(data), k1k2);
    }
    // Each vector straight to the last one. The accumulator's goes last, as the next call
    // waits for it.
    let rest = arch::_mm_xor_si128(
        arch::_mm_xor_si128(fold128(x2, forward(2)), fold128(x1, forward(1))),
        x0,
    );
    arch::_mm_xor_si128(rest, fold128(x3, forward(3)))
}

/// `fold_long` with four 256-bit vectors. Leaves up to seven vectors in `data`.
#[cfg(stable_vpclmulqdq)]
#[inline]
#[target_feature(
    enable = "pclmulqdq",
    enable = "sse2",
    enable = "sse4.1",
    enable = "ssse3",
    enable = "avx",
    enable = "avx2",
    enable = "vpclmulqdq"
)]
fn fold_long_avx2(x: arch::__m128i, data: &mut &[u8]) -> arch::__m128i {
    let carry = arch::_mm256_zextsi128_si256(fold128(x, forward(1)));
    let mut v0 = arch::_mm256_xor_si256(get256(data), carry);
    let mut v1 = get256(data);
    let mut v2 = get256(data);
    let mut v3 = get256(data);
    let k = arch::_mm256_set_epi64x(K_1024_HIGH, K_1024_LOW, K_1024_HIGH, K_1024_LOW);
    while data.len() >= 128 {
        v0 = fold_onto256(v0, get256(data), k);
        v1 = fold_onto256(v1, get256(data), k);
        v2 = fold_onto256(v2, get256(data), k);
        v3 = fold_onto256(v3, get256(data), k);
    }
    // Each of the eight lanes straight to the last one, so no fold waits for another. `KEYS`
    // has the keys in a row: 7 vectors forward down to 1, then zeros for the last lane, which
    // goes in as it is. The accumulator's vector goes last, as the next call waits for it.
    let k = &KEYS[SHORT - 7..SHORT + 1];
    let rest = arch::_mm256_xor_si256(
        arch::_mm256_xor_si256(
            fold256(v1, keys256(k[2], k[3])),
            fold256(v2, keys256(k[4], k[5])),
        ),
        fold256(v3, keys256(k[6], k[7])),
    );
    let sum = arch::_mm256_xor_si256(rest, fold256(v0, keys256(k[0], k[1])));
    arch::_mm_xor_si128(
        arch::_mm_xor_si128(
            arch::_mm256_castsi256_si128(sum),
            arch::_mm256_extracti128_si256(sum, 1),
        ),
        arch::_mm256_extracti128_si256(v3, 1),
    )
}

/// `fold_long` with four 512-bit vectors. Leaves up to 15 vectors in `data`.
#[cfg(stable_vpclmulqdq)]
#[inline]
#[target_feature(
    enable = "pclmulqdq",
    enable = "sse2",
    enable = "sse4.1",
    enable = "ssse3",
    enable = "avx",
    enable = "avx2",
    enable = "vpclmulqdq",
    enable = "avx512f"
)]
fn fold_long_avx512(x: arch::__m128i, data: &mut &[u8]) -> arch::__m128i {
    let carry = arch::_mm512_zextsi128_si512(fold128(x, forward(1)));
    let mut v0 = arch::_mm512_xor_si512(get512(data), carry);
    let mut v1 = get512(data);
    let mut v2 = get512(data);
    let mut v3 = get512(data);
    let k = arch::_mm512_set_epi64(
        K_2048_HIGH,
        K_2048_LOW,
        K_2048_HIGH,
        K_2048_LOW,
        K_2048_HIGH,
        K_2048_LOW,
        K_2048_HIGH,
        K_2048_LOW,
    );
    while data.len() >= 256 {
        v0 = fold_onto512(v0, get512(data), k);
        v1 = fold_onto512(v1, get512(data), k);
        v2 = fold_onto512(v2, get512(data), k);
        v3 = fold_onto512(v3, get512(data), k);
    }
    // As `fold_long_avx2` ends, with 16 lanes: the keys for 15 vectors forward down to 1.
    let k = &KEYS[SHORT - 15..SHORT + 1];
    let rest = arch::_mm512_xor_si512(
        arch::_mm512_xor_si512(
            fold512(v1, keys512(&k[4..8])),
            fold512(v2, keys512(&k[8..12])),
        ),
        fold512(v3, keys512(&k[12..16])),
    );
    let sum = arch::_mm512_xor_si512(rest, fold512(v0, keys512(&k[..4])));
    let halves = arch::_mm256_xor_si256(
        arch::_mm512_castsi512_si256(sum),
        arch::_mm512_extracti64x4_epi64(sum, 1),
    );
    arch::_mm_xor_si128(
        arch::_mm_xor_si128(
            arch::_mm256_castsi256_si128(halves),
            arch::_mm256_extracti128_si256(halves, 1),
        ),
        arch::_mm512_extracti32x4_epi32(v3, 3),
    )
}

/// The keys for four vectors in a row as one.
#[cfg(stable_vpclmulqdq)]
#[inline]
#[target_feature(enable = "avx512f")]
fn keys512(k: &[[u64; 2]]) -> arch::__m512i {
    arch::_mm512_set_epi64(
        k[3][1] as i64,
        k[3][0] as i64,
        k[2][1] as i64,
        k[2][0] as i64,
        k[1][1] as i64,
        k[1][0] as i64,
        k[0][1] as i64,
        k[0][0] as i64,
    )
}

/// `fold128` for four vectors at a time.
#[cfg(stable_vpclmulqdq)]
#[inline]
#[target_feature(enable = "avx512f", enable = "vpclmulqdq")]
fn fold512(a: arch::__m512i, keys: arch::__m512i) -> arch::__m512i {
    arch::_mm512_xor_si512(
        arch::_mm512_clmulepi64_epi128(a, keys, 0x00),
        arch::_mm512_clmulepi64_epi128(a, keys, 0x11),
    )
}

/// The `i`-th 8 bytes of `bytes` as an integer.
#[cfg(stable_vpclmulqdq)]
#[inline]
fn quad(bytes: &[u8], i: usize) -> i64 {
    i64::from_le_bytes(bytes[8 * i..8 * i + 8].try_into().unwrap())
}

/// The first 32 bytes of `bytes` as a vector: one load.
#[cfg(stable_vpclmulqdq)]
#[inline]
#[target_feature(enable = "avx")]
fn load256(bytes: &[u8]) -> arch::__m256i {
    let b: &[u8; 32] = bytes[..32].try_into().unwrap();
    arch::_mm256_set_epi64x(quad(b, 3), quad(b, 2), quad(b, 1), quad(b, 0))
}

/// Loads the next 32 bytes of `data` and advances `data` past them.
#[cfg(stable_vpclmulqdq)]
#[inline]
#[target_feature(enable = "avx")]
fn get256(data: &mut &[u8]) -> arch::__m256i {
    let v = load256(data);
    *data = &data[32..];
    v
}

/// Loads the next 64 bytes of `data` and advances `data` past them.
#[cfg(stable_vpclmulqdq)]
#[inline]
#[target_feature(enable = "avx512f")]
fn get512(data: &mut &[u8]) -> arch::__m512i {
    let b: &[u8; 64] = data[..64].try_into().unwrap();
    let v = arch::_mm512_set_epi64(
        quad(b, 7),
        quad(b, 6),
        quad(b, 5),
        quad(b, 4),
        quad(b, 3),
        quad(b, 2),
        quad(b, 1),
        quad(b, 0),
    );
    *data = &data[64..];
    v
}

/// `fold_onto` for two vectors at a time.
#[cfg(stable_vpclmulqdq)]
#[inline]
#[target_feature(enable = "avx2", enable = "vpclmulqdq")]
fn fold_onto256(a: arch::__m256i, b: arch::__m256i, keys: arch::__m256i) -> arch::__m256i {
    let t1 = arch::_mm256_clmulepi64_epi128(a, keys, 0x00);
    let t2 = arch::_mm256_clmulepi64_epi128(a, keys, 0x11);
    arch::_mm256_xor_si256(arch::_mm256_xor_si256(b, t1), t2)
}

/// `fold_onto` for four vectors at a time.
#[cfg(stable_vpclmulqdq)]
#[inline]
#[target_feature(enable = "avx512f", enable = "vpclmulqdq")]
fn fold_onto512(a: arch::__m512i, b: arch::__m512i, keys: arch::__m512i) -> arch::__m512i {
    let t1 = arch::_mm512_clmulepi64_epi128(a, keys, 0x00);
    let t2 = arch::_mm512_clmulepi64_epi128(a, keys, 0x11);
    arch::_mm512_xor_si512(arch::_mm512_xor_si512(b, t1), t2)
}
