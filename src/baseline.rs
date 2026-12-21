use crate::table::CRC32_TABLE;

/// Folds the first 16 bytes of `block` into `crc`.
///
/// `block` must be at least 16 bytes long. The decode is explicitly
/// little-endian, so the result is identical on big-endian targets.
#[inline(always)]
fn fold_16(crc: u32, block: &[u8]) -> u32 {
    let w0 = u32::from_le_bytes([block[0], block[1], block[2], block[3]]) ^ crc;
    CRC32_TABLE[0x0][block[0xf] as usize]
        ^ CRC32_TABLE[0x1][block[0xe] as usize]
        ^ CRC32_TABLE[0x2][block[0xd] as usize]
        ^ CRC32_TABLE[0x3][block[0xc] as usize]
        ^ CRC32_TABLE[0x4][block[0xb] as usize]
        ^ CRC32_TABLE[0x5][block[0xa] as usize]
        ^ CRC32_TABLE[0x6][block[0x9] as usize]
        ^ CRC32_TABLE[0x7][block[0x8] as usize]
        ^ CRC32_TABLE[0x8][block[0x7] as usize]
        ^ CRC32_TABLE[0x9][block[0x6] as usize]
        ^ CRC32_TABLE[0xa][block[0x5] as usize]
        ^ CRC32_TABLE[0xb][block[0x4] as usize]
        ^ CRC32_TABLE[0xc][(w0 >> 24) as usize]
        ^ CRC32_TABLE[0xd][((w0 >> 16) & 0xFF) as usize]
        ^ CRC32_TABLE[0xe][((w0 >> 8) & 0xFF) as usize]
        ^ CRC32_TABLE[0xf][(w0 & 0xFF) as usize]
}

/// Folds the first 8 bytes of `block` into `crc` (slicing-by-8).
#[inline(always)]
fn fold_8(crc: u32, block: &[u8]) -> u32 {
    let w0 = u32::from_le_bytes([block[0], block[1], block[2], block[3]]) ^ crc;
    CRC32_TABLE[0x0][block[7] as usize]
        ^ CRC32_TABLE[0x1][block[6] as usize]
        ^ CRC32_TABLE[0x2][block[5] as usize]
        ^ CRC32_TABLE[0x3][block[4] as usize]
        ^ CRC32_TABLE[0x4][(w0 >> 24) as usize]
        ^ CRC32_TABLE[0x5][((w0 >> 16) & 0xFF) as usize]
        ^ CRC32_TABLE[0x6][((w0 >> 8) & 0xFF) as usize]
        ^ CRC32_TABLE[0x7][(w0 & 0xFF) as usize]
}

/// Folds the first 4 bytes of `block` into `crc` (slicing-by-4).
#[inline(always)]
fn fold_4(crc: u32, block: &[u8]) -> u32 {
    let w0 = u32::from_le_bytes([block[0], block[1], block[2], block[3]]) ^ crc;
    CRC32_TABLE[0x0][(w0 >> 24) as usize]
        ^ CRC32_TABLE[0x1][((w0 >> 16) & 0xFF) as usize]
        ^ CRC32_TABLE[0x2][((w0 >> 8) & 0xFF) as usize]
        ^ CRC32_TABLE[0x3][(w0 & 0xFF) as usize]
}

// Table-free folding
//
// A CRC is the remainder of the message modulo the CRC polynomial, over GF(2), so adding a
// multiple of that polynomial to the message doesn't change the CRC. One sparse multiple is
// `x^2400 + x^1240 + x^936 + x^712 + 1`, the eighth power of `x^300 + x^155 + x^117 + x^89 + 1`.
// Added with its top term on a byte, it clears that byte and XORs it into the bytes 145, 183, 211,
// and 300 places later. Clearing every byte in turn replaces byte `i` with
//
//     t[i] = message[i] ^ t[i - 145] ^ t[i - 183] ^ t[i - 211] ^ t[i - 300]
//
// and leaves only the last 300 bytes for the tables. No value depends on a value fewer than 145
// bytes back, so the fold handles whole words at a time. The idea is from Sam Russell, "Chorba: A
// novel CRC32 implementation" (<https://arxiv.org/abs/2412.16398>).

/// Distances, in bytes, from a folded byte to the bytes that it's XORed into.
const TAPS: [usize; 4] = [145, 183, 211, 300];
/// Length of the ring that holds the latest values of `t`.
const LAP: usize = 320;
/// Number of bytes left for the tables: the furthest tap, rounded up to a multiple of 16.
const UNFOLDED: usize = 304;
/// Shortest input that's folded, except in wasm (see `BITS_MIN`). The tables are faster for shorter
/// inputs, and for all inputs on targets without fast unaligned loads, such as RISC-V and bare-metal
/// Arm. ARMv6 builds with strict alignment, and stable `cfg` can't tell it from ARMv7, so 32-bit Arm
/// keeps the tables. So does x86 without SSE2, where the fold wins only on long inputs, and 32-bit
/// x86 in size-optimized builds.
const FOLD_MIN: usize = if cfg!(any(
    target_arch = "x86_64",
    target_arch = "powerpc64",
    target_arch = "s390x",
    target_arch = "wasm32",
    all(target_arch = "x86", target_feature = "sse2", not(opt_size)),
    all(
        any(target_arch = "aarch64", target_arch = "loongarch64"),
        not(target_os = "none")
    ),
)) {
    2 * LAP
} else {
    usize::MAX
};

/// Reads the word at `i`. The fold only XORs, so the byte order doesn't matter.
#[inline(always)]
fn word(bytes: &[u8], i: usize) -> u64 {
    u64::from_ne_bytes(bytes[i..i + 8].try_into().unwrap())
}

/// Folds words `lo..hi` of a lap of `msg` into the ring, two at a time.
///
/// The caller splits the lap where a tap stops reading the previous lap. Every read is then a
/// fixed distance from its write, and the compiler unrolls the loop. Interleaving the loads of
/// two words keeps their XORs in the same order, so that the compiler pairs the words into
/// vectors. The `last` lap skips the taps that read the lap itself, which leaves `msg` plus what
/// the previous lap carries into it.
#[inline(always)]
fn fold_words(ring: &mut [u8; LAP + 16], msg: &[u8], lo: usize, hi: usize, last: bool) {
    for w in (lo..hi).step_by(2) {
        let mut x = [word(msg, 8 * w), word(msg, 8 * w + 8)];
        for &tap in &TAPS {
            if 8 * lo < tap || !last {
                let at = (8 * lo + LAP - tap) % LAP + 8 * (w - lo);
                x[0] ^= word(ring, at);
                x[1] ^= word(ring, at + 8);
            }
        }
        ring[8 * w..8 * w + 8].copy_from_slice(&x[0].to_ne_bytes());
        ring[8 * w + 8..8 * w + 16].copy_from_slice(&x[1].to_ne_bytes());
    }
}

/// Folds a lap of `msg` into the ring: `LAP` bytes, or `UNFOLDED` bytes for the `last` lap.
///
/// The runs are short and split at multiples of 16 bytes, so that the compiler unrolls each one
/// and pairs its words into vectors.
#[inline(always)]
fn fold_lap(ring: &mut [u8; LAP + 16], msg: &[u8], last: bool) {
    let turn = TAPS.map(|tap| (tap + 15) / 16 * 2);
    fold_words(ring, msg, 0, 2, last);
    // A read that starts in the last 15 bytes of the ring continues in a copy of this lap's first
    // 16 bytes, or in zeros for the last lap. Copying word by word lets each load take its value
    // from a single store.
    for i in [0, 8] {
        let x = if last { 0 } else { word(ring, i) };
        ring[LAP + i..LAP + i + 8].copy_from_slice(&x.to_ne_bytes());
    }
    fold_words(ring, msg, 2, turn[0] / 2, last);
    fold_words(ring, msg, turn[0] / 2, turn[0], last);
    fold_words(ring, msg, turn[0], turn[1], last);
    fold_words(ring, msg, turn[1], turn[2], last);
    fold_words(ring, msg, turn[2], turn[3], last);
    if !last {
        fold_words(ring, msg, turn[3], LAP / 8, last);
    }
}

/// Folds `laps` and then the last lap, `rest`, into the ring. Out of line, so that loads address
/// the ring from its start. Wasm engines on arm64 encode the smaller offsets in the instruction.
#[inline(never)]
fn fold_laps(ring: &mut [u8; LAP + 16], laps: &[u8], rest: &[u8; UNFOLDED]) {
    for lap in laps.chunks_exact(LAP) {
        fold_lap(ring, lap, false);
    }
    fold_lap(ring, rest, true);
}

/// `LAP` zeros, which stand in for a lap before the first, and then the ring. The alignment keeps
/// the 16-byte stores of a lap from straddling cache lines and pages.
#[repr(align(64))]
struct Ring([u8; 2 * LAP + 16]);

/// Folds all but the last `UNFOLDED` bytes of `buf`, then finishes with the tables. Out of line,
/// so that shorter inputs don't pay for the ring.
#[inline(never)]
fn update_fold(prev: u32, buf: &[u8]) -> u32 {
    let (folded, rest) = buf.split_at(buf.len() - UNFOLDED);
    let (first, laps) = folded.split_at(folded.len() % LAP);
    let t = &mut Ring([0; 2 * LAP + 16]).0;
    // The first lap is partial and ends where the ring does. Seed the state where the furthest
    // tap of the first four bytes reads it.
    let at = LAP - first.len();
    t[at + LAP - TAPS[3]..][..4].copy_from_slice(&(!prev).to_le_bytes());
    // Fold the first lap 16 bytes per step. A step only overwrites what it computes, so an extra
    // first step that overlaps the next one covers a length that isn't a multiple of 16.
    let mut step = |at: usize, msg: &[u8]| {
        let t = &mut t[at..][..LAP + 16];
        for i in [0, 8] {
            let mut x = word(msg, i);
            for &tap in &TAPS {
                x ^= word(t, LAP + i - tap);
            }
            t[LAP + i..LAP + i + 8].copy_from_slice(&x.to_ne_bytes());
        }
    };
    let odd = first.len() % 16;
    if odd != 0 {
        step(at, buf);
    }
    for (i, msg) in first[odd..].chunks_exact(16).enumerate() {
        step(at + odd + 16 * i, msg);
    }
    let ring: &mut [u8; LAP + 16] = (&mut t[LAP..]).try_into().unwrap();
    fold_laps(ring, laps, rest.try_into().unwrap());
    // The ring now starts with a message whose CRC from a zero state equals the CRC so far.
    update_fast_16(!0, &ring[..UNFOLDED])
}

pub(crate) fn update_fast_16(prev: u32, mut buf: &[u8]) -> u32 {
    const UNROLL: usize = 4;
    const BYTES_AT_ONCE: usize = 16 * UNROLL;

    // Unoptimized builds keep the tables: the fold is several times slower without inlining.
    if !cfg!(opt_level_0) && buf.len() >= BITS_MIN {
        return if RING && buf.len() >= FOLD_MIN {
            update_fold(prev, buf)
        } else {
            fold_bits(prev, buf)
        };
    }

    let mut crc = !prev;

    while buf.len() >= BYTES_AT_ONCE {
        for _ in 0..UNROLL {
            crc = fold_16(crc, buf);
            buf = &buf[16..];
        }
    }

    // Fold whatever whole 16-byte blocks remain rather than handing them to the
    // byte-at-a-time loop.
    while buf.len() >= 16 {
        crc = fold_16(crc, buf);
        buf = &buf[16..];
    }

    update_short(!crc, buf)
}

/// Like `update_fast_16`, but without the 16-byte loops, for buffers shorter than 16 bytes.
///
/// Up to 3 bytes go straight to the byte loop. Longer buffers are folded out of line, so a caller
/// that inlines this doesn't need the extra registers the slicing code uses.
#[inline]
pub(crate) fn update_short(prev: u32, buf: &[u8]) -> u32 {
    if buf.len() < 4 {
        update_slow(prev, buf)
    } else {
        update_4_to_15(prev, buf)
    }
}

#[inline(never)]
fn update_4_to_15(prev: u32, mut buf: &[u8]) -> u32 {
    let mut crc = !prev;

    if buf.len() >= 8 {
        crc = fold_8(crc, buf);
        buf = &buf[8..];
    }
    if buf.len() >= 4 {
        crc = fold_4(crc, buf);
        buf = &buf[4..];
    }

    update_slow(!crc, buf)
}

pub(crate) fn update_slow(prev: u32, buf: &[u8]) -> u32 {
    let mut crc = !prev;

    for &byte in buf.iter() {
        crc = CRC32_TABLE[0][((crc as u8) ^ byte) as usize] ^ (crc >> 8);
    }

    !crc
}

// Bit-scale folding
//
// The multiple that the ring adds is the eighth power of `x^300 + x^155 + x^117 + x^89 + 1`, which
// is itself a multiple of the CRC polynomial. Added to the message bit by bit, it clears a bit and
// XORs it into the bits 145, 183, 211, and 300 places later. On 64-bit words, each word then takes
// shifted copies of the four words from two to five before it, so the fold keeps five words instead
// of a ring and leaves the tables only the last 40 to 47 bytes. With 32-bit registers, it's slower
// than the tables.

/// Whether the ring folds inputs of at least `FOLD_MIN` bytes. Its loops need unrolling. Without it,
/// in size-optimized builds and in wasm at `opt-level` 1, the bit-scale fold is faster at every
/// length.
const RING: bool = !cfg!(any(opt_size, all(target_arch = "wasm32", opt_level_1)));
/// Shortest input for the bit-scale fold. In wasm, it beats the tables well before the ring does,
/// and it finishes what the ring leaves. It wins from 128 bytes, but that threshold makes the
/// compiler rearrange the table loop, which slows down shorter inputs.
const BITS_MIN: usize = if cfg!(all(target_arch = "wasm32", not(opt_size))) {
    192
} else {
    FOLD_MIN
};

/// Reads the little-endian word at the start of `bytes`.
#[inline(always)]
fn le_word(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes[..8].try_into().unwrap())
}

/// What the words two, three, four and five places back carry into a word.
#[inline(always)]
fn carry(w5: u64, w4: u64, w3: u64, w2: u64) -> u64 {
    (w2 << 17)
        ^ (w2 << 55)
        ^ (w3 >> 47)
        ^ (w3 >> 9)
        ^ (w3 << 19)
        ^ (w4 >> 45)
        ^ (w4 << 44)
        ^ (w5 >> 20)
}

/// Folds all but the last 40 bytes of the whole words of `buf` at bit scale, then finishes with the
/// tables. `buf` is at least 40 bytes long.
#[inline(never)]
fn fold_bits(prev: u32, buf: &[u8]) -> u32 {
    let (words, tail) = buf.split_at(buf.len() & !7);
    let (head, last) = words.split_at(words.len().saturating_sub(40));
    // The last five words folded, oldest first, and the state, which goes into the first word.
    let [mut a, mut b, mut c, mut d, mut e] = [0; 5];
    let mut state = u64::from(!prev);
    // Five words at a time, so that each lands in the register of the word five places back, which
    // it no longer needs: none moves between registers.
    let mut blocks = head.chunks_exact(40);
    for x in &mut blocks {
        a = le_word(x) ^ state ^ carry(a, b, c, d);
        state = 0;
        b = le_word(&x[8..]) ^ carry(b, c, d, e);
        c = le_word(&x[16..]) ^ carry(c, d, e, a);
        d = le_word(&x[24..]) ^ carry(d, e, a, b);
        e = le_word(&x[32..]) ^ carry(e, a, b, c);
    }
    for x in blocks.remainder().chunks_exact(8) {
        let next = le_word(x) ^ state ^ carry(a, b, c, d);
        state = 0;
        [a, b, c, d, e] = [b, c, d, e, next];
    }
    // The last five words take what the words before them carry, and keep their own.
    let mut out = [0; 40];
    for (x, o) in last.chunks_exact(8).zip(out.chunks_exact_mut(8)) {
        o.copy_from_slice(&(le_word(x) ^ state ^ carry(a, b, c, d)).to_le_bytes());
        state = 0;
        [a, b, c, d, e] = [b, c, d, e, 0];
    }
    let mut crc = fold_8(fold_16(fold_16(0, &out), &out[16..]), &out[32..]);
    let mut tail = tail;
    if tail.len() >= 4 {
        crc = fold_4(crc, tail);
        tail = &tail[4..];
    }
    update_slow(!crc, tail)
}

#[cfg(test)]
mod test {
    #[test]
    fn slow() {
        assert_eq!(super::update_slow(0, b""), 0);

        // test vectors from the iPXE project (input and output are bitwise negated)
        assert_eq!(super::update_slow(!0x12345678, b""), !0x12345678);
        assert_eq!(super::update_slow(!0xffffffff, b"hello world"), !0xf2b5ee7a);
        assert_eq!(super::update_slow(!0xffffffff, b"hello"), !0xc9ef5979);
        assert_eq!(super::update_slow(!0xc9ef5979, b" world"), !0xf2b5ee7a);

        // Some vectors found on Rosetta code
        assert_eq!(super::update_slow(0, b"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"), 0x190A55AD);
        assert_eq!(super::update_slow(0, b"\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF"), 0xFF6CAB0B);
        assert_eq!(super::update_slow(0, b"\x00\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0A\x0B\x0C\x0D\x0E\x0F\x10\x11\x12\x13\x14\x15\x16\x17\x18\x19\x1A\x1B\x1C\x1D\x1E\x1F"), 0x91267E8A);
    }

    quickcheck::quickcheck! {
        fn fast_16_is_the_same_as_slow(crc: u32, bytes: Vec<u8>) -> bool {
            super::update_fast_16(crc, &bytes) == super::update_slow(crc, &bytes)
        }
    }

    // Every length from the shortest that `update_fold` takes to four laps past it, and a few
    // long ones.
    #[test]
    fn fold_is_the_same_as_slow() {
        let data: Vec<u8> = (0..70_016u32).map(|i| ((i * 0x9E37) >> 11) as u8).collect();
        let lens = super::UNFOLDED..super::UNFOLDED + 4 * super::LAP;
        for len in lens.chain([4096, 65_536, 70_001]) {
            let crc = (len as u32).wrapping_mul(0x9E37_79B9);
            let bytes = &data[len % 8..][..len];
            let slow = super::update_slow(crc, bytes);
            assert_eq!(super::update_fold(crc, bytes), slow, "{len}");
        }
    }

    // Every length from the shortest that the bit-scale fold takes to a few times `FOLD_MIN`.
    #[test]
    fn fold_bits_is_the_same_as_slow() {
        let data: Vec<u8> = (0..4096u32).map(|i| ((i * 0x9E37) >> 11) as u8).collect();
        for len in 40..2200 {
            let crc = (len as u32).wrapping_mul(0x9E37_79B9);
            let bytes = &data[len % 8..][..len];
            let slow = super::update_slow(crc, bytes);
            assert_eq!(super::fold_bits(crc, bytes), slow, "{len}");
        }
    }
}
