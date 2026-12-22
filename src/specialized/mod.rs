/// Repeats a block for each index, written out. LLVM unrolls such a loop over an array of vectors
/// only at opt-level 3, and otherwise keeps the array in memory.
#[cfg(safe_arch_intrinsics)]
#[allow(unused_macros)] // targets without a kernel that folds
macro_rules! each {
    ($i:ident in 0..2 $b:block) => { each!($i in [0 1] $b) };
    ($i:ident in 0..4 $b:block) => { each!($i in [0 1 2 3] $b) };
    ($i:ident in 0..8 $b:block) => { each!($i in [0 1 2 3 4 5 6 7] $b) };
    ($i:ident in 0..16 $b:block) => {
        each!($i in [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15] $b)
    };
    ($i:ident in [$($n:literal)*] $b:block) => {
        $({
            let $i = $n;
            $b
        })*
    };
}

/// A table whose alignment keeps each load from it inside one memory page. An Apple CPU is slow to
/// load from two at once.
#[cfg(safe_arch_intrinsics)]
#[allow(dead_code)] // targets without a kernel that folds
#[repr(align(32))]
struct Aligned<T>(T);

// The SIMD backends are the only modules allowed to use `unsafe`.
cfg_if::cfg_if! {
    if #[cfg(all(
        target_feature = "sse2",
        any(target_arch = "x86", target_arch = "x86_64")
    ))] {
        #[allow(unsafe_code)]
        mod pclmulqdq;
        pub use self::pclmulqdq::{Acc, State};
    } else if #[cfg(all(stable_arm_crc32_intrinsics, target_arch = "aarch64"))] {
        #[allow(unsafe_code)]
        mod aarch64;
        pub use self::aarch64::{Acc, State};
    } else {
        #[derive(Clone, Copy)]
        pub enum Acc {}

        #[derive(Clone, Copy)]
        pub enum State {}
        impl State {
            pub const MIN_FOLD_BYTES: usize = usize::MAX;
            pub const FOLDS_SHORT: bool = false;

            pub fn new() -> Option<Self> {
                None
            }

            pub fn update(self, _sum: Sum, _buf: &[u8], _fold: bool) -> Sum {
                match self {}
            }

            pub fn eager(self, _state: u32, _buf: &[u8]) -> u32 {
                match self {}
            }

            pub fn update_short(self, _state: u32, _buf: &[u8]) -> u32 {
                match self {}
            }
        }
    }
}

/// What a `Hasher` keeps of its input so far.
#[derive(Clone, Copy)]
pub enum Sum {
    /// Its CRC.
    Crc(u32),
    /// 128 bits that a hardware kernel folded it into, and that nothing has reduced to a CRC.
    Acc(Acc),
}

impl Sum {
    /// The CRC, of a `Sum` from an `update` that wasn't told to fold.
    #[inline(always)]
    pub fn crc(self) -> u32 {
        match self {
            Sum::Crc(crc) => crc,
            Sum::Acc(_) => unreachable!("`update` only folds when told to"),
        }
    }
}
