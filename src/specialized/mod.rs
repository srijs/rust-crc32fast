// The SIMD backends are the only modules allowed to use `unsafe`.
//
// Without `std` there is no runtime feature detection, so a backend can only ever be selected if
// the target features it needs are enabled at compile time. Otherwise it is left out and `State` is
// uninhabited, so `Hasher::update` can't reach (and doesn't link) code that could never run.
cfg_if::cfg_if! {
    if #[cfg(all(
        target_feature = "sse2",
        any(target_arch = "x86", target_arch = "x86_64"),
        any(
            feature = "std",
            all(target_feature = "pclmulqdq", target_feature = "sse4.1", target_feature = "ssse3")
        )
    ))] {
        #[allow(unsafe_code)]
        mod pclmulqdq;
        pub use self::pclmulqdq::State;
    } else if #[cfg(all(
        stable_arm_crc32_intrinsics,
        target_arch = "aarch64",
        any(feature = "std", target_feature = "crc")
    ))] {
        #[allow(unsafe_code)]
        mod aarch64;
        pub use self::aarch64::State;
    } else {
        #[derive(Clone)]
        pub enum State {}
        impl State {
            pub fn new() -> Option<Self> {
                None
            }

            pub fn update(&self, _state: u32, _buf: &[u8]) -> u32 {
                match *self {}
            }
        }
    }
}
