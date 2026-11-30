#![no_main]

use crc32fast::Hasher;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let mut baseline = Hasher::internal_new_baseline(0, 0);
    baseline.update(data);
    let expected = baseline.finalize();

    // Feed each SIMD implementation the input in two updates, split where the first byte says, so
    // that the kernels also see the lengths and alignments of a split stream.
    let split = data.first().map_or(0, |&b| usize::from(b)).min(data.len());
    let (head, tail) = data.split_at(split);

    // Every SIMD implementation the CPU supports, not just the one `Hasher::new` picks.
    Hasher::internal_for_each_specialized(0, 0, |mut hasher| {
        hasher.update(head);
        hasher.update(tail);
        assert_eq!(hasher.finalize(), expected);
    });
});
