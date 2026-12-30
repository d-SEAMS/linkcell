//! A `NeighborRequest` for the tests of the C ABI.

/// One `NeighborRequest` in the stream framing, written word by word
/// from the layout of the schema, as a host without Cap'n Proto
/// writes it.
#[allow(clippy::too_many_arguments)]
pub fn request_words(
    cutoff: f64,
    skin: f64,
    cut: u8,
    full: bool,
    exclude_self: bool,
    periodic: [bool; 3],
    lattice: [f64; 9],
    n: u32,
) -> Vec<u8> {
    let list = |offset: u64, size_code: u64, count: u64| {
        (offset << 2) | 1 | (((count << 3) | size_code) << 32)
    };
    let mut w = [0u64; 24];
    w[0] = 23 << 32;
    let m = &mut w[1..];
    m[0] = (6 << 32) | (3 << 48);
    m[1] = cutoff.to_bits();
    m[2] = skin.to_bits();
    m[3] = (u64::from(cut) << 8) | (u64::from(exclude_self) << 19);
    m[5] = u64::from(full);
    m[7] = list(2, 1, 3);
    m[8] = list(2, 7, 2);
    m[10] = u64::from(periodic[0]) | u64::from(periodic[1]) << 1 | u64::from(periodic[2]) << 2;
    m[11] = (1 << 2) | (1 << 32) | (1 << 48);
    m[12] = u64::from(n);
    m[13] = list(0, 5, 9);
    for (k, v) in lattice.iter().enumerate() {
        m[14 + k] = v.to_bits();
    }
    w.iter().flat_map(|word| word.to_le_bytes()).collect()
}
