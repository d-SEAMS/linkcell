// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Rank-invariant, bit-exact reproducible superaccumulator (`ReproAcc`).
//!
//! Solves parallel and distributed **rank indeterminism** (OpenMP, Rayon, MPI
//! `MPI_Allreduce`) where standard floating-point summation produces different
//! bit patterns depending on thread count, rank count, reduction-tree topology,
//! or scheduling order.
//!
//! # Mathematical Design
//!
//! Every finite IEEE 754 `binary64` number has the exact form
//! \((-1)^s \cdot m \cdot 2^e\) where \(0 \le m < 2^{53}\) and
//! \(-1074 \le e \le 971\) (covering both subnormals down to \(2^{-1074}\) and
//! normals up to \((2^{53}-1)\cdot 2^{971}\)). The entire exponent span is
//! \(971 + 53 - (-1074) = 2098\) bits.
//!
//! `ReproAcc` represents the exact mathematical sum in a fixed-size, stack-only,
//! `#[repr(C)]` signed radix-\(2^{32}\) superaccumulator of 67 `i64` limbs
//! (\(67 \times 32 = 2144 > 2098\) bits):
//! \[
//!   V = \sum_{k=0}^{66} \mathrm{bins}\[k\] \cdot 2^{32k - 1074}.
//! \]
//! Each `i64` limb holds a signed 32-bit digit plus 31 bits of lazy carry
//! headroom, absorbing millions of additions before a carry pass is required.
//!
//! Because integer limb addition is **strictly associative and commutative**,
//! `ReproAcc::merge` is an exact monoid homomorphism: for any permutation of
//! inputs, any thread/rank count \(P\), and any reduction tree,
//! `ReproAcc::finalize()` yields the **exact same correctly rounded `binary64`
//! bit pattern** (within \(0.5\,\mathrm{ULP}\) of the exact mathematical sum).

use crate::cert::decode_f64;
use crate::eft::two_prod_fma;
use crate::exact::{FULL_BASE, FULL_LIMBS, add_shifted, round_signed};

/// Number of signed radix-\(2^{32}\) limbs covering all finite `binary64` values.
/// \(67 \times 32 = 2144\) bits \(> 2098\) bits required for \(2^{-1074}\) to \(2^{1024}\).
pub const REPRO_LIMBS: usize = 67;

/// Minimum exponent of a finite `binary64` significand (subnormal LSB = \(2^{-1074}\)).
const MIN_EXP: i32 = -1074;

/// Carry normalization cadence for 3-limb 32-bit additions: flush carries well
/// before any `i64` limb can overflow (\(\pm 2^{62}\) vs per-add limb contribution \(\le 2^{32}\)).
const NORMALIZE_INTERVAL: u32 = 1 << 20;

/// Carry normalization cadence for 2-limb overlapping additions where `hi` has
/// magnitude \(\le 2^{52}\): \(1536 \cdot 2^{52} + 2^{32} < 2^{63}\).
const OVERLAP_CHUNK: usize = 1536;

/// Canonical IEEE 754 quiet NaN bit pattern (sign 0, zero payload) so NaN
/// propagation is strictly order- and rank-independent across merges.
const CANONICAL_NAN_BITS: u64 = 0x7ff8_0000_0000_0000;

const FLAG_HAS_NAN: u32 = 1 << 0;
const FLAG_HAS_POS_INF: u32 = 1 << 1;
const FLAG_HAS_NEG_INF: u32 = 1 << 2;
const FLAG_HAS_POS_ZERO_OR_NONZERO: u32 = 1 << 3;
const FLAG_HAS_NEG_ZERO: u32 = 1 << 4;

/// `two_prod_fma(a, b)` is bit-exact when the rounded product's biased
/// exponent lies in `[54, 2046]`: the error term is then a normal (or zero)
/// and neither half overflows. The exact product's unbiased exponent is
/// `Ea + Eb` or one more, so the biased exponent sits in
/// `[Ea + Eb + 1023, Ea + Eb + 1024]`. Require that whole interval to be inside
/// the safe band. Without `std`, `two_prod_fma` is Veltkamp-Dekker, whose
/// splitter overflows above biased exponent 2018 and whose high partial can
/// overflow once the rounded product reaches biased exponent 2044.
#[inline(always)]
fn prod_split_is_exact(a: f64, b: f64) -> bool {
    let ae = ((a.to_bits() >> 52) & 0x7ff) as i32;
    let be = ((b.to_bits() >> 52) & 0x7ff) as i32;
    if ae < 1 || be < 1 {
        return false;
    }
    let sum = (ae - 1023) + (be - 1023);
    let in_band = ((54 - 1023)..=(2046 - 1024)).contains(&sum);
    #[cfg(feature = "std")]
    {
        in_band
    }
    #[cfg(not(feature = "std"))]
    {
        in_band && ae <= 2018 && be <= 2018 && sum <= (2043 - 1024)
    }
}

/// Fixed-size, `no_std`, `#[repr(C)]` bit-exact superaccumulator (552 bytes).
///
/// Safe to transmit verbatim over MPI (`MPI_BYTE` / custom `MPI_Op`) or merge
/// across threads with `ReproAcc::merge`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ReproAcc {
    /// Signed radix-\(2^{32}\) limbs representing \(\sum_k \mathrm{bins}\[k\] \cdot 2^{32k - 1074}\).
    pub bins: [i64; REPRO_LIMBS],
    /// Pending unnormalized additions since the last carry pass.
    pub pending: u32,
    /// Bitmask of IEEE 754 special values observed (`NaN`, `+/-Inf`, `-0.0`).
    pub flags: u32,
    /// Canonical quiet NaN bit pattern (`0x7ff8_0000_0000_0000`) when `FLAG_HAS_NAN` is set.
    pub nan_bits: u64,
}

impl Default for ReproAcc {
    fn default() -> Self {
        Self::new()
    }
}

impl ReproAcc {
    /// Create a zero-initialized superaccumulator.
    #[inline]
    pub const fn new() -> Self {
        Self {
            bins: [0i64; REPRO_LIMBS],
            pending: 0,
            flags: 0,
            nan_bits: 0,
        }
    }

    /// Accumulate a single `binary64` value exactly.
    ///
    /// Normals go through the 3-limb split (`add_normal_unchecked`). The 2-limb
    /// split (`add_normal_2limb_unchecked`) leaves a limb of magnitude up to
    /// `2^52`, and `NORMALIZE_INTERVAL` (`2^20`) such adds overflow `i64`
    /// (`2^20 * 2^52 = 2^72`). That path is only safe inside `add_overlap_block`,
    /// which normalizes every `OVERLAP_CHUNK` (1536) values.
    #[inline]
    pub fn add(&mut self, x: f64) {
        let bits = x.to_bits();
        let exp_bits = ((bits >> 52) & 0x7ff) as u32;

        // Fast path: finite normal binary64 (exp_bits in 1..=2046).
        // Wrapping sub maps 0 -> u32::MAX and 2047 -> 2046, catching both
        // specials and zeros/subnormals in a single unsigned comparison.
        let exp_m1 = exp_bits.wrapping_sub(1);
        if exp_m1 < 2046 {
            self.flags |= FLAG_HAS_POS_ZERO_OR_NONZERO;
            self.add_normal_unchecked(bits, exp_m1);
            self.pending = self.pending.wrapping_add(1);
            if self.pending >= NORMALIZE_INTERVAL {
                self.normalize();
            }
            return;
        }

        let frac = bits & ((1u64 << 52) - 1);
        let neg = (bits >> 63) != 0;

        if exp_bits == 0x7ff {
            if frac != 0 {
                self.nan_bits = CANONICAL_NAN_BITS;
                self.flags |= FLAG_HAS_NAN;
            } else if neg {
                self.flags |= FLAG_HAS_NEG_INF;
            } else {
                self.flags |= FLAG_HAS_POS_INF;
            }
            return;
        }

        if frac == 0 {
            if neg {
                self.flags |= FLAG_HAS_NEG_ZERO;
            } else {
                self.flags |= FLAG_HAS_POS_ZERO_OR_NONZERO;
            }
            return;
        }

        // Subnormal: value = (-1)^neg * frac * 2^{-1074}, bit_pos = 0 -> limb 0, shift 0.
        self.flags |= FLAG_HAS_POS_ZERO_OR_NONZERO;
        let lo = (frac & 0xffff_ffff) as i64;
        let mid = (frac >> 32) as i64;
        let sign_mask = (bits as i64) >> 63;
        self.bins[0] += (lo ^ sign_mask) - sign_mask;
        self.bins[1] += (mid ^ sign_mask) - sign_mask;

        self.pending = self.pending.wrapping_add(1);
        if self.pending >= NORMALIZE_INTERVAL {
            self.normalize();
        }
    }

    /// Branchless pure-64-bit exact accumulation for a finite normal `binary64`
    /// (`exp_m1 = exp_bits - 1` strictly in `0..2046`).
    #[inline(always)]
    fn add_normal_unchecked(&mut self, bits: u64, exp_m1: u32) {
        let limb = (exp_m1 >> 5) as usize; // 0..=63 => limb + 2 <= 65 < REPRO_LIMBS (67)
        let shift = exp_m1 & 31; // 0..=31
        let mant = (1u64 << 52) | (bits & 0x000f_ffff_ffff_ffff);
        // Pure 64-bit split of `(mant as u128) << shift` across 3 radix-2^32 limbs:
        // `32 - shift` is always in `1..=32` (< 64), so zero branches and zero u128!
        let lo = (mant << shift) & 0xffff_ffff;
        let upper = mant >> (32 - shift);
        let mid = upper & 0xffff_ffff;
        let hi = upper >> 32;
        let sign_mask = (bits as i64) >> 63;
        let slo = ((lo as i64) ^ sign_mask) - sign_mask;
        let smid = ((mid as i64) ^ sign_mask) - sign_mask;
        let shi = ((hi as i64) ^ sign_mask) - sign_mask;
        // Safety: exp_m1 < 2046 => limb <= 63 => limb + 2 <= 65 < REPRO_LIMBS (67).
        unsafe {
            *self.bins.get_unchecked_mut(limb) += slo;
            *self.bins.get_unchecked_mut(limb + 1) += smid;
            *self.bins.get_unchecked_mut(limb + 2) += shi;
        }
    }

    /// Branchless 2-limb overlapping accumulation for a finite normal `binary64`
    /// (`exp_m1 = exp_bits - 1` strictly in `0..2046`).
    ///
    /// Splits `smant * 2^shift = lo + hi * 2^32` with `0 <= lo < 2^32` and
    /// `|hi| <= 2^52`, updating only 2 adjacent limbs (`limb`, `limb + 1`).
    /// Callers MUST normalize before accumulating more than `OVERLAP_CHUNK`
    /// (1536) elements and normalize before leaving `add_slice`.
    #[inline(always)]
    fn add_normal_2limb_unchecked(&mut self, bits: u64, exp_m1: u32) {
        let limb = (exp_m1 >> 5) as usize; // 0..=63 => limb + 1 <= 64 < REPRO_LIMBS (67)
        let shift = exp_m1 & 31; // 0..=31 => 32 - shift in 1..=32 (< 64)
        let mant = (1u64 << 52) | (bits & 0x000f_ffff_ffff_ffff);
        let sign_mask = (bits as i64) >> 63;
        let smant = ((mant as i64) ^ sign_mask) - sign_mask;
        let lo = (((smant as u64) << shift) as u32) as i64;
        let hi = smant >> (32 - shift);
        // Safety: exp_m1 < 2046 => limb <= 63 => limb + 1 <= 64 < REPRO_LIMBS (67).
        unsafe {
            *self.bins.get_unchecked_mut(limb) += lo;
            *self.bins.get_unchecked_mut(limb + 1) += hi;
        }
    }

    /// Accumulate a chunk of at most `OVERLAP_CHUNK` elements using 4-way
    /// unrolled 2-limb overlapping additions. Caller must have normalized
    /// `self` beforehand and must normalize afterwards.
    #[inline]
    fn add_overlap_block(&mut self, block: &[f64]) {
        debug_assert!(block.len() <= OVERLAP_CHUNK);
        let ptr = block.as_ptr();
        let len = block.len();
        let mut i = 0usize;
        let mut saw_normal = false;

        while i + 4 <= len {
            // Safety: `i + 3 < len`.
            let (x0, x1, x2, x3) = unsafe {
                (
                    *ptr.add(i),
                    *ptr.add(i + 1),
                    *ptr.add(i + 2),
                    *ptr.add(i + 3),
                )
            };
            let b0 = x0.to_bits();
            let b1 = x1.to_bits();
            let b2 = x2.to_bits();
            let b3 = x3.to_bits();
            let e0 = (((b0 >> 52) & 0x7ff) as u32).wrapping_sub(1);
            let e1 = (((b1 >> 52) & 0x7ff) as u32).wrapping_sub(1);
            let e2 = (((b2 >> 52) & 0x7ff) as u32).wrapping_sub(1);
            let e3 = (((b3 >> 52) & 0x7ff) as u32).wrapping_sub(1);
            if e0.max(e1).max(e2).max(e3) < 2046 {
                saw_normal = true;
                self.add_normal_2limb_unchecked(b0, e0);
                self.add_normal_2limb_unchecked(b1, e1);
                self.add_normal_2limb_unchecked(b2, e2);
                self.add_normal_2limb_unchecked(b3, e3);
            } else {
                for (x, b, e) in [(x0, b0, e0), (x1, b1, e1), (x2, b2, e2), (x3, b3, e3)] {
                    if e < 2046 {
                        saw_normal = true;
                        self.add_normal_2limb_unchecked(b, e);
                    } else {
                        self.add_non_normal(x);
                    }
                }
            }
            i += 4;
        }
        while i < len {
            // Safety: `i < len`.
            let x = unsafe { *ptr.add(i) };
            let b = x.to_bits();
            let e = (((b >> 52) & 0x7ff) as u32).wrapping_sub(1);
            if e < 2046 {
                saw_normal = true;
                self.add_normal_2limb_unchecked(b, e);
            } else {
                self.add_non_normal(x);
            }
            i += 1;
        }
        if saw_normal {
            self.flags |= FLAG_HAS_POS_ZERO_OR_NONZERO;
        }
    }

    /// Accumulate a non-normal `f64` (zero, subnormal, Inf, or NaN) without
    /// triggering normalization (caller controls chunk normalization).
    #[inline]
    fn add_non_normal(&mut self, x: f64) {
        let bits = x.to_bits();
        let exp_bits = ((bits >> 52) & 0x7ff) as u32;
        let frac = bits & ((1u64 << 52) - 1);
        let neg = (bits >> 63) != 0;

        if exp_bits == 0x7ff {
            if frac != 0 {
                self.nan_bits = CANONICAL_NAN_BITS;
                self.flags |= FLAG_HAS_NAN;
            } else if neg {
                self.flags |= FLAG_HAS_NEG_INF;
            } else {
                self.flags |= FLAG_HAS_POS_INF;
            }
            return;
        }

        if frac == 0 {
            if neg {
                self.flags |= FLAG_HAS_NEG_ZERO;
            } else {
                self.flags |= FLAG_HAS_POS_ZERO_OR_NONZERO;
            }
            return;
        }

        self.flags |= FLAG_HAS_POS_ZERO_OR_NONZERO;
        let lo = (frac & 0xffff_ffff) as i64;
        let mid = (frac >> 32) as i64;
        let sign_mask = (bits as i64) >> 63;
        self.bins[0] += (lo ^ sign_mask) - sign_mask;
        self.bins[1] += (mid ^ sign_mask) - sign_mask;
    }

    /// Accumulate an entire slice of `f64` values exactly.
    ///
    /// On `x86_64` with `std` and AVX-512F, enters a 2-limb signed-mantissa
    /// same-limb vector loop (12 instructions per 8 `f64` values, zero memory
    /// scatter) that automatically hands off mixed-exponent streams (`len >=
    /// 2048`) to a single-pass 4096-bucket exponent-indexed accumulator
    /// matching or beating Radford Neal's `xsum_large`. Non-AVX-512 `std`
    /// targets dispatch large slices (`len >= 4096`) directly to the bucket
    /// accumulator and shorter slices to 4-way unrolled 2-limb overlapping
    /// accumulation. Produces the exact same mathematical superaccumulator
    /// state bit-for-bit on every ISA.
    #[inline]
    pub fn add_slice(&mut self, xs: &[f64]) {
        if xs.is_empty() {
            return;
        }
        #[cfg(all(feature = "std", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512dq")
                && xs.len() >= 16
            {
                // Safety: runtime check confirmed AVX-512F and AVX-512DQ.
                unsafe { self.add_slice_avx512(xs) };
                return;
            }
        }
        #[cfg(feature = "std")]
        {
            if xs.len() >= 4096 {
                self.add_slice_large_buckets(xs);
                return;
            }
        }
        self.add_slice_scalar(xs);
    }

    /// Flush `count` (`1..=2047`) normal `binary64` values sharing top 12 bits
    /// `ix = (sign << 11) | exp_bits` from a large-bucket accumulator slot into
    /// `self.bins`.
    #[cfg(feature = "std")]
    #[inline(always)]
    fn flush_large_bucket(&mut self, ix: usize, chunk: u64, count: u64) {
        // Every accumulated word equals `(ix << 52) + frac` with `frac < 2^52`.
        // For `count <= 2047`, `sum(frac) < 2^63` and `sum(mant) < 2^64`, so
        // subtracting `(count * ix) << 52` mod 2^64 recovers `sum(frac)` exactly.
        let sum_frac = chunk.wrapping_sub((count.wrapping_mul(ix as u64)) << 52);
        let sum_mant = sum_frac + (count << 52);
        let exp_m1 = ((ix & 0x7ff) as u32) - 1;
        let limb = (exp_m1 >> 5) as usize;
        let shift = exp_m1 & 31;
        let scaled = (sum_mant as u128) << shift;
        let lo = (scaled & 0xffff_ffff) as i64;
        let mid = ((scaled >> 32) & 0xffff_ffff) as i64;
        let hi = (scaled >> 64) as i64;
        // Safety: exp_m1 in 0..2046 => limb <= 63 => limb + 2 <= 65 < REPRO_LIMBS (67).
        unsafe {
            if (ix & 0x800) != 0 {
                *self.bins.get_unchecked_mut(limb) -= lo;
                *self.bins.get_unchecked_mut(limb + 1) -= mid;
                *self.bins.get_unchecked_mut(limb + 2) -= hi;
            } else {
                *self.bins.get_unchecked_mut(limb) += lo;
                *self.bins.get_unchecked_mut(limb + 1) += mid;
                *self.bins.get_unchecked_mut(limb + 2) += hi;
            }
        }
        self.flags |= FLAG_HAS_POS_ZERO_OR_NONZERO;
        self.pending = self.pending.wrapping_add(1);
        if self.pending >= NORMALIZE_INTERVAL {
            self.normalize();
        }
    }

    #[cfg(feature = "std")]
    #[cold]
    #[inline(never)]
    fn add_large_slow(
        &mut self,
        chunks: &mut [u64; 4096],
        counts: &mut [i16; 4096],
        ix: usize,
        u: u64,
    ) {
        let exp_m1 = ((ix & 0x7ff) as u32).wrapping_sub(1);
        if exp_m1 >= 2046 {
            self.add(f64::from_bits(u));
            return;
        }
        const LARGE_MAX_COUNT: i16 = 2047;
        self.flush_large_bucket(ix, chunks[ix], LARGE_MAX_COUNT as u64);
        chunks[ix] = u;
        counts[ix] = LARGE_MAX_COUNT - 1;
    }

    /// Single-pass 4096-bucket exponent-indexed exact accumulator for large
    /// slices (`xs.len() >= 4096`). Special buckets (`+-0`, subnormals, `+-Inf`,
    /// `NaN`) have count 0 so the 4-way unrolled inner loop performs zero
    /// special-value branches and zero mantissa masking.
    #[cfg(feature = "std")]
    fn add_slice_large_buckets(&mut self, xs: &[f64]) {
        const LARGE_BUCKETS: usize = 4096;
        const LARGE_MAX_COUNT: i16 = 2047;

        let mut chunks = [0u64; LARGE_BUCKETS];
        let mut counts = [LARGE_MAX_COUNT; LARGE_BUCKETS];
        counts[0] = 0;
        counts[2047] = 0;
        counts[2048] = 0;
        counts[4095] = 0;

        macro_rules! step_large {
            ($x:expr) => {{
                let u = ($x).to_bits();
                let ix = (u >> 52) as usize;
                // Safety: `u >> 52 < 4096 = LARGE_BUCKETS`.
                let c = unsafe { *counts.get_unchecked(ix) } - 1;
                if c < 0 {
                    self.add_large_slow(&mut chunks, &mut counts, ix, u);
                } else {
                    unsafe {
                        *counts.get_unchecked_mut(ix) = c;
                        let slot = chunks.get_unchecked_mut(ix);
                        *slot = slot.wrapping_add(u);
                    }
                }
            }};
        }

        let ptr = xs.as_ptr();
        let len = xs.len();
        let mut i = 0usize;
        while i + 4 <= len {
            // Safety: `i + 3 < len`.
            let x0 = unsafe { *ptr.add(i) };
            let x1 = unsafe { *ptr.add(i + 1) };
            let x2 = unsafe { *ptr.add(i + 2) };
            let x3 = unsafe { *ptr.add(i + 3) };
            step_large!(x0);
            step_large!(x1);
            step_large!(x2);
            step_large!(x3);
            i += 4;
        }
        while i < len {
            // Safety: `i < len`.
            let x = unsafe { *ptr.add(i) };
            step_large!(x);
            i += 1;
        }

        // Mark special buckets clean so the 8-wide word scan skips them.
        counts[0] = LARGE_MAX_COUNT;
        counts[2047] = LARGE_MAX_COUNT;
        counts[2048] = LARGE_MAX_COUNT;
        counts[4095] = LARGE_MAX_COUNT;

        let mut base = 0usize;
        while base < LARGE_BUCKETS {
            let all_clean = (counts[base]
                & counts[base + 1]
                & counts[base + 2]
                & counts[base + 3]
                & counts[base + 4]
                & counts[base + 5]
                & counts[base + 6]
                & counts[base + 7])
                == LARGE_MAX_COUNT;
            if !all_clean {
                for j in 0..8 {
                    let ix = base + j;
                    let c = counts[ix];
                    if c != LARGE_MAX_COUNT {
                        self.flush_large_bucket(ix, chunks[ix], (LARGE_MAX_COUNT - c) as u64);
                    }
                }
            }
            base += 8;
        }
    }

    /// Chunked 4-way unrolled 2-limb overlapping scalar `add_slice`.
    /// Normalizes before and after each `OVERLAP_CHUNK` block so `ReproAcc`
    /// stays overflow-safe for subsequent `add`/`merge` calls.
    #[inline]
    fn add_slice_scalar(&mut self, xs: &[f64]) {
        if self.pending > 0 {
            self.normalize();
        }
        for block in xs.chunks(OVERLAP_CHUNK) {
            self.add_overlap_block(block);
            self.normalize();
        }
    }

    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    #[target_feature(enable = "avx512f")]
    #[allow(unsafe_op_in_unsafe_fn)]
    #[inline(never)]
    #[cold]
    unsafe fn flush_avx512_limb(
        &mut self,
        limb: usize,
        acc_lo: core::arch::x86_64::__m512i,
        acc_hi: core::arch::x86_64::__m512i,
    ) {
        use core::arch::x86_64::*;
        let l_sum = _mm512_reduce_add_epi64(acc_lo);
        let h_sum = _mm512_reduce_add_epi64(acc_hi);
        let h_tot = h_sum + (l_sum >> 32);
        *self.bins.get_unchecked_mut(limb) += l_sum & 0xffff_ffff;
        *self.bins.get_unchecked_mut(limb + 1) += h_tot & 0xffff_ffff;
        *self.bins.get_unchecked_mut(limb + 2) += h_tot >> 32;
        self.pending = self.pending.wrapping_add(1);
        if self.pending >= NORMALIZE_INTERVAL {
            self.normalize();
        }
    }

    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    #[target_feature(enable = "avx512f,avx512dq")]
    #[allow(unsafe_op_in_unsafe_fn)]
    unsafe fn add_slice_avx512(&mut self, xs: &[f64]) {
        use core::arch::x86_64::*;

        // 192 vectors * 8 lanes = 1536 elements -> max |reduce_add(acc_hi)|
        // <= 1536 * 2^52 = 0.75 * 2^63 < i64::MAX, zero horizontal overflow.
        const AVX512_FLUSH_VECS: usize = 192;
        const LARGE_HANDOFF_MIN: usize = 2048;

        let v_0x7ff = _mm512_set1_epi64(0x7ff);
        let v_one = _mm512_set1_epi64(1);
        let v_2046 = _mm512_set1_epi64(2046);
        let v_32 = _mm512_set1_epi64(32);
        let v_frac_mask = _mm512_set1_epi64(0x000f_ffff_ffff_ffff_u64 as i64);
        let v_implicit = _mm512_set1_epi64((1u64 << 52) as i64);
        let v_mask32 = _mm512_set1_epi64(0xffff_ffff_u64 as i64);

        let ptr = xs.as_ptr();
        let len = xs.len();
        let mut i = 0usize;
        let mut saw_normal = false;

        // Same-limb 2-limb vector accumulator (`acc_lo` in [0, 2^32), `acc_hi`
        // signed in [-2^52, 2^52)). Keeps every same-limb stream in pure ZMM
        // registers with zero memory scatter and splits into 3 radix-2^32 bins
        // once every 1536 elements.
        let mut cur_limb = usize::MAX;
        let mut v_base_p1 = _mm512_setzero_si512();
        let mut v_span = _mm512_setzero_si512();
        let mut acc_lo = _mm512_setzero_si512();
        let mut acc_hi = _mm512_setzero_si512();
        let mut acc_vecs = 0usize;
        let mut overlap_dirty = false;
        let mut overlap_count = 0usize;
        // Bit i of the last 16 vectors: 1 iff that vector was internally mixed.
        // Handoff requires >= 12/16 so a same-limb stream is not retired by outliers.
        let mut mix_hist: u16 = 0;
        let mut needs_norm = self.pending > 0;

        while i + 8 <= len {
            // Tight inner same-limb hot loop: a single unsigned range test on
            // `vexp - (cur_limb * 32 + 1) < span` simultaneously verifies that
            // all 8 lanes are finite normals AND belong to `cur_limb`, while
            // yielding `vshift` in [0, 31] directly.
            if cur_limb != usize::MAX {
                let i0 = i;
                while i + 8 <= len && acc_vecs < AVX512_FLUSH_VECS {
                    let vbits = _mm512_loadu_si512(ptr.add(i) as *const _);
                    let vexp = _mm512_and_si512(_mm512_srli_epi64::<52>(vbits), v_0x7ff);
                    let vshift = _mm512_sub_epi64(vexp, v_base_p1);
                    if _mm512_cmplt_epu64_mask(vshift, v_span) != 0xff {
                        break;
                    }
                    let vrshift = _mm512_sub_epi64(v_32, vshift);
                    let vmant = _mm512_or_si512(_mm512_and_si512(vbits, v_frac_mask), v_implicit);
                    let vsign = _mm512_srai_epi64::<63>(vbits);
                    let vsmant = _mm512_sub_epi64(_mm512_xor_si512(vmant, vsign), vsign);
                    let vlo = _mm512_and_si512(_mm512_sllv_epi64(vsmant, vshift), v_mask32);
                    let vhi = _mm512_srav_epi64(vsmant, vrshift);
                    acc_lo = _mm512_add_epi64(acc_lo, vlo);
                    acc_hi = _mm512_add_epi64(acc_hi, vhi);
                    acc_vecs += 1;
                    i += 8;
                }
                let nvec = (i - i0) / 8;
                if nvec >= 16 {
                    mix_hist = 0;
                } else if nvec > 0 {
                    mix_hist <<= nvec as u32;
                }
                if acc_vecs == AVX512_FLUSH_VECS {
                    self.flush_avx512_limb(cur_limb, acc_lo, acc_hi);
                    acc_lo = _mm512_setzero_si512();
                    acc_hi = _mm512_setzero_si512();
                    acc_vecs = 0;
                    needs_norm = self.pending > 0;
                    if i + 8 > len {
                        break;
                    }
                    continue;
                }
                if i + 8 > len {
                    break;
                }
            }

            // Mixed-exponent handoff: for large remaining slices delegate to the
            // 4096-bucket accumulator; for shorter slices run an unrolled 2-limb
            // overlapping block directly.
            if mix_hist.count_ones() >= 12 {
                if cur_limb != usize::MAX && acc_vecs > 0 {
                    self.flush_avx512_limb(cur_limb, acc_lo, acc_hi);
                    cur_limb = usize::MAX;
                    acc_lo = _mm512_setzero_si512();
                    acc_hi = _mm512_setzero_si512();
                    acc_vecs = 0;
                    needs_norm = self.pending > 0;
                } else {
                    cur_limb = usize::MAX;
                }
                if saw_normal {
                    self.flags |= FLAG_HAS_POS_ZERO_OR_NONZERO;
                }
                if needs_norm || overlap_dirty {
                    self.normalize();
                    needs_norm = false;
                }
                overlap_dirty = false;
                overlap_count = 0;
                if len - i >= LARGE_HANDOFF_MIN {
                    self.add_slice_large_buckets(&xs[i..]);
                    return;
                }
                let take = (len - i).min(OVERLAP_CHUNK);
                self.add_overlap_block(&xs[i..i + take]);
                self.normalize();
                i += take;
                mix_hist = 0x07ff; // 11 ones: one more mixed vector re-arms handoff
                continue;
            }

            let vbits = _mm512_loadu_si512(ptr.add(i) as *const _);
            let vexp = _mm512_and_si512(_mm512_srli_epi64::<52>(vbits), v_0x7ff);
            let vexp_m1 = _mm512_sub_epi64(vexp, v_one);
            let mask_norm = _mm512_cmplt_epu64_mask(vexp_m1, v_2046);

            if mask_norm != 0xff {
                if cur_limb != usize::MAX && acc_vecs > 0 {
                    self.flush_avx512_limb(cur_limb, acc_lo, acc_hi);
                    acc_lo = _mm512_setzero_si512();
                    acc_hi = _mm512_setzero_si512();
                    acc_vecs = 0;
                }
                cur_limb = usize::MAX;
                if overlap_dirty {
                    self.normalize();
                    overlap_dirty = false;
                    overlap_count = 0;
                }
                for k in 0..8 {
                    self.add(*ptr.add(i + k));
                }
                mix_hist <<= 1;
                needs_norm = self.pending > 0;
                i += 8;
                continue;
            }

            let vlimb = _mm512_srli_epi64::<5>(vexp_m1);
            let vlimb0 = _mm512_broadcastq_epi64(_mm512_castsi512_si128(vlimb));
            if _mm512_cmpeq_epi64_mask(vlimb, vlimb0) == 0xff {
                if overlap_dirty {
                    self.normalize();
                    needs_norm = false;
                    overlap_dirty = false;
                    overlap_count = 0;
                }
                saw_normal = true;
                let limb0 = _mm_cvtsi128_si64(_mm512_castsi512_si128(vlimb)) as usize;
                if cur_limb != usize::MAX && limb0 != cur_limb && acc_vecs > 0 {
                    self.flush_avx512_limb(cur_limb, acc_lo, acc_hi);
                    needs_norm = self.pending > 0;
                }
                mix_hist <<= 1;
                cur_limb = limb0;
                v_base_p1 = _mm512_set1_epi64(((limb0 << 5) + 1) as i64);
                v_span = _mm512_set1_epi64(if limb0 == 63 { 30 } else { 32 });
                let vshift = _mm512_sub_epi64(vexp, v_base_p1);
                let vrshift = _mm512_sub_epi64(v_32, vshift);
                let vmant = _mm512_or_si512(_mm512_and_si512(vbits, v_frac_mask), v_implicit);
                let vsign = _mm512_srai_epi64::<63>(vbits);
                let vsmant = _mm512_sub_epi64(_mm512_xor_si512(vmant, vsign), vsign);
                acc_lo = _mm512_and_si512(_mm512_sllv_epi64(vsmant, vshift), v_mask32);
                acc_hi = _mm512_srav_epi64(vsmant, vrshift);
                acc_vecs = 1;
                i += 8;
            } else {
                mix_hist = (mix_hist << 1) | 1;
                if !overlap_dirty {
                    if cur_limb != usize::MAX && acc_vecs > 0 {
                        self.flush_avx512_limb(cur_limb, acc_lo, acc_hi);
                        acc_lo = _mm512_setzero_si512();
                        acc_hi = _mm512_setzero_si512();
                        acc_vecs = 0;
                        needs_norm = self.pending > 0;
                    }
                    cur_limb = usize::MAX;
                    if needs_norm {
                        self.normalize();
                        needs_norm = false;
                    }
                    overlap_dirty = true;
                    overlap_count = 0;
                } else if overlap_count + 8 > OVERLAP_CHUNK {
                    self.normalize();
                    needs_norm = false;
                    overlap_count = 0;
                }
                saw_normal = true;
                overlap_count += 8;
                for k in 0..8 {
                    let b = (*ptr.add(i + k)).to_bits();
                    let e = (((b >> 52) & 0x7ff) as u32).wrapping_sub(1);
                    self.add_normal_2limb_unchecked(b, e);
                }
                i += 8;
            }
        }

        if cur_limb != usize::MAX && acc_vecs > 0 {
            self.flush_avx512_limb(cur_limb, acc_lo, acc_hi);
        }
        if saw_normal {
            self.flags |= FLAG_HAS_POS_ZERO_OR_NONZERO;
        }
        if overlap_dirty {
            self.normalize();
        }
        while i < len {
            self.add(*ptr.add(i));
            i += 1;
        }
        if self.pending >= NORMALIZE_INTERVAL {
            self.normalize();
        }
    }

    /// Accumulate a dot product slice pair `sum_i x[i] * y[i]` inside the fixed
    /// 67-limb `ReproAcc` window (`2^-1074` through `2^1069`).
    ///
    /// Exact for every product whose bits lie in that window, including `f64`
    /// overflow cancellation such as `f64::MAX * 2 - f64::MAX * 2`. Bits below
    /// `2^-1074` (for example `2^-1022 * 2^-53 = 2^-1075`) and bits at or above
    /// `2^1070` do not fit in this 552-byte layout. Use [`repro_dot`] for the
    /// full `2^-2148` lattice.
    #[inline]
    pub fn add_dot_slice(&mut self, x: &[f64], y: &[f64]) {
        let n = x.len().min(y.len());
        if n == 0 {
            return;
        }
        #[cfg(all(feature = "std", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512dq")
                && n >= 16
            {
                // Safety: runtime check confirmed AVX-512F and AVX-512DQ.
                unsafe { self.add_dot_slice_avx512(&x[..n], &y[..n]) };
                return;
            }
        }
        for i in 0..n {
            self.add_prod(x[i], y[i]);
        }
    }

    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    #[target_feature(enable = "avx512f,avx512dq")]
    #[allow(unsafe_op_in_unsafe_fn)]
    unsafe fn add_dot_slice_avx512(&mut self, x: &[f64], y: &[f64]) {
        use core::arch::x86_64::*;

        // Process in blocks of 4096 pairs -> 8192 exact terms fed into add_slice_avx512
        // from stack-resident L1 buffers (zero heap allocation, full same-limb AVX-512F speed!).
        const BLK: usize = 512;
        let mut p_buf = [0.0f64; BLK];
        let mut e_buf = [0.0f64; BLK];
        let v_0x7ff = _mm512_set1_epi64(0x7ff);
        let v_min_exp = _mm512_set1_epi64(54);
        let v_max_span = _mm512_set1_epi64(2047 - 54);
        let v_zero_pd = _mm512_setzero_pd();

        let n = x.len();
        let mut offset = 0usize;
        while offset < n {
            let chunk_n = (n - offset).min(BLK);
            let xp = x.as_ptr().add(offset);
            let yp = y.as_ptr().add(offset);
            let mut p_cnt = 0usize;
            let mut e_cnt = 0usize;
            let mut i = 0usize;

            while i + 8 <= chunk_n {
                let vx = _mm512_loadu_pd(xp.add(i));
                let vy = _mm512_loadu_pd(yp.add(i));
                let vp = _mm512_mul_pd(vx, vy);
                let vp_bits = _mm512_castpd_si512(vp);
                let vp_exp = _mm512_and_si512(_mm512_srli_epi64::<52>(vp_bits), v_0x7ff);
                // Safe exact two_prod_fma iff exp_bits(p) in [54, 2046] (neither
                // p nor e can underflow into subnormal rounding or overflow to Inf/NaN).
                let safe_mask =
                    _mm512_cmplt_epu64_mask(_mm512_sub_epi64(vp_exp, v_min_exp), v_max_span);
                if safe_mask == 0xff {
                    let ve = _mm512_fmsub_pd(vx, vy, vp);
                    _mm512_storeu_pd(p_buf.as_mut_ptr().add(p_cnt), vp);
                    p_cnt += 8;
                    if _mm512_cmp_pd_mask::<_CMP_NEQ_OQ>(ve, v_zero_pd) != 0 {
                        _mm512_storeu_pd(e_buf.as_mut_ptr().add(e_cnt), ve);
                        e_cnt += 8;
                    }
                } else {
                    for k in 0..8 {
                        self.add_prod(*xp.add(i + k), *yp.add(i + k));
                    }
                }
                i += 8;
            }
            if p_cnt > 0 {
                self.add_slice_avx512(&p_buf[..p_cnt]);
            }
            if e_cnt > 0 {
                self.add_slice_avx512(&e_buf[..e_cnt]);
            }
            while i < chunk_n {
                self.add_prod(*xp.add(i), *yp.add(i));
                i += 1;
            }
            offset += chunk_n;
        }
    }

    /// Accumulate the exact product `a * b` into this 552-byte superaccumulator.
    ///
    /// Finite products whose rounded biased exponent is inside `[54, 2046]`
    /// (and, without `std`, inside the Veltkamp-safe band) are split with
    /// [`two_prod_fma`] into `a * b = p + e` and deposited with [`Self::add`].
    /// That split is bit-exact: both terms are finite `binary64` values.
    ///
    /// Every other finite nonzero product is split as a signed integer mantissa
    /// (at most 106 bits) times a power of two and scattered into
    /// `bins[k] * 2^{32k - 1074}`. No `f64` multiply is performed, so a product
    /// that overflows `f64::MAX` or underflows the `binary64` subnormal range
    /// still contributes every bit that lands in the limb window. The window is
    /// bit `0` = `2^-1074` through bit `2143` = `2^1069` (`67 * 32` bits).
    /// `f64::MAX * 2` has MSB exponent `1024` and fits; the top limb's extra
    /// `i64` bits are carry slack for the `2^20` normalize cadence, not more
    /// exponent range.
    ///
    /// Bits strictly below `2^-1074` are truncated. `2^-1022 * 2^-53 = 2^-1075`
    /// therefore contributes nothing, and two copies do not reconstruct the
    /// smallest subnormal. Bits at or above `2^1070` do not fit either and are
    /// recorded as `+/-inf`, so cancellation of those products is not exact.
    /// Both cases need [`repro_dot`], which accumulates on the full `2^-2148`
    /// lattice and rounds once.
    #[inline]
    pub fn add_prod(&mut self, a: f64, b: f64) {
        if !a.is_finite() || !b.is_finite() || a == 0.0 || b == 0.0 {
            self.add(a * b);
            return;
        }
        if prod_split_is_exact(a, b) {
            let (p, e) = two_prod_fma(a, b);
            self.add(p);
            if e != 0.0 {
                self.add(e);
            }
            return;
        }
        self.add_prod_extreme(a, b);
    }

    /// Integer-mantissa deposit for a finite nonzero product outside the
    /// `two_prod_fma` band. See [`Self::add_prod`].
    #[cold]
    fn add_prod_extreme(&mut self, a: f64, b: f64) {
        let (na, ma, ea) = decode_f64(a);
        let (nb, mb, eb) = decode_f64(b);
        let prod = i128::from(ma) * i128::from(mb);
        let term = if na ^ nb { -prod } else { prod };
        self.add_dyadic_i128(term, ea + eb);
    }

    /// Add `term * 2^exp`, where `exp` is the exponent of the least significant
    /// bit of `term` (same convention as [`decode_f64`]).
    ///
    /// Bits below `2^-1074` are dropped. A term with any bit at or above
    /// `2^1070` sets the matching infinity flag and is not partially stored.
    #[cold]
    fn add_dyadic_i128(&mut self, term: i128, exp: i32) {
        if term == 0 {
            return;
        }
        let neg = term < 0;
        let mut mag = term.unsigned_abs();
        // Bit 0 of `mag` corresponds to absolute exponent `exp`.
        let mut bit = i64::from(exp) - i64::from(MIN_EXP);
        if bit < 0 {
            let drop = (-bit) as u32;
            if drop >= 128 {
                return;
            }
            mag >>= drop;
            if mag == 0 {
                return;
            }
            bit = 0;
        }
        let width = 128 - mag.leading_zeros();
        let msb = bit + i64::from(width) - 1;
        // Last stored bit is limb 66, bit 31: exponent 1069.
        const LAST_BIT: i64 = (REPRO_LIMBS as i64) * 32 - 1;
        if msb > LAST_BIT {
            self.flags |= if neg {
                FLAG_HAS_NEG_INF
            } else {
                FLAG_HAS_POS_INF
            };
            return;
        }

        let bit = bit as usize;
        let mut limb = bit >> 5;
        let align = bit & 31;
        if align != 0 {
            let low_bits = 32 - align;
            let mask = (1u128 << low_bits) - 1;
            let piece = (mag & mask) << align;
            let signed = if neg { -(piece as i64) } else { piece as i64 };
            debug_assert!(limb < REPRO_LIMBS);
            self.bins[limb] += signed;
            mag >>= low_bits;
            limb += 1;
        }
        while mag != 0 {
            debug_assert!(limb < REPRO_LIMBS);
            let piece = (mag as u32) as i64;
            self.bins[limb] += if neg { -piece } else { piece };
            mag >>= 32;
            limb += 1;
        }

        self.flags |= FLAG_HAS_POS_ZERO_OR_NONZERO;
        self.pending = self.pending.wrapping_add(1);
        if self.pending >= NORMALIZE_INTERVAL {
            self.normalize();
        }
    }

    /// Propagate signed carries across all 67 limbs so every limb lies in `[0, 2^32)`
    /// (except the top limb which carries the overall sign).
    pub fn normalize(&mut self) {
        let mut carry: i64 = 0;
        for limb in &mut self.bins[..REPRO_LIMBS - 1] {
            let v = *limb + carry;
            // Arithmetic right shift extracts floor(v / 2^32); remainder is in [0, 2^32 - 1].
            carry = v >> 32;
            *limb = v & 0xffff_ffff;
        }
        self.bins[REPRO_LIMBS - 1] += carry;
        self.pending = 0;
    }

    /// Associatively and commutatively merge `other` into `self`.
    ///
    /// Produces the exact same mathematical state regardless of merge order or
    /// reduction tree topology. NaNs are canonicalized to `0x7ff8_0000_0000_0000`
    /// so merges remain strictly commutative even across distinct NaN payloads.
    pub fn merge(&mut self, other: &Self) {
        self.flags |= other.flags;
        if (self.flags & FLAG_HAS_NAN) != 0 {
            self.nan_bits = CANONICAL_NAN_BITS;
        }

        // Normalize beforehand if combined pending counts could threaten i64 headroom.
        if (self.pending as u64) + (other.pending as u64) >= (NORMALIZE_INTERVAL as u64) {
            self.normalize();
        }
        for i in 0..REPRO_LIMBS {
            self.bins[i] += other.bins[i];
        }
        self.pending = self.pending.saturating_add(other.pending);
        if self.pending >= NORMALIZE_INTERVAL {
            self.normalize();
        }
    }

    /// Correctly round the exact superaccumulator value to IEEE 754 `binary64`
    /// (round-to-nearest-even).
    pub fn finalize(&self) -> f64 {
        if (self.flags & FLAG_HAS_NAN) != 0 {
            return f64::from_bits(CANONICAL_NAN_BITS);
        }
        let has_pos_inf = (self.flags & FLAG_HAS_POS_INF) != 0;
        let has_neg_inf = (self.flags & FLAG_HAS_NEG_INF) != 0;
        if has_pos_inf && has_neg_inf {
            return f64::from_bits(CANONICAL_NAN_BITS);
        }
        if has_pos_inf {
            return f64::INFINITY;
        }
        if has_neg_inf {
            return f64::NEG_INFINITY;
        }

        let mut work = *self;
        work.normalize();

        // Determine sign from top limb (all lower limbs are in [0, 2^32 - 1]).
        let negative = work.bins[REPRO_LIMBS - 1] < 0;

        // Compute exact magnitude in unsigned 32-bit limbs `mag[0..REPRO_LIMBS]`.
        let mut mag = [0u32; REPRO_LIMBS];
        let top_extra: u64 = if !negative {
            for (dst, &src) in mag[..REPRO_LIMBS - 1]
                .iter_mut()
                .zip(work.bins[..REPRO_LIMBS - 1].iter())
            {
                *dst = src as u32;
            }
            let top = work.bins[REPRO_LIMBS - 1] as u64;
            mag[REPRO_LIMBS - 1] = (top & 0xffff_ffff) as u32;
            top >> 32
        } else {
            // Two's complement negation of the signed multi-limb integer.
            let mut borrow: i64 = 0;
            // `i` indexes both the signed bins and the unsigned magnitude.
            #[allow(clippy::needless_range_loop)]
            for i in 0..REPRO_LIMBS - 1 {
                let v = -work.bins[i] - borrow;
                if v < 0 {
                    // v is in [-2^32, -1]; add 2^32 and borrow 1
                    mag[i] = (v + (1i64 << 32)) as u32;
                    borrow = 1;
                } else {
                    mag[i] = v as u32;
                    borrow = 0;
                }
            }
            let top = (-work.bins[REPRO_LIMBS - 1] - borrow) as u64;
            mag[REPRO_LIMBS - 1] = (top & 0xffff_ffff) as u32;
            top >> 32
        };

        // Find the most significant bit of the exact magnitude.
        if top_extra > 0 {
            // Magnitude >= 2^(67*32 - 1074) = 2^1070 >> f64::MAX (~2^1024) -> overflow.
            return if negative {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }

        let mut msb_limb = None;
        for i in (0..REPRO_LIMBS).rev() {
            if mag[i] != 0 {
                msb_limb = Some(i);
                break;
            }
        }
        let Some(hi_idx) = msb_limb else {
            // Exact mathematical zero: preserve -0.0 iff every input was -0.0.
            let only_neg_zero = (self.flags & FLAG_HAS_NEG_ZERO) != 0
                && (self.flags & FLAG_HAS_POS_ZERO_OR_NONZERO) == 0;
            return if only_neg_zero { -0.0 } else { 0.0 };
        };

        let bit_in_limb = 31 - mag[hi_idx].leading_zeros() as usize;
        // Exact bit index from LSB (bit 0 corresponds to 2^{-1074}).
        let msb_bit = hi_idx * 32 + bit_in_limb;
        // True unbiased exponent of the MSB: e_msb = msb_bit - 1074.
        let e_msb = (msb_bit as i32) + MIN_EXP;

        if e_msb > 1023 {
            return if negative {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }

        // Helper to read bit `k` (0-indexed from LSB = 2^{-1074}) of `mag`.
        let get_bit = |k: usize| -> u64 {
            let l = k >> 5;
            let b = k & 31;
            if l < REPRO_LIMBS {
                ((mag[l] >> b) & 1) as u64
            } else {
                0
            }
        };

        // Helper to check if any bit strictly below `k` is nonzero (sticky bit).
        let has_sticky_below = |k: usize| -> bool {
            if k == 0 {
                return false;
            }
            let l = k >> 5;
            let b = k & 31;
            if b > 0 && (mag[l] & ((1u32 << b) - 1)) != 0 {
                return true;
            }
            for &word in &mag[..l] {
                if word != 0 {
                    return true;
                }
            }
            false
        };

        let sign_bit = if negative { 1u64 << 63 } else { 0u64 };

        if e_msb < -1022 {
            // Subnormal result (or rounds up to smallest normal 2^{-1022}).
            // Subnormal LSB is bit 0 (2^{-1074}), so bits 0..52 are exact with zero rounding!
            let mut frac: u64 = 0;
            let lo_w = mag[0] as u64;
            let hi_w = (mag[1] as u64) & ((1u64 << 20) - 1);
            frac |= lo_w | (hi_w << 32);
            // Note: because e_msb < -1022, msb_bit < 52, so frac < 2^52 and there are no
            // fractional bits below 2^{-1074}.
            return f64::from_bits(sign_bit | frac);
        }

        // Normal result: top 53 bits are bits [msb_bit - 52 ..= msb_bit].
        // Extract across at most 3 consecutive 32-bit limbs in O(1) instructions.
        let lsb_bit = msb_bit - 52;
        let l0 = lsb_bit >> 5;
        let s = (lsb_bit & 31) as u32;
        let w0 = mag[l0] as u64;
        let w1 = if l0 + 1 < REPRO_LIMBS {
            mag[l0 + 1] as u64
        } else {
            0
        };
        let w2 = if s > 11 && l0 + 2 < REPRO_LIMBS {
            mag[l0 + 2] as u64
        } else {
            0
        };
        let mut sig = ((w0 >> s) | (w1 << (32 - s)) | if s > 11 { w2 << (64 - s) } else { 0 })
            & ((1u64 << 53) - 1);

        // Round-to-nearest-even using guard bit (lsb_bit - 1) and sticky bits (< lsb_bit - 1).
        if lsb_bit > 0 {
            let guard = get_bit(lsb_bit - 1);
            let sticky = has_sticky_below(lsb_bit - 1);
            if guard == 1 && (sticky || (sig & 1) == 1) {
                sig += 1;
            }
        }

        let mut biased_exp = (e_msb + 1023) as u64;
        if sig == (1u64 << 53) {
            // Significand carried into 2^53: renormalize exponent.
            sig >>= 1;
            biased_exp += 1;
            if biased_exp >= 0x7ff {
                return if negative {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                };
            }
        }

        let frac = sig & ((1u64 << 52) - 1);
        f64::from_bits(sign_bit | (biased_exp << 52) | frac)
    }
}

/// Compact 9-limb window fast path for small slices (`2 <= xs.len() <= 32`).
///
/// Covers any set of finite normals (plus signed zeros) whose exponents span at
/// most 5 radix-`2^32` buckets (a dynamic range of `2^160 ~ 1.46e48`, which
/// includes essentially all molecular-dynamics reductions such as Steinhardt
/// `q_l` and CHILL+). Uses 72 bytes on the stack instead of zeroing, copying,
/// and normalizing the full 67-limb (552-byte) `ReproAcc`, while producing the
/// exact same IEEE 754 `binary64` bit pattern. Returns `None` to fall back to
/// `ReproAcc` when specials, subnormals, or > `2^160` exponent spans appear.
#[inline]
fn repro_sum_small_window(xs: &[f64]) -> Option<f64> {
    const WIN: usize = 9;
    let mut min_limb = usize::MAX;
    let mut max_limb = 0usize;
    let mut saw_pos_zero_or_nonzero = false;
    let mut saw_neg_zero = false;

    for &x in xs {
        let bits = x.to_bits();
        let exp_bits = ((bits >> 52) & 0x7ff) as u32;
        let exp_m1 = exp_bits.wrapping_sub(1);
        if exp_m1 < 2046 {
            saw_pos_zero_or_nonzero = true;
            let limb = (exp_m1 >> 5) as usize;
            if limb < min_limb {
                min_limb = limb;
            }
            if limb > max_limb {
                max_limb = limb;
            }
        } else if (bits & 0x7fff_ffff_ffff_ffff) == 0 {
            if (bits >> 63) != 0 {
                saw_neg_zero = true;
            } else {
                saw_pos_zero_or_nonzero = true;
            }
        } else {
            // NaN, Inf, or subnormal -> use full ReproAcc.
            return None;
        }
    }

    if min_limb == usize::MAX {
        // Every element was +/-0.0.
        return Some(if saw_neg_zero && !saw_pos_zero_or_nonzero {
            -0.0
        } else {
            0.0
        });
    }

    if max_limb - min_limb > WIN - 4 {
        return None;
    }

    let base = min_limb;
    let mut bins = [0i64; WIN];
    for &x in xs {
        let bits = x.to_bits();
        let exp_m1 = (((bits >> 52) & 0x7ff) as u32).wrapping_sub(1);
        if exp_m1 >= 2046 {
            continue; // +/-0.0
        }
        let rel = ((exp_m1 >> 5) as usize) - base;
        let shift = exp_m1 & 31;
        let mant = (1u64 << 52) | (bits & 0x000f_ffff_ffff_ffff);
        let lo = (mant << shift) & 0xffff_ffff;
        let upper = mant >> (32 - shift);
        let mid = upper & 0xffff_ffff;
        let hi = upper >> 32;
        let sign_mask = (bits as i64) >> 63;
        bins[rel] += ((lo as i64) ^ sign_mask) - sign_mask;
        bins[rel + 1] += ((mid as i64) ^ sign_mask) - sign_mask;
        bins[rel + 2] += ((hi as i64) ^ sign_mask) - sign_mask;
    }

    // Carry normalization across the 9 active limbs.
    let mut carry: i64 = 0;
    for limb in &mut bins[..WIN - 1] {
        let v = *limb + carry;
        carry = v >> 32;
        *limb = v & 0xffff_ffff;
    }
    bins[WIN - 1] += carry;

    let negative = bins[WIN - 1] < 0;
    let mut mag = [0u32; WIN];
    let top_extra: u64 = if !negative {
        for i in 0..WIN - 1 {
            mag[i] = bins[i] as u32;
        }
        let top = bins[WIN - 1] as u64;
        mag[WIN - 1] = (top & 0xffff_ffff) as u32;
        top >> 32
    } else {
        let mut borrow: i64 = 0;
        for i in 0..WIN - 1 {
            let v = -bins[i] - borrow;
            if v < 0 {
                mag[i] = (v + (1i64 << 32)) as u32;
                borrow = 1;
            } else {
                mag[i] = v as u32;
                borrow = 0;
            }
        }
        let top = (-bins[WIN - 1] - borrow) as u64;
        mag[WIN - 1] = (top & 0xffff_ffff) as u32;
        top >> 32
    };

    if top_extra > 0 {
        let e_top = ((base + WIN) * 32) as i32 + MIN_EXP;
        if e_top > 1023 {
            return Some(if negative {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            });
        }
        // top_extra != 0 only if magnitude carried past limb WIN-1; fall back
        // to full ReproAcc (cannot happen for xs.len() <= 32 anyway since
        // bins[WIN-1] <= 32).
        return None;
    }

    let mut hi_idx = WIN;
    for i in (0..WIN).rev() {
        if mag[i] != 0 {
            hi_idx = i;
            break;
        }
    }
    if hi_idx == WIN {
        return Some(0.0);
    }

    let bit_in_limb = 31 - mag[hi_idx].leading_zeros() as usize;
    let local_msb = hi_idx * 32 + bit_in_limb;
    let msb_bit = base * 32 + local_msb;
    let e_msb = (msb_bit as i32) + MIN_EXP;

    if e_msb > 1023 {
        return Some(if negative {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        });
    }

    let sign_bit = if negative { 1u64 << 63 } else { 0u64 };

    if e_msb < -1022 {
        // Subnormal exact representation (bits 0..52 from absolute bit 0).
        let frac = if base == 0 {
            (mag[0] as u64) | (((mag[1] as u64) & ((1u64 << 20) - 1)) << 32)
        } else {
            // base == 1, msb_bit < 52 -> bits 32..51 live in mag[0]
            ((mag[0] as u64) & ((1u64 << 20) - 1)) << 32
        };
        return Some(f64::from_bits(sign_bit | frac));
    }

    let lsb_bit = msb_bit - 52;
    let abs_base_bit = base * 32;
    if lsb_bit < abs_base_bit {
        // Nonzero bits below `base` are all zero by construction; extract
        // shifted left by `abs_base_bit - lsb_bit`.
        let zero_pad = (abs_base_bit - lsb_bit) as u32;
        let w0 = mag[0] as u64;
        let w1 = mag[1] as u64;
        let mut sig = ((w0 << zero_pad)
            | if zero_pad < 32 {
                w1 << (32 + zero_pad)
            } else {
                0
            })
            & ((1u64 << 53) - 1);
        // No guard or sticky bits below abs_base_bit since all lower limbs are 0.
        let mut biased_exp = (e_msb + 1023) as u64;
        if sig == (1u64 << 53) {
            sig >>= 1;
            biased_exp += 1;
        }
        let frac = sig & ((1u64 << 52) - 1);
        return Some(f64::from_bits(sign_bit | (biased_exp << 52) | frac));
    }

    let local_lsb = lsb_bit - abs_base_bit;
    let l0 = local_lsb >> 5;
    let s = (local_lsb & 31) as u32;
    let w0 = mag[l0] as u64;
    let w1 = if l0 + 1 < WIN { mag[l0 + 1] as u64 } else { 0 };
    let w2 = if s > 11 && l0 + 2 < WIN {
        mag[l0 + 2] as u64
    } else {
        0
    };
    let mut sig = ((w0 >> s) | (w1 << (32 - s)) | if s > 11 { w2 << (64 - s) } else { 0 })
        & ((1u64 << 53) - 1);

    if local_lsb > 0 {
        let gbit = local_lsb - 1;
        let gl = gbit >> 5;
        let gb = gbit & 31;
        let guard = ((mag[gl] >> gb) & 1) as u64;
        if guard == 1 {
            let mut sticky = gb > 0 && (mag[gl] & ((1u32 << gb) - 1)) != 0;
            if !sticky {
                for &word in &mag[..gl] {
                    if word != 0 {
                        sticky = true;
                        break;
                    }
                }
            }
            if sticky || (sig & 1) == 1 {
                sig += 1;
            }
        }
    }

    let mut biased_exp = (e_msb + 1023) as u64;
    if sig == (1u64 << 53) {
        sig >>= 1;
        biased_exp += 1;
        if biased_exp >= 0x7ff {
            return Some(if negative {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            });
        }
    }

    let frac = sig & ((1u64 << 52) - 1);
    Some(f64::from_bits(sign_bit | (biased_exp << 52) | frac))
}

/// Bit-exact, rank-invariant reproducible summation of `xs`.
///
/// Guarantees identical IEEE 754 `binary64` bits for every permutation of `xs`
/// and every parallel/MPI partition of `xs`. Any NaN input produces the
/// canonical quiet NaN (`0x7ff8_0000_0000_0000`).
#[inline]
pub fn repro_sum(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    if xs.len() == 1 {
        return if xs[0].is_nan() {
            f64::from_bits(CANONICAL_NAN_BITS)
        } else {
            xs[0]
        };
    }
    if xs.len() <= 32
        && let Some(v) = repro_sum_small_window(xs)
    {
        return v;
    }
    let mut acc = ReproAcc::new();
    acc.add_slice(xs);
    acc.finalize()
}

/// Accumulate a single product `a * b` into `(acc, ext)` with zero rounding
/// loss across the entire finite `binary64` exponent range (`2^-2148` to
/// `2^2048`). Ordinary products (`exp_bits(a * b) in [54, 2046]`) stay on the
/// fast `ReproAcc` path; only rare underflow/overflow-prone finite products
/// allocate the lazy full-exponent accumulator.
#[inline]
fn add_dot_pair_exact(
    acc: &mut ReproAcc,
    ext: &mut Option<alloc::boxed::Box<[u64; FULL_LIMBS]>>,
    a: f64,
    b: f64,
) {
    if !a.is_finite() || !b.is_finite() || a == 0.0 || b == 0.0 {
        acc.add(a * b);
        return;
    }
    let p = a * b;
    let p_exp = ((p.to_bits() >> 52) & 0x7ff) as u32;
    #[cfg(feature = "std")]
    let fast_ok = p_exp.wrapping_sub(54) < (2047 - 54);
    #[cfg(not(feature = "std"))]
    let fast_ok = {
        // Under `no_std`, `two_prod_fma` delegates to Veltkamp-Dekker
        // `two_prod`, whose `(2^27 + 1)` split overflows above biased exponent
        // 2018 and whose `ah * bh` term can overflow for `p_exp >= 2044`.
        let a_exp = ((a.to_bits() >> 52) & 0x7ff) as u32;
        let b_exp = ((b.to_bits() >> 52) & 0x7ff) as u32;
        p_exp.wrapping_sub(54) < (2044 - 54)
            && a_exp.wrapping_sub(1) < 2018
            && b_exp.wrapping_sub(1) < 2018
    };
    if fast_ok {
        let (p, e) = two_prod_fma(a, b);
        acc.add(p);
        if e != 0.0 {
            acc.add(e);
        }
        return;
    }
    // Rare extreme-exponent finite nonzero product: accumulate exact
    // 106-bit signed integer mantissa product at lattice exponent FULL_BASE (-2148).
    acc.flags |= FLAG_HAS_POS_ZERO_OR_NONZERO;
    let (na, ma, ea) = decode_f64(a);
    let (nb, mb, eb) = decode_f64(b);
    let prod = i128::from(ma) * i128::from(mb);
    let term = if na ^ nb { -prod } else { prod };
    let shift = (ea + eb - FULL_BASE) as usize;
    let buf = ext.get_or_insert_with(|| alloc::boxed::Box::new([0u64; FULL_LIMBS]));
    add_shifted(buf, term, shift);
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512dq")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn repro_dot_avx512(
    acc: &mut ReproAcc,
    ext: &mut Option<alloc::boxed::Box<[u64; FULL_LIMBS]>>,
    x: &[f64],
    y: &[f64],
) {
    use core::arch::x86_64::*;

    const BLK: usize = 512;
    let mut p_buf = [0.0f64; BLK];
    let mut e_buf = [0.0f64; BLK];
    let v_0x7ff = _mm512_set1_epi64(0x7ff);
    let v_min_exp = _mm512_set1_epi64(54);
    let v_max_span = _mm512_set1_epi64(2047 - 54);
    let v_zero_pd = _mm512_setzero_pd();

    let n = x.len();
    let mut offset = 0usize;
    while offset < n {
        let chunk_n = (n - offset).min(BLK);
        let xp = x.as_ptr().add(offset);
        let yp = y.as_ptr().add(offset);
        let mut p_cnt = 0usize;
        let mut e_cnt = 0usize;
        let mut i = 0usize;

        while i + 8 <= chunk_n {
            let vx = _mm512_loadu_pd(xp.add(i));
            let vy = _mm512_loadu_pd(yp.add(i));
            let vp = _mm512_mul_pd(vx, vy);
            let vp_bits = _mm512_castpd_si512(vp);
            let vp_exp = _mm512_and_si512(_mm512_srli_epi64::<52>(vp_bits), v_0x7ff);
            let safe_mask =
                _mm512_cmplt_epu64_mask(_mm512_sub_epi64(vp_exp, v_min_exp), v_max_span);
            if safe_mask == 0xff {
                let ve = _mm512_fmsub_pd(vx, vy, vp);
                _mm512_storeu_pd(p_buf.as_mut_ptr().add(p_cnt), vp);
                p_cnt += 8;
                if _mm512_cmp_pd_mask::<_CMP_NEQ_OQ>(ve, v_zero_pd) != 0 {
                    _mm512_storeu_pd(e_buf.as_mut_ptr().add(e_cnt), ve);
                    e_cnt += 8;
                }
            } else {
                for k in 0..8 {
                    add_dot_pair_exact(acc, ext, *xp.add(i + k), *yp.add(i + k));
                }
            }
            i += 8;
        }
        if p_cnt > 0 {
            acc.add_slice_avx512(&p_buf[..p_cnt]);
        }
        if e_cnt > 0 {
            acc.add_slice_avx512(&e_buf[..e_cnt]);
        }
        while i < chunk_n {
            add_dot_pair_exact(acc, ext, *xp.add(i), *yp.add(i));
            i += 1;
        }
        offset += chunk_n;
    }
}

/// Bit-exact, rank-invariant reproducible dot product of `x` and `y`.
///
/// Exact across the full finite `binary64` exponent range (including subnormal
/// product accumulation such as `2^-1022 * 2^-53` and overflow cancellation
/// such as `f64::MAX * 2 - f64::MAX * 2 + f64::MAX`), rounding once to
/// nearest-even. Ordinary products execute on the fast SIMD `ReproAcc` path
/// with zero heap allocation; rare extreme-exponent products use a lazy exact
/// base-`2^-2148` accumulator merged before final rounding. Any NaN produces
/// the canonical quiet NaN (`0x7ff8_0000_0000_0000`).
#[inline]
pub fn repro_dot(x: &[f64], y: &[f64]) -> f64 {
    debug_assert_eq!(x.len(), y.len());
    let n = x.len().min(y.len());
    if n == 0 {
        return 0.0;
    }
    let mut acc = ReproAcc::new();
    let mut ext: Option<alloc::boxed::Box<[u64; FULL_LIMBS]>> = None;

    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    let dispatched = if std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512dq")
        && n >= 8
    {
        // Safety: runtime check confirmed AVX-512F and AVX-512DQ.
        unsafe { repro_dot_avx512(&mut acc, &mut ext, &x[..n], &y[..n]) };
        true
    } else {
        false
    };
    #[cfg(not(all(feature = "std", target_arch = "x86_64")))]
    let dispatched = false;

    if !dispatched {
        for i in 0..n {
            add_dot_pair_exact(&mut acc, &mut ext, x[i], y[i]);
        }
    }

    if let Some(mut full) = ext {
        if (acc.flags & FLAG_HAS_NAN) != 0 {
            return f64::from_bits(CANONICAL_NAN_BITS);
        }
        let has_pos_inf = (acc.flags & FLAG_HAS_POS_INF) != 0;
        let has_neg_inf = (acc.flags & FLAG_HAS_NEG_INF) != 0;
        if has_pos_inf && has_neg_inf {
            return f64::from_bits(CANONICAL_NAN_BITS);
        }
        if has_pos_inf {
            return f64::INFINITY;
        }
        if has_neg_inf {
            return f64::NEG_INFINITY;
        }
        acc.normalize();
        // ReproAcc limb `idx` starts at bit exponent `MIN_EXP + 32 * idx = -1074 + 32 * idx`,
        // which is offset `1074 + 32 * idx` above `FULL_BASE = -2148`.
        for (idx, &limb) in acc.bins.iter().enumerate() {
            if limb != 0 {
                add_shifted(&mut full, i128::from(limb), 1074 + idx * 32);
            }
        }
        return round_signed(*full, FULL_BASE);
    }

    acc.finalize()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cert::{exact_dot_f64, exact_sum_f64};

    #[test]
    fn repro_sum_catastrophic_cancellation_exact() {
        let xs = [1e100, 1.0, -1e100, 1e-100, -1.0, 2.0e-100];
        let got = repro_sum(&xs);
        let exact = exact_sum_f64(&xs);
        assert_eq!(got.to_bits(), exact.to_bits());
        assert_eq!(got, 3.0e-100);
    }

    #[test]
    fn repro_acc_rank_and_topology_invariance() {
        // Ill-conditioned alternating multi-scale series where plain f64 & even
        // non-associative parallel trees vary wildly with rank count P.
        let mut xs = alloc::vec::Vec::with_capacity(4096);
        for i in 0..4096usize {
            let phase = (i % 7) as i32;
            let v = match phase {
                0 => 1e16 + (i as f64) * 1e-3,
                1 => -1e16,
                2 => 1e-16 * ((i as f64) + 1.0),
                3 => 3.141592653589793e8,
                4 => -3.141592653589793e8,
                5 => 2.718281828459045e-9 * ((i as f64) + 0.5),
                _ => -1.4142135623730951e-9 * ((i as f64) + 0.25),
            };
            xs.push(v);
        }

        let reference = exact_sum_f64(&xs);
        assert_eq!(repro_sum(&xs).to_bits(), reference.to_bits());

        // Simulate MPI / OpenMP reduction across P = 1, 2, 3, 4, 7, 8, 16, 32 ranks
        // with BOTH linear left-fold and binary-tree merge topologies.
        for &p in &[1usize, 2, 3, 4, 7, 8, 16, 32] {
            let chunk = xs.len().div_ceil(p);
            let mut partials: alloc::vec::Vec<ReproAcc> = xs
                .chunks(chunk)
                .map(|c| {
                    let mut a = ReproAcc::new();
                    a.add_slice(c);
                    a
                })
                .collect();

            // Reverse-order linear merge
            let mut lin = ReproAcc::new();
            for acc in partials.iter().rev() {
                lin.merge(acc);
            }
            assert_eq!(
                lin.finalize().to_bits(),
                reference.to_bits(),
                "linear reverse merge mismatch for P={p}"
            );

            // Binary-tree merge
            while partials.len() > 1 {
                let mut next = alloc::vec::Vec::new();
                let mut i = 0;
                while i + 1 < partials.len() {
                    let mut a = partials[i];
                    a.merge(&partials[i + 1]);
                    next.push(a);
                    i += 2;
                }
                if i < partials.len() {
                    next.push(partials[i]);
                }
                partials = next;
            }
            assert_eq!(
                partials[0].finalize().to_bits(),
                reference.to_bits(),
                "binary tree merge mismatch for P={p}"
            );
        }
    }

    #[test]
    fn repro_subnormals_and_specials() {
        let tiny = f64::from_bits(1); // 2^{-1074}
        assert_eq!(
            repro_sum(&[tiny, tiny, tiny]).to_bits(),
            (3.0 * tiny).to_bits()
        );
        assert_eq!(repro_sum(&[-0.0, -0.0]).to_bits(), (-0.0f64).to_bits());
        assert_eq!(repro_sum(&[-0.0, 0.0]).to_bits(), (0.0f64).to_bits());
        assert!(repro_sum(&[f64::INFINITY, f64::NEG_INFINITY]).is_nan());
        assert_eq!(repro_sum(&[f64::MAX, f64::MAX]), f64::INFINITY);
        assert_eq!(repro_sum(&[f64::MAX, -f64::MAX, 42.0]), 42.0);
    }

    #[test]
    fn repro_dot_matches_exact_oracle() {
        let x = [1e15, 1.0, -1e15, 2.5, 1e-12];
        let y = [1.0, 3.0, 1.0, -1.0, 4.0];
        assert_eq!(repro_dot(&x, &y).to_bits(), exact_dot_f64(&x, &y).to_bits());
    }

    #[test]
    fn repro_dot_subnormal_underflow_and_overflow_cancellation() {
        let tiny = f64::from_bits(1); // 2^-1074
        let a_under = [f64::from_bits(1u64 << 52); 2]; // 2^-1022
        let b_under = [2.0f64.powi(-53); 2];
        assert_eq!(repro_dot(&a_under, &b_under).to_bits(), tiny.to_bits());
        assert_eq!(
            repro_dot(&a_under, &b_under).to_bits(),
            exact_dot_f64(&a_under, &b_under).to_bits()
        );

        let a_over = [f64::MAX, f64::MAX, f64::MAX];
        let b_over = [2.0, -2.0, 1.0];
        assert_eq!(repro_dot(&a_over, &b_over).to_bits(), f64::MAX.to_bits());
        assert_eq!(
            repro_dot(&a_over, &b_over).to_bits(),
            exact_dot_f64(&a_over, &b_over).to_bits()
        );

        // Exercise AVX-512 path (n >= 16) with mixed normal + extreme overflow/underflow terms.
        let mut x = alloc::vec![1.0; 24];
        let mut y = alloc::vec![0.0; 24];
        x[0] = f64::MAX;
        y[0] = 2.0;
        x[9] = f64::MAX;
        y[9] = -2.0;
        x[17] = f64::from_bits(1u64 << 52);
        y[17] = 2.0f64.powi(-53);
        x[23] = f64::from_bits(1u64 << 52);
        y[23] = 2.0f64.powi(-53);
        assert_eq!(repro_dot(&x, &y).to_bits(), tiny.to_bits());
        assert_eq!(repro_dot(&x, &y).to_bits(), exact_dot_f64(&x, &y).to_bits());
    }

    #[test]
    fn repro_dot_full_exponent_250_cases() {
        let mut state: u64 = 0x517c_c1b7_2722_0a95;
        let mut next_finite = || -> f64 {
            loop {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let v = f64::from_bits(state);
                if v.is_finite() {
                    return v;
                }
            }
        };
        for case in 0..250usize {
            let n = if case < 200 { 20 } else { 40 };
            let xs: alloc::vec::Vec<f64> = (0..n).map(|_| next_finite()).collect();
            let ys: alloc::vec::Vec<f64> = (0..n).map(|_| next_finite()).collect();
            let got = repro_dot(&xs, &ys);
            let want = exact_dot_f64(&xs, &ys);
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "case {case} (n={n}): got {got:e} want {want:e}"
            );
            let xs_rev: alloc::vec::Vec<f64> = xs.iter().copied().rev().collect();
            let ys_rev: alloc::vec::Vec<f64> = ys.iter().copied().rev().collect();
            assert_eq!(repro_dot(&xs_rev, &ys_rev).to_bits(), want.to_bits());
        }
    }

    #[test]
    fn repro_nan_payload_is_canonical_and_order_independent() {
        let nan_a = f64::from_bits(0x7ff8_0000_0000_0001);
        let nan_b = f64::from_bits(0x7ff8_0000_0000_0002);
        let s_ab = repro_sum(&[nan_a, 1.0, nan_b]);
        let s_ba = repro_sum(&[nan_b, 1.0, nan_a]);
        assert_eq!(s_ab.to_bits(), CANONICAL_NAN_BITS);
        assert_eq!(s_ba.to_bits(), CANONICAL_NAN_BITS);
        assert_eq!(repro_sum(&[nan_a]).to_bits(), CANONICAL_NAN_BITS);

        let mut a1 = ReproAcc::new();
        a1.add(nan_a);
        let mut a2 = ReproAcc::new();
        a2.add(nan_b);
        let mut m1 = a1;
        m1.merge(&a2);
        let mut m2 = a2;
        m2.merge(&a1);
        assert_eq!(m1.finalize().to_bits(), CANONICAL_NAN_BITS);
        assert_eq!(m2.finalize().to_bits(), CANONICAL_NAN_BITS);
        assert_eq!(m1.nan_bits, m2.nan_bits);

        let d_ab = repro_dot(&[nan_a, 1.0, nan_b], &[1.0, 2.0, 3.0]);
        let d_ba = repro_dot(&[nan_b, 1.0, nan_a], &[3.0, 2.0, 1.0]);
        assert_eq!(d_ab.to_bits(), CANONICAL_NAN_BITS);
        assert_eq!(d_ba.to_bits(), CANONICAL_NAN_BITS);
    }

    #[test]
    fn repro_sum_wide_exponent_mixed_matches_exact_oracle() {
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut xs = alloc::vec::Vec::with_capacity(4096);
        for _ in 0..4096 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let sign = (state >> 63) << 63;
            let exp = ((state >> 52) % 2046) + 1;
            let frac = state & 0x000f_ffff_ffff_ffff;
            xs.push(f64::from_bits(sign | (exp << 52) | frac));
        }
        let got = repro_sum(&xs);
        let want = exact_sum_f64(&xs);
        assert_eq!(got.to_bits(), want.to_bits());
        let rev: alloc::vec::Vec<f64> = xs.iter().copied().rev().collect();
        assert_eq!(repro_sum(&rev).to_bits(), want.to_bits());
    }

    #[test]
    fn repro_sum_large_buckets_overflow_subnormals_and_specials() {
        // Trigger multiple 2047-hit bucket flushes on max-magnitude normals plus cancellation.
        let mut xs = alloc::vec::Vec::with_capacity(6000);
        for _ in 0..2500 {
            xs.push(f64::MAX);
            xs.push(-f64::MAX);
        }
        xs.push(f64::from_bits(1)); // subnormal 2^-1074
        xs.push(f64::from_bits(1));
        xs.resize(xs.len() + 998, 0.0);
        let got = repro_sum(&xs);
        let want = exact_sum_f64(&xs);
        assert_eq!(got.to_bits(), want.to_bits());
        assert_eq!(got.to_bits(), f64::from_bits(2).to_bits());

        // All -0.0 across >= 4096 entries must preserve -0.0.
        let neg_zeros = alloc::vec![-0.0f64; 5000];
        assert_eq!(repro_sum(&neg_zeros).to_bits(), (-0.0f64).to_bits());

        // Distinct NaN payloads in >= 4096 entries must canonicalize deterministically.
        let mut with_nan = alloc::vec![1.0f64; 5000];
        with_nan[100] = f64::from_bits(0x7ff8_0000_0000_0042);
        with_nan[4900] = f64::from_bits(0x7ff8_0000_0000_0099);
        assert_eq!(repro_sum(&with_nan).to_bits(), CANONICAL_NAN_BITS);

        // 8192-element full-exponent random mix with pre-existing ReproAcc state.
        let mut state: u64 = 0xd1b5_4a32_d192_ed03;
        let mut wide = alloc::vec::Vec::with_capacity(8192);
        for _ in 0..8192 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let sign = (state >> 63) << 63;
            let exp = ((state >> 52) % 2046) + 1;
            let frac = state & 0x000f_ffff_ffff_ffff;
            wide.push(f64::from_bits(sign | (exp << 52) | frac));
        }
        let mut acc_large = ReproAcc::new();
        acc_large.add(42.5);
        acc_large.add_slice(&wide);

        let mut acc_scalar = ReproAcc::new();
        acc_scalar.add(42.5);
        acc_scalar.add_slice_scalar(&wide);
        assert_eq!(
            acc_large.finalize().to_bits(),
            acc_scalar.finalize().to_bits()
        );
    }

    #[test]
    fn repro_acc_size_is_552_bytes() {
        assert_eq!(core::mem::size_of::<ReproAcc>(), 552);
    }

    fn pow2(exp: i32) -> f64 {
        f64::from_bits(((exp + 1023) as u64) << 52)
    }

    /// Full-fraction normal at unbiased exponent `exp` (just below `2^{exp+1}`).
    fn full_mant(exp: i32) -> f64 {
        f64::from_bits((((exp + 1023) as u64) << 52) | ((1u64 << 52) - 1))
    }

    #[test]
    fn repro_add_prod_normal_matches_exact_dot() {
        let x = [
            1.0 + f64::from_bits(((-52i32 + 1023) as u64) << 52),
            -3.5,
            1e-8,
            2.25,
        ];
        let y = [
            1.0 + f64::from_bits(((-52i32 + 1023) as u64) << 52),
            0.125,
            -1e8,
            4.0,
        ];
        let mut acc = ReproAcc::new();
        for i in 0..x.len() {
            acc.add_prod(x[i], y[i]);
        }
        assert_eq!(acc.finalize().to_bits(), exact_dot_f64(&x, &y).to_bits());
    }

    #[test]
    fn repro_add_prod_overflow_cancellation_matches_exact_dot() {
        // `f64::MAX * 2` overflows binary64 (MSB exponent 1024) but fits in the
        // limb window, whose top bit is 2^1069.
        let x = [f64::MAX, f64::MAX, f64::MAX];
        let y = [2.0, -2.0, 1.0];
        let mut acc = ReproAcc::new();
        for i in 0..x.len() {
            acc.add_prod(x[i], y[i]);
        }
        assert_eq!(acc.finalize().to_bits(), f64::MAX.to_bits());
        assert_eq!(acc.finalize().to_bits(), exact_dot_f64(&x, &y).to_bits());

        let mut left = ReproAcc::new();
        left.add_prod(f64::MAX, 2.0);
        let mut right = ReproAcc::new();
        right.add_prod(f64::MAX, -2.0);
        right.add_prod(f64::MAX, 1.0);
        left.merge(&right);
        assert_eq!(left.finalize().to_bits(), f64::MAX.to_bits());

        let mut alone = ReproAcc::new();
        alone.add_prod(f64::MAX, 2.0);
        assert_eq!(alone.finalize(), f64::INFINITY);
    }

    #[test]
    fn repro_add_prod_full_mantissa_inside_window_cancels() {
        // MSB exponent 1061 <= 1069, and the f64 product overflows.
        let a = full_mant(530);
        let x = [a, a, 3.0];
        let y = [a, -a, 1.0];
        let mut acc = ReproAcc::new();
        for i in 0..x.len() {
            acc.add_prod(x[i], y[i]);
        }
        assert_eq!(acc.finalize().to_bits(), exact_dot_f64(&x, &y).to_bits());
        assert_eq!(acc.finalize(), 3.0);
    }

    #[test]
    fn repro_add_prod_top_of_window_cancels_above_window_is_inf() {
        // 2^512 * 2^557 = 2^1069, the highest power of two the 67 limbs hold.
        let hi = pow2(512);
        let top = pow2(557);
        let mut acc = ReproAcc::new();
        acc.add_prod(hi, top);
        acc.add_prod(-hi, top);
        acc.add_prod(5.0, 1.0);
        assert_eq!(acc.finalize(), 5.0);

        // 2^512 * 2^558 = 2^1070 sits one bit above the window.
        let mut over = ReproAcc::new();
        over.add_prod(hi, pow2(558));
        assert_eq!(over.finalize(), f64::INFINITY);
        over.add_prod(-hi, pow2(558));
        over.add_prod(1.0, 1.0);
        assert!(over.finalize().is_nan());
        assert_eq!(
            repro_dot(&[hi, -hi, 1.0], &[pow2(558), pow2(558), 1.0]),
            1.0
        );
    }

    #[test]
    fn repro_add_prod_subnormal_bits_inside_window() {
        // 2^-1022 * 2^-52 = 2^-1074, exactly bin 0. The f64 product is subnormal.
        let tiny_n = f64::from_bits(1u64 << 52);
        let mut acc = ReproAcc::new();
        acc.add_prod(tiny_n, pow2(-52));
        assert_eq!(acc.finalize().to_bits(), 1u64);

        let mut neg = ReproAcc::new();
        neg.add_prod(tiny_n, -pow2(-52));
        assert_eq!(neg.finalize().to_bits(), 1u64 | (1u64 << 63));

        // 2^-1000 * 2^-70 = 2^-1070, in-window subnormal, outside the FMA band.
        let mut mid = ReproAcc::new();
        mid.add_prod(pow2(-1000), pow2(-70));
        assert_eq!(
            mid.finalize().to_bits(),
            f64::from_bits(1u64 << 4).to_bits()
        );
    }

    #[test]
    fn repro_add_prod_below_bin0_needs_repro_dot() {
        // 2^-1022 * 2^-53 = 2^-1075, one bit below bin 0. Two copies sum to
        // 2^-1074 on the 2^-2148 lattice, but a single ReproAcc drops both.
        let a = f64::from_bits(1u64 << 52);
        let b = pow2(-53);
        let mut acc = ReproAcc::new();
        acc.add_prod(a, b);
        acc.add_prod(a, b);
        assert_eq!(acc.finalize(), 0.0);
        assert_eq!(
            repro_dot(&[a, a], &[b, b]).to_bits(),
            f64::from_bits(1).to_bits()
        );
    }

    #[test]
    fn repro_add_prod_specials_stay_canonical() {
        let mut acc = ReproAcc::new();
        acc.add_prod(f64::from_bits(0x7ff8_0000_0000_0001), 1.0);
        acc.add_prod(f64::from_bits(0xfff8_0000_0000_0002), -3.0);
        assert_eq!(acc.finalize().to_bits(), CANONICAL_NAN_BITS);
        let mut infs = ReproAcc::new();
        infs.add_prod(f64::INFINITY, 2.0);
        infs.add_prod(f64::NEG_INFINITY, 2.0);
        assert!(infs.finalize().is_nan());
        let mut z = ReproAcc::new();
        z.add_prod(-0.0, 1.0);
        assert_eq!(z.finalize().to_bits(), (-0.0f64).to_bits());
    }

    #[test]
    fn repro_add_3limb_headroom_past_overlap_chunk() {
        // shift = 31, full 53-bit significand: a 2-limb deposit puts `2^52 - 1`
        // in one limb. 4096 such adds exceed i64 (`4096 * 2^52 = 2^64`) while
        // `add` still has not reached `NORMALIZE_INTERVAL`. The 3-limb split
        // keeps every limb contribution <= 2^32 and matches the exact sum.
        const N: usize = 4096;
        let bits = ((31u64 + 1) << 52) | ((1u64 << 52) - 1);
        let x = f64::from_bits(bits);
        let xs = alloc::vec![x; N];
        let mut acc = ReproAcc::new();
        for &v in &xs {
            acc.add(v);
        }
        assert_eq!(acc.finalize().to_bits(), exact_sum_f64(&xs).to_bits());
    }

    #[test]
    fn repro_add_prod_power_just_outside_fma_band_is_exact() {
        // Unbiased exponent sum 1023 is outside the conservative FMA band
        // (`sum > 1022`) even though `2^1023` itself is finite.
        let a = pow2(1023);
        let mut acc = ReproAcc::new();
        acc.add_prod(a, 1.0);
        assert_eq!(acc.finalize().to_bits(), a.to_bits());
        acc.add_prod(-a, 1.0);
        acc.add_prod(pow2(-10), pow2(3));
        assert_eq!(acc.finalize().to_bits(), pow2(-7).to_bits());

        // Multi-bit mantissa outside the FMA band, still an exact binary64 value,
        // so a limb or sign error cannot hide behind cancellation.
        let b = 1.0 + pow2(-52);
        let mut wide = ReproAcc::new();
        wide.add_prod(a, b);
        assert_eq!(wide.finalize().to_bits(), (a * b).to_bits());
        let mut neg = ReproAcc::new();
        neg.add_prod(-a, b);
        assert_eq!(neg.finalize().to_bits(), (-(a * b)).to_bits());

        let lo = pow2(-1022);
        let mut bot = ReproAcc::new();
        bot.add_prod(lo, b);
        assert_eq!(bot.finalize().to_bits(), (lo * b).to_bits());
    }

    #[test]
    fn repro_sum_large_same_limb_and_adaptive_handoff_exact() {
        // 1. Large single-limb signed and positive arrays (> 4 * AVX512_FLUSH_VECS * 8 = 6144)
        //    to verify multi-flush 2-limb AVX-512 accumulation matches exact oracle bit-for-bit.
        let mut state: u64 = 0x1234_5678_9abc_def0;
        let mut next_u64 = || -> u64 {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let n = 10_000usize;
        let mut pos_same = alloc::vec::Vec::with_capacity(n);
        let mut signed_same = alloc::vec::Vec::with_capacity(n);
        for _ in 0..n {
            let u = ((next_u64() >> 11) as f64) * f64::from_bits(0x3ca0_0000_0000_0000); // [0, 1)
            pos_same.push(u);
            signed_same.push(if (next_u64() & 1) == 0 { u } else { -u });
        }
        assert_eq!(
            repro_sum(&pos_same).to_bits(),
            exact_sum_f64(&pos_same).to_bits()
        );
        assert_eq!(
            repro_sum(&signed_same).to_bits(),
            exact_sum_f64(&signed_same).to_bits()
        );

        // 2. Top limb (cur_limb == 63, exp_bits in 2017..=2046) with Inf/NaN sentinel at tail
        //    to prove `span = 30` never mistakes exp_bits == 2047 for a normal lane.
        let big = f64::from_bits((2040u64 << 52) | 0x000a_bcde_f012_3456);
        let mut top = alloc::vec![big; 4096];
        for i in (1..4096).step_by(2) {
            top[i] = -big;
        }
        assert_eq!(repro_sum(&top).to_bits(), 0.0f64.to_bits());
        top[4095] = f64::INFINITY;
        assert_eq!(repro_sum(&top), f64::INFINITY);
        top[4095] = f64::NAN;
        assert_eq!(repro_sum(&top).to_bits(), CANONICAL_NAN_BITS);

        // 3. Mid-stream transition: 3000 same-limb elements followed by 4096 mixed/cancelling
        //    elements so AVX-512 flushes cleanly and hands off to add_slice_large_buckets.
        let mut hybrid = alloc::vec::Vec::with_capacity(7096);
        hybrid.extend_from_slice(&pos_same[..3000]);
        for (i, &v0) in pos_same[..4096].iter().enumerate() {
            let v = match i & 3 {
                0 => 1e30,
                1 => -1e30,
                2 => 1e-12,
                _ => -0.5 * v0,
            };
            hybrid.push(v);
        }
        let ref_hybrid = exact_sum_f64(&hybrid);
        assert_eq!(repro_sum(&hybrid).to_bits(), ref_hybrid.to_bits());
        hybrid.reverse();
        assert_eq!(repro_sum(&hybrid).to_bits(), ref_hybrid.to_bits());
    }
}
