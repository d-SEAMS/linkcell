// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Zero-dependency `no_std` IEEE 754 `binary16` (`f16`) and `bfloat16` (`bf16`)
//! exact conversion, compensated (`Sum2`), and bit-exact rank-invariant (`ReproAcc`)
//! reductions and mixed-precision GEMM kernels.
//!
//! Standard FP16 accumulation overflows at \(65504\) and suffers severe swamping
//! in long reductions (e.g., neural-network potential forces, attention/kernel
//! inner products, and mixed-precision molecular dynamics). Every kernel in this
//! module widens `f16` / `bf16` bit patterns losslessly into IEEE 754 `binary64`
//! and accumulates in 106-bit `Sum2` or exact `ReproAcc` without intermediate
//! overflow or precision loss.

use crate::eft::Sum2;
use crate::repro::ReproAcc;

/// Losslessly convert IEEE 754 `binary16` (`u16` bits) to `binary64` (`f64`).
///
/// Exact for every finite normal, subnormal, signed zero, infinity, and NaN.
#[inline]
pub fn f16_to_f64(bits: u16) -> f64 {
    let sign = ((bits & 0x8000) as u64) << 48;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x03ff) as u32;

    if exp == 0 {
        if frac == 0 {
            return f64::from_bits(sign);
        }
        // Subnormal binary16: (-1)^s * frac * 2^{-24}
        let lz = frac.leading_zeros() - 22; // shift so implicit bit lands at bit 10
        let norm_frac = ((frac << (lz + 1)) & 0x03ff) as u64;
        let f64_exp = (1023 - 15 - lz) as u64;
        return f64::from_bits(sign | (f64_exp << 52) | (norm_frac << 42));
    }
    if exp == 0x1f {
        if frac == 0 {
            return f64::from_bits(sign | (0x7ffu64 << 52));
        }
        // Quiet NaN preserving payload
        return f64::from_bits(sign | (0x7ffu64 << 52) | (1u64 << 51) | ((frac as u64) << 42));
    }
    let f64_exp = (exp as u64) + (1023 - 15);
    f64::from_bits(sign | (f64_exp << 52) | ((frac as u64) << 42))
}

/// Round `binary64` (`f64`) to IEEE 754 `binary16` (`u16` bits) using
/// exact round-to-nearest-even without double-rounding.
#[inline]
pub fn f64_to_f16(x: f64) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 48) & 0x8000) as u16;
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);

    if exp == 0x7ff {
        if frac == 0 {
            return sign | 0x7c00;
        }
        return sign | 0x7e00 | ((frac >> 42) as u16 & 0x01ff);
    }

    let unbiased = exp - 1023;
    if unbiased > 15 {
        return sign | 0x7c00; // overflow to Inf
    }
    if unbiased < -25 {
        return sign; // underflow to signed zero
    }

    if unbiased < -14 {
        // Subnormal binary16: full 53-bit significand shifted right by (-14 - unbiased) + 42
        let sig = (1u64 << 52) | frac;
        let shift = (-14 - unbiased + 42) as u32; // in [43, 53]
        let mant = sig >> shift;
        let rem = sig & ((1u64 << shift) - 1);
        let half = 1u64 << (shift - 1);
        let rounded = if rem > half || (rem == half && (mant & 1) == 1) {
            mant + 1
        } else {
            mant
        };
        return sign | (rounded as u16);
    }

    // Normal binary16: shift 52-bit frac right by 42
    let mant = frac >> 42;
    let rem = frac & ((1u64 << 42) - 1);
    let half = 1u64 << 41;
    let mut rounded = if rem > half || (rem == half && (mant & 1) == 1) {
        mant + 1
    } else {
        mant
    };
    let mut f16_exp = (unbiased + 15) as u16;
    if rounded == 0x0400 {
        rounded = 0;
        f16_exp += 1;
        if f16_exp >= 0x1f {
            return sign | 0x7c00;
        }
    }
    sign | (f16_exp << 10) | (rounded as u16)
}

/// Losslessly convert `bfloat16` (`u16` bits) to `binary64` (`f64`).
///
/// Exact for every finite normal, subnormal, signed zero, infinity, and NaN.
#[inline]
pub fn bf16_to_f64(bits: u16) -> f64 {
    // bfloat16 is the exact upper 16 bits of IEEE 754 binary32!
    let f32_bits = (bits as u32) << 16;
    f32::from_bits(f32_bits) as f64
}

/// Round `binary64` (`f64`) to `bfloat16` (`u16` bits) using exact
/// round-to-nearest-even without double-rounding.
#[inline]
pub fn f64_to_bf16(x: f64) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 48) & 0x8000) as u16;
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);

    if exp == 0x7ff {
        if frac == 0 {
            return sign | 0x7f80;
        }
        return sign | 0x7fc0 | ((frac >> 45) as u16 & 0x003f);
    }

    let unbiased = exp - 1023;
    if unbiased > 127 {
        return sign | 0x7f80;
    }
    if unbiased < -134 {
        return sign;
    }

    if unbiased < -126 {
        // Subnormal bfloat16
        let sig = (1u64 << 52) | frac;
        let shift = (-126 - unbiased + 45) as u32; // in [46, 53]
        let mant = sig >> shift;
        let rem = sig & ((1u64 << shift) - 1);
        let half = 1u64 << (shift - 1);
        let rounded = if rem > half || (rem == half && (mant & 1) == 1) {
            mant + 1
        } else {
            mant
        };
        return sign | (rounded as u16);
    }

    let mant = frac >> 45;
    let rem = frac & ((1u64 << 45) - 1);
    let half = 1u64 << 44;
    let mut rounded = if rem > half || (rem == half && (mant & 1) == 1) {
        mant + 1
    } else {
        mant
    };
    let mut bf_exp = (unbiased + 127) as u16;
    if rounded == 0x0080 {
        rounded = 0;
        bf_exp += 1;
        if bf_exp >= 0xff {
            return sign | 0x7f80;
        }
    }
    sign | (bf_exp << 7) | (rounded as u16)
}

/// 106-bit compensated sum of IEEE 754 `binary16` values (overflow-free).
#[inline]
pub fn sum_f16_certified(bits: &[u16]) -> f64 {
    let mut acc = Sum2::new();
    for &b in bits {
        acc.add(f16_to_f64(b));
    }
    acc.value()
}

/// 106-bit compensated sum of `bfloat16` values (overflow-free).
#[inline]
pub fn sum_bf16_certified(bits: &[u16]) -> f64 {
    let mut acc = Sum2::new();
    for &b in bits {
        acc.add(bf16_to_f64(b));
    }
    acc.value()
}

/// Bit-exact, rank-invariant sum of IEEE 754 `binary16` values.
#[inline]
pub fn repro_sum_f16(bits: &[u16]) -> f64 {
    let mut acc = ReproAcc::new();
    for &b in bits {
        acc.add(f16_to_f64(b));
    }
    acc.finalize()
}

/// Bit-exact, rank-invariant sum of `bfloat16` values.
#[inline]
pub fn repro_sum_bf16(bits: &[u16]) -> f64 {
    let mut acc = ReproAcc::new();
    for &b in bits {
        acc.add(bf16_to_f64(b));
    }
    acc.finalize()
}

/// 106-bit compensated dot product of two IEEE 754 `binary16` slices.
#[inline]
pub fn dot_f16_certified(a: &[u16], b: &[u16]) -> f64 {
    let n = a.len().min(b.len());
    let mut acc = Sum2::new();
    for i in 0..n {
        acc.add_prod(f16_to_f64(a[i]), f16_to_f64(b[i]));
    }
    acc.value()
}

/// 106-bit compensated dot product of two `bfloat16` slices.
#[inline]
pub fn dot_bf16_certified(a: &[u16], b: &[u16]) -> f64 {
    let n = a.len().min(b.len());
    let mut acc = Sum2::new();
    for i in 0..n {
        acc.add_prod(bf16_to_f64(a[i]), bf16_to_f64(b[i]));
    }
    acc.value()
}

/// Mixed-precision compensated GEMM `C(f64) = A(f16) * B(f16)` (row-major).
pub fn gemm_f16_certified(a: &[u16], b: &[u16], m: usize, k: usize, n: usize, out: &mut [f64]) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), k * n);
    debug_assert_eq!(out.len(), m * n);
    for i in 0..m {
        for j in 0..n {
            let mut acc = Sum2::new();
            for p in 0..k {
                acc.add_prod(f16_to_f64(a[i * k + p]), f16_to_f64(b[p * n + j]));
            }
            out[i * n + j] = acc.value();
        }
    }
}

/// Mixed-precision compensated GEMM `C(f64) = A(bf16) * B(bf16)` (row-major).
pub fn gemm_bf16_certified(a: &[u16], b: &[u16], m: usize, k: usize, n: usize, out: &mut [f64]) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), k * n);
    debug_assert_eq!(out.len(), m * n);
    for i in 0..m {
        for j in 0..n {
            let mut acc = Sum2::new();
            for p in 0..k {
                acc.add_prod(bf16_to_f64(a[i * k + p]), bf16_to_f64(b[p * n + j]));
            }
            out[i * n + j] = acc.value();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_roundtrip_exhaustive_all_65536_bit_patterns() {
        for bits in 0u16..=u16::MAX {
            let f = f16_to_f64(bits);
            let back = f64_to_f16(f);
            if f.is_nan() {
                assert_eq!((back & 0x7c00), 0x7c00);
                assert_ne!((back & 0x03ff), 0);
            } else {
                assert_eq!(back, bits, "f16 roundtrip failed at 0x{bits:04x} -> {f}");
            }
        }
    }

    #[test]
    fn bf16_roundtrip_exhaustive_all_65536_bit_patterns() {
        for bits in 0u16..=u16::MAX {
            let f = bf16_to_f64(bits);
            let back = f64_to_bf16(f);
            if f.is_nan() {
                assert_eq!((back & 0x7f80), 0x7f80);
                assert_ne!((back & 0x007f), 0);
            } else {
                assert_eq!(back, bits, "bf16 roundtrip failed at 0x{bits:04x} -> {f}");
            }
        }
    }

    #[test]
    fn f16_and_bf16_sum_no_overflow() {
        // 100 copies of f16::MAX (65504.0) overflows fp16 immediately,
        // but sum_f16_certified & repro_sum_f16 compute 6,550,400.0 exactly.
        let max_f16 = f64_to_f16(65504.0);
        let xs = [max_f16; 100];
        assert_eq!(sum_f16_certified(&xs), 6_550_400.0);
        assert_eq!(repro_sum_f16(&xs), 6_550_400.0);

        let one_bf = f64_to_bf16(1.0);
        let tiny_bf = f64_to_bf16(1e-3);
        let mut arr = alloc::vec![one_bf];
        arr.extend(core::iter::repeat_n(tiny_bf, 1000));
        arr.push(f64_to_bf16(-1.0));
        // Exact sum is 1000 * bf16_to_f64(tiny_bf) with zero swamping!
        let expected = 1000.0 * bf16_to_f64(tiny_bf);
        assert_eq!(repro_sum_bf16(&arr), expected);
    }
}
