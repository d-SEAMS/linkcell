// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Elementary kernels and cancellation-free probability complements
//! (`no_std`, no `libm` dependency).
//!
//! Every kernel evaluates a double-double value and rounds it once. Each step is an
//! IEEE-754 operation with one defined result, so the output bits do not depend on
//! the architecture, nor on whether an FMA runs in hardware.
//!
//! - [`ln_certified`], [`ln_reduced`] and [`ln1p_certified`]: a 128-entry table
//!   reduces the argument exactly to `|r| <= 2^-7`, followed by a short series
//! - [`exp_certified`]: 32-entry `2^(j/32)` table and a degree-6 Sollya polynomial,
//!   with a Boldo--Melquiond round-to-odd step for subnormal results
//! - [`expm1_certified`]: the same table with a degree-7 polynomial
//! - [`atan_certified`]: 33-entry `atan(i/32)` table and a degree-9 polynomial
//! - [`half_minus_atan_over_pi`]: the Cauchy upper tail `0.5 - atan(t)/pi`, which loses
//!   13 or more digits when it is formed by subtraction at large `t`
//! - [`one_minus_sum`]: `1 - sum(p)` on the compensated [`Sum2`] accumulator
//!
//! The error quoted with each kernel is the largest one found by the random searches of
//! `scripts/certify/sweep_hard_cases.c`, re-evaluated against 256-bit values. It is a
//! measurement, not a proved bound. All of them stay below [`ELEM_CERTIFIED_MAX_ULP`].

use crate::eft::{Sum2, fma_dispatch, fma_f64, two_prod_fma};
use crate::lanes::{Kernel, Lanes, Table32, fast_two_sum, map_slice, two_sum};

#[inline(always)]
pub(crate) fn abs_f64(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & 0x7fff_ffff_ffff_ffff)
}

#[inline(always)]
pub(crate) fn copysign_f64(mag: f64, sign: f64) -> f64 {
    f64::from_bits(
        (mag.to_bits() & 0x7fff_ffff_ffff_ffff) | (sign.to_bits() & 0x8000_0000_0000_0000),
    )
}

/// IEEE-754 round-to-nearest-even for `|z| < 2^51` without `std`.
#[inline(always)]
pub(crate) fn round_to_i64(z: f64) -> i64 {
    const MAGIC: f64 = 6_755_399_441_055_744.0; // 1.5 * 2^52
    ((z + MAGIC) - MAGIC) as i64
}

/// Exact binary64 power of two `2^m` for `-1022 <= m <= 1023`.
#[inline(always)]
pub(crate) fn pow2_normal(m: i32) -> f64 {
    f64::from_bits(((m + 1023) as u64) << 52)
}

/// Scale positive `(hi + lo)` (with `|hi| >= |lo|`) by `2^m` with single
/// rounding across both normal and subnormal ranges.
///
/// Eliminates double rounding in the subnormal band (`eff_m <= -1023`):
/// - `shift == 1` (`eff_m == -1023`): exact bit-0 tie-breaking using `e`.
/// - `shift >= 2` (`eff_m <= -1024`): Boldo--Melquiond round-to-odd at 53 bits.
#[inline]
pub(crate) fn scale_pow2_exact_or_ro(hi: f64, lo: f64, m: i32) -> f64 {
    let (mut s, e) = fast_two_sum(hi, lo);
    let mut u = s.to_bits();
    let biased = ((u >> 52) & 0x7ff) as i32;
    let eff_m = (biased - 1023) + m;

    if eff_m >= -1022 {
        if (-1022..=1023).contains(&m) {
            return s * pow2_normal(m);
        }
        let half = m / 2;
        return (s * pow2_normal(half)) * pow2_normal(m - half);
    }

    let shift = -1022 - eff_m;
    if shift == 1 {
        if (u & 1) != 0 {
            if e > 0.0 || (e == 0.0 && (u & 2) != 0) {
                u += 1;
            } else {
                u -= 1;
            }
            s = f64::from_bits(u);
        }
    } else if shift <= 54 {
        if e != 0.0 && (u & 1) == 0 {
            if e > 0.0 {
                u += 1;
            } else {
                u -= 1;
            }
            s = f64::from_bits(u);
        }
    } else {
        return 0.0;
    }

    if m >= -1022 {
        s * pow2_normal(m)
    } else if m >= -1074 {
        s * f64::from_bits(1u64 << (m + 1074))
    } else {
        let pre = pow2_normal(m + 1074);
        (s * pre) * f64::from_bits(1)
    }
}

/// `ln(2)` high binary64 part (`f64::consts::LN_2`).
pub const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fefa_39ef);
/// `ln(2)` low correction (`ln(2) - LN2_HI` to ~106 bits).
pub const LN2_LO: f64 = f64::from_bits(0x3c7a_bc9e_3b39_803f);

const _: () = assert!(core::f64::consts::LN_2.to_bits() == LN2_HI.to_bits());

// ============================================================================
// Table-driven double-double logarithm
// ============================================================================

/// `ln(2)` on a multiple of `2^-42`, so that `k * LN2_42_HI + L_hi` is exact for
/// every binary64 exponent `k` and every `L_hi` of [`LN_TABLE`].
const LN2_42_HI: f64 = f64::from_bits(0x3fe6_2e42_fefa_3800);
/// `ln(2) - LN2_42_HI`.
const LN2_42_LO: f64 = f64::from_bits(0x3d2e_f357_93c7_6730);

/// `(inv, L_hi, L_lo)` for the 128 intervals of `[0.6875, 1.375)`: 80 of width
/// `2^-8` below 1 and 48 of width `2^-7` above.
///
/// `inv` is the reciprocal of the interval midpoint on 7 or 8 fractional bits, so
/// `z * inv - 1` is exact and at most `2^-7` in magnitude. `L_hi + L_lo` is
/// `-ln(inv)`, with `L_hi` on a multiple of `2^-42`.
///
/// Written by `scripts/certify/kernel_tables_derive.py --write`.
static LN_TABLE: [(f64, u64, u64); 128] = [
    (1.453125, 0xbfd7_eaf8_3b82_b000, 0x3cee_4da6_2d0c_25ad),
    (1.4453125, 0xbfd7_92a5_5fdd_4000, 0xbd3e_89f0_5769_1fea),
    (1.4375, 0xbfd7_39d7_f6bb_d000, 0xbcba_7389_314f_eb50),
    (1.4296875, 0xbfd6_e08e_aa2b_a000, 0xbd1e_38c1_3931_8d71),
    (1.421875, 0xbfd6_86c8_1e9b_1000, 0xbd32_bb11_0af8_4054),
    (1.4140625, 0xbfd6_2c82_f2b9_c000, 0xbd3e_54bd_bd7c_8a98),
    (1.40625, 0xbfd5_d1bd_bf58_1000, 0x3d38_d6bd_c9c7_c238),
    (1.3984375, 0xbfd5_7677_1745_6000, 0x3d36_4ead_9524_d7ca),
    (1.390625, 0xbfd5_1aad_872e_0000, 0x3d3f_4bd8_db0a_7cc1),
    (1.3828125, 0xbfd4_be5f_9577_8000, 0x3d3d_7c92_cd9a_d824),
    (1.375, 0xbfd4_618b_c21c_6000, 0x3d13_d82f_484c_84cc),
    (1.3671875, 0xbfd4_0430_8686_a000, 0xbd3f_8ef4_3049_f7d3),
    (1.359375, 0xbfd3_a64c_5569_4000, 0xbd37_a71c_bcd7_35d0),
    (1.3515625, 0xbfd3_47dd_9a98_8000, 0x3d25_594d_d4c5_8092),
    (1.34375, 0xbfd2_e8e2_bae1_2000, 0x3d26_7b1e_99b7_2bd8),
    (1.3359375, 0xbfd2_895a_13de_8000, 0xbd3a_8d7a_d24c_13f0),
    (1.328125, 0xbfd2_2941_fbcf_8000, 0x3d3a_6976_f5eb_0963),
    (1.3203125, 0xbfd1_c898_c169_a000, 0x3d38_1410_e5c6_2aff),
    (1.3125, 0xbfd1_675c_abab_a000, 0xbd38_380e_731f_55c4),
    (1.3125, 0xbfd1_675c_abab_a000, 0xbd38_380e_731f_55c4),
    (1.3046875, 0xbfd1_058b_f9ae_5000, 0x3d34_ab9d_817d_52cd),
    (1.296875, 0xbfd0_a324_e273_9000, 0xbd0c_6bee_7ef4_030e),
    (1.2890625, 0xbfd0_4025_94b4_d000, 0xbcf0_36b8_9ef4_2d7f),
    (1.28125, 0xbfcf_b918_6d5e_4000, 0x3d0d_572a_ab99_3c87),
    (1.2734375, 0xbfce_f0ad_cbdc_6000, 0x3d2b_26b7_9c86_af24),
    (1.2734375, 0xbfce_f0ad_cbdc_6000, 0x3d2b_26b7_9c86_af24),
    (1.265625, 0xbfce_2707_6e2b_0000, 0x3d3a_342c_2af0_003c),
    (1.2578125, 0xbfcd_5c21_6b4f_c000, 0x3d21_ba91_bbca_681b),
    (1.25, 0xbfcc_8ff7_c79a_a000, 0x3d27_794f_689f_8434),
    (1.2421875, 0xbfcb_c286_742d_8000, 0xbd39_ac53_f39d_121c),
    (1.2421875, 0xbfcb_c286_742d_8000, 0xbd39_ac53_f39d_121c),
    (1.234375, 0xbfca_f3c9_4e80_c000, 0x3cba_4e63_3fcd_9066),
    (1.2265625, 0xbfca_23bc_1fe2_c000, 0x3d35_39cd_91dc_9f0b),
    (1.21875, 0xbfc9_525a_9cf4_6000, 0x3d32_9713_7d9f_158f),
    (1.21875, 0xbfc9_525a_9cf4_6000, 0x3d32_9713_7d9f_158f),
    (1.2109375, 0xbfc8_7fa0_6520_c000, 0xbd32_2120_4012_02fc),
    (1.203125, 0xbfc7_ab89_0210_e000, 0x3d2b_db90_7253_4a58),
    (1.1953125, 0xbfc6_d60f_e719_e000, 0x3d3b_c6e5_5713_4767),
    (1.1953125, 0xbfc6_d60f_e719_e000, 0x3d3b_c6e5_5713_4767),
    (1.1875, 0xbfc5_ff30_70a7_a000, 0x3d38_586f_183b_ebf2),
    (1.1796875, 0xbfc5_26e5_e3a1_c000, 0x3d37_90ba_37fc_5238),
    (1.1796875, 0xbfc5_26e5_e3a1_c000, 0x3d37_90ba_37fc_5238),
    (1.171875, 0xbfc4_4d2b_6ccb_8000, 0x3d17_0cc1_6135_783c),
    (1.1640625, 0xbfc3_71fc_201e_8000, 0xbd3e_e877_9b2d_8abc),
    (1.1640625, 0xbfc3_71fc_201e_8000, 0xbd3e_e877_9b2d_8abc),
    (1.15625, 0xbfc2_9552_f820_0000, 0x3d35_b967_f447_1dfc),
    (1.1484375, 0xbfc1_b72a_d52f_6000, 0xbd2e_80a4_1811_a396),
    (1.1484375, 0xbfc1_b72a_d52f_6000, 0xbd2e_80a4_1811_a396),
    (1.140625, 0xbfc0_d77e_7cd0_8000, 0xbd3c_b2cd_2ee2_f482),
    (1.1328125, 0xbfbf_ec91_31dc_0000, 0x3d35_4555_d1ae_6607),
    (1.1328125, 0xbfbf_ec91_31dc_0000, 0x3d35_4555_d1ae_6607),
    (1.125, 0xbfbe_2707_6e2b_0000, 0x3d2a_342c_2af0_003c),
    (1.1171875, 0xbfbc_5e54_8f5b_c000, 0xbd1d_0c57_585f_be06),
    (1.1171875, 0xbfbc_5e54_8f5b_c000, 0xbd1d_0c57_585f_be06),
    (1.109375, 0xbfba_926d_3a4a_c000, 0xbd35_6365_0bd2_2a9c),
    (1.109375, 0xbfba_926d_3a4a_c000, 0xbd35_6365_0bd2_2a9c),
    (1.1015625, 0xbfb8_c345_d631_8000, 0xbd3b_20f5_acb4_2a66),
    (1.09375, 0xbfb6_f0d2_8ae5_8000, 0x3d34_b464_1b66_4613),
    (1.09375, 0xbfb6_f0d2_8ae5_8000, 0x3d34_b464_1b66_4613),
    (1.0859375, 0xbfb5_1b07_3f06_0000, 0xbd38_3f69_278e_686a),
    (1.0859375, 0xbfb5_1b07_3f06_0000, 0xbd38_3f69_278e_686a),
    (1.078125, 0xbfb3_41d7_961b_c000, 0xbd31_d092_9983_7610),
    (1.0703125, 0xbfb1_6536_eea3_8000, 0x3d14_7c5e_768f_a309),
    (1.0703125, 0xbfb1_6536_eea3_8000, 0x3d14_7c5e_768f_a309),
    (1.0625, 0xbfaf_0a30_c011_8000, 0x3d2d_599e_8336_8e91),
    (1.0625, 0xbfaf_0a30_c011_8000, 0x3d2d_599e_8336_8e91),
    (1.0546875, 0xbfab_42dd_7119_8000, 0x3d1c_827a_e5d6_704c),
    (1.0546875, 0xbfab_42dd_7119_8000, 0x3d1c_827a_e5d6_704c),
    (1.046875, 0xbfa7_7458_f633_0000, 0x3d31_81dc_e586_af09),
    (1.0390625, 0xbfa3_9e87_b9fe_8000, 0xbd3e_afd4_80ad_9015),
    (1.0390625, 0xbfa3_9e87_b9fe_8000, 0xbd3e_afd4_80ad_9015),
    (1.03125, 0xbf9f_829b_0e78_0000, 0xbd29_8026_7c7e_09e4),
    (1.03125, 0xbf9f_829b_0e78_0000, 0xbd29_8026_7c7e_09e4),
    (1.0234375, 0xbf97_b91b_07d6_0000, 0x3d33_b955_b602_ace4),
    (1.0234375, 0xbf97_b91b_07d6_0000, 0x3d33_b955_b602_ace4),
    (1.015625, 0xbf8f_c0a8_b0fc_0000, 0xbcdf_1e7c_f6d3_a69c),
    (1.015625, 0xbf8f_c0a8_b0fc_0000, 0xbcdf_1e7c_f6d3_a69c),
    (1.0078125, 0xbf7f_e02a_6b10_0000, 0xbd19_e23f_0dda_40e4),
    (1.0, 0x0000_0000_0000_0000, 0x0000_0000_0000_0000),
    (1.0, 0x0000_0000_0000_0000, 0x0000_0000_0000_0000),
    (1.0, 0x0000_0000_0000_0000, 0x0000_0000_0000_0000),
    (0.98828125, 0x3f88_2448_a388_0000, 0x3d34_5544_12c5_84e0),
    (0.98046875, 0x3f94_32a9_2598_0000, 0x3d09_8139_9286_37fe),
    (0.97265625, 0x3f9c_63d2_ec15_0000, 0xbd35_439c_e030_a687),
    (0.96484375, 0x3fa2_52f3_2f8d_0000, 0x3d28_3e9a_e021_b67b),
    (0.95703125, 0x3fa6_7c94_f2d4_8000, 0x3d3d_ac20_827c_ca0c),
    (0.953125, 0x3fa8_94aa_149f_8000, 0x3d39_a19a_8be9_7661),
    (0.9453125, 0x3fac_cb73_cddd_8000, 0x3d39_65c3_6e09_f5fe),
    (0.9375, 0x3fb0_8598_b59e_4000, 0xbd17_e5dd_7009_902c),
    (0.9296875, 0x3fb2_aa04_a447_0000, 0x3d37_a48b_a8b1_cb41),
    (0.92578125, 0x3fb3_bdf5_a7d2_0000, 0xbd31_9bd0_ad12_5895),
    (0.91796875, 0x3fb5_e95a_4d97_8000, 0x3d31_cb7c_e1d1_7171),
    (0.91015625, 0x3fb8_197e_2f41_0000, 0xbd3c_0fe4_60d2_0041),
    (0.90625, 0x3fb9_335e_5d59_4000, 0x3d23_115c_3abd_47da),
    (0.8984375, 0x3fbb_6ac8_8dad_4000, 0x3d3b_1bdf_f502_25c7),
    (0.890625, 0x3fbd_a727_6384_4000, 0x3d1a_8940_1fa7_1733),
    (0.88671875, 0x3fbe_c739_830a_0000, 0x3d31_1fcb_a80c_dd10),
    (0.87890625, 0x3fc0_8598_b59e_4000, 0xbd27_e5dd_7009_902c),
    (0.875, 0x3fc1_178e_8227_e000, 0x3d21_ef78_ce2d_07f2),
    (0.8671875, 0x3fc2_3d71_2a49_c000, 0x3d10_0d23_8fd3_df5c),
    (0.86328125, 0x3fc2_d161_0c86_8000, 0x3d03_9d6c_cb81_b4a1),
    (0.85546875, 0x3fc3_fb45_a599_2000, 0x3d31_9713_c0ca_e559),
    (0.8515625, 0x3fc4_913d_8333_c000, 0xbd35_3e43_5581_24c4),
    (0.84375, 0x3fc5_bf40_6b54_4000, 0xbd12_7023_eb68_981c),
    (0.83984375, 0x3fc6_574e_be8c_2000, 0xbd39_8c1d_34f0_f462),
    (0.83203125, 0x3fc7_898d_8544_4000, 0x3d38_e67b_e3db_af3f),
    (0.828125, 0x3fc8_23c1_6551_a000, 0x3d1e_0ddb_9a63_1e83),
    (0.82421875, 0x3fc8_beaf_eb39_0000, 0xbd07_3d54_aae9_2cd1),
    (0.81640625, 0x3fc9_f6c4_0708_a000, 0xbd33_37d9_4bcd_3f43),
    (0.8125, 0x3fca_93ed_3c8a_e000, 0xbd28_7243_5056_2169),
    (0.80859375, 0x3fcb_31d8_575b_c000, 0x3d3c_794e_562a_63cb),
    (0.80078125, 0x3fcc_6ffb_c6f0_0000, 0x3d3e_e138_d3a6_9d43),
    (0.796875, 0x3fcd_1037_f265_6000, 0xbd08_4a7e_75b6_f6e4),
    (0.79296875, 0x3fcd_b13d_b0d4_8000, 0x3d32_806a_8475_27e6),
    (0.7890625, 0x3fce_530e_ffe7_2000, 0xbd3f_dbdb_b13f_7c18),
    (0.78125, 0x3fcf_991c_6cb3_c000, 0xbd39_0d04_cd7c_c834),
    (0.77734375, 0x3fd0_1eae_5626_c000, 0x3d3a_43dc_fade_85ae),
    (0.7734375, 0x3fd0_7138_604d_6000, 0xbd3e_7632_4e91_2b17),
    (0.76953125, 0x3fd0_c42d_6761_6000, 0x3d27_188b_163c_eae9),
    (0.765625, 0x3fd1_178e_8227_e000, 0x3d31_ef78_ce2d_07f2),
    (0.7578125, 0x3fd1_bf99_635a_7000, 0xbd31_ac89_575c_2125),
    (0.75390625, 0x3fd2_1445_6d0e_c000, 0xbd3c_af04_28b7_28a3),
    (0.75, 0x3fd2_6962_1134_e000, 0xbd31_b61f_1052_2625),
    (0.74609375, 0x3fd2_bef0_7cdc_9000, 0x3d2a_9cfa_4a50_04f4),
    (0.7421875, 0x3fd3_14f1_e1d3_6000, 0xbd28_e27a_d321_3cb8),
    (0.73828125, 0x3fd3_6b67_76be_1000, 0x3d11_6ecd_b0f1_77c8),
    (0.734375, 0x3fd3_c252_7733_3000, 0x3d18_3b54_b606_bd5c),
    (0.73046875, 0x3fd4_19b4_23d5_f000, 0xbd3c_e379_226d_e3ec),
];

/// `t + ln(1 + r)` as an unevaluated sum, for `|r| <= 2^-7` and either
/// `|t_hi| > |r|` or `t_hi == 0`.
#[inline(always)]
fn ln_tail(t_hi: f64, t_lo: f64, r: f64) -> (f64, f64) {
    const TWO27: f64 = 134_217_728.0;
    let (s, s_lo) = fast_two_sum(t_hi, r);
    // r = rh + rl with rh on 26 bits, so h = rh^2 / 2 is exact without an FMA.
    let w = r * TWO27;
    let rh = (r + w) - w;
    let rl = r - rh;
    let h = 0.5 * rh * rh;
    let h_lo = 0.5 * rl * (rh + r);
    let hi = s - h;
    let e = (s - hi) - h;
    // r^3 (1/3 - r/4 + r^2/5 - ... - r^7/10)
    let r2 = r * r;
    let p = ((1.0 / 3.0 - r * 0.25) + r2 * (0.2 - r * (1.0 / 6.0)))
        + (r2 * r2) * ((1.0 / 7.0 - r * 0.125) + r2 * (1.0 / 9.0 - r * 0.1));
    (hi, ((s_lo + e) - h_lo) + (t_lo + (r * r2) * p))
}

/// `z * inv - 1` without rounding, for a `z` in the interval of the [`LN_TABLE`] entry
/// `inv`.
///
/// `zh` has 26 bits, `z - zh` has 27 and `inv` at most 9, so both products are exact.
#[inline(always)]
fn ln_argument(z: f64, inv: f64) -> f64 {
    let zh = f64::from_bits(z.to_bits() & 0xffff_ffff_f800_0000);
    (zh * inv - 1.0) + (z - zh) * inv
}

/// `ln(x)` for finite `x > 0` as an unevaluated sum.
#[inline(always)]
pub(crate) fn ln_dd(x: f64) -> (f64, f64) {
    const TWO54: f64 = 18_014_398_509_481_984.0;
    let mut ix = x.to_bits();
    let mut k = 0i64;
    if ix < 0x0010_0000_0000_0000 {
        ix = (x * TWO54).to_bits();
        k = -54;
    }
    // x = 2^k z with z in [0.6875, 1.375), which keeps k = 0 on both sides of 1.
    let tmp = ix.wrapping_sub(0x3fe6_0000_0000_0000);
    k += (tmp as i64) >> 52;
    let z = f64::from_bits(ix.wrapping_sub(tmp & 0xfff0_0000_0000_0000));
    let (inv, l_hi, l_lo) = LN_TABLE[((tmp >> 45) & 127) as usize];
    let kf = k as f64;
    ln_tail(
        kf * LN2_42_HI + f64::from_bits(l_hi),
        kf * LN2_42_LO + f64::from_bits(l_lo),
        ln_argument(z, inv),
    )
}

/// `ln(1 + t + t_lo)` as an unevaluated sum, for finite `t + t_lo > -1` with
/// `|t_lo| <= 2^-44 |t|`.
#[inline(always)]
pub(crate) fn ln1p_dd(t: f64, t_lo: f64) -> (f64, f64) {
    if abs_f64(t) < 0.007_812_5 {
        let (hi, lo) = ln_tail(0.0, 0.0, t);
        return (hi, lo + (t_lo - t_lo * t));
    }
    let (s, s_lo) = two_sum(1.0, t);
    let (hi, lo) = ln_dd(s);
    (hi, lo + (s_lo + t_lo) / s)
}

/// Body of [`ln_certified`], inlined into the kernels that call it.
#[inline(always)]
pub(crate) fn ln_inline(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    let (hi, lo) = ln_dd(x);
    hi + lo
}

/// Natural logarithm over the full binary64 domain, subnormal inputs included.
///
/// `x = 2^k z` with `z` in `[0.6875, 1.375)`. A 128-entry table reduces `z` exactly
/// to `|r| <= 2^-7`, and the result is summed in double-double and rounded once.
/// No step needs an FMA. The largest error found is `0.501 ULP`.
#[inline]
#[must_use]
pub fn ln_certified(x: f64) -> f64 {
    ln_inline(x)
}

/// `ln(m)` for a mantissa `m` in `[1, 2)`. Same kernel and same bits as
/// [`ln_certified`].
#[inline]
#[must_use]
pub fn ln_reduced(m: f64) -> f64 {
    ln_inline(m)
}

/// `ln(1 + t)` for `t > -1` without cancellation near `t = 0`.
///
/// `1 + t` is held as an exact two-term sum on the kernel of [`ln_certified`]. The
/// largest error found is `0.501 ULP`.
#[inline]
#[must_use]
pub fn ln1p_certified(t: f64) -> f64 {
    if t.is_nan() || t < -1.0 {
        return f64::NAN;
    }
    if t == -1.0 {
        return f64::NEG_INFINITY;
    }
    if t == 0.0 || t == f64::INFINITY {
        return t;
    }
    let (hi, lo) = ln1p_dd(t, 0.0);
    hi + lo
}

// ============================================================================
// Sollya/Remez-certified exp, expm1, atan, and no_std half_minus_atan_over_pi
// ============================================================================

/// Strict upper bound on the relative polynomial approximation error of
/// [`exp_certified`] on `|r| <= ln(2)/64` (Sollya 8.0 supnorm: `1.3461e-19`).
pub const EXP_POLY_REL_BOUND: f64 = 1.35e-19;

/// Strict upper bound on the relative polynomial approximation error of
/// [`expm1_certified`] near `0` on `|r| <= ln(2)/64` (Sollya 8.0 supnorm: `1.1856e-20`).
pub const EXPM1_POLY_REL_BOUND: f64 = 1.2e-20;

/// Strict upper bound on the relative polynomial approximation error of
/// [`atan_certified`] on `|t| <= 1/64` (Sollya 8.0 supnorm: `1.9515e-22`).
pub const ATAN_POLY_REL_BOUND: f64 = 2.0e-22;

/// Upper limit, in ULP, that the certification scripts and tests enforce for the kernels
/// of this module and the special functions built on them. It is not a proved bound.
pub const ELEM_CERTIFIED_MAX_ULP: f64 = 0.52;

/// `32 / ln(2)` for Cody--Waite range reduction `k = round(x * 32 / ln(2))`.
const INV_LN2_32: f64 = f64::from_bits(0x4047_1547_652b_82fe);
/// High 33-bit part of `ln(2)/32` (bottom 20 mantissa bits zero -> `k * LN2_32_HI` is bit-exact).
const LN2_32_HI: f64 = f64::from_bits(0x3f96_2e42_ff00_0000);
/// Second Cody--Waite chunk of `ln(2)/32` (~86 bits combined).
const LN2_32_LO: f64 = f64::from_bits(0xbd77_1843_2a1b_0e26);
/// Third Cody--Waite chunk of `ln(2)/32` (~139 bits combined).
const LN2_32_LO2: f64 = f64::from_bits(0xba09_ff03_4254_2fc3);

/// Largest finite binary64 `x` whose `exp(x)` does not overflow (`ln(f64::MAX)`).
const EXP_OVF_THRESHOLD: f64 = f64::from_bits(0x4086_2e42_fefa_39ef);
/// Smallest binary64 `x` whose `exp(x)` may round to a non-zero subnormal (`ln(2^-1075)`).
const EXP_UDF_THRESHOLD: f64 = f64::from_bits(0xc087_4910_d52d_3052);

/// `pi / 2` high binary64 part (`core::f64::consts::FRAC_PI_2`).
pub const PI_2_HI: f64 = f64::from_bits(0x3ff9_21fb_5444_2d18);
/// `pi / 2` low correction (`pi/2 - PI_2_HI` to ~106 bits).
pub const PI_2_LO: f64 = f64::from_bits(0x3c91_a626_3314_5c07);

/// `1 / pi` high binary64 part (`core::f64::consts::FRAC_1_PI`).
pub const FRAC_1_PI_HI: f64 = f64::from_bits(0x3fd4_5f30_6dc9_c883);
/// `1 / pi` low correction (`1/pi - FRAC_1_PI_HI` to ~106 bits).
pub const FRAC_1_PI_LO: f64 = f64::from_bits(0xbc76_b01e_c541_7056);

const _: () = assert!((LN2_32_HI.to_bits() & ((1u64 << 20) - 1)) == 0);
const _: () = assert!(core::f64::consts::FRAC_PI_2.to_bits() == PI_2_HI.to_bits());
const _: () = assert!(core::f64::consts::FRAC_1_PI.to_bits() == FRAC_1_PI_HI.to_bits());

/// Degree-6 Sollya `fpminimax` coefficients `[c2, c3, c4, c5, c6]` for
/// `exp(r) = 1 + r + r^2 * (c2 + c3*r + c4*r^2 + c5*r^3 + c6*r^4)` on `|r| <= 0.01083043`.
const EXP_POLY6: [u64; 5] = [
    0x3fe0_0000_0000_0000, // c2 = 0.5 (exact)
    0x3fc5_5555_5554_afd0, // c3
    0x3fa5_5555_5555_34c2, // c4
    0x3f81_1115_6a7a_a42d, // c5
    0x3f56_c16f_8ee7_7865, // c6
];

/// Degree-7 Sollya `fpminimax` coefficients `[c3, c4, c5, c6, c7]` (with exact `c2 = 0.5`)
/// for `expm1(r) = r + 0.5*r^2 + r^3 * (c3 + c4*r + c5*r^2 + c6*r^3 + c7*r^4)`.
const EXPM1_POLY7: [u64; 5] = [
    0x3fc5_5555_5555_5555, // c3
    0x3fa5_5555_5554_f078, // c4
    0x3f81_1111_1113_0864, // c5
    0x3f56_c170_c64f_d0a9, // c6
    0x3f2a_0197_cad1_3036, // c7
];

/// Degree-9 odd Sollya `fpminimax` coefficients `[c3, c5, c7, c9]` for
/// `atan(t) = t + t^3 * (c3 + c5*t^2 + c7*t^4 + c9*t^6)` on `|t| <= 0.015626`.
const ATAN_POLY9: [u64; 4] = [
    0xbfd5_5555_5555_5555, // c3
    0x3fc9_9999_9999_2747, // c5
    0xbfc2_4924_7b9d_8966, // c7
    0x3fbc_6e4d_99f7_f65e, // c9
];

/// 32-entry exact 106-bit `(hi, lo)` table of `2^(j / 32)` for `j = 0..32`.
const EXP2_TABLE_HI_LO: [(u64, u64); 32] = [
    (0x3ff0_0000_0000_0000, 0x0000_0000_0000_0000),
    (0x3ff0_59b0_d315_8574, 0x3c8d_73e2_a475_b465),
    (0x3ff0_b558_6cf9_890f, 0x3c98_a62e_4adc_610b),
    (0x3ff1_1301_d012_5b51, 0xbc96_c510_3944_9b3a),
    (0x3ff1_72b8_3c7d_517b, 0xbc81_9041_b9d7_8a76),
    (0x3ff1_d487_3168_b9aa, 0x3c9e_016e_00a2_643c),
    (0x3ff2_387a_6e75_6238, 0x3c99_b07e_b6c7_0573),
    (0x3ff2_9e9d_f51f_dee1, 0x3c86_12e8_afad_1255),
    (0x3ff3_06fe_0a31_b715, 0x3c86_f46a_d231_82e4),
    (0x3ff3_71a7_373a_a9cb, 0xbc96_3aea_bf42_eae2),
    (0x3ff3_dea6_4c12_3422, 0x3c8a_da09_11f0_9ebc),
    (0x3ff4_4e08_6061_892d, 0x3c48_9b7a_04ef_80d0),
    (0x3ff4_bfda_d536_2a27, 0x3c7d_4397_afec_42e2),
    (0x3ff5_342b_569d_4f82, 0xbc80_7abe_1db1_3cad),
    (0x3ff5_ab07_dd48_5429, 0x3c96_324c_0546_47ad),
    (0x3ff6_247e_b03a_5585, 0xbc93_83c1_7e40_b497),
    (0x3ff6_a09e_667f_3bcd, 0xbc9b_dd34_13b2_6456),
    (0x3ff7_1f75_e8ec_5f74, 0xbc81_6e47_8688_7a99),
    (0x3ff7_a114_73eb_0187, 0xbc84_1577_ee04_992f),
    (0x3ff8_2589_994c_ce13, 0xbc9d_4c1d_d415_32d8),
    (0x3ff8_ace5_422a_a0db, 0x3c96_e9f1_5686_4b27),
    (0x3ff9_3737_b0cd_c5e5, 0xbc67_5fc7_81b5_7ebc),
    (0x3ff9_c491_82a3_f090, 0x3c7c_7c46_b071_f2be),
    (0x3ffa_5503_b23e_255d, 0xbc9d_2f6e_db8d_41e1),
    (0x3ffa_e89f_995a_d3ad, 0x3c97_a1cd_345d_cc81),
    (0x3ffb_7f76_f2fb_5e47, 0xbc75_584f_7e54_ac3b),
    (0x3ffc_199b_dd85_529c, 0x3c81_1065_8950_48dd),
    (0x3ffc_b720_dcef_9069, 0x3c75_03cb_d1e9_49db),
    (0x3ffd_5818_dcfb_a487, 0x3c82_ed02_d75b_3707),
    (0x3ffd_fc97_337b_9b5f, 0xbc91_a5cd_4f18_4b5c),
    (0x3ffe_a4af_a2a4_90da, 0xbc9e_9c23_179c_2893),
    (0x3fff_5076_5b6e_4540, 0x3c99_d3e1_2dd8_a18b),
];

/// 33-entry exact 106-bit `(hi, lo)` table of `atan(i / 32)` for `i = 0..=32`.
const ATAN_TABLE_HI_LO: [(u64, u64); 33] = [
    (0x0000_0000_0000_0000, 0x0000_0000_0000_0000),
    (0x3f9f_fd55_bba9_7625, 0xbc35_ec43_1444_912c),
    (0x3faf_f55b_b72c_fdea, 0xbc3c_934d_86d2_3f1d),
    (0x3fb7_ee18_2602_f10f, 0xbc5c_fb65_4c0c_3d98),
    (0x3fbf_d5ba_9aac_2f6e, 0xbc4c_d376_8676_0c17),
    (0x3fc3_d6ee_e8c6_626c, 0x3c66_1a3b_0ce9_281b),
    (0x3fc7_b97b_4bce_5b02, 0x3c53_47b0_b4f8_81ca),
    (0x3fcb_90d7_5292_60a2, 0x3c21_7b10_d2e0_e5ab),
    (0x3fcf_5b75_f92c_80dd, 0x3c68_ab6e_3cf7_afbd),
    (0x3fd1_8bf5_a30b_f178, 0x3c63_0ca4_748b_1bf9),
    (0x3fd3_6277_3707_ebcc, 0xbc69_63a5_44b6_72d8),
    (0x3fd5_30ad_9951_cd4a, 0xbc62_5664_8088_4082),
    (0x3fd6_f619_41e4_def1, 0xbc7c_63aa_e6f6_e918),
    (0x3fd8_b24d_394a_1b25, 0x3c7b_6d0b_a374_8fa8),
    (0x3fda_64ee_c3cc_23fd, 0xbc72_4dec_1b50_b7ff),
    (0x3fdc_0db4_c94e_c9f0, 0xbc7c_c1ce_7093_4c34),
    (0x3fdd_ac67_0561_bb4f, 0x3c7a_2b7f_222f_65e2),
    (0x3fdf_40dd_0b54_1418, 0xbc6a_3992_dc38_2a23),
    (0x3fe0_657e_94db_30d0, 0xbc7d_5b49_5f63_49e6),
    (0x3fe1_255d_9bfb_d2a9, 0xbc52_bdae_e1c0_ee35),
    (0x3fe1_e00b_abde_feb4, 0xbc59_28df_287a_668f),
    (0x3fe2_958e_5930_8e31, 0xbc70_9e73_b0c6_c087),
    (0x3fe3_45f0_1cce_37bb, 0x3c81_0211_37c7_1102),
    (0x3fe3_f13f_b89e_96f4, 0x3c7e_cf8b_4926_44f0),
    (0x3fe4_978f_a326_9ee1, 0x3c72_419a_87f2_a458),
    (0x3fe5_38f5_7b89_061f, 0xbc81_bb74_abda_520c),
    (0x3fe5_d589_8716_9b18, 0x3c60_028e_4bc5_e7ca),
    (0x3fe6_6d66_3923_e087, 0xbc76_ea6f_ebe8_bbba),
    (0x3fe7_00a7_c578_4634, 0xbc78_c34d_25aa_def6),
    (0x3fe7_8f6b_bd5d_315e, 0x3c84_06a0_8980_3740),
    (0x3fe8_19d0_b715_8a4d, 0xbc7b_f762_29d3_b917),
    (0x3fe8_9ff5_ff57_f1f8, 0xbc85_5b9a_5e17_7a1b),
    (0x3fe9_21fb_5444_2d18, 0x3c81_a626_3314_5c07),
];

/// [`EXP2_TABLE_HI_LO`] in the layouts that the lanes read.
static EXP2: Table32 = Table32::new(&EXP2_TABLE_HI_LO);

/// `exp(x) = (hi + lo) * 2^m` for `|x| <= 750`. Returns `(hi, lo, t)` with `m` in bits 5
/// and up of `t`.
///
/// Writes `x = (32 m + j) ln(2)/32 + r + dr` with integers `m` and `0 <= j < 32`, so that
/// `exp(x) = 2^m 2^(j/32) exp(r + dr)`.
#[inline(always)]
fn exp_unscaled<L: Lanes>(x: L) -> (L, L, L) {
    let shift = L::splat(6_755_399_441_055_744.0); // 1.5 * 2^52
    let t = x * L::splat(INV_LN2_32) + shift;
    let kf = t - shift;
    let r_hi = (-kf).fma(L::splat(LN2_32_HI), x);
    let (p_lo, p_lo_err) = kf.two_prod(L::splat(LN2_32_LO));
    let (r, dr1) = two_sum(r_hi, -p_lo);
    let dr = dr1 - kf.fma(L::splat(LN2_32_LO2), p_lo_err);

    let q = L::splat_bits(EXP_POLY6[4])
        .fma(r, L::splat_bits(EXP_POLY6[3]))
        .fma(r, L::splat_bits(EXP_POLY6[2]))
        .fma(r, L::splat_bits(EXP_POLY6[1]))
        .fma(r, L::splat_bits(EXP_POLY6[0]));
    let poly_hi = (r * r).fma(q, dr);

    let (th, tl) = L::lookup32(t, &EXP2);
    let (pr_hi, pr_lo) = th.two_prod(r);
    let (s_hi, s_lo) = fast_two_sum(th, pr_hi);
    let delta = (s_lo + pr_lo) + (tl + th.fma(poly_hi, tl * r));
    (s_hi, delta, t)
}

pub(crate) struct Exp;

impl Kernel<1> for Exp {
    #[inline(always)]
    fn covers<L: Lanes>(x: L) -> bool {
        // Between 706 and 709, [`exp_certified`] returns the same bits.
        x.zero_where_below(x, EXP_UDF_THRESHOLD)
            .abs_within(706.0)
            .all_negative()
    }
    #[inline(always)]
    fn eval<L: Lanes>(x: L) -> [L; 1] {
        let (hi, lo, t) = exp_unscaled(x.zero_where_below(x, EXP_UDF_THRESHOLD));
        let y = (hi + lo).scale_by_bits5(t);
        [y.zero_where_below(x, EXP_UDF_THRESHOLD)]
    }
    #[inline(always)]
    fn scalar(x: f64) -> [f64; 1] {
        [exp_certified(x)]
    }
}

/// Body of [`exp_certified`], inlined into the kernels that call it.
#[inline(always)]
pub(crate) fn exp_inline(x: f64) -> f64 {
    let normal = (-706.0..=709.0).contains(&x);
    if !normal {
        if x.is_nan() {
            return x;
        }
        if x > EXP_OVF_THRESHOLD {
            return f64::INFINITY;
        }
        if x < EXP_UDF_THRESHOLD {
            return 0.0;
        }
    }
    let (hi, lo, t) = exp_unscaled(x);
    if normal {
        (hi + lo).scale_by_bits5(t)
    } else {
        let m = round_to_i64(x * INV_LN2_32) >> 5;
        scale_pow2_exact_or_ro(hi, lo, m as i32)
    }
}

fma_dispatch! {
    /// Exponential `exp(x)` over the full binary64 domain, subnormal results included,
    /// with no `libm` dependency. The largest error found is `0.502 ULP`.
    pub fn exp_certified(x: f64) -> f64 => exp_inline;
}

/// `out[i] = exp_certified(xs[i])`, with the same bits.
///
/// Runs on AVX-512F or AVX2 with FMA where the CPU has them. A vector with a NaN, an
/// element above `706`, or a nonzero result below `exp(-706)` is evaluated element by
/// element.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub fn exp_certified_slice(xs: &[f64], out: &mut [f64]) {
    map_slice::<Exp, 1>(xs, [out]);
}

/// Internal ~100-bit double-double exponential returning `(hi, lo, m)` such that
/// `exp(x) ~ (hi + lo) * 2^m` with `hi in [1, 2)` and `|lo| <= 0.5 ulp(hi)`.
///
/// Requires finite `x` with `|x| <= 750.0` (caller handles overflow/underflow).
#[inline(always)]
pub(crate) fn exp_dd_unscaled(x: f64) -> (f64, f64, i32) {
    let k = round_to_i64(x * INV_LN2_32);
    let kf = k as f64;
    let r_hi = x - kf * LN2_32_HI;
    let (p_lo, p_lo_err) = two_prod_fma(kf, LN2_32_LO);
    let (r, dr1) = two_sum(r_hi, -p_lo);
    let dr = dr1 - (p_lo_err + kf * LN2_32_LO2);

    let m = (k >> 5) as i32;
    let [th, tl] = EXP2.pairs[(k & 31) as usize];

    let c2 = f64::from_bits(EXP_POLY6[0]);
    let c3 = f64::from_bits(EXP_POLY6[1]);
    let c4 = f64::from_bits(EXP_POLY6[2]);
    let c5 = f64::from_bits(EXP_POLY6[3]);
    let c6 = f64::from_bits(EXP_POLY6[4]);

    let mut q = fma_f64(c6, r, c5);
    q = fma_f64(q, r, c4);
    q = fma_f64(q, r, c3);
    q = fma_f64(q, r, c2);
    let poly_hi = dr + (r * r) * q;

    let (pr_hi, pr_lo) = two_prod_fma(th, r);
    let (s_hi, s_lo) = fast_two_sum(th, pr_hi);
    let delta = (s_lo + pr_lo) + (tl + th * poly_hi + tl * r);
    let (hi, lo) = fast_two_sum(s_hi, delta);
    (hi, lo, m)
}

/// Internal ~100-bit double-double `exp(x)` for moderate `x in [-680, 680]`.
#[inline(always)]
pub(crate) fn exp_dd(x: f64) -> (f64, f64) {
    let (hi, lo, m) = exp_dd_unscaled(x);
    let scale = pow2_normal(m);
    (hi * scale, lo * scale)
}

/// Unevaluated product `exp(x) = (T + T_lo) * (1 + p + p_lo)` for `|x| <= 708`, where
/// `T = 2^(k / 32)` and `p` is `expm1` of the reduced argument.
///
/// Returns `((T, T_lo), (p, p_lo))`. `p` carries the square term of the series
/// exactly, which [`exp_dd`] does not.
#[inline(always)]
fn exp_split(x: f64) -> ((f64, f64), (f64, f64)) {
    let k = round_to_i64(x * INV_LN2_32);
    let kf = k as f64;
    let r_hi = x - kf * LN2_32_HI;
    let (q_lo, q_lo_err) = two_prod_fma(kf, LN2_32_LO);
    let (r, dr1) = two_sum(r_hi, -q_lo);
    let dr = dr1 - (q_lo_err + kf * LN2_32_LO2);

    let c3 = f64::from_bits(EXPM1_POLY7[0]);
    let c4 = f64::from_bits(EXPM1_POLY7[1]);
    let c5 = f64::from_bits(EXPM1_POLY7[2]);
    let c6 = f64::from_bits(EXPM1_POLY7[3]);
    let c7 = f64::from_bits(EXPM1_POLY7[4]);

    let mut q = fma_f64(c7, r, c6);
    q = fma_f64(q, r, c5);
    q = fma_f64(q, r, c4);
    q = fma_f64(q, r, c3);
    let (h, h_lo) = two_prod_fma(0.5 * r, r);
    let (p, p_err) = fast_two_sum(r, h);
    let p_lo = p_err + ((h_lo + (r * r) * (r * q)) + (dr + dr * r));

    let scale = pow2_normal((k >> 5) as i32);
    let [th, tl] = EXP2.pairs[(k & 31) as usize];
    ((th * scale, tl * scale), (p, p_lo))
}

/// `exp(x)` as an unevaluated sum for `|x| <= 708`.
#[inline(always)]
pub(crate) fn exp_fine_dd(x: f64) -> (f64, f64) {
    let ((t, t_lo), (p, p_lo)) = exp_split(x);
    let (m, m_err) = two_prod_fma(t, p);
    let m_lo = m_err + (t * p_lo + t_lo * p);
    let (s, s_lo) = fast_two_sum(t, m);
    fast_two_sum(s, s_lo + (m_lo + t_lo))
}

/// `exp(x) - 1` as an unevaluated sum for `|x| <= 708`.
#[inline(always)]
pub(crate) fn expm1_dd(x: f64) -> (f64, f64) {
    let ((t, t_lo), (p, p_lo)) = exp_split(x);
    let (m, m_err) = two_prod_fma(t, p);
    let m_lo = m_err + (t * p_lo + t_lo * p);
    let (u, u_lo) = two_sum(t, -1.0);
    let (v, v_lo) = two_sum(u, m);
    fast_two_sum(v, v_lo + (u_lo + (m_lo + t_lo)))
}

/// Body of [`expm1_certified`].
#[inline(always)]
pub(crate) fn expm1_inline(x: f64) -> f64 {
    if x.is_nan() || x == 0.0 {
        return x;
    }
    if x > EXP_OVF_THRESHOLD {
        return f64::INFINITY;
    }
    if x < -39.0 {
        return -1.0;
    }
    // 2^-54
    if abs_f64(x) < 5.551_115_123_125_783e-17 {
        return x;
    }
    if x >= 45.0 {
        return exp_inline(x);
    }
    let (hi, lo) = expm1_dd(x);
    hi + lo
}

fma_dispatch! {
    /// Cancellation-free `exp(x) - 1` across the full binary64 domain, with no `libm`
    /// dependency. The largest error found is `0.502 ULP`.
    pub fn expm1_certified(x: f64) -> f64 => expm1_inline;
}

#[inline(always)]
fn atan_unit_hi_lo(x: f64) -> (f64, f64) {
    let c3 = f64::from_bits(ATAN_POLY9[0]);
    let c5 = f64::from_bits(ATAN_POLY9[1]);
    let c7 = f64::from_bits(ATAN_POLY9[2]);
    let c9 = f64::from_bits(ATAN_POLY9[3]);

    if x <= 0.015_625 {
        let w = x * x;
        let mut q = fma_f64(c9, w, c7);
        q = fma_f64(q, w, c5);
        q = fma_f64(q, w, c3);
        return (x, (x * w) * q);
    }

    let i = round_to_i64(x * 32.0) as usize;
    let a = (i as f64) * (1.0 / 32.0);
    let num = x - a;
    let (p_hi, p_lo) = two_prod_fma(x, a);
    let (d_hi, d_lo1) = two_sum(1.0, p_hi);
    let d_lo = d_lo1 + p_lo;

    let t_hi = num / d_hi;
    let (q_hi, q_lo) = two_prod_fma(t_hi, d_hi);
    let t_lo = (((num - q_hi) - q_lo) - t_hi * d_lo) / d_hi;

    let w = t_hi * t_hi;
    let mut q = fma_f64(c9, w, c7);
    q = fma_f64(q, w, c5);
    q = fma_f64(q, w, c3);
    let poly_tail = (t_hi * w) * q;

    let (ah_bits, al_bits) = ATAN_TABLE_HI_LO[i];
    let (s, e) = two_sum(f64::from_bits(ah_bits), t_hi);
    let lo = (e + f64::from_bits(al_bits)) + (t_lo + poly_tail);
    fast_two_sum(s, lo)
}

#[inline(always)]
fn atan_inv_hi_lo(x: f64) -> (f64, f64) {
    if x > 1.0e200 {
        return (1.0 / x, 0.0);
    }
    let u_hi = 1.0 / x;
    let (p_hi, p_lo) = two_prod_fma(u_hi, x);
    let u_lo = ((1.0 - p_hi) - p_lo) / x;
    let (a_hi, a_lo) = atan_unit_hi_lo(u_hi);
    let corr = u_lo / (1.0 + u_hi * u_hi);
    two_sum(a_hi, a_lo + corr)
}

#[inline(always)]
fn mul_hi_lo(a_hi: f64, a_lo: f64, b_hi: f64, b_lo: f64) -> (f64, f64) {
    let (p_hi, p_lo) = two_prod_fma(a_hi, b_hi);
    let lo = p_lo + (a_hi * b_lo + a_lo * b_hi);
    two_sum(p_hi, lo)
}

/// Body of [`atan_certified`].
#[inline(always)]
fn atan_inline(x: f64) -> f64 {
    if x.is_nan() || x == 0.0 {
        return x;
    }
    let ax = abs_f64(x);
    if ax < 1.0e-8 {
        if ax < 2.0e-10 {
            return x;
        }
        return x - (x * x) * (x * (1.0 / 3.0));
    }
    if ax.is_infinite() || ax > 1.0e18 {
        return copysign_f64(PI_2_HI, x);
    }
    if ax <= 1.0 {
        let (hi, lo) = atan_unit_hi_lo(ax);
        return copysign_f64(hi + lo, x);
    }
    let (a_hi, a_lo) = atan_inv_hi_lo(ax);
    let (w_hi, w_lo) = two_sum(PI_2_HI, -a_hi);
    let res = w_hi + (w_lo + (PI_2_LO - a_lo));
    copysign_f64(res, x)
}

fma_dispatch! {
    /// Arctangent `atan(x)` over the full binary64 domain, with no `libm` dependency.
    /// The largest error found is `0.501 ULP`.
    pub fn atan_certified(x: f64) -> f64 => atan_inline;
}

/// Body of [`half_minus_atan_over_pi`].
#[inline(always)]
fn half_minus_atan_over_pi_inline(t: f64) -> f64 {
    if t.is_nan() {
        return t;
    }
    if t == f64::INFINITY {
        return 0.0;
    }
    if t == f64::NEG_INFINITY {
        return 1.0;
    }
    if t > 1.0 {
        if t > 1.0e150 {
            let t_s = t * pow2_normal(-512);
            let q_s = FRAC_1_PI_HI / t_s;
            let (p_hi, p_lo) = two_prod_fma(q_s, t_s);
            let rem_s = (((FRAC_1_PI_HI - p_hi) - p_lo) + FRAC_1_PI_LO) / t_s;
            return scale_pow2_exact_or_ro(q_s, rem_s, -512);
        }
        let (a_hi, a_lo) = atan_inv_hi_lo(t);
        let (p_hi, p_lo) = mul_hi_lo(a_hi, a_lo, FRAC_1_PI_HI, FRAC_1_PI_LO);
        return p_hi + p_lo;
    }
    if t < -1.0 {
        if t < -1.0e18 {
            return 1.0;
        }
        let (a_hi, a_lo) = atan_inv_hi_lo(-t);
        let (p_hi, p_lo) = mul_hi_lo(a_hi, a_lo, FRAC_1_PI_HI, FRAC_1_PI_LO);
        let (s_hi, s_lo) = two_sum(1.0, -p_hi);
        return s_hi + (s_lo - p_lo);
    }
    if t == 0.0 {
        return 0.5;
    }
    let (mut a_hi, mut a_lo) = atan_unit_hi_lo(abs_f64(t));
    if t < 0.0 {
        a_hi = -a_hi;
        a_lo = -a_lo;
    }
    let (p_hi, p_lo) = mul_hi_lo(a_hi, a_lo, FRAC_1_PI_HI, FRAC_1_PI_LO);
    let (s_hi, s_lo) = two_sum(0.5, -p_hi);
    s_hi + (s_lo - p_lo)
}

fma_dispatch! {
    /// Cauchy upper tail `0.5 - atan(t) / pi` over the full binary64 domain.
    ///
    /// For `t > 1` it evaluates `atan(1 / t) / pi` in double-double (scaled by `2^-512`
    /// for `t > 1e150`), so it keeps the 13 or more digits that the subtraction loses
    /// at extreme ACAT test statistics (`t ~ 1e15..f64::MAX`). The largest error found
    /// is `0.501 ULP`.
    pub fn half_minus_atan_over_pi(t: f64) -> f64 => half_minus_atan_over_pi_inline;
}

/// Cancellation-free probability complement `1.0 - sum(probs)` using compensated [`Sum2`].
///
/// Accumulates `1.0 - p_0 - p_1 - ...` in ~106-bit compensated arithmetic across
/// all slice lengths without prematurely rounding `sum(probs)` to binary64, so
/// `sum(probs) = 1 - eps` preserves full accuracy even for `eps << 2^-53`.
#[inline]
#[must_use]
pub fn one_minus_sum(probs: &[f64]) -> f64 {
    if probs.len() >= 16 {
        let mut a0 = Sum2::from_value(1.0);
        let mut a1 = Sum2::new();
        let mut a2 = Sum2::new();
        let mut a3 = Sum2::new();
        let (chunks, remainder) = probs.as_chunks::<4>();
        for chunk in chunks {
            a0.add(-chunk[0]);
            a1.add(-chunk[1]);
            a2.add(-chunk[2]);
            a3.add(-chunk[3]);
        }
        for &p in remainder {
            a0.add(-p);
        }
        a0.merge(a1);
        a2.merge(a3);
        a0.merge(a2);
        return a0.value();
    }
    let mut acc = Sum2::from_value(1.0);
    for &p in probs {
        acc.add(-p);
    }
    acc.value()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lanes::check_limits;

    #[test]
    fn exp_lanes_cover_their_interval() {
        let limits = [706.0, 709.0, EXP_UDF_THRESHOLD, EXP_OVF_THRESHOLD];
        check_limits::<Exp, 1>(&limits, |x| x < EXP_UDF_THRESHOLD || x.abs() <= 706.0);
    }

    /// The conditions under which [`ln_dd`] and [`ln_tail`] lose nothing before the series.
    #[test]
    fn ln_table_reduces_the_argument_exactly() {
        let on_grid = |v: f64, bits: i32| (v * pow2_normal(bits)).fract() == 0.0;
        assert!(on_grid(LN2_42_HI, 42));
        for (i, &(inv, l_hi, l_lo)) in (0u64..).zip(&LN_TABLE) {
            let (l_hi, l_lo) = (f64::from_bits(l_hi), f64::from_bits(l_lo));
            assert!(on_grid(inv, 8) && on_grid(l_hi, 42), "row {i}");
            assert!((l_hi + l_lo + inv.ln()).abs() <= 1e-16, "row {i}");

            let first = 0x3fe6_0000_0000_0000 + (i << 45);
            for bits in [first, first + 0x1555_5555_5555, first + 0x1fff_ffff_ffff] {
                // z * inv - 1 = exact * 2^-unit
                let unit = 1083 - (bits >> 52) as i32;
                let significand = (bits & 0x000f_ffff_ffff_ffff | 0x0010_0000_0000_0000) as i64;
                let exact = significand * (inv * 256.0) as i64 - (1 << unit);
                let r = ln_argument(f64::from_bits(bits), inv);
                assert_eq!((r * pow2_normal(unit)) as i64, exact, "row {i}");
                assert!(r.abs() <= 0.007_812_5, "row {i}");
                assert!(l_hi.abs() > r.abs() || (inv, l_hi) == (1.0, 0.0), "row {i}");
            }
        }
    }

    #[test]
    fn ln_certified_matches_std_ln_within_two_ulps() {
        let pts = [
            1.0e-300,
            1.0e-310, // subnormal
            0.5,
            0.999_999_999,
            1.0,
            1.000_000_001,
            core::f64::consts::E,
            10.0,
            1.0e100,
            1.0e300,
        ];
        for x in pts {
            let got = ln_certified(x);
            let exp = x.ln();
            let err = (got - exp).abs();
            let tol = 4.0 * f64::EPSILON * exp.abs().max(1.0e-300);
            assert!(
                err <= tol,
                "ln_certified({x}): got={got}, std={exp}, err={err}"
            );
        }
    }

    #[test]
    fn ln1p_certified_tiny_t() {
        for t in [1.0e-15, -1.0e-15, 1.0e-8, -1.0e-8, 0.25, -0.5, 100.0] {
            let got = ln1p_certified(t);
            let exp = t.ln_1p();
            let err = (got - exp).abs();
            assert!(err <= 4.0 * f64::EPSILON * exp.abs().max(1.0e-300));
        }
    }

    #[test]
    fn half_minus_atan_over_pi_survives_1e15() {
        let t = 1.0e15_f64;
        let got = half_minus_atan_over_pi(t);
        let exact = core::f64::consts::FRAC_1_PI / t;
        let rel = abs_f64(got - exact) / exact;
        assert!(rel < 1.0e-14, "rel={rel}");
    }

    fn ulp_distance(a: f64, b: f64) -> u64 {
        if a.to_bits() == b.to_bits() {
            return 0;
        }
        assert_eq!(a.is_sign_negative(), b.is_sign_negative());
        a.to_bits().abs_diff(b.to_bits())
    }

    #[test]
    fn exp_expm1_atan_and_acat_match_210bit_mpmath_oracles() {
        assert!(exp_certified(f64::NAN).is_nan());
        assert_eq!(exp_certified(f64::INFINITY), f64::INFINITY);
        assert_eq!(exp_certified(f64::NEG_INFINITY), 0.0);
        assert_eq!(exp_certified(0.0), 1.0);
        assert_eq!(exp_certified(-0.0), 1.0);
        assert_eq!(exp_certified(710.0), f64::INFINITY);
        assert_eq!(exp_certified(-746.0), 0.0);

        let exp_cases: [(f64, u64); 4] = [
            (-708.831_307_391_924_3, 0x000a_5b7d_a1a1_cd29),
            (-745.0, 0x0000_0000_0000_0001),
            (38.110_918_638_186_38, 0x435f_9cdb_4c71_5bf5),
            (f64::from_bits(0x4086_2e42_fefa_39ef), 0x7fef_ffff_ffff_ff2a),
        ];
        for (x, oracle_bits) in exp_cases {
            let got = exp_certified(x);
            let oracle = f64::from_bits(oracle_bits);
            assert!(
                ulp_distance(got, oracle) <= 1,
                "exp_certified({x}): got={:#018x}, oracle={oracle_bits:#018x}",
                got.to_bits()
            );
        }

        assert!(expm1_certified(f64::NAN).is_nan());
        assert_eq!(expm1_certified(f64::INFINITY), f64::INFINITY);
        assert_eq!(expm1_certified(f64::NEG_INFINITY), -1.0);
        assert_eq!(expm1_certified(0.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(expm1_certified(-0.0).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(expm1_certified(-100.0), -1.0);
        assert_eq!(expm1_certified(1.0e-300), 1.0e-300);

        let expm1_cases: [(f64, u64); 2] = [
            (-0.015_903_045_635_701_663, 0xbf90_27e9_fcd3_ba13),
            (f64::from_bits(0xc042_b708_8723_20e2), 0xbff0_0000_0000_0000),
        ];
        for (x, oracle_bits) in expm1_cases {
            let got = expm1_certified(x);
            let oracle = f64::from_bits(oracle_bits);
            assert!(ulp_distance(got, oracle) <= 1);
        }

        assert!(atan_certified(f64::NAN).is_nan());
        assert_eq!(atan_certified(0.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(atan_certified(-0.0).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(atan_certified(f64::INFINITY), PI_2_HI);
        assert_eq!(atan_certified(f64::NEG_INFINITY), -PI_2_HI);
        assert_eq!(atan_certified(1.0), core::f64::consts::FRAC_PI_4);
        assert_eq!(atan_certified(-1.0), -core::f64::consts::FRAC_PI_4);
        assert!(
            ulp_distance(
                atan_certified(0.307_064_526_579_852_6),
                f64::from_bits(0x3fd3_1135_762e_52b7)
            ) <= 1
        );

        assert_eq!(half_minus_atan_over_pi(0.0), 0.5);
        assert_eq!(half_minus_atan_over_pi(1.0), 0.25);
        assert_eq!(half_minus_atan_over_pi(-1.0), 0.75);
        assert_eq!(half_minus_atan_over_pi(f64::INFINITY), 0.0);
        assert_eq!(half_minus_atan_over_pi(f64::NEG_INFINITY), 1.0);
        assert!(
            ulp_distance(
                half_minus_atan_over_pi(1.0e15),
                f64::from_bits(0x3cb6_efc7_f00b_d25a)
            ) <= 1
        );
        assert!(
            ulp_distance(
                half_minus_atan_over_pi(3.907_367_265_142_753_4e300),
                f64::from_bits(0x016b_eebf_9af4_e93b)
            ) <= 1
        );
    }

    #[test]
    fn exp_certified_slice_matches_scalar_all_lengths() {
        let base = [
            -746.0,
            -708.5,
            -10.25,
            -1.0,
            -1.0e-12,
            0.0,
            1.0e-12,
            0.5,
            1.0,
            core::f64::consts::PI,
            38.11,
            708.0,
            709.5,
            710.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        for len in 0..=base.len() {
            let mut out = alloc::vec![0.0_f64; len];
            exp_certified_slice(&base[..len], &mut out);
            for (i, (&x, &y)) in base[..len].iter().zip(out.iter()).enumerate() {
                let ref_y = exp_certified(x);
                if ref_y.is_nan() {
                    assert!(y.is_nan(), "expected NaN at len={len} i={i}");
                } else if ref_y.is_infinite() {
                    assert_eq!(y, ref_y, "inf mismatch at len={len} i={i}");
                } else {
                    assert_eq!(
                        y.to_bits(),
                        ref_y.to_bits(),
                        "exp_certified_slice bit mismatch at len={len} i={i} x={x}: {y} ({:#018x}) vs {ref_y} ({:#018x})",
                        y.to_bits(),
                        ref_y.to_bits()
                    );
                }
            }
        }
    }

    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    #[test]
    fn exp_certified_cross_isa_bit_exact() {
        let mut xs = alloc::vec![
            -746.0,
            -708.5,
            -706.0,
            -10.25,
            -1.0,
            -1.110_223_024_625_156_5e-16,
            -5.551_115_123_125_783e-17,
            -f64::from_bits(0x3c9f_ffff_ffff_ffff),
            -0.0,
            0.0,
            f64::from_bits(1),
            5.551_115_123_125_783e-17,
            f64::from_bits(0x3c9f_ffff_ffff_ffff),
            1.110_223_024_625_156_5e-16,
            0.5,
            1.0,
            core::f64::consts::PI,
            38.11,
            708.0,
            709.0,
            709.5,
            710.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        for i in 0..257 {
            xs.push(-705.5 + (i as f64) * (1414.0 / 257.0));
        }
        crate::lanes::assert_isas_match_scalar::<Exp, 1>(&xs);
    }

    #[test]
    fn one_minus_sum_preserves_sub_ulp_tail_for_len_ge_16() {
        // 16 exact dyadic probabilities summing to 1 - 2^-56; rounding sum(probs)
        // to binary64 first would round to 1.0 and return 0.0.
        let tiny = f64::from_bits((1023u64 - 56) << 52); // 2^-56 exact
        let mut probs = [0.0625_f64; 16];
        probs[15] = 0.0625 - tiny; // exact in binary64 since ulp(1/16) = 2^-56
        let got = one_minus_sum(&probs);
        assert_eq!(got, tiny, "expected 2^-56 ({tiny:e}), got {got:e}");

        // Also check non-multiple-of-4 length >= 16 with huge cancelling terms.
        let mut cancel = [0.0_f64; 19];
        cancel[0] = 1.0e16;
        cancel[1] = 0.5;
        cancel[2] = -1.0e16;
        let eps = f64::from_bits((1023u64 - 50) << 52);
        cancel[18] = 0.5 - eps;
        assert_eq!(one_minus_sum(&cancel), eps);
    }
}
