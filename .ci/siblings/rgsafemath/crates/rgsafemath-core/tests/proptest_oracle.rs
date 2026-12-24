// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Property-based tests auditing `rgsafemath-core` against the zero-dependency
//! exact infinite-precision dyadic-rational oracle.

use proptest::prelude::*;
use rgsafemath_core::{
    Interval, OzakiMode, Sum2, dot_k, dot2, dot2_dekker, dot2_seq, exact_dot_f64, exact_fma_ro,
    exact_sum_f64, gamma, ozaki2_dot, ozaki2_gemm, sum_k, sum2, sum2_seq, two_prod, two_prod_fma,
    two_sum, unit_roundoff,
};

fn finite_normal() -> impl Strategy<Value = f64> {
    (-1.0e12_f64..1.0e12_f64).prop_filter("finite", |x| x.is_finite())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    #[test]
    fn two_sum_exact_against_oracle(a in finite_normal(), b in finite_normal()) {
        let (s, e) = two_sum(a, b);
        prop_assert!(s.is_finite() && e.is_finite());
        prop_assert_eq!(s.to_bits(), (a + b).to_bits());
        prop_assert!(dyadic_sum_equals(s, e, a, b));
        // (fl(a+b), 0) satisfies a rounded-sum comparison even when e is dropped.
        if e != 0.0 {
            prop_assert!(!dyadic_sum_equals(s, 0.0, a, b));
        }
    }

    #[test]
    fn two_prod_fma_matches_dekker_on_normal_range(
        a in -1.0e100_f64..1.0e100_f64,
        b in -1.0e100_f64..1.0e100_f64,
    ) {
        let (pf, ef) = two_prod_fma(a, b);
        let (pd, ed) = two_prod(a, b);
        prop_assert_eq!(pf.to_bits(), (a * b).to_bits());
        prop_assert_eq!(pd.to_bits(), (a * b).to_bits());
        prop_assert!(dyadic_product_equals(pf, ef, a, b));
        prop_assert!(dyadic_product_equals(pd, ed, a, b));
        if ef != 0.0 {
            prop_assert!(!dyadic_product_equals(pf, 0.0, a, b));
        }
        if ed != 0.0 {
            prop_assert!(!dyadic_product_equals(pd, 0.0, a, b));
        }
    }

    #[test]
    fn exact_fma_ro_matches_ieee_mul_add(
        a in -1.0e100_f64..1.0e100_f64,
        b in -1.0e100_f64..1.0e100_f64,
        c in -1.0e100_f64..1.0e100_f64,
    ) {
        prop_assert_eq!(exact_fma_ro(a, b, c).to_bits(), a.mul_add(b, c).to_bits());
    }

    #[test]
    fn sum2_satisfies_oro_bound(vals in prop::collection::vec(finite_normal(), 1..128)) {
        let exact = exact_sum_f64(&vals);
        let got_simd = sum2(&vals);
        let got_seq = sum2_seq(&vals);
        let cond_sum: f64 = vals.iter().map(|x| x.abs()).sum();
        let g = gamma(vals.len());
        let bound = unit_roundoff() * exact.abs() + g * g * cond_sum + 4.0 * unit_roundoff() * exact.abs();
        prop_assert!((got_simd - exact).abs() <= bound, "simd err={} > {}", (got_simd - exact).abs(), bound);
        prop_assert!((got_seq - exact).abs() <= bound, "seq err={} > {}", (got_seq - exact).abs(), bound);
    }

    #[test]
    fn dot2_and_ozaki_satisfy_certified_bounds(
        len in 1usize..65,
        seed in any::<u64>(),
    ) {
        let mut x = Vec::with_capacity(len);
        let mut y = Vec::with_capacity(len);
        let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        for _ in 0..len {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let a = (((s >> 11) as f64) / ((1u64 << 53) as f64) - 0.5) * 1.0e6;
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let b = (((s >> 11) as f64) / ((1u64 << 53) as f64) - 0.5) * 1.0e6;
            x.push(a);
            y.push(b);
        }
        let exact = exact_dot_f64(&x, &y);
        let d_simd = dot2(&x, &y);
        let d_seq = dot2_seq(&x, &y);
        let d_dek = dot2_dekker(&x, &y);
        let d_k3 = dot_k(&x, &y, 3);
        let (oz, bnd, _) = ozaki2_dot(&x, &y, OzakiMode::Certified);
        let iv = Interval::dot_enclosure(&x, &y);

        prop_assert!(iv.lo <= exact && exact <= iv.hi);
        prop_assert!((oz - exact).abs() <= bnd.unwrap());
        let abs_dot: f64 = x.iter().zip(&y).map(|(a, b)| a.abs() * b.abs()).sum();
        let g = gamma(2 * len);
        let oro_bound = 2.0 * unit_roundoff() * exact.abs() + g * g * abs_dot;
        prop_assert!((d_simd - exact).abs() <= oro_bound);
        prop_assert!((d_seq - exact).abs() <= oro_bound);
        prop_assert!((d_dek - exact).abs() <= oro_bound);
        prop_assert!((d_k3 - exact).abs() <= oro_bound);
    }

    #[test]
    fn sum2_merge_matches_single_pass(
        a in prop::collection::vec(-1.0e6_f64..1.0e6_f64, 0..64),
        b in prop::collection::vec(-1.0e6_f64..1.0e6_f64, 0..64),
    ) {
        let mut acc_a = Sum2::new();
        for &v in &a { acc_a.add(v); }
        let mut acc_b = Sum2::new();
        for &v in &b { acc_b.add(v); }
        acc_a.merge(acc_b);

        let mut all = a;
        all.extend_from_slice(&b);
        let exact = exact_sum_f64(&all);
        let abs_s: f64 = all.iter().map(|v| v.abs()).sum();
        let g = gamma(all.len().max(1));
        let bound = 4.0 * unit_roundoff() * exact.abs() + g * g * abs_s + f64::EPSILON;
        prop_assert!((acc_a.value() - exact).abs() <= bound);
    }
}

#[test]
fn ozaki2_gemm_nonfinite_propagation() {
    let a = [1.0, f64::NAN, 2.0, 3.0];
    let b = [1.0, 0.0, 0.0, 1.0];
    let g = ozaki2_gemm(&a, &b, 2, 2, 2, OzakiMode::Certified);
    assert!(g.value[0].is_nan());
    assert!(g.value[1].is_nan());
    assert_eq!(g.value[2].to_bits(), 2.0f64.to_bits());
    assert_eq!(g.value[3].to_bits(), 3.0f64.to_bits());
    assert!(g.abs_bound.as_ref().unwrap()[0].is_nan());

    // Row-major 2x2. inf*0 is NaN, a pure inf column is +inf, and the
    // finite column stays the exact integer product.
    let a = [f64::INFINITY, 0.0, 1.0, 2.0];
    let b = [0.0, 1.0, 1.0, 1.0];
    let g = ozaki2_gemm(&a, &b, 2, 2, 2, OzakiMode::Certified);
    assert!(g.value[0].is_nan());
    assert_eq!(g.value[1].to_bits(), f64::INFINITY.to_bits());
    assert_eq!(g.value[2].to_bits(), 2.0f64.to_bits());
    assert_eq!(g.value[3].to_bits(), 3.0f64.to_bits());
    let bound = g.abs_bound.as_ref().unwrap();
    assert!(bound[0].is_nan());
    assert_eq!(bound[1].to_bits(), f64::INFINITY.to_bits());
}

#[test]
fn two_sum_and_two_prod_keep_nonzero_residuals() {
    let a = f64::from_bits(0x4340_0000_0000_0000); // 2^53
    let b = 1.0;
    let (s, e) = two_sum(a, b);
    assert_eq!(s.to_bits(), a.to_bits());
    assert_eq!(e.to_bits(), 1.0f64.to_bits());
    assert!(dyadic_sum_equals(s, e, a, b));
    assert!(!dyadic_sum_equals(s, 0.0, a, b));
    // The rounded oracle still matches after the residual is dropped.
    assert_eq!(
        exact_sum_f64(&[a, b]).to_bits(),
        exact_sum_f64(&[s, 0.0]).to_bits()
    );

    let (s, e) = two_sum(-0.0, -0.0);
    assert_eq!(s.to_bits(), (-0.0f64).to_bits());
    assert_eq!(e.to_bits(), 0.0f64.to_bits());
    assert!(dyadic_sum_equals(s, e, -0.0, -0.0));

    let tiny = f64::from_bits(1);
    let (s, e) = two_sum(tiny, tiny);
    assert_eq!(s.to_bits(), 2);
    assert_eq!(e.to_bits(), 0);
    assert!(dyadic_sum_equals(s, e, tiny, tiny));

    let (s, e) = two_sum(1.0, -1.0);
    assert_eq!(s.to_bits(), 0);
    assert_eq!(e.to_bits(), 0);
    assert!(dyadic_sum_equals(s, e, 1.0, -1.0));

    let u = f64::from_bits(0x3ff0_0000_0000_0001); // 1 + 2^-52
    let (p, e) = two_prod(u, u);
    let (pf, ef) = two_prod_fma(u, u);
    assert_ne!(e, 0.0);
    assert!(dyadic_product_equals(p, e, u, u));
    assert!(dyadic_product_equals(pf, ef, u, u));
    assert!(!dyadic_product_equals(p, 0.0, u, u));
    assert!(!dyadic_product_equals(pf, 0.0, u, u));
}

const WIDE: usize = 40;

#[derive(Clone, Copy)]
struct Wide {
    neg: bool,
    limb: [u64; WIDE],
}

fn split_f64(x: f64) -> (bool, u64, i32) {
    let bits = x.to_bits();
    let neg = (bits >> 63) != 0;
    let biased = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    if biased == 0 {
        (neg, frac, -1074)
    } else {
        (neg, (1u64 << 52) | frac, biased - 1023 - 52)
    }
}

fn exp_of(x: f64) -> Option<i32> {
    let (neg, sig, exp) = split_f64(x);
    let _ = neg;
    if x.to_bits() & 0x7ff0_0000_0000_0000 == 0x7ff0_0000_0000_0000 {
        return None;
    }
    if sig == 0 { None } else { Some(exp) }
}

fn add_u64_shifted(limb: &mut [u64; WIDE], sig: u64, shift: u32) {
    if sig == 0 {
        return;
    }
    let w = (shift / 64) as usize;
    let b = shift % 64;
    let mut cur = (sig as u128) << b;
    let mut i = w;
    while cur != 0 {
        assert!(i < WIDE, "dyadic limb overflow");
        cur += limb[i] as u128;
        limb[i] = cur as u64;
        cur >>= 64;
        i += 1;
    }
}

fn add_u128_shifted(limb: &mut [u64; WIDE], sig: u128, shift: u32) {
    add_u64_shifted(limb, sig as u64, shift);
    add_u64_shifted(limb, (sig >> 64) as u64, shift + 64);
}

fn wide_from(x: f64, min_exp: i32) -> Wide {
    let (neg, sig, exp) = split_f64(x);
    if sig == 0 || !x.is_finite() {
        return Wide {
            neg: false,
            limb: [0; WIDE],
        };
    }
    let mut limb = [0u64; WIDE];
    add_u64_shifted(&mut limb, sig, (exp - min_exp) as u32);
    Wide { neg, limb }
}

fn wide_zero() -> Wide {
    Wide {
        neg: false,
        limb: [0; WIDE],
    }
}

fn limb_is_zero(a: &[u64; WIDE]) -> bool {
    a.iter().all(|&w| w == 0)
}

fn cmp_limb(a: &[u64; WIDE], b: &[u64; WIDE]) -> std::cmp::Ordering {
    for i in (0..WIDE).rev() {
        if a[i] != b[i] {
            return a[i].cmp(&b[i]);
        }
    }
    std::cmp::Ordering::Equal
}

fn add_limb(a: &[u64; WIDE], b: &[u64; WIDE]) -> [u64; WIDE] {
    let mut out = [0u64; WIDE];
    let mut carry = 0u128;
    for i in 0..WIDE {
        carry += u128::from(a[i]) + u128::from(b[i]);
        out[i] = carry as u64;
        carry >>= 64;
    }
    assert!(carry == 0, "dyadic add overflow");
    out
}

fn sub_limb(a: &[u64; WIDE], b: &[u64; WIDE]) -> [u64; WIDE] {
    let mut out = [0u64; WIDE];
    let mut borrow = 0u64;
    for i in 0..WIDE {
        let (d1, b1) = a[i].overflowing_sub(b[i]);
        let (d2, b2) = d1.overflowing_sub(borrow);
        out[i] = d2;
        borrow = u64::from(b1 || b2);
    }
    assert!(borrow == 0, "dyadic sub underflow");
    out
}

fn combine(a: Wide, b: Wide) -> Wide {
    if limb_is_zero(&a.limb) {
        return b;
    }
    if limb_is_zero(&b.limb) {
        return a;
    }
    if a.neg == b.neg {
        Wide {
            neg: a.neg,
            limb: add_limb(&a.limb, &b.limb),
        }
    } else {
        match cmp_limb(&a.limb, &b.limb) {
            std::cmp::Ordering::Equal => wide_zero(),
            std::cmp::Ordering::Greater => Wide {
                neg: a.neg,
                limb: sub_limb(&a.limb, &b.limb),
            },
            std::cmp::Ordering::Less => Wide {
                neg: b.neg,
                limb: sub_limb(&b.limb, &a.limb),
            },
        }
    }
}

fn same_wide(a: Wide, b: Wide) -> bool {
    a.neg == b.neg && a.limb == b.limb
}

fn min_exp_of(vals: &[i32]) -> i32 {
    vals.iter().copied().min().unwrap_or(0)
}

fn dyadic_sum_equals(s: f64, e: f64, a: f64, b: f64) -> bool {
    if !s.is_finite() || !e.is_finite() || !a.is_finite() || !b.is_finite() {
        return false;
    }
    let exps: Vec<i32> = [s, e, a, b].into_iter().filter_map(exp_of).collect();
    let min_exp = min_exp_of(&exps);
    let left = combine(wide_from(s, min_exp), wide_from(e, min_exp));
    let right = combine(wide_from(a, min_exp), wide_from(b, min_exp));
    same_wide(left, right)
}

fn dyadic_product_equals(p: f64, e: f64, a: f64, b: f64) -> bool {
    if !p.is_finite() || !e.is_finite() || !a.is_finite() || !b.is_finite() {
        return false;
    }
    let (na, sa, ea) = split_f64(a);
    let (nb, sb, eb) = split_f64(b);
    let sig = u128::from(sa) * u128::from(sb);
    let mut exps: Vec<i32> = [p, e].into_iter().filter_map(exp_of).collect();
    if sig != 0 {
        exps.push(ea + eb);
    }
    let min_exp = min_exp_of(&exps);
    let mut prod = wide_zero();
    if sig != 0 {
        add_u128_shifted(&mut prod.limb, sig, (ea + eb - min_exp) as u32);
        prod.neg = na ^ nb;
    }
    let left = combine(wide_from(p, min_exp), wide_from(e, min_exp));
    same_wide(left, prod)
}

#[test]
fn sum_k_and_dot_k_edge_cases() {
    assert_eq!(sum_k(&[], 3), 0.0);
    assert_eq!(dot_k(&[], &[], 3), 0.0);
    let x = [1.0e30, 1.0e15, 2.0, -1.0e30, -1.0e15];
    let y = [1.0, 1.0, 3.0, 1.0, 1.0];
    assert_eq!(dot_k(&x, &y, 4), 6.0);
}
