// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Exact 82_064-case directed-rounding oracle for finite `Interval` arithmetic.
//!
//! Deterministic pure-Rust generator covering 12_000 full-exponent finite
//! intervals (including subnormals and near-MAX values), the 18-by-18 extreme
//! IEEE-754 endpoint grid, and 4_096 standard-normal intervals (16_420 rows,
//! 82_064 operation checks). Expected endpoints are the narrowest binary64
//! bounds of the exact dyadic rational, computed here with integer significands.

use rgsafemath_core::Interval;
use std::cmp::Ordering;
use std::time::Instant;

const LIMBS: usize = 36;
const SIGN: u64 = 1 << 63;
const GRID18_BITS: [u64; 18] = [
    0x0000_0000_0000_0000, // +0.0
    0x8000_0000_0000_0000, // -0.0
    0x0000_0000_0000_0001, // +2^-1074 (smallest subnormal)
    0x8000_0000_0000_0001, // -2^-1074
    0x0010_0000_0000_0000, // +2^-1022 (smallest normal)
    0x8010_0000_0000_0000, // -2^-1022
    0x0370_0000_0000_0000, // +2^-968
    0x8370_0000_0000_0000, // -2^-968
    0x3fe0_0000_0000_0000, // +0.5
    0xbfe0_0000_0000_0000, // -0.5
    0x3ff0_0000_0000_0000, // +1.0
    0xbff0_0000_0000_0000, // -1.0
    0x3ff0_0000_0000_0001, // +(1 + 2^-52)
    0xbff0_0000_0000_0001, // -(1 + 2^-52)
    0x7c90_0000_0000_0000, // +2^970
    0xfc90_0000_0000_0000, // -2^970
    0x7fef_ffff_ffff_ffff, // +f64::MAX
    0xffef_ffff_ffff_ffff, // -f64::MAX
];

#[test]
fn tight_oracle_matches_all_82064_cases() {
    let rows = inputs();
    assert_eq!(rows.len(), 16_420, "input row count");
    sanity_oracle();

    let mut div_cases = 0usize;
    for (i, row) in rows.iter().enumerate() {
        let (a0, a1, b0, b1) = *row;
        check_pair(0, i, a0, a1, b0, b1, oracle_add(a0, a1, b0, b1));
        check_pair(1, i, a0, a1, b0, b1, oracle_sub(a0, a1, b0, b1));
        check_pair(2, i, a0, a1, b0, b1, oracle_mul(a0, a1, b0, b1));
        if b0 != 0.0 {
            div_cases += 1;
            check_pair(3, i, a0, a1, b0, b1, oracle_div(a0, a1, b0));
        }
        check_pair(4, i, a0, a1, b0, b1, oracle_square(a0, a1));
    }
    let total = rows.len() * 4 + div_cases;
    assert_eq!(div_cases, 16_384);
    assert_eq!(total, 82_064);
}

fn check_pair(op: u32, i: usize, a0: f64, a1: f64, b0: f64, b1: f64, (elo, ehi): (f64, f64)) {
    let got = apply(op, a0, a1, b0, b1);
    assert!(
        same_endpoint(got.0, elo) && same_endpoint(got.1, ehi),
        "op {op} row {i} inputs {:x} {:x} {:x} {:x} got {:x} {:x} expected {:x} {:x}",
        a0.to_bits(),
        a1.to_bits(),
        b0.to_bits(),
        b1.to_bits(),
        got.0.to_bits(),
        got.1.to_bits(),
        elo.to_bits(),
        ehi.to_bits()
    );
}

fn same_endpoint(got: f64, expected: f64) -> bool {
    got.to_bits() == expected.to_bits()
}

fn total_min(a: f64, b: f64) -> f64 {
    if a.total_cmp(&b).is_le() { a } else { b }
}

fn total_max(a: f64, b: f64) -> f64 {
    if a.total_cmp(&b).is_ge() { a } else { b }
}

fn apply(op: u32, a0: f64, a1: f64, b0: f64, b1: f64) -> (f64, f64) {
    let x = Interval { lo: a0, hi: a1 };
    let y = Interval { lo: b0, hi: b1 };
    let z = match op {
        0 => x + y,
        1 => x - y,
        2 => x * y,
        3 => x.div_scalar(b0),
        _ => x.square(),
    };
    (z.lo, z.hi)
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn rand_finite_nonzero(state: &mut u64) -> f64 {
    loop {
        let r = splitmix64(state);
        let sign = r & SIGN;
        let exp = (r >> 52) & 0x7ff;
        let frac = r & ((1u64 << 52) - 1);
        if exp == 0x7ff {
            continue;
        }
        let bits = sign | (exp << 52) | frac;
        let val = f64::from_bits(bits);
        if val != 0.0 {
            return val;
        }
    }
}

fn rand_normal_pair(state: &mut u64) -> (f64, f64) {
    let u1 = (((splitmix64(state) >> 11) + 1) as f64) / ((1u64 << 53) as f64 + 1.0);
    let u2 = ((splitmix64(state) >> 11) as f64) / ((1u64 << 53) as f64);
    let rad = (-2.0 * u1.ln()).sqrt();
    let theta = core::f64::consts::TAU * u2;
    (rad * theta.cos(), rad * theta.sin())
}

fn ordered_pair(u: f64, v: f64) -> (f64, f64) {
    if u <= v { (u, v) } else { (v, u) }
}

fn inputs() -> Vec<(f64, f64, f64, f64)> {
    let mut state = 1_122_346_u64;
    let mut rows = Vec::with_capacity(16_420);

    // 12_000 full-exponent finite intervals (including subnormals and near-MAX).
    for _ in 0..12_000 {
        let (a0, a1) = ordered_pair(
            rand_finite_nonzero(&mut state),
            rand_finite_nonzero(&mut state),
        );
        let (b0, b1) = ordered_pair(
            rand_finite_nonzero(&mut state),
            rand_finite_nonzero(&mut state),
        );
        rows.push((a0, a1, b0, b1));
    }

    // 18-by-18 extreme IEEE-754 point-interval grid (324 rows, 36 with b0 == 0).
    for &u_bits in &GRID18_BITS {
        let u = f64::from_bits(u_bits);
        for &v_bits in &GRID18_BITS {
            let v = f64::from_bits(v_bits);
            rows.push((u, u, v, v));
        }
    }

    // 4_096 standard-normal intervals with nonzero b0.
    for _ in 0..4_096 {
        let (x0, x1) = rand_normal_pair(&mut state);
        let (mut y0, mut y1) = rand_normal_pair(&mut state);
        while y0 == 0.0 || y1 == 0.0 {
            (y0, y1) = rand_normal_pair(&mut state);
        }
        let (a0, a1) = ordered_pair(x0, x1);
        let (b0, b1) = ordered_pair(y0, y1);
        rows.push((a0, a1, b0, b1));
    }

    rows
}

fn sanity_oracle() {
    let (lo, hi) = oracle_add(3.0, 3.0, 4.0, 4.0);
    assert_eq!((lo, hi), (7.0, 7.0));
    let p = 0.1_f64 + 0.2_f64;
    assert_eq!(oracle_add(0.1, 0.1, 0.2, 0.2), (p.next_down(), p));
    let (lo, hi) = oracle_add(1.0, 1.0, -1.0, -1.0);
    assert_eq!(lo.to_bits(), (-0.0f64).to_bits());
    assert_eq!(hi.to_bits(), 0.0f64.to_bits());
    let (lo, hi) = oracle_add(-0.0, -0.0, -0.0, -0.0);
    assert_eq!(lo.to_bits(), (-0.0f64).to_bits());
    assert_eq!(hi.to_bits(), (-0.0f64).to_bits());
    let (lo, hi) = oracle_mul(0.0, 0.0, -1.0, -1.0);
    assert_eq!(lo.to_bits(), (-0.0f64).to_bits());
    assert_eq!(hi.to_bits(), (-0.0f64).to_bits());
    let (lo, hi) = oracle_div(0.0, 0.0, -1.0);
    assert_eq!(lo.to_bits(), (-0.0f64).to_bits());
    assert_eq!(hi.to_bits(), (-0.0f64).to_bits());
    let (lo, hi) = oracle_div(-0.0, -0.0, 1.0);
    assert_eq!(lo.to_bits(), (-0.0f64).to_bits());
    assert_eq!(hi.to_bits(), (-0.0f64).to_bits());
    let tiny = f64::from_bits(1);
    assert_eq!(
        oracle_add(tiny, tiny, tiny, tiny),
        (f64::from_bits(2), f64::from_bits(2))
    );
    assert_eq!(oracle_sub(1.0, 1.0, 0.5, 0.5), (0.5, 0.5));
    let m = 0.1_f64 * 0.1_f64;
    assert_eq!(oracle_mul(0.1, 0.1, 0.1, 0.1), (m.next_down(), m));
    let q = 1.0_f64 / 3.0_f64;
    // fl(1/3) is below the exact quotient, so the tight bounds are [q, next_up(q)].
    assert_eq!(oracle_div(1.0, 1.0, 3.0), (q, q.next_up()));
    assert_eq!(oracle_div(tiny, tiny, 2.0), (0.0, tiny));
    assert_eq!(
        oracle_add(f64::MAX, f64::MAX, f64::MAX, f64::MAX),
        (f64::MAX, f64::INFINITY)
    );
    assert_eq!(oracle_square(-3.0, -2.0), (4.0, 9.0));
    assert_eq!(oracle_square(-1.0, 2.0), (0.0, 4.0));
}

fn oracle_add(a0: f64, a1: f64, b0: f64, b1: f64) -> (f64, f64) {
    let (lo, _) = sum_round(a0, b0);
    let (_, hi) = sum_round(a1, b1);
    (lo, hi)
}

fn oracle_sub(a0: f64, a1: f64, b0: f64, b1: f64) -> (f64, f64) {
    let (lo, _) = sum_round(a0, -b1);
    let (_, hi) = sum_round(a1, -b0);
    (lo, hi)
}

fn oracle_mul(a0: f64, a1: f64, b0: f64, b1: f64) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for x in [a0, a1] {
        for y in [b0, b1] {
            let (l, h) = mul_round(x, y);
            lo = total_min(lo, l);
            hi = total_max(hi, h);
        }
    }
    (lo, hi)
}

fn oracle_div(a0: f64, a1: f64, d: f64) -> (f64, f64) {
    let (l0, h0) = div_round(a0, d);
    let (l1, h1) = div_round(a1, d);
    (total_min(l0, l1), total_max(h0, h1))
}

fn oracle_square(a0: f64, a1: f64) -> (f64, f64) {
    let (l0, h0) = mul_round(a0, a0);
    let (l1, h1) = mul_round(a1, a1);
    // 0*0 and (-0)*(-0) are both +0, so a square that contains 0
    // attains +0 rather than the roundDown image of a real zero.
    if a0 <= 0.0 && a1 >= 0.0 {
        (0.0, total_max(h0, h1))
    } else {
        (total_min(l0, l1), total_max(h0, h1))
    }
}

fn dec(x: f64) -> (bool, u64, i32) {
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

fn sum_round(a: f64, b: f64) -> (f64, f64) {
    let (na, sa, ea) = dec(a);
    let (nb, sb, eb) = dec(b);
    if sa == 0 && sb == 0 {
        // x + x keeps the sign of x. Mixed signed zeros are [-0, +0].
        if a.to_bits() == b.to_bits() {
            return (a, a);
        }
        return (-0.0, 0.0);
    }
    if sa == 0 {
        return point_finite(b);
    }
    if sb == 0 {
        return point_finite(a);
    }
    let mut limbs = [0u64; LIMBS];
    if na == nb {
        let min_e = ea.min(eb);
        add_sig(&mut limbs, sa, (ea - min_e) as u32);
        add_sig(&mut limbs, sb, (eb - min_e) as u32);
        directed(na, &limbs, min_e, false)
    } else {
        match mag_cmp(sa, ea, sb, eb) {
            Ordering::Equal => (-0.0, 0.0),
            Ordering::Greater => {
                let min_e = ea.min(eb);
                add_sig(&mut limbs, sa, (ea - min_e) as u32);
                sub_sig(&mut limbs, sb, (eb - min_e) as u32);
                directed(na, &limbs, min_e, false)
            }
            Ordering::Less => {
                let min_e = ea.min(eb);
                add_sig(&mut limbs, sb, (eb - min_e) as u32);
                sub_sig(&mut limbs, sa, (ea - min_e) as u32);
                directed(nb, &limbs, min_e, false)
            }
        }
    }
}

fn point_finite(x: f64) -> (f64, f64) {
    (x, x)
}

fn mag_cmp(sa: u64, ea: i32, sb: u64, eb: i32) -> Ordering {
    if ea >= eb {
        let d = (ea - eb) as u32;
        if d >= 64 {
            Ordering::Greater
        } else {
            ((sa as u128) << d).cmp(&(sb as u128))
        }
    } else {
        mag_cmp(sb, eb, sa, ea).reverse()
    }
}

fn add_sig(limbs: &mut [u64; LIMBS], sig: u64, shift: u32) {
    let w = (shift / 64) as usize;
    let b = shift % 64;
    let mut cur = (sig as u128) << b;
    let mut i = w;
    while cur != 0 {
        assert!(i < LIMBS, "add limb overflow");
        cur += limbs[i] as u128;
        limbs[i] = cur as u64;
        cur >>= 64;
        i += 1;
    }
}

fn sub_sig(limbs: &mut [u64; LIMBS], sig: u64, shift: u32) {
    let w = (shift / 64) as usize;
    let b = shift % 64;
    let wide = (sig as u128) << b;
    let parts = [wide as u64, (wide >> 64) as u64];
    let mut borrow = 0u64;
    for (k, part) in parts.into_iter().enumerate() {
        let idx = w + k;
        let (d1, b1) = limbs[idx].overflowing_sub(part);
        let (d2, b2) = d1.overflowing_sub(borrow);
        limbs[idx] = d2;
        borrow = u64::from(b1 || b2);
    }
    let mut idx = w + 2;
    while borrow != 0 {
        assert!(idx < LIMBS, "sub limb underflow");
        let (d, b) = limbs[idx].overflowing_sub(1);
        limbs[idx] = d;
        borrow = u64::from(b);
        idx += 1;
    }
}

fn mul_round(a: f64, b: f64) -> (f64, f64) {
    let (na, sa, ea) = dec(a);
    let (nb, sb, eb) = dec(b);
    if sa == 0 || sb == 0 {
        let z = if na ^ nb { -0.0 } else { 0.0 };
        return (z, z);
    }
    let sig = (sa as u128) * (sb as u128);
    let mut limbs = [0u64; LIMBS];
    limbs[0] = sig as u64;
    limbs[1] = (sig >> 64) as u64;
    directed(na ^ nb, &limbs, ea + eb, false)
}

fn div_round(a: f64, b: f64) -> (f64, f64) {
    let (na, sa, ea) = dec(a);
    let (nb, sb, eb) = dec(b);
    if sa == 0 {
        let z = if na ^ nb { -0.0 } else { 0.0 };
        return (z, z);
    }
    const EXTRA: u32 = 200;
    let mut num = [0u64; 6];
    let w = (EXTRA / 64) as usize;
    let bit = EXTRA % 64;
    let wide = (sa as u128) << bit;
    num[w] = wide as u64;
    num[w + 1] = (wide >> 64) as u64;
    let mut rem = 0u128;
    let mut q = [0u64; 6];
    for i in (0..6).rev() {
        rem = (rem << 64) | (num[i] as u128);
        q[i] = (rem / sb as u128) as u64;
        rem %= sb as u128;
    }
    let mut limbs = [0u64; LIMBS];
    limbs[..4].copy_from_slice(&q[..4]);
    directed(na ^ nb, &limbs, ea - eb - EXTRA as i32, rem != 0)
}

fn directed(neg: bool, limbs: &[u64; LIMBS], min_exp: i32, sticky: bool) -> (f64, f64) {
    let Some(k) = highest_bit(limbs) else {
        return if sticky { tiny(neg) } else { (0.0, 0.0) };
    };
    let msb_exp = min_exp + k as i32;
    if msb_exp > 1023 {
        return if neg {
            (f64::NEG_INFINITY, -f64::MAX)
        } else {
            (f64::MAX, f64::INFINITY)
        };
    }
    if msb_exp < -1074 {
        return tiny(neg);
    }
    let sign = u64::from(neg) << 63;
    if msb_exp < -1022 {
        let (mag, low) = subnormal_mag(limbs, min_exp, k);
        let t = f64::from_bits(sign | mag);
        return endpoints(neg, t, low || sticky);
    }
    let (frac, low) = normal_frac(limbs, k);
    let biased = (msb_exp + 1023) as u64;
    let t = f64::from_bits(sign | (biased << 52) | frac);
    endpoints(neg, t, low || sticky)
}

fn tiny(neg: bool) -> (f64, f64) {
    if neg {
        (f64::from_bits(SIGN | 1), -0.0)
    } else {
        (0.0, f64::from_bits(1))
    }
}

fn endpoints(neg: bool, t: f64, inexact: bool) -> (f64, f64) {
    if !inexact {
        (t, t)
    } else if neg {
        (t.next_down(), t)
    } else {
        (t, t.next_up())
    }
}

fn highest_bit(limbs: &[u64; LIMBS]) -> Option<u32> {
    for i in (0..LIMBS).rev() {
        if limbs[i] != 0 {
            return Some(i as u32 * 64 + (63 - limbs[i].leading_zeros()));
        }
    }
    None
}

fn subnormal_mag(limbs: &[u64; LIMBS], min_exp: i32, k: u32) -> (u64, bool) {
    let _ = k;
    let idx0 = -1074 - min_exp;
    if idx0 <= 0 {
        let shift = (-idx0) as u32;
        let (cur, sticky) = shr_sticky(limbs, 0);
        debug_assert!(!sticky);
        if shift >= 64 {
            return (0, false);
        }
        ((cur as u64) << shift, false)
    } else {
        let (cur, sticky) = shr_sticky(limbs, idx0 as u32);
        (cur as u64, sticky)
    }
}

fn normal_frac(limbs: &[u64; LIMBS], k: u32) -> (u64, bool) {
    if k >= 52 {
        let (cur, sticky) = shr_sticky(limbs, k - 52);
        ((cur as u64) & ((1u64 << 52) - 1), sticky)
    } else {
        let (cur, sticky) = shr_sticky(limbs, 0);
        let sig53 = (cur as u64) << (52 - k);
        (sig53 & ((1u64 << 52) - 1), sticky)
    }
}

fn shr_sticky(limbs: &[u64; LIMBS], shift: u32) -> (u128, bool) {
    let w = (shift / 64) as usize;
    let b = shift % 64;
    if w >= LIMBS {
        return (0, limbs.iter().any(|&x| x != 0));
    }
    let mut sticky = limbs[..w].iter().any(|&x| x != 0);
    if b != 0 {
        sticky |= limbs[w] & ((1u64 << b) - 1) != 0;
    }
    let low = limbs[w] >> b;
    let mid = if w + 1 < LIMBS { limbs[w + 1] } else { 0 };
    let cur = if b == 0 {
        (low as u128) | ((mid as u128) << 64)
    } else {
        let top = if w + 2 < LIMBS {
            limbs[w + 2] & ((1u64 << b) - 1)
        } else {
            0
        };
        (low as u128) | ((mid as u128) << (64 - b)) | ((top as u128) << (128 - b))
    };
    (cur, sticky)
}

#[test]
fn microbench_if_requested() {
    let Ok(path) = std::env::var("RG_INTERVAL_BENCH_OUT") else {
        return;
    };
    let arch = std::env::var("RG_INTERVAL_ARCH").unwrap_or_else(|_| "unlabeled".to_string());
    let report = measure(&arch);
    std::fs::write(&path, report).unwrap();
}

fn measure(arch: &str) -> String {
    const N: usize = 65_536;
    let mut state = 0x1234_5678_9abc_def0_u64;
    let positive_a = intervals(&mut state, N, false);
    let positive_b = intervals(&mut state, N, false);
    let mixed_a = intervals(&mut state, N, true);
    let mixed_b = intervals(&mut state, N, true);
    let mut point_a = positive_a.clone();
    let mut point_b = positive_b.clone();
    for iv in &mut point_a {
        iv.hi = iv.lo;
    }
    for iv in &mut point_b {
        iv.hi = iv.lo;
    }
    let mut out = String::new();
    out.push_str("{\n");
    out.push_str(&format!("  \"arch\": \"{arch}\",\n"));
    out.push_str("  \"cases\": 65536,\n");
    out.push_str("  \"ops\": {\n");
    for (name, op, data_a, data_b) in [
        ("add", 0u32, &positive_a, &positive_b),
        ("sub", 1u32, &positive_a, &positive_b),
        ("mul", 2u32, &positive_a, &positive_b),
        ("div_scalar", 3u32, &positive_a, &positive_b),
        ("square", 4u32, &positive_a, &positive_a),
    ] {
        let (ns, width) = time_op(op, data_a, data_b);
        out.push_str(&format!(
            "    \"{name}_positive\": {{\"ns\": {ns:.6}, \"mean_width\": {width:.16e}}},\n"
        ));
    }
    for (name, op) in [
        ("add", 0u32),
        ("sub", 1u32),
        ("mul", 2u32),
        ("div_scalar", 3u32),
    ] {
        let (ns, width) = time_op(op, &mixed_a, &mixed_b);
        out.push_str(&format!(
            "    \"{name}_mixed\": {{\"ns\": {ns:.6}, \"mean_width\": {width:.16e}}},\n"
        ));
    }
    for (name, op) in [
        ("add", 0u32),
        ("sub", 1u32),
        ("mul", 2u32),
        ("div_scalar", 3u32),
        ("square", 4u32),
    ] {
        let (ns, width) = time_op(op, &point_a, &point_b);
        out.push_str(&format!(
            "    \"{name}_point\": {{\"ns\": {ns:.6}, \"mean_width\": {width:.16e}}},\n"
        ));
    }
    let (ns, width) = time_horner(N, &mut state);
    out.push_str(&format!(
        "    \"horner\": {{\"ns\": {ns:.6}, \"mean_width\": {width:.16e}}}\n"
    ));
    out.push_str("  }\n}\n");
    out
}

fn intervals(state: &mut u64, n: usize, mixed: bool) -> Vec<Interval> {
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        let mid = if mixed {
            uniform(state, -2.0, 2.0)
        } else {
            uniform(state, 0.75, 1.25)
        };
        let rad = uniform(state, 0.01, 0.2);
        v.push(Interval {
            lo: mid - rad,
            hi: mid + rad,
        });
    }
    v
}

fn uniform(state: &mut u64, lo: f64, hi: f64) -> f64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    let u = ((x >> 11) as f64) / ((1u64 << 53) as f64);
    lo + (hi - lo) * u
}

fn time_op(op: u32, a: &[Interval], b: &[Interval]) -> (f64, f64) {
    let n = a.len();
    let mut width_acc = 0.0;
    for i in 0..n {
        let (lo, hi) = apply(op, a[i].lo, a[i].hi, b[i].lo, b[i].hi);
        width_acc += hi - lo;
    }
    let mut samples = Vec::with_capacity(11);
    for _iter in 0..11 {
        let start = Instant::now();
        let mut acc = 0u64;
        for _rep in 0..5 {
            for i in 0..n {
                let (lo, hi) = apply(op, a[i].lo, a[i].hi, b[i].lo, b[i].hi);
                acc ^= lo.to_bits() ^ hi.to_bits();
            }
        }
        std::hint::black_box(acc);
        samples.push(start.elapsed().as_nanos() as f64 / (n as f64 * 5.0));
    }
    samples.sort_by(|x, y| x.partial_cmp(y).unwrap());
    (samples[samples.len() / 2], width_acc / n as f64)
}

fn time_horner(n: usize, state: &mut u64) -> (f64, f64) {
    let mut xs = Vec::with_capacity(n);
    let mut cs = Vec::with_capacity(n);
    for _ in 0..n {
        let x = uniform(state, 0.25, 0.95);
        let c = uniform(state, 0.5, 1.5);
        xs.push(Interval::point(x));
        cs.push(Interval::point(c));
    }
    let mut width_acc = 0.0;
    let mut samples = Vec::with_capacity(11);
    for iter in 0..11 {
        let start = Instant::now();
        let mut acc = 0u64;
        for i in 0..n {
            let z = horner(xs[i], cs[i]);
            acc ^= z.lo.to_bits() ^ z.hi.to_bits();
            if iter == 0 {
                width_acc += z.hi - z.lo;
            }
        }
        std::hint::black_box(acc);
        samples.push(start.elapsed().as_nanos() as f64 / n as f64);
    }
    samples.sort_by(|x, y| x.partial_cmp(y).unwrap());
    (samples[samples.len() / 2], width_acc / n as f64)
}

fn horner(x: Interval, c0: Interval) -> Interval {
    let mut z = c0;
    for i in (1..32).rev() {
        let c = (if i % 2 == 0 { 1.0 } else { -1.0 }) / (i as f64);
        z = z * x + Interval::point(c);
    }
    z
}
