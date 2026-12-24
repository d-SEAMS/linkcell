//! Replay of the centered-CRT tiles, split-K partitions, output-lattice
//! quotient boundaries, and VNNI residue GEMM parity.

use rgsafemath_core::centered_crt::{
    CENTERED_MODULI, CenterMode, ExactGemmSelect, ODD_LATTICE_MODULI, OutputLatticeScaling,
    centered_crt_recommended_mode, exact_gemm_dispatch, output_lattice_crt_gemm,
    output_lattice_finalize_from_residues, output_lattice_integer_from_residues,
    output_lattice_split_k_partial, plan_output_lattice, plan_output_lattice_with,
    residue_gemm_mod_u8,
};
use rgsafemath_core::exact::{
    DenseResidualError, ExactResidualEngine, gemm_exact_residual, gemm_exact_residual_engine,
};
use rgsafemath_core::{
    centered_crt_gemm_i64, centered_crt_split_k_partial, exact_dot_f64, merge_split_k_partials,
};
use std::time::Instant;

const MODES: [CenterMode; 6] = [
    CenterMode::Zero,
    CenterMode::Fp32,
    CenterMode::Fp64,
    CenterMode::Mean,
    CenterMode::MeanFp32,
    CenterMode::MeanFp64,
];

/// NumPy `Generator(PCG64)` after `default_rng(94001)`.
struct NumpyPcg {
    hi: u64,
    lo: u64,
    inc_hi: u64,
    inc_lo: u64,
    has_u32: bool,
    cached: u32,
}

impl NumpyPcg {
    fn numpy_94001() -> Self {
        Self {
            hi: 0xcc44_094c_adc2_0447,
            lo: 0x8086_337d_ea15_7ba7,
            inc_hi: 0x4962_6a42_b998_39f4,
            inc_lo: 0x15ae_aafc_3946_c833,
            has_u32: false,
            cached: 0,
        }
    }

    fn next_u64(&mut self) -> u64 {
        let (plo_hi, plo_lo) = mul64(self.lo, 4_865_540_595_714_422_341);
        let cross = self
            .lo
            .wrapping_mul(2_549_297_995_355_413_924)
            .wrapping_add(self.hi.wrapping_mul(4_865_540_595_714_422_341));
        let (lo, carry) = plo_lo.overflowing_add(self.inc_lo);
        let hi = plo_hi
            .wrapping_add(cross)
            .wrapping_add(self.inc_hi)
            .wrapping_add(u64::from(carry));
        self.lo = lo;
        self.hi = hi;
        (hi ^ lo).rotate_right((hi >> 58) as u32)
    }

    fn next_u32(&mut self) -> u32 {
        if self.has_u32 {
            self.has_u32 = false;
            return self.cached;
        }
        let next = self.next_u64();
        self.has_u32 = true;
        self.cached = (next >> 32) as u32;
        next as u32
    }

    fn integers(&mut self, low: i64, high: i64) -> i64 {
        let rng = ((high - 1) as u64).wrapping_sub(low as u64);
        let off = low as u64;
        let draw = if rng == 0 {
            0
        } else if rng <= 0xffff_ffff {
            u64::from(self.lemire_u32(rng as u32))
        } else {
            self.lemire_u64(rng)
        };
        off.wrapping_add(draw) as i64
    }

    fn lemire_u64(&mut self, rng: u64) -> u64 {
        let rng_excl = rng + 1;
        let mut m = (self.next_u64() as u128) * u128::from(rng_excl);
        let mut leftover = m as u64;
        if leftover < rng_excl {
            let threshold = u64::MAX.wrapping_sub(rng) % rng_excl;
            while leftover < threshold {
                m = (self.next_u64() as u128) * u128::from(rng_excl);
                leftover = m as u64;
            }
        }
        (m >> 64) as u64
    }

    fn lemire_u32(&mut self, rng: u32) -> u32 {
        let rng_excl = rng + 1;
        let mut m = u64::from(self.next_u32()) * u64::from(rng_excl);
        let mut leftover = m as u32;
        if leftover < rng_excl {
            let threshold = u32::MAX.wrapping_sub(rng) % rng_excl;
            while leftover < threshold {
                m = u64::from(self.next_u32()) * u64::from(rng_excl);
                leftover = m as u32;
            }
        }
        (m >> 32) as u32
    }
}

fn mul64(x: u64, y: u64) -> (u64, u64) {
    let p = u128::from(x) * u128::from(y);
    ((p >> 64) as u64, p as u64)
}

fn i128_oracle(a: &[i64], b: &[i64], m: usize, k: usize, n: usize) -> Vec<i128> {
    let mut out = vec![0i128; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut s = 0i128;
            for t in 0..k {
                // One i64 product always fits. The sum fits for every tile
                // this file generates (at most 116 bits) and must not wrap.
                let term = i128::from(a[i * k + t])
                    .checked_mul(i128::from(b[t * n + j]))
                    .expect("i64 product fits in i128");
                s = s.checked_add(term).expect("i128 gemm sum overflow");
            }
            out[i * n + j] = s;
        }
    }
    out
}

fn fill_i64(rng: &mut NumpyPcg, len: usize, low: i64, high: i64) -> Vec<i64> {
    (0..len).map(|_| rng.integers(low, high)).collect()
}

fn make_tile(rng: &mut NumpyPcg, k: usize, kind: &str) -> (Vec<i64>, Vec<i64>, usize, usize) {
    let (m, n) = (13usize, 11usize);
    let (mut a, mut b) = if kind == "biased" {
        let a = fill_i64(rng, m * k, -(1 << 19), 1 << 19)
            .into_iter()
            .map(|v| (1i64 << 51) + v)
            .collect();
        let b = fill_i64(rng, k * n, -(1 << 18), 1 << 18)
            .into_iter()
            .map(|v| -(1i64 << 50) + v)
            .collect();
        (a, b)
    } else {
        (
            fill_i64(rng, m * k, -(1 << 52), 1 << 52),
            fill_i64(rng, k * n, -(1 << 52), 1 << 52),
        )
    };
    if kind == "range" {
        for v in &mut a {
            *v >>= rng.integers(0, 52);
        }
        for v in &mut b {
            *v >>= rng.integers(0, 52);
        }
    } else if kind == "near-cancel" {
        for i in 0..m {
            for t in (0..k).step_by(2) {
                a[i * k + t + 1] = a[i * k + t];
            }
        }
        let rows = k / 2;
        let noise = fill_i64(rng, rows * n, -7, 8);
        for r in 0..rows {
            for j in 0..n {
                b[(2 * r + 1) * n + j] = -b[(2 * r) * n + j] + noise[r * n + j];
            }
        }
    }
    (a, b, m, n)
}

#[test]
fn numpy_pcg_matches_the_first_centered_draw() {
    let mut rng = NumpyPcg::numpy_94001();
    let got: Vec<i64> = (0..8).map(|_| rng.integers(-(1 << 52), 1 << 52)).collect();
    assert_eq!(
        got,
        vec![
            1_905_485_695_438_348,
            -530_480_537_118_767,
            4_205_655_425_480_171,
            -1_763_293_506_245_680,
            -3_340_047_033_322_098,
            989_125_977_737_369,
            -427_659_909_469_050,
            2_096_271_194_318_237,
        ]
    );
}

#[test]
fn centered_tiles_match_integer_oracle_and_pass_counts() {
    // Pass counts printed by check.py / results.txt.
    let expect = [
        (128usize, "signed", [15, 13, 9, 15, 13, 9]),
        (128, "range", [14, 12, 8, 14, 12, 8]),
        (128, "biased", [14, 12, 9, 6, 4, 1]),
        (128, "near-cancel", [15, 13, 9, 15, 13, 9]),
        (1024, "signed", [15, 13, 10, 15, 13, 10]),
        (1024, "range", [14, 13, 9, 14, 13, 9]),
        (1024, "biased", [15, 13, 9, 6, 5, 1]),
        (1024, "near-cancel", [15, 13, 10, 15, 13, 10]),
        (4096, "signed", [15, 14, 10, 15, 14, 10]),
        (4096, "range", [15, 13, 9, 15, 13, 9]),
        (4096, "biased", [15, 14, 10, 7, 5, 2]),
        (4096, "near-cancel", [15, 14, 10, 15, 14, 10]),
    ];
    let mut rng = NumpyPcg::numpy_94001();
    for (k, kind, counts) in expect {
        let (a, b, m, n) = make_tile(&mut rng, k, kind);
        let oracle = i128_oracle(&a, &b, m, k, n);
        for (mode, &want_passes) in MODES.iter().zip(counts.iter()) {
            let got = centered_crt_gemm_i64(&a, &b, m, k, n, *mode).unwrap();
            assert_eq!(got.value, oracle, "k={k} {kind} {mode:?}");
            assert_eq!(got.moduli_used, want_passes, "k={k} {kind} {mode:?}");
        }
        if kind == "biased" && k == 4096 {
            let rec = centered_crt_recommended_mode(&a, &b, m, k, n).unwrap();
            assert_eq!(rec.baseline_moduli, 15);
            let by = |mode: CenterMode| {
                rec.costs
                    .iter()
                    .find(|c| c.mode == mode)
                    .unwrap()
                    .moduli_used
            };
            assert_eq!(by(CenterMode::Zero), 15);
            assert_eq!(by(CenterMode::Fp64), 10);
            assert_eq!(by(CenterMode::Mean), 7);
            assert_eq!(by(CenterMode::MeanFp64), 2);
            assert_eq!(rec.moduli_used, 2);
            assert_eq!(rec.mode, CenterMode::MeanFp64);
        }
    }

    // 36 split-K partitions: 3 lengths x 4 modes x 3 index partitions.
    let mut partitions = 0usize;
    for k in [128usize, 1024, 4096] {
        let m = 9usize;
        let n = 7usize;
        let a = fill_i64(&mut rng, m * k, -(1 << 19), 1 << 19)
            .into_iter()
            .map(|v| (1i64 << 51) + v)
            .collect::<Vec<_>>();
        let b = fill_i64(&mut rng, k * n, -(1 << 18), 1 << 18)
            .into_iter()
            .map(|v| -(1i64 << 50) + v)
            .collect::<Vec<_>>();
        let oracle = i128_oracle(&a, &b, m, k, n);
        let mut groups: Vec<Vec<Vec<usize>>> = Vec::new();
        groups.push(split_ranges(k, 3));
        groups.push(reversed_chunks(k, 7));
        groups.push(strided_groups(k));
        for mode in [
            CenterMode::Mean,
            CenterMode::MeanFp32,
            CenterMode::MeanFp64,
            CenterMode::Fp64,
        ] {
            for group in &groups {
                let mut partials = Vec::new();
                for idx in group {
                    let (at, bt) = gather(&a, &b, m, k, n, idx);
                    partials.push(
                        centered_crt_split_k_partial(&at, &bt, m, idx.len(), n, mode).unwrap(),
                    );
                }
                let merged = merge_split_k_partials(&partials).unwrap();
                assert_eq!(merged.value, oracle, "split k={k} {mode:?}");
                partitions += 1;
            }
        }
    }
    assert_eq!(partitions, 36);
    let _ = CENTERED_MODULI;
}

fn split_ranges(k: usize, parts: usize) -> Vec<Vec<usize>> {
    let q = k / parts;
    let r = k % parts;
    let mut out = Vec::new();
    let mut start = 0usize;
    for i in 0..parts {
        let len = q + usize::from(i < r);
        out.push((start..start + len).collect());
        start += len;
    }
    out
}

fn reversed_chunks(k: usize, parts: usize) -> Vec<Vec<usize>> {
    let seq: Vec<usize> = (0..k).rev().collect();
    let q = k / parts;
    let r = k % parts;
    let mut out = Vec::new();
    let mut start = 0usize;
    for i in 0..parts {
        let len = q + usize::from(i < r);
        out.push(seq[start..start + len].to_vec());
        start += len;
    }
    out
}

fn strided_groups(k: usize) -> Vec<Vec<usize>> {
    let mut groups = Vec::new();
    for i in (0..5).rev() {
        let mut g = Vec::new();
        let mut t = i;
        while t < k {
            g.push(t);
            t += 5;
        }
        groups.push(g);
    }
    groups
}

fn gather(
    a: &[i64],
    b: &[i64],
    m: usize,
    k: usize,
    n: usize,
    idx: &[usize],
) -> (Vec<i64>, Vec<i64>) {
    let kt = idx.len();
    let mut at = vec![0i64; m * kt];
    let mut bt = vec![0i64; kt * n];
    for (col, &t) in idx.iter().enumerate() {
        for i in 0..m {
            at[i * kt + col] = a[i * k + t];
        }
        for j in 0..n {
            bt[col * n + j] = b[t * n + j];
        }
    }
    (at, bt)
}

#[test]
fn quotient_boundaries_and_dyadic_split_match_garner() {
    let mut ambiguous = 0usize;
    let mut checked = 0usize;
    let mut half_checked = 0usize;
    let mut state = 328771u64;
    let mut rnd = || {
        state ^= state << 7;
        state ^= state >> 9;
        state ^= state << 8;
        state
    };
    for s in 1..=ODD_LATTICE_MODULI.len() {
        for even in [false, true] {
            let mut moduli: Vec<u16> = ODD_LATTICE_MODULI[..s].to_vec();
            if even {
                moduli.push(256);
            }
            let prod = product_u16(&moduli);
            let half = shr1(&prod);
            let edge = sub1(&half);
            // garner keeps (-P/2, P/2]. +floor(P/2) is the included endpoint.
            // -floor(P/2) is a distinct residue only when P is odd; when P is
            // even it is the same class as +P/2.
            let odd_prod = prod[0] & 1 == 1;
            let mut cases = vec![
                SignedLimbs::zero(),
                SignedLimbs::from_u64(1),
                SignedLimbs::from_u64(1).negated(),
                SignedLimbs {
                    neg: false,
                    limb: edge,
                },
                SignedLimbs {
                    neg: true,
                    limb: edge,
                },
                SignedLimbs {
                    neg: false,
                    limb: half,
                },
            ];
            if odd_prod {
                cases.push(SignedLimbs {
                    neg: true,
                    limb: half,
                });
            }
            for _ in 0..100 {
                cases.push(random_centered(&prod, rnd()));
            }
            for z in cases {
                let on_half = cmp_limbs(&z.limb, &half) == std::cmp::Ordering::Equal;
                let included_half = on_half && (!z.neg || odd_prod);
                if !included_half && !strictly_inside(&z, &prod) {
                    continue;
                }
                let residues = residues_of(&z, &moduli);
                let (got, nlimbs) =
                    output_lattice_integer_from_residues(&moduli, &residues, 0).unwrap();
                assert_eq!(got, z.to_twos(nlimbs), "s={s} even={even}");
                if z.fits_f64() {
                    let packed = residues.clone();
                    let out =
                        output_lattice_finalize_from_residues(&moduli, &packed, 1, 1, 0).unwrap();
                    assert_eq!(out[0].to_bits(), z.to_f64().to_bits());
                }
                if quotient_ambiguous(&z, &moduli, &prod) {
                    ambiguous += 1;
                }
                if on_half {
                    half_checked += 1;
                }
                checked += 1;
            }
        }
    }
    assert!(
        half_checked >= ODD_LATTICE_MODULI.len() * 2,
        "floor(P/2) endpoint was not reconstructed, half_checked={half_checked}"
    );
    assert!(
        ambiguous > 0,
        "integer-straddling Garner quotient was not exercised"
    );
    assert!(checked > 1000);

    let mut dyadic_ok = 0usize;
    for rep in 0..160 {
        let k = 1 + (rnd() as usize % 64);
        let parts = 1 + (rep % 9);
        let mut a = vec![0.0f64; k];
        let mut b = vec![0.0f64; k];
        for t in 0..k {
            let mant_a = ((rnd() % 2000) as i64) - 1000;
            let mant_b = ((rnd() % 2000) as i64) - 1000;
            let ea = ((rnd() % 40) as i32) - 20;
            let eb = ((rnd() % 40) as i32) - 20;
            a[t] = ldexp(mant_a as f64, ea);
            b[t] = ldexp(mant_b as f64, eb);
        }
        let want = exact_dot_f64(&a, &b);
        for low in [false, true] {
            let (out, plan, _) = output_lattice_crt_gemm(&a, &b, 1, k, 1, low).unwrap();
            assert_eq!(out[0].to_bits(), want.to_bits(), "rep={rep} low={low}");
            if plan.bit_width > 308 {
                continue;
            }
            let mut partials = Vec::new();
            for p in 0..parts {
                let lo = p * k / parts;
                let hi = (p + 1) * k / parts;
                if lo == hi {
                    continue;
                }
                partials.push(
                    output_lattice_split_k_partial(
                        &a[lo..hi],
                        &b[lo..hi],
                        1,
                        hi - lo,
                        1,
                        &plan,
                        low,
                    )
                    .unwrap(),
                );
            }
            if !partials.is_empty() {
                let merged = rgsafemath_core::merge_output_lattice_partials(&partials).unwrap();
                assert_eq!(merged[0].to_bits(), want.to_bits());
            }
        }
        dyadic_ok += 1;
    }
    assert_eq!(dyadic_ok, 160);

    let wide_a = [ldexp(1.0, 500), ldexp(1.0, -500)];
    let wide_b = [ldexp(1.0, 500), ldexp(1.0, -500)];
    let (wide, plan, passes) = output_lattice_crt_gemm(&wide_a, &wide_b, 1, 2, 1, false).unwrap();
    assert!(plan.bit_width > 308);
    assert_eq!(passes, 0);
    assert_eq!(wide[0].to_bits(), exact_dot_f64(&wide_a, &wide_b).to_bits());

    let balanced = plan_output_lattice_with(
        &wide_a,
        &wide_b,
        1,
        2,
        1,
        OutputLatticeScaling::RowColBalanced,
    )
    .unwrap();
    let tile = plan_output_lattice(&wide_a, &wide_b, 1, 2, 1).unwrap();
    assert_eq!(tile.scaling, OutputLatticeScaling::Tile);
    assert_eq!(balanced.scaling, OutputLatticeScaling::RowColBalanced);
    assert!(tile.bit_width > 308);
}

#[test]
fn vnni_matches_scalar_for_aligned_and_ragged_shapes() {
    let mut state = 0x0f1e_2d3c_4b5a_6978u64;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as u8
    };
    for (m, k, n) in [
        (16usize, 16, 32),
        (1, 1, 1),
        (3, 5, 7),
        (8, 7, 17),
        (15, 128, 31),
        (4, 4096, 16),
        (2, 6, 18),
        (0, 4, 5),
        (3, 0, 4),
        (2, 3, 0),
        (0, 0, 0),
    ] {
        let a: Vec<u8> = (0..m * k).map(|_| next()).collect();
        let b: Vec<u8> = (0..k * n).map(|_| next()).collect();
        for &p in &[256u32, 251, 241, 179, 255, 37] {
            let want = mod_u8_oracle(&a, &b, m, k, n, p);
            let scalar = residue_gemm_mod_u8(&a, &b, m, k, n, p, true);
            let auto = residue_gemm_mod_u8(&a, &b, m, k, n, p, false);
            assert_eq!(scalar, want, "scalar m={m} k={k} n={n} p={p}");
            assert_eq!(auto, want, "auto m={m} k={k} n={n} p={p}");
        }
    }
}

fn mod_u8_oracle(a: &[u8], b: &[u8], m: usize, k: usize, n: usize, p: u32) -> Vec<u32> {
    let mut out = vec![0u32; m.saturating_mul(n)];
    if p <= 1 || m == 0 || n == 0 {
        return out;
    }
    let modulus = u64::from(p);
    for i in 0..m {
        for j in 0..n {
            let mut s = 0u64;
            for t in 0..k {
                s += u64::from(a[i * k + t]) * u64::from(b[t * n + j]);
            }
            out[i * n + j] = (s % modulus) as u32;
        }
    }
    out
}

#[test]
fn empty_one_by_one_subnormal_and_overflow_match_exact_reference() {
    let empty = centered_crt_gemm_i64(&[], &[], 0, 0, 0, CenterMode::Zero).unwrap();
    assert!(empty.value.is_empty());
    assert_eq!(empty.moduli_used, 0);

    let zero_k = centered_crt_gemm_i64(&[], &[], 2, 0, 3, CenterMode::Zero).unwrap();
    assert_eq!(zero_k.value, vec![0; 6]);
    assert_eq!(zero_k.moduli_used, 0);

    let one = centered_crt_gemm_i64(&[3], &[4], 1, 1, 1, CenterMode::Zero).unwrap();
    assert_eq!(one.value, vec![12]);

    let a_rect = [1i64, 2, 3];
    let b_rect = [4i64, 5, 6, 7, 8, 9];
    let rect = centered_crt_gemm_i64(&a_rect, &b_rect, 1, 3, 2, CenterMode::Mean).unwrap();
    assert_eq!(rect.value, i128_oracle(&a_rect, &b_rect, 1, 3, 2));

    let (zout, _, zpasses) = output_lattice_crt_gemm(&[], &[], 2, 0, 3, false).unwrap();
    assert_eq!(zpasses, 0);
    assert_eq!(zout.len(), 6);
    assert!(zout.iter().all(|x| x.to_bits() == 0));

    let sub_a = [f64::from_bits(1)];
    let sub_b = [2.0];
    let sub_want = exact_dot_f64(&sub_a, &sub_b);
    assert_eq!(sub_want.to_bits(), 2);
    let (sub_out, _, _) = output_lattice_crt_gemm(&sub_a, &sub_b, 1, 1, 1, false).unwrap();
    assert_eq!(sub_out[0].to_bits(), sub_want.to_bits());

    let neg_sub = [f64::from_bits(0x8000_0000_0000_0001)];
    let neg_want = exact_dot_f64(&neg_sub, &sub_b);
    assert_eq!(neg_want.to_bits(), 0x8000_0000_0000_0002);
    let (neg_out, _, _) = output_lattice_crt_gemm(&neg_sub, &sub_b, 1, 1, 1, false).unwrap();
    assert_eq!(neg_out[0].to_bits(), neg_want.to_bits());

    let huge = ldexp(1.0, 1023);
    let overflow_a = [huge];
    let overflow_b = [2.0];
    let overflow_want = exact_dot_f64(&overflow_a, &overflow_b);
    assert_eq!(overflow_want.to_bits(), f64::INFINITY.to_bits());
    let (overflow_out, _, _) =
        output_lattice_crt_gemm(&overflow_a, &overflow_b, 1, 1, 1, false).unwrap();
    assert_eq!(overflow_out[0].to_bits(), overflow_want.to_bits());

    // Overflow cancellation: each term is 2^1023 and the exact sum is 0.
    let cancel_a = [huge, huge];
    let cancel_b = [1.0, -1.0];
    let cancel_want = exact_dot_f64(&cancel_a, &cancel_b);
    assert_eq!(cancel_want.to_bits(), 0);
    let (cancel_out, _, _) = output_lattice_crt_gemm(&cancel_a, &cancel_b, 1, 2, 1, false).unwrap();
    assert_eq!(cancel_out[0].to_bits(), cancel_want.to_bits());

    let nan = output_lattice_crt_gemm(&[f64::NAN], &[1.0], 1, 1, 1, false);
    assert!(matches!(nan, Err(DenseResidualError::NonFinite)));
}

#[test]
fn record_9950x_exact_gemm_timings() {
    let Ok(out_path) = std::env::var("RGSAFEMATH_EXACT_GEMM_RECEIPT_OUT") else {
        return;
    };
    let cpu = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let model = cpu
        .lines()
        .find(|l| l.starts_with("model name"))
        .unwrap_or("model name\t: unknown")
        .split(':')
        .nth(1)
        .unwrap_or("unknown")
        .trim()
        .to_string();
    let rows = [
        time_case("dense96x768x96", 96, 768, 96, 1.0),
        time_case("half_dense96x768x96", 96, 768, 96, 0.5),
        time_case("sparse_lu_panel96", 96, 96, 96, 0.0),
    ];
    let mut body = String::from("{\n");
    body.push_str(&format!("  \"cpu\": \"{model}\",\n"));
    body.push_str("  \"cases\": [\n");
    for (i, row) in rows.iter().enumerate() {
        body.push_str(row);
        if i + 1 != rows.len() {
            body.push_str(",\n");
        } else {
            body.push('\n');
        }
    }
    body.push_str("  ]\n}\n");
    if let Some(parent) = std::path::Path::new(&out_path)
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::write(&out_path, body).unwrap();
}

fn time_case(name: &str, m: usize, k: usize, n: usize, density: f64) -> String {
    let (a, b) = synth(m, k, n, density);
    let zeros = vec![0.0; m * n];
    let mut out = vec![0.0; m * n];
    let neg: Vec<f64> = a.iter().map(|x| -x).collect();
    let residual_ms = median_ms(3, || {
        gemm_exact_residual(&neg, &b, &zeros, m, k, n, &mut out).unwrap();
    });
    let auto_ms = median_ms(3, || {
        exact_gemm_dispatch(&a, &b, m, k, n, ExactGemmSelect::Auto).unwrap();
    });
    let crt_ms = median_ms(1, || {
        exact_gemm_dispatch(&a, &b, m, k, n, ExactGemmSelect::OutputLatticeCrt).unwrap();
    });
    let sparse_ms = median_ms(1, || {
        gemm_exact_residual_engine(
            &neg,
            &b,
            &zeros,
            m,
            k,
            n,
            &mut out,
            ExactResidualEngine::SparseOuter,
        )
        .unwrap();
    });
    format!(
        "    {{\"case\": \"{name}\", \"shape\": [{m}, {k}, {n}], \"gemm_exact_residual_ms\": {residual_ms:.4}, \"exact_gemm_auto_ms\": {auto_ms:.4}, \"exact_gemm_output_lattice_ms\": {crt_ms:.4}, \"sparse_outer_ms\": {sparse_ms:.4}}}"
    )
}

fn median_ms(samples: usize, mut f: impl FnMut()) -> f64 {
    f();
    let mut ts = Vec::with_capacity(samples);
    for _ in 0..samples {
        let t0 = Instant::now();
        f();
        ts.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    ts[ts.len() / 2]
}

fn synth(m: usize, k: usize, n: usize, density: f64) -> (Vec<f64>, Vec<f64>) {
    let mut state = 0x5a17u64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        state
    };
    let mut a = vec![0.0; m * k];
    let mut b = vec![0.0; k * n];
    if density == 0.0 {
        for i in 0..m {
            for t in 0..=i.min(k - 1) {
                if (i + t) % 3 == 0 {
                    a[i * k + t] = ((next() % 17) as f64 - 8.0) * ldexp(1.0, ((t % 9) as i32) - 4);
                }
            }
        }
        for t in 0..k {
            for j in t.min(n - 1)..n {
                if (t + j) % 2 == 0 {
                    b[t * n + j] = ((next() % 13) as f64 - 6.0) * ldexp(1.0, 3 - ((t % 7) as i32));
                }
            }
        }
        return (a, b);
    }
    for v in a.iter_mut().chain(b.iter_mut()) {
        let bits = next();
        if density < 1.0 && ((bits >> 17) % 1000) as f64 > density * 1000.0 {
            continue;
        }
        let mag = ((bits % 21) as i32) - 10;
        let sign = if bits & 1 == 0 { 1.0 } else { -1.0 };
        *v = sign * ldexp(((bits >> 3) % 100) as f64 / 9.0 + 0.5, mag);
    }
    (a, b)
}

fn ldexp(x: f64, exp: i32) -> f64 {
    rgsafemath_core::ldexp_f64(x, exp)
}

#[derive(Clone)]
struct SignedLimbs {
    neg: bool,
    limb: [u64; 8],
}

impl SignedLimbs {
    fn zero() -> Self {
        Self {
            neg: false,
            limb: [0; 8],
        }
    }
    fn from_u64(v: u64) -> Self {
        let mut limb = [0u64; 8];
        limb[0] = v;
        Self { neg: false, limb }
    }
    fn negated(mut self) -> Self {
        if self.limb.iter().any(|&w| w != 0) {
            self.neg = !self.neg;
        }
        self
    }
    fn fits_f64(&self) -> bool {
        let bits = bitlen(&self.limb);
        bits <= 53
    }
    fn to_f64(&self) -> f64 {
        let mut v = self.limb[0] as f64;
        if self.limb[1] != 0 {
            v += (self.limb[1] as f64) * ldexp(1.0, 64);
        }
        if self.neg { -v } else { v }
    }
    fn to_twos(&self, nlimbs: usize) -> [u64; 8] {
        if !self.neg {
            return self.limb;
        }
        let mut out = [0u64; 8];
        let mut carry = 1u64;
        for (dst, &src) in out.iter_mut().zip(self.limb.iter()).take(nlimbs) {
            let (n, c) = (!src).overflowing_add(carry);
            *dst = n;
            carry = u64::from(c);
        }
        out
    }
}

fn product_u16(moduli: &[u16]) -> [u64; 8] {
    let mut acc = [0u64; 8];
    acc[0] = 1;
    for &p in moduli {
        let mut carry = 0u128;
        for limb in &mut acc {
            let v = u128::from(*limb) * u128::from(p) + carry;
            *limb = v as u64;
            carry = v >> 64;
        }
        assert!(carry == 0, "modulus product does not fit in 512 bits");
    }
    acc
}

fn shr1(a: &[u64; 8]) -> [u64; 8] {
    let mut out = [0u64; 8];
    for i in 0..8 {
        out[i] = a[i] >> 1;
        if i + 1 < 8 {
            out[i] |= a[i + 1] << 63;
        }
    }
    out
}

fn sub1(a: &[u64; 8]) -> [u64; 8] {
    let mut out = *a;
    for limb in &mut out {
        if *limb == 0 {
            *limb = u64::MAX;
        } else {
            *limb -= 1;
            break;
        }
    }
    out
}

fn bitlen(a: &[u64; 8]) -> u32 {
    for i in (0..8).rev() {
        if a[i] != 0 {
            return (i as u32) * 64 + (64 - a[i].leading_zeros());
        }
    }
    0
}

fn strictly_inside(z: &SignedLimbs, prod: &[u64; 8]) -> bool {
    // 2*|z| < P
    let mut twice = z.limb;
    let mut carry = 0u64;
    for limb in &mut twice {
        let next = *limb >> 63;
        *limb = (*limb << 1) | carry;
        carry = next;
    }
    if carry != 0 {
        return false;
    }
    cmp_limbs(&twice, prod) == std::cmp::Ordering::Less
}

fn cmp_limbs(a: &[u64; 8], b: &[u64; 8]) -> std::cmp::Ordering {
    for i in (0..8).rev() {
        if a[i] != b[i] {
            return a[i].cmp(&b[i]);
        }
    }
    std::cmp::Ordering::Equal
}

fn random_centered(prod: &[u64; 8], bits: u64) -> SignedLimbs {
    let mut limb = [0u64; 8];
    limb[0] = bits;
    limb[1] = bits.rotate_left(17);
    limb[2] = bits.wrapping_mul(0x9e37);
    // Fold into [0, P).
    // For a quick in-range sample, keep only the low bits of P.
    let width = bitlen(prod).saturating_sub(1).max(1);
    let words = width.div_ceil(64) as usize;
    for slot in limb.iter_mut().skip(words) {
        *slot = 0;
    }
    if words > 0 {
        let top_bits = width % 64;
        if top_bits != 0 {
            limb[words - 1] &= (1u64 << top_bits) - 1;
        }
    }
    if cmp_limbs(&limb, prod) != std::cmp::Ordering::Less {
        limb = shr1(prod);
    }
    let neg = bits & 1 == 1 && limb.iter().any(|&w| w != 0);
    SignedLimbs { neg, limb }
}

fn residues_of(z: &SignedLimbs, moduli: &[u16]) -> Vec<u8> {
    moduli
        .iter()
        .map(|&p| {
            let r = rem_limbs(&z.limb, p);
            if !z.neg || r == 0 {
                r as u8
            } else {
                (p - r) as u8
            }
        })
        .collect()
}

fn rem_limbs(a: &[u64; 8], p: u16) -> u16 {
    let mut rem = 0u128;
    for &limb in a.iter().rev() {
        rem = ((rem << 64) | u128::from(limb)) % u128::from(p);
    }
    rem as u16
}

fn quotient_ambiguous(z: &SignedLimbs, moduli: &[u16], prod: &[u64; 8]) -> bool {
    let mut q = 1u64 << 31;
    for &p in moduli {
        let pu = u64::from(p);
        let mp = div_mod_small(prod, pu).0;
        let mp_mod = rem_limbs(&mp, p) as u64;
        let inv = mod_inv(mp_mod, pu);
        let r = if !z.neg {
            u64::from(rem_limbs(&z.limb, p))
        } else {
            let rr = u64::from(rem_limbs(&z.limb, p));
            if rr == 0 { 0 } else { pu - rr }
        };
        let u = (r * inv) % pu;
        q = q.wrapping_add((u << 32) / pu);
    }
    let s = moduli.len() as u64;
    (q >> 32) != ((q + s - 1) >> 32)
}

fn div_mod_small(a: &[u64; 8], d: u64) -> ([u64; 8], u64) {
    let mut q = [0u64; 8];
    let mut rem = 0u128;
    for i in (0..8).rev() {
        let cur = (rem << 64) | u128::from(a[i]);
        q[i] = (cur / u128::from(d)) as u64;
        rem = cur % u128::from(d);
    }
    (q, rem as u64)
}

fn mod_inv(a: u64, m: u64) -> u64 {
    let (mut t, mut nt): (i64, i64) = (0, 1);
    let (mut r, mut nr): (i64, i64) = (m as i64, (a % m) as i64);
    while nr != 0 {
        let q = r / nr;
        (t, nt) = (nt, t - q * nt);
        (r, nr) = (nr, r - q * nr);
    }
    let _ = a;
    t.rem_euclid(m as i64) as u64
}
