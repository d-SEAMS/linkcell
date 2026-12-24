// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Output bits of the public kernels, held as one digest per function.
//!
//! One changed output bit changes the digest, so these tables tie every architecture,
//! instruction set, feature set and compiler to the same results. The inputs come from
//! integer arithmetic and single IEEE-754 operations, so every target draws the same
//! ones.
//!
//! On a mismatch the test prints the rows it computed. Update a table only for an
//! intended change of a kernel, and state in the changelog that its output bits change.

use rgsafemath_core as rg;

/// A prime, so that every slice kernel also runs its tail.
const POINTS: usize = 2053;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A multiple of `2^-53` in `[0, 1)`.
    fn unit(&mut self) -> f64 {
        const TWO_M53: f64 = f64::from_bits(0x3ca0_0000_0000_0000);
        (self.next() >> 11) as f64 * TWO_M53
    }
}

struct Digest(u64);

impl Digest {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    /// NaN has no defined payload, so no input of these tables may produce one.
    fn push(&mut self, y: f64) {
        assert!(!y.is_nan(), "NaN output");
        self.0 = (self.0 ^ y.to_bits()).wrapping_mul(0x0000_0100_0000_01b3);
        self.0 ^= self.0 >> 29;
    }

    fn extend(&mut self, ys: &[f64]) {
        ys.iter().for_each(|&y| self.push(y));
    }
}

/// Points of `[lo, hi]`. Every second one is uniform in value. The others are uniform in
/// bit pattern when both ends have the same sign, which reaches the small binades.
fn points(lo: f64, hi: f64) -> Vec<f64> {
    let mut rng = SplitMix64(lo.to_bits() ^ hi.to_bits().rotate_left(17));
    let (a, b) = (lo.to_bits(), hi.to_bits());
    let one_signed = (a ^ b) >> 63 == 0;
    let (first, count) = (a.min(b), a.abs_diff(b));
    (0..POINTS)
        .map(|i| {
            if one_signed && i % 2 == 1 {
                f64::from_bits(first + rng.next() % count)
            } else {
                (lo + (hi - lo) * rng.unit()).clamp(lo, hi)
            }
        })
        .collect()
}

/// Signed numbers with exponents from `-spread` to `spread`.
fn spread_vector(seed: u64, n: usize, spread: u64) -> Vec<f64> {
    let mut rng = SplitMix64(seed);
    (0..n)
        .map(|_| {
            let u = rng.next();
            let exponent = 1023 - spread + ((u >> 52) & 0x7ff) % (2 * spread + 1);
            f64::from_bits((u & 0x800f_ffff_ffff_ffff) | (exponent << 52))
        })
        .collect()
}

fn vector(seed: u64, n: usize) -> Vec<f64> {
    spread_vector(seed, n, 30)
}

/// A vector with `v[n - 1 - i] = sign * v[i]`.
///
/// For `sign = -1` its sum is zero, or the middle element if `n` is odd. The same
/// holds for the dot product of a vector with `sign = -1` and one with `sign = 1`. A
/// compensated kernel then returns mostly rounding errors, and these depend on the order
/// of its additions.
fn mirrored(seed: u64, n: usize, sign: f64) -> Vec<f64> {
    let mut v = spread_vector(seed, n, 100);
    for i in 0..n / 2 {
        v[n - 1 - i] = sign * v[i];
    }
    v
}

/// Row-major `rows x cols` matrix of [`mirrored`] rows.
fn mirrored_rows(seed: u64, rows: usize, cols: usize, sign: f64) -> Vec<f64> {
    (0..rows as u64)
        .flat_map(|i| mirrored(seed + i, cols, sign))
        .collect()
}

fn transposed(a: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    (0..rows * cols)
        .map(|i| a[i % rows * cols + i / rows])
        .collect()
}

/// Symmetric matrix with the given diagonal and off-diagonal entries below
/// `coupling / 2` in magnitude.
fn symmetric(seed: u64, n: usize, coupling: f64, diagonal: impl Fn(usize) -> f64) -> Vec<f64> {
    let mut rng = SplitMix64(seed);
    let mut a = vec![0.0; n * n];
    for i in 0..n {
        a[i * n + i] = diagonal(i);
        for j in 0..i {
            let v = coupling * (rng.unit() - 0.5);
            a[i * n + j] = v;
            a[j * n + i] = v;
        }
    }
    a
}

type Rows = Vec<(&'static str, u64)>;

fn assert_table(expected: &[(&str, u64)], actual: &Rows) {
    if expected != actual.as_slice() {
        println!();
        for (name, digest) in actual {
            let hex = format!("{digest:016x}");
            let groups: Vec<&str> = (0..4).map(|i| &hex[4 * i..4 * i + 4]).collect();
            println!("    (\"{name}\", 0x{}),", groups.join("_"));
        }
        let changed: Vec<&str> = actual
            .iter()
            .filter(|row| !expected.contains(row))
            .map(|row| row.0)
            .collect();
        panic!("output bits differ from the table: {changed:?}");
    }
}

type Scalar = fn(f64) -> f64;
type Slice = fn(&[f64], &mut [f64]);
/// Name of a kernel, the kernel, its slice version, and the intervals that cover its branches.
type Row = (&'static str, Scalar, Option<Slice>, &'static [(f64, f64)]);

const SCALAR_KERNELS: &[Row] = &[
    (
        "exp_certified",
        rg::exp_certified,
        Some(rg::exp_certified_slice),
        &[(-746.0, -1e-20), (1e-20, 709.7), (-1.0, 1.0)],
    ),
    (
        "expm1_certified",
        rg::expm1_certified,
        None,
        &[(-40.0, -1e-20), (1e-20, 709.7), (-1.0, 1.0)],
    ),
    (
        "ln_certified",
        rg::ln_certified,
        None,
        &[(5e-324, 1.0), (1.0, f64::MAX), (0.5, 2.0)],
    ),
    ("ln_reduced", rg::ln_reduced, None, &[(1.0, 1.999_999)]),
    (
        "ln1p_certified",
        rg::ln1p_certified,
        None,
        &[(-0.999_999, -1e-20), (1e-300, f64::MAX), (-0.5, 1.0)],
    ),
    (
        "log1mexp",
        rg::log1mexp,
        None,
        &[(5e-324, 800.0), (0.01, 3.0)],
    ),
    (
        "log_sinh_positive",
        rg::log_sinh_positive,
        None,
        &[(5e-324, 1e308), (0.01, 30.0)],
    ),
    (
        "atan_certified",
        rg::atan_certified,
        None,
        &[(-1e300, -1e-300), (1e-300, 1e300), (-2.0, 2.0)],
    ),
    (
        "half_minus_atan_over_pi",
        rg::half_minus_atan_over_pi,
        None,
        &[(-1e300, -1e-300), (1e-300, 1e308), (-2.0, 2.0)],
    ),
    (
        "asin_certified",
        rg::asin_certified,
        None,
        &[(1e-300, 1.0), (-1.0, 1.0)],
    ),
    (
        "acos_certified",
        rg::acos_certified,
        None,
        &[(1e-300, 1.0), (-1.0, 1.0)],
    ),
    (
        "asinc_certified",
        rg::asinc_certified,
        None,
        &[(-0.999_999, 1.0)],
    ),
    (
        "asinc_deriv_certified",
        rg::asinc_deriv_certified,
        None,
        &[(-0.999_999, 1.0)],
    ),
    (
        "erf_certified",
        rg::erf_certified,
        None,
        &[(5e-324, 6.5), (-6.5, 6.5)],
    ),
    (
        "erfc_certified",
        rg::erfc_certified,
        None,
        &[(-7.0, -1e-20), (1e-20, 27.3), (-1.0, 1.0)],
    ),
    (
        "erfcx_certified",
        rg::erfcx_certified,
        Some(rg::erfcx_certified_slice),
        &[(-26.6, -1e-20), (1e-20, 1e300), (0.0, 30.0)],
    ),
    (
        "erfcx_deriv(x, erfcx(x))",
        |x| rg::erfcx_deriv(x, rg::erfcx_certified(x)),
        None,
        &[(-26.6, -1e-20), (1e-20, 1e165), (0.0, 30.0)],
    ),
    (
        "lambert_w0_certified",
        rg::lambert_w0_certified,
        None,
        &[
            (-0.367_879_441_171_442_3, -1e-300),
            (1e-300, f64::MAX),
            (0.0, 50.0),
        ],
    ),
    (
        "lambert_wm1_certified",
        rg::lambert_wm1_certified,
        None,
        &[(-0.367_879_441_171_442_3, -5e-324)],
    ),
    (
        "phi1_certified",
        rg::phi1_certified,
        Some(rg::phi1_certified_slice),
        &[(-800.0, -1e-20), (1e-20, 716.0), (-1.0, 1.0)],
    ),
    (
        "phi2_certified",
        rg::phi2_certified,
        Some(rg::phi2_certified_slice),
        &[(-1e20, -1e-20), (1e-20, 723.0), (-1.0, 1.0)],
    ),
    (
        "sinpi_certified",
        rg::sinpi_certified,
        Some(rg::sinpi_certified_slice),
        &[(-1e16, -1e-300), (1e-300, 1e16), (-3.0, 3.0)],
    ),
    (
        "cospi_certified",
        rg::cospi_certified,
        Some(rg::cospi_certified_slice),
        &[(-1e16, -1e-300), (1e-300, 1e16), (-3.0, 3.0)],
    ),
    (
        "sincospi_certified.0",
        |x| rg::sincospi_certified(x).0,
        None,
        &[(1e-300, 1e16), (-3.0, 3.0)],
    ),
    (
        "sincospi_certified.1",
        |x| rg::sincospi_certified(x).1,
        None,
        &[(1e-300, 1e16), (-3.0, 3.0)],
    ),
    (
        "sinhc_pair_certified.0",
        |x| rg::sinhc_pair_certified(x).0,
        None,
        &[(1e-20, 717.0), (-2.0, 2.0)],
    ),
    (
        "sinhc_pair_certified.1",
        |x| rg::sinhc_pair_certified(x).1,
        None,
        &[(1e-20, 717.0), (-2.0, 2.0)],
    ),
    (
        "log_add_exp_certified(x, 1/64)",
        |x| rg::log_add_exp_certified(x, 0.015_625),
        None,
        &[(-800.0, 800.0), (-2.0, 2.0)],
    ),
    (
        "log_add_exp_certified(x, -x)",
        |x| rg::log_add_exp_certified(x, -x),
        None,
        &[(1e-20, 400.0)],
    ),
];

const SCALAR_BITS: &[(&str, u64)] = &[
    ("exp_certified", 0xe8db_996e_f0c2_9335),
    ("expm1_certified", 0x4df8_73ad_e21c_30cc),
    ("ln_certified", 0xa11a_d9d2_770f_6cfd),
    ("ln_reduced", 0x04cf_015b_be2f_f17d),
    ("ln1p_certified", 0xbd32_cb65_9d1a_902b),
    ("log1mexp", 0xece2_e275_8670_061a),
    ("log_sinh_positive", 0xcb1b_ebeb_52e1_1820),
    ("atan_certified", 0xcf8b_792b_c317_c91e),
    ("half_minus_atan_over_pi", 0xef7c_5057_8e40_7518),
    ("asin_certified", 0x4201_87de_920f_e740),
    ("acos_certified", 0x869c_4531_5165_924a),
    ("asinc_certified", 0x40d6_c35a_02c9_e27c),
    ("asinc_deriv_certified", 0x457f_cd79_5484_c78f),
    ("erf_certified", 0xef48_cefc_0851_60b1),
    ("erfc_certified", 0x2867_9ee6_5019_1582),
    ("erfcx_certified", 0x7b84_4946_d1ee_8016),
    ("erfcx_deriv(x, erfcx(x))", 0xa7d8_7b0b_bb0b_65f5),
    ("lambert_w0_certified", 0x6d9c_637a_916d_d70c),
    ("lambert_wm1_certified", 0xb8e7_b515_8a2b_cf1b),
    ("phi1_certified", 0x2281_52e8_b657_7d0c),
    ("phi2_certified", 0x92d5_7eee_5368_59ef),
    ("sinpi_certified", 0xa1f2_cd0d_531a_b127),
    ("cospi_certified", 0xa124_7725_aa06_29b7),
    ("sincospi_certified.0", 0xeaa9_79a1_f1be_88ff),
    ("sincospi_certified.1", 0xae28_4520_c105_5813),
    ("sinhc_pair_certified.0", 0x51e0_532e_c90a_e63f),
    ("sinhc_pair_certified.1", 0x577f_d270_dbc9_bb28),
    ("log_add_exp_certified(x, 1/64)", 0xb96a_bc28_dfa2_d3cc),
    ("log_add_exp_certified(x, -x)", 0x5f8b_c24d_5690_ed5a),
];

#[test]
fn scalar_kernels_return_the_recorded_bits() {
    let mut rows = Rows::new();
    for &(name, kernel, slice, ranges) in SCALAR_KERNELS {
        let (mut scalar, mut batched) = (Digest::new(), Digest::new());
        for &(lo, hi) in ranges {
            let xs = points(lo, hi);
            xs.iter().for_each(|&x| scalar.push(kernel(x)));
            if let Some(slice) = slice {
                let mut out = vec![0.0; xs.len()];
                slice(&xs, &mut out);
                batched.extend(&out);
            }
        }
        if slice.is_some() {
            assert_eq!(scalar.0, batched.0, "{name}: slice and scalar bits differ");
        }
        rows.push((name, scalar.0));
    }
    assert_table(SCALAR_BITS, &rows);
}

const REDUCTION_BITS: &[(&str, u64)] = &[
    ("sum2", 0x19dd_060b_303f_4e5f),
    ("dot2", 0xb0ff_610f_a8dd_95a3),
    ("sum_k(3)", 0x21f8_e396_3f9c_dcf8),
    ("dot_k(3)", 0xf003_be2e_c57c_6b25),
    ("repro_sum", 0x8681_fefa_67e8_45c6),
    ("repro_dot", 0x3b9e_d6b5_c749_e80a),
    ("exact_dot_f64", 0x3b9e_d6b5_c749_e80a),
    ("Interval::dot_enclosure", 0x527e_575c_32f9_1620),
    ("blue_norm2", 0xc115_bdc4_3872_e572),
    ("fab_sum", 0x832e_4c31_a2c1_17c8),
    ("fast_acc_sum", 0x8681_fefa_67e8_45c6),
    ("one_minus_sum", 0x0ce7_2c5c_078f_d716),
    ("log_sum_exp_certified", 0x313a_605d_2354_d8d6),
    ("welford_stats", 0x5682_e0bc_f851_c202),
    ("comp_horner", 0x2641_f041_d639_d53f),
    ("comp_clenshaw", 0x3343_9bc1_dd1e_a28a),
    ("angle_rad", 0x74fe_8236_537b_eed5),
    ("atan2_certified", 0x1d7e_4f45_c9bc_f7af),
    ("robust_complex_div", 0x4f0f_2da6_74d7_f6b7),
    ("safe_givens", 0x020b_2857_a242_fef2),
    ("solve_quadratic_real", 0x4f30_836f_0058_1174),
    ("kahan_triangle_area", 0x4e05_4ff0_76d4_1a38),
];

/// Digest of `f` over vectors of every length up to 67 and two longer ones.
fn over_lengths(mut f: impl FnMut(&[f64], &[f64], &mut Digest)) -> u64 {
    let mut digest = Digest::new();
    for n in (1..=67).chain([255, 1000]) {
        let (s, t) = (n as u64, 1 << 20 | n as u64);
        f(&vector(s, n), &vector(t, n), &mut digest);
        f(&mirrored(s, n, -1.0), &mirrored(t, n, 1.0), &mut digest);
    }
    digest.0
}

/// Digest of `f` over triples of scalars.
fn over_triples(mut f: impl FnMut(f64, f64, f64, &mut Digest)) -> u64 {
    let mut digest = Digest::new();
    for &[a, b, c] in vector(77, 3 * POINTS).as_chunks().0 {
        f(a, b, c, &mut digest);
    }
    digest.0
}

#[test]
fn reductions_return_the_recorded_bits() {
    let mut rows = Rows::new();
    let mut row = |name, digest| rows.push((name, digest));

    row("sum2", over_lengths(|x, _, d| d.push(rg::sum2(x))));
    row("dot2", over_lengths(|x, y, d| d.push(rg::dot2(x, y))));
    row("sum_k(3)", over_lengths(|x, _, d| d.push(rg::sum_k(x, 3))));
    row(
        "dot_k(3)",
        over_lengths(|x, y, d| d.push(rg::dot_k(x, y, 3))),
    );
    row(
        "repro_sum",
        over_lengths(|x, _, d| d.push(rg::repro_sum(x))),
    );
    row(
        "repro_dot",
        over_lengths(|x, y, d| d.push(rg::repro_dot(x, y))),
    );
    row(
        "exact_dot_f64",
        over_lengths(|x, y, d| d.push(rg::exact_dot_f64(x, y))),
    );
    row(
        "Interval::dot_enclosure",
        over_lengths(|x, y, d| {
            let v = rg::Interval::dot_enclosure(x, y);
            d.extend(&[v.lo, v.hi]);
        }),
    );
    row(
        "blue_norm2",
        over_lengths(|x, _, d| d.push(rg::blue_norm2(x))),
    );
    row(
        "fab_sum",
        over_lengths(|x, _, d| d.push(rg::fab_sum(x, 32))),
    );
    row(
        "fast_acc_sum",
        over_lengths(|x, _, d| d.push(rg::fast_acc_sum(x))),
    );
    row(
        "one_minus_sum",
        over_lengths(|x, _, d| d.push(rg::one_minus_sum(x))),
    );
    row(
        "log_sum_exp_certified",
        over_lengths(|x, _, d| d.push(rg::log_sum_exp_certified(x))),
    );
    row(
        "welford_stats",
        over_lengths(|x, _, d| {
            let stats = rg::welford_stats(x);
            d.extend(&[stats.mean, stats.m2]);
        }),
    );
    row(
        "comp_horner",
        over_lengths(|x, _, d| d.push(rg::comp_horner(x, 0.7))),
    );
    row(
        "comp_clenshaw",
        over_lengths(|x, _, d| {
            let (value, bound) = rg::comp_clenshaw(x, 0.7);
            d.extend(&[value, bound]);
        }),
    );
    row(
        "angle_rad",
        over_lengths(|x, y, d| d.push(rg::angle_rad(x, y))),
    );
    row(
        "atan2_certified",
        over_triples(|y, x, _, d| d.push(rg::atan2_certified(y, x))),
    );
    row(
        "robust_complex_div",
        over_triples(|a, b, c, d| {
            let (re, im) = rg::robust_complex_div(a, b, c, -a);
            d.extend(&[re, im]);
        }),
    );
    row(
        "safe_givens",
        over_triples(|f, g, _, d| {
            let (c, s, r) = rg::safe_givens(f, g);
            d.extend(&[c, s, r]);
        }),
    );
    row(
        "solve_quadratic_real",
        over_triples(|a, b, c, d| {
            if let Some((x1, x2)) = rg::solve_quadratic_real(a, b, c) {
                d.extend(&[x1, x2]);
            }
        }),
    );
    row(
        "kahan_triangle_area",
        over_triples(|a, b, _, d| {
            let (a, b) = (a.abs(), b.abs());
            d.push(rg::kahan_triangle_area(a, b, a.max(b)));
        }),
    );

    assert_table(REDUCTION_BITS, &rows);
}

const MATRIX_BITS: &[(&str, u64)] = &[
    ("gemv_dot2", 0x659d_7064_1a78_718f),
    ("gemv_dot2_colmajor", 0x7b79_f9a3_5fef_e8bd),
    ("gemm_dot2", 0x7a11_f256_dfe4_4dea),
    ("gemm_dot2_colmajor", 0x0c51_2bd5_c83d_551c),
    ("exact_gemm_dispatch", 0x453b_f309_af6a_5839),
    ("gemm_exact_residual", 0x4428_0122_db86_808d),
    ("ozaki2_gemm", 0x3a21_b13f_6453_2f52),
    ("csr_dot2_residual", 0xaed9_5424_1bd0_da6f),
    ("mgs2_reorthogonalize", 0x1148_9d61_4738_1ce0),
    ("subspace_angles_rad", 0xdf30_c2ed_d62d_ec25),
    ("ruiz_equilibrate", 0x69d7_093f_a39c_5bb4),
    ("spd_solve_refine_colmajor", 0xfddc_33f6_a7ed_c863),
    ("goal_cert_pcg_refine_colmajor", 0x30ba_5cbf_58ab_724e),
    ("ogita_aishima_sygev_refine_colmajor", 0x00ea_c112_128d_3d67),
];

#[test]
fn matrix_kernels_return_the_recorded_bits() {
    let mut rows = Rows::new();
    let mut row = |name, outputs: &[&[f64]]| {
        let mut digest = Digest::new();
        outputs.iter().for_each(|ys| digest.extend(ys));
        rows.push((name, digest.0));
    };

    // Sizes that leave a tail on every vector loop. `k` is odd, so each inner product
    // cancels to its middle term.
    let (m, k, n) = (13, 37, 11);
    let (a, b_cm) = (mirrored_rows(5, m, k, -1.0), mirrored_rows(50, n, k, 1.0));
    let (a_cm, b) = (transposed(&a, m, k), transposed(&b_cm, n, k));
    let c = vector(7, m * n);
    let filled = |f: &dyn Fn(&mut [f64])| {
        let mut out = vec![0.0; m * n];
        f(&mut out);
        out
    };
    row(
        "gemv_dot2",
        &[&filled(&|out| {
            rg::gemv_dot2(&a, m, k, &b_cm[..k], &mut out[..m])
        })],
    );
    row(
        "gemv_dot2_colmajor",
        &[&filled(&|out| {
            rg::gemv_dot2_colmajor(&a_cm, m, k, &b_cm[..k], &mut out[..m])
        })],
    );
    row(
        "gemm_dot2",
        &[&filled(&|out| rg::gemm_dot2(&a, &b, m, k, n, out))],
    );
    row(
        "gemm_dot2_colmajor",
        &[&filled(&|out| {
            rg::gemm_dot2_colmajor(&a_cm, &b_cm, m, k, n, out)
        })],
    );
    row(
        "exact_gemm_dispatch",
        &[
            &rg::exact_gemm_dispatch(&a, &b, m, k, n, rg::ExactGemmSelect::Auto)
                .expect("finite inputs"),
        ],
    );
    row(
        "gemm_exact_residual",
        &[&filled(&|out| {
            rg::gemm_exact_residual(&a, &b, &c, m, k, n, out).expect("finite inputs")
        })],
    );
    let ozaki = rg::ozaki2_gemm(&a, &b, m, k, n, rg::OzakiMode::Certified);
    row(
        "ozaki2_gemm",
        &[&ozaki.value, &ozaki.abs_bound.expect("certified mode")],
    );
    let indptr: Vec<usize> = (0..=m).map(|i| i * k).collect();
    let indices: Vec<usize> = (0..m * k).map(|i| i % k).collect();
    let mut sizes = vec![0.0; m * n];
    let residual = filled(&|out| {
        rg::csr_dot2_residual(&indptr, &indices, &a, &b, &c, m, n, out, None);
    });
    rg::csr_dot2_residual(
        &indptr,
        &indices,
        &a,
        &b,
        &c,
        m,
        n,
        &mut vec![0.0; m * n],
        Some(&mut sizes),
    );
    row("csr_dot2_residual", &[&residual, &sizes]);

    let mut basis = vector(8, k * m);
    let rank = rg::mgs2_reorthogonalize(&mut basis, k, m);
    assert_eq!(rank, m);
    row("mgs2_reorthogonalize", &[&basis]);
    let mut other = vector(9, k * 3);
    rg::mgs2_reorthogonalize(&mut other, k, 3);
    row(
        "subspace_angles_rad",
        &[&rg::subspace_angles_rad(&basis, &other, k, m, 3)],
    );
    let mut scaled = c.clone();
    let (dr, dc) = rg::ruiz_equilibrate(&mut scaled, m, n, 20, 1e-12);
    row("ruiz_equilibrate", &[&scaled, &dr, &dc]);

    // One symmetric definite system with `n` unknowns and 3 right-hand sides.
    let spd = symmetric(10, n, 0.5, |i| 4.0 + i as f64);
    let rhs: Vec<f64> = vector(11, 3 * n).iter().map(|v| v.abs().sqrt()).collect();
    let mut x = vec![0.0; 3 * n];
    let (steps, backward) =
        rg::spd_solve_refine_colmajor(&spd, &rhs, &mut x, n, 3, 3, 0.0).expect("definite matrix");
    row(
        "spd_solve_refine_colmajor",
        &[&x, &[steps as f64, backward]],
    );

    let noise = vec![0.25; n];
    let jacobi: Vec<f64> = (0..n * n)
        .map(|i| if i % (n + 1) == 0 { spd[i].sqrt() } else { 0.0 })
        .collect();
    let refined = rg::goal_cert_pcg_refine_colmajor(
        &spd,
        &noise,
        &jacobi,
        &rhs,
        &[1e10, 1e10],
        1e-8,
        1e-8,
        40,
        n,
        3,
    )
    .expect("definite matrix");
    let bounds = &refined.bounds;
    row(
        "goal_cert_pcg_refine_colmajor",
        &[
            &bounds.mean_center,
            &bounds.mean_half_width,
            &bounds.var_lo,
            &bounds.var_hi,
            &bounds.residual,
            &bounds.u_diag,
            &[refined.rounds_used as f64],
        ],
    );

    let stiffness = symmetric(12, n, 1e-3, |i| 1.0 + i as f64);
    let overlap = symmetric(13, n, 1e-3, |_| 1.0);
    let mut vectors = symmetric(0, n, 0.0, |_| 1.0);
    let mut values = vec![0.0; n];
    rg::ogita_aishima_sygev_refine_colmajor(
        &stiffness,
        &overlap,
        &mut vectors,
        &mut values,
        n,
        4,
        1e-14,
    )
    .expect("definite overlap");
    row("ogita_aishima_sygev_refine_colmajor", &[&vectors, &values]);

    assert_table(MATRIX_BITS, &rows);
}
