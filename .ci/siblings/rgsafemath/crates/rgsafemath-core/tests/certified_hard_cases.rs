// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! The scalar kernels at the least accurate inputs that
//! `scripts/certify/sweep_hard_cases.c` found.
//!
//! `scripts/certify/hard_case_oracles.py` writes `data/hard_cases.tsv` from 256-bit
//! values. Each row holds the kernel, the input `x`, the binary64 number `y` nearest to
//! the exact result, and the remainder `(exact - y) / ulp(y)`.

use rgsafemath_core as rg;

const TABLE: &str = include_str!("data/hard_cases.tsv");

fn rows() -> impl Iterator<Item = (&'static str, f64, f64, f64)> {
    TABLE.lines().map(|line| {
        let mut fields = line.split('\t');
        let kernel = fields.next().expect("kernel name");
        let mut number = || {
            let hex = fields.next().and_then(|s| s.strip_prefix("0x"));
            let bits = u64::from_str_radix(hex.expect("0x number"), 16).expect("hex digits");
            f64::from_bits(bits)
        };
        (kernel, number(), number(), number())
    })
}

fn evaluate(kernel: &str, x: f64) -> f64 {
    match kernel {
        "atan_certified" => rg::atan_certified(x),
        "cospi_certified" => rg::cospi_certified(x),
        "erf_certified" => rg::erf_certified(x),
        "erfc_certified" => rg::erfc_certified(x),
        "erfcx_certified" => rg::erfcx_certified(x),
        "erfcx_deriv" => rg::erfcx_deriv(x, rg::erfcx_certified(x)),
        "exp_certified" => rg::exp_certified(x),
        "expm1_certified" => rg::expm1_certified(x),
        "half_minus_atan_over_pi" => rg::half_minus_atan_over_pi(x),
        "lambert_w0_certified" => rg::lambert_w0_certified(x),
        "lambert_wm1_certified" => rg::lambert_wm1_certified(x),
        "ln1p_certified" => rg::ln1p_certified(x),
        "ln_certified" => rg::ln_certified(x),
        "ln_reduced" => rg::ln_reduced(x),
        "log1mexp" => rg::log1mexp(x),
        "log_add_exp_certified" => rg::log_add_exp_certified(x, 0.015_625),
        "log_sinh_positive" => rg::log_sinh_positive(x),
        "phi1_certified" => rg::phi1_certified(x),
        "phi2_certified" => rg::phi2_certified(x),
        "sinhc" => rg::sinhc_pair_certified(x).0,
        "sinhc_e" => rg::sinhc_pair_certified(x).1,
        "sinpi_certified" => rg::sinpi_certified(x),
        _ => panic!("no kernel for the row {kernel}"),
    }
}

fn evaluate_slice(kernel: &str, xs: &[f64], out: &mut [f64]) -> bool {
    match kernel {
        "cospi_certified" => rg::cospi_certified_slice(xs, out),
        "erfcx_certified" => rg::erfcx_certified_slice(xs, out),
        "exp_certified" => rg::exp_certified_slice(xs, out),
        "phi1_certified" => rg::phi1_certified_slice(xs, out),
        "phi2_certified" => rg::phi2_certified_slice(xs, out),
        "sinpi_certified" => rg::sinpi_certified_slice(xs, out),
        _ => return false,
    }
    true
}

#[test]
fn hard_cases_stay_below_the_documented_limit() {
    let mut count = 0;
    let mut failures = Vec::new();
    for (kernel, x, y, remainder) in rows() {
        let ulp = y.abs().next_up() - y.abs();
        let error = ((evaluate(kernel, x) - y) / ulp - remainder).abs();
        if error.is_nan() || error > rg::ELEM_CERTIFIED_MAX_ULP {
            failures.push(format!("{kernel}({x:e}): {error:.4} ULP"));
        }
        count += 1;
    }
    assert!(count >= 100, "only {count} rows in the table");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Nine copies of the input fill one full vector and one tail element on every
/// instruction set.
#[test]
fn slice_kernels_return_the_scalar_bits_at_the_hard_cases() {
    for (kernel, x, _, _) in rows() {
        let mut out = [0.0; 9];
        if evaluate_slice(kernel, &[x; 9], &mut out) {
            let want = evaluate(kernel, x).to_bits();
            assert_eq!(out.map(f64::to_bits), [want; 9], "{kernel}({x:e})");
        }
    }
}
