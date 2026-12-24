// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! # `rgsafemath-core`
//!
//! SOTA certified compensated floating-point arithmetic, SIMD error-free
//! transformations, Ozaki Scheme II modular GEMM/Gram kernels, Sollya-certified
//! elementary reductions, and directed-rounding error enclosures.
//!
//! Designed as a zero-bloat Rust core with C11, C++20, Fortran 2008, and Python
//! bindings for the OmniPotentRPC / `scimap` scientific ecosystem (`amsel`,
//! `rsx-rs`, `rgpot`, `rgmin`, `rgsaddle`, `rgflux`, `rgdesc`).

#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

pub mod batchgeom;
pub mod centered_crt;
pub mod cert;
pub mod dispatch;
pub mod eft;
pub mod eig_cert;
pub mod elem;
pub mod exact;
pub mod frameops;
pub mod goal_cert;
pub mod half;
pub mod hwtopo;
pub mod s1frame;
pub mod s2frame;
pub mod s4geom;
// The builds without SIMD use only part of it.
#[cfg_attr(not(all(feature = "std", target_arch = "x86_64")), allow(dead_code))]
mod lanes;
pub mod ordered;
pub mod ozaki;
pub mod repro;
pub mod siam;
pub mod special;
pub mod tuned_profiles;

pub use centered_crt::{
    CENTERED_MODULI, CenterMode, CenteredCrtError, CenteredCrtGemm, CenteredCrtModeCost,
    CenteredCrtRecommendation, ExactGemmBackend, ExactGemmSelect, ODD_LATTICE_MODULI,
    OutputLatticePacked, OutputLatticePlan, OutputLatticeScaling, OutputLatticeSplitKPartial,
    SplitKPartial, centered_crt_gemm_i64, centered_crt_recommended_mode,
    centered_crt_split_k_partial, exact_gemm_dispatch, exact_gemm_dispatch_colmajor,
    exact_gemm_dispatch_colmajor_into, exact_gemm_dispatch_into, merge_output_lattice_partials,
    merge_split_k_partials, output_lattice_crt_gemm, output_lattice_exact_gemm,
    output_lattice_finalize_from_residues, output_lattice_integer_from_residues,
    output_lattice_mod_add_inplace, output_lattice_pack_residues, output_lattice_split_k_partial,
    plan_output_lattice, plan_output_lattice_with, residue_gemm_mod_u8,
};
pub use cert::{ErrorClass, Interval, exact_dot_f64, exact_sum_f64, gamma};
pub use dispatch::{
    BayesianDispatcher, DispatchPolicy, DispatcherStats, ExactGemmArm, context_features,
};
#[cfg(feature = "std")]
pub use dispatch::{
    global_dispatcher_observe, global_dispatcher_reset, global_dispatcher_select,
    global_dispatcher_set_policy, global_dispatcher_stats,
};
pub use eft::{
    Neumaier, Sum2, csr_dot2_residual, dot_k, dot_plain, dot2, dot2_dekker, dot2_seq, exact_fma_ro,
    fast_two_sum, gemm_dot2, gemm_dot2_colmajor, gemv_dot2, gemv_dot2_colmajor, sum_k, sum_plain,
    sum2, sum2_seq, two_prod, two_prod_fma, two_sum, unit_roundoff, verify_no_fp_contraction,
};
pub use eig_cert::{
    ExactGevError, GevRefineReport, ogita_aishima_sygev_refine,
    ogita_aishima_sygev_refine_colmajor, spd_solve_refine, spd_solve_refine_colmajor,
    sym_gev_b_orthonormalize_colmajor, sym_gev_exact_rayleigh, sym_gev_exact_residual,
    sym_gev_exact_residual_colmajor, sym_gev_subset_refine, sym_gev_subset_refine_block2_colmajor,
    sym_gev_subset_refine_colmajor,
};
pub use elem::{
    ATAN_POLY_REL_BOUND, ELEM_CERTIFIED_MAX_ULP, EXP_POLY_REL_BOUND, EXPM1_POLY_REL_BOUND,
    FRAC_1_PI_HI, FRAC_1_PI_LO, LN2_HI, LN2_LO, PI_2_HI, PI_2_LO, atan_certified, exp_certified,
    exp_certified_slice, expm1_certified, half_minus_atan_over_pi, ln_certified, ln_reduced,
    ln1p_certified, one_minus_sum,
};
pub use exact::{DenseResidualError, gemm_exact_residual, gemm_exact_residual_colmajor};
pub use goal_cert::{
    GoalCertError, GoalCertGpBounds, GoalCertRefineResult, GoalCertResult, goal_cert_gp_posterior,
    goal_cert_gp_posterior_colmajor, goal_cert_pcg_refine, goal_cert_pcg_refine_colmajor,
};
pub use half::{
    bf16_to_f64, dot_bf16_certified, dot_f16_certified, f16_to_f64, f64_to_bf16, f64_to_f16,
    gemm_bf16_certified, gemm_f16_certified, repro_sum_bf16, repro_sum_f16, sum_bf16_certified,
    sum_f16_certified,
};
pub use hwtopo::{HardwareTopology, TopologySource};
pub use ordered::{OrderedError, OrderedF64, OrderedOp};
pub use ozaki::{
    F64_EXACT_INTEGER_MAX, MAX_CRT_CHUNK, OZAKI_II_INT8_MODULI, OzakiError, OzakiGemm, OzakiMode,
    gram_upper_f32, gram_upper_f64, gram_upper_f64_simd, gram_upper_ozaki_ii, gram_upper_u64,
    ozaki2_dot, ozaki2_gemm, ozaki2_gemm_colmajor, ozaki2_gemm_into, ozaki2_gemm_into_colmajor,
    u64_values_fit_f64,
};
pub use repro::{REPRO_LIMBS, ReproAcc, repro_dot, repro_sum};
pub use siam::{
    WelfordState, acos_certified, acute_angle_rad, angle_rad, asin_certified, asinc_certified,
    asinc_deriv_certified, atan2_certified, blue_norm2, blue_norm2_rows, chan_merge, comp_clenshaw,
    comp_horner, exact_sum_sign, fab_sum, fast_acc_sum, kahan_triangle_area, ldexp_f64,
    log_sinh_positive, log1mexp, mgs2_reorthogonalize, robust_complex_div, ruiz_equilibrate,
    ruiz_equilibrate_colmajor, ruiz_equilibrate_with_iters, ruiz_equilibrate_with_iters_colmajor,
    safe_givens, solve_quadratic_real, subspace_angles_rad, welford_stats,
};
pub use special::{
    ERFCX_MOBIUS_REL_BOUND, cospi_certified, cospi_certified_slice, erf_certified, erfc_certified,
    erfcx_certified, erfcx_certified_slice, erfcx_deriv, erfcx_deriv_slice, lambert_w0_certified,
    lambert_wm1_certified, log_add_exp_certified, log_sum_exp_certified, phi1_certified,
    phi1_certified_slice, phi2_certified, phi2_certified_slice, sincospi_certified,
    sincospi_certified_slice, sinhc_pair_certified, sinpi_certified, sinpi_certified_slice,
};
pub use tuned_profiles::{
    A100_SM80_PROFILE, ARM_NEON_PROFILE, CpuTunedProfile, GpuTunedProfile, PORTABLE_PROFILE,
    RTX5070_SM120_PROFILE, X86_AVX2_PROFILE, ZEN5_AVX512_PROFILE, default_cpu_profile,
    runtime_cpu_profile,
};

#[cfg(feature = "ndarray")]
pub mod ndarray_ext {
    //! Optional `ndarray` convenience wrappers over [`crate::eft`] and [`crate::ozaki`].

    use alloc::borrow::Cow;
    use alloc::vec::Vec;

    use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

    use crate::eft::{gemm_dot2, gemv_dot2};
    use crate::ozaki::{OzakiMode, ozaki2_gemm};

    fn contiguous_1d<'a>(v: &'a ArrayView1<'_, f64>) -> Cow<'a, [f64]> {
        match v.as_slice() {
            Some(s) => Cow::Borrowed(s),
            None => Cow::Owned(v.iter().copied().collect()),
        }
    }

    fn contiguous_2d<'a>(a: &'a ArrayView2<'_, f64>) -> Cow<'a, [f64]> {
        match a.as_slice() {
            Some(s) => Cow::Borrowed(s),
            None => Cow::Owned(a.iter().copied().collect()),
        }
    }

    fn vec_to_array2(m: usize, n: usize, v: Vec<f64>) -> Array2<f64> {
        let Ok(arr) = Array2::from_shape_vec((m, n), v) else {
            unreachable!("output length is m * n");
        };
        arr
    }

    /// Compensated `y = A * x` via SIMD `Dot2`.
    pub fn gemv_dot2_nd(a: ArrayView2<f64>, x: ArrayView1<f64>) -> Array1<f64> {
        let (m, k) = a.dim();
        let a_buf = contiguous_2d(&a);
        let x_buf = contiguous_1d(&x);
        let mut out = alloc::vec![0.0; m];
        gemv_dot2(&a_buf, m, k, &x_buf, &mut out);
        Array1::from_vec(out)
    }

    /// Compensated `C = A * B` via SIMD `Dot2`.
    pub fn gemm_dot2_nd(a: ArrayView2<f64>, b: ArrayView2<f64>) -> Array2<f64> {
        let (m, k) = a.dim();
        let (bk, n) = b.dim();
        assert_eq!(k, bk, "gemm_dot2_nd: inner dimensions differ");
        let a_buf = contiguous_2d(&a);
        let b_buf = contiguous_2d(&b);
        let mut out = alloc::vec![0.0; m * n];
        gemm_dot2(&a_buf, &b_buf, m, k, n, &mut out);
        vec_to_array2(m, n, out)
    }

    /// Ozaki Scheme II matrix product on `ndarray::ArrayView2`.
    pub fn ozaki2_gemm_nd(
        a: ArrayView2<f64>,
        b: ArrayView2<f64>,
        mode: OzakiMode,
    ) -> (Array2<f64>, Option<Array2<f64>>, usize) {
        let (m, k) = a.dim();
        let (bk, n) = b.dim();
        assert_eq!(k, bk, "ozaki2_gemm_nd: inner dimensions differ");
        let a_buf = contiguous_2d(&a);
        let b_buf = contiguous_2d(&b);
        let res = ozaki2_gemm(&a_buf, &b_buf, m, k, n, mode);
        let val = vec_to_array2(m, n, res.value);
        let bnd = res.abs_bound.map(|v| vec_to_array2(m, n, v));
        (val, bnd, res.moduli)
    }
}
