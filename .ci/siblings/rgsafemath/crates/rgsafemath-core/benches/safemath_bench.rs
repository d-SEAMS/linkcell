// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use rgsafemath_core::{
    OzakiMode, atan_certified, cospi_certified, cospi_certified_slice, dot_plain, dot2, dot2_seq,
    erf_certified, erfc_certified, erfcx_certified, erfcx_certified_slice, exp_certified,
    exp_certified_slice, expm1_certified, gemm_dot2, gram_upper_f64, gram_upper_f64_simd,
    gram_upper_ozaki_ii, gram_upper_u64, lambert_w0_certified, lambert_wm1_certified, ln_certified,
    log_sum_exp_certified, ozaki2_gemm, phi1_certified, phi1_certified_slice, phi2_certified,
    phi2_certified_slice, repro_dot, repro_sum, sinpi_certified, sinpi_certified_slice, sum_plain,
    sum2, sum2_seq,
};
use std::hint::black_box;

fn bench_sum_and_dot(c: &mut Criterion) {
    let mut group = c.benchmark_group("sum_and_dot");
    for &n in &[256usize, 4096, 65536] {
        let x: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.37).sin()).collect();
        let y: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.61).cos()).collect();
        group.throughput(Throughput::Elements(n as u64));

        group.bench_with_input(BenchmarkId::new("sum_plain", n), &n, |b, _| {
            b.iter(|| sum_plain(black_box(&x)))
        });
        group.bench_with_input(BenchmarkId::new("sum2_seq", n), &n, |b, _| {
            b.iter(|| sum2_seq(black_box(&x)))
        });
        group.bench_with_input(BenchmarkId::new("sum2_simd", n), &n, |b, _| {
            b.iter(|| sum2(black_box(&x)))
        });
        group.bench_with_input(BenchmarkId::new("repro_sum_simd", n), &n, |b, _| {
            b.iter(|| repro_sum(black_box(&x)))
        });
        group.bench_with_input(BenchmarkId::new("dot_plain", n), &n, |b, _| {
            b.iter(|| dot_plain(black_box(&x), black_box(&y)))
        });
        group.bench_with_input(BenchmarkId::new("dot2_seq", n), &n, |b, _| {
            b.iter(|| dot2_seq(black_box(&x), black_box(&y)))
        });
        group.bench_with_input(BenchmarkId::new("dot2_simd", n), &n, |b, _| {
            b.iter(|| dot2(black_box(&x), black_box(&y)))
        });
        group.bench_with_input(BenchmarkId::new("repro_dot_simd", n), &n, |b, _| {
            b.iter(|| repro_dot(black_box(&x), black_box(&y)))
        });
    }
    group.finish();
}

fn bench_gemm_and_ozaki(c: &mut Criterion) {
    let mut group = c.benchmark_group("gemm_and_ozaki");
    for &n in &[32usize, 64, 128] {
        let a: Vec<f64> = (0..n * n).map(|i| ((i as f64) * 0.13).sin()).collect();
        let b: Vec<f64> = (0..n * n).map(|i| ((i as f64) * 0.29).cos()).collect();
        let mut out = vec![0.0; n * n];
        group.throughput(Throughput::Elements((2 * n * n * n) as u64));

        group.bench_with_input(BenchmarkId::new("gemm_dot2_simd", n), &n, |bn, &sz| {
            bn.iter(|| {
                gemm_dot2(
                    black_box(&a),
                    black_box(&b),
                    sz,
                    sz,
                    sz,
                    black_box(&mut out),
                )
            })
        });
        group.bench_with_input(
            BenchmarkId::new("ozaki2_gemm_certified", n),
            &n,
            |bn, &sz| {
                bn.iter(|| {
                    ozaki2_gemm(
                        black_box(&a),
                        black_box(&b),
                        sz,
                        sz,
                        sz,
                        OzakiMode::Certified,
                    )
                })
            },
        );
    }
    group.finish();
}

fn bench_gram_and_elem(c: &mut Criterion) {
    let mut group = c.benchmark_group("gram_and_elem");
    let rows = 512usize;
    let cols = 32usize;
    let data: Vec<u16> = (0..rows * cols)
        .map(|i| ((i * 37 + 11) % 200) as u16)
        .collect();
    group.bench_function("gram_upper_u64_512x32", |b| {
        b.iter(|| gram_upper_u64(black_box(&data), cols))
    });
    group.bench_function("gram_upper_f64_512x32", |b| {
        b.iter(|| gram_upper_f64(black_box(&data), cols))
    });
    group.bench_function("gram_upper_f64_simd_512x32", |b| {
        b.iter(|| gram_upper_f64_simd(black_box(&data), cols))
    });
    group.bench_function("gram_upper_ozaki_ii_512x32", |b| {
        b.iter(|| gram_upper_ozaki_ii(black_box(&data), cols).unwrap())
    });

    let xs: Vec<f64> = (1..=1024).map(|i| (i as f64) * 0.0173).collect();
    group.bench_function("ln_certified_1024", |b| {
        b.iter(|| {
            let mut s = 0.0;
            for &x in black_box(&xs) {
                s += ln_certified(x);
            }
            s
        })
    });
    group.bench_function("std_ln_1024", |b| {
        b.iter(|| {
            let mut s = 0.0;
            for &x in black_box(&xs) {
                s += x.ln();
            }
            s
        })
    });
    group.bench_function("exp_certified_1024", |b| {
        b.iter(|| {
            let mut s = 0.0;
            for &x in black_box(&xs) {
                s += exp_certified(x * 0.05);
            }
            s
        })
    });
    group.bench_function("std_exp_1024", |b| {
        b.iter(|| {
            let mut s = 0.0;
            for &x in black_box(&xs) {
                s += (x * 0.05).exp();
            }
            s
        })
    });
    group.bench_function("expm1_certified_1024", |b| {
        b.iter(|| {
            let mut s = 0.0;
            for &x in black_box(&xs) {
                s += expm1_certified(x * 0.01);
            }
            s
        })
    });
    group.bench_function("atan_certified_1024", |b| {
        b.iter(|| {
            let mut s = 0.0;
            for &x in black_box(&xs) {
                s += atan_certified(x * 0.1);
            }
            s
        })
    });
    group.bench_function("std_atan_1024", |b| {
        b.iter(|| {
            let mut s = 0.0;
            for &x in black_box(&xs) {
                s += (x * 0.1).atan();
            }
            s
        })
    });
    group.bench_function("erfcx_certified_1024", |b| {
        b.iter(|| {
            let mut s = 0.0;
            for &x in black_box(&xs) {
                s += erfcx_certified(x * 0.2);
            }
            s
        })
    });
    group.bench_function("erfc_certified_1024", |b| {
        b.iter(|| {
            let mut s = 0.0;
            for &x in black_box(&xs) {
                s += erfc_certified(x * 0.2);
            }
            s
        })
    });
    group.bench_function("erf_certified_1024", |b| {
        b.iter(|| {
            let mut s = 0.0;
            for &x in black_box(&xs) {
                s += erf_certified(x * 0.04);
            }
            s
        })
    });
    group.bench_function("lambert_w0_certified_1024", |b| {
        b.iter(|| {
            let mut s = 0.0;
            for &x in black_box(&xs) {
                s += lambert_w0_certified(x * 0.1 - 0.35);
            }
            s
        })
    });
    group.bench_function("lambert_wm1_certified_1024", |b| {
        b.iter(|| {
            let mut s = 0.0;
            for &x in black_box(&xs) {
                s += lambert_wm1_certified(-0.001 - (x * 0.003).min(0.35));
            }
            s
        })
    });
    group.bench_function("phi1_certified_1024", |b| {
        b.iter(|| {
            let mut s = 0.0;
            for &x in black_box(&xs) {
                s += phi1_certified(x * 0.04 - 0.2);
            }
            s
        })
    });
    group.bench_function("phi2_certified_1024", |b| {
        b.iter(|| {
            let mut s = 0.0;
            for &x in black_box(&xs) {
                s += phi2_certified(x * 0.04 - 0.2);
            }
            s
        })
    });
    group.bench_function("sinpi_certified_1024", |b| {
        b.iter(|| {
            let mut s = 0.0;
            for &x in black_box(&xs) {
                s += sinpi_certified(x * 0.13);
            }
            s
        })
    });
    group.bench_function("cospi_certified_1024", |b| {
        b.iter(|| {
            let mut s = 0.0;
            for &x in black_box(&xs) {
                s += cospi_certified(x * 0.13);
            }
            s
        })
    });
    group.bench_function("log_sum_exp_certified_1024", |b| {
        b.iter(|| log_sum_exp_certified(black_box(&xs)))
    });
    let xs_erfcx: Vec<f64> = xs.iter().map(|&x| x * 0.2).collect();
    let xs_exp: Vec<f64> = xs.iter().map(|&x| x * 0.05).collect();
    let xs_phi: Vec<f64> = xs.iter().map(|&x| (x * 0.025).min(0.49) - 0.25).collect();
    let xs_trig: Vec<f64> = xs.iter().map(|&x| x * 0.13).collect();
    let mut out_batch = vec![0.0_f64; 1024];
    group.bench_function("erfcx_certified_slice_1024", |b| {
        b.iter(|| erfcx_certified_slice(black_box(&xs_erfcx), black_box(&mut out_batch)))
    });
    group.bench_function("exp_certified_slice_1024", |b| {
        b.iter(|| exp_certified_slice(black_box(&xs_exp), black_box(&mut out_batch)))
    });
    group.bench_function("phi1_certified_slice_1024", |b| {
        b.iter(|| phi1_certified_slice(black_box(&xs_phi), black_box(&mut out_batch)))
    });
    group.bench_function("phi2_certified_slice_1024", |b| {
        b.iter(|| phi2_certified_slice(black_box(&xs_phi), black_box(&mut out_batch)))
    });
    group.bench_function("sinpi_certified_slice_1024", |b| {
        b.iter(|| sinpi_certified_slice(black_box(&xs_trig), black_box(&mut out_batch)))
    });
    group.bench_function("cospi_certified_slice_1024", |b| {
        b.iter(|| cospi_certified_slice(black_box(&xs_trig), black_box(&mut out_batch)))
    });
    group.finish();
}

criterion_group!(
    benches,
    bench_sum_and_dot,
    bench_gemm_and_ozaki,
    bench_gram_and_elem
);
criterion_main!(benches);
