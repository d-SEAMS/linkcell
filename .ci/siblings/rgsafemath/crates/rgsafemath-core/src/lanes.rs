// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! One kernel body for a single binary64 and for SIMD vectors of them.
//!
//! A kernel written over [`Lanes`] compiles to the scalar function and to its AVX2 and
//! AVX-512F slices. Every lane goes through the same IEEE-754 operations in the same
//! order, so a slice returns the bits of the scalar function.
//!
//! Vector code here and in the kernels consists of `#[inline(always)]` functions. A closure,
//! or a library function such as `array::map`, does not have the target features of its
//! caller. It would stay a call, and each of its intrinsics another one.

use core::ops::{Add, Div, Mul, Neg, Range, Sub};

use crate::eft::{fma_f64, two_prod_fma};

/// One binary64 or a vector of them. Arithmetic acts on each lane.
///
/// Methods with a `bits` argument read integer fields from the lowest mantissa bits of
/// `bits`. A sum such as `x + 1.5 * 2^52` leaves the rounded `x` there.
pub(crate) trait Lanes:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    /// The same value in every lane.
    fn splat(v: f64) -> Self;
    /// [`Lanes::splat`] of a bit pattern.
    #[inline(always)]
    fn splat_bits(bits: u64) -> Self {
        Self::splat(f64::from_bits(bits))
    }
    /// `self * b + c`, rounded once.
    fn fma(self, b: Self, c: Self) -> Self;
    /// `self * b` as an exact sum of the rounded product and its error.
    #[inline(always)]
    fn two_prod(self, b: Self) -> (Self, Self) {
        let p = self * b;
        (p, self.fma(b, -p))
    }
    fn abs(self) -> Self;
    /// `+0.0` in the lanes with `key < limit`, `self` in the others.
    fn zero_where_below(self, key: Self, limit: f64) -> Self;

    // Range tests leave their answer in the sign bit of each lane. They are integer
    // operations, which do not compete with the multiplications of the kernel for the
    // floating-point units, and one branch then settles any number of lanes.

    /// `self.to_bits() - bits` modulo `2^64`. For a lane without a sign, the sign bit of the
    /// result tells whether the lane is below `f64::from_bits(bits)`.
    fn sub_bits(self, bits: u64) -> Self;
    /// Sets the sign bit in the lanes with `|lane| <= limit`. A NaN clears it.
    #[inline(always)]
    fn abs_within(self, limit: f64) -> Self {
        self.abs().sub_bits(limit.to_bits() + 1)
    }
    /// `self & b`, bit by bit.
    fn and(self, b: Self) -> Self;
    /// `self & !b`, bit by bit.
    fn and_not(self, b: Self) -> Self;
    /// Whether the sign bit is set in every lane.
    fn all_negative(self) -> bool;

    /// `odd` in the lanes with bit 0 of `bits` set, `even` in the others.
    fn blend(bits: Self, even: Self, odd: Self) -> Self;
    /// [`Lanes::blend`] of two constants, given as bit patterns.
    #[inline(always)]
    fn pick(bits: Self, pair: &'static [u64; 2]) -> Self {
        Self::blend(bits, Self::splat_bits(pair[0]), Self::splat_bits(pair[1]))
    }
    /// Flips the sign of the lanes with bit number `bit` of `bits` set. Bit 63 is the
    /// sign of `bits`.
    fn negate_by_bit(self, bits: Self, bit: u32) -> Self;
    /// The `table` entry, high and low part, whose index is in bits 0 to 4 of `bits`.
    fn lookup32(bits: Self, table: &'static Table32) -> (Self, Self);
    /// `self * 2^m` with `m` in bits 5 and up of `bits`. Requires a normal result.
    fn scale_by_bits5(self, bits: Self) -> Self;
}

/// Thirty-two double-double values, once as pairs and once as two rows.
#[repr(C, align(64))]
pub(crate) struct Table32 {
    pub(crate) pairs: [[f64; 2]; 32],
    rows: [[f64; 32]; 2],
}

impl Table32 {
    pub(crate) const fn new(bits: &[(u64, u64); 32]) -> Self {
        let (mut pairs, mut rows) = ([[0.0; 2]; 32], [[0.0; 32]; 2]);
        let mut j = 0;
        while j < 32 {
            pairs[j] = [f64::from_bits(bits[j].0), f64::from_bits(bits[j].1)];
            [rows[0][j], rows[1][j]] = pairs[j];
            j += 1;
        }
        Self { pairs, rows }
    }
}

/// `a + b` as an exact sum of the rounded sum and its error (Knuth).
#[inline(always)]
pub(crate) fn two_sum<L: Lanes>(a: L, b: L) -> (L, L) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

/// [`two_sum`] for `|a| >= |b|` or `a == 0` (Dekker).
#[inline(always)]
pub(crate) fn fast_two_sum<L: Lanes>(a: L, b: L) -> (L, L) {
    let s = a + b;
    (s, b - (s - a))
}

impl Lanes for f64 {
    #[inline(always)]
    fn splat(v: f64) -> Self {
        v
    }
    #[inline(always)]
    fn fma(self, b: Self, c: Self) -> Self {
        fma_f64(self, b, c)
    }
    #[inline(always)]
    fn two_prod(self, b: Self) -> (Self, Self) {
        two_prod_fma(self, b)
    }
    #[inline(always)]
    fn abs(self) -> Self {
        f64::from_bits(self.to_bits() & (u64::MAX >> 1))
    }
    #[inline(always)]
    fn zero_where_below(self, key: Self, limit: f64) -> Self {
        if key < limit { 0.0 } else { self }
    }
    #[inline(always)]
    fn sub_bits(self, bits: u64) -> Self {
        f64::from_bits(self.to_bits().wrapping_sub(bits))
    }
    #[inline(always)]
    fn and(self, b: Self) -> Self {
        f64::from_bits(self.to_bits() & b.to_bits())
    }
    #[inline(always)]
    fn and_not(self, b: Self) -> Self {
        f64::from_bits(self.to_bits() & !b.to_bits())
    }
    #[inline(always)]
    fn all_negative(self) -> bool {
        self.is_sign_negative()
    }
    #[inline(always)]
    fn blend(bits: Self, even: Self, odd: Self) -> Self {
        let mask = Self::pick(bits, &[0, u64::MAX]).to_bits();
        f64::from_bits((even.to_bits() & !mask) | (odd.to_bits() & mask))
    }
    #[inline(always)]
    fn pick(bits: Self, pair: &'static [u64; 2]) -> Self {
        // An indexed load. The bit is unpredictable, so a branch on it would cost more.
        f64::from_bits(pair[(bits.to_bits() & 1) as usize])
    }
    #[inline(always)]
    fn negate_by_bit(self, bits: Self, bit: u32) -> Self {
        f64::from_bits(self.to_bits() ^ ((bits.to_bits() << (63 - bit)) & (1 << 63)))
    }
    #[inline(always)]
    fn lookup32(bits: Self, table: &'static Table32) -> (Self, Self) {
        let [hi, lo] = table.pairs[(bits.to_bits() & 31) as usize];
        (hi, lo)
    }
    #[inline(always)]
    fn scale_by_bits5(self, bits: Self) -> Self {
        f64::from_bits(self.to_bits().wrapping_add((bits.to_bits() >> 5) << 52))
    }
}

/// A function of one variable with a branch-free form on part of its domain.
pub(crate) trait Kernel<const OUT: usize> {
    /// Whether [`Kernel::eval`] is valid for every lane of `x`.
    fn covers<L: Lanes>(x: L) -> bool;
    /// The branch-free form.
    fn eval<L: Lanes>(x: L) -> [L; OUT];
    /// The function itself, with the bits of [`Kernel::eval`] wherever that is valid.
    fn scalar(x: f64) -> [f64; OUT];
}

/// Checks that `F` covers the arguments that are `inside` and no others, and that a slice
/// has the bits of the scalar function with each of them in any lane. The arguments are the
/// `limits`, zero and the ends of the number line, with their neighbours and negatives.
#[cfg(test)]
pub(crate) fn check_limits<F: Kernel<OUT>, const OUT: usize>(
    limits: &[f64],
    inside: impl Fn(f64) -> bool,
) {
    let ends = [0.0, f64::MAX, f64::INFINITY, f64::NAN];
    for v in ends.iter().chain(limits) {
        for v in [v.next_down(), *v, v.next_up()] {
            for x in [v, -v] {
                assert_eq!(F::covers(x), inside(x), "{x:e}");
                for lane in 0..40 {
                    let mut xs = [0.25; 40];
                    xs[lane] = x;
                    let mut out = [[0.0; 40]; OUT];
                    map_slice::<F, OUT>(&xs, out.each_mut().map(|row| row.as_mut_slice()));
                    for (i, &x) in xs.iter().enumerate() {
                        for (row, want) in out.iter().zip(F::scalar(x)) {
                            assert_eq!(row[i].to_bits(), want.to_bits(), "{x:e} in lane {i}");
                        }
                    }
                }
            }
        }
    }
}

/// Writes output `o` of the kernel `F` at `xs[i]` to `outs[o][i]`.
///
/// # Panics
/// If the slices differ in length.
#[inline]
pub(crate) fn map_slice<F: Kernel<OUT>, const OUT: usize>(xs: &[f64], mut outs: [&mut [f64]; OUT]) {
    assert!(
        outs.iter().all(|out| out.len() == xs.len()),
        "slice lengths differ"
    );
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if xs.len() >= 8 && std::is_x86_feature_detected!("avx512f") {
            // Safety: the CPU has AVX-512F, and the slices have one length.
            return unsafe { x86::map_slice_avx512::<F, OUT>(xs, &mut outs) };
        }
        if xs.len() >= 4
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
        {
            // Safety: the CPU has AVX2 and FMA, and the slices have one length.
            return unsafe { x86::map_slice_avx2::<F, OUT>(xs, &mut outs) };
        }
    }
    map_scalar::<F, OUT>(xs, &mut outs, 0..xs.len());
}

/// [`Kernel::scalar`] for the elements of `range`.
fn map_scalar<F: Kernel<OUT>, const OUT: usize>(
    xs: &[f64],
    outs: &mut [&mut [f64]; OUT],
    range: Range<usize>,
) {
    for i in range {
        for (out, y) in outs.iter_mut().zip(F::scalar(xs[i])) {
            out[i] = y;
        }
    }
}

/// Runs the kernel `F` on every SIMD instruction set of this CPU, for slices of many
/// lengths, and compares the bits with [`Kernel::scalar`].
#[cfg(all(test, feature = "std", target_arch = "x86_64"))]
pub(crate) fn assert_isas_match_scalar<F: Kernel<OUT>, const OUT: usize>(xs: &[f64]) {
    type MapSlice<const N: usize> = unsafe fn(&[f64], &mut [&mut [f64]; N]);
    let mut isas: alloc::vec::Vec<(&str, MapSlice<OUT>)> = alloc::vec::Vec::new();
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        isas.push(("avx2", x86::map_slice_avx2::<F, OUT>));
    }
    if std::is_x86_feature_detected!("avx512f") {
        isas.push(("avx512f", x86::map_slice_avx512::<F, OUT>));
    }

    const UNTOUCHED: f64 = 12_345.0;
    for (isa, map) in isas {
        for n in (0..=17).chain(xs.len() - 9..=xs.len()) {
            let mut buffers = [(); OUT].map(|()| alloc::vec![UNTOUCHED; n + 8]);
            // Safety: the CPU has the instruction set, and the slices have one length.
            unsafe { map(&xs[..n], &mut buffers.each_mut().map(|b| &mut b[..n])) };
            for (i, &x) in xs[..n].iter().enumerate() {
                for (o, want) in F::scalar(x).into_iter().enumerate() {
                    let got = buffers[o][i];
                    assert!(
                        got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
                        "{isa}, length {n}, output {o} at x = {x:e}: {got:e} instead of {want:e}"
                    );
                }
            }
            assert!(
                buffers.iter().all(|b| b[n..] == [UNTOUCHED; 8]),
                "{isa}, length {n}"
            );
        }
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
pub(crate) mod x86 {
    use super::{Add, Div, Kernel, Lanes, Mul, Neg, Sub, Table32, map_scalar};
    use core::arch::x86_64::*;

    // Safety of the intrinsics in this module: `Zmm` and `Ymm` are private, and only the
    // two `#[target_feature]` functions at the end create them.

    /// Eight lanes. Needs AVX-512F.
    #[derive(Clone, Copy)]
    struct Zmm(__m512d);

    /// Four lanes. Needs AVX2 and FMA.
    #[derive(Clone, Copy)]
    struct Ymm(__m256d);

    /// Two vectors side by side. The operations of one vector mostly wait for each other,
    /// and those of the other one fill the gaps.
    #[derive(Clone, Copy)]
    struct Pair<V>(V, V);

    macro_rules! operators {
        ($V:ident, $($op:ident $f:ident $intrinsic:ident),*) => {
            $(impl $op for $V {
                type Output = Self;
                #[inline(always)]
                fn $f(self, b: Self) -> Self {
                    unsafe { Self($intrinsic(self.0, b.0)) }
                }
            })*
            impl Neg for $V {
                type Output = Self;
                #[inline(always)]
                fn neg(self) -> Self {
                    Self::splat(-0.0) - self
                }
            }
        };
    }
    operators!(Zmm, Add add _mm512_add_pd, Sub sub _mm512_sub_pd,
        Mul mul _mm512_mul_pd, Div div _mm512_div_pd);
    operators!(Ymm, Add add _mm256_add_pd, Sub sub _mm256_sub_pd,
        Mul mul _mm256_mul_pd, Div div _mm256_div_pd);

    impl Lanes for Zmm {
        #[inline(always)]
        fn splat(v: f64) -> Self {
            unsafe { Self(_mm512_set1_pd(v)) }
        }
        #[inline(always)]
        fn fma(self, b: Self, c: Self) -> Self {
            unsafe { Self(_mm512_fmadd_pd(self.0, b.0, c.0)) }
        }
        #[inline(always)]
        fn abs(self) -> Self {
            unsafe { Self(_mm512_abs_pd(self.0)) }
        }
        #[inline(always)]
        fn zero_where_below(self, key: Self, limit: f64) -> Self {
            unsafe {
                let keep = _mm512_cmp_pd_mask::<_CMP_NLT_UQ>(key.0, _mm512_set1_pd(limit));
                Self(_mm512_maskz_mov_pd(keep, self.0))
            }
        }
        #[inline(always)]
        fn sub_bits(self, bits: u64) -> Self {
            unsafe {
                let (a, b) = (_mm512_castpd_si512(self.0), _mm512_set1_epi64(bits as i64));
                Self(_mm512_castsi512_pd(_mm512_sub_epi64(a, b)))
            }
        }
        #[inline(always)]
        fn and(self, b: Self) -> Self {
            unsafe {
                let (a, b) = (_mm512_castpd_si512(self.0), _mm512_castpd_si512(b.0));
                Self(_mm512_castsi512_pd(_mm512_and_si512(a, b)))
            }
        }
        #[inline(always)]
        fn and_not(self, b: Self) -> Self {
            unsafe {
                let (a, b) = (_mm512_castpd_si512(self.0), _mm512_castpd_si512(b.0));
                Self(_mm512_castsi512_pd(_mm512_andnot_si512(b, a)))
            }
        }
        #[inline(always)]
        fn all_negative(self) -> bool {
            unsafe {
                let sign = _mm512_set1_epi64(i64::MIN);
                _mm512_test_epi64_mask(_mm512_castpd_si512(self.0), sign) == 0xff
            }
        }
        #[inline(always)]
        fn blend(bits: Self, even: Self, odd: Self) -> Self {
            unsafe {
                let set = _mm512_test_epi64_mask(_mm512_castpd_si512(bits.0), _mm512_set1_epi64(1));
                Self(_mm512_mask_blend_pd(set, even.0, odd.0))
            }
        }
        #[inline(always)]
        fn negate_by_bit(self, bits: Self, bit: u32) -> Self {
            unsafe {
                let count = _mm_cvtsi32_si128(63 - bit as i32);
                let sign = _mm512_sll_epi64(_mm512_castpd_si512(bits.0), count);
                // a ^ (b & c)
                Self(_mm512_castsi512_pd(_mm512_ternarylogic_epi64::<0x78>(
                    _mm512_castpd_si512(self.0),
                    sign,
                    _mm512_set1_epi64(i64::MIN),
                )))
            }
        }
        #[inline(always)]
        fn lookup32(bits: Self, table: &'static Table32) -> (Self, Self) {
            unsafe {
                let j = _mm512_castpd_si512(bits.0);
                (
                    Self(permute32(&table.rows[0], j)),
                    Self(permute32(&table.rows[1], j)),
                )
            }
        }
        #[inline(always)]
        fn scale_by_bits5(self, bits: Self) -> Self {
            unsafe {
                let m = _mm512_srli_epi64::<5>(_mm512_castpd_si512(bits.0));
                Self(_mm512_castsi512_pd(_mm512_add_epi64(
                    _mm512_castpd_si512(self.0),
                    _mm512_slli_epi64::<52>(m),
                )))
            }
        }
    }

    /// `row[j]` for the index in bits 0 to 4 of each lane.
    #[inline(always)]
    unsafe fn permute32(row: &[f64; 32], j: __m512i) -> __m512d {
        unsafe {
            // A permute reads bits 0 to 3 of the index, and bit 4 selects the half.
            let p = row.as_ptr();
            let lower = _mm512_permutex2var_pd(_mm512_loadu_pd(p), j, _mm512_loadu_pd(p.add(8)));
            let p = p.add(16);
            let upper = _mm512_permutex2var_pd(_mm512_loadu_pd(p), j, _mm512_loadu_pd(p.add(8)));
            _mm512_mask_blend_pd(
                _mm512_test_epi64_mask(j, _mm512_set1_epi64(16)),
                lower,
                upper,
            )
        }
    }

    impl Lanes for Ymm {
        #[inline(always)]
        fn splat(v: f64) -> Self {
            unsafe { Self(_mm256_set1_pd(v)) }
        }
        #[inline(always)]
        fn fma(self, b: Self, c: Self) -> Self {
            unsafe { Self(_mm256_fmadd_pd(self.0, b.0, c.0)) }
        }
        #[inline(always)]
        fn abs(self) -> Self {
            unsafe { Self(_mm256_andnot_pd(_mm256_set1_pd(-0.0), self.0)) }
        }
        #[inline(always)]
        fn zero_where_below(self, key: Self, limit: f64) -> Self {
            unsafe {
                let below = _mm256_cmp_pd::<_CMP_LT_OQ>(key.0, _mm256_set1_pd(limit));
                Self(_mm256_andnot_pd(below, self.0))
            }
        }
        #[inline(always)]
        fn sub_bits(self, bits: u64) -> Self {
            unsafe {
                let (a, b) = (_mm256_castpd_si256(self.0), _mm256_set1_epi64x(bits as i64));
                Self(_mm256_castsi256_pd(_mm256_sub_epi64(a, b)))
            }
        }
        #[inline(always)]
        fn and(self, b: Self) -> Self {
            unsafe { Self(_mm256_and_pd(self.0, b.0)) }
        }
        #[inline(always)]
        fn and_not(self, b: Self) -> Self {
            unsafe { Self(_mm256_andnot_pd(b.0, self.0)) }
        }
        #[inline(always)]
        fn all_negative(self) -> bool {
            unsafe { _mm256_movemask_pd(self.0) == 0xf }
        }
        #[inline(always)]
        fn blend(bits: Self, even: Self, odd: Self) -> Self {
            unsafe {
                // The blend reads the sign bit of its mask.
                let mask = _mm256_slli_epi64::<63>(_mm256_castpd_si256(bits.0));
                Self(_mm256_blendv_pd(even.0, odd.0, _mm256_castsi256_pd(mask)))
            }
        }
        #[inline(always)]
        fn pick(bits: Self, pair: &'static [u64; 2]) -> Self {
            unsafe {
                // The permute reads bit 1 of its control.
                let j = _mm256_castpd_si256(bits.0);
                let (even, odd) = (f64::from_bits(pair[0]), f64::from_bits(pair[1]));
                Self(_mm256_permutevar_pd(
                    _mm256_setr_pd(even, odd, even, odd),
                    _mm256_add_epi64(j, j),
                ))
            }
        }
        #[inline(always)]
        fn negate_by_bit(self, bits: Self, bit: u32) -> Self {
            unsafe {
                let count = _mm_cvtsi32_si128(63 - bit as i32);
                let sign = _mm256_sll_epi64(_mm256_castpd_si256(bits.0), count);
                let sign = _mm256_and_pd(_mm256_castsi256_pd(sign), _mm256_set1_pd(-0.0));
                Self(_mm256_xor_pd(self.0, sign))
            }
        }
        #[inline(always)]
        fn lookup32(bits: Self, table: &'static Table32) -> (Self, Self) {
            unsafe {
                // Four loads of a pair take less time than two gathers.
                let j: [u64; 4] = core::mem::transmute(bits.0);
                let ac = _mm256_set_m128d(load_pair(table, j[2]), load_pair(table, j[0]));
                let bd = _mm256_set_m128d(load_pair(table, j[3]), load_pair(table, j[1]));
                (
                    Self(_mm256_unpacklo_pd(ac, bd)),
                    Self(_mm256_unpackhi_pd(ac, bd)),
                )
            }
        }
        #[inline(always)]
        fn scale_by_bits5(self, bits: Self) -> Self {
            unsafe {
                let m = _mm256_srli_epi64::<5>(_mm256_castpd_si256(bits.0));
                Self(_mm256_castsi256_pd(_mm256_add_epi64(
                    _mm256_castpd_si256(self.0),
                    _mm256_slli_epi64::<52>(m),
                )))
            }
        }
    }

    /// The table entry for the index in bits 0 to 4 of `j`.
    #[inline(always)]
    unsafe fn load_pair(table: &Table32, j: u64) -> __m128d {
        unsafe { _mm_loadu_pd(table.pairs[(j & 31) as usize].as_ptr()) }
    }

    macro_rules! pair_operators {
        ($($op:ident $f:ident),*) => {
            $(impl<V: Lanes> $op for Pair<V> {
                type Output = Self;
                #[inline(always)]
                fn $f(self, b: Self) -> Self {
                    Self(self.0.$f(b.0), self.1.$f(b.1))
                }
            })*
        };
    }
    pair_operators!(Add add, Sub sub, Mul mul, Div div);

    impl<V: Lanes> Neg for Pair<V> {
        type Output = Self;
        #[inline(always)]
        fn neg(self) -> Self {
            Self(-self.0, -self.1)
        }
    }

    impl<V: Lanes> Lanes for Pair<V> {
        #[inline(always)]
        fn splat(v: f64) -> Self {
            Self(V::splat(v), V::splat(v))
        }
        #[inline(always)]
        fn fma(self, b: Self, c: Self) -> Self {
            Self(self.0.fma(b.0, c.0), self.1.fma(b.1, c.1))
        }
        #[inline(always)]
        fn abs(self) -> Self {
            Self(self.0.abs(), self.1.abs())
        }
        #[inline(always)]
        fn zero_where_below(self, key: Self, limit: f64) -> Self {
            Self(
                self.0.zero_where_below(key.0, limit),
                self.1.zero_where_below(key.1, limit),
            )
        }
        #[inline(always)]
        fn sub_bits(self, bits: u64) -> Self {
            Self(self.0.sub_bits(bits), self.1.sub_bits(bits))
        }
        #[inline(always)]
        fn and(self, b: Self) -> Self {
            Self(self.0.and(b.0), self.1.and(b.1))
        }
        #[inline(always)]
        fn and_not(self, b: Self) -> Self {
            Self(self.0.and_not(b.0), self.1.and_not(b.1))
        }
        #[inline(always)]
        fn all_negative(self) -> bool {
            self.0.and(self.1).all_negative()
        }
        #[inline(always)]
        fn blend(bits: Self, even: Self, odd: Self) -> Self {
            Self(
                V::blend(bits.0, even.0, odd.0),
                V::blend(bits.1, even.1, odd.1),
            )
        }
        #[inline(always)]
        fn pick(bits: Self, pair: &'static [u64; 2]) -> Self {
            Self(V::pick(bits.0, pair), V::pick(bits.1, pair))
        }
        #[inline(always)]
        fn negate_by_bit(self, bits: Self, bit: u32) -> Self {
            Self(
                self.0.negate_by_bit(bits.0, bit),
                self.1.negate_by_bit(bits.1, bit),
            )
        }
        #[inline(always)]
        fn lookup32(bits: Self, table: &'static Table32) -> (Self, Self) {
            let (a_hi, a_lo) = V::lookup32(bits.0, table);
            let (b_hi, b_lo) = V::lookup32(bits.1, table);
            (Self(a_hi, b_hi), Self(a_lo, b_lo))
        }
        #[inline(always)]
        fn scale_by_bits5(self, bits: Self) -> Self {
            Self(self.0.scale_by_bits5(bits.0), self.1.scale_by_bits5(bits.1))
        }
    }

    trait Vector: Lanes {
        const WIDTH: usize;
        /// Reads `n` numbers, `1 <= n <= WIDTH`. The other lanes repeat the first one.
        unsafe fn load(p: *const f64, n: usize) -> Self;
        /// Writes the first `n` lanes.
        unsafe fn store(self, p: *mut f64, n: usize);
    }

    impl Vector for Zmm {
        const WIDTH: usize = 8;
        #[inline(always)]
        unsafe fn load(p: *const f64, n: usize) -> Self {
            unsafe { Self(_mm512_mask_loadu_pd(_mm512_set1_pd(*p), 0xff >> (8 - n), p)) }
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut f64, n: usize) {
            unsafe { _mm512_mask_storeu_pd(p, 0xff >> (8 - n), self.0) }
        }
    }

    impl Vector for Ymm {
        const WIDTH: usize = 4;
        #[inline(always)]
        unsafe fn load(p: *const f64, n: usize) -> Self {
            unsafe {
                if n == 4 {
                    return Self(_mm256_loadu_pd(p));
                }
                let mask = first_lanes(n);
                Self(_mm256_blendv_pd(
                    _mm256_set1_pd(*p),
                    _mm256_maskload_pd(p, mask),
                    _mm256_castsi256_pd(mask),
                ))
            }
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut f64, n: usize) {
            unsafe {
                if n == 4 {
                    _mm256_storeu_pd(p, self.0);
                } else {
                    _mm256_maskstore_pd(p, first_lanes(n), self.0);
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn first_lanes(n: usize) -> __m256i {
        unsafe { _mm256_cmpgt_epi64(_mm256_set1_epi64x(n as i64), _mm256_setr_epi64x(0, 1, 2, 3)) }
    }

    /// Reads and writes whole pairs only, `n == WIDTH`.
    impl<V: Vector> Vector for Pair<V> {
        const WIDTH: usize = 2 * V::WIDTH;
        #[inline(always)]
        unsafe fn load(p: *const f64, _: usize) -> Self {
            unsafe { Self(V::load(p, V::WIDTH), V::load(p.add(V::WIDTH), V::WIDTH)) }
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut f64, _: usize) {
            unsafe {
                self.0.store(p, V::WIDTH);
                self.1.store(p.add(V::WIDTH), V::WIDTH);
            }
        }
    }

    /// Four vectors at a time, then one at a time, the last of them partly filled.
    ///
    /// # Safety
    /// The CPU must have the instructions of `V`, and the slices one length.
    #[inline(always)]
    unsafe fn map_vectors<V: Vector, F: Kernel<OUT>, const OUT: usize>(
        xs: &[f64],
        outs: &mut [&mut [f64]; OUT],
    ) {
        let block = 4 * V::WIDTH;
        let mut i = 0;
        while i < xs.len() {
            let rest = xs.len() - i;
            unsafe {
                if rest >= block && map_vector::<Pair<Pair<V>>, F, OUT>(xs, outs, i, block) {
                    i += block;
                    continue;
                }
                let n = if rest < V::WIDTH { rest } else { V::WIDTH };
                if !map_vector::<V, F, OUT>(xs, outs, i, n) {
                    map_scalar::<F, OUT>(xs, outs, i..i + n);
                }
                i += n;
            }
        }
    }

    /// Elements `i..i + n` in one vector. Returns `false` if the kernel does not cover them.
    ///
    /// # Safety
    /// As for [`map_vectors`], with `i + n` elements in each slice and `n <= V::WIDTH`.
    #[inline(always)]
    unsafe fn map_vector<V: Vector, F: Kernel<OUT>, const OUT: usize>(
        xs: &[f64],
        outs: &mut [&mut [f64]; OUT],
        i: usize,
        n: usize,
    ) -> bool {
        unsafe {
            let x = V::load(xs.as_ptr().add(i), n);
            let covered = F::covers(x);
            if covered {
                let y = F::eval(x);
                let mut o = 0;
                while o < OUT {
                    y[o].store(outs[o].as_mut_ptr().add(i), n);
                    o += 1;
                }
            }
            covered
        }
    }

    /// # Safety
    /// The CPU must have AVX-512F, and the slices one length.
    #[target_feature(enable = "avx512f")]
    pub(crate) unsafe fn map_slice_avx512<F: Kernel<OUT>, const OUT: usize>(
        xs: &[f64],
        outs: &mut [&mut [f64]; OUT],
    ) {
        unsafe { map_vectors::<Zmm, F, OUT>(xs, outs) }
    }

    /// # Safety
    /// The CPU must have AVX2 and FMA, and the slices one length.
    #[target_feature(enable = "avx2", enable = "fma")]
    pub(crate) unsafe fn map_slice_avx2<F: Kernel<OUT>, const OUT: usize>(
        xs: &[f64],
        outs: &mut [&mut [f64]; OUT],
    ) {
        unsafe { map_vectors::<Ymm, F, OUT>(xs, outs) }
    }
}
