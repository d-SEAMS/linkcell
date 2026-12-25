//! The distance test of a row walk, several slots at a time.
//!
//! A walk of [`RowGrid`](crate::RowGrid) tests every slot of the runs of
//! its bin. In a cell shorter than the cutoff most of them miss, so the
//! test is what the walk costs. [`Sift::fill`] tests the runs in vectors
//! and keeps the slots that pass, in slot order. The caller then forms the
//! entry of each one.
//!
//! Each lane forms `q - p` and `dx * dx + dy * dy + dz * dz` with the
//! operations of the scalar path in its order and no fused multiply-add,
//! so every path keeps the same slots. No kernel hands a distance on: the
//! caller computes the one it reports with [`Probe::entry`].
//!
//! In such a cell the runs are images of a few bins, and an atom reaches
//! about a third of those its bin reaches. A [`Plan`] holds the box of the
//! slots of each run, and [`Plan::near`] leaves out the runs whose box is
//! beyond the cutoff.

use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};

#[cfg(target_arch = "x86_64")]
use super::gather::{lanes4, PICK4};
pub(crate) use super::gather::{Cols, Kind, Step};
use super::rows::partner_run;
use crate::simd::Path;
use crate::spare::Spare;
use crate::Error;

/// Slots kept before the caller reads them.
pub(crate) const HOLD: usize = 256;

/// Entries past the last slot that a wide store may write.
const SLACK: usize = 8;

/// The slots of part of a row that pass the test, and where the row goes
/// on.
pub(crate) struct Sift {
    /// Only the first `len` entries are written.
    slots: Kept,
    len: usize,
    /// Which step the slots came from, and the length after each. Only the
    /// first `parts` entries are written, one for each step that kept a
    /// slot.
    ends: [MaybeUninit<(u32, u32)>; HOLD + SLACK],
    parts: usize,
    /// How many steps are read, and the slots already read of the next.
    at: (usize, usize),
}

/// What the row of one atom is tested against.
#[derive(Clone, Copy)]
pub(crate) struct Target<'a> {
    pub(crate) cols: Cols,
    /// Slot offsets of the bins `cols` holds.
    pub(crate) offsets: &'a [usize],
    pub(crate) steps: &'a [Step],
    /// The numbers of the steps to read, ascending, or `None` for all.
    pub(crate) near: Option<&'a [u32]>,
    /// The atom's bin, position, and number.
    pub(crate) bin: usize,
    pub(crate) p: [f64; 3],
    pub(crate) i: u32,
    pub(crate) cut2: f64,
    /// Keep `j >= i` alone.
    pub(crate) half: bool,
}

/// The atom of a row as one run is read: its position, less the run's
/// shift for a source run, and the shift a target run's slots take.
#[derive(Clone, Copy)]
pub(crate) struct Probe {
    p: [f64; 3],
    shift: Option<[f64; 3]>,
}

impl Probe {
    #[inline(always)]
    pub(crate) fn new(p: [f64; 3], step: &Step) -> Self {
        let s = step.shift;
        match step.kind {
            Kind::Plain => Probe { p, shift: None },
            Kind::Source => Probe {
                p: [p[0] - s[0], p[1] - s[1], p[2] - s[2]],
                shift: None,
            },
            Kind::Target => Probe { p, shift: Some(s) },
        }
    }

    /// An atom at `p` read against slots at `q + by`, which is `q - -by`
    /// to the last bit.
    #[inline(always)]
    pub(crate) fn onto(p: [f64; 3], by: [f64; 3]) -> Self {
        Probe {
            p,
            shift: Some([-by[0], -by[1], -by[2]]),
        }
    }

    /// `q - p` and its squared length, for the slot at `q`.
    #[inline(always)]
    pub(crate) fn entry(&self, mut q: [f64; 3]) -> ([f64; 3], f64) {
        if let Some(s) = self.shift {
            q = [q[0] - s[0], q[1] - s[1], q[2] - s[2]];
        }
        let d = [q[0] - self.p[0], q[1] - self.p[1], q[2] - self.p[2]];
        (d, d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
    }
}

impl Sift {
    pub(crate) fn new() -> Self {
        Sift {
            slots: [MaybeUninit::uninit(); HOLD + SLACK],
            len: 0,
            ends: [MaybeUninit::uninit(); HOLD + SLACK],
            parts: 0,
            at: (0, 0),
        }
    }

    /// The slots kept, by the number of the step they came from.
    #[inline]
    pub(crate) fn parts(&self) -> impl Iterator<Item = (usize, &[u32])> {
        let mut from = 0;
        self.ends[..self.parts].iter().map(move |end| {
            // Safety: `sift` wrote the first `parts` entries, whose lengths
            // ascend to `len`, and the first `len` slots.
            let (step, to) = unsafe { end.assume_init() };
            let slots = unsafe {
                std::slice::from_raw_parts(
                    self.slots.as_ptr().add(from) as *const u32,
                    to as usize - from,
                )
            };
            from = to as usize;
            (step as usize, slots)
        })
    }

    /// Replace the slots kept with the next ones of the row of `to`, in
    /// slot order, and return whether the row may hold more. The atom's own
    /// slot passes like any other. `path` is one this CPU runs.
    pub(crate) fn fill(&mut self, to: &Target<'_>, path: Path) -> Result<bool, Error> {
        // Safety: `path` is usable here, so its features are on.
        match (path, to.half) {
            #[cfg(all(target_arch = "x86_64", linkcell_avx512))]
            (Path::Avx512, false) => unsafe { self.sift_avx512::<false>(to) }?,
            #[cfg(all(target_arch = "x86_64", linkcell_avx512))]
            (Path::Avx512, true) => unsafe { self.sift_avx512::<true>(to) }?,
            #[cfg(target_arch = "x86_64")]
            (Path::Avx2, false) => unsafe { self.sift_avx2::<false>(to) }?,
            #[cfg(target_arch = "x86_64")]
            (Path::Avx2, true) => unsafe { self.sift_avx2::<true>(to) }?,
            #[cfg(target_arch = "aarch64")]
            (Path::Neon, false) => self.sift::<false, 2>(to)?,
            #[cfg(target_arch = "aarch64")]
            (Path::Neon, true) => self.sift::<true, 2>(to)?,
            (_, false) => self.sift::<false, 1>(to)?,
            (_, true) => self.sift::<true, 1>(to)?,
        }
        Ok(self.at.0 < to.near.map_or(to.steps.len(), |near| near.len()))
    }

    /// [`Sift::sift`] on the AVX-512 path.
    ///
    /// # Safety
    /// The CPU has AVX-512F, AVX-512VL, and POPCNT.
    #[cfg(all(target_arch = "x86_64", linkcell_avx512))]
    #[target_feature(enable = "avx512f,avx512vl,popcnt")]
    unsafe fn sift_avx512<const HALF: bool>(&mut self, to: &Target<'_>) -> Result<(), Error> {
        self.sift::<HALF, 8>(to)
    }

    /// [`Sift::sift`] on the AVX2 path.
    ///
    /// # Safety
    /// The CPU has AVX2.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn sift_avx2<const HALF: bool>(&mut self, to: &Target<'_>) -> Result<(), Error> {
        self.sift::<HALF, 4>(to)
    }

    /// Test the slots from `self.at` on, `W` at a time, until every step is
    /// read or no whole vector fits any more.
    #[inline(always)]
    fn sift<const HALF: bool, const W: usize>(&mut self, to: &Target<'_>) -> Result<(), Error> {
        let (mut len, mut parts) = (0, 0);
        let (mut at, mut read) = self.at;
        let steps = to.near.map_or(to.steps.len(), |near| near.len());
        while at < steps {
            let number = to.near.map_or(at, |near| near[at] as usize);
            let step = &to.steps[number];
            let (_, lo, hi) = partner_run(to.offsets, to.bin, step.rel, step.bins)?;
            let probe = Probe::new(to.p, step);
            // Safety: `lo..hi` are slots of the grid, and this is `W`'s path.
            let (next, kept) = unsafe {
                match step.kind {
                    Kind::Target => self.run::<HALF, true, W>(to, &probe, lo + read, hi, len),
                    _ => self.run::<HALF, false, W>(to, &probe, lo + read, hi, len),
                }
            };
            // Each entry before this one stands for a slot kept, so it fits.
            // Whether this run kept any is a coin toss: no branch asks.
            self.ends[parts].write((number as u32, kept as u32));
            parts += usize::from(kept > len);
            len = kept;
            if next < hi {
                read = next - lo;
                break;
            }
            (at, read) = (at + 1, 0);
        }
        (self.len, self.parts, self.at) = (len, parts, (at, read));
        Ok(())
    }

    /// [`keep_run`] into the slots of this part.
    ///
    /// # Safety
    /// As [`keep_run`].
    #[inline(always)]
    unsafe fn run<const HALF: bool, const SHIFTED: bool, const W: usize>(
        &mut self,
        to: &Target<'_>,
        probe: &Probe,
        lo: usize,
        hi: usize,
        len: usize,
    ) -> (usize, usize) {
        unsafe { keep_run::<HALF, SHIFTED, W>(to, probe, lo, hi, &mut self.slots, len) }
    }
}

/// Room for the slots of one part of a row.
pub(crate) type Kept = [MaybeUninit<u32>; HOLD + SLACK];

/// Keep the slots of `lo..hi` that pass in `kept`, after the first `len`
/// there. Returns the slot to go on from, which is `hi`, or less when no
/// whole vector fits any more, and how many are kept then.
///
/// # Safety
/// `lo..hi` are slots of `to.cols`, on a CPU with the features of `W`.
#[inline(always)]
pub(crate) unsafe fn keep_run<const HALF: bool, const SHIFTED: bool, const W: usize>(
    to: &Target<'_>,
    probe: &Probe,
    lo: usize,
    hi: usize,
    kept: &mut Kept,
    mut len: usize,
) -> (usize, usize) {
    let slots = kept.as_mut_ptr() as *mut u32;
    let mut t = lo;
    unsafe {
        match W {
            #[cfg(all(target_arch = "x86_64", linkcell_avx512))]
            8 => {
                let eight = Eight::<HALF, SHIFTED>::new(to, probe);
                while t < hi && len < HOLD {
                    len += eight.keep(t, hi, slots.add(len));
                    t += 8;
                }
            }
            #[cfg(target_arch = "x86_64")]
            4 => {
                let four = Four::<HALF, SHIFTED>::new(to, probe);
                while t < hi && len < HOLD {
                    len += four.keep(t, hi, slots.add(len));
                    t += 4;
                }
            }
            #[cfg(target_arch = "aarch64")]
            2 => {
                while t + 2 <= hi && len < HOLD {
                    len += keep2::<HALF, SHIFTED>(to, probe, t, slots.add(len));
                    t += 2;
                }
                if t < hi && len < HOLD {
                    len += keep1::<HALF>(to, probe, t, slots.add(len));
                    t += 1;
                }
            }
            _ => {
                while t < hi && len < HOLD {
                    len += keep1::<HALF>(to, probe, t, slots.add(len));
                    t += 1;
                }
            }
        }
    }
    (t.min(hi), len)
}

/// Boxes tested together.
const LANES: usize = 8;

/// The runs of one bin, and the box of the slots of each.
#[derive(Default)]
pub(crate) struct Plan {
    pub(crate) steps: Vec<Step>,
    /// Low corners, then high corners, each run's in the frame where its
    /// row's atom is at its own position. Wide enough for the rounding of
    /// the test the slots get. A lane past the last run is out of reach.
    pub(crate) boxes: Vec<[[f64; LANES]; 6]>,
}

impl Plan {
    /// Set the boxes of `self.steps`, the runs of bin `c`, from those of
    /// the bins, whose coordinates are at most `max_abs`.
    pub(crate) fn bound(&mut self, c: usize, bins: &[[f64; 6]], max_abs: f64) -> Result<(), Error> {
        self.boxes.clear();
        super::try_hold(&mut self.boxes, self.steps.len().div_ceil(LANES))?;
        for steps in self.steps.chunks(LANES) {
            let mut block = EMPTY_BOX.map(|corner| [corner; LANES]);
            for (k, step) in steps.iter().enumerate() {
                let first = c.wrapping_add_signed(step.rel);
                let run = first
                    .checked_add(step.bins)
                    .and_then(|end| bins.get(first..end))
                    .ok_or(Error::Overflow)?;
                let mut corners = EMPTY_BOX;
                for bin in run {
                    corners = join(corners, *bin);
                }
                for a in 0..3 {
                    let shift = match step.kind {
                        Kind::Plain => 0.0,
                        Kind::Source => step.shift[a],
                        Kind::Target => -step.shift[a],
                    };
                    // Each of the two subtractions of the slot's test, and
                    // the sum here, rounds a value of at most this size.
                    let pad = 4.0 * f64::EPSILON * (2.0 * max_abs + shift.abs());
                    block[a][k] = corners[a] + shift - pad;
                    block[3 + a][k] = corners[3 + a] + shift + pad;
                }
            }
            self.boxes.push(block);
        }
        Ok(())
    }

    /// Set `near` to the numbers of the steps whose box is not beyond the
    /// cutoff from `p`, ascending.
    pub(crate) fn near(
        &self,
        p: [f64; 3],
        cut2: f64,
        path: Path,
        near: &mut Vec<u32>,
    ) -> Result<(), Error> {
        near.clear();
        super::try_hold(near, self.boxes.len() * LANES)?;
        // Safety: `path` is usable here, so its features are on.
        match path {
            #[cfg(all(target_arch = "x86_64", linkcell_avx512))]
            Path::Avx512 => unsafe { self.near_sift_avx512(p, cut2, near) },
            #[cfg(target_arch = "x86_64")]
            Path::Avx2 => unsafe { self.near_sift_avx2(p, cut2, near) },
            _ => self.near_by_box(p, cut2, near),
        }
        Ok(())
    }

    /// # Safety
    /// The CPU has AVX-512F and AVX-512VL.
    #[cfg(all(target_arch = "x86_64", linkcell_avx512))]
    #[target_feature(enable = "avx512f,avx512vl")]
    unsafe fn near_sift_avx512(&self, p: [f64; 3], cut2: f64, near: &mut Vec<u32>) {
        self.near_by_box(p, cut2, near)
    }

    /// # Safety
    /// The CPU has AVX2.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn near_sift_avx2(&self, p: [f64; 3], cut2: f64, near: &mut Vec<u32>) {
        self.near_by_box(p, cut2, near)
    }

    /// [`Plan::near`], in blocks that compile to vectors.
    #[inline(always)]
    fn near_by_box(&self, p: [f64; 3], cut2: f64, near: &mut Vec<u32>) {
        // The sum of squares rounds by less.
        let limit = cut2 * (1.0 + 16.0 * f64::EPSILON);
        let mut number = 0;
        for block in &self.boxes {
            let mut gap2 = [0.0f64; LANES];
            for a in 0..3 {
                for k in 0..LANES {
                    let (below, above) = (block[a][k] - p[a], p[a] - block[3 + a][k]);
                    let gap = if below > above { below } else { above };
                    let gap = if gap > 0.0 { gap } else { 0.0 };
                    gap2[k] += gap * gap;
                }
            }
            for gap2 in gap2 {
                if gap2 < limit {
                    near.push(number);
                }
                number += 1;
            }
        }
    }
}

/// Runs a grid keeps between visits, all bins together. Past them a visit
/// builds the runs of a bin for itself.
pub(super) const KEPT_STEPS: usize = 1 << 16;

/// The runs of each bin a visit has read, for a grid with no tabulated
/// runs. A walk in point order comes back to a bin for every point it
/// holds.
pub(crate) struct Plans {
    of_bin: Vec<OnceLock<Plan>>,
    /// Runs in `of_bin`, all bins together.
    pub(super) kept: AtomicUsize,
    /// Buffers for plans to come.
    spare: Mutex<Vec<Plan>>,
}

/// Buffers of the plans of the last grid dropped.
static PLAN_POOL: Spare<Vec<Plan>> = Spare::new();

impl Plans {
    pub(crate) fn new(bins: usize) -> Result<Self, Error> {
        let mut of_bin = Vec::new();
        super::try_hold(&mut of_bin, bins)?;
        of_bin.resize_with(bins, OnceLock::new);
        Ok(Plans {
            of_bin,
            kept: AtomicUsize::new(0),
            spare: Mutex::new(PLAN_POOL.take()),
        })
    }

    /// The runs kept for bin `c`.
    #[inline]
    pub(crate) fn get(&self, c: usize) -> Result<Option<&Plan>, Error> {
        Ok(self.of_bin.get(c).ok_or(Error::Overflow)?.get())
    }

    /// Buffers for one plan.
    pub(crate) fn buffers(&self) -> Plan {
        let mut spare = self.spare.lock().unwrap_or_else(PoisonError::into_inner);
        spare.pop().unwrap_or_default()
    }

    /// Keep `plan` for bin `c`, or give it back when enough is kept.
    pub(crate) fn keep(&self, c: usize, plan: Plan) -> Result<&Plan, Plan> {
        let len = plan.steps.len();
        if self.kept.fetch_add(len, Ordering::Relaxed) + len > KEPT_STEPS {
            self.kept.fetch_sub(len, Ordering::Relaxed);
            return Err(plan);
        }
        // Another thread may have kept the same runs first.
        Ok(self.of_bin[c].get_or_init(|| plan))
    }
}

impl Drop for Plans {
    fn drop(&mut self) {
        let mut plans =
            std::mem::take(self.spare.get_mut().unwrap_or_else(PoisonError::into_inner));
        plans.extend(self.of_bin.drain(..).filter_map(OnceLock::into_inner));
        let mut held = 0;
        plans.retain(|plan| {
            held += plan.steps.capacity();
            held <= KEPT_STEPS
        });
        PLAN_POOL.give(plans);
    }
}

/// The box around two.
#[inline(always)]
pub(crate) fn join(a: [f64; 6], b: [f64; 6]) -> [f64; 6] {
    let low = |x: f64, y: f64| if y < x { y } else { x };
    let high = |x: f64, y: f64| if y > x { y } else { x };
    [
        low(a[0], b[0]),
        low(a[1], b[1]),
        low(a[2], b[2]),
        high(a[3], b[3]),
        high(a[4], b[4]),
        high(a[5], b[5]),
    ]
}

/// The box of no slot.
pub(crate) const EMPTY_BOX: [f64; 6] = {
    const LOW: f64 = f64::INFINITY;
    const HIGH: f64 = f64::NEG_INFINITY;
    [LOW, LOW, LOW, HIGH, HIGH, HIGH]
};

/// Write slot `t` to `out` and return 1 when it passes, or 0: the test
/// every kernel makes in each lane.
///
/// # Safety
/// `t` is a slot of `to.cols`, and `out` is writable.
#[inline(always)]
unsafe fn keep1<const HALF: bool>(
    to: &Target<'_>,
    probe: &Probe,
    t: usize,
    out: *mut u32,
) -> usize {
    unsafe {
        let c = to.cols;
        let (_, dist2) = probe.entry([*c.x.add(t), *c.y.add(t), *c.z.add(t)]);
        *out = t as u32;
        usize::from((dist2 < to.cut2) & (!HALF | (*c.id.add(t) >= to.i)))
    }
}

/// [`keep1`] on eight slots.
#[cfg(all(target_arch = "x86_64", linkcell_avx512))]
#[derive(Clone, Copy)]
struct Eight<const HALF: bool, const SHIFTED: bool> {
    c: Cols,
    p: [std::arch::x86_64::__m512d; 3],
    s: [std::arch::x86_64::__m512d; 3],
    cut2: std::arch::x86_64::__m512d,
    i: std::arch::x86_64::__m256i,
}

// `linkcell_avx512` builds this only from rustc 1.89, which stabilised
// these intrinsics.
#[cfg(all(target_arch = "x86_64", linkcell_avx512))]
#[clippy::msrv = "1.89"]
impl<const HALF: bool, const SHIFTED: bool> Eight<HALF, SHIFTED> {
    /// # Safety
    /// The CPU has AVX-512F and AVX-512VL.
    #[inline(always)]
    unsafe fn new(to: &Target<'_>, probe: &Probe) -> Self {
        use std::arch::x86_64::{_mm256_set1_epi32, _mm512_set1_pd};
        let s = probe.shift.unwrap_or([0.0; 3]);
        unsafe {
            Eight {
                c: to.cols,
                p: [0, 1, 2].map(|a| _mm512_set1_pd(probe.p[a])),
                s: [0, 1, 2].map(|a| _mm512_set1_pd(s[a])),
                cut2: _mm512_set1_pd(to.cut2),
                i: _mm256_set1_epi32(to.i as i32),
            }
        }
    }

    /// Write the slots of `t..hi`, at most eight, that pass to `out`, and
    /// return how many.
    ///
    /// # Safety
    /// As [`Eight::new`]. `t..hi` are slots, and `out` takes eight entries.
    #[inline(always)]
    unsafe fn keep(&self, t: usize, hi: usize, out: *mut u32) -> usize {
        use super::gather::lanes;
        use std::arch::x86_64::{
            __m256i, _mm256_add_epi32, _mm256_mask_cmpge_epu32_mask, _mm256_maskz_compress_epi32,
            _mm256_maskz_loadu_epi32, _mm256_set1_epi32, _mm256_setr_epi32, _mm256_storeu_si256,
            _mm512_add_pd, _mm512_mask_cmp_pd_mask, _mm512_maskz_loadu_pd, _mm512_mul_pd,
            _mm512_sub_pd, _CMP_LT_OQ,
        };
        unsafe {
            let m = lanes(hi - t);
            let axis = |q: *const f64, a: usize| {
                let mut q = _mm512_maskz_loadu_pd(m, q.add(t));
                if SHIFTED {
                    q = _mm512_sub_pd(q, self.s[a]);
                }
                let d = _mm512_sub_pd(q, self.p[a]);
                _mm512_mul_pd(d, d)
            };
            let dist2 = _mm512_add_pd(
                _mm512_add_pd(axis(self.c.x, 0), axis(self.c.y, 1)),
                axis(self.c.z, 2),
            );
            let mut keep = _mm512_mask_cmp_pd_mask::<_CMP_LT_OQ>(m, dist2, self.cut2);
            if HALF {
                let id = _mm256_maskz_loadu_epi32(m, self.c.id.add(t) as *const i32);
                keep = _mm256_mask_cmpge_epu32_mask(keep, id, self.i);
            }
            let slots = _mm256_add_epi32(
                _mm256_set1_epi32(t as i32),
                _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
            );
            _mm256_storeu_si256(
                out as *mut __m256i,
                _mm256_maskz_compress_epi32(keep, slots),
            );
            keep.count_ones() as usize
        }
    }
}

/// Bits set in a mask of four: the AVX2 path does not ask for POPCNT.
#[cfg(target_arch = "x86_64")]
const KEPT4: [u8; 16] = [0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4];

/// [`keep1`] on four slots.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct Four<const HALF: bool, const SHIFTED: bool> {
    c: Cols,
    p: [std::arch::x86_64::__m256d; 3],
    s: [std::arch::x86_64::__m256d; 3],
    cut2: std::arch::x86_64::__m256d,
    i: std::arch::x86_64::__m128i,
}

#[cfg(target_arch = "x86_64")]
impl<const HALF: bool, const SHIFTED: bool> Four<HALF, SHIFTED> {
    /// # Safety
    /// The CPU has AVX2.
    #[inline(always)]
    unsafe fn new(to: &Target<'_>, probe: &Probe) -> Self {
        use std::arch::x86_64::{_mm256_set1_pd, _mm_set1_epi32};
        let s = probe.shift.unwrap_or([0.0; 3]);
        unsafe {
            Four {
                c: to.cols,
                p: [0, 1, 2].map(|a| _mm256_set1_pd(probe.p[a])),
                s: [0, 1, 2].map(|a| _mm256_set1_pd(s[a])),
                cut2: _mm256_set1_pd(to.cut2),
                i: _mm_set1_epi32(to.i as i32),
            }
        }
    }

    /// Write the slots of `t..hi`, at most four, that pass to `out`, and
    /// return how many.
    ///
    /// # Safety
    /// As [`Four::new`]. `t..hi` are slots, and `out` takes four entries.
    #[inline(always)]
    unsafe fn keep(&self, t: usize, hi: usize, out: *mut u32) -> usize {
        use std::arch::x86_64::{
            __m128i, _mm256_add_pd, _mm256_and_pd, _mm256_castsi256_pd, _mm256_cmp_pd,
            _mm256_maskload_pd, _mm256_movemask_pd, _mm256_mul_pd, _mm256_sub_pd, _mm_add_epi32,
            _mm_castsi128_ps, _mm_cmpeq_epi32, _mm_loadu_si128, _mm_maskload_epi32, _mm_max_epu32,
            _mm_movemask_ps, _mm_set1_epi32, _mm_setr_epi32, _mm_shuffle_epi8, _mm_storeu_si128,
            _CMP_LT_OQ,
        };
        unsafe {
            let (m, m32) = lanes4(hi - t);
            let axis = |q: *const f64, a: usize| {
                let mut q = _mm256_maskload_pd(q.add(t), m);
                if SHIFTED {
                    q = _mm256_sub_pd(q, self.s[a]);
                }
                let d = _mm256_sub_pd(q, self.p[a]);
                _mm256_mul_pd(d, d)
            };
            let dist2 = _mm256_add_pd(
                _mm256_add_pd(axis(self.c.x, 0), axis(self.c.y, 1)),
                axis(self.c.z, 2),
            );
            let near = _mm256_and_pd(
                _mm256_cmp_pd::<_CMP_LT_OQ>(dist2, self.cut2),
                _mm256_castsi256_pd(m),
            );
            let mut keep = _mm256_movemask_pd(near);
            if HALF {
                // `max(id, i) == id` is the unsigned `id >= i`.
                let id = _mm_maskload_epi32(self.c.id.add(t) as *const i32, m32);
                let from_i = _mm_cmpeq_epi32(_mm_max_epu32(id, self.i), id);
                keep &= _mm_movemask_ps(_mm_castsi128_ps(from_i));
            }
            let keep = keep as usize;
            let slots = _mm_add_epi32(_mm_set1_epi32(t as i32), _mm_setr_epi32(0, 1, 2, 3));
            let front = _mm_loadu_si128(PICK4[keep].as_ptr() as *const __m128i);
            _mm_storeu_si128(out as *mut __m128i, _mm_shuffle_epi8(slots, front));
            KEPT4[keep] as usize
        }
    }
}

/// [`keep1`] on slots `t` and `t + 1`: how many it wrote to `out`.
///
/// # Safety
/// Both are slots of `to.cols`, and `out` takes two entries.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn keep2<const HALF: bool, const SHIFTED: bool>(
    to: &Target<'_>,
    probe: &Probe,
    t: usize,
    out: *mut u32,
) -> usize {
    use std::arch::aarch64::{
        vaddq_f64, vcltq_f64, vdupq_n_f64, vgetq_lane_u64, vld1q_f64, vmulq_f64, vsubq_f64,
    };
    unsafe {
        let c = to.cols;
        let s = probe.shift.unwrap_or([0.0; 3]);
        let axis = |q: *const f64, a: usize| {
            let mut q = vld1q_f64(q.add(t));
            if SHIFTED {
                q = vsubq_f64(q, vdupq_n_f64(s[a]));
            }
            let d = vsubq_f64(q, vdupq_n_f64(probe.p[a]));
            vmulq_f64(d, d)
        };
        let dist2 = vaddq_f64(vaddq_f64(axis(c.x, 0), axis(c.y, 1)), axis(c.z, 2));
        let near = vcltq_f64(dist2, vdupq_n_f64(to.cut2));
        let from_i = |t: usize| !HALF | (*c.id.add(t) >= to.i);
        let first = usize::from((vgetq_lane_u64::<0>(near) != 0) & from_i(t));
        *out = t as u32;
        *out.add(first) = t as u32 + 1;
        first + usize::from((vgetq_lane_u64::<1>(near) != 0) & from_i(t + 1))
    }
}
