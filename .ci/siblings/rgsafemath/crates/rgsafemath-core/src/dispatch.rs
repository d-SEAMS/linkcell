// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Online linear contextual bandit for bit-exact GEMM arm selection.
//!
//! The reward is `ln(elapsed_ns)`. Each arm keeps a Gaussian posterior over
//! a 6-coefficient mean. A rank-1 Sherman-Morrison step updates that
//! posterior in `O(D^2)` with no heap traffic. Cold-start means are a
//! log-linear cost model fit to the Ryzen 9 9950X: i128 dense work at about
//! 1.10 ns/product, packed sparse work at about 2.2 ns/live product (the
//! `ln(1.8)` dominance guard needs a slightly wider gap than the 55% hard
//! gate, so the prior crosses near one half), and a CRT mean that is worse
//! on narrow tiles but better on wide VNNI tiles.

use crate::hwtopo::HardwareTopology;

const DIM: usize = 6;
const N_ARMS: usize = 4;
/// Observation noise on `ln(elapsed_ns)`.
const NOISE_VAR: f64 = 0.25;
/// Prior variance on each coefficient. Sized so one benchmark-scale feature
/// vector carries about as much information as `NOISE_VAR`.
const PRIOR_VAR: f64 = 5.2e-4;
/// Do not explore an arm whose posterior mean is this much worse.
const DOMINANCE_LN: f64 = 0.587_786_664_902_119; // ln(1.8)
const LN_BOUNDED: f64 = 0.095_310_179_804_324_93; // ln(1.10)
const LN_SPARSE: f64 = 0.795_310_179_804_325; // ln(1.10) + 0.70
const CRT_LEVEL_GAP: f64 = 4.0;
const CRT_BIT_COEF: f64 = -1.0;
const CRT_CHANNEL_COEF: f64 = 0.3;
const WS_COEF: f64 = 0.02;
const NO_VNNI_CRT_PENALTY: f64 = 1.2;
const LOW_BYTE_PENALTY: f64 = 0.15;

/// Bit-exact GEMM implementation the dispatcher can run.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExactGemmArm {
    BoundedLimb,
    SparsePanel,
    OutputLatticeCrt,
    OutputLatticeLowByte,
}

impl ExactGemmArm {
    /// All four bit-exact GEMM arms in [`DispatcherStats`] counter order.
    pub const ALL: [Self; N_ARMS] = [
        Self::BoundedLimb,
        Self::SparsePanel,
        Self::OutputLatticeCrt,
        Self::OutputLatticeLowByte,
    ];

    const fn index(self) -> usize {
        match self {
            Self::BoundedLimb => 0,
            Self::SparsePanel => 1,
            Self::OutputLatticeCrt => 2,
            Self::OutputLatticeLowByte => 3,
        }
    }

    #[cfg(feature = "std")]
    fn name(self) -> &'static str {
        match self {
            Self::BoundedLimb => "bounded_limb",
            Self::SparsePanel => "sparse_panel",
            Self::OutputLatticeCrt => "output_lattice_crt",
            Self::OutputLatticeLowByte => "output_lattice_low_byte",
        }
    }
}

/// How [`BayesianDispatcher::select`] turns posteriors into an arm.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DispatchPolicy {
    /// Argmin of the posterior mean. This is also the `no_std` policy.
    AnalyticalOnly,
    /// Argmin of `mean - beta * std`, with the dominance guard.
    BayesianLcb { beta: f64 },
    /// One deterministic Box-Muller / Cholesky draw per arm.
    Thompson { seed: u64 },
}

/// Observation counters for the four arms, in [`ExactGemmArm::ALL`] order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DispatcherStats {
    pub observations: [u64; N_ARMS],
    pub total_ns: [u64; N_ARMS],
    pub selects: [u64; N_ARMS],
    pub policy: DispatchPolicy,
}

#[derive(Clone, Copy, Debug)]
struct ArmPosterior {
    mu: [f64; DIM],
    sigma: [[f64; DIM]; DIM],
    obs_count: u64,
    total_ns: u64,
    selects: u64,
}

impl ArmPosterior {
    fn new(mu: [f64; DIM]) -> Self {
        let mut sigma = [[0.0; DIM]; DIM];
        for (i, row) in sigma.iter_mut().enumerate() {
            row[i] = PRIOR_VAR;
        }
        Self {
            mu,
            sigma,
            obs_count: 0,
            total_ns: 0,
            selects: 0,
        }
    }
}

/// Per-process linear bandit. The posterior lives on the stack.
#[derive(Clone, Debug)]
pub struct BayesianDispatcher {
    arms: [ArmPosterior; N_ARMS],
    policy: DispatchPolicy,
}

impl BayesianDispatcher {
    /// Cold start from the topology this build can see.
    #[must_use]
    pub fn new(policy: DispatchPolicy) -> Self {
        Self::from_topology(policy, &active_topology())
    }

    /// Cold start from an explicit topology (tests and `no_std`).
    #[must_use]
    pub fn from_topology(policy: DispatchPolicy, topo: &HardwareTopology) -> Self {
        let scale: f64 = if topo.has_avx512f {
            1.0
        } else if topo.has_avx2 || topo.has_fma {
            1.45
        } else if topo.has_neon {
            1.55
        } else {
            2.2
        };
        let ln_scale = ln_f64(scale);
        let bounded = [LN_BOUNDED + ln_scale, 1.0, 0.0, 0.0, 0.0, WS_COEF];
        let sparse = [LN_SPARSE + ln_scale, 0.0, 1.0, 0.0, 0.0, WS_COEF];
        let crt_level = LN_BOUNDED
            + CRT_LEVEL_GAP
            + ln_scale
            + if topo.has_avx512vnni {
                0.0
            } else {
                NO_VNNI_CRT_PENALTY
            };
        let crt = [crt_level, 1.0, 0.0, CRT_BIT_COEF, CRT_CHANNEL_COEF, WS_COEF];
        let mut low = crt;
        low[0] += LOW_BYTE_PENALTY;
        Self {
            arms: [
                ArmPosterior::new(bounded),
                ArmPosterior::new(sparse),
                ArmPosterior::new(crt),
                ArmPosterior::new(low),
            ],
            policy,
        }
    }

    pub fn set_policy(&mut self, policy: DispatchPolicy) {
        self.policy = policy;
    }

    pub fn reset(&mut self) {
        let policy = self.policy;
        *self = Self::new(policy);
    }

    #[must_use]
    pub fn stats(&self) -> DispatcherStats {
        let mut observations = [0; N_ARMS];
        let mut total_ns = [0; N_ARMS];
        let mut selects = [0; N_ARMS];
        for (i, arm) in self.arms.iter().enumerate() {
            observations[i] = arm.obs_count;
            total_ns[i] = arm.total_ns;
            selects[i] = arm.selects;
        }
        DispatcherStats {
            observations,
            total_ns,
            selects,
            policy: self.policy,
        }
    }

    /// Lowest-cost eligible arm for this context without mutating counters.
    pub(crate) fn select_read_only(
        &self,
        phi: [f64; DIM],
        crt_eligible: bool,
        low_byte_eligible: bool,
    ) -> ExactGemmArm {
        if phi.iter().any(|v| !v.is_finite()) {
            return ExactGemmArm::BoundedLimb;
        }
        let eligible = [true, true, crt_eligible, low_byte_eligible];
        let mut mean = [0.0; N_ARMS];
        let mut best_mean = f64::INFINITY;
        for i in 0..N_ARMS {
            if !eligible[i] {
                continue;
            }
            mean[i] = dot(phi, self.arms[i].mu);
            if mean[i] < best_mean {
                best_mean = mean[i];
            }
        }
        let guard = matches!(self.policy, DispatchPolicy::BayesianLcb { .. });
        let mut best_arm = ExactGemmArm::BoundedLimb;
        let mut best_score = f64::INFINITY;
        let mut any = false;
        for (i, arm) in ExactGemmArm::ALL.iter().copied().enumerate() {
            if !eligible[i] {
                continue;
            }
            if !mean[i].is_finite() {
                continue;
            }
            if guard && mean[i] > best_mean + DOMINANCE_LN {
                continue;
            }
            let score = self.score(i, phi, mean[i]);
            if !any || score < best_score {
                best_score = score;
                best_arm = arm;
                any = true;
            }
        }
        if !any {
            // The best mean is always inside the guard. This is a NaN fallback.
            for (i, arm) in ExactGemmArm::ALL.iter().copied().enumerate() {
                if eligible[i] && mean[i] <= best_mean {
                    best_arm = arm;
                    break;
                }
            }
        }
        best_arm
    }

    /// Lowest-cost eligible arm for this context.
    pub fn select(
        &mut self,
        phi: [f64; DIM],
        crt_eligible: bool,
        low_byte_eligible: bool,
    ) -> ExactGemmArm {
        let best_arm = self.select_read_only(phi, crt_eligible, low_byte_eligible);
        self.arms[best_arm.index()].selects = self.arms[best_arm.index()].selects.saturating_add(1);
        best_arm
    }

    /// Rank-1 posterior update for one observed arm.
    ///
    /// A zero duration or a non-finite feature or reward is ignored. `ArmPosterior`
    /// is `Copy`, so a step that leaves a non-finite entry or a negative diagonal
    /// is rolled back.
    pub fn observe(&mut self, arm: ExactGemmArm, phi: [f64; DIM], elapsed_ns: u128) {
        if elapsed_ns == 0 || phi.iter().any(|v| !v.is_finite()) {
            return;
        }
        let y = ln_f64(elapsed_ns as f64);
        if !y.is_finite() {
            return;
        }
        let slot = &mut self.arms[arm.index()];
        let saved = *slot;
        let mut sphi = [0.0; DIM];
        for (out, &row) in sphi.iter_mut().zip(&slot.sigma) {
            *out = dot(row, phi);
        }
        let quad = dot(phi, sphi);
        let denom = NOISE_VAR + quad;
        let resid = y - dot(phi, slot.mu);
        let step = resid / denom;
        for (mu_i, &sphi_i) in slot.mu.iter_mut().zip(&sphi) {
            *mu_i += sphi_i * step;
        }
        let scale = 1.0 / denom;
        for (row, &sphi_i) in slot.sigma.iter_mut().zip(&sphi) {
            for (cell, &sphi_j) in row.iter_mut().zip(&sphi) {
                *cell -= sphi_i * sphi_j * scale;
            }
        }
        slot.obs_count = slot.obs_count.saturating_add(1);
        let ns = u64::try_from(elapsed_ns).unwrap_or(u64::MAX);
        slot.total_ns = slot.total_ns.saturating_add(ns);
        // `d < 0.0` is false for NaN. Non-finite entries, including NaN
        // diagonals, are rejected by the scans above. `-0.0 < 0.0` is false.
        let nonfinite = slot.mu.iter().any(|v| !v.is_finite())
            || slot
                .sigma
                .iter()
                .any(|row| row.iter().any(|v| !v.is_finite()));
        let neg_diag = (0..DIM).any(|i| slot.sigma[i][i] < 0.0);
        if nonfinite || neg_diag {
            *slot = saved;
        }
    }

    fn score(&self, index: usize, phi: [f64; DIM], mean: f64) -> f64 {
        match self.policy {
            DispatchPolicy::AnalyticalOnly => mean,
            DispatchPolicy::BayesianLcb { beta } => {
                let var = self.variance(index, phi);
                // `!(var >= 0.0)` is true for NaN and for negatives, and false
                // for `-0.0` and for `+inf`.
                if !mean.is_finite() || var.is_nan() || var < 0.0 {
                    return f64::INFINITY;
                }
                let std = sqrt_f64(var);
                mean - beta.max(0.0) * std
            }
            DispatchPolicy::Thompson { seed } => {
                let theta = self.thompson_theta(index, seed);
                dot(phi, theta)
            }
        }
    }

    fn variance(&self, index: usize, phi: [f64; DIM]) -> f64 {
        let mut sphi = [0.0; DIM];
        for (out, &row) in sphi.iter_mut().zip(&self.arms[index].sigma) {
            *out = dot(row, phi);
        }
        dot(phi, sphi)
    }

    fn thompson_theta(&self, index: usize, seed: u64) -> [f64; DIM] {
        let z = standard_normals(seed, index as u64);
        let lower = cholesky(&self.arms[index].sigma);
        let mu = self.arms[index].mu;
        let mut theta = [0.0; DIM];
        for i in 0..DIM {
            let mut acc = mu[i];
            for (l_ij, &z_j) in lower[i][..=i].iter().zip(&z[..=i]) {
                acc += l_ij * z_j;
            }
            theta[i] = acc;
        }
        theta
    }

    #[cfg(test)]
    fn shift_intercept(&mut self, arm: ExactGemmArm, delta: f64) {
        self.arms[arm.index()].mu[0] += delta;
    }
}

/// Feature vector shared by every arm.
///
/// `[1, ln(1+dense), ln(1+active), ln(1+bit_width), ln(1+channels), ln(1+ws/l2)]`.
#[must_use]
pub fn context_features(
    m: usize,
    k: usize,
    n: usize,
    active_products: usize,
    bit_width: u32,
    channels: usize,
) -> [f64; DIM] {
    let dense = (m as f64) * (k as f64) * (n as f64);
    let active = active_products as f64;
    let bytes = 8.0 * ((m as f64) * (k as f64) + (k as f64) * (n as f64) + (m as f64) * (n as f64));
    let l2 = cached_l2_bytes_f64();
    [
        1.0,
        ln_f64(1.0 + dense),
        ln_f64(1.0 + active),
        ln_f64(1.0 + f64::from(bit_width)),
        ln_f64(1.0 + channels as f64),
        ln_f64(1.0 + bytes / l2),
    ]
}

#[inline]
fn cached_l2_bytes_f64() -> f64 {
    #[cfg(feature = "std")]
    {
        static L2_BYTES: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
        *L2_BYTES.get_or_init(|| HardwareTopology::detect().l2_bytes_nonzero() as f64)
    }
    #[cfg(not(feature = "std"))]
    {
        HardwareTopology::compile_time_default().l2_bytes_nonzero() as f64
    }
}

fn active_topology() -> HardwareTopology {
    #[cfg(feature = "std")]
    {
        *HardwareTopology::detect()
    }
    #[cfg(not(feature = "std"))]
    {
        HardwareTopology::compile_time_default()
    }
}

fn dot(a: [f64; DIM], b: [f64; DIM]) -> f64 {
    let mut acc = 0.0;
    for i in 0..DIM {
        acc += a[i] * b[i];
    }
    acc
}

fn cholesky(sigma: &[[f64; DIM]; DIM]) -> [[f64; DIM]; DIM] {
    let mut a = [[0.0; DIM]; DIM];
    for (i, row) in a.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = 0.5 * (sigma[i][j] + sigma[j][i]);
        }
    }
    let mut lower = [[0.0; DIM]; DIM];
    for i in 0..DIM {
        for j in 0..=i {
            let mut sum = a[i][j];
            for (&lik, &ljk) in lower[i][..j].iter().zip(&lower[j][..j]) {
                sum -= lik * ljk;
            }
            if i == j {
                if sum > 0.0 {
                    lower[i][j] = sqrt_f64(sum);
                }
            } else if lower[j][j] > 0.0 {
                lower[i][j] = sum / lower[j][j];
            }
        }
    }
    lower
}

fn standard_normals(seed: u64, arm: u64) -> [f64; DIM] {
    let mut state = seed ^ arm.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A_C3C3_3C3C;
    if state == 0 {
        state = 0x1234_5678_9ABC_DEF0;
    }
    let mut out = [0.0; DIM];
    let mut i = 0;
    while i < DIM {
        let u1 = uniform_open(&mut state);
        let u2 = uniform_open(&mut state);
        let radius = sqrt_f64(-2.0 * ln_f64(u1));
        let (s, c) = crate::special::sincospi_certified(2.0 * u2);
        out[i] = radius * c;
        if i + 1 < DIM {
            out[i + 1] = radius * s;
        }
        i += 2;
    }
    out
}

#[inline(always)]
fn ln_f64(x: f64) -> f64 {
    crate::elem::ln_certified(x)
}

#[inline(always)]
fn sqrt_f64(x: f64) -> f64 {
    crate::siam::sqrt_f64(x)
}

fn uniform_open(state: &mut u64) -> f64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    if x == 0 {
        x = 0x9E37_79B9_7F4A_7C15;
    }
    *state = x;
    let mant = (x >> 11) | 1;
    (mant as f64) / ((1u64 << 53) as f64)
}

#[cfg(feature = "std")]
fn global_lock() -> &'static std::sync::RwLock<BayesianDispatcher> {
    static CELL: std::sync::OnceLock<std::sync::RwLock<BayesianDispatcher>> =
        std::sync::OnceLock::new();
    CELL.get_or_init(|| {
        std::sync::RwLock::new(BayesianDispatcher::new(DispatchPolicy::BayesianLcb {
            beta: 0.25,
        }))
    })
}

#[cfg(feature = "std")]
static GLOBAL_SELECTS: [std::sync::atomic::AtomicU64; N_ARMS] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

#[cfg(feature = "std")]
fn write_global<T>(body: impl FnOnce(&mut BayesianDispatcher) -> T) -> T {
    let lock = global_lock();
    let mut guard = lock.write().unwrap_or_else(|err| err.into_inner());
    body(&mut guard)
}

/// Global LCB selection. The default policy is `BayesianLcb { beta: 0.25 }`.
#[cfg(feature = "std")]
pub fn global_dispatcher_select(
    phi: [f64; DIM],
    crt_eligible: bool,
    low_byte_eligible: bool,
) -> ExactGemmArm {
    let lock = global_lock();
    let guard = lock.read().unwrap_or_else(|err| err.into_inner());
    let arm = guard.select_read_only(phi, crt_eligible, low_byte_eligible);
    GLOBAL_SELECTS[arm.index()].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    arm
}

/// Record one timed execution on the global dispatcher.
#[cfg(feature = "std")]
pub fn global_dispatcher_observe(arm: ExactGemmArm, phi: [f64; DIM], elapsed_ns: u128) {
    write_global(|dispatcher| dispatcher.observe(arm, phi, elapsed_ns));
}

/// Snapshot of the global dispatcher.
#[cfg(feature = "std")]
pub fn global_dispatcher_stats() -> DispatcherStats {
    let lock = global_lock();
    let guard = lock.read().unwrap_or_else(|err| err.into_inner());
    let mut stats = guard.stats();
    for (dst, atomic) in stats.selects.iter_mut().zip(&GLOBAL_SELECTS) {
        *dst = dst.saturating_add(atomic.load(std::sync::atomic::Ordering::Relaxed));
    }
    stats
}

/// Restore the cold-start prior and keep the current policy.
#[cfg(feature = "std")]
pub fn global_dispatcher_reset() {
    write_global(|dispatcher| {
        dispatcher.reset();
        for atomic in &GLOBAL_SELECTS {
            atomic.store(0, std::sync::atomic::Ordering::Relaxed);
        }
    });
}

/// Replace the global policy without clearing the posterior.
#[cfg(feature = "std")]
pub fn global_dispatcher_set_policy(policy: DispatchPolicy) {
    write_global(|dispatcher| dispatcher.set_policy(policy));
}

#[cfg(feature = "std")]
pub fn arm_name(arm: ExactGemmArm) -> &'static str {
    arm.name()
}

#[cfg(test)]
mod tests {
    use super::{BayesianDispatcher, DispatchPolicy, ExactGemmArm, context_features};

    fn host_vnni() -> bool {
        #[cfg(feature = "std")]
        {
            crate::hwtopo::HardwareTopology::detect().has_avx512vnni
        }
        #[cfg(not(feature = "std"))]
        {
            crate::hwtopo::HardwareTopology::compile_time_default().has_avx512vnni
        }
    }

    fn cold() -> BayesianDispatcher {
        BayesianDispatcher::new(DispatchPolicy::BayesianLcb { beta: 0.25 })
    }

    #[test]
    fn cold_start_picks_the_calibrated_arm() {
        let mut lcb = cold();
        let mut analytical = BayesianDispatcher::new(DispatchPolicy::AnalyticalOnly);
        let dense = 96usize * 768 * 96;
        let cases = [
            (
                context_features(96, 768, 96, dense, 24, 4),
                ExactGemmArm::BoundedLimb,
            ),
            (
                context_features(96, 768, 96, dense / 4, 24, 4),
                ExactGemmArm::SparsePanel,
            ),
            (
                context_features(96, 96, 96, 20_000, 20, 3),
                ExactGemmArm::SparsePanel,
            ),
        ];
        for (phi, want) in cases {
            assert_eq!(lcb.select(phi, true, true), want);
            assert_eq!(analytical.select(phi, true, true), want);
        }
        let wide = context_features(64, 512, 64, 64 * 512 * 64, 300, 40);
        let want = if host_vnni() {
            ExactGemmArm::OutputLatticeCrt
        } else {
            ExactGemmArm::BoundedLimb
        };
        assert_eq!(lcb.select(wide, true, true), want);
    }

    #[test]
    fn corrupted_prior_recovers_within_twelve_observations() {
        let mut dispatcher = cold();
        let dense = 96usize * 768 * 96;
        let phi = context_features(96, 768, 96, dense / 4, 24, 4);
        let fast = ExactGemmArm::SparsePanel;
        let slow = ExactGemmArm::BoundedLimb;
        assert_eq!(dispatcher.select(phi, true, true), fast);
        // The slow arm is told it is e^3 faster than the calibrated prior.
        dispatcher.shift_intercept(slow, -3.0);
        assert_eq!(dispatcher.select(phi, true, true), slow);
        let mut saw_fast = false;
        for _ in 0..12 {
            let arm = dispatcher.select(phi, true, true);
            let ns = if arm == fast { 3_800_000 } else { 19_600_000 };
            dispatcher.observe(arm, phi, ns);
            if arm == fast {
                saw_fast = true;
                break;
            }
        }
        assert!(
            saw_fast,
            "faster arm was not selected within 12 observations"
        );
        assert_eq!(dispatcher.select(phi, true, true), fast);
    }

    #[test]
    fn thompson_draw_is_deterministic() {
        let mut dispatcher = BayesianDispatcher::new(DispatchPolicy::Thompson { seed: 0x5A17 });
        let phi = context_features(32, 64, 32, 32 * 64 * 32, 40, 6);
        let first = dispatcher.select(phi, true, false);
        let second = dispatcher.select(phi, true, false);
        assert_eq!(first, second);
    }
}
