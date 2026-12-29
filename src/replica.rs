//! One neighbour structure for every bead of a ring polymer.
//!
//! The candidates are built on the bead centroid at
//! `cutoff + 2 R + skin`, where `R` is the largest consistent-lift
//! distance from the centroid to a bead (assuming each ring's spread
//! along any periodic axis stays below half the box width so the
//! minimum-image centroid is uniquely defined). Any pair inside `cutoff`
//! on a bead that still lies within `R` of the centroid is in that list.
//! [`ReplicaList::update_bead`] filters one bead.
//! [`ReplicaList::filter_all`] loads each candidate once and filters every
//! bead in that pass when no bead crosses a periodic boundary relative to
//! the centroid, and unwraps any boundary-straddling bead onto the
//! centroid otherwise. A bead whose minimum-image displacement from the
//! positions at the last candidate build exceeds `skin / 2`, or a cell
//! deformation that can move a pair by more than the remaining skin,
//! rebuilds the shared candidates from the stored bead coordinates.

use minimage::ring_centroid;

use crate::cell::Cell;
use crate::pairs::PairColumns;
use crate::replica_exact_predicate;
use crate::skin::{
    filter_with_wraps, gather_candidates, lattice_shift_wide, lattice_wraps, same_lattice,
    skin_spent, step_wrap, WrapFrame,
};
use crate::skin_simd::Soa;
use crate::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReachMode {
    Global,
    Localized,
    #[cfg(test)]
    ForceOwner,
}

/// Shared candidate list and one filtered frame per bead.
pub struct ReplicaList {
    cell: Cell,
    ref_cell: Cell,
    frames_cell: Cell,
    cutoff: f64,
    skin: f64,
    half: bool,
    sorted: bool,
    ref_sorted: bool,
    reach_mode: ReachMode,
    beads: usize,
    atoms: usize,
    soa: Soa,
    d2: Vec<f64>,
    /// Bead-major positions at the last candidate build.
    reference: Vec<[f64; 3]>,
    /// Centroid positions at the last candidate build.
    centroid: Vec<[f64; 3]>,
    /// Bead-major positions from the last build or update.
    last: Vec<[f64; 3]>,
    frames: Vec<PairColumns>,
    /// Largest Euclidean minimum-image distance from the centroid at the last build.
    spread: f64,
    /// Largest consistent-lift candidate envelope from the last build.
    envelope: f64,
    /// Whether the last build used the per-bead skin union fallback.
    used_union: bool,
    builds: u64,
    reuses: u64,
    last_reused: bool,
    /// `last`, the cell, and the sort mode have been classified for `filter_all`.
    /// Cleared when any of those inputs change.
    filter_known: bool,
    /// A stored bead crosses a periodic boundary relative to the centroid.
    /// Meaningful only while `filter_known` is set.
    filter_wrapped: bool,
}

impl ReplicaList {
    /// Build the shared list and filter every bead.
    ///
    /// `xyz` is bead-major, `beads * atoms` points, `atoms = xyz.len() / beads`.
    /// `cutoff` and `skin` use the cell's length unit. `cutoff` must be
    /// finite and strictly positive. `skin` must be finite and at least
    /// zero. Otherwise the result is [`Error::BadCutoff`]. `beads == 0`,
    /// an empty `xyz`, or a length that is not a multiple of `beads`
    /// returns [`Error::Empty`].
    ///
    /// Returns [`Error::UndecidedImage`] when rounding leaves the nearest
    /// image between two beads, or between the centroid and a bead, open.
    pub fn build(
        xyz: &[[f64; 3]],
        beads: usize,
        cell: Cell,
        cutoff: f64,
        skin: f64,
        half: bool,
    ) -> Result<Self, Error> {
        Self::build_impl(xyz, beads, cell, cutoff, skin, half, ReachMode::Global)
    }

    /// Build the shared list using per-atom localized candidate ownership with
    /// per-bead common-translation removal and conservative exact affine pruning.
    ///
    /// Automatically chooses between owner-based localized candidate generation
    /// and common-translation global search via a parameter-free volume proxy.
    /// Accepts the same inputs and returns the same errors as [`Self::build`].
    pub fn build_localized(
        xyz: &[[f64; 3]],
        beads: usize,
        cell: Cell,
        cutoff: f64,
        skin: f64,
        half: bool,
    ) -> Result<Self, Error> {
        Self::build_impl(xyz, beads, cell, cutoff, skin, half, ReachMode::Localized)
    }

    #[cfg(test)]
    fn build_with_mode(
        xyz: &[[f64; 3]],
        beads: usize,
        cell: Cell,
        cutoff: f64,
        skin: f64,
        half: bool,
        reach_mode: ReachMode,
    ) -> Result<Self, Error> {
        Self::build_impl(xyz, beads, cell, cutoff, skin, half, reach_mode)
    }

    fn build_impl(
        xyz: &[[f64; 3]],
        beads: usize,
        cell: Cell,
        cutoff: f64,
        skin: f64,
        half: bool,
        reach_mode: ReachMode,
    ) -> Result<Self, Error> {
        if !cutoff.is_finite()
            || cutoff <= 0.0
            || !skin.is_finite()
            || skin < 0.0
            || !(cutoff * cutoff).is_finite()
        {
            return Err(Error::BadCutoff);
        }
        if beads == 0 || xyz.is_empty() || !xyz.len().is_multiple_of(beads) {
            return Err(Error::Empty);
        }
        for p in xyz {
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                return Err(Error::NonFinite);
            }
        }
        let atoms = xyz.len() / beads;
        let mut list = Self {
            cell,
            ref_cell: cell,
            frames_cell: cell,
            cutoff,
            skin,
            half,
            sorted: false,
            ref_sorted: false,
            reach_mode,
            beads,
            atoms,
            soa: Soa::empty(),
            d2: Vec::new(),
            reference: Vec::new(),
            centroid: Vec::new(),
            last: xyz.to_vec(),
            frames: (0..beads).map(|_| PairColumns::default()).collect(),
            spread: 0.0,
            envelope: 0.0,
            used_union: false,
            builds: 0,
            reuses: 0,
            last_reused: false,
            filter_known: false,
            filter_wrapped: false,
        };
        list.rebuild_from(&list.last.clone())?;
        Ok(list)
    }

    /// Build the shared list from a slice of per-bead coordinate frames
    /// sharing one atom topology.
    ///
    /// An empty frame list or an empty first frame returns [`Error::Empty`].
    /// A frame whose length differs from the first frame returns
    /// [`Error::BufferSize`].
    pub fn from_frames<F: AsRef<[[f64; 3]]>>(
        frames: &[F],
        cell: Cell,
        cutoff: f64,
        skin: f64,
        half: bool,
    ) -> Result<Self, Error> {
        Self::from_frames_with_mode(frames, cell, cutoff, skin, half, ReachMode::Global)
    }

    /// Build the shared list from per-bead coordinate frames using localized
    /// per-atom candidate ownership (see [`Self::build_localized`]).
    pub fn from_frames_localized<F: AsRef<[[f64; 3]]>>(
        frames: &[F],
        cell: Cell,
        cutoff: f64,
        skin: f64,
        half: bool,
    ) -> Result<Self, Error> {
        Self::from_frames_with_mode(frames, cell, cutoff, skin, half, ReachMode::Localized)
    }

    fn from_frames_with_mode<F: AsRef<[[f64; 3]]>>(
        frames: &[F],
        cell: Cell,
        cutoff: f64,
        skin: f64,
        half: bool,
        reach_mode: ReachMode,
    ) -> Result<Self, Error> {
        let Some(first) = frames.first() else {
            return Err(Error::Empty);
        };
        let atoms = first.as_ref().len();
        if atoms == 0 {
            return Err(Error::Empty);
        }
        let beads = frames.len();
        let total = beads.checked_mul(atoms).ok_or(Error::Overflow)?;
        let mut xyz = Vec::with_capacity(total);
        for frame in frames {
            let slice = frame.as_ref();
            if slice.len() != atoms {
                return Err(Error::BufferSize);
            }
            xyz.extend_from_slice(slice);
        }
        Self::build_impl(&xyz, beads, cell, cutoff, skin, half, reach_mode)
    }

    /// Periodic cell currently held by the list.
    pub fn cell(&self) -> &Cell {
        &self.cell
    }

    /// Replace the periodic cell for subsequent rebuild checks and updates.
    ///
    /// The stored rows keep the cell they were filtered in until the next
    /// [`Self::update`], [`Self::update_bead`] or [`Self::filter_all`], each
    /// of which refilters or rebuilds in the new cell.
    pub fn set_cell(&mut self, cell: Cell) {
        self.cell = cell;
        self.filter_known = false;
    }

    /// Cutoff the bead rows were filtered to.
    pub fn cutoff(&self) -> f64 {
        self.cutoff
    }

    /// Skin added on top of `cutoff + 2 * spread` when the candidates were built.
    pub fn skin(&self) -> f64 {
        self.skin
    }

    /// `true` when the list stores only the canonical half of each pair.
    pub fn half(&self) -> bool {
        self.half
    }

    /// `true` when candidate and filtered bead rows are ordered by `(i, j, shift)`.
    pub fn sorted(&self) -> bool {
        self.sorted
    }

    /// Enable or disable canonical `(i, j, shift)` row sorting on rebuild and filter.
    pub fn set_sorted(&mut self, sorted: bool) {
        self.sorted = sorted;
        self.filter_known = false;
    }

    /// Number of beads.
    pub fn beads(&self) -> usize {
        self.beads
    }

    /// Atoms in one bead.
    pub fn atoms(&self) -> usize {
        self.atoms
    }

    /// Spread `R` from the last shared build.
    pub fn spread(&self) -> f64 {
        self.spread
    }

    /// Minimum-image ring centroid from the last shared build.
    pub fn centroid(&self) -> &[[f64; 3]] {
        &self.centroid
    }

    /// Largest consistent-lift candidate envelope from the last shared build.
    ///
    /// Distinct from [`Self::spread`], which reports the Euclidean minimum-image
    /// diagnostic distance from the centroid.
    pub fn envelope(&self) -> f64 {
        self.envelope
    }

    /// `true` when the last shared build fell back to the per-bead skin union.
    pub fn used_union(&self) -> bool {
        self.used_union
    }

    /// Number of candidate rows currently stored in the shared list, counting
    /// periodic images and respecting the full/half convention.
    pub fn candidate_rows(&self) -> usize {
        let mut n = 0;
        self.soa.each_end(|_, _| n += 1);
        n
    }

    /// Shared candidate-list rebuilds performed so far.
    pub fn builds(&self) -> u64 {
        self.builds
    }

    /// Number of updates that reused the shared candidates without rebuilding.
    pub fn reuses(&self) -> u64 {
        self.reuses
    }

    /// `true` when the most recent update reused the shared candidates.
    pub fn last_reused(&self) -> bool {
        self.last_reused
    }

    /// Filtered rows of bead `b` from the last build or update.
    pub fn bead(&self, b: usize) -> Result<&PairColumns, Error> {
        self.frames.get(b).ok_or(Error::BufferSize)
    }

    /// Single-shift vectors `q + H S - p` for the filtered rows of bead `b`,
    /// in the cell those rows were filtered in.
    pub fn vectors_of(&self, b: usize) -> Result<Vec<[f64; 3]>, Error> {
        let cols = self.bead(b)?;
        let base = b.checked_mul(self.atoms).ok_or(Error::Overflow)?;
        let end = base.checked_add(self.atoms).ok_or(Error::Overflow)?;
        if end > self.last.len() {
            return Err(Error::BufferSize);
        }
        let xyz = &self.last[base..end];
        let mut out = Vec::with_capacity(cols.len());
        for t in 0..cols.len() {
            let i = cols.i[t];
            let j = cols.j[t];
            if i < 0 || j < 0 {
                return Err(Error::BufferSize);
            }
            let (i, j) = (i as usize, j as usize);
            if i >= xyz.len() || j >= xyz.len() {
                return Err(Error::BufferSize);
            }
            let s = cols.shift[t];
            let shift = self.frames_cell.lattice_shift(s[0], s[1], s[2]);
            let p = xyz[i];
            let q = xyz[j];
            out.push([
                q[0] + shift[0] - p[0],
                q[1] + shift[1] - p[1],
                q[2] + shift[2] - p[2],
            ]);
        }
        Ok(out)
    }

    /// Unique unordered atom pairs `(i, j)` with `i < j` in the shared
    /// candidate list.
    ///
    /// Self-images (`i == j`) are omitted. This is the spatial sparsity
    /// pattern of a ring-polymer potential: every bead's cutoff pairs are
    /// a subset, and the spring terms along the ring do not add atom pairs.
    pub fn sparsity(&self) -> Vec<(usize, usize)> {
        let mut pairs = Vec::new();
        self.soa.each_end(|i, j| {
            if i != j {
                let a = i as usize;
                let b = j as usize;
                pairs.push(if a < b { (a, b) } else { (b, a) });
            }
        });
        pairs.sort_unstable();
        pairs.dedup();
        pairs
    }

    /// `true` when bead-major `xyz` in the stored cell is not covered by
    /// the shared candidate list.
    pub fn needs_rebuild(&self, xyz: &[[f64; 3]]) -> bool {
        self.needs_rebuild_in(&self.cell, xyz)
    }

    /// `true` when bead-major `xyz` in `cell` is not covered by the shared
    /// candidate list.
    pub fn needs_rebuild_in(&self, cell: &Cell, xyz: &[[f64; 3]]) -> bool {
        if xyz.len() != self.beads * self.atoms
            || self.reference.len() != xyz.len()
            || self.sorted != self.ref_sorted
        {
            return true;
        }
        skin_spent(
            cell,
            &self.ref_cell,
            &self.reference,
            xyz,
            self.skin,
            self.margin(),
        )
    }

    /// Distance a lattice strain acts on: the shared reach less the ring
    /// spread terms that cancel in `skin_spent`, `cutoff + skin`.
    fn margin(&self) -> f64 {
        self.cutoff + self.skin
    }

    /// `true` when per-bead `frames` are not covered by the shared candidate list.
    pub fn needs_rebuild_frames<F: AsRef<[[f64; 3]]>>(&self, frames: &[F]) -> bool {
        if frames.len() != self.beads
            || self.reference.len() != self.beads * self.atoms
            || self.sorted != self.ref_sorted
        {
            return true;
        }
        for (b, frame) in frames.iter().enumerate() {
            let slice = frame.as_ref();
            if slice.len() != self.atoms {
                return true;
            }
            let base = b * self.atoms;
            if skin_spent(
                &self.cell,
                &self.ref_cell,
                &self.reference[base..base + self.atoms],
                slice,
                self.skin,
                self.margin(),
            ) {
                return true;
            }
        }
        false
    }

    /// Filter every stored bead from the shared candidate list.
    ///
    /// One pass loads each candidate once and gathers every bead's
    /// coordinates into the same lanes when no bead crosses a periodic
    /// boundary relative to the centroid. A shift outside the packed code
    /// or a bead that straddles a periodic boundary relative to the
    /// centroid uses a pass per bead.
    ///
    /// When the cell or the sort mode no longer matches the shared build, or
    /// the cell deformation has spent the skin, the shared candidates are
    /// rebuilt from the stored bead coordinates first (counted in
    /// [`Self::builds`]). If an error is returned, the stored frames and
    /// candidates are unchanged.
    pub fn filter_all(&mut self) -> Result<(), Error> {
        if self.filter_known {
            self.refill_cached()?;
            return Ok(());
        }
        if self.needs_rebuild(&self.last) {
            let last = self.last.clone();
            self.rebuild_from(&last)?;
            self.last_reused = false;
            return Ok(());
        }
        let wrapped = any_bead_wrapped(
            &self.cell,
            &self.ref_cell,
            &self.centroid,
            &self.reference,
            &self.last,
            self.beads,
            self.atoms,
        )?;
        let frames = self.frames_from(
            &self.soa,
            &self.centroid,
            &self.ref_cell,
            &self.reference,
            &self.last,
            wrapped,
        )?;
        self.frames = frames;
        self.frames_cell = self.cell;
        self.filter_wrapped = wrapped;
        self.filter_known = true;
        Ok(())
    }

    /// Filter the stored beads with the classification `filter_all` already made.
    ///
    /// The coded no-wrap path writes the existing frames. `filter_beads` reports
    /// [`Error::BufferSize`] before it stores a row, so a failure leaves them
    /// unchanged. A wrapped bead still builds new frames and installs them
    /// only after every bead succeeds.
    fn refill_cached(&mut self) -> Result<(), Error> {
        let cut2 = self.cutoff * self.cutoff;
        if self.soa.is_coded() && !self.filter_wrapped {
            self.soa
                .filter_beads(&self.last, self.beads, &self.cell, cut2, &mut self.frames)?;
            self.frames_cell = self.cell;
            return Ok(());
        }
        let frames = self.frames_from(
            &self.soa,
            &self.centroid,
            &self.ref_cell,
            &self.reference,
            &self.last,
            self.filter_wrapped,
        )?;
        self.frames = frames;
        self.frames_cell = self.cell;
        Ok(())
    }

    /// Update all beads from bead-major `xyz`, rebuilding the shared
    /// candidate list only when the skin is spent by bead motion or cell strain.
    ///
    /// If an error is returned, all stored frames, reference coordinates,
    /// and counters are left unchanged.
    pub fn update(&mut self, xyz: &[[f64; 3]]) -> Result<(), Error> {
        if xyz.len() != self.beads * self.atoms {
            return Err(Error::BufferSize);
        }
        for p in xyz {
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                return Err(Error::NonFinite);
            }
        }
        self.refuse_undecided_beads(xyz)?;
        if self.needs_rebuild(xyz) {
            self.rebuild_from(xyz)?;
            self.last_reused = false;
        } else {
            let frames = self.filter_beads_from(
                &self.soa,
                &self.centroid,
                &self.ref_cell,
                &self.reference,
                xyz,
            )?;
            self.last.copy_from_slice(xyz);
            self.frames = frames;
            self.frames_cell = self.cell;
            self.reuses += 1;
            self.last_reused = true;
            self.filter_known = false;
        }
        Ok(())
    }

    /// Replace the cell and update all beads from bead-major `xyz`.
    ///
    /// Restores the previous cell if the update returns an error.
    pub fn update_in(&mut self, cell: Cell, xyz: &[[f64; 3]]) -> Result<(), Error> {
        let prev = self.cell;
        self.cell = cell;
        if let Err(err) = self.update(xyz) {
            self.cell = prev;
            return Err(err);
        }
        Ok(())
    }

    /// Update all beads from a slice of per-bead coordinate frames.
    pub fn update_frames<F: AsRef<[[f64; 3]]>>(&mut self, frames: &[F]) -> Result<(), Error> {
        if frames.len() != self.beads {
            return Err(Error::BufferSize);
        }
        let mut xyz = Vec::with_capacity(self.beads * self.atoms);
        for frame in frames {
            let slice = frame.as_ref();
            if slice.len() != self.atoms {
                return Err(Error::BufferSize);
            }
            xyz.extend_from_slice(slice);
        }
        self.update(&xyz)
    }

    /// Replace bead `b` and return its filtered rows.
    ///
    /// A move inside the skin only filters that bead. A larger move or a
    /// cell strain that spends the skin rebuilds the shared candidates and
    /// every bead's rows. After [`Self::set_cell`] without a rebuild, every
    /// bead is refiltered in the new cell.
    /// If an error is returned, all stored frames, reference coordinates,
    /// and counters are left unchanged.
    pub fn update_bead(&mut self, b: usize, xyz: &[[f64; 3]]) -> Result<&PairColumns, Error> {
        if b >= self.beads || xyz.len() != self.atoms {
            return Err(Error::BufferSize);
        }
        for p in xyz {
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                return Err(Error::NonFinite);
            }
        }
        let base = b * self.atoms;
        if !same_lattice(self.cell.h(), self.frames_cell.h()) {
            let mut next = self.last.clone();
            next[base..base + self.atoms].copy_from_slice(xyz);
            self.update(&next)?;
            return Ok(&self.frames[b]);
        }
        for a in 0..self.atoms {
            if b == 0 {
                for other in 1..self.beads {
                    self.cell
                        .try_displacement_euclidean(xyz[a], self.last[other * self.atoms + a])?;
                }
            } else {
                self.cell.try_displacement_euclidean(self.last[a], xyz[a])?;
            }
        }
        let moved = self.bead_moved(b, xyz);
        if moved {
            let mut next = self.last.clone();
            next[base..base + self.atoms].copy_from_slice(xyz);
            self.rebuild_from(&next)?;
            self.last_reused = false;
        } else {
            let mut vectors = Vec::new();
            filter_with_wraps(
                &self.soa,
                WrapFrame {
                    cell: &self.cell,
                    ref_cell: &self.ref_cell,
                    anchor: &self.centroid,
                    reference: &self.reference[base..base + self.atoms],
                    xyz,
                    sorted: self.sorted,
                },
                self.cutoff * self.cutoff,
                false,
                &mut self.d2,
                &mut self.frames[b],
                &mut vectors,
            )?;
            self.last[base..base + self.atoms].copy_from_slice(xyz);
            self.reuses += 1;
            self.last_reused = true;
            self.filter_known = false;
        }
        Ok(&self.frames[b])
    }

    fn bead_moved(&self, b: usize, xyz: &[[f64; 3]]) -> bool {
        if self.sorted != self.ref_sorted {
            return true;
        }
        let base = b * self.atoms;
        skin_spent(
            &self.cell,
            &self.ref_cell,
            &self.reference[base..base + self.atoms],
            xyz,
            self.skin,
            self.margin(),
        )
    }

    /// [`Error::UndecidedImage`] when the nearest image from bead 0 to
    /// another bead of the same atom is open.
    fn refuse_undecided_beads(&self, xyz: &[[f64; 3]]) -> Result<(), Error> {
        for a in 0..self.atoms {
            let first = xyz[a];
            for b in 1..self.beads {
                self.cell
                    .try_displacement_euclidean(first, xyz[b * self.atoms + a])?;
            }
        }
        Ok(())
    }

    fn rebuild_from(&mut self, xyz: &[[f64; 3]]) -> Result<(), Error> {
        let Some(n) = self.beads.checked_mul(self.atoms) else {
            return Err(Error::Overflow);
        };
        if xyz.len() != n {
            return Err(Error::BufferSize);
        }
        self.refuse_undecided_beads(xyz)?;
        let centroid = ring_centroid(&self.cell, self.beads, xyz)?;
        if centroid.len() != self.atoms {
            return Err(Error::BufferSize);
        }
        let mut radii = vec![0.0_f64; self.atoms];
        let mut envelope = 0.0_f64;
        let mut spread2 = 0.0_f64;
        for b in 0..self.beads {
            let bead = &xyz[b * self.atoms..(b + 1) * self.atoms];
            let mut lifts = Vec::with_capacity(self.atoms);
            let mut wraps = Vec::with_capacity(self.atoms);
            for (&p, &c) in bead.iter().zip(&centroid) {
                let w = step_wrap(&self.cell, c, p)?;
                let shift = lattice_shift_wide(&self.cell, w);
                let lift: [f64; 3] = std::array::from_fn(|a| p[a] - shift[a]);
                if lift.iter().any(|x| !x.is_finite()) {
                    return Err(Error::NonFinite);
                }
                lifts.push(lift);
                wraps.push(w);
                let [ex, ey, ez] = self.cell.try_displacement_euclidean(c, p)?;
                let eu = ex * ex + ey * ey + ez * ez;
                if !eu.is_finite() {
                    return Err(Error::NonFinite);
                }
                spread2 = spread2.max(eu);
            }
            // Any common per-bead translation cancels in every pair; a component
            // median is robust when only a few atoms have broad bead excursions.
            // It is only a proposal: the actual residuals are bounded below.
            let common = if self.reach_mode != ReachMode::Global {
                std::array::from_fn(|axis| {
                    let mut x: Vec<f64> = lifts
                        .iter()
                        .zip(&centroid)
                        .map(|(p, c)| p[axis] - c[axis])
                        .collect();
                    let mid = x.len() / 2;
                    *x.select_nth_unstable_by(mid, f64::total_cmp).1
                })
            } else {
                [0.0; 3]
            };
            if common.iter().any(|x| !x.is_finite()) {
                return Err(Error::NonFinite);
            }
            for a in 0..self.atoms {
                let d = consistent_radius(
                    &self.cell,
                    centroid[a],
                    bead[a],
                    wraps[a],
                    lifts[a],
                    common,
                )?;
                radii[a] = radii[a].max(d);
                envelope = envelope.max(radii[a]);
            }
        }
        let base = upper_add(self.cutoff, self.skin);
        let reach = upper_add(base, upper_add(envelope, envelope));
        // The owner walk visits directed rows, while the ordinary half walk
        // amortizes both directions. Use the volume estimate only as a
        // performance choice: both arms preserve the same envelope logic.
        let ratio: f64 = radii
            .iter()
            .map(|&r| ((base + 2.0 * r) / reach).powi(3))
            .sum();
        let use_owner = match self.reach_mode {
            ReachMode::Global => false,
            ReachMode::Localized => 2.0 * ratio < (self.atoms as f64),
            #[cfg(test)]
            ReachMode::ForceOwner => true,
        };
        let result = if use_owner {
            localized_candidates(
                &centroid,
                &self.cell,
                base,
                &radii,
                reach,
                self.half,
                self.sorted,
            )
        } else {
            gather_candidates(&centroid, &self.cell, reach, self.half, self.sorted)
        };
        let (soa, used_union) = match result {
            Ok(s) => (s, false),
            Err(Error::TooManyImages | Error::TooManyCells | Error::OutOfMemory) => (
                union_candidates(
                    xyz,
                    &centroid,
                    self.beads,
                    self.atoms,
                    &self.cell,
                    base,
                    self.half,
                    self.sorted,
                )?,
                true,
            ),
            Err(e) => return Err(e),
        };
        let frames = self.filter_beads_from(&soa, &centroid, &self.cell, xyz, xyz)?;
        self.soa = soa;
        self.centroid = centroid;
        self.reference.clear();
        self.reference.extend_from_slice(xyz);
        self.last.clear();
        self.last.extend_from_slice(xyz);
        self.ref_cell = self.cell;
        self.frames_cell = self.cell;
        self.ref_sorted = self.sorted;
        self.spread = spread2.sqrt();
        self.envelope = envelope;
        self.used_union = used_union;
        self.frames = frames;
        self.builds += 1;
        self.filter_known = false;
        Ok(())
    }

    fn filter_beads_from(
        &self,
        soa: &Soa,
        centroid: &[[f64; 3]],
        ref_cell: &Cell,
        reference: &[[f64; 3]],
        xyz: &[[f64; 3]],
    ) -> Result<Vec<PairColumns>, Error> {
        let any_wrapped = any_bead_wrapped(
            &self.cell, ref_cell, centroid, reference, xyz, self.beads, self.atoms,
        )?;
        self.frames_from(soa, centroid, ref_cell, reference, xyz, any_wrapped)
    }

    fn frames_from(
        &self,
        soa: &Soa,
        centroid: &[[f64; 3]],
        ref_cell: &Cell,
        reference: &[[f64; 3]],
        xyz: &[[f64; 3]],
        any_wrapped: bool,
    ) -> Result<Vec<PairColumns>, Error> {
        let cut2 = self.cutoff * self.cutoff;
        let mut frames: Vec<PairColumns> =
            (0..self.beads).map(|_| PairColumns::default()).collect();
        if soa.is_coded() && !any_wrapped {
            soa.filter_beads(xyz, self.beads, &self.cell, cut2, &mut frames)?;
            return Ok(frames);
        }
        let mut d2 = Vec::new();
        let mut vectors = Vec::new();
        for (b, out) in frames.iter_mut().enumerate() {
            let start = b * self.atoms;
            filter_with_wraps(
                soa,
                WrapFrame {
                    cell: &self.cell,
                    ref_cell,
                    anchor: centroid,
                    reference: &reference[start..start + self.atoms],
                    xyz: &xyz[start..start + self.atoms],
                    sorted: self.sorted,
                },
                cut2,
                false,
                &mut d2,
                out,
                &mut vectors,
            )?;
        }
        Ok(frames)
    }
}

// Outward positive arithmetic under IEEE-754 binary64 round-to-nearest with gradual underflow.
fn upper_add(a: f64, b: f64) -> f64 {
    if a == 0.0 {
        b
    } else if b == 0.0 {
        a
    } else {
        (a + b).next_up()
    }
}

fn upper_mul(a: f64, b: f64) -> f64 {
    if a == 0.0 || b == 0.0 {
        0.0
    } else {
        (a * b).next_up()
    }
}

fn upper_abs_diff(a: f64, b: f64) -> f64 {
    if a == b {
        0.0
    } else {
        (a - b).abs().next_up()
    }
}

fn upper_norm(components: [f64; 3]) -> f64 {
    let m = components.into_iter().fold(0.0, f64::max);
    if m == 0.0 || !m.is_finite() {
        return m;
    }
    // Scale to avoid squaring a large finite vector.
    let mut s = 0.0;
    for a in components {
        if a != 0.0 {
            let q = (a / m).next_up();
            s = upper_add(s, upper_mul(q, q));
        }
    }
    upper_mul(m, s.sqrt().next_up())
}

#[cfg_attr(not(feature = "rgsafemath"), allow(unused_variables))]
fn consistent_radius(
    cell: &Cell,
    centre: [f64; 3],
    p: [f64; 3],
    w: [i64; 3],
    lift: [f64; 3],
    common: [f64; 3],
) -> Result<f64, Error> {
    // Enclose the translated residual of the actual lift. Both original
    // subtraction and subtraction of the chosen common offset are bounded.
    let comps = std::array::from_fn(|a| {
        if common[a] == 0.0 {
            return upper_abs_diff(lift[a], centre[a]);
        }
        if lift[a] == centre[a] {
            return common[a].abs();
        }
        let d = lift[a] - centre[a];
        let lo = (d.next_down() - common[a]).next_down();
        let hi = (d.next_up() - common[a]).next_up();
        lo.abs().max(hi.abs())
    });
    let mut r = upper_norm(comps);
    if w != [0; 3] {
        // Also enclose the exact-real shifted coordinates, not only the rounded lifted
        // coordinates. Split large i64 shifts into two exactly represented pieces.
        let h = cell.h();
        const BASE: i64 = 1 << 32;
        let hi = w.map(|v| v / BASE);
        let lo = std::array::from_fn::<_, 3, _>(|a| w[a] - hi[a] * BASE);
        let weights = [
            1.0,
            -1.0,
            -1.0,
            -(hi[0] as f64) * (BASE as f64),
            -(lo[0] as f64),
            -(hi[1] as f64) * (BASE as f64),
            -(lo[1] as f64),
            -(hi[2] as f64) * (BASE as f64),
            -(lo[2] as f64),
        ];
        let bound = std::array::from_fn(|a| {
            let values = [
                p[a], centre[a], common[a], h[0][a], h[0][a], h[1][a], h[1][a], h[2][a], h[2][a],
            ];
            #[cfg(feature = "rgsafemath")]
            {
                rgsafemath_core::exact_dot_f64(&weights, &values)
                    .abs()
                    .next_up()
            }
            #[cfg(not(feature = "rgsafemath"))]
            {
                let mut v = 0.0_f64;
                let mut mag = 0.0_f64;
                for k in 0..9 {
                    let prod = weights[k] * values[k];
                    v += prod;
                    mag = upper_add(mag, prod.abs());
                }
                let err = upper_add(upper_mul(1.0e-14, mag), upper_mul(64.0, f64::from_bits(1)));
                upper_add(v.abs(), err)
            }
        });
        r = r.max(upper_norm(bound));
    }
    if !r.is_finite() {
        return Err(Error::NonFinite);
    }
    Ok(r)
}

/// Conservative exclusion predicate for a candidate pair image: returns `true`
/// only when `||q - p + H s||_2 > radius` is strictly proved in real arithmetic.
fn definitely_outside(cell: &Cell, p: [f64; 3], q: [f64; 3], s: [i32; 3], radius: f64) -> bool {
    let h = cell.h();
    let mut lower = 0.0_f64;
    let radius2 = upper_mul(radius, radius);
    for a in 0..3 {
        let x = [q[a], p[a], h[0][a], h[1][a], h[2][a]];
        let y = [1.0, -1.0, s[0] as f64, s[1] as f64, s[2] as f64];
        // A 5-term standard binary64 dot under RN; use gamma_10 and absolute
        // product bound, including gradual-underflow allowance.
        let mut v = 0.0_f64;
        let mut mag = 0.0_f64;
        for k in 0..5 {
            v += x[k] * y[k];
            mag = upper_add(mag, upper_mul(x[k].abs(), y[k].abs()));
        }
        if !v.is_finite() || !mag.is_finite() {
            return false;
        }
        let u = f64::EPSILON * 0.5;
        let g = ((10.0 * u) / (1.0 - 10.0 * u)).next_up();
        let err = upper_add(upper_mul(g, mag), 32.0 * f64::from_bits(1));
        let l = (v.abs() - err).next_down().max(0.0);
        lower = (lower + (l * l).next_down().max(0.0)).next_down().max(0.0);
    }
    if lower > radius2 {
        return true;
    }
    // The interval cannot exclude it: decide the exact dyadic affine norm.
    if let Some(order) = replica_exact_predicate::compare(p, q, h, s, radius) {
        return order == std::cmp::Ordering::Greater;
    }
    false
}

fn localized_candidates(
    xyz: &[[f64; 3]],
    cell: &Cell,
    base: f64,
    r: &[f64],
    reach: f64,
    half: bool,
    sorted: bool,
) -> Result<Soa, Error> {
    use crate::{PbcQuery, RowGrid};
    let grid = RowGrid::build(
        xyz,
        cell,
        &PbcQuery::periodic(reach).closed(true).cell_hint(Some(base)),
    )?;
    let mut cols = PairColumns::default();
    let mut overflow = false;
    for i in 0..xyz.len() {
        let ri = upper_add(base, upper_add(r[i], r[i]));
        grid.for_point_within(i, ri, false, |row| {
            let j = row.j;
            if i != j && (r[i] < r[j] || (r[i] == r[j] && i > j)) {
                return;
            }
            if i == j {
                // Self-image offsets cancel, independent of the atom's spread.
                if row.shift >= [0, 0, 0] {
                    return;
                }
            }
            let b = if i == j {
                base
            } else {
                upper_add(base, upper_add(r[i], r[j]))
            };
            if row.dist2 > upper_mul(b, b) && definitely_outside(cell, xyz[i], xyz[j], row.shift, b)
            {
                return;
            }
            let (Ok(ii), Ok(jj)) = (i32::try_from(i), i32::try_from(j)) else {
                overflow = true;
                return;
            };
            let ss = row.shift;
            let neg = || -> Option<[i32; 3]> {
                Some([
                    ss[0].checked_neg()?,
                    ss[1].checked_neg()?,
                    ss[2].checked_neg()?,
                ])
            };
            let mut push = |a, b_idx, s| {
                cols.i.push(a);
                cols.j.push(b_idx);
                cols.shift.push(s);
                cols.dist2.push(row.dist2);
            };
            if ii <= jj {
                push(ii, jj, ss);
                if !half {
                    if let Some(s) = neg() {
                        push(jj, ii, s);
                    } else {
                        overflow = true;
                    }
                }
            } else {
                if let Some(s) = neg() {
                    push(jj, ii, s);
                } else {
                    overflow = true;
                }
                if !half {
                    push(ii, jj, ss);
                }
            }
        })?;
        if overflow {
            return Err(Error::Overflow);
        }
    }
    Soa::from_columns_ordered(&cols, xyz.len(), sorted)
}

/// Fallback when consistent-lift spread makes the shared stencil unrepresentable:
/// union the exact per-bead skin lists in the same reference shift frame.
#[allow(clippy::too_many_arguments)]
fn union_candidates(
    xyz: &[[f64; 3]],
    centroid: &[[f64; 3]],
    beads: usize,
    atoms: usize,
    cell: &Cell,
    base: f64,
    half: bool,
    sorted: bool,
) -> Result<Soa, Error> {
    let mut rows = Vec::new();
    for b in 0..beads {
        let p = &xyz[b * atoms..(b + 1) * atoms];
        let wraps: Vec<[i64; 3]> = p
            .iter()
            .zip(centroid)
            .map(|(&x, &c)| step_wrap(cell, c, x))
            .collect::<Result<_, _>>()?;
        let mut cols = PairColumns::default();
        crate::pairs::pairs_within_columns(p, cell, base.next_up(), None, None, half, &mut cols)?;
        for k in 0..cols.len() {
            let (mut i, mut j) = (cols.i[k], cols.j[k]);
            let mut s = [0; 3];
            for a in 0..3 {
                let v = i64::from(cols.shift[k][a])
                    .checked_sub(wraps[i as usize][a])
                    .and_then(|v| v.checked_add(wraps[j as usize][a]))
                    .ok_or(Error::Overflow)?;
                s[a] = i32::try_from(v).map_err(|_| Error::Overflow)?;
            }
            if half && (i > j || (i == j && s > [0, 0, 0])) {
                std::mem::swap(&mut i, &mut j);
                for x in &mut s {
                    *x = x.checked_neg().ok_or(Error::Overflow)?;
                }
            }
            rows.push((i, j, s));
        }
    }
    rows.sort_unstable();
    rows.dedup();
    let mut cols = PairColumns::default();
    for (i, j, s) in rows {
        cols.i.push(i);
        cols.j.push(j);
        cols.shift.push(s);
        cols.dist2.push(0.0);
    }
    Soa::from_columns_ordered(&cols, atoms, sorted)
}

fn any_bead_wrapped(
    cell: &Cell,
    ref_cell: &Cell,
    centroid: &[[f64; 3]],
    reference: &[[f64; 3]],
    xyz: &[[f64; 3]],
    beads: usize,
    atoms: usize,
) -> Result<bool, Error> {
    for b in 0..beads {
        let base = b * atoms;
        let end = base + atoms;
        if lattice_wraps(
            cell,
            ref_cell,
            centroid,
            &reference[base..end],
            &xyz[base..end],
        )?
        .is_some()
        {
            return Ok(true);
        }
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pairs::pairs_within_columns;

    fn canon(cols: &PairColumns) -> Vec<(i32, i32, [i32; 3])> {
        let mut v: Vec<_> = (0..cols.len())
            .map(|k| {
                let (i, j, s) = (cols.i[k], cols.j[k], cols.shift[k]);
                if i < j
                    || (i == j
                        && (s[0] < 0 || (s[0] == 0 && (s[1] < 0 || (s[1] == 0 && s[2] < 0)))))
                {
                    (i, j, s)
                } else {
                    (j, i, [-s[0], -s[1], -s[2]])
                }
            })
            .collect();
        v.sort_unstable();
        v
    }

    /// A replica list names an undecided bead image. Where the same cell
    /// decides, the spread is the Euclidean nearest image.
    #[test]
    fn an_undecided_bead_image_refuses_its_list() {
        let cell = Cell::from_vectors(
            [4.1, 0.3, 0.0],
            [4.1e7, 3.0e6 + 6.0, 0.0],
            [0.0, 0.0, 7.0],
            [0.0; 3],
        )
        .unwrap();
        let open = [[0.0, 0.0, 0.0], [0.0, 3.0, 0.0]];
        assert_eq!(
            ReplicaList::build(&open, 2, cell, 1.0, 0.0, true).err(),
            Some(Error::UndecidedImage)
        );
        // [0, 5, 0] is one unit from the next lattice point along [0, 6, 0].
        // The fractional wrap of the long vector is far longer.
        let decided = [[0.0, 0.0, 0.0], [0.0, 5.0, 0.0]];
        let rep = ReplicaList::build(&decided, 2, cell, 1.0, 0.0, true).unwrap();
        let centre = rep.centroid()[0];
        assert!(centre.iter().all(|x| x.is_finite()), "{centre:?}");
        assert!((rep.spread() - 0.5).abs() < 1e-6, "{}", rep.spread());
    }

    /// Beads on both sides of a face, and a centre on it or within rounding
    /// of it: the centre lies inside the cell, and every bead has the pairs
    /// of its own search.
    #[test]
    fn a_ring_over_a_face_keeps_the_pairs_of_each_bead() {
        let edge = 7.0;
        let cell = Cell::ortho(edge, edge, edge).unwrap();
        let mut centres = 0;
        for axis in 0..3 {
            for face in [0.0, edge, -edge, 3.0 * edge] {
                for off in [0.0, 1.0e-17, -1.0e-17, 1.0e-15, -1.0e-15] {
                    let mut xyz = vec![[3.0; 3]; 2 * 5];
                    for (a, away) in [0.3, 0.7, 1.9, 3.4].into_iter().enumerate() {
                        xyz[a + 1][axis] = face + away;
                        xyz[a + 6][axis] = face + away - 0.1;
                    }
                    xyz[0][axis] = face + 0.05 + off;
                    xyz[5][axis] = face - 0.05 + off;
                    let rep = ReplicaList::build(&xyz, 2, cell, 2.2, 0.3, true).unwrap();
                    assert!((rep.spread() - 0.05).abs() < 1.0e-12, "{}", rep.spread());
                    let centre = rep.centroid()[0][axis];
                    assert!((0.0..edge).contains(&centre), "{centre} at {face} + {off}");
                    centres += usize::from(centre.min(edge - centre) < 1.0e-12);
                    for b in 0..2 {
                        let mut own = PairColumns::default();
                        let beads = &xyz[b * 5..(b + 1) * 5];
                        pairs_within_columns(beads, &cell, 2.2, None, None, true, &mut own)
                            .unwrap();
                        assert!(!own.is_empty());
                        assert_eq!(canon(rep.bead(b).unwrap()), canon(&own), "bead {b}");
                    }
                }
            }
        }
        assert_eq!(centres, 60);
    }

    #[test]
    fn each_bead_matches_its_own_list() {
        let cell = Cell::ortho(14.0, 14.0, 14.0).unwrap();
        let atoms = 40;
        let beads = 4;
        let mut xyz = vec![[0.0; 3]; beads * atoms];
        let mut state = 7_u64;
        for a in 0..atoms {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let base = [
                (state >> 11) as f64 / (1u64 << 53) as f64 * 14.0,
                {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    (state >> 11) as f64 / (1u64 << 53) as f64 * 14.0
                },
                {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    (state >> 11) as f64 / (1u64 << 53) as f64 * 14.0
                },
            ];
            for b in 0..beads {
                xyz[b * atoms + a] = [
                    (base[0] + 0.03 * b as f64).rem_euclid(14.0),
                    base[1],
                    base[2],
                ];
            }
        }
        let rep = ReplicaList::build(&xyz, beads, cell, 3.2, 0.5, true).unwrap();
        assert!(rep.spread() < 0.2);
        assert_eq!(rep.builds(), 1);
        assert_eq!(rep.builds() + rep.reuses(), 1);
        assert!(!rep.last_reused());
        for b in 0..beads {
            let mut fresh = PairColumns::default();
            pairs_within_columns(
                &xyz[b * atoms..(b + 1) * atoms],
                &cell,
                3.2,
                None,
                None,
                true,
                &mut fresh,
            )
            .unwrap();
            assert_eq!(canon(rep.bead(b).unwrap()), canon(&fresh));
        }
        let mut moved = xyz[0..atoms].to_vec();
        for p in &mut moved {
            p[1] += 0.01;
        }
        let mut owned = ReplicaList::build(&xyz, beads, cell, 3.2, 0.5, true).unwrap();
        let cols = owned.update_bead(0, &moved).unwrap();
        let mut fresh = PairColumns::default();
        pairs_within_columns(&moved, &cell, 3.2, None, None, true, &mut fresh).unwrap();
        assert_eq!(canon(cols), canon(&fresh));
        assert_eq!(owned.builds(), 1);
        assert_eq!(owned.builds() + owned.reuses(), 2);
        assert!(owned.last_reused());
        assert!(!rep.sparsity().is_empty());
    }

    #[test]
    fn from_frames_straddling_pbc_matches_fresh_bead_lists() {
        let cell = Cell::ortho(10.0, 10.0, 10.0).unwrap();
        let frame0 = [[0.1, 0.0, 0.0], [0.5, 0.0, 0.0]];
        let frame1 = [[9.9, 0.0, 0.0], [0.5, 0.0, 0.0]];
        let mut rep = ReplicaList::from_frames(&[frame0, frame1], cell, 1.0, 0.5, true).unwrap();
        assert_eq!(rep.beads(), 2);
        assert_eq!(rep.atoms(), 2);
        assert_eq!(rep.sparsity(), vec![(0, 1)]);
        let b0 = rep.bead(0).unwrap();
        assert_eq!(b0.i, vec![0]);
        assert_eq!(b0.j, vec![1]);
        assert_eq!(b0.shift, vec![[0, 0, 0]]);
        let b1 = rep.bead(1).unwrap();
        assert_eq!(b1.i, vec![0]);
        assert_eq!(b1.j, vec![1]);
        assert_eq!(b1.shift, vec![[1, 0, 0]]);
        let v1 = rep.vectors_of(1).unwrap();
        assert!((v1[0][0] - 0.6).abs() <= 16.0 * f64::EPSILON);

        let moved0 = [[9.95, 0.0, 0.0], [0.5, 0.0, 0.0]];
        let moved1 = [[0.05, 0.0, 0.0], [0.5, 0.0, 0.0]];
        assert!(!rep.needs_rebuild_frames(&[moved0, moved1]));
        rep.update_frames(&[moved0, moved1]).unwrap();
        assert_eq!(rep.builds(), 1);
        assert_eq!(rep.builds() + rep.reuses(), 2);
        assert!(rep.last_reused());
        assert_eq!(rep.bead(0).unwrap().shift, vec![[1, 0, 0]]);
        assert_eq!(rep.bead(1).unwrap().shift, vec![[0, 0, 0]]);
    }

    #[test]
    fn replica_handles_multi_box_shifts_in_both_directions() {
        // Wrapped coordinates in a 3 A box with reach 8.82 < 3 * 3.0 = 9.0:
        // every centroid candidate shift is inside [-3, 3]^3, and images
        // (2, -1, 0) (slot 262 > u8::MAX) and (3, 0, 0) (sx = 3, slot 318 > u8::MAX)
        // are inside the cutoff.
        let small = Cell::ortho(3.0, 3.0, 3.0).unwrap();
        let small0 = [[2.5, 0.1, 0.1], [0.2, 0.1, 0.1]];
        let small1 = [[2.52, 0.1, 0.1], [0.22, 0.1, 0.1]];
        let rep_small = ReplicaList::from_frames(&[small0, small1], small, 8.6, 0.2, true).unwrap();
        for (b, frame) in [small0, small1].iter().enumerate() {
            let mut fresh = PairColumns::default();
            pairs_within_columns(frame, &small, 8.6, None, None, true, &mut fresh).unwrap();
            let got = rep_small.bead(b).unwrap();
            assert_eq!(canon(got), canon(&fresh));
            assert!(got.shift.contains(&[2, -1, 0]));
            assert!(got.shift.contains(&[3, 0, 0]));
        }

        // Also test unwrapped bead coordinates in [-3, 3]^3 in a 10 A box.
        let cell = Cell::ortho(10.0, 10.0, 10.0).unwrap();
        let frame0 = [[30.2, 0.1, 0.0], [20.3, -9.8, 0.0], [0.4, 0.1, 0.0]];
        let frame1 = [[30.25, 0.15, 0.0], [20.35, -9.75, 0.0], [0.45, 0.15, 0.0]];
        let rep = ReplicaList::from_frames(&[frame0, frame1], cell, 1.2, 0.4, true).unwrap();
        assert_eq!(rep.sparsity(), vec![(0, 1), (0, 2), (1, 2)]);
        for (b, frame) in [frame0, frame1].iter().enumerate() {
            let mut fresh = PairColumns::default();
            pairs_within_columns(frame, &cell, 1.2, None, None, true, &mut fresh).unwrap();
            let got = rep.bead(b).unwrap();
            assert_eq!(canon(got), canon(&fresh));
            assert!(got.shift.contains(&[2, -1, 0]));
            assert!(got.shift.contains(&[3, 0, 0]));
        }
    }

    #[test]
    fn failed_update_leaves_replica_state_and_counters_unchanged() {
        let cell = Cell::ortho(10.0, 10.0, 10.0).unwrap();
        let frame0 = [[0.2, 0.0, 0.0], [1.0, 0.0, 0.0]];
        let frame1 = [[0.25, 0.0, 0.0], [1.05, 0.0, 0.0]];
        let mut rep = ReplicaList::from_frames(&[frame0, frame1], cell, 1.5, 0.5, true).unwrap();
        let b0_before = rep.bead(0).unwrap().clone();
        let b1_before = rep.bead(1).unwrap().clone();
        let spread_before = rep.spread();
        let centroid_before = rep.centroid().to_vec();

        let bad_overflow = [[1.0e12, 0.0, 0.0], [1.0, 0.0, 0.0]];
        assert_eq!(
            rep.update_frames(&[bad_overflow, frame1]),
            Err(Error::Overflow)
        );
        assert_eq!(rep.builds(), 1);
        assert_eq!(rep.builds() + rep.reuses(), 1);
        assert!(!rep.last_reused());
        assert_eq!(rep.spread(), spread_before);
        assert_eq!(rep.centroid(), &centroid_before[..]);
        assert_eq!(rep.bead(0).unwrap(), &b0_before);
        assert_eq!(rep.bead(1).unwrap(), &b1_before);
        assert!(!rep.needs_rebuild_frames(&[frame0, frame1]));

        let bad_nan = [[f64::NAN, 0.0, 0.0], [1.0, 0.0, 0.0]];
        assert_eq!(rep.update_bead(0, &bad_nan), Err(Error::NonFinite));
        assert_eq!(rep.builds(), 1);
        assert_eq!(rep.builds() + rep.reuses(), 1);
        assert!(!rep.last_reused());
        assert_eq!(rep.bead(0).unwrap(), &b0_before);
        assert_eq!(rep.bead(1).unwrap(), &b1_before);

        let wrap0 = [[9.9, 0.0, 0.0], [0.1, 0.0, 0.0]];
        let wrap1 = [[9.85, 0.0, 0.0], [0.1, 0.0, 0.0]];
        let mut wrap_rep = ReplicaList::from_frames(&[wrap0, wrap1], cell, 1.0, 0.5, true).unwrap();
        let wrap_b0_before = wrap_rep.bead(0).unwrap().clone();
        let wrap_b1_before = wrap_rep.bead(1).unwrap().clone();
        assert_eq!(wrap_b0_before.shift, vec![[1, 0, 0]]);
        let wrap_moved0 = [[9.9 + 10.0 * i32::MAX as f64, 0.0, 0.0], [0.1, 0.0, 0.0]];
        assert!(!wrap_rep.needs_rebuild_frames(&[wrap_moved0, wrap1]));
        assert_eq!(
            wrap_rep.update_frames(&[wrap_moved0, wrap1]),
            Err(Error::Overflow)
        );
        assert_eq!(wrap_rep.builds(), 1);
        assert_eq!(wrap_rep.builds() + wrap_rep.reuses(), 1);
        assert!(!wrap_rep.last_reused());
        assert_eq!(wrap_rep.bead(0).unwrap(), &wrap_b0_before);
        assert_eq!(wrap_rep.bead(1).unwrap(), &wrap_b1_before);

        assert_eq!(wrap_rep.update_bead(0, &wrap_moved0), Err(Error::Overflow));
        assert_eq!(wrap_rep.builds(), 1);
        assert_eq!(wrap_rep.builds() + wrap_rep.reuses(), 1);
        assert!(!wrap_rep.last_reused());
        assert_eq!(wrap_rep.bead(0).unwrap(), &wrap_b0_before);
        assert_eq!(wrap_rep.bead(1).unwrap(), &wrap_b1_before);
    }

    fn fresh_rows(
        xyz: &[[f64; 3]],
        cell: &Cell,
        cutoff: f64,
        half: bool,
    ) -> Vec<(i32, i32, [i32; 3])> {
        let mut fresh = PairColumns::default();
        pairs_within_columns(xyz, cell, cutoff, None, None, half, &mut fresh).unwrap();
        canon(&fresh)
    }

    #[test]
    fn filter_all_after_a_shrinking_cell_finds_the_new_periodic_pair() {
        let big = Cell::ortho(20.0, 20.0, 20.0).unwrap();
        let small = Cell::ortho(10.0, 10.0, 10.0).unwrap();
        let bead = [[0.1, 5.0, 5.0], [9.9, 5.0, 5.0]];
        let xyz: Vec<[f64; 3]> = bead.iter().chain(bead.iter()).copied().collect();
        let mut rep = ReplicaList::build(&xyz, 2, big, 1.0, 0.2, true).unwrap();
        assert!(rep.bead(0).unwrap().is_empty());
        rep.set_cell(small);
        assert!(rep.needs_rebuild(&xyz));
        rep.filter_all().unwrap();
        assert_eq!(rep.builds(), 2);
        let want = fresh_rows(&bead, &small, 1.0, true);
        assert_eq!(want.len(), 1);
        for b in 0..2 {
            assert_eq!(canon(rep.bead(b).unwrap()), want);
            let v = rep.vectors_of(b).unwrap();
            assert_eq!(v.len(), 1);
            assert!((v[0][0].abs() - 0.2).abs() <= 1e-12);
        }
        assert!(!rep.needs_rebuild(&xyz));
    }

    #[test]
    fn update_bead_after_set_cell_refilters_every_bead() {
        let big = Cell::ortho(20.0, 20.0, 20.0).unwrap();
        let small = Cell::ortho(10.0, 10.0, 10.0).unwrap();
        let bead = [[0.1, 5.0, 5.0], [9.9, 5.0, 5.0]];
        let xyz: Vec<[f64; 3]> = bead.iter().chain(bead.iter()).copied().collect();
        let mut rep = ReplicaList::build(&xyz, 2, big, 1.0, 0.2, true).unwrap();
        rep.set_cell(small);
        let want = fresh_rows(&bead, &small, 1.0, true);
        assert_eq!(canon(rep.update_bead(0, &bead).unwrap()), want);
        assert_eq!(canon(rep.bead(1).unwrap()), want);
    }

    #[test]
    fn set_sorted_after_a_build_is_honoured_by_filter_all() {
        let cell = Cell::ortho(12.0, 12.0, 12.0).unwrap();
        let mut state = 3_u64;
        let mut next = || -> f64 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 11) as f64 / (1u64 << 53) as f64 * 12.0
        };
        let bead: Vec<[f64; 3]> = (0..50).map(|_| [next(), next(), next()]).collect();
        let xyz: Vec<[f64; 3]> = bead.iter().chain(bead.iter()).copied().collect();
        let mut rep = ReplicaList::build(&xyz, 2, cell, 3.0, 0.4, false).unwrap();
        rep.set_sorted(true);
        rep.filter_all().unwrap();
        assert_eq!(rep.builds(), 2);
        let c = rep.bead(0).unwrap();
        assert!((1..c.len())
            .all(|q| { (c.i[q - 1], c.j[q - 1], c.shift[q - 1]) <= (c.i[q], c.j[q], c.shift[q]) }));
        assert_eq!(canon(c), fresh_rows(&bead, &cell, 3.0, false));
    }

    #[test]
    fn filter_all_after_a_small_strain_reuses_and_vectors_follow_the_rows() {
        let cell0 = Cell::ortho(14.0, 14.0, 14.0).unwrap();
        let cell1 = Cell::from_vectors(
            [14.02, 0.0, 0.0],
            [0.05, 13.99, 0.0],
            [0.0, 0.03, 14.01],
            [0.0; 3],
        )
        .unwrap();
        let mut state = 9_u64;
        let mut next = || -> f64 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 11) as f64 / (1u64 << 53) as f64 * 14.0
        };
        let bead: Vec<[f64; 3]> = (0..60).map(|_| [next(), next(), next()]).collect();
        let xyz: Vec<[f64; 3]> = bead.iter().chain(bead.iter()).copied().collect();
        let mut rep = ReplicaList::build(&xyz, 2, cell0, 3.0, 0.8, true).unwrap();
        rep.set_cell(cell1);
        assert!(!rep.needs_rebuild(&xyz));
        let stale = rep.vectors_of(0).unwrap();
        assert_eq!(stale.len(), rep.bead(0).unwrap().len());
        rep.filter_all().unwrap();
        assert_eq!(rep.builds(), 1);
        assert_eq!(
            canon(rep.bead(0).unwrap()),
            fresh_rows(&bead, &cell1, 3.0, true)
        );
        let c = rep.bead(1).unwrap();
        let v = rep.vectors_of(1).unwrap();
        for t in 0..c.len() {
            let s = cell1.lattice_shift(c.shift[t][0], c.shift[t][1], c.shift[t][2]);
            let (p, q) = (bead[c.i[t] as usize], bead[c.j[t] as usize]);
            assert_eq!(
                v[t],
                [q[0] + s[0] - p[0], q[1] + s[1] - p[1], q[2] + s[2] - p[2]]
            );
        }
    }

    #[test]
    fn npt_like_strain_sequence_matches_brute_force_for_every_bead() {
        let (cutoff, skin_width, beads, atoms) = (2.4, 0.9, 3, 40);
        for seed in [5_u64, 17] {
            for half in [true, false] {
                let mut state = seed;
                let mut next = move || -> f64 {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    (state >> 11) as f64 / (1u64 << 53) as f64
                };
                let mut par = [9.0, 8.5, 9.5, 1.5, -1.0, 2.0];
                let build = |par: &[f64; 6]| {
                    Cell::from_vectors(
                        [par[0], 0.0, 0.0],
                        [par[3], par[1], 0.0],
                        [par[4], par[5], par[2]],
                        [0.0; 3],
                    )
                    .unwrap()
                };
                let mut cell = build(&par);
                let mut xyz = vec![[0.0; 3]; beads * atoms];
                for a in 0..atoms {
                    let c = cell.cartesian([next(), next(), next()]);
                    for b in 0..beads {
                        xyz[b * atoms + a] = [
                            c[0] + (next() - 0.5) * 0.3,
                            c[1] + (next() - 0.5) * 0.3,
                            c[2] + (next() - 0.5) * 0.3,
                        ];
                    }
                }
                let mut rep =
                    ReplicaList::build(&xyz, beads, cell, cutoff, skin_width, half).unwrap();
                let frames = 200;
                for _ in 1..frames {
                    let old = cell;
                    for e in par.iter_mut().take(3) {
                        *e *= 1.0 + (next() - 0.5) * 0.03;
                    }
                    for e in par.iter_mut().skip(3) {
                        *e += (next() - 0.5) * 0.2;
                    }
                    cell = build(&par);
                    let (h1, hinv0) = (cell.h(), old.hinv());
                    for p in xyz.iter_mut() {
                        let s = [
                            hinv0[0][0] * p[0] + hinv0[1][0] * p[1] + hinv0[2][0] * p[2],
                            hinv0[0][1] * p[0] + hinv0[1][1] * p[1] + hinv0[2][1] * p[2],
                            hinv0[0][2] * p[0] + hinv0[1][2] * p[1] + hinv0[2][2] * p[2],
                        ];
                        *p = [
                            h1[0][0] * s[0]
                                + h1[1][0] * s[1]
                                + h1[2][0] * s[2]
                                + (next() - 0.5) * 0.03,
                            h1[0][1] * s[0]
                                + h1[1][1] * s[1]
                                + h1[2][1] * s[2]
                                + (next() - 0.5) * 0.03,
                            h1[0][2] * s[0]
                                + h1[1][2] * s[1]
                                + h1[2][2] * s[2]
                                + (next() - 0.5) * 0.03,
                        ];
                    }
                    for a in 0..atoms {
                        if next() < 0.1 {
                            let n = [
                                (next() * 3.0).floor() as i32 - 1,
                                0,
                                (next() * 3.0).floor() as i32 - 1,
                            ];
                            let t = cell.lattice_shift(n[0], n[1], n[2]);
                            for b in 0..beads {
                                let p = &mut xyz[b * atoms + a];
                                *p = [p[0] + t[0], p[1] + t[1], p[2] + t[2]];
                            }
                        }
                    }
                    rep.set_cell(cell);
                    rep.update(&xyz).unwrap();
                    for b in 0..beads {
                        let bead = &xyz[b * atoms..(b + 1) * atoms];
                        assert_eq!(
                            canon(rep.bead(b).unwrap()),
                            fresh_rows(bead, &cell, cutoff, half)
                        );
                    }
                }
                assert_eq!(rep.builds() + rep.reuses(), frames as u64);
                assert!(rep.builds() >= 3, "strain never spent the skin");
                assert!(
                    rep.reuses() * 4 >= frames as u64,
                    "rebuilt on almost every frame"
                );
            }
        }
    }

    #[test]
    fn isotropic_strain_of_a_ring_list_rebuilds_at_the_skin_threshold() {
        let (cutoff, skin_width, beads, atoms) = (2.0, 0.8, 2, 60);
        let cell0 =
            Cell::from_vectors([9.0, 0.0, 0.0], [1.5, 8.0, 0.0], [-1.0, 2.0, 7.5], [0.0; 3])
                .unwrap();
        let mut state = 0xface_u64;
        let mut next = || -> f64 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut xyz = vec![[0.0; 3]; beads * atoms];
        for a in 0..atoms {
            let c = cell0.cartesian([next(), next(), next()]);
            let d = [
                (next() - 0.5) * 0.5,
                (next() - 0.5) * 0.5,
                (next() - 0.5) * 0.5,
            ];
            xyz[a] = [c[0] + d[0], c[1] + d[1], c[2] + d[2]];
            xyz[atoms + a] = [c[0] - d[0], c[1] - d[1], c[2] - d[2]];
        }
        let edge = skin_width / (cutoff + skin_width);
        for (scale, rebuilds) in [(0.5, false), (0.97, false), (1.03, true), (1.5, true)] {
            for sign in [1.0, -1.0] {
                let f = 1.0 + sign * scale * edge;
                let h = cell0.h();
                let cell = Cell::from_vectors(
                    [h[0][0] * f, h[0][1] * f, h[0][2] * f],
                    [h[1][0] * f, h[1][1] * f, h[1][2] * f],
                    [h[2][0] * f, h[2][1] * f, h[2][2] * f],
                    [0.0; 3],
                )
                .unwrap();
                let scaled: Vec<[f64; 3]> =
                    xyz.iter().map(|p| [p[0] * f, p[1] * f, p[2] * f]).collect();
                let mut rep =
                    ReplicaList::build(&xyz, beads, cell0, cutoff, skin_width, true).unwrap();
                rep.set_cell(cell);
                assert_eq!(
                    rep.needs_rebuild(&scaled),
                    rebuilds,
                    "scale {scale} sign {sign}"
                );
                rep.update(&scaled).unwrap();
                assert_eq!(rep.builds(), if rebuilds { 2 } else { 1 });
                for b in 0..beads {
                    let bead = &scaled[b * atoms..(b + 1) * atoms];
                    assert_eq!(
                        canon(rep.bead(b).unwrap()),
                        fresh_rows(bead, &cell, cutoff, true)
                    );
                }
            }
        }
    }

    #[test]
    fn repeated_filter_all_stays_cached_until_cell_sort_or_bead_changes() {
        let big = Cell::ortho(20.0, 20.0, 20.0).unwrap();
        let small = Cell::ortho(10.0, 10.0, 10.0).unwrap();
        let bead = [[0.1, 5.0, 5.0], [9.9, 5.0, 5.0]];
        let xyz: Vec<[f64; 3]> = bead.iter().chain(bead.iter()).copied().collect();
        let mut rep = ReplicaList::build(&xyz, 2, big, 1.0, 0.2, true).unwrap();
        rep.filter_all().unwrap();
        rep.filter_all().unwrap();
        assert_eq!(rep.builds(), 1);
        assert!(rep.bead(0).unwrap().is_empty());

        rep.set_cell(small);
        rep.filter_all().unwrap();
        assert_eq!(rep.builds(), 2);
        let want = fresh_rows(&bead, &small, 1.0, true);
        assert_eq!(want.len(), 1);
        assert_eq!(canon(rep.bead(0).unwrap()), want);
        assert_eq!(canon(rep.bead(1).unwrap()), want);
        rep.filter_all().unwrap();
        assert_eq!(rep.builds(), 2);
        assert_eq!(canon(rep.bead(0).unwrap()), want);

        rep.set_sorted(true);
        rep.filter_all().unwrap();
        assert_eq!(rep.builds(), 3);
        let sorted_rows = canon(rep.bead(0).unwrap());
        assert_eq!(sorted_rows, want);
        rep.filter_all().unwrap();
        assert_eq!(rep.builds(), 3);
        assert_eq!(canon(rep.bead(0).unwrap()), sorted_rows);

        let moved = [[0.15, 5.0, 5.0], [9.85, 5.0, 5.0]];
        rep.update_bead(0, &moved).unwrap();
        rep.filter_all().unwrap();
        assert_eq!(
            canon(rep.bead(0).unwrap()),
            fresh_rows(&moved, &small, 1.0, true)
        );
        assert_eq!(canon(rep.bead(1).unwrap()), want);
    }

    #[test]
    fn skew_replica_candidates_cover_the_actual_bead_shift() {
        let cell = Cell::from_vectors(
            [0.0, 8.0, 0.0],
            [-1.0, 64.0, 0.0],
            [0.0, 0.0, 8.0],
            [0.0; 3],
        )
        .unwrap();
        let d = [-0.125, 8.0, 0.0];
        let m = [0.125, -8.0, 0.0];
        let q = [-0.125, 8.0625, 0.0];
        let cutoff = 0.125;
        let xyz = [[0.0; 3], q, d, q, m, q];
        assert_eq!(cell.displacement([0.0; 3], d), d);
        assert_eq!(cell.dist2_euclidean([0.0; 3], d), 1.0 / 64.0);
        let list = ReplicaList::build(&xyz, 3, cell, cutoff, 0.0, true).unwrap();
        let mut direct = PairColumns::default();
        pairs_within_columns(&xyz[2..4], &cell, cutoff, None, None, true, &mut direct).unwrap();
        assert_eq!(canon(&direct), vec![(0, 1, [0, 0, 0])]);
        assert_eq!(canon(list.bead(1).unwrap()), canon(&direct));
    }

    // Compare full directed rows (including every periodic image), not just atom IDs.
    fn directed(c: &PairColumns) -> Vec<(i32, i32, [i32; 3])> {
        let mut a: Vec<_> = (0..c.len()).map(|k| (c.i[k], c.j[k], c.shift[k])).collect();
        a.sort_unstable();
        a
    }

    fn check_direct(rep: &ReplicaList, xyz: &[[f64; 3]], cell: &Cell, cutoff: f64, half: bool) {
        let atoms = rep.atoms();
        for b in 0..rep.beads() {
            let mut out = PairColumns::default();
            pairs_within_columns(
                &xyz[b * atoms..(b + 1) * atoms],
                cell,
                cutoff,
                None,
                None,
                half,
                &mut out,
            )
            .unwrap();
            if half {
                assert_eq!(canon(rep.bead(b).unwrap()), canon(&out), "bead {b}");
            } else {
                assert_eq!(directed(rep.bead(b).unwrap()), directed(&out), "bead {b}");
            }
        }
    }

    #[test]
    fn localized_owner_keeps_skew_witness_and_multiple_images() {
        let skew = Cell::from_vectors(
            [0.0, 8.0, 0.0],
            [-1.0, 64.0, 0.0],
            [0.0, 0.0, 8.0],
            [0.0; 3],
        )
        .unwrap();
        let xyz = [
            [0.0; 3],
            [-0.125, 8.0625, 0.0],
            [-0.125, 8.0, 0.0],
            [-0.125, 8.0625, 0.0],
            [0.125, -8.0, 0.0],
            [-0.125, 8.0625, 0.0],
        ];
        for half in [false, true] {
            let list = ReplicaList::build_with_mode(
                &xyz,
                3,
                skew,
                0.125,
                0.0,
                half,
                ReachMode::ForceOwner,
            )
            .unwrap();
            check_direct(&list, &xyz, &skew, 0.125, half);
            let cell = Cell::ortho(2.0, 3.0, 4.0).unwrap();
            let points = [
                [0.1, 0.2, 0.3],
                [1.0, 1.5, 3.0],
                [2.1, 0.2, 0.3],
                [1.0, -1.5, 3.0],
                [-1.9, 0.2, 0.3],
                [1.0, 1.5, 7.0],
            ];
            let mut list = ReplicaList::build_with_mode(
                &points,
                3,
                cell,
                3.25,
                0.35,
                half,
                ReachMode::ForceOwner,
            )
            .unwrap();
            check_direct(&list, &points, &cell, 3.25, half);
            let mut next = points;
            next[1][0] += 0.05;
            next[2][1] += 0.04;
            list.update(&next).unwrap();
            assert!(list.last_reused());
            check_direct(&list, &next, &cell, 3.25, half);
            // Strain at fixed fractional coords, still in the skin.
            let cell2 = Cell::ortho(2.02, 3.03, 4.04).unwrap();
            for p in &mut next {
                for x in p {
                    *x *= 1.01;
                }
            }
            list.update_in(cell2, &next).unwrap();
            check_direct(&list, &next, &cell2, 3.25, half);
        }
    }

    #[test]
    fn localized_native_parity_for_repeatable_random_cells() {
        let mut state = 0x815c_2713_a184_3ee9_u64;
        let mut rng = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        for case in 0..36 {
            let c = if case % 3 == 0 {
                Cell::ortho(9.0, 8.0, 7.0).unwrap()
            } else if case % 3 == 1 {
                Cell::from_vectors([9.0, 0.0, 0.0], [3.2, 8.0, 0.0], [1.1, -2.2, 7.0], [0.0; 3])
                    .unwrap()
            } else {
                Cell::from_vectors([0.0, 9.0, 0.0], [-8.0, 3.2, 0.0], [2.2, 1.1, 7.0], [0.0; 3])
                    .unwrap()
            };
            let atoms = 9 + case % 4;
            let beads = 3 + case % 3;
            let base: Vec<_> = (0..atoms)
                .map(|_| c.cartesian([rng(), rng(), rng()]))
                .collect();
            let mut xyz = Vec::new();
            for b in 0..beads {
                for (i, p) in base.iter().enumerate() {
                    let a = if i == 0 { 1.2 } else { 0.08 };
                    let mut q = std::array::from_fn(|k| p[k] + (rng() - 0.5) * 2.0 * a);
                    if case % 2 == 0 && (i + b) % 4 == 0 {
                        let h = c.lattice_shift((b as i32) % 3 - 1, 1, -1);
                        for k in 0..3 {
                            q[k] += h[k];
                        }
                    }
                    xyz.push(q);
                }
            }
            let half = case % 2 == 0;
            let cutoff = if case % 4 == 0 { 4.6 } else { 2.1 };
            let skin = 0.5;
            let mode = if case % 2 == 0 {
                ReachMode::Localized
            } else {
                ReachMode::ForceOwner
            };
            let mut rep =
                ReplicaList::build_with_mode(&xyz, beads, c, cutoff, skin, half, mode).unwrap();
            check_direct(&rep, &xyz, &c, cutoff, half);
            for (i, p) in xyz.iter_mut().enumerate() {
                p[i % 3] += 0.025;
            }
            rep.update(&xyz).unwrap();
            check_direct(&rep, &xyz, &c, cutoff, half);
        }
    }

    #[test]
    fn conservative_pair_rejection_never_drops_exact_boundary_or_inner_ulps() {
        let c = Cell::ortho(10.0, 10.0, 10.0).unwrap();
        let r = 1.0_f64;
        assert!(!definitely_outside(
            &c,
            [0.0; 3],
            [r.next_down(), 0.0, 0.0],
            [0; 3],
            r
        ));
        assert!(!definitely_outside(&c, [0.0; 3], [r, 0.0, 0.0], [0; 3], r));
        assert!(definitely_outside(
            &c,
            [0.0; 3],
            [1.000_000_000_1, 0.0, 0.0],
            [0; 3],
            r
        ));
        for q in [r.next_down(), r, r.next_up()] {
            let p = [[0.0; 3], [q, 0.0, 0.0], [0.0; 3], [q, 0.0, 0.0]];
            let list = ReplicaList::build_localized(&p, 2, c, r, 0.0, true).unwrap();
            check_direct(&list, &p, &c, r, true);
        }
    }

    #[test]
    fn localized_reduces_candidates_on_localized_ring_excursion() {
        let cell = Cell::ortho(24.0, 24.0, 24.0).unwrap();
        let side = 8usize;
        let atoms = side * side * side;
        let beads = 8usize;
        let mut base = Vec::with_capacity(atoms);
        for ix in 0..side {
            for iy in 0..side {
                for iz in 0..side {
                    base.push([
                        ix as f64 * 3.0 + 0.5,
                        iy as f64 * 3.0 + 0.5,
                        iz as f64 * 3.0 + 0.5,
                    ]);
                }
            }
        }
        let mut xyz = Vec::with_capacity(beads * atoms);
        for b in 0..beads {
            let sign = if b % 2 == 0 { 1.0 } else { -1.0 };
            for (i, &p) in base.iter().enumerate() {
                if i == 0 {
                    xyz.push([p[0] + 2.0 * sign, p[1], p[2]]);
                } else {
                    xyz.push([p[0] + 0.02 * sign, p[1], p[2]]);
                }
            }
        }
        let global = ReplicaList::build(&xyz, beads, cell, 3.2, 0.3, true).unwrap();
        let local = ReplicaList::build_localized(&xyz, beads, cell, 3.2, 0.3, true).unwrap();
        assert!(
            local.candidate_rows() * 5 < global.candidate_rows(),
            "localized rows {} should be much smaller than global rows {}",
            local.candidate_rows(),
            global.candidate_rows()
        );
        assert!(!local.used_union());
        assert!(global.envelope() >= global.spread() - 1e-12);
        assert!(local.envelope() > 1.9 && local.envelope() <= global.envelope());
        check_direct(&local, &xyz, &cell, 3.2, true);
    }

    #[test]
    fn signed_image_lower_and_envelope_cover_exact_dyadic_oracle() {
        use num_rational::BigRational as Q;
        fn f(x: f64) -> Q {
            Q::from_float(x).unwrap()
        }
        fn exact_sq(x: &[Q]) -> Q {
            x.iter().map(|x| x * x).sum()
        }
        let cell = Cell::from_vectors(
            [0.0, 8.0, 0.0],
            [-1.0, 64.0, 0.0],
            [1.125, 0.625, 8.0],
            [0.0; 3],
        )
        .unwrap();
        let h = cell.h();
        let mut state = 0x9f36_4da7_1b2e_514d_u64;
        let mut rand = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut rejects = 0usize;
        for case in 0..2400 {
            let s = std::array::from_fn::<_, 3, _>(|_| (rand() as i32) >> (case % 24));
            let q = std::array::from_fn::<_, 3, _>(|_| {
                ((rand() >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 16.0
            });
            let sh = cell.lattice_shift(s[0], s[1], s[2]);
            let p = std::array::from_fn::<_, 3, _>(|a| {
                q[a] + sh[a] + ((rand() >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 8.0
            });
            let exact: Vec<Q> = (0..3)
                .map(|a| f(q[a]) - f(p[a]) + (0..3).map(|j| f(h[j][a]) * f(s[j] as f64)).sum::<Q>())
                .collect();
            let direct = cell.dist2_shifted(p, q, sh).sqrt();
            let r = match case % 4 {
                0 => direct.next_down(),
                1 => direct,
                2 => direct.next_up(),
                _ => direct * 0.95,
            };
            if definitely_outside(&cell, p, q, s, r) {
                rejects += 1;
                assert!(exact_sq(&exact) > f(r) * f(r));
            }
            let c = [0.125, 0.25, -0.375];
            let w = step_wrap(&cell, c, p).unwrap();
            let shift = lattice_shift_wide(&cell, w);
            let lift = std::array::from_fn::<_, 3, _>(|a| p[a] - shift[a]);
            let t = [0.0625, -0.125, 0.375];
            let rad = consistent_radius(&cell, c, p, w, lift, t).unwrap();
            let actual: Vec<Q> = (0..3).map(|a| f(lift[a]) - f(c[a]) - f(t[a])).collect();
            assert!(exact_sq(&actual) <= f(rad) * f(rad));
            #[cfg(feature = "rgsafemath")]
            {
                let ideal: Vec<Q> = (0..3)
                    .map(|a| {
                        f(p[a])
                            - f(c[a])
                            - f(t[a])
                            - (0..3)
                                .map(|j| f(h[j][a]) * Q::from_integer(w[j].into()))
                                .sum::<Q>()
                    })
                    .collect();
                assert!(exact_sq(&ideal) <= f(rad) * f(rad));
            }
        }
        assert!(rejects > 500, "{rejects}");
    }
}
