# Changelog

All notable changes to this project are documented in this file.

The format is [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Unreleased notes live in [`changelog.d/`](https://github.com/d-SEAMS/linkcell/tree/develop/changelog.d) and are assembled by [towncrier](https://towncrier.readthedocs.io/).

#skip_lint_start

<!-- towncrier release notes start -->

## [0.12.0] - 2027-01-01

### Changed

- All builds use rgsafemath-core for pair distances and directed rounding of replica bounds. Cargo resolves minimage and rgsafemath-core from the registry.
- CMake, Meson and the wheel builds use the published geometry crates in Cargo.lock. Configuring a consumer leaves the lock file unchanged.


## [0.11.0] - 2026-12-31

### Changed

- Replace the `f64::powf(0.25)` heuristic in `default_edge` with exact IEEE-754 `.sqrt().sqrt()` and enforce `disallowed-methods` in `clippy.toml` against host `f64` elementary math in production code.
- linkcell requires minimage 0.5.0 and rgsafemath-core 0.25.

### Fixed

- The Meson and CMake builds accept every rgsafemath-core and minimage that the manifest permits.
  Earlier builds stopped when the workspace held a version outside `Cargo.lock`, such as rgsafemath 0.20.6 beside linkcell 0.10.0.


## [0.10.0] - 2026-12-28

Version 0.9.1 was never published. Its changes are part of this release.

### Added

- `Error::UndecidedImage` (`the nearest image is undecided`) is the error of `knearest_brute` and `ReplicaList` in a cell so slanted, or for points so many cells apart, that rounding leaves the nearest image of two points open. They returned a distance before, which could belong to another image.
- `Error::Minimage` (`minimage returned an error unknown to linkcell`) reports a minimage error that this release does not know.
- `RowGrid::for_rows_by_index` and `try_for_rows_by_index`, `rows_by_index` of `lc_row_ops`, and `linkcell::RowGrid::for_rows_by_index` in C++ visit the entries of `for_rows` with each row in ascending order of neighbour index, then of shift. `for_rows` and `rows` keep their order. `LC_ABI_MINOR` is 3; a library before it has a null `rows_by_index`.

### Changed

- **Breaking in Rust:** `linkcell::Cell` is `minimage::Cell` of minimage 0.4, which Rust takes for another type than that of minimage 0.3. A program that hands linkcell a `minimage::Cell` of its own has to move to minimage 0.4 with it. A cause of failure that a later minimage adds is `Error::Minimage`, so it no longer stops the build of linkcell. Versions 0.7.0 to 0.9.0 do not build with the minimage of this release; they ask for 0.3, so Cargo keeps them on 0.3.6.
- A periodic cutoff search (`pairs_within`, `pairs_within_csr`, `RowGrid`, `partition`, and their C, C++ and Python calls) of a slab, a rod or any cell with an axis shorter than the cutoff no longer cuts the other axes into bins as short as that axis. A pair list of such a cell takes about half the time. The pairs stay the same. The rows of such a cell come in another order than before, a distance can differ in its last bits, and `partition` has fewer, larger bins. Other cells keep their rows, their order, and their bits.
- A search with an open axis (`pairs_open`, `pairs_within_pbc`, `pairs_within_csr`, `RowGrid`, and their C calls) tests several atoms at a time, leaves out the bins past the cutoff by the box of their atoms, and splits across threads. The rows, their order, and the bits of every distance stay the same. `RowGrid` keeps up to 65,536 runs of bins between visits on such a cell too.
- The default build requires minimage 0.4.0 and rgsafemath-core 0.20, keeping a single copy of each crate across downstream projects.
- Localized replica lists (`ReplicaList::build_localized`) compute consistent per-atom reach envelopes and delegate exact affine-norm pair exclusion and outward rounding to `rgsafemath-core` under the `rgsafemath` feature.
- `RowGrid` and `lc_row_ops` walk the rows of a periodic cell faster, most of all in a cell shorter than twice the cutoff. The rows, their order, and the bits of every distance stay the same. In a cell a few cutoffs wide the grid keeps up to 65,536 runs of images between visits.
- `pairs_within_csr` and `lc_pairs_within_csr` put the columns of a row in order without comparing them, in time in proportion to its length. A search with some 200 neighbours per atom takes some 60 % less time in a periodic cell and 40 % less with open axes. The rows and the bits of every distance stay the same.
- `pairs_within_csr` and its C, C++ and Python calls take 10 to 30% less time for up to 4,096 atoms with more than 24 neighbours each. Such a row is put in order through a table with one place for each atom, which takes up to 32 KB for each thread. The rows and the bits of every distance stay the same.
- `lc_pairs_within_pbc` and the C++ `pairs_within_pbc` write the pairs of a fully periodic cell straight from the search, on every thread. They copied each row twice on one thread. 100,000 atoms at 6 Å take less than a tenth of the time on 8 threads and about a third on one, with less than half the memory. The rows, their order and the bits of every distance stay the same.
- With `lc_set_threads(n)` above one, a short cutoff search from C or C++ runs on the calling thread and no longer wakes the pool, and a longer one enters the pool once instead of twice. On eight threads the pair list of 16 to 64 atoms at 6 Å takes 45 to 88% less time, and short calls from several host threads no longer wait for each other. In every language the choice now counts the atoms beside the pairs: a search of 400 atoms with few pairs splits across threads, and one of 64 atoms with 2,500 pairs no longer does. The rows, their order, and their bits stay the same.
- `pairs_within_csr` and its C, C++ and Python calls are faster on x86_64 in a small periodic cell. Candidates that a boundary moves on the source side were tested one at a time and are now tested eight (AVX-512) or four (AVX2) at a time. On one AVX-512 core the rows of 16 to 80 atoms at 6 Å take 27 to 36% less time. The rows and the bits of every distance stay the same.

### Fixed

- `linkcell::gpu::available()`, `lc_gpu_available()`, and `linkcell.gpu_available()` now ask the CUDA runtime for the visible device count and return false (0 in C) when no CUDA device is visible, including when `CUDA_VISIBLE_DEVICES` excludes every device. Before, they were true as soon as the CUDA runtime and NVRTC loaded, so `lc_gpu_workspace_new()` returned a workspace whose first search failed to allocate device memory and `lc_gpu_curve_split()` returned 1 instead of 2. Without a visible device, `lc_gpu_workspace_new()` returns null, `lc_gpu_curve_split()` returns 2, and the other C and C++ device calls fail with `no CUDA device, or the CUDA driver or nvrtc is not loaded`.
- The image shifts of the C calls, of `linkcell.hpp` and of the Python module count the cell vectors that the caller gives, as `linkcell.h` promises. In a cell with a negative edge whose off-diagonal entries are zero or below about 1e-12 of its size, such as `diag(-10, 10, 10)`, they had the wrong sign on that axis, so `r_j - r_i + S H` was not the separation of the pair. Pairs and distances were right. In Rust every shift fits `Cell::lattice_shift`, which counts the edge of such a `Cell` as positive, and that stays so. It did not hold for a cell with a negative edge that is slanted only along an open axis, and does now. Update linkcell and minimage together: this change and minimage 0.4.0 belong to each other. Both count along the caller's edges, so linkcell's shifts go to `minimage_filter_shifted` in C and `minimage.filter_shifted` in Python as they are. With only one of the two updated, that filter drops the pairs across a negative edge without an error. The CMake package refuses an older minimage in the same project, and in Python a search in such a cell warns once when an older one is imported. `pip install 'linkcell[minimage]'` installs one that fits. pkg-config and Meson do not check it, so a program that uses both asks for `minimage >= 0.4.0` itself. A program that turned these shifts itself has to stop doing so. Cells with positive edges and slanted cells are not affected.
- A call that only asks for the number of pairs (null buffers in `lc_pairs_within`, `lc_pairs_within_rows` and `lc_pairs_within_pbc`, and `pairs_within_count`) no longer takes memory that grows with that number: 67 million pairs of 4 atoms peak at 40 MB where they took 708 MB. A C count of more pairs than fit in 32 MiB, and more than 512 for each point in the half list, is not kept for the fill that follows, which then searches again. Smaller counts are kept as before.
- A cutoff search with one open axis (`pairs_within_pbc`, `RowGrid`, and their C, C++ and Python calls) of a very slanted cell no longer takes memory and time that grow with the slant, and is no longer refused from a slant of about 200. The two periodic vectors are replaced by short vectors of the same plane, the open axis stays as it is, and every shift is reported in the vectors given. With every axis periodic, a cell near a slant of 1e6 is searched when the shifts within reach fit in 32 bits, where about half of such cells were refused, and distances no longer lose digits to the rounding of long vectors. A shift that does not fit in 32 bits is `Error::Overflow` and no longer `periodic image count exceeds 2^24`. An open search checks its image count before it stores the bins. Cells of ordinary tilt keep their rows, their order, and their bits.
- When the system refuses the threads of the default pool, a search that needs them returns `Error::NoThreads`, and from C a nonzero code with `the threads of the pool cannot start` or `LC_STATUS_NO_THREADS` (11). It ended the process before. Short cutoff searches start no pool and still run, `lc_set_threads(1)` runs any search without one, and a k-nearest search with an OpenMP team of its own (8,192 points or more and no mask), partitions, `lc_for_slabs`, `lc_team_run` and a width chosen with `lc_set_threads` go on with one thread.
- The Pages workflow gives `pages: write` and `id-token: write` to the deploy job alone.
  The build job keeps read access.
- The changelog links its fragment folder on GitHub, so the link names a page.
- The Rust API reference now uses the same statistics, citation links and sentence layout switch as the manual. Redirects and local Cargo documentation do not send page views.

- A cutoff search with one or two periodic axes no longer takes minutes when few atoms spread over many bins, and no longer stores a partner list for each bin. It compared every bin with every other bin: 252 atoms in 57,000 bins took over a minute, and now take milliseconds. The partner bins of such a cell are now one table of offsets for all bins, built from the images that come near the atoms, which also makes films of a very slanted cell as fast as those of its short cell. The rows, their order and their bits do not change.
- A periodic cutoff search (`pairs_within`, `pairs_within_csr`, `RowGrid`, and their C, C++ and Python calls) of a very slanted cell no longer takes memory and time that grow with the slant, and no longer stops with `periodic image count exceeds 2^24`. A cell whose volume is at least 8 times the product of its face widths is searched in the short vectors of the same lattice, and every shift is reported in the vectors given. The rows of such a cell come in another order than before, and a distance can differ in its last bits. Other cells keep their rows, their order, and their bits.
- A replica list measures its bead spread with the Euclidean nearest image.
  On a skewed cell the fractional wrap can be far longer than that image.
- An undecided nearest image from minimage becomes `Error::UndecidedImage`.
  A minimage error added after 0.4.0 becomes `Error::Minimage`.
  The cell walk keeps the finite distance of the candidate minimage found.
  `knearest_brute` and `ReplicaList` return `Error::UndecidedImage`.
  A row grid keeps that candidate and returns success.
  `Error::UndecidedImage` maps to `LC_STATUS_UNDECIDED` (10).
- `open_dist2_many` and `open_pair_distances` follow `LINKCELL_SIMD`: only the AVX-512 path runs the rgsafemath-core kernels. `dist2_many` and `wrap_many` are minimage's again, so a forced `MINIMAGE_SIMD` path, a difference of many boxes and a nearly orthorhombic cell store the bits of the single-pair calls.
- The k-nearest team reads the OpenMP runtime the process loaded first.
  That runtime is the first libgomp or libomp on the loader's list,
  including a hashed name such as `libgomp-<hash>.so.1.0.0`.
  The cdylib probe builds the shared library of this crate and loads it.
  A second runtime in that library does not set the team size.
- The cdylib path check looks under `CARGO_BUILD_TARGET`.
- The C host test reads only the NEEDED entries from `readelf -d`. An rpath through a checkout named linkcell no longer fails that test.

## [0.9.0] - 2026-12-24

### Changed

- A buffer that does not fit in memory is `Error::OutOfMemory` (`a buffer of the search does not fit in memory`), and a row grid returns `LC_STATUS_OUT_OF_MEMORY` (9) for it. It was `Error::TooManyImages`, which now stands for the geometry alone. `Error` is marked `non_exhaustive`: a `match` on it needs a `_` arm, and later causes no longer break a caller.

### Security

- The `request` feature uses capnp 0.27, so a dependency graph with linkcell in it no longer holds a version named by RUSTSEC-2025-0143. linkcell called the function of that advisory only in the code generated for `neighbor.capnp`, with the words the schema compiler wrote.


## [0.8.9] - 2026-12-24

### Added

- The Cargo feature `cpp` compiles `src/error.cpp`, the key function of `linkcell::Error`, into the library. A C++ program can then link the static archive that Cargo builds; without the feature the link of a program that includes `linkcell.hpp` fails on that class.
- The manual links to its public dashboard, usage figures and citations and lets readers display one sentence per line.

### Changed

- linkcell requires minimage 0.3.6. With the feature `minimage-capi` the library exports the repaired `minimage_filter_shifted`, which ended the program for a cell shift of -2^31 in a box that is not orthorhombic. The mesh stores `+0` for the fraction of a coordinate of `-0` on every SIMD path and architecture; since minimage 0.3.4 `Cell::fractional` keeps `-0` on x86-64 only.

### Fixed

- A search changes no setting of the process's allocator. On glibc the first one switched off memory mappings and the return of freed memory for the whole program (`mallopt` with `M_MMAP_MAX` 0 and `M_TRIM_THRESHOLD` -1), so the program kept the memory of every array it freed. The crate keeps its own hit buffers from search to search instead, up to 64 MB, and a repeated search takes as long as before, into the caller's memory or into new memory. An array above 32 MiB is the exception: glibc maps it at every call and returns it when it is freed, so `pairs_within` with 5.2 million rows (100,000 atoms) takes 65 ms instead of 41 ms on one AVX-512 thread. For such a list pass the last result to `pairs_within_into` or `pairs_within_columns`, or set `MALLOC_TRIM_THRESHOLD_=-1` and `MALLOC_MMAP_MAX_=0` in the environment of the program, which brings the old behaviour back.
- The k-nearest thread team works on musl. musl has no `pthread_attr_setaffinity_np`, and a compiler that only warns about a missing declaration let the region compile, so the library named a function that does not exist. A bound worker now gets its place there right after it is created.
- `pairs_within_csr` and `lc_pairs_within_csr` sort a row of `m` entries in `m log m` steps, and in one pass when it holds more entries than there are points. Such a row meets one partner through many images, as a cutoff of many widths gives. It took a quarter of `m^2` steps.
- `pairs_within_csr`, `lc_pairs_within_csr`, and the rows of a `RowGrid` pass over the empty bins of a cutoff that spans many bins, instead of testing each. Four points in a cell of edges 1000, 1, 1 at cutoff 210 take 0.15 s on one thread; they took 11.5 s.
- `pairs_within_into` writes into the memory of the caller's vector on every SIMD path and thread count. Without AVX-512, and on several threads, each call replaced it with a new allocation. With a mask, `pairs_within` on several threads reserves rows for the active points; it reserved them for all points.


## [0.8.8] - 2026-12-23

### Fixed

- The crate compiles for targets that are neither x86-64 nor AArch64, such as RISC-V, POWER and WebAssembly. Every search takes the scalar path there. The module of the AVX2 and NEON pair tiles was compiled on every target and imported a type that exists only on those two.


## [0.8.7] - 2026-12-19

### Changed

- Pinned `packaging/linkcell-headers.wrap` revision to `v0.8.7` to match the release tag, and pinned CI workflow checks (`isa-audit` commit and staged-recipes conda install check).

### Fixed

- Removed remaining production `unwrap`/`expect` calls across `src/` and the C API (`src/capi.rs`, `src/vesin_abi.rs`, `src/knearest.rs`, `src/knn_fused.rs`, `src/pair_rows.rs`, `src/pairs.rs`, `src/place.rs`).
- Fixed PyO3 `CastIntoError` conversion in Python bindings, `row_clip` filtering in `src/pair_rows.rs`, and regenerated `include/linkcell.h`.
- Hardened overflow, bounds, non-finite coordinate/distance, OpenMP share/span, CSR, GPU, skin, partition, build-script, and DLPack guards across the Rust core, C/C++ headers, GPU/Kokkos backends, and Python bindings.


## [0.8.6] - 2026-12-17

### Added

- A periodic row walk can skip bins that cannot cut an axis-aligned box passed into that call. The box is an argument of `lc_row_point_clip`, `lc_row_point_within_clip`, `lc_row_point_shell_clip`, and the matching C++ overloads of `for_point`, `for_point_within`, and `for_point_shell`. It is copied for the call and not stored on the thread, so a later cutoff CSR on the same thread matches a fresh thread. A null or NaN bound, and a grid that is not fully periodic, walk every bin.

### Fixed

- A host can rebuild a periodic row grid in a thread-local destructor when using the default or an explicitly selected Rayon pool.
- A search that runs while its thread is being torn down, after the thread-local used by `on_caller` or the pool width has been destroyed, runs on the caller with one thread. SIMD selection reads its test override with `try_with` and otherwise uses `LINKCELL_SIMD` or the native path. It no longer panics or reports an internal error with no message.
- A vesin error raised while its thread is being torn down, after the thread-local that holds the error text has been destroyed, returns a static message instead of panicking across the C boundary.
- Precompile Cargo test binaries before Meson starts the `cargo-tests` timer (with `OMP_NUM_THREADS=2`), append rather than overwrite `LD_LIBRARY_PATH`/`DYLD_LIBRARY_PATH` in `tests/exception_typeinfo.rs`, and add TurtleTech standards configuration (`.editorconfig`, `SECURITY.md`, `cog.toml`, `deny.toml`, `rustfmt.toml`, explicit workflow permissions).


## [0.8.2] - 2026-12-08

### Documentation

- Migrated documentation to Org-mode Sphinx and removed `myst-parser`.
## [0.8.1] - 2026-12-04

### Fixed

- A host can rebuild a periodic row grid in a thread-local destructor when using the default or an explicitly selected Rayon pool.


## [0.8.0] - 2026-12-02

### Added

- Read individual RowGrid rows at any positive radius up to the grid cutoff. Periodic rows restrict the search stencil without rebuilding the index and preserve image shifts.
- Read periodic image rows between two radii with a single callback per image in the shell.

### Changed

- Prune empty bins and bins beyond a point's radius in periodic per-point row queries.

### Fixed

- A balance that scales to 2^64 or beyond returns `Error::BadPartition` instead of saturating the cast.
- An all-periodic device kind other than 0, 1, or 2 returns `Error::UnknownDevice` (`unknown or unsupported all-periodic device kind`) instead of `Error::Device`, which remains the missing-`libvesin` failure.
- An infinite value in the open-cell `floor_i32` quotient returns `Error::Overflow`. NaN still returns `Error::NonFinite`.
- Return `Error::Overflow` from `replicate_graph` when a replicated neighbour index does not fit in `u32`.
- Validate `CellGraph` (including `copies == 1` and CSR offset/length invariants) in `replicate_graph`, and guard the `n * k` distance buffer allocation in the 3-argument `linkcell::Neighbours` C++ constructor against `std::size_t` wraparound.
- `scripts/prove-published-install.sh` pins `RECIPE_COMMIT` to the `0.7.0` staged-recipes commit (`3b7e6931`).


## [0.7.0] - 2026-11-29

### Added

- Added an N-dimensional neighbour index API with mixed periodic/open
  axes: Rust `VpTreeIndex` over row-major `f64` buffers, radius and k-nearest
  queries, all-pairs-within-radius, and deterministic DBSCAN labels/core flags.
- Added a C ABI for the N-dimensional index lifecycle and queries
  (`lc_nd_build`, `lc_nd_free`, `lc_nd_knn`, `lc_nd_within`,
  `lc_nd_pairs_within`, `lc_nd_dbscan`).
- Added the N-dimensional metric shim module (`src/nd/metric.rs`) that centralizes
  distance and lower-bound logic behind one trait for future replacement by
  upstream minimage N-dimensional metrics.
- Notable API surface change: public `linkcell::Error` gained
  `BadDimensions`, `BadPeriod`, `IndexOutOfRange`, `BadNdRadius`,
  `BadNdEps`, `BadNdMinPts`, and `DistanceOverflow` for N-dimensional
  validation, a zero `min_pts`, and a distance that overflows binary64.
  `BadNdMinPts` is `min_pts must be at least 1`. `DistanceOverflow` is
  `distance overflowed`, which is not `Overflow` (`n * k overflows`).
  `BadCutoff` now reads `cutoff must be finite and strictly positive`
  (previously `cutoff must be finite and positive`).
  This is recorded as a semver-significant API expansion because `Error`
  is not marked `#[non_exhaustive]` in this release line.
- N-dimensional `dist2` is the binary64 nearest to the exact sum of the
  squares of the per-axis distances, ties to even. When that sum is a
  binary64 number, the result is that number. Periodic distance folds the
  difference of the IEEE remainders; it does not reflect a coordinate
  before subtracting. Queries are checked against a full scan under this
  `dist2`. Pruning adds a square-underflow floor and a periodic term
  `8 * sqrt(p) * max(4 * ulp(L_i))`, where `p` is the periodic-axis count,
  which stays positive when `4 * ulp(L)` squares to zero, plus a Higham
  relative factor.
- Add `RowGrid`: the bins of one cutoff search, kept so its rows can be read without a stored pair list.
  `RowGrid::build` bins the points for a `PbcQuery` on an orthorhombic, triclinic, open, or mixed cell, and `update` rebins in place, reusing the buffers.
  `for_rows(begin..end, half, visit)` calls `visit(&Row)` for every row entry of those points, and `for_point(i, half, visit)` for one point; `try_for_rows` and `try_for_point` take a visit that returns `ControlFlow` to stop the walk.
  A `Row` holds `i`, `j`, the shift, the vector `r_j - r_i` with the shift applied, and the squared distance.
  The entries are the rows of `pairs_within_pbc` for the same query, with the same shifts and the same bits in every distance, in bin order, and the memory of the grid grows with the points and bins, not the pairs.
  A visit takes `&self` and writes nothing in the grid, so several threads can visit disjoint ranges at once; the order inside a row does not depend on the split.
  `RowGrid::candidate_bound` is an upper bound on the full-row entries from the bin occupancy alone, for a caller that must decide whether a stored list fits in memory, and `bins` is the bin count.
  The C ABI reaches the grid through the operations of `lc_row_ops`: `build` and `update` take one size-prefixed `lc_row_build`, in which `boundary` alone decides whether a pair at the radius is a row and `skin` only widens the radius; `info` reads back what a grid was bound to; `rows` and `point` visit through an `lc_row_visit`, and `cursor` with `fill` copy the same entries into a caller buffer; `bound` and `free` complete the set.
  Every operation returns an `int32_t` status: 0, `LC_STATUS_STOPPED` when the visitor stopped a walk, a larger positive code for a geometry the call cannot serve (`LC_STATUS_TOO_MANY_CELLS` and `LC_STATUS_OVERFLOW` are a valid geometry the library cannot bin), or a negative code for misuse; `lc_last_error` holds a sentence for a person.
  An update that fails leaves the grid as it was, and one that succeeds gives it a new epoch; a cursor carries the epoch, so a read that resumes after an update, or on another grid, returns `LC_STATUS_STALE`.
  `build_request` takes the declaration as a Cap'n Proto `NeighborRequest` (cutoff, skin, cut, periodicity, box, shell, bin edge, origin, self-image exclusion) with the positions and the mask in buffers beside it; it is the Cargo feature `request`, on by default, which adds the `capnp` crate and raises the minimum Rust version to 1.81.
  The C++ header adds `linkcell::RowGrid`, `Row`, `RowQuery`, `RowInfo`, and `RowCursor`; the class goes through the operations table after checking the ABI stamp, `for_rows` and `for_point` take a closure that returns void or bool, and `fill_rows` reads into a vector from a cursor.
- Add an ABI stamp, an operations table, and a capability query to the C ABI, for a host that loads the library at run time.
  `linkcell.h` defines `LC_ABI_MAJOR`, `LC_ABI_MINOR`, and `LC_ABI_LAYOUT_REVISION`; `lc_abi_stamp` writes the library's through a pointer, and `lc_abi_compatible` says whether the library serves a host compiled against a given stamp, by major and layout revision.
  `lc_row_ops_get` fills a size-prefixed `lc_row_ops` with the row-grid operations as function pointers, a null member being an operation the library lacks, so a host resolves three symbols by name and takes the rest from the table; the library exports no other row-grid symbol.
  The `capabilities` operation fills a size-prefixed `lc_caps` with the behaviours a null member cannot express, and a call that needs one the library lacks returns `LC_STATUS_UNSUPPORTED`.
  The frozen layouts (`lc_row`, `lc_row_cursor`, `lc_cell`, `lc_abi`) are asserted in the header at compile time.
  The C++ header adds `header_abi`, `library_abi`, `abi_compatible`, and `capabilities`.
  Meson provides `linkcell-headers`, the include directory with nothing to link, and `packaging/linkcell-headers/` is the overlay for a wrap that needs no Rust toolchain; an installed CMake package provides `linkcell::headers`.
- The Meson `sanitize` option (`none` or `thread`) selects the same rebuild as `LINKCELL_SANITIZE=thread`, so a parent project can ask for it in the `default_options` of a wrap subproject.
- The ThreadSanitizer rebuild uses the active toolchain when rustup has no nightly and that toolchain's sysroot has `rust-src`, such as conda-forge's `rust` with `rust-src`, and exits with a message when neither is available.

### Changed

- N-dimensional build and queries sort with `sort_unstable`. Their keys are unique, so results are unchanged, and no stable-sort scratch buffer sits on the stack. The build and every query run on a 32 KiB thread stack in debug and release builds, for a 20 000-point duplicate set and for sets that mix duplicates with huge coordinates.
- The CSR row gather bins its points without the corners, relative coordinates, and run boxes that only the pair walk reads.
- The CSR row gather has an AVX2 kernel.
- `PbcQuery::closed` now keeps `dist2 == cutoff²` on a fully periodic cell too, in `pairs_within_pbc`, `lc_pairs_within_pbc`, and the row grid. It was read only with an open axis and ignored on a periodic cell.
  The search runs at the next double above the cutoff and its rows are held to `dist2 <= cutoff²`, so a strict query is unchanged.
  `pairs_within_csr` still reads `closed` only with an open axis.
- `lc_pairs_within_csr` computes no distances when `out_d2` is null. Rows kept from a short buffer with a null `out_d2` hold no distances, so a next call that asks for them searches again.
- `pairs_within_csr` and `lc_pairs_within_csr` gather each row of a periodic cell from the bins around its point, with an AVX-512 kernel, in place of counting, placing, and sorting the pair walk's hits. The rows are the same bits.

### Fixed

- An N-dimensional query returns `DistanceOverflow` exactly when a full scan of the distances it reads would, whatever the build order. `knn` with `k > 0` and `within` read the distance from the query to every point, and `pairs_within` and `dbscan` read every pair. The tree never prunes a subtree that may hold a point `2^510` or farther from the query. The build stores a distance that overflows as infinite instead of failing, so `VpTreeIndex::new` and `lc_nd_build` succeed or fail the same way for every order of the same points. `knn` with `k = 0` reads no distance.
- Fixed N-dimensional periodic search so radius, k-nearest, pair, and DBSCAN results match brute force under the same `dist2`, including coordinates many periods from the origin and subnormal radii on periodic duplicates.
- Tied vantage-point distances stay balanced, and build and query walk a heap stack, so a duplicate cloud cannot overflow the calling thread.
- Fixed N-dimensional pruning so a squared distance that underflows, or a periodic slack whose square would underflow, still returns the same neighbours as brute force under `dist2`.
- Periodic pruning keeps a positive slack when `4 * ulp(L)` squares to zero.
- `axis_min_dist2` and `aabb_min_dist2` are lower bounds on the squared distance. They are zero when the interval may cover half a period or more.
- N-dimensional radius queries accept a point when `dist2 <= fl(r * r)`. When `fl(r * r)` is 0, only points that coincide with the query are accepted, not points whose square underflowed to 0. With points `i * 1e-163`, radius `27e-163` from the origin returns the 28 points `i <= 27`.
- `knn` and `within` order hits by exact squared distance, then index, so two `dist2` values that tie keep the order of their unrounded squares: `knn(0, 1)` on `[1e-170, 0]` returns index 1. `Metric::dist2_exact` returns that square as an `ExactDist2`.
- Periodic `dist2` folds the difference of the IEEE remainders into `[-L/2, L/2]`. A coordinate is not reflected before that subtraction, and a signed `rem_euclid` is not used. With period `2^53`, `dist2(-0.5, 0)` is `0.25` and `dist2(2^52 - 1, 2^52)` is `1`. With period `1e16`, `dist2(-5e15, 4999999999999999)` is `1` and `dist2(-1, 0)` is `1`. With period `1e300`, `dist2(-1, 0)` is `1`. With period `0.1 * 2^60`, `dist2(-0.125, 0)` is `0.015625`. With period 10, `dist2(1.7e308, -1.7e308)` is `16`, and `dist2(2^62, 4)` is `0`. A half-period gap at `1e300` or `1e308` whose square is not finite returns `DistanceOverflow`, not `Ok(0)`.
- `knn` of `[-1e-20, 0]` at query `0` and period 10 returns index 1. `within` of `0.999` from query `0.001` at period 1 and radius `2.000000000000001e-3` includes that point.
- `axis_min_dist2` and `aabb_min_dist2` stay at or below the squared circular distance of the real values of their binary64 inputs. A degenerate interval on period `1e16` keeps `axis_min_dist2(-1, 0, 0)` in `(0, 1]`.
- DBSCAN `min_pts == 0` returns `BadNdMinPts` (`min_pts must be at least 1`), not `BadNdEps`. A distance that overflows binary64 returns `DistanceOverflow` (`distance overflowed`), not `Overflow` (`n * k overflows`).
- The N-dimensional `linkcell::Error` variants are `BadDimensions`, `BadPeriod`, `IndexOutOfRange`, `BadNdRadius`, `BadNdEps`, `BadNdMinPts`, `DistanceOverflow`, and `NdProduct`.
- The N-dimensional prune slack rounds its products upward from the exact significand product instead of `f64::mul_add`, so the release library links no fused multiply-add routine outside `simd::select()`.
- `VpTreeIndex::new` returns `NdProduct` (`n * d overflows`) when `n * d` does not fit in `usize`, before it reads a point. `lc_nd_build` reports that same string. `Error::Overflow` still displays `n * k overflows`. `NdProduct` is a `linkcell::Error` variant; `Error` is not `#[non_exhaustive]`.
- `lc_nd_build` names the period-table limit. A dimensionality whose optional-period table would not fit in `isize::MAX` bytes fails with `the period table does not fit in isize::MAX bytes` before any allocation. A dimensionality that passes that check fails with `the period table could not be allocated` when the allocator refuses the table. `n * d` that does not fit in `usize` fails with `n * d overflows` before the coordinates are read. `VpTreeIndex::new` returns `NdProduct` (`n * d overflows`) for that product before it reads a point. `Error::Overflow` still displays `n * k overflows`.
- A Meson build with `sanitize=thread` links consumers against the shared library, even as a subproject, so its rebuilt std no longer collides with the std of another Rust static library in the same link (`rust_eh_personality`, `__rdl_alloc_error_handler`).
- A Meson subproject build of linkcell compiles the crate with Cargo's release profile on every Meson version. Meson 1.3 handed the subproject its parent's `debug` buildtype, so a wrap consumer's debug build got an unoptimized crate there and an optimized one on newer Meson. The new `cargo_profile` option (`auto`, `debug`, `release`) overrides the choice.
- A `sanitize=thread` build links every consumer of `linkcell_dep` and `linkcell_gpu_dep`, and the pkg-config `Libs`, with `-fsanitize=thread`. The sanitized library leaves the `__tsan_*` symbols to the final link, so the examples and any executable or library that did not pass `-fsanitize=thread` itself failed to link or to load. Configure stops when the C compiler cannot link with the flag.
- A diagonal cell with a negative periodic edge is searched as the cell with that edge positive, which spans the same lattice: `diag(-15, -15, 15)` gives the rows of `diag(15, 15, 15)`, with the same shifts and distances, from `pairs_within`, `pairs_within_pbc`, `pairs_within_csr`, and the row grid in Rust and C. This supersedes the refusal with `BadBox` added earlier in this release. minimage now stores such a cell with positive diagonal entries, so the widths and the fold agree, and linkcell takes both from the stored cell; this needs minimage 0.3.
- A fused k-nearest query no longer runs on a standing team wider than the scratch that caller prepared. Concurrent queries that ask for different OpenMP widths were publishing onto whichever team was already up, and the extra slots wrote off the end of the shorter scratch. Joining a team that has to change width is done by one caller; a second caller waits until that join finishes.
- A k-nearest search whose box is at least 10^7 bin edges across returns `TooManyCells` instead of an uncertified neighbour list. The fully periodic near-flat copper cell is that case: the tilt-reduced mesh stays inside the bin cap, and the shell does not.
- A status-returning `lc_*` call made while its thread is being torn down, from a host destructor that runs after the thread-local last-error slot is destroyed, no longer aborts the process. The call returns its status and `lc_last_error` returns `NULL`.
- Cargo-built Linkcell binaries and libraries can load libomp from its build prefix on macOS when the library uses an `@rpath` install name.
- Debug builds no longer abort a periodic `pairs_within_csr` that asks for distances, finds no pair, and has twice the cutoff past a box width.
- Find the macOS OpenMP headers and runtime in the active conda environment when Cargo builds the k-nearest region.
- K-nearest tests that check the OpenMP team ask for the width they need, hold dynamic adjustment off, and then restore the process value. The expected team is that width capped by `OMP_THREAD_LIMIT`. A team of one is the calling thread and has no named worker, so a check that starts with `OMP_NUM_THREADS=1` still passes.
- Meson `cargo test` compiles with the unoptimized test profile, so the N-dimensional neighbour checks miss that test's budget on macOS. The Meson run now sets the test profile's opt-level to 3, which keeps debug assertions and does not enable the release profile's link-time optimization. Those checks rank each query once and still query the index at every listed `k`.
- Meson finds the Linkcell libraries and depfile when Cargo writes them under a target triple or a custom target name.
- Run Cargo in the Linkcell workspace so Meson finds vendored dependencies offline, and use the target library suffix to select linker flags during cross-compilation.
- The Python extension compiles `src/error.cpp` into the wheel with `LINKCELL_EH_STATIC`. The GPU sources throw `linkcell::Error`, and the extension is one final image, so the key function lives in `_lib` and the wheel does not need `liblinkcell_eh`.
- The ThreadSanitizer rebuild no longer lets `rustup which` install a nightly toolchain without `rust-src` and then fail in `-Zbuild-std`. It asks rustup only for an installed nightly, uses it only when its sysroot has `rust-src`, and otherwise falls back to the active toolchain.
- The Windows one-thread ND probe counts threads this executable created with `CreateThread` and that Toolhelp still lists. Loader and thread-pool threads, which `ntdll` starts without that import, no longer fail `lc_set_threads(1)`. `lc_nd_pairs_within` under one thread still runs on the caller and starts no worker.
- `cell_for_pbc` and `pairs_within_pbc` bin every open axis from the periodic sublattice. The open row is replaced by a unit normal to the span of the periodic rows, whatever length the caller stored. A near-flat open row no longer collapses the periodic face widths, so a slab of lengths 13, 13, 23.3 Å with angles 86.892, 16.892, 70 degrees and `pbc` TTF returns the minimum-image pairs instead of `TooManyCells`. The same frame with TFT, FTT, and TFF follows the periodic axes that remain. `Error::Degenerate` (`periodic cell is degenerate: a face width is zero or non-finite`) is only a periodic face width that is zero or non-finite. A positive finite width is not rejected by its ratio to the longest edge. The image count (`2 * ceil(cutoff / width) + 1`, product at most 2^24) depends on the cutoff. The mesh edge is clamped to the shortest width, so a face much shorter than the other edges can exceed the bin cap at every cutoff; that refusal is `TooManyCells`, not `Degenerate`. When both caps hold, including a short face no shorter than the cutoff, the search returns the pairs. Those caps, and a checked product of the estimated row count with the row size, run before any buffer is reserved. A reservation that does not fit, or that the allocator refuses, is `TooManyImages` and does not abort. The partner stencil is capped at 2^31 slots, enough for a reach of two bins on every axis of a mesh at the bin cap, and is not stored past that. A gather whose step buffer the allocator refuses is `TooManyImages` and does not abort. A cell of widths 10, 10 and 1.1e-5 at cutoff 10 stays under the image cap and returns `TooManyCells` from the bin cap before any row buffer is reserved. The C and Python pair entries use the same lattice.
- `knearest`, `knearest_into`, `knearest_into_d2`, `knearest_into_many`, `knearest_csr` and `knearest_brute` return `Error::NonFinite` for a NaN or infinite coordinate (masked or not) or cell origin, as `pairs_within_csr` does, instead of searching with clamped bins and returning wrong neighbours. The check is one pass over the coordinates before any search; a batch is checked whole before its first frame, and the output rows are cleared to `-1` and `NaN`. `lc_knearest`, `lc_knearest_d2`, `lc_knearest_many` and `lc_knearest_csr` return nonzero with `a coordinate is not finite` in `lc_last_error()`, the C++ wrappers throw `linkcell::Error`, and Python `knearest` raises `RuntimeError` for host tensors. A NaN or infinite lattice entry stays `Error::BadBox` (Python `ValueError`).
- `linkcell::Error` has one typeinfo. Its destructor is the key function, defined in `src/error.cpp` and linked as the shared library `linkcell_eh` (Meson `linkcell_dep`, CMake `linkcell::cpp` / `linkcell::eh`, pkg-config `-llinkcell_eh`). The library stays shared when linkcell is a Meson subproject or `default_library` is static, so a hidden-visibility consumer catches the exception by type. On Windows the class is `dllexport` in that library and `dllimport` in consumers. `eh_shared=false` and `LINKCELL_EH_STATIC=ON` link the object into each final image instead; that copy is unique only inside one final link.
- `scripts/prove-published-install.sh` pins `RECIPE_COMMIT` to the `0.6.0` staged-recipes commit (`922ae148`).


#skip_lint_end

## [0.6.0] - 2026-11-24

### Added

- Add `pairs_within_csr` and `lc_pairs_within_csr`: the cutoff neighbours of every point as compressed sparse row (CSR) rows (`offsets`, ascending `cols`, optional nearest-image squared distances) for full or half (`j > i`) lists on orthorhombic, triclinic, open, and mixed cells, with minimum-image semantics past half the box. Each row is counted, then filled and sorted in place on the pool set by `lc_set_threads`, with no global sort, and the output matches bit for bit at every thread count. The C call sizes in two calls (a null-buffer query keeps its rows for the fill) and rejects a non-finite coordinate. The C++ header adds `linkcell::PairCsr` and `linkcell::pairs_within_csr`, and `examples/pairs_csr_bench.rs` times it against `lc_pairs_within_rows`.

### Fixed

- Folded the optional-OpenMP release note into the `0.5.0` changelog section and matched `CITATION.cff` `date-released` to the `v0.5.0` tag date (`2026-11-22`).
- `scripts/prove-published-install.sh` reads `context.version` and `source.sha256` from the pinned staged-recipes `recipe.yaml`. A stdlib-only YAML-aware parser (`read_recipe_source`) takes only direct mapping keys and rejects nested, repeated, list or decoy entries. The recipe is pinned to the `0.5.0` staged-recipes commit (`b3b7623e`, which carries `test_knearest_csr.cpp`), and `scripts/check-recipe-source.sh` checks the parser in the CI `fmt` job.

## [0.5.0] - 2026-11-22

### Added

- Add `ReplicaList::from_frames`, `update`, `update_in`, `update_frames`, `needs_rebuild`, `needs_rebuild_in`, `needs_rebuild_frames`, `vectors_of`, `centroid`, cell and query accessors, and `builds`, `reuses` and `last_reused` counters matching `SkinList`. Add `PairColumns::sparsity`, `PairColumns::sort_rows` (returns `Error::BufferSize` for columns of unequal length), `SkinList::sparsity`, `half`, `sorted`, `set_sorted`, `needs_rebuild_in` and `update_in`.
- The Python package has a `numpy` extra: `pip install linkcell[numpy]` installs `numpy>=1.26` for ndarray output. NumPy stays optional, and without it results are DLPack arrays.
- `scripts/seo.py` is the MkDocs hook named in `mkdocs.yml`. After the site is built it gives every HTML page one title, a description, a canonical link, Open Graph and Twitter card tags, and JSON-LD for `SoftwareApplication` and `SoftwareSourceCode`. It writes `sitemap.xml` and a `robots.txt` that allows crawling and names that sitemap. `python3 scripts/seo.py --check` rejects a page that is missing any of those, a duplicate title or description, or a sitemap that does not match the canonical URLs.
- `LIBOMP_PREFIX` names the libomp prefix (`include/omp.h` and `lib/libomp.dylib`) for macOS source builds, ahead of Homebrew's. The macOS wheels build libomp for their deployment target with `scripts/build-libomp-macos.sh` and bundle it.
- `SkinList` now tracks build and reuse counts (`builds`, `reuses`, `last_reused`), reports `max_displacement`, accepts cell updates (`set_cell`) and per-axis periodicity (`with_periodic`), and canonicalizes half-list candidate rows so filtered pair order is independent of skin width.
- `LINKCELL_USE_OPENMP` (CMake), `use_openmp` (Meson), and `LINKCELL_OPENMP=0` (Cargo) disable the fused OpenMP k-nearest region so the archive and `linkcell.pc` omit OpenMP symbols and runtime links.

### Changed

- Fully periodic orthorhombic `SkinList` reuse filters at once when every raw displacement stays inside the primary image and the skin, instead of scanning minimum-image motion and lattice wraps first. Repeated `ReplicaList::filter_all` calls keep that classification for the stored coordinates, cell, and sort mode, and drop it when any of those change.
- The algorithm reference states the cost of the cutoff list and the k-nearest walk, including the triclinic basis and the caps on images and bins. The C reference lists the remaining entry points. A features page records the Cargo flags and the instruction-set builds.
- The documentation site moves to https://linkcell.dseams.info/; the package metadata, README, mkdocs `site_url` and `llms.txt` name the new address.
- The documentation site and the rustdoc pages use the shared d-SEAMS theme. `mkdocs.yml` sets `theme` to Material with `custom_dir: overrides`, and the site loads `docs/stylesheets/dseams-tokens.css`, `dseams-family.css` and `dseams-mkdocs.css`. The family bar is `overrides/partials/dseams-family.html`. rustdoc applies the same tokens and header with `--extend-css assets/rustdoc/dseams-rustdoc.css`, `--html-before-content assets/rustdoc/dseams-rustdoc-before.html` and `--html-in-header assets/rustdoc/dseams-rustdoc-head.html`. The header, palette, type scale and logo follow dseams.info.
- The k-nearest mesh is scattered by bin owner.
  Each worker counts and places the points of its own run of bins, so the build has no atomic counters.
  Each bin still lists its points in ascending order, so the neighbour order is unchanged at every pool width.
  One thread builds the mesh serially.
  The mesh buffers are kept once for the process, so a search on any worker reuses them.
  The output rows are filled by the pool before a large search.
- `SkinList` and `ReplicaList` on a fully periodic cell measure rebuild motion with minimum-image displacement (`Cell::dist2`) and unwrap boundary-crossing coordinates onto the reference or centroid image. Wrap counts are computed in `i64` and only the final row shift must fit `i32` (`Error::Overflow` otherwise). Non-finite coordinates or recomputed distances return `Error::NonFinite`, and any failed update leaves rows, references and counters unchanged. A changed cell no longer forces a rebuild: the candidates are kept while twice the largest displacement from the fractionally carried reference plus `|H' H0^-1 - I| (cutoff + skin)` stays within `skin`, which is valid for any triclinic cell. `ReplicaList::filter_all` and `update_bead` rebuild or refilter every bead after `set_cell` or `set_sorted`. `SkinList` with an open axis keeps raw displacement and the box-corner correction. Public API break: `ReplicaList::sparsity` returns `Vec<(usize, usize)>` instead of `Vec<(u32, u32)>`.

### Fixed

- A clang `parallel` build finds libomp when clang answers `-print-file-name=libomp.so` with the bare name, as Ubuntu's clang does for the libomp beside its resource directory (`<llvm>/lib/clang/<v>`), instead of stopping on "finding libomp failed".
- A k-nearest worker that cannot take its CPU place is started again with the same stack size and the caller's mask. If that start fails, linkcell creates no worker on the default stack. The query runs on the calling thread.
- An `OMP_STACKSIZE` below the worker stack floor is raised to the floor. linkcell warns once per process. The workers use that explicit size. The floor is 64 KiB, or `PTHREAD_STACK_MIN` when that is larger. The wide fold frame does not fit in 16 KiB, so a size that pthread accepts is raised too when it is below the floor.
  `pthread_attr_setstacksize` returns `EINVAL` for a size. linkcell warns once per process and remembers the refusal. Later queries stay on the calling thread.
  `pthread_create` may fail for an `OMP_STACKSIZE`, including with `EAGAIN`. linkcell warns once per process. That query stays on the calling thread. The next query tries the size again.
- Meson and CMake find `libomp` beside the Clang resource directory when `-print-file-name` prints the bare name.
- Meson links libomp or libgomp by name, with `-L` for the directory it found the runtime in, so `linkcell.pc` keeps `-lomp` where it had started to name the file's full path on Linux.
- Meson, CMake, and Cargo now require and link Homebrew libomp for threaded macOS builds, while Meson discovers external Clang headers before its Linux OpenMP probe.
- Parallel-only builds no longer compile `place` internals that are reachable only through the C ABI, and fused-team tests no longer probe `lc_knearest` from the cdylib when `capi` is off.

  Scalar-forced SIMD test runs now assert the selected backend correctly, and CI now exercises `--no-default-features --features parallel` in the cargo and MSRV matrices plus `LINKCELL_SIMD=scalar cargo test --lib`.
- Rayon workers started after `lc_set_places` may each run on any cpu of the list instead of one cpu each. Tied to a cpu that another process was using, a worker held up the search while work stealing could not move it: the 110592-molecule k-nearest search beside an 8-thread spinner took 78 ms instead of 36. Idle timings are unchanged.
- The Rust API section of the site has an index page; the rustdoc help and settings pages linked one that did not exist.
- The `scotch` and `ptscotch` sources include `stdio.h` before the Scotch headers. Scotch 7.0.11 uses `FILE` in those headers and does not include `stdio.h` itself.
- The k-nearest team is now linkcell's own pthreads. `shutdown_knearest_team`, `lc_knn_shutdown`, and the unload destructor join every worker under LLVM libomp. They also join every worker when `libgomp.so.1` resolves to libomp. No thread is left behind. Each worker is named `linkcell-knn` for as long as it lives.
  OpenMP is only read. The team size follows libgomp for a region the caller opens. The size starts from `omp_get_max_threads()`, the load average trims it under `OMP_DYNAMIC`, and `OMP_THREAD_LIMIT` caps it. Worker stacks follow `OMP_STACKSIZE`, or `GOMP_STACKSIZE`, as libgomp parses it. Workers bind to `OMP_PLACES` under `OMP_PROC_BIND`. Neighbour rows are unchanged.
  A team of one runs on the calling thread. For that query it takes the pinned CPU, or the place of slot 0, and then gets its own mask back. A standing team is joined when the size drops to one.
  Under libomp, clang uses libomp's bind kind and place list. A `libgomp.so.1` that resolves to libomp does the same. With `OMP_PLACES` set and `OMP_PROC_BIND` unset, libomp reports `spread` where libgomp reports `true`. The workers take that placement.
- The k-nearest team now compiles on macOS with libomp, and its searches complete there. Its barrier sleeps on a condition variable where Linux uses a futex, and `pin_knearest_to_least_loaded` and the OpenMP place list leave workers where the scheduler puts them, since macOS has no CPU affinity.
- `NeighborCalc::compute` updates its stored `SkinList` cell on every call. A changed cell no longer forces a rebuild: the candidates are kept while twice the largest displacement from the fractionally carried reference plus `|H' H0^-1 - I| (cutoff + skin)` stays within `skin`, which is valid for any triclinic cell. The stored list no longer reuses shifts from the initial cell.
- `SkinList` and `ReplicaList` store packed periodic shift codes in `[-3, 3]^3` as `u16` instead of `u8`, so codes `256..=342` (`sx >= 2`) no longer wrap in release builds or panic on overflow in debug builds.
- `rust-version` in `Cargo.toml` is now 1.80, the oldest Rust that builds and
  tests the default `parallel` feature: the locked rayon 1.12 and rayon-core 1.13
  need it, and 1.79 fails to compile rayon. It was 1.70, which no build with the
  default features could meet. The `scotch` and `ptscotch` externs no longer use
  `unsafe extern` blocks (Rust 1.82), `bw_roof` only uses AVX-512 intrinsics when
  `build.rs` sets `linkcell_avx512`, and its runtime gate falls back unless the
  CPU has AVX-512F, AVX-512VL, POPCNT, and FMA. The `open_cell` test requires
  `capi`, so `cargo test --no-default-features` builds. CI builds and tests on
  exactly that toolchain, and `scripts/check-versions.py` checks the README
  against it.
- linkcell depends on minimage with `default-features = false` and exposes
  optional `minimage-capi` when callers need minimage's C ABI; the default
  build no longer pulls minimage's C ABI (`minimage_*`) into `liblinkcell`.

## [0.4.2] - 2026-11-16

### Changed

- The threads of the k-nearest OpenMP team are named `linkcell-knn` while they run linkcell's region, and take their own names back when it ends, so `top -H` and `/proc/<pid>/task/*/comm` tell them apart from threads the OpenMP runtime keeps.

### Fixed

- After `lc_set_threads(1)`, `lc_cell_grid`, `lc_cell_graph` and `lc_partition` bin the points on the calling thread, and a build without `parallel` bins them on one thread. Binning a frame of 8192 points or more started a thread per CPU for the length of the call, and a smaller frame started one thread.
- Meson links the OpenMP runtime by name, `omp` under Clang and `gomp` otherwise, as `build.rs` and CMake do, so its `linkcell.pc` says `-lomp` or `-lgomp` instead of `-fopenmp` and a wrap consumer's own sources are no longer compiled with `-fopenmp`. Configure stops when the C compiler has no `omp.h`.
- The `lc_set_threads` documentation in `linkcell.h` says that a width of one runs the whole search on the calling thread and starts no thread, and that zero leaves the width unset. A build with `parallel` and without `capi` compiles its tests again.
- The column fill of `lc_pairs_within` runs on the width chosen with `lc_set_threads`, like its search and the row fill of `lc_pairs_within_rows`. At width one it no longer builds Rayon's global pool at the CPU count.
- `build.rs` finds the OpenMP runtime in `LIBRARY_PATH` when the compiler does not report it. Clang's `-print-file-name` does not search `LIBRARY_PATH`, so a Clang build against a libomp reached only through it, such as an Archer runtime for ThreadSanitizer, stopped on "finding libomp failed" although the region compiled and `-lomp` would link.

## [0.4.1] - 2026-11-16

### Fixed

- A Clang build links libomp instead of libgomp. The Meson and CMake builds hand their C compiler to the cc crate, and `build.rs`, the link line and `linkcell.pc` name the OpenMP runtime of that compiler, so one process no longer loads both runtimes.
- A fully open frame reuses one stencil for every frame with the same bin edge and cutoff, so band images that occupy other bins no longer rebuild it. The stencil is the farthest x offset within reach on each row of bins, and the walk clips the rows to the bins the frame spans, so a small molecule in a few bins is no slower than with the per-bin link list, and a reach of many bins builds rows only out to the span the frames need.
- A native Linux build with no C compiler chosen compiles the OpenMP k-nearest region with gcc, so the `parallel` build no longer stops on a missing `omp.h` when `cc` is clang.
  `CC`, `TARGET_CC` and `CC_<target>` still choose the compiler.
- A search asked to run on one thread (`lc_set_threads(1)`) stays on the calling thread. The grid, pair, partition and skin walks read that width instead of rayon's global pool, the fused k-nearest region runs every phase on the caller, and the cell grid and cell graph entry points use the same width. An unset width (zero) keeps rayon's and OpenMP's defaults.
- Meson and CMake rebuild the library when any crate source changes. Meson reads the sources from the Cargo dep-info, and CMake also tracks `build.rs` and the C sources.

## [0.4.0] - 2026-11-15

### Added

- Add a native partitioner for the periodic cell grid, with Morton and Hilbert prefix splits, weighted recursive coordinate bisection, a Fiduccia-Mattheyses pass, optional Scotch, and a gpulite curve split.
- Open clusters use occupied Cartesian bins. An open axis is not padded into a periodic box, and the partner stencil is rebuilt only when the bounding bins change. `lc_stencil_builds` counts builds. `pairs_open` is the Cartesian half list.
- The partitioner cuts the cell grid from measured per-cell weights and keeps a ghost only when it reaches an owned atom.
  `lc_owned_mask` marks owned points 2 and points in a walked cell 1, and `lc_within_reach` marks ghosts within a reach of an owned atom.
- `LINKCELL_SANITIZE=thread` makes the Meson build rebuild the crate and std with nightly `-Zsanitizer=thread`, so a C++ ThreadSanitizer link sees the Rayon joins.
- `SkinList` keeps candidates out to cutoff plus skin and filters them while every atom stays within skin/2.
  `ReplicaList` builds one candidate list on the ring centroid and filters every bead from it.
  `lc_vesin_neighbors` follows the vesin C layout for a fully periodic CPU list and loads the platform vesin library otherwise.
  A half list with many neighbours per atom is counted per thread and written from the tile kernel.
- `simd_path` reports the Single Instruction, Multiple Data (SIMD) path selected for the mesh fold and the k-nearest scan.
  The `timing` feature exports `SimdTiming` with `mesh_ns`, `scan_ns`, and `knn_ns`.
  `LINKCELL_SCAN_TIME` counts the scan.
  `LINKCELL_COARSE_TIME` counts the search and the mesh build.

### Changed

- An unmasked k-nearest query of at least 8192 points bins, counts, scans, fills, and selects on one OpenMP team. Each thread keeps its own histogram and scratch. Phase edges wait on linkcell's own futex. The team is joined from a library destructor when the image is unloaded or the process exits, and the next query rebuilds it when `omp_get_max_threads()` has changed. The library does not change the process OpenMP wait policy.
  Packed rows match the previous walk bit for bit.
  `pin_knearest_to_least_loaded` optionally places those workers on the least-loaded CPUs. It is off unless the caller asks, and it does not read an environment variable.
- Cutoff pairs use the same Single Instruction, Multiple Data (SIMD) path as the mesh fold and the k-nearest scan.
  AVX2 and the Neon extension (NEON) run the pair cull and the pair tile.
  AVX-512 is selected only when VL, POPCNT, and fused multiply-add (FMA) are present as well.
  Every stored squared distance is the direct sum of squares, so the bits match the scalar path.
  `LINKCELL_SIMD` still forces the path.
  `simd_path` reports it for the fold, the scan, and the pairs.
- The k-nearest scan and the CSR merge run over z-slabs of the cell list on one Rayon pool.
- The mesh fold is on AVX2 or the Neon extension (NEON), and so is the k-nearest distance scan, when AVX-512 is absent.
  `simd_path` reports the path in use.
  `LINKCELL_SIMD=scalar|avx2|avx512|neon` forces a path.
  AVX2 is selected only when fused multiply-add (FMA) is present.
  The kernels run without enabling FMA.
  The fold floor follows minimage `floor_fast`, truncation on every architecture.
  On x86_64 the AVX-512 wrap now matches scalar for an input of -0.
  The previous round toward -inf mapped that input to +0.
- `lc_set_threads(0)` runs the next search on the calling thread instead of selecting one Rayon thread.
  A negative width still selects one thread.
- linkcell depends on minimage 0.2, whose `floor_fast` truncates on every architecture.

### Fixed

- The NEON fold truncates like minimage `floor_fast`, so an input of -0 keeps a
  fraction of -0 on aarch64 and matches the scalar path.
- The `lc_set_continuation` hook belongs to the thread that set it.
  A k-nearest search on another thread no longer runs a callback it did not set.
- linkcell links against musl: the glibc `mallopt` page knobs are set only on
  glibc targets.
- A k-nearest block search keeps the smaller index when a neighbour on the gathered block face ties the k-th distance, as the shell walk does.
- An open-axis pair query whose bin reach does not fit in `i32` returns `TooManyImages` instead of overflowing.
- The device partition finds the GPU curve split through `lc_set_gpu_curve_split`, which the GPU library calls when it loads, so the crate links on macOS and with MSVC without a weak stub.
- `include/linkcell.h` no longer carries the vesin entry points (they are in `include/linkcell_vesin.h`) or the internal OpenMP schedule.

## [0.3.11] - 2026-10-09

### Fixed

- Preserve integer cell shifts relative to unwrapped input positions in Rust, C and Python cutoff pair lists.
- Verify the registry package during publication.

## [0.3.10] - 2026-10-09

### Fixed

- Use minimage 0.1.4 without its optional C exports so applications can link both static libraries.
  Test both APIs together across translated periodic images.


## [0.3.9] - 2026-10-09

### Changed

- The mesh build and the cutoff list run on more than one thread.
  One thread and eight threads write the same rows, in the same order, after each bin is sorted.
- `src/kokkos` builds the bench executable `lc_kokkos_bench` and is not linked into the library.

## [0.3.8] - 2026-10-04

### Fixed

- The dense-shell regression test sorts pair rows by index.

## [0.3.7] - 2026-10-04

### Fixed

- The cutoff list sizes its row buffer from the pairs it found.
  A shell denser than the ideal-gas estimate no longer writes past that buffer.

## [0.3.6] - 2026-10-04

### Changed

- Orthorhombic brute-force neighbours call minimage's Highway kernel (`dist2_ortho_diffs`).
  `pairs_within` still records the stencil shift and leaves that difference unwrapped.
  The batch helpers are re-exported.
- Scale probes always record the parallel overhead profile (POP) as the POP3 hierarchy: load balance, communication efficiency, parallel efficiency, then computation scaling and global efficiency against the 1-thread run.
  `scripts/bench-pairs.sh` prints that table for the cutoff list.
- The crate depends on minimage 0.1.3.
- The mesh build is parallel from 8192 active points, and `src/kokkos` runs the certified walk on a Kokkos execution space.
  Scaling runs report the POP hierarchy: load balance, communication efficiency, parallel efficiency, computation scaling, and global efficiency.
  On this 8-core host a cubic 262144-point, k=4 search has global efficiency 0.74 at 8 threads (10.7 ms); the Kokkos OpenMP backend has global efficiency 0.56 at 8 threads (14.5 ms).
  This host has no performance monitoring unit (PMU) and no CUDA device.
- With more than one thread and at least 512 atoms, `pairs_within` writes disjoint ranges of one pair buffer for the buffered cutoff hits.
  A full list still has both shifts.
  On Linux that buffer stays on the heap so a repeated call reuses those pages.
  On this host a periodic 18 Å cube, 4 Å cutoff, and 4096 atoms is 0.8 ms once the buffer is warm on 8 threads, and the first call is about 4 ms. vesin's cell list tests twice as many distances on that grid.
  `scripts/cutoff_work.py` reduces the ratio to 2.

### Fixed

- The Meson project version matches the crate version.


## [0.3.5] - 2026-10-04

### Changed

- The cutoff list is on the C, C++, and Python APIs as `lc_pairs_within`, `linkcell::pairs_within`, and `linkcell.pairs_within`.
  Each row is an atom-image with the caller's shift `S`.
- The minimum-image note now covers closest-vector search, periodic Delaunay triangulations, the robotics kd-tree on a product of circles, tensor sketches, and crystal-graph construction.
  None of those replaces the cell walk on a filled cubic lattice.
- The minimum-image note now places the walk against Quentrec-Brot, Rapaport's cell shift, the Bentley-Weide-Yao cell technique, and the cutoff lists in LAMMPS, GROMACS, Highly Optimized Object Oriented Molecular Dynamics (HOOMD), vesin, and freud.
  The host stop described there is the frontier plane.
- `knearest_into` stops when the k-th neighbour reaches the unvisited plane, including a neighbour that sits on that plane.
  Each packed row is written from the stack heap.
- `knearest` bins in a Minkowski-reduced basis and stores occupants in cell order.
  Shells stop on the perpendicular distance to the unvisited frontier.
  A cell is skipped when its slab exceeds the distance to the k-th neighbour.
  `pairs_within` uses the same bins and frontier, and still reports shifts in the caller's basis.
- k-nearest and cutoff walks grow one coordinate of the index box at a time.
  A restricted triclinic cell is tilt-reduced before the walk.
  Orthorhombic films and LAMMPS tilts no longer take the cubic shell.


## [0.3.4] - 2026-09-27

### Added

- `pairs_within` returns every atom-image pair inside a cutoff with integer cell shift `S`.
  `knearest` still unique-indexes.
  Image stencils above 2^24 fail closed.

### Changed

- `knearest_brute` ranks with `Cell::dist2_euclidean` (Smith then Minkowski 27-image).
- The crate depends on minimage 0.1.2 from crates.io.
- CHANGELOG.md follows Keep a Changelog.
  Unreleased notes are changelog.d fragments assembled by towncrier.

### Fixed

- The MSVC build defines `NOMINMAX` before `windows.h` and calls `(std::min)` / `(std::max)`, so those names are not macros.
  The header includes `<cassert>` and `<optional>` itself.
  MSVC leaves those names out of the other standard headers.

## [0.3.3] - 2026-08-17

### Changed

- Two wheels: `abi3-py312` (GIL, CPython 3.12+) and `abi3t-py315` (Python Enhancement Proposal (PEP) 803, CPython 3.15 GIL and free-threaded). cibuildwheel 4.x builds 3.15.0rc1 by default. PyO3 0.29 `abi3t-py315`; maturin 1.14+ tags the `abi3t` ABI. The 0.3.2 `cp314t` set is gone. cibuildwheel's abi3audit step is off for the abi3t job: current abi3audit flags PEP 793 `PyModExport` and `PyType_FromSlots`.

## [0.3.2] - 2026-08-17

### Changed

- Python `linkcell` module (maturin / PyO3).
  Arrays are DLPack via dlpk: any `__dlpack__()` object in, `(indices, dist2)` out.
  `xyz` may be `(n, 3)` or `(n_frames, n, 3)`.
  `cell` is a DLPack tensor on any device.
  A CUDA cell is inverted on device; the host reads only the four launch ints.
  Two wheels: CPython 3.12 limited ABI, and a free-threaded `cp314t` set.
  Both compile the gpulite device walk.
  CUDA `__dlpack__` tensors (`torch`) go to `lc_gpu_*` by device pointer; the result is a pair of CUDA DLPack capsules.
  `lc_knearest_d2` and `lc_knearest_many` write squared distances and a frame-major batch.
  `lc_gpu_*` is the C waist for the device `Workspace`.
  A `v*` tag on d-SEAMS/linkcell publishes the two wheel kinds and the sdist to PyPI (trusted publisher, no Actions environment).

## [0.3.1] - 2026-08-16

### Changed

- Device `Workspace` folds with `Hinv` and shifts with `na a + nb b + nc c`.
  Sheared cells use the host walk.
  `k <= 16`.

## [0.3.0] - 2026-08-16

### Changed

- Optional gpulite device path: `linkcell::gpu::Workspace::knearest_into` writes the same packed `n * k` indices as the host walk (fold, bin, Chebyshev shells).
  The device walk uses a tiled exclusive scan, a precomputed Chebyshev stencil, cell-major coordinates with an O(1) home slot, and `knearest_into_many` for a frame batch.
  Occupancy defaults to threads-per-particle 8 (HOOMD/vesin), overridable by `LINKCELL_TPP` and `LINKCELL_BLOCK`.
  Setup copies ride the workspace stream.
  Orthorhombic cells, `k <= 16`.
  Meson feature `with_gpulite`.

## [0.2.4] - 2026-08-15

### Changed

- A wrap consumer always links the static archive.
  The parent `default_library` leaves this option unchanged, so a shared default left `pydseams.yoda` needing `liblinkcell.so` at import time.

## [0.2.3] - 2026-08-15

### Changed

- A static `libyodaLib.a` no longer passes `liblinkcell.so` to `ar`.
  The Meson dependency attaches a generated header as the build-order edge, not both cargo outputs.

## [0.2.2] - 2026-08-15

### Changed

- The crate is `d-SEAMS/linkcell`.
  `HaoZeke/linkcell` redirects.

## [0.2.1] - 2026-08-15

### Changed

- `Error::MaskLen` when `mask` is `Some` and `mask.len() != n`.
- `Error::Overflow` when `n * k` overflows a slice.
  `BufferSize`
- remains a caller `out` whose length is not `n * k`.
- `lc_last_error` is written only by `lc_knearest`.
  `lc_version` leaves the slot unchanged.
  An interior null byte (NUL) in a message no longer drops the string to `NULL`.
- C++ `Neighbours` owns the packed `n * k` buffer.
  `knearest_into`
- takes `out_len`.
  The API omits a 5-argument `knearest(..., int *out)`.
- CI checks `include/linkcell.h` against cbindgen 0.29.4.
- Branding: sheared linked cells, k=4 neighbours, periodic wrap
- (`assets/branding/`).

## [0.2.0] - 2026-08-15

### Changed

- ABI break.
  Existing 0.1.x C and C++ callers must rebuild.
- `lc_knearest` takes `size_t n` and `size_t k`.
  The 0.1.x `int` counts
- overflowed on large frames.
- `lc_last_error` is thread-local.
  Concurrent searches no longer share
- one process-wide slot.
  `lc_version` stays process-static.
- C++ `linkcell::knearest` writes a packed `n * k` index buffer (unused
- slots `-1`) and returns a `Neighbours` view.
  It no longer returns `std::vector<std::vector<int>>`.
  Failure throws `linkcell::Error`.
- Rust `Error::Empty` is an empty point list only.
  A wrong-length
- `knearest_into` buffer is `Error::BufferSize`.
  An overflowing linked-cell mesh is `Error::TooManyCells`.
- The per-source k-set keeps one image of each neighbour (the
- nearest).
  The same particle visited through two wraps occupies one slot.
- `knearest_brute` on a sheared cell takes the 27-image minimum.
- The single parallelepiped wrap is not the Wigner-Seitz cell of a 60-degree hex prism.

## [0.1.2] - 2026-08-15

### Changed

- Fold once, then Cartesian pair distances plus a lattice shift (the vesin / LAMMPS ghost trick).
  Sources run in parallel.
  The C ABI writes indices into the caller buffer.

## [0.1.1] - 2026-08-15

### Changed

- Orthorhombic boxes use the three-wrap minimum image, in place of two three-by-three matvecs.
  The C ABI reads packed xyz in place.
  The k-heap for k <= 16 stays on the stack.

## [0.1.0] - 2026-08-15

### Changed

- Periodic linked-cell k-nearest neighbour search.
  Rust crate, C ABI (`lc_*`), C++ header.
  The cell is a general parallelepiped; orthorhombic boxes are `Cell::ortho` / `lc_cell_ortho`.
- Installable from Meson (`linkcell_dep`, `pkg.generate`), CMake (`find_package(linkcell)`, `linkcell::linkcell`), and pkg-config (`linkcell.pc`).
