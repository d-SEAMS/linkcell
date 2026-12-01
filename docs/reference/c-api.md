# C application binary interface (ABI)

Header: `include/linkcell.h`.
Prefix `lc_`.
Caller owns every buffer.
C++ (`include/linkcell.hpp`) wraps these entry points. `linkcell::Error` has an out-of-line destructor in the shared library `linkcell_eh`, so every shared library sees one typeinfo.
Device searches are `lc_gpu_*` in `include/linkcell_gpu.h`; link the package's `linkcell-gpu` target.

## Cell

```c
typedef struct lc_cell {
  double ax, ay, az;
  double bx, by, bz;
  double cx, cy, cz;
  double ox, oy, oz;
} lc_cell;

lc_cell lc_cell_ortho(double lx, double ly, double lz);
```

Lattice vectors are rows `a`, `b`, `c` (the same order vesin uses) plus an origin.
`lc_cell_ortho` builds a diagonal box at the origin.

A cell is accepted when its determinant is finite and at least `1e-18` in magnitude, in the cube of the length unit, and every face width is positive.
The bound is absolute, so a cell given in a unit that puts its determinant outside that range is refused; a host with such lengths scales positions, cell, and cutoff by a power of two, which changes no rounding, and searches at lengths near one.
A left-handed cell is accepted.
A refused cell is `singular or non-positive cell`.
A negative edge of a diagonal cell is its length: `diag(-15, -15, 15)` spans the lattice of `diag(15, 15, 15)`, and the search stores each vector with a positive diagonal entry, so it returns the rows of the lengths, and an integer shift counts the positive vector.
A sheared cell keeps the vectors it was given, whatever their signs.

## Search

```c
int lc_knearest(const double *xyz, size_t n, const lc_cell *simbox,
                size_t k, const int *mask, double cell_hint,
                int *out_nn);

int lc_knearest_d2(const double *xyz, size_t n, const lc_cell *simbox,
                   size_t k, const int *mask, double cell_hint,
                   int *out_nn, double *out_d2);

int lc_knearest_many(const double *xyz, size_t n, size_t n_frames,
                     const lc_cell *simbox, size_t k, const int *mask,
                     double cell_hint, int *out_nn, double *out_d2);
```

| Argument | Contract |
| --- | --- |
| `xyz` | `n` packed `x y z` triples. Not null. |
| `n` | Point count. `size_t`. Zero is an error. |
| `simbox` | Periodic parallelepiped. Not null. |
| `k` | Neighbours per source. `size_t`. Zero is an error. |
| `mask` | `NULL` (keep every point) or `n` ints, nonzero to include. A zero drops the point as both source and candidate. |
| `cell_hint` | Target bin edge. `<= 0` selects the default (3.0 in box units). |
| `out_nn` | Caller-owned, length `n * k`. Unused slots are `-1`. Neighbours of source `i` are `out_nn[i*k + t]`, nearest first. |
| `out_d2` | Optional. Caller-owned, length `n * k` (`n_frames * n * k` for `lc_knearest_many`). Unused slots are `NaN`. `NULL` skips distances. |
| `n_frames` | Frame count for `lc_knearest_many`. `xyz` is frame-major. |

`lc_knearest` is the one-frame, indices-only entry.
Returns 0 on success, nonzero on failure.
A NaN or infinite coordinate, masked or not and in any frame, or a non-finite `simbox` origin returns nonzero with `lc_last_error()` set to `a coordinate is not finite`, before any search; `out_nn` is filled with `-1` and `out_d2` with `NaN`.
A non-finite lattice entry returns nonzero as a singular or non-positive cell.
The device entries `lc_gpu_knearest*` in `linkcell_gpu.h` do not scan their device coordinates for non-finite values.

## N-dimensional index

```c
typedef struct lc_nd_index {
  uint8_t _private;
} lc_nd_index;

int lc_nd_build(const double *data, size_t n, size_t d,
                const double *periods, lc_nd_index **out);
void lc_nd_free(lc_nd_index *index);
size_t lc_nd_len(const lc_nd_index *index);
size_t lc_nd_dims(const lc_nd_index *index);

int lc_nd_knn(const lc_nd_index *index, const double *query, size_t k,
              int *out_idx, double *out_d2);

int lc_nd_within(const lc_nd_index *index, const double *query,
                 double radius, int *out_idx, double *out_d2,
                 size_t cap, size_t *out_count);

int lc_nd_pairs_within(const lc_nd_index *index, double radius,
                       int *out_i, int *out_j, double *out_d2,
                       size_t cap, size_t *out_count);

int lc_nd_dbscan(const lc_nd_index *index, double eps, size_t min_pts,
                 int *out_labels, int *out_core, size_t *out_clusters);
```

The handle is opaque. Callers only hold a pointer returned by `lc_nd_build`.
The one byte makes it a complete object type in C99 and C++17.

`lc_nd_build` takes row-major `data` of shape `n x d`.
`periods` is optional (`NULL` means every axis open); with a non-null pointer,
length is `d`; `periods[k] > 0` marks axis `k` periodic, `periods[k] == 0`
marks it open, and negative or NaN values are rejected.
On any `lc_nd_build` failure, `*out` is set to `NULL`.

The period table is one optional period per axis, 16 bytes. `d` such that
this table would not fit in `isize::MAX` bytes fails with `the period table
does not fit in isize::MAX bytes` before any allocation. A `d` that passes
that check can still fail with `the period table could not be allocated`
when the allocator refuses the table. `n * d` that does not fit in `usize`
fails with `n * d overflows` before the coordinates are read. Those three
strings are the C messages for these refusals. `VpTreeIndex::new` returns
`NdProduct` (`n * d overflows`) for the same product before it reads a
point. `Error::Overflow` still displays `n * k overflows`.

`lc_nd_knn` writes exactly `k` slots (`-1` and optional `NaN` for unused
slots when `k > n`).
`radius` for `lc_nd_within` / `lc_nd_pairs_within` must be finite and
non-negative. `eps` for `lc_nd_dbscan` must be finite and strictly positive.

`lc_nd_within` and `lc_nd_pairs_within` accept count-query mode:

- for `lc_nd_within`, set `out_idx = NULL` (and `out_d2 = NULL`) to query
  `*out_count`;
- for `lc_nd_pairs_within`, set `out_i = out_j = out_d2 = NULL` to query
  `*out_count`.

For fill calls, if `cap < *out_count`, the call returns nonzero and keeps
`*out_count` at the required size without writing partial output.

`lc_nd_dbscan` writes one label and one core flag per indexed point.
Noise has label `-1`.
`min_pts` includes the point itself.
Index outputs are `int` to match existing `lc_*` neighbour and pair ABI
conventions; if an index would not fit in `int`, the call returns nonzero.
For finite input coordinates, `dist2` is the binary64 nearest to the exact
sum of the squares of the per-axis distances, ties to even. When that exact
sum is a binary64 number, the result is that number, including
`(1 + 2^-27, 2^-27, 2^-27, 2^-27)` against the origin
(`1 + 2^-26 + 2^-52`) and, for period 10, `dist2(2^55, 0) = 4`,
`dist2(2^55, 8) = 0`, and `dist2(2^62, 4) = 0`. The call fails with
`distance overflowed` when that nearest value is not finite. That string is
not `n * k overflows`. A half-period gap whose square is outside the finite
range is that error, not a zero distance. `dist2(1, 0)` at period `1e308`
is `1`. The nearest value is `0` only when zero is a nearest binary64 to the
exact sum. `min_pts == 0` fails with `min_pts must be at least 1`.

A query fails with `distance overflowed` exactly when a full scan would.
`lc_nd_knn` with `k > 0` and `lc_nd_within` read the distance from the
query to every point, and `lc_nd_pairs_within` and `lc_nd_dbscan` read every
pair. The tree never prunes a subtree that may hold a point `2^510` or
farther from the query, so the result does not depend on the point order.
`lc_nd_build` does not fail on such a distance.

`lc_nd_within`, `lc_nd_pairs_within` and `lc_nd_dbscan` accept a point when
`dist2 <= fl(radius * radius)`, the product rounded to binary64. When that
product is `0`, only a point that coincides with the query is accepted, not
one whose square underflowed to `0`. With points `i * 1e-163` and the query
`0`, radius `27e-163` returns the 28 points `i <= 27`: `fl(radius * radius)`
is `2^-1074`, and each of their squares rounds to at most that. Hits are
ordered by exact squared distance, then index. Two `dist2` values that tie
keep the order of their unrounded squares: for points `1e-170` and `0`,
`lc_nd_knn` from `0` with `k = 1` returns index 1.

Returned ND results are checked against a full scan under the same `dist2`.
Each periodic coordinate is reduced with the IEEE remainder, the remainders
are subtracted, and that difference is folded into `[-L/2, L/2]`. A
coordinate is not reflected before the subtraction. A signed `rem_euclid` is
not used, so a small negative delta on a huge period is kept: with period
`2^53`, `dist2(-0.5, 0)` is `0.25` and `dist2(2^52 - 1, 2^52)` is `1`; with
period `1e16` or `1e300`, `dist2(-1, 0)` is `1`; with period `1e16`,
`dist2(-5e15, 4999999999999999)` is `1`. With period 10,
`dist2(1.7e308, -1.7e308)` is `16`. Pruning widens every triangle test by a
Higham relative factor, by at least `8 * sqrt(dims) * 2^-537`, and by
`8 * sqrt(p) * max(4 * ulp(L_i))` where `p` is the number of periodic axes,
not the point count. The periodic term is not a sum of squares, so a tiny
period cannot zero it. It is a prune guard, not an error bound on `dist2`.
`dist2` is rounded once from the exact sum, so each distance in a triangle
test is within a relative `2^-52` and an absolute `2^-537` of its exact
value at every dimension. The relative factor grows with the dimension and
the absolute floor with its square root; neither is a fixed number of ulps.
`±L` are the same point, including `L = 1e308`. `knn` with `k = 0` does not
walk the tree. `lc_nd_within` with radius `0` reads a few distances per tree
level, not one per point.

```c
int lc_pairs_within(const double *xyz, size_t n, const lc_cell *simbox,
                    double cutoff, const int *mask, double cell_hint,
                    int half, int *out_i, int *out_j, int *out_shift,
                    double *out_d2, size_t cap, size_t *out_count);
```

A cutoff list is `lc_pairs_within`.
Each row is one atom-image.
`out_shift[3 * t + 0..3]` is `(na, nb, nc)`, the vesin / tonari shift `S` in the caller's basis.
Squared distance is strictly below `cutoff * cutoff`.
`half` nonzero keeps one side of `(i, j, S)`.
Null `out_i`, `out_j`, `out_shift`, and `out_d2` query `*out_count`.
A short `cap` writes that count and returns nonzero.

```c
typedef struct lc_pair { int i; int j; int shift[3]; double dist2; } lc_pair;

int lc_pairs_within_rows(const double *xyz, size_t n, const lc_cell *simbox,
                         double cutoff, const int *mask, double cell_hint,
                         int half, lc_pair *out, size_t cap,
                         size_t *out_count);
```

`lc_pairs_within_rows` is the same list as one array of `lc_pair` rows.
Null `out` queries `*out_count`.

A query, or a short buffer, keeps its search on the calling thread.
That thread writes the rows from the saved search when the next call repeats `xyz`, the box, `cutoff`, `mask`, `cell_hint`, and `half` bit for bit.
Any other call drops the saved search.
A fill that writes keeps nothing, so a count-then-fill pair is one search.

```c
uint64_t lc_stencil_builds(void);

int lc_pairs_open(const double *xyz, size_t n, double cutoff,
                  double cell_hint, lc_pair *out, size_t cap,
                  size_t *out_count);

int lc_pairs_within_pbc(const double *xyz, size_t n, const lc_cell *simbox,
                        const int *pbc, double cutoff, const int *mask,
                        double cell_hint, int half, int closed,
                        int exclude_self_images, lc_pair *out, size_t cap,
                        size_t *out_count);
```

`lc_pairs_open` is the Cartesian half list of an open cluster: `i < j`,
shift zero, squared distance strictly below `cutoff * cutoff`.
`lc_pairs_within_pbc` is that list with a periodicity mask.
`pbc[k]` nonzero keeps axis `k` periodic. A null `pbc` is fully
periodic and is `lc_pairs_within_rows`. An open axis is replaced by a
unit normal of the periodic rows, however long the stored row is, and
is binned on the occupied Cartesian cells of that lattice. It is not
padded into a periodic box. A fully periodic cell whose face width
is zero or non-finite returns nonzero. A positive finite width is not
rejected by its ratio to the longest edge. A width that needs more
than 2^24 images, or whose estimated row buffer does not fit, returns
nonzero with the image-count error. The mesh edge is clamped to the
shortest width, so a face much shorter than the other edges can exceed
the bin cap at every cutoff and returns the mesh error. When both caps
hold, including a short face no shorter than the cutoff, the call
returns the pairs. The partner stencil is capped at 2^31 slots,
enough for a reach of two bins on every axis of a mesh at the bin cap.
A larger reach box returns the image-count error and is not stored.
`lc_stencil_builds` counts partner stencils that were built. A stencil
that is reused does not increment it. A fully open stencil is reused
by every call with the same cutoff and bin edge, wherever the atoms
sit. With a periodic axis it is reused while the atoms stay inside the
same bounding bins.

```c
int lc_pairs_within_csr(const double *xyz, size_t n, const lc_cell *simbox,
                        const int *pbc, double cutoff, const int *mask,
                        double cell_hint, int half,
                        int *out_offsets, size_t cap_offsets,
                        int *out_cols, double *out_d2, size_t cap_cols,
                        size_t *need_offsets, size_t *need_cols);
```

`lc_pairs_within_csr` writes the cutoff neighbours of each point as compressed sparse row (CSR) rows.
Row `i` is `out_cols[out_offsets[i] .. out_offsets[i + 1]]`.
It holds every `j != i` with an image strictly within `cutoff`, once, in ascending order.
On a periodic axis that is the minimum-image distance, also when `cutoff` is past half the box, where one atom meets another through several images.
A periodic image of `i` is not listed.
`half` nonzero keeps `j > i` only.
`out_d2`, if non-null, receives the squared distance of the nearest image of each column.
A masked-out point has an empty row and appears in no row.
`pbc` and `mask` are those of `lc_pairs_within_pbc`.
`simbox` may be null when every axis is open.

| Call | Result |
| --- | --- |
| `out_offsets`, `out_cols`, `out_d2` all null | Query: sets `*need_offsets = n + 1` and `*need_cols`, returns 0 |
| `cap_offsets >= n + 1` and `cap_cols >= *need_cols` | Writes the rows, sets both counts, returns 0 |
| Either buffer short | Sets both counts, writes nothing, returns nonzero |
| `n == 0` | Returns 0 with one offset, `0` |
| Bad cutoff, non-finite coordinate, null count pointer, more than `INT_MAX` columns | Returns nonzero with `lc_last_error` set |

A query or a short buffer keeps its rows on the calling thread, like the other count queries.
The next call there with the same inputs bit for bit copies them out without searching again.
A short buffer with a null `out_d2` keeps no distances, so a next call that asks for them searches again.
A buffer large enough on the first call takes the rows straight from the search.
The distances are computed only when `out_d2` is non-null.
The rows and distances are the same bits at every `lc_set_threads` width and SIMD path.
On a periodic cell each point gathers its row from the bins around it, a bin at a time on the pool, and one copy lays the rows out in point order.
No hit is buffered and no step sorts the whole list.
A cell with an open axis is searched on the calling thread, and its rows are then built on the pool.
`pairs_within_csr` is the Rust entry and fills a `PairCsr`.

## ABI stamp, operations table, and capabilities

```c
#define LC_ABI_MAJOR 1
#define LC_ABI_MINOR 2
#define LC_ABI_LAYOUT_REVISION 2

typedef struct lc_abi {
  uint32_t size;
  uint16_t major;
  uint16_t minor;
  uint16_t layout_revision;
  uint16_t reserved;
} lc_abi;

int32_t lc_abi_stamp(lc_abi *out);
int32_t lc_abi_compatible(const lc_abi *host);
int32_t lc_row_ops_get(lc_row_ops *out);
```

These three symbols discover the ABI and the fixed-cutoff operations table.
The optional per-point functions reuse an existing grid and leave that table unchanged.

```c
int32_t lc_row_point_within(const lc_row_grid *grid, uint64_t i,
                            double radius, int32_t half, lc_row_visit visit,
                            void *user);
int32_t lc_row_point_shell(const lc_row_grid *grid, uint64_t i,
                           double inner_squared, double radius, int32_t half,
                           lc_row_visit visit, void *user);
```

Both functions inherit the grid's boundary convention and image shifts.
The radius must be finite, positive, and at most the grid cutoff.
A shell visits only images with squared distance strictly greater than `inner_squared`.
A host that loads the library at run time can check for the two symbols by name.

The `LC_ABI_*` constants are the ABI of the header a host compiled against.
`lc_abi_stamp` writes the ABI of the library in the process through `out`, whose `size` the host sets to `sizeof(lc_abi)` first.
`lc_abi_compatible` returns 1 when that library serves a host compiled against `*host`: the same major and the same layout revision.
It returns 0 otherwise, for a null `host`, and for a `size` that does not reach `layout_revision`.
The minor is informational and is not compared.
It grows when an operation or a capability is added, and a host finds out what a library has from the null members of the table and from `lc_caps`.
The layout revision covers the frozen layouts: `lc_row`, `lc_row_cursor`, `lc_cell`, and `lc_abi`.
`linkcell.h` asserts their sizes and offsets at compile time, so a translation unit that packs them another way does not compile.
Every other struct of this section starts with its own `size` and can grow at the end without a new revision.

A size-prefixed struct the library writes (`lc_abi`, `lc_row_ops`, `lc_caps`, `lc_row_info`) works one way.
The host sets `size` to the `sizeof` it compiled.
The library zeroes that many bytes, writes the members that fit, and sets `size` to the bytes they take.
A member the host knows and the library does not is therefore zero, whether or not the host cleared the struct.
A size-prefixed struct the library reads (`lc_row_build`, `lc_row_request`) is zeroed by the host before it fills it, and a member past the host's size reads as zero.

```c
typedef struct lc_row_ops {
  uint32_t size;
  uint32_t reserved;
  int32_t (*build)(const lc_row_build *args, lc_row_grid **out);
  int32_t (*build_request)(const lc_row_request *args, int32_t *out_half,
                           lc_row_grid **out);
  int32_t (*update)(lc_row_grid *grid, const lc_row_build *args);
  void (*free)(lc_row_grid *grid);
  int32_t (*info)(const lc_row_grid *grid, lc_row_info *out);
  int32_t (*bound)(const lc_row_grid *grid, uint64_t *out);
  int32_t (*rows)(const lc_row_grid *grid, uint64_t begin, uint64_t end,
                  int32_t half, lc_row_visit visit, void *user);
  int32_t (*point)(const lc_row_grid *grid, uint64_t i, int32_t half,
                   lc_row_visit visit, void *user);
  int32_t (*cursor)(const lc_row_grid *grid, uint64_t begin, int32_t half,
                    lc_row_cursor *out);
  int32_t (*fill)(const lc_row_grid *grid, lc_row_cursor *cursor,
                  uint64_t end, lc_row *out, uint64_t cap, uint64_t *count);
  const char *(*last_error)(void);
  int32_t (*capabilities)(lc_caps *out);
} lc_row_ops;

typedef struct lc_caps {
  uint32_t size;
  int32_t open_axes;
  int32_t closed_periodic;
  int32_t row_stop;
  int32_t threads;
  int32_t request_fields;
} lc_caps;
```

A null member of the table is an operation this library does not have: one a newer header knows and an older library lacks, or `build_request` in a library built without the `request` feature.
A host checks the members it needs when it is set up and reports a missing one then.
A member is appended and never changes its signature.

`lc_caps` holds the behaviours a null member cannot express.
A call that needs a capability the library reports as 0 returns `LC_STATUS_UNSUPPORTED`.
It never returns a different list.

| Member | Meaning |
| --- | --- |
| `open_axes` | 1 when a build accepts a cell with an open axis |
| `closed_periodic` | 1 when a build accepts `LC_BOUNDARY_CLOSED` on a fully periodic cell |
| `row_stop` | 1 when a nonzero return of the visitor stops a walk |
| `threads` | 1 when binning may run on the pool `lc_set_threads` sets |
| `request_fields` | How many fields of `NeighborRequest` the request entry knows, counted from ordinal 0; 0 without request support. A field past that count is ignored |

### Status

Every operation but `free` and `last_error` returns an `int32_t`.
A host decides on the code.
`last_error` is a sentence for a person, and its wording is not part of the ABI.

| Code | Value | Meaning |
| --- | --- | --- |
| `LC_STATUS_OK` | 0 | Success |
| `LC_STATUS_STOPPED` | 1 | The visitor returned nonzero and the walk stopped. Only `rows` and `point` return it, and nothing else returns 1 |
| `LC_STATUS_TOO_MANY_CELLS` | 2 | A periodic cell far longer than its shortest width. The geometry is valid, and a host can still take every pair as a candidate |
| `LC_STATUS_OVERFLOW` | 3 | Points too far apart for a bin index. A host can still take every pair as a candidate |
| `LC_STATUS_TOO_MANY_IMAGES` | 4 | The radius needs more images or a larger stencil than the caps allow |
| `LC_STATUS_NON_FINITE` | 5 | A coordinate is not finite |
| `LC_STATUS_BAD_CELL` | 6 | The cell is outside the contract of the Cell section, or a periodic face width is zero or not finite |
| `LC_STATUS_EMPTY` | 7 | No points |
| `LC_STATUS_BAD_CUTOFF` | 8 | The cutoff is not finite and positive, or the skin not finite and non-negative |
| `LC_STATUS_NULL` | -1 | A required pointer is null |
| `LC_STATUS_BAD_SIZE` | -2 | A size-prefixed struct is smaller than the members the call reads |
| `LC_STATUS_TOO_LARGE` | -3 | The point count is above `INT32_MAX`, or a byte count does not fit `size_t` |
| `LC_STATUS_RANGE` | -4 | A point index past the grid, a range whose begin is past its end, or a cursor past the end of its read |
| `LC_STATUS_STALE` | -5 | The cursor was made before the grid was last built or updated, or for another grid |
| `LC_STATUS_BUSY` | -6 | An update during a walk or a fill of the same grid |
| `LC_STATUS_UNSUPPORTED` | -7 | The call needs a capability the library reports as 0 |
| `LC_STATUS_BAD_ARGUMENT` | -8 | An unknown boundary, or a request that does not decode or contradicts the call |
| `LC_STATUS_INTERNAL` | -9 | A defect in the library, a panic included. No panic crosses into C |

A positive code above 1 is a geometry the call cannot serve.
A negative code is a call that breaks this contract.
Either way no grid changes: a failed `build` writes null to `*out`, and a failed `update` leaves the grid with the bins, the epoch, and the cursors it had.
The other `lc_*` entries of `linkcell.h` return 1 for every failure.

An operation that returns `LC_STATUS_OK` or `LC_STATUS_STOPPED` clears the message of the calling thread, and any other return sets it.
`free` and `last_error` leave it alone.

### Ownership and threads

The host owns every buffer it passes and may release or change it as soon as the operation returns.
A grid copies what it needs from the positions, the cell, the periodic flags, and the mask before `build`, `build_request`, or `update` returns, and keeps no pointer of the host.
The library owns the grid, and `free` is the only way to release it.
`free` accepts null and returns nothing, because it cannot fail: a pointer that is not null must be a live handle, which the library cannot check.

`rows`, `point`, `fill`, `cursor`, `info`, and `bound` read a grid and write nothing in it.
Any number of threads may run them on one grid at once, on disjoint or overlapping ranges, each `fill` with its own cursor.
`update` and `free` need the grid to themselves.
Operations on different grids share no state, `build` included; binning may run on the pool `lc_set_threads` sets, which is one per process.
The message is one per thread.

## Row grid

```c
typedef struct lc_row_grid lc_row_grid;

typedef struct lc_row_build {
  uint32_t size;
  uint32_t boundary;
  const double *xyz;
  uint64_t n;
  const lc_cell *cell;
  const int32_t *mask;
  double cutoff;
  double skin;
  double bin_edge;
  int32_t periodic[3];
  int32_t exclude_self_images;
} lc_row_build;

typedef struct lc_row_info {
  uint32_t size;
  uint32_t boundary;
  uint64_t points;
  uint64_t bins;
  uint64_t epoch;
  double radius;
  int32_t periodic[3];
  int32_t exclude_self_images;
} lc_row_info;

typedef struct lc_row {
  int32_t i;
  int32_t j;
  int32_t shift[3];
  int32_t reserved;
  double vector[3];
  double dist2;
} lc_row;

typedef int32_t (*lc_row_visit)(void *user, const lc_row *row);

typedef struct lc_row_cursor {
  uint64_t point;
  uint64_t entry;
  uint64_t epoch;
  uint32_t half;
  uint32_t reserved;
} lc_row_cursor;
```

`lc_row_grid` is an incomplete type: a host holds the pointer `build` wrote and nothing else.

`build` bins the points of one cutoff search and keeps the bins.
It stores no pair.
Its one argument names every input, so no two of them can be exchanged by position.

| Member | Meaning |
| --- | --- |
| `boundary` | `LC_BOUNDARY_STRICT` (0) keeps `dist2 < radius²`, `LC_BOUNDARY_CLOSED` (1) keeps `dist2 <= radius²`. This member alone decides whether a pair exactly at the radius is a row |
| `xyz`, `n` | `n` packed `x y z` triples, with `n` at most `INT32_MAX` |
| `cell` | The lattice; not read, and may be null, when every axis is open |
| `mask` | Null, or `n` flags, nonzero to keep the point. A masked point has an empty row and is in no row |
| `cutoff`, `skin` | The radius is `cutoff + skin`, in the length unit of `xyz` and `cell`. The skin widens the search and changes nothing else |
| `bin_edge` | Edge of the bins; 0 or less leaves it to the library, which then uses the radius |
| `periodic` | Nonzero for an axis that takes periodic images, for a, b, c |
| `exclude_self_images` | Nonzero drops every row with `i == j`, the images of a point itself. The pair of a point with itself at zero shift is never a row |

`info` writes what a grid was bound to: the point and bin counts, the epoch, the radius, the boundary, the periodic axes, and the self-image flag.
`bound` writes an upper bound on the entries of every full row together: for each point, the points in the bins its row reads, less itself.
It reads the bin occupancy and computes no distance.
The half list holds at most `bound / 2 + bound % 2` entries.

`update` bins new points, a new cell, or a new query into an existing grid.
On success the grid has a new epoch.
On any nonzero return it is unchanged.
The first update of a grid allocates a second set of bins, because the new bins are made beside the old ones; a later update reuses the buffers of the set before last and allocates only when the points or the bins grow.
An update while a walk or a fill of the grid is running, on this thread from a visitor or on another thread, returns `LC_STATUS_BUSY`.

The epoch is a value no other build or update in the process has, of this grid or of another.
A cursor carries the epoch of the bins it was made for, so a read that resumes after an update, or on another grid, returns `LC_STATUS_STALE` and never a list that mixes two geometries.

### Walks

`rows` visits the rows of points `begin .. end` in ascending point order.
`visit(user, row)` runs on the calling thread once for every image of `row->j` within the radius of `row->i`.
`row->shift` and `row->dist2` are the shift and squared distance `lc_pairs_within_pbc` writes for that row, with the same bits.
`row->vector` is `r_j - r_i` with that shift applied and is always written; `dist2` is the value the radius test compared, and equals the squared length of `vector` up to rounding.
On a fully periodic cell the vector is taken from the positions folded into the cell, so it equals `r_j + S H - r_i` of the positions as given up to the rounding of that fold.
`row` points at storage of that one invocation and is valid until the callback returns.
`half` nonzero keeps the entries the half list has under `i`: `j > i`, and the self images whose first nonzero shift is negative.
On a full list the two entries of a pair hold opposite shifts, opposite vectors, and the same `dist2`.

Entries of one row come in bin order: the bins around the point, then the points inside each bin.
A row is not sorted by `j`.
That order depends on the grid alone, so a split into ranges changes neither a row nor the order inside it.
`point` is `rows` on `i .. i + 1`.

The visitor returns 0 to go on.
Any other value stops the walk, and the operation returns `LC_STATUS_STOPPED`, whatever the value was; a host that needs more than that keeps it behind `user`.
The visitor must not unwind and must not call `update` or `free` on the grid it is visiting.
It may read that grid or any other and build other grids.

`begin == end` visits nothing and returns `LC_STATUS_OK`.
`begin > end`, and an `end` past the points, return `LC_STATUS_RANGE` before any visit.

### Buffered reads

`cursor` writes a cursor at the first entry of the row of point `begin`, for the half list when `half` is nonzero, with the epoch of the grid.
`fill` copies entries into `out`, from the cursor up to the row of point `end`, at most `cap` of them, sets `*count`, and moves the cursor past them.
The entries and their order are those of `rows`, whatever the buffer length.
A point with no entry is passed over, so a call with `cap > 0` either writes an entry or leaves `cursor->point == end`, which ends the read.
A read that resumes inside a row walks that row again to its place.

`cap == 0` is a probe: `out` may be null, nothing is written, `*count` is 0, the cursor does not move, and the cursor and the range are still checked.

### From a request

```c
typedef struct lc_row_request {
  uint32_t size;
  uint32_t reserved;
  const double *xyz;
  uint64_t n;
  const int32_t *mask;
  const uint8_t *request;
  uint64_t request_len;
} lc_row_request;
```

`build_request` takes the declaration as a Cap'n Proto `NeighborRequest`, the struct of the shared potential schema, in the standard stream framing (segment table, then segments, not packed).
`schema/neighbor.capnp` holds that struct and `NeighborSystem`, copied field for field.
The positions and the mask travel beside it as buffers.

| Field | Read as |
| --- | --- |
| `cutoff`, `skin`, `cut` | As the schema defines `cut`. `neighborCutStrict` (0): rows have `dist2 < cutoff²`, and `skin` must be 0. `neighborCutLoose` (1): rows have `dist2 < (cutoff + skin)²`; with no skin, `dist2 <= cutoff²`, which is `LC_BOUNDARY_CLOSED` |
| `periodic` | Empty for a fully periodic cell, or three flags |
| `systems` | Exactly one, with `count == n` and `box` the nine lattice entries, rows a, b, c. An empty `box` is accepted when every axis is open |
| `format` | Must be `neighborFormatPairs` (0) |
| `mode` | Reserved; must not be 0 |
| `shell` | Written to `*out_half` when that is not null: 1 for `half`, 0 for `full`. The grid serves both, and the host passes the value to each read |
| `binEdge`, `origin`, `excludeSelfImages` | `bin_edge`, the cell origin, and `exclude_self_images` |
| `shifts`, `vectors`, `distances`, `cursor`, `limit` | Not read: they describe a stored reply |

A message that does not decode, and a request outside the table, return `LC_STATUS_BAD_ARGUMENT` with a sentence that names the field.
A field with an ordinal at or past `lc_caps.request_fields` is ignored, as Cap'n Proto ignores a field a reader does not know.
The Cargo feature `request` is on by default; a library built without it has a null `build_request` and reports `request_fields == 0`.

`RowGrid` is the Rust entry: `RowGrid::build`, `update`, `clear`, `for_rows`, and `for_point` take a closure over `&Row`, `try_for_rows` and `try_for_point` take one that returns `ControlFlow` to stop, and `fill_rows` reads into a slice from a `RowCursor`. `try_for_point_within` and `try_for_point_shell` use the same radius and visitor semantics as the C entry points.

## Vesin compatibility

`include/linkcell_vesin.h` declares `lc_vesin_neighbors` and
`lc_vesin_free`. Their device, options, and output structures have the
same layout as vesin's C API. `lc_vesin_neighbors` computes fully
periodic CPU lists in linkcell. It forwards a non-periodic list or a
CUDA list to the platform vesin library when that library is visible to
the loader.

```c
int32_t lc_vesin_neighbors(
    const double (*points)[3], size_t n_points,
    const double box[3][3], const bool periodic[3],
    struct lc_vesin_device device, struct lc_vesin_options options,
    struct lc_vesin_list *neighbors, const char **error_message);
void lc_vesin_free(struct lc_vesin_list *neighbors);
```

The caller zero-initializes the output list before its first call and
may pass it back to reuse its buffers. A zero return is success (and
sets `*error_message` to `NULL`). If `error_message` itself is `NULL`,
the call returns `1` immediately without writing it. Otherwise, on
failure, `error_message` receives a borrowed string. The output pointers
remain owned by the list and are valid until its next call or
`lc_vesin_free`. `lc_vesin_free` accepts a null pointer, releases a list
filled by linkcell, and zeros it. It must not receive a list allocated
by another vesin build.

`include/vesin_alias.c` supplies the unprefixed `vesin_neighbors` and
`vesin_free` names for drop-in use.

## Errors and version

```c
const char *lc_last_error(void);
const char *lc_version(void);
```

Both return pointers the caller leaves alone.
`lc_last_error` is the one thread-local error slot shared by the
status-returning `lc_*` calls in `linkcell.h` and the operations of `lc_row_ops`. It is `NULL` after a
successful call on that thread, or if none has failed yet.
Its pointer is valid until the next `lc_*` call on that thread, an operation of the table included.
`lc_version` returns the process-static version string and does not read or write the error slot.
Distinct searches may run concurrently; each thread reads its own error slot.

## C++ wrap

```cpp
namespace linkcell {
class Error : public std::runtime_error { /* status() is the C return */ };

struct Cell {
  std::array<double, 3> a, b, c, origin;
  static Cell ortho(double lx, double ly, double lz);
  static Cell from_vectors(std::array<double, 3> a, std::array<double, 3> b,
                           std::array<double, 3> c,
                           std::array<double, 3> origin = {});
  lc_cell raw() const;
};

class Neighbours {
  int neighbour(std::size_t i, std::size_t j) const; /* or -1 */
  double dist2(std::size_t i, std::size_t j) const;  /* unused NaN */
  std::size_t n() const;
  std::size_t k() const;
  const int *data() const;
  const double *distances() const;
};

void knearest_into(const double *xyz, std::size_t n, const Cell &cell,
                   std::size_t k, int *out, std::size_t out_len,
                   const int *mask = nullptr, double cell_hint = 0.0);

Neighbours knearest(const double *xyz, std::size_t n, const Cell &cell,
                    std::size_t k, const int *mask = nullptr,
                    double cell_hint = 0.0);

const char *version();

struct ShiftedPair {
  int i, j;
  std::array<int, 3> shift;
  double dist2;
};

std::vector<ShiftedPair> pairs_within(const double *xyz, std::size_t n,
                                      const Cell &cell, double cutoff,
                                      const int *mask = nullptr,
                                      double cell_hint = 0.0,
                                      bool half = false);

struct PairCsr {
  std::vector<int> offsets;
  std::vector<int> cols;
  std::vector<double> dist2;
};

void pairs_within_csr(const double *xyz, std::size_t n, const Cell &cell,
                      double cutoff, PairCsr &out, bool half = false,
                      const std::array<bool, 3> &periodic = {true, true, true},
                      const int *mask = nullptr, double cell_hint = 0.0,
                      bool with_dist2 = false);
}
```

The row grid, the ABI stamp, and the capabilities have the same shape in C++:

```cpp
namespace linkcell {
struct AbiStamp { std::uint16_t major, minor, layout_revision; };
constexpr AbiStamp header_abi() noexcept; /* LC_ABI_* of the header */
AbiStamp library_abi();                   /* lc_abi_stamp */
bool abi_compatible() noexcept;           /* lc_abi_compatible */

struct Capabilities {
  bool open_axes, closed_periodic, row_stop, threads;
  int request_fields;
};
Capabilities capabilities();

struct Row {
  std::size_t i, j;
  std::array<int, 3> shift;
  std::array<double, 3> vector;
  double dist2;
};

struct RowQuery {
  double cutoff = 0.0;
  double skin = 0.0;
  std::array<bool, 3> periodic{true, true, true};
  double cell_hint = 0.0;
  bool closed = false;
  bool exclude_self_images = false;
};

struct RowInfo {
  std::size_t points, bins;
  std::uint64_t epoch;
  double radius;
  std::array<bool, 3> periodic;
  bool closed, exclude_self_images;
};

struct RowCursor {
  std::size_t point, entry;
  std::uint64_t epoch;
  bool half;
};

class RowGrid { /* owns the handle; moves, does not copy */
public:
  RowGrid(const double *xyz, std::size_t n, const Cell &cell,
          const RowQuery &query, const std::int32_t *mask = nullptr);
  RowGrid(const std::vector<std::array<double, 3>> &xyz, const Cell &cell,
          const RowQuery &query, const std::int32_t *mask = nullptr);
  static RowGrid from_request(const double *xyz, std::size_t n,
                              const std::uint8_t *request,
                              std::size_t request_len,
                              const std::int32_t *mask = nullptr,
                              bool *half = nullptr);
  void update(const double *xyz, std::size_t n, const Cell &cell,
              const RowQuery &query, const std::int32_t *mask = nullptr);
  RowInfo info() const;
  std::size_t size() const;
  std::size_t bins() const;
  std::uint64_t candidate_bound() const;
  template <typename F>
  bool for_rows(std::size_t begin, std::size_t end, bool half, F &&visit) const;
  template <typename F>
  bool for_point(std::size_t i, bool half, F &&visit) const;
  template <typename F>
  bool for_point_within(std::size_t i, double radius, bool half,
                        F &&visit) const;
  template <typename F>
  bool for_point_shell(std::size_t i, double inner_squared, double radius,
                       bool half, F &&visit) const;
  RowCursor cursor(std::size_t begin, bool half) const;
  std::size_t fill_rows(RowCursor &cursor, std::size_t end,
                        std::vector<Row> &out, std::size_t most) const;
};
}
```

The per-point methods use `lc_row_point_within` and `lc_row_point_shell` with the same visitor conventions as `for_point`.
Before the first build it checks that the library serves the header, takes the table, and reads the capabilities, once per process.
A query the library reports it cannot serve throws with `LC_STATUS_UNSUPPORTED`.

`visit` takes a `const Row &`.
It returns void, or a bool that is false to stop the walk; any other return type does not compile, because an `int` would read as a C status, where nonzero stops, and as a bool, where nonzero goes on.
The `Row` lives for that one call, so a visitor copies what it keeps.
`for_rows` and `for_point` return true after a whole walk and false after a stop.
The closure is called through a static trampoline, so its body is compiled into the callback the C walk calls.
An exception thrown by `visit` stops the walk, does not cross the C frames, and is rethrown from `for_rows`.
A failure of the C call throws `linkcell::Error`, whose `status()` is the `LC_STATUS_*` code and whose text is the library's message.
A constructor that throws holds no handle.
`update` that throws leaves the grid as it was.
`fill_rows` appends at most `most` entries to `out` from a cursor made by `cursor(begin, half)` and moves the cursor; the read is done when `cursor.point == end`.
The output and the cursor change together: after a throw both are as they were before the call.
A cursor made before the last `update`, or by another grid, throws with `LC_STATUS_STALE`.
Every member of a moved-from grid but the destructor and assignment throws with `LC_STATUS_NULL`.

The const members read the grid and write nothing in it, so threads may call them on one grid at once, each `fill_rows` with its own cursor.
`update`, move, and destruction need the grid to themselves, and a visitor must not call them on the grid it is visiting.
The grid keeps no pointer of the caller.

`knearest` returns an owning packed `Neighbours` (`n * k` ints).
`knearest_into` writes a caller buffer and requires `out_len == n * k`.
Neither returns `std::vector<std::vector<int>>`.
Failure throws `linkcell::Error`, and `Neighbours::neighbour` and
`Neighbours::dist2` throw `std::out_of_range` when `i >= n()` or `j >= k()`.
Requires C++17.

`ShiftedPair` has the layout of `lc_pair`.
`pairs_within` queries the count, then `lc_pairs_within_rows` writes the returned vector from that same search.
`pairs_within_csr` calls `lc_pairs_within_csr` into the capacity `out` already holds.
When that is short it resizes `out` and copies the kept rows, so a reused `PairCsr` costs one search per frame.

## Partition

`lc_cell_grid` writes `nx, ny, nz`, three bin widths, and one point count per cell.
`lc_cell_graph` adds the compressed sparse row (CSR) of the periodic adjacency.
Edge weights are pair counts from `lc_pairs_within` with `half` set.
`lc_partition` writes one domain id per cell.
`method` is 0 Morton, 1 Hilbert, 2 recursive coordinate bisection (RCB), 3 Hilbert plus Fiduccia-Mattheyses, 4 bisection plus that pass, 5 Scotch, 6 multilevel, 7 parallel Scotch.
`balance <= 0` (including `-INFINITY`) selects `1 + parts * w_max / total`, where `w_max` is the heaviest cell weight and `total` is the sum of the cell weights; `NaN`, `+INFINITY`, a value in `(0, 1)`, or a value that scales past `UINT64_MAX` fails.
That is the tightest bound a cell-aligned cut can promise, and it is the ratio the d-SEAMS domain driver derives per frame.
`device` nonzero runs the curve split on the CUDA device and returns nonzero when no device is loaded, the device call failed, the method is not a curve, the split disagrees with the host weights, or a domain id is greater than or equal to the part count.
`lc_halo_width` writes three bin radii for `cutoff * depth`.
`lc_halo` writes the ghost cell ids.

A null weight or domain pointer queries the count.
The C++ wrappers are `linkcell::partition`, `linkcell::halo_width`, and `linkcell::halo`.

`lc_partition_weights` assigns domains from caller-supplied weights.
`nxyz` is `nx, ny, nz`.
`weight` has one count per cell, in the order `((iz * ny) + iy) * nx + ix`.
`method` and `balance` follow `lc_partition`.
A plain bisection reads the weights and not the pair arcs.
`out_domain` receives one domain per cell.

`lc_mesh_cut` writes the same domain ids and also the bin of each point.
A null `out_domain` queries `*out_ncell` and leaves the other buffers alone.
On a fill, `out_nxyz` is three ints, `out_width` is three bin widths, `out_domain` is one domain per cell, and `out_point_cell` is one bin per point.

`lc_owned_mask` writes 2 for an owned point and 1 for a point in a cell the owned walk paints.
`width` is three bin radii.
`lc_within_reach` writes 2 for an owned point and 1 for a ghost within `reach` of an owned atom.

`lc_scotch_part` and `lc_ptscotch_part` are the serial and parallel Scotch entry points.
They are compiled with the `scotch` and `ptscotch` features.
Both features are off by default.
See [features](features.md).

## k-nearest graph

```c
int lc_knearest_csr(const double *xyz, size_t n, const lc_cell *simbox,
                    size_t k, const int *mask, double cell_hint,
                    int mutual, int *out_offsets,
                    int *(*alloc)(void *, size_t), void *ctx);
```

Inputs and argument errors match `lc_knearest`, including the non-finite coordinate and origin check.
`out_offsets` has length `n + 1`.
`alloc(ctx, total)` is called once, from any thread of the search, and returns `total` writable ints for the columns.
A null return fails the call.
With `mutual` nonzero, row `i` holds every `j` that row `i` lists and that lists `i`: the lower indices ascending, then the higher ones nearest first.
Otherwise an edge that both rows list is stored from the lower index, and an edge that one row lists is stored from that row.
A row holds edges from lower rows ascending, then its own nearest first, then edges from higher rows ascending.
The search, the degrees, and the fill run in one parallel region.
`knearest_csr` is the Rust entry and returns `(offsets, columns)`.

## Thread width

`lc_set_threads(n)` chooses the width of later searches.
`n == 0` leaves the width unset: the search starts on the calling thread, and Rayon and OpenMP keep their own widths.
`n == 1` runs the whole search on the calling thread and starts no thread.
`n < 0` selects one thread.
`lc_num_threads` returns the selected width, or the global pool width when the selection is unset.

`lc_set_places(cpus, n)` records CPUs that Rayon workers may use.
Every worker may run on any CPU in the list.
A pool that has already started keeps the CPUs it was built with.
`n <= 0` is ignored.

`lc_for_slabs(n, ctx, cb)` calls `cb(ctx, begin, end)` over disjoint spans of `0..n` on that pool.
One thread runs the whole span on the caller.
The spans cover `0..n` exactly once.

`lc_team_run` runs `nstages` stages in one parallel region on the same pool.
Stage `s` is `chunks[s]` calls of `fn_(ctx, s, chunk, worker)`, in any order and on any worker.
Every chunk of a stage returns before any chunk of the next stage starts.
`worker` is fixed for one worker during the call and is below `lc_team_width`.
A null `fn_`, or a null `chunks` when `nstages > 0`, returns nonzero.
`nstages == 0` returns 0.
The callback must not unwind.

`lc_set_continuation(ctx, cb)` runs `cb` at the end of this thread's next `lc_knearest`, still inside its pool.
A null `cb` clears the hook.
The hook belongs to the calling thread, and a search runs the hook set on the thread that started it.
The search leaves the hook in place. The caller clears it.

`void lc_knn_shutdown(void)` joins the standing k-nearest worker team before
library unload. It is safe to call repeatedly, and a later query starts
a new team. The symbol is present when the `parallel` build uses the
OpenMP-compatible pthread team.

## Device hook

`lc_set_gpu_curve_split` installs the device curve split used when `lc_partition` is called with `device` nonzero.
The GPU library calls it from a static initializer when that library is loaded.
A null function removes the hook, and the device partition then reports that no device is loaded.

## Rust errors (same crate)

`linkcell::Error`:

| Variant | Meaning |
| --- | --- |
| `ZeroK` | `k == 0` |
| `BadBox` | A box length is not strictly positive, or H is singular |
| `Empty` | The point list is empty |
| `BufferSize` | `knearest_into` / `out` length is not `n * k` |
| `MaskLen` | `mask` is `Some` and `mask.len() != n` |
| `TooManyCells` | linked-cell mesh overflows the bin cap |
| `BadCutoff` | `cutoff` is not finite and strictly positive |
| `BadNdRadius` | ND query radius is not finite or is negative |
| `BadNdEps` | ND DBSCAN epsilon is not finite and strictly positive |
| `BadNdMinPts` | ND DBSCAN `min_pts` is zero |
| `Overflow` | A size, index, graph weight, open-cell coordinate, or periodic image offset does not fit its representation (`n * k overflows`) |
| `NdProduct` | `n * d` does not fit in `usize` (`n * d overflows`) |
| `DistanceOverflow` | An N-dimensional distance overflowed binary64 (`distance overflowed`) |
| `BadPartition` | The part count is zero, or the balance bound is not usable |
| `BadGraph` | The cell graph must be a square compressed sparse row (CSR) of that grid |
| `NoDevice` | A device curve split was requested and no device is loaded, the device call failed, or the method is not a curve. `partition_graph` returns this whenever a device is requested, including when a device is loaded and the method is a curve |
| `ScotchDisabled` | Scotch support was not compiled in |
| `TooManyImages` | The periodic image count exceeds 2^24 |
| `Degenerate` | A periodic face width is zero or non-finite (`periodic cell is degenerate: a face width is zero or non-finite`). A positive finite width is cutoff-aware and uses the image and bin caps. An open axis is replaced before this test |
| `Partial` | A non-CUDA kind with an open axis and no `libvesin` loaded. Kind 2 is CUDA. With no `libvesin`, `lc_vesin_neighbors` returns this for any other kind when an axis is open, and returns `Device` for CUDA even then. `NeighborCalc::compute` returns this whenever an axis is open |
| `Device` | CUDA (kind 2) with no `libvesin` loaded, even when an axis is open (`this device needs libvesin.so on the loader path`) |
| `UnknownDevice` | An all-periodic device kind other than 0, 1, or 2, whether or not `libvesin` is loaded (`unknown or unsupported all-periodic device kind`) |
| `Padded` | A point has more neighbours than the requested pad |
| `NonFinite` | A coordinate is not finite. `knearest`, `knearest_into`, `knearest_into_d2`, `knearest_into_many`, `knearest_csr`, `knearest_brute` (and through them `lc_knearest`, `lc_knearest_d2`, `lc_knearest_many`, `lc_knearest_csr`), `pairs_within_pbc`, `pairs_within_csr`, `pairs_open`, and the partition entry points return this variant. The k-nearest entries also return it for a non-finite cell origin |
| `DeviceMismatch` | The device curve split disagreed with the host weights, or a domain id is greater than or equal to the part count |
| `ScotchFailed` | The Scotch library rejected the graph |
| `BadDimensions` | N-dimensional row-major shape is inconsistent |
| `BadPeriod` | N-dimensional period value is not finite and strictly positive |
| `IndexOutOfRange` | N-dimensional point index is outside the indexed range |

All status-returning C ABI calls currently return `0` on success and `1` on
failure; error detail is carried by `lc_last_error()`.

`Error::Empty` is not a wrong-length buffer.
`knearest` returns `ZeroK`, `Empty`, `MaskLen`, `Overflow`, `NonFinite`, and `TooManyCells`. `TooManyCells` is also a box at least 10^7 bin edges across: the walk would not certify the neighbours.
`knearest_csr` returns the same variants.
`knearest_into`, `knearest_into_d2`, and `knearest_into_many` return them and `BufferSize`.
`knearest_brute` returns `ZeroK`, `Empty`, `NonFinite`, and `Degenerate`.
A non-finite lattice vector is `BadBox` from the `Cell` constructor, before any search.
`pairs_within` returns `BadCutoff`, `Empty`, `MaskLen`, `Overflow`,
`TooManyImages`, `TooManyCells`, and `Degenerate`. Its `Overflow` cases include a
point count above `u32::MAX` and a relative periodic image offset that
does not fit the stored shift.
`pairs_within_pbc` and `pairs_open` also return `NonFinite` for a non-finite coordinate.
On an open or mixed cell their `Overflow` is a bin floor, a relative image, or
`shift + image_i - image_j` (and its negation on a full list) that does not fit in `i32`.
`TooManyImages` on an open or mixed cell is also a stencil reach `ceil(cutoff / edge)`
that is not finite or above `i32::MAX - 2`.
`TooManyCells` on an open or mixed cell, including `pairs_open`, is an occupied
axis span that is not a positive `i32`, or a mesh of more than 2^24 cells.
`halo_width` returns `BadCutoff` when `cutoff` is not finite or is negative, or when
`cutoff * depth` is not finite, and `Overflow` when a positive length over a positive
width is not finite or its ceiling does not fit in `u32`.
`replicate_graph` returns `Overflow` when a replicated neighbour index does not fit in `u32`.
Positions and cell vectors share one length unit.
`dist2` is that unit squared.
`cutoff` and `cell_hint` are lengths in that unit.

Walk, stop rule, and cost: [algorithm](algorithm.md).
Features and instruction-set builds: [features](features.md).
