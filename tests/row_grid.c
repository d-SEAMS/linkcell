/* A host that compiles against the linkcell headers alone and takes the
 * library at run time: no linkcell symbol is linked. The path of the
 * shared library is argv[1], or LINKCELL_LIBRARY. Three symbols are
 * resolved by name: the ABI stamp, the compatibility check, and the
 * table of row-grid operations. Every row-grid call goes through the
 * table, whose null members are operations the library lacks. Every row
 * of a kept grid is compared with lc_pairs_within_pbc on orthorhombic,
 * triclinic, mixed, and open cells, by visit and by buffer, and each
 * misuse is checked for its status code.
 * Exit 0 on success; a failure prints its line and exits 1. */
#include <dlfcn.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "linkcell.h"

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, \
                    #cond);                                                  \
            exit(1);                                                         \
        }                                                                    \
    } while (0)

/* The entry points this host resolves by name. */
static struct {
    int32_t (*abi_stamp)(lc_abi *);
    int32_t (*abi_compatible)(const lc_abi *);
    int32_t (*row_ops_get)(lc_row_ops *);
    /* The pair list the rows are compared with. */
    const char *(*version)(void);
    int (*pairs_within_pbc)(const double *, size_t, const lc_cell *,
                            const int *, double, const int *, double, int,
                            int, int, lc_pair *, size_t, size_t *);
} lc;

/* Every row-grid operation, from lc_row_ops_get. */
static lc_row_ops ops;

static void *symbol(void *lib, const char *name) {
    void *found = dlsym(lib, name);
    if (found == NULL) {
        fprintf(stderr, "missing symbol %s\n", name);
        exit(1);
    }
    return found;
}

/* A function pointer through an object pointer, as dlsym returns it. */
#define LOAD(member, name)                    \
    do {                                      \
        void *sym_ = symbol(lib, name);       \
        memcpy(&lc.member, &sym_, sizeof sym_); \
    } while (0)

static uint64_t rng_state = UINT64_C(0x9e3779b97f4a7c15);

static double next(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return (double)(rng_state >> 11) / 9007199254740992.0;
}

typedef struct {
    lc_pair *rows;
    size_t count;
    size_t cap;
    /* Stop when this many rows are held; zero never stops. */
    size_t stop_after;
    /* Largest |vector . vector - dist2| seen. */
    double worst;
} seen_t;

static int32_t collect(void *user, const lc_row *row) {
    seen_t *seen = (seen_t *)user;
    CHECK(seen->count < seen->cap);
    CHECK(row->reserved == 0);
    lc_pair *out = &seen->rows[seen->count++];
    out->i = row->i;
    out->j = row->j;
    memcpy(out->shift, row->shift, sizeof out->shift);
    out->dist2 = row->dist2;
    const double sq = row->vector[0] * row->vector[0] +
                      row->vector[1] * row->vector[1] +
                      row->vector[2] * row->vector[2];
    const double off = sq > row->dist2 ? sq - row->dist2 : row->dist2 - sq;
    if (off > seen->worst) {
        seen->worst = off;
    }
    return seen->count == seen->stop_after ? 7 : 0;
}

/* What an update from inside a walk returned. */
typedef struct {
    lc_row_grid *grid;
    const lc_row_build *args;
    int32_t status;
} reenter_t;

static int32_t reenter(void *user, const lc_row *row) {
    reenter_t *state = (reenter_t *)user;
    (void)row;
    state->status = ops.update(state->grid, state->args);
    return 1;
}

static lc_row_build build_args(const double *xyz, size_t n,
                               const lc_cell *cell, const int32_t *pbc,
                               double cutoff) {
    lc_row_build args;
    memset(&args, 0, sizeof args);
    args.size = (uint32_t)sizeof args;
    args.boundary = LC_BOUNDARY_STRICT;
    args.xyz = xyz;
    args.n = n;
    args.cell = cell;
    args.cutoff = cutoff;
    memcpy(args.periodic, pbc, sizeof args.periodic);
    return args;
}

static int by_row(const void *a, const void *b) {
    const lc_pair *x = (const lc_pair *)a;
    const lc_pair *y = (const lc_pair *)b;
    if (x->i != y->i) {
        return x->i < y->i ? -1 : 1;
    }
    if (x->j != y->j) {
        return x->j < y->j ? -1 : 1;
    }
    for (int k = 0; k < 3; ++k) {
        if (x->shift[k] != y->shift[k]) {
            return x->shift[k] < y->shift[k] ? -1 : 1;
        }
    }
    return 0;
}

static int same_rows(const lc_pair *a, const lc_pair *b, size_t count) {
    for (size_t k = 0; k < count; ++k) {
        if (a[k].i != b[k].i || a[k].j != b[k].j ||
            memcmp(a[k].shift, b[k].shift, sizeof a[k].shift) != 0 ||
            memcmp(&a[k].dist2, &b[k].dist2, sizeof(double)) != 0) {
            return 0;
        }
    }
    return 1;
}

/* Rows of the grid, half and full, against the pair list; single points
 * and split ranges against the whole walk; an early stop; the misuses. */
static void parity(const char *name, const lc_cell *cell, const int32_t *pbc,
                   size_t n, double lo, double hi, double cutoff) {
    double *xyz = (double *)malloc(3 * n * sizeof *xyz);
    CHECK(xyz != NULL);
    for (size_t i = 0; i < n; ++i) {
        const double s[3] = {lo + (hi - lo) * next(), lo + (hi - lo) * next(),
                             lo + (hi - lo) * next()};
        xyz[3 * i] = s[0] * cell->ax + s[1] * cell->bx + s[2] * cell->cx;
        xyz[3 * i + 1] = s[0] * cell->ay + s[1] * cell->by + s[2] * cell->cy;
        xyz[3 * i + 2] = s[0] * cell->az + s[1] * cell->bz + s[2] * cell->cz;
    }
    /* The grid copies what it needs: it is built from copies that are
     * overwritten and released before the first read. */
    double *lent = (double *)malloc(3 * n * sizeof *lent);
    lc_cell *lent_cell = (lc_cell *)malloc(sizeof *lent_cell);
    CHECK(lent != NULL && lent_cell != NULL);
    memcpy(lent, xyz, 3 * n * sizeof *lent);
    *lent_cell = *cell;
    lc_row_build args = build_args(lent, n, lent_cell, pbc, cutoff);
    lc_row_grid *grid = NULL;
    if (ops.build(&args, &grid) != LC_STATUS_OK) {
        fprintf(stderr, "%s: build: %s\n", name, ops.last_error());
        exit(1);
    }
    CHECK(grid != NULL);
    CHECK(ops.last_error() == NULL);
    memset(lent, 0xff, 3 * n * sizeof *lent);
    memset(lent_cell, 0xff, sizeof *lent_cell);
    free(lent);
    free(lent_cell);
    args = build_args(xyz, n, cell, pbc, cutoff);

    lc_row_info info;
    memset(&info, 0, sizeof info);
    info.size = (uint32_t)sizeof info;
    CHECK(ops.info(grid, &info) == LC_STATUS_OK);
    CHECK(info.size == sizeof info && info.points == n && info.bins > 0);
    CHECK(info.radius == cutoff && info.boundary == LC_BOUNDARY_STRICT);
    CHECK(info.epoch != 0 && info.exclude_self_images == 0);
    for (int k = 0; k < 3; ++k) {
        CHECK((info.periodic[k] != 0) == (pbc[k] != 0));
    }
    uint64_t bound = 0;
    CHECK(ops.bound(grid, &bound) == LC_STATUS_OK);
    for (int half = 0; half < 2; ++half) {
        size_t count = 0;
        CHECK(lc.pairs_within_pbc(xyz, n, cell, pbc, cutoff, NULL, 0.0, half,
                                  0, 0, NULL, 0, &count) == 0);
        CHECK(count > 0);
        lc_pair *want = (lc_pair *)malloc(count * sizeof *want);
        lc_pair *whole = (lc_pair *)malloc(count * sizeof *whole);
        lc_pair *split = (lc_pair *)malloc(count * sizeof *split);
        CHECK(want != NULL && whole != NULL && split != NULL);
        size_t wrote = 0;
        CHECK(lc.pairs_within_pbc(xyz, n, cell, pbc, cutoff, NULL, 0.0, half,
                                  0, 0, want, count, &wrote) == 0);
        CHECK(wrote == count);

        seen_t seen = {whole, 0, count, 0, 0.0};
        CHECK(ops.rows(grid, 0, n, half, collect, &seen) == LC_STATUS_OK);
        CHECK(ops.last_error() == NULL);
        CHECK(seen.count == count);
        /* The occupancy bound covers the full list, and its half, rounded
         * up, the half list. */
        CHECK(half != 0 || bound >= count);
        CHECK(half == 0 || bound / 2 + bound % 2 >= count);
        /* The vector is the difference dist2 was squared from; a compiler
         * that fuses the multiply-adds here rounds the sum differently. */
        CHECK(seen.worst <= 1.0e-12 * cutoff * cutoff);

        /* A third by range, a third point by point, the rest by range. */
        seen_t parts = {split, 0, count, 0, 0.0};
        const size_t a = n / 3;
        const size_t b = 2 * n / 3;
        CHECK(ops.rows(grid, 0, a, half, collect, &parts) == LC_STATUS_OK);
        for (size_t i = a; i < b; ++i) {
            CHECK(ops.point(grid, i, half, collect, &parts) == LC_STATUS_OK);
        }
        CHECK(ops.rows(grid, b, n, half, collect, &parts) == LC_STATUS_OK);
        CHECK(parts.count == count);
        CHECK(same_rows(split, whole, count));

        /* The same rows through a buffer of 29, one call per buffer. */
        lc_row block[29];
        lc_row_cursor cursor;
        CHECK(ops.cursor(grid, 0, half, &cursor) == LC_STATUS_OK);
        CHECK(cursor.point == 0 && cursor.entry == 0 &&
              cursor.epoch == info.epoch && cursor.half == (uint32_t)half);
        /* A probe writes nothing and leaves the cursor where it is. */
        uint64_t got = 99;
        CHECK(ops.fill(grid, &cursor, n, NULL, 0, &got) == LC_STATUS_OK);
        CHECK(got == 0 && cursor.point == 0 && cursor.entry == 0);
        size_t filled = 0;
        while (cursor.point < n) {
            CHECK(ops.fill(grid, &cursor, n, block, 29, &got) == LC_STATUS_OK);
            CHECK(got <= 29);
            CHECK(got > 0 || cursor.point == n);
            for (size_t k = 0; k < got; ++k) {
                CHECK(filled < count);
                CHECK(block[k].i == whole[filled].i &&
                      block[k].j == whole[filled].j &&
                      block[k].reserved == 0 &&
                      memcmp(block[k].shift, whole[filled].shift,
                             sizeof block[k].shift) == 0 &&
                      memcmp(&block[k].dist2, &whole[filled].dist2,
                             sizeof(double)) == 0);
                ++filled;
            }
        }
        CHECK(filled == count);

        /* Whatever nonzero value the visitor returns, a stop is
         * LC_STATUS_STOPPED, with no message. */
        seen_t some = {split, 0, count, 3, 0.0};
        CHECK(ops.rows(grid, 0, n, half, collect, &some) == LC_STATUS_STOPPED);
        CHECK(ops.last_error() == NULL);
        CHECK(some.count == 3);
        CHECK(same_rows(split, whole, 3));

        qsort(want, count, sizeof *want, by_row);
        qsort(whole, count, sizeof *whole, by_row);
        if (!same_rows(whole, want, count)) {
            fprintf(stderr, "%s half=%d: rows differ from the pair list\n",
                    name, half);
            exit(1);
        }
        printf("%s half=%d: %zu rows\n", name, half, count);
        free(want);
        free(whole);
        free(split);
    }
    /* Past the end, a range that begins past its end, no callback. */
    seen_t none = {NULL, 0, 0, 0, 0.0};
    CHECK(ops.rows(grid, 0, n + 1, 0, collect, &none) == LC_STATUS_RANGE);
    CHECK(strcmp(ops.last_error(), "point index is out of range") == 0);
    CHECK(ops.rows(grid, 5, 4, 0, collect, &none) == LC_STATUS_RANGE);
    CHECK(ops.rows(grid, 4, 4, 0, collect, &none) == LC_STATUS_OK);
    CHECK(ops.point(grid, n, 0, collect, &none) == LC_STATUS_RANGE);
    CHECK(ops.rows(grid, 0, n, 0, NULL, &none) == LC_STATUS_NULL);
    CHECK(strcmp(ops.last_error(), "null pointer") == 0);
    CHECK(none.count == 0);

    /* An update that fails leaves the grid, its epoch, and its cursors
     * as they were. */
    lc_row_cursor held;
    CHECK(ops.cursor(grid, 0, 0, &held) == LC_STATUS_OK);
    lc_row_build bad = args;
    bad.cutoff = -1.0;
    CHECK(ops.update(grid, &bad) == LC_STATUS_BAD_CUTOFF);
    lc_row_info after;
    memset(&after, 0, sizeof after);
    after.size = (uint32_t)sizeof after;
    CHECK(ops.info(grid, &after) == LC_STATUS_OK);
    CHECK(after.points == n && after.epoch == info.epoch);
    lc_row one[1];
    uint64_t got = 0;
    CHECK(ops.fill(grid, &held, n, one, 1, &got) == LC_STATUS_OK && got == 1);
    /* An update from inside a walk is refused and changes nothing. */
    reenter_t again = {grid, &args, 0};
    CHECK(ops.rows(grid, 0, n, 0, reenter, &again) == LC_STATUS_STOPPED);
    CHECK(again.status == LC_STATUS_BUSY);
    CHECK(ops.info(grid, &after) == LC_STATUS_OK);
    CHECK(after.epoch == info.epoch);
    /* An update that succeeds gives a new epoch and refuses old cursors. */
    args.n = n / 2;
    CHECK(ops.update(grid, &args) == LC_STATUS_OK);
    CHECK(ops.info(grid, &after) == LC_STATUS_OK);
    CHECK(after.points == n / 2 && after.epoch != info.epoch);
    const lc_row_cursor before = held;
    CHECK(ops.fill(grid, &held, n / 2, one, 1, &got) == LC_STATUS_STALE);
    CHECK(got == 0 && memcmp(&held, &before, sizeof held) == 0);
    CHECK(ops.fill(grid, &held, n / 2, NULL, 0, &got) == LC_STATUS_STALE);
    ops.free(grid);
    free(xyz);
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : getenv("LINKCELL_LIBRARY");
    if (path == NULL) {
        fprintf(stderr, "usage: row_grid <liblinkcell>, or set LINKCELL_LIBRARY\n");
        return 2;
    }
    void *lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (lib == NULL) {
        fprintf(stderr, "dlopen %s: %s\n", path, dlerror());
        return 1;
    }
    /* The stamp first: nothing else is resolved from a library that does
     * not serve this header. */
    LOAD(abi_stamp, "lc_abi_stamp");
    LOAD(abi_compatible, "lc_abi_compatible");
    lc_abi header;
    memset(&header, 0, sizeof header);
    header.size = (uint32_t)sizeof header;
    header.major = LC_ABI_MAJOR;
    header.minor = LC_ABI_MINOR;
    header.layout_revision = LC_ABI_LAYOUT_REVISION;
    lc_abi loaded;
    memset(&loaded, 0xff, sizeof loaded);
    loaded.size = (uint32_t)sizeof loaded;
    CHECK(lc.abi_stamp(&loaded) == LC_STATUS_OK);
    CHECK(loaded.size == sizeof loaded && loaded.reserved == 0);
    const int32_t ok = lc.abi_compatible(&header);
    LOAD(version, "lc_version");
    printf("abi library=linkcell header=%u.%u.%u loaded=%u.%u.%u version=%s "
           "status=%s\n",
           (unsigned)header.major, (unsigned)header.minor,
           (unsigned)header.layout_revision, (unsigned)loaded.major,
           (unsigned)loaded.minor, (unsigned)loaded.layout_revision,
           lc.version(), ok ? "verified" : "mismatch");
    CHECK(ok == 1);
    CHECK(loaded.major == header.major && loaded.minor == header.minor &&
          loaded.layout_revision == header.layout_revision);
    /* The minor is informational: a host of a newer or an older minor is
     * served, and finds what the library has in the table. */
    lc_abi other = header;
    other.minor = (uint16_t)(other.minor + 1);
    CHECK(lc.abi_compatible(&other) == 1);
    other.minor = 0;
    CHECK(lc.abi_compatible(&other) == 1);
    other = header;
    other.layout_revision = (uint16_t)(other.layout_revision + 1);
    CHECK(lc.abi_compatible(&other) == 0);
    other = header;
    other.major = (uint16_t)(other.major + 1);
    CHECK(lc.abi_compatible(&other) == 0);
    CHECK(lc.abi_compatible(NULL) == 0);
    CHECK(lc.abi_stamp(NULL) == LC_STATUS_NULL);

    /* One more symbol by name: the table of row-grid operations. The
     * library zeroes what the host declared, so a host that did not
     * clear its struct still reads null for a member the library lacks. */
    LOAD(row_ops_get, "lc_row_ops_get");
    struct {
        lc_row_ops known;
        void *later[4];
    } wide;
    memset(&wide, 0xff, sizeof wide);
    wide.known.size = (uint32_t)sizeof wide;
    CHECK(lc.row_ops_get(&wide.known) == LC_STATUS_OK);
    CHECK(wide.known.size == sizeof(lc_row_ops));
    for (int k = 0; k < 4; ++k) {
        CHECK(wide.later[k] == NULL);
    }
    memset(&ops, 0, sizeof ops);
    ops.size = (uint32_t)sizeof ops;
    CHECK(lc.row_ops_get(&ops) == LC_STATUS_OK);
    CHECK(ops.size == sizeof ops && ops.reserved == 0);
    /* A null member is an operation this library does not have. This
     * host needs these; build_request is optional and only reported. */
    CHECK(ops.build != NULL && ops.update != NULL && ops.free != NULL &&
          ops.info != NULL && ops.bound != NULL && ops.rows != NULL &&
          ops.point != NULL && ops.cursor != NULL && ops.fill != NULL &&
          ops.last_error != NULL && ops.capabilities != NULL);
    printf("ops build_request=%s\n",
           ops.build_request != NULL ? "present" : "absent");
    lc_caps caps;
    memset(&caps, 0xff, sizeof caps);
    caps.size = (uint32_t)sizeof caps;
    CHECK(ops.capabilities(&caps) == LC_STATUS_OK);
    CHECK(caps.size == sizeof caps);
    CHECK(caps.row_stop == 1 && caps.open_axes == 1 &&
          caps.closed_periodic == 1);
    CHECK((caps.request_fields > 0) == (ops.build_request != NULL));
    printf("caps open_axes=%d closed_periodic=%d row_stop=%d threads=%d "
           "request_fields=%d\n",
           caps.open_axes, caps.closed_periodic, caps.row_stop, caps.threads,
           caps.request_fields);

    /* The pair list this host compares the rows with. */
    LOAD(pairs_within_pbc, "lc_pairs_within_pbc");

    const int32_t ppp[3] = {1, 1, 1};
    const int32_t ppf[3] = {1, 1, 0};
    const int32_t fpf[3] = {0, 1, 0};
    const int32_t fff[3] = {0, 0, 0};
    const lc_cell box = lc_cell_ortho(15.0, 16.0, 14.0);
    const lc_cell tiny = lc_cell_ortho(6.0, 6.5, 7.0);
    const lc_cell tilt = {15.0, 0.0, 0.0, 4.5, 15.0, 0.0,
                          -3.0, 3.75, 15.0, 0.0, 0.0, 0.0};
    const lc_cell skew = {14.0, 2.94, -1.82, -4.76, 13.02, 2.38,
                          3.78, -5.74, 15.12, 0.0, 0.0, 0.0};
    parity("ortho", &box, ppp, 300, 0.0, 1.0, 3.5);
    parity("ortho outside", &box, ppp, 300, -1.3, 2.4, 3.5);
    parity("ortho past half", &tiny, ppp, 60, 0.0, 1.0, 4.0);
    parity("triclinic", &tilt, ppp, 300, -0.2, 1.2, 3.5);
    parity("skewed", &skew, ppp, 300, -1.1, 2.1, 3.5);
    parity("mixed ppf", &tilt, ppf, 200, -0.5, 1.5, 3.5);
    parity("mixed fpf", &skew, fpf, 200, -0.5, 1.5, 3.5);
    parity("open", &box, fff, 200, 0.0, 1.0, 3.5);

    /* A geometry the library cannot bin is told apart by its code. */
    const lc_cell needle = lc_cell_ortho(1.0e10, 10.0, 10.0);
    const double two[6] = {1.0, 1.0, 1.0, 2.0, 1.0, 1.0};
    lc_row_build args = build_args(two, 2, &needle, ppp, 3.0);
    lc_row_grid *refused = (lc_row_grid *)&args;
    CHECK(ops.build(&args, &refused) == LC_STATUS_TOO_MANY_CELLS);
    CHECK(refused == NULL);
    CHECK(strcmp(ops.last_error(), "linked-cell mesh is too fine") == 0);

    /* Misuse is negative, and each kind has its code. */
    args = build_args(two, 2, &box, ppp, 3.0);
    CHECK(ops.build(NULL, &refused) == LC_STATUS_NULL);
    CHECK(ops.build(&args, NULL) == LC_STATUS_NULL);
    args.size = 8;
    CHECK(ops.build(&args, &refused) == LC_STATUS_BAD_SIZE);
    args = build_args(two, 2, &box, ppp, 3.0);
    args.boundary = 2;
    CHECK(ops.build(&args, &refused) == LC_STATUS_BAD_ARGUMENT);
    args = build_args(two, (size_t)INT32_MAX + 1, &box, ppp, 3.0);
    CHECK(ops.build(&args, &refused) == LC_STATUS_TOO_LARGE);
    args = build_args(NULL, 2, &box, ppp, 3.0);
    CHECK(ops.build(&args, &refused) == LC_STATUS_NULL);
    args = build_args(two, 2, NULL, ppp, 3.0);
    CHECK(ops.build(&args, &refused) == LC_STATUS_NULL);
    args = build_args(two, 0, &box, ppp, 3.5);
    CHECK(ops.build(&args, &refused) == LC_STATUS_EMPTY);
    CHECK(refused == NULL);
    CHECK(strcmp(ops.last_error(), "no points") == 0);
    args = build_args(two, 2, &box, ppp, 3.0);
    args.skin = -0.5;
    CHECK(ops.build(&args, &refused) == LC_STATUS_BAD_CUTOFF);

    lc_row_info info;
    info.size = (uint32_t)sizeof info;
    CHECK(ops.info(NULL, &info) == LC_STATUS_NULL);
    uint64_t bound = 0;
    CHECK(ops.bound(NULL, &bound) == LC_STATUS_NULL);
    ops.free(NULL);
    dlclose(lib);
    puts("row_grid: ok");
    return 0;
}
