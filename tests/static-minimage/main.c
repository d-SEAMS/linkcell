#include "linkcell.h"
#include "minimage.h"

#include <math.h>
#include <stdio.h>

/* linkcell's shifts go to minimage_filter_shifted as they are. Both libraries
 * count them along the vectors in the caller's struct, so the filter keeps
 * every pair, also along a negative edge. */
static int shifts_pass_the_filter(double ax, double by, double cz, double beside) {
    enum { ATOMS = 6, MOST = 64 };
    const double xyz[ATOMS * 3] = {-0.5, 5.0, 5.0, -9.5, 5.0, 5.0,
                                   5.0, 0.4, 5.0, 5.0, 9.6, 5.0,
                                   0.3, 9.7, 0.2, 9.6, 0.2, 9.5};
    const double cutoff = 2.0;
    const lc_cell lc = {.ax = ax, .bx = beside, .by = by, .cz = cz};
    const mi_cell mi = {.ax = ax, .bx = beside, .by = by, .cz = cz};
    lc_pair rows[MOST];
    uint32_t i[MOST], j[MOST], out_i[MOST], out_j[MOST];
    int32_t shift[MOST][3], out_shift[MOST][3];
    double dist2[MOST];
    size_t n = 0, kept = 0;
    if (lc_pairs_within_rows(xyz, ATOMS, &lc, cutoff, NULL, 0.0, 1, rows, MOST, &n) != 0) {
        fprintf(stderr, "lc_pairs_within_rows: %s\n", lc_last_error());
        return 1;
    }
    for (size_t t = 0; t < n; ++t) {
        i[t] = (uint32_t)rows[t].i;
        j[t] = (uint32_t)rows[t].j;
        for (int a = 0; a < 3; ++a) {
            shift[t][a] = rows[t].shift[a];
        }
    }
    if (minimage_filter_shifted(&mi, xyz, ATOMS, i, j, &shift[0][0], n, cutoff * cutoff,
                                out_i, out_j, &out_shift[0][0], dist2, NULL, &kept) != 0) {
        fprintf(stderr, "minimage_filter_shifted failed\n");
        return 1;
    }
    /* The last two atoms meet across all three faces. */
    if (n != 3 || kept != n) {
        fprintf(stderr, "diag(%g, %g, %g), %g beside: minimage keeps %zu of %zu pairs\n",
                ax, by, cz, beside, kept, n);
        return 1;
    }
    for (size_t t = 0; t < n; ++t) {
        if (fabs(dist2[t] - rows[t].dist2) > 1e-9) {
            fprintf(stderr, "pair %u %u: %g and %g\n", i[t], j[t], dist2[t], rows[t].dist2);
            return 1;
        }
    }
    return 0;
}

int main(void) {
    const double xyz[] = {0.2, 0.0, 0.0, 29.4, 0.0, 0.0};
    const lc_cell lc = lc_cell_ortho(10.0, 10.0, 10.0);
    const mi_cell mi = mi_cell_ortho(10.0, 10.0, 10.0);
    int neighbors[2] = {-1, -1};
    double distances[2] = {0.0, 0.0};
    double dr[3];
    if (lc_knearest_d2(xyz, 2, &lc, 1, NULL, 0.0, neighbors, distances) != 0 ||
        minimage_displacement_euclidean(&mi, xyz, xyz + 3, dr) != 0) {
        return 1;
    }
    const double d2 = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
    if (neighbors[0] != 1 || neighbors[1] != 0 ||
        fabs(d2 - 0.64) > 1e-12 || fabs(distances[0] - d2) > 1e-12 ||
        fabs(distances[1] - d2) > 1e-12) {
        fprintf(stderr, "inconsistent periodic distances: %g %g %g\n",
                d2, distances[0], distances[1]);
        return 1;
    }
    for (int signs = 0; signs < 8; ++signs) {
        const double a = signs & 1 ? -10.0 : 10.0;
        const double b = signs & 2 ? -10.0 : 10.0;
        const double c = signs & 4 ? -10.0 : 10.0;
        if (shifts_pass_the_filter(a, b, c, 0.0) != 0 ||
            shifts_pass_the_filter(a, b, c, 1e-13) != 0) {
            return 1;
        }
    }
    return 0;
}
