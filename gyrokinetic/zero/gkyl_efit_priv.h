#pragma once

#include <gkyl_efit.h>
#include <gkyl_dg_basis_ops.h>

/**
 * Check whether the stored vessel is a simple polygon suitable for saddle filtering.
 * Consecutive duplicate vertices, including a repeated closing vertex, are ignored.
 *
 * @param up Equilibrium containing the original, oriented limiter outline.
 * @return NULL for a usable outline, otherwise a static diagnostic reason.
 */
const char *efit_limiter_filter_reason(const struct gkyl_efit *up);

/**
 * Test membership in a closed outline, including its edges to coordinate roundoff.
 *
 * @param n Number of vertices, at least three.
 * @param r Vertex radii [m].
 * @param z Vertex heights [m].
 * @param R Query radius [m].
 * @param Z Query height [m], in the same frame as the outline.
 * @param rtol Radius roundoff allowance [m].
 * @param ztol Height roundoff allowance [m].
 * @return True inside or on the outline; false outside.
 */
bool efit_outline_contains(
  int n, const double *r, const double *z, double R, double Z, double rtol, double ztol
);

bool newton_raphson(struct gkyl_efit *up, const double *coeffs, double *xsol, bool cubics);

// Source flux near the reflection plane (the file's box center), indexed on the oriented grid.
struct efit_source_strip {
  struct gkyl_range cells;
  struct gkyl_array *flux;
};

// Both searches require the oriented source strip only for reflected inputs.
int find_xpts(
  gkyl_efit *up, const struct efit_source_strip *source, int num_cubic_xpts,
  const double *Rxpt_cubic, const double *Zxpt_cubic, double *Rxpt, double *Zxpt
);

int find_xpts_cubic(
  gkyl_efit *up, const struct efit_source_strip *source, double *Rxpt, double *Zxpt
);

// Strips a filepath of everything through the last forward slash
// and the extension to give just the name
void get_stripped_filename(const char *filepath, char *out_buffer);
