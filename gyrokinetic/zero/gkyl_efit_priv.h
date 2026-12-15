#pragma once

#include <gkyl_efit.h>
#include <gkyl_dg_basis_ops.h>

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
