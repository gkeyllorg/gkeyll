#pragma once

// Private header for proj_on_basis and its bounded host-staged device path.
// Do not include in user-facing headers.

#include <gkyl_array.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_range.h>

#include <stdbool.h>
#include <stddef.h>

// Default host and device staging scratch limit in bytes for
// gkyl_proj_on_basis_advance_staged.
#define GKYL_PROJ_ON_BASIS_STAGED_BYTES ((size_t)8 * 1024 * 1024)

/**
 * Number of leading components per output cell computed by
 * gkyl_proj_on_basis_advance (num_ret_vals * num_basis). Defined in
 * proj_on_basis.c.
 *
 * @param up Project on basis updater
 * @return Projected components per output cell
 */
int proj_on_basis_num_coeff(const struct gkyl_proj_on_basis *up);

/**
 * Whether the updater was created with eval_thread_safe set to true. Defined
 * in proj_on_basis.c.
 *
 * @param up Project on basis updater
 * @return True if eval and c2p may run concurrently on host threads
 */
bool proj_on_basis_eval_thread_safe(const struct gkyl_proj_on_basis *up);

/**
 * Like gkyl_proj_on_basis_advance_staged, but caps the temporary host and
 * device staging buffer at max(budget_bytes, one cell of out). Exposed for
 * unit tests that exercise multi-chunk boundaries.
 *
 * @param up Project on basis updater to run
 * @param tm Time at which projection must be computed
 * @param update_range Range on which to run projection
 * @param out Output array (host or device)
 * @param budget_bytes Host staging budget in bytes
 */
void proj_on_basis_advance_staged_budget(
  const struct gkyl_proj_on_basis *up, double tm, const struct gkyl_range *update_range,
  struct gkyl_array *out, size_t budget_bytes
);

#ifdef GKYL_HAVE_CUDA
/**
 * Scatter components [0, num_coeff) of the cells of block whose row-major
 * offsets lie in [first, first + num_cells) from device buffer chunk into
 * device array out, leaving all other cells and tail components untouched.
 * chunk holds num_cells contiguous cells of out->ncomp doubles each. Defined
 * in proj_on_basis_staged_cu.cu.
 *
 * @param out Device output array of doubles
 * @param chunk Device buffer holding num_cells cells
 * @param block Sub-range of out whose row-major order first refers to
 * @param first Row-major offset in block of the first cell to write
 * @param num_cells Number of cells to write
 * @param num_coeff Leading components per cell to write (<= out->ncomp)
 */
void proj_on_basis_staged_scatter_cu(
  struct gkyl_array *out, const double *chunk, const struct gkyl_range *block, long first,
  long num_cells, int num_coeff
);
#endif
