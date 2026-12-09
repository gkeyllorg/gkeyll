extern "C" {
#include <gkyl_fem_proj_priv.h>
#include <gkyl_alloc.h>
#include <gkyl_array_ops.h>
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
#include <gkyl_fem_assembly_priv.h>
#endif
}

__global__ static void
fem_proj_set_kernels(
  struct fem_proj_kernels *kernels, int ndim, int order, bool left, bool right, int periodic_mask,
  struct gkyl_fem_proj_bc bcs
)
{
  fem_proj_choose_kernels(ndim, order, left, right, periodic_mask, &bcs, kernels);
}

// Generic table-based dispatch (fallback for p2).
struct fem_proj_cu_tables {
  const struct fem_proj_kernels *kernels;

  __device__ void l2g(int upper_mask, const int *num_cells, const int *relative, long *global_idx)
    const
  {
    kernels->local_to_global[upper_mask](num_cells, relative, global_idx);
  }

  __device__ void src(
    int location, const double *weight, const double *input, const double *bc_values,
    const double *boundary_values, const long *global_idx, double *rhs
  ) const
  {
    kernels->src[location](weight, input, bc_values, boundary_values, global_idx, rhs);
  }

  __device__ void bias_src(int face, double value, const long *global_idx, double *rhs) const
  {
    kernels->bias_src[face](value, global_idx, rhs);
  }

  __device__ void sol(const double *nodal, double *out) const
  {
    kernels->sol(nodal, out);
  }
};

template <class STENCILS>
__device__ static inline void
fem_proj_global_indices_cu(
  const STENCILS &stencils, const struct gkyl_range *range, const int *num_cells, const int *idx,
  long *global_idx
)
{
  int relative[GKYL_MAX_CDIM], upper_mask = 0;
  for (int d = 0; d < range->ndim; d++) {
    relative[d] = idx[d] - range->lower[d];
    upper_mask |= (relative[d] == num_cells[d] - 1) << d;
  }
  stencils.l2g(upper_mask, num_cells, relative, global_idx);
}

template <class STENCILS>
__global__ static void
fem_proj_load_kernel(
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  int color,
#endif
  struct gkyl_range range, const STENCILS stencils, const struct gkyl_array *weight,
  const struct gkyl_array *input, const double *bc_values, const struct gkyl_array *boundary_values,
  double *rhs
)
{
  int num_cells[GKYL_MAX_CDIM];
  for (int d = 0; d < range.ndim; d++) {
    num_cells[d] = range.upper[d] - range.lower[d] + 1;
  }

  for (long cell =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       cell < range.volume; cell += (unsigned long)blockDim.x * (unsigned long)gridDim.x) {
    int idx[GKYL_MAX_CDIM];
    gkyl_sub_range_inv_idx(&range, cell, idx);
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
    if (!fem_assembly_in_color(&range, range.ndim, idx, color)) {
      continue;
    }
#endif

    long loc = gkyl_range_idx(&range, idx);

    long global_idx[FEM_PROJ_MAX_NODES];
    fem_proj_global_indices_cu(stencils, &range, num_cells, idx, global_idx);

    int location = fem_proj_cell_location(&range, idx);
    stencils.src(
      location, weight ? (const double *)gkyl_array_cfetch(weight, loc) : NULL,
      (const double *)gkyl_array_cfetch(input, loc), bc_values,
      boundary_values ? (const double *)gkyl_array_cfetch(boundary_values, loc) : NULL, global_idx,
      rhs
    );
  }
}

// Separate launch ensures that no volume additions follow bias assignments.
template <class STENCILS>
__global__ static void
fem_proj_bias_kernel(
  struct gkyl_range range, const STENCILS stencils, int num_bias_face,
  const struct fem_proj_bias_face *bias_faces, double *rhs
)
{
  int num_cells[GKYL_MAX_CDIM];
  for (int d = 0; d < range.ndim; d++) {
    num_cells[d] = range.upper[d] - range.lower[d] + 1;
  }
  for (int b = 0; b < num_bias_face; b++) {
    const struct fem_proj_bias_face *bias = &bias_faces[b];
    for (long cell =
           (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
         cell < bias->range.volume; cell += (unsigned long)blockDim.x * (unsigned long)gridDim.x) {
      int idx[GKYL_MAX_CDIM];
      gkyl_sub_range_inv_idx(&bias->range, cell, idx);
      long global_idx[FEM_PROJ_MAX_NODES];
      fem_proj_global_indices_cu(stencils, &range, num_cells, idx, global_idx);
      stencils.bias_src(bias->face, bias->value, global_idx, rhs);
    }
  }
}

template <class STENCILS>
__global__ static void
fem_proj_solution_kernel(
  struct gkyl_range range, const STENCILS stencils, const double *solution, struct gkyl_array *out,
  int nb
)
{
  int num_cells[GKYL_MAX_CDIM];
  for (int d = 0; d < range.ndim; d++) {
    num_cells[d] = range.upper[d] - range.lower[d] + 1;
  }

  for (long cell =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       cell < range.volume; cell += (unsigned long)blockDim.x * (unsigned long)gridDim.x) {
    int idx[GKYL_MAX_CDIM];
    gkyl_sub_range_inv_idx(&range, cell, idx);

    long loc = gkyl_range_idx(&range, idx);

    long global_idx[FEM_PROJ_MAX_NODES];
    fem_proj_global_indices_cu(stencils, &range, num_cells, idx, global_idx);

    double nodal[FEM_PROJ_MAX_NODES];
    for (int n = 0; n < nb; n++) {
      nodal[n] = solution[global_idx[n]];
    }
    stencils.sol(nodal, (double *)gkyl_array_fetch(out, loc));
  }
}

static void
fem_proj_load_cu_tables(
  struct gkyl_fem_proj *up, const struct gkyl_array *rhs, const struct gkyl_array *boundary_values,
  double *load
)
{
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  // Cells in each color have disjoint nodes; ordered launches fix the sum order.
  for (int color = 0; color < fem_assembly_num_colors(&up->range, up->range.ndim); color++) {
#endif
    fem_proj_load_kernel<<<up->range.nblocks, up->range.nthreads, 0, gkyl_cu_active_stream()>>>(
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
      color,
#endif
      up->range, fem_proj_cu_tables{up->kernels_cu},
      up->weight_right ? up->weight_right->on_dev : NULL, rhs->on_dev, up->bc_values_cu,
      up->varying ? boundary_values->on_dev : NULL, load
    );
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  }
#endif
}

static void
fem_proj_bias_cu_tables(struct gkyl_fem_proj *up, double *rhs)
{
  fem_proj_bias_kernel<<<up->num_bias_blocks, up->range.nthreads, 0, gkyl_cu_active_stream()>>>(
    up->range, fem_proj_cu_tables{up->kernels_cu}, up->num_bias_face, up->bias_faces_cu, rhs
  );
}

static void
fem_proj_solution_cu_tables(struct gkyl_fem_proj *up, const double *sol, struct gkyl_array *out)
{
  fem_proj_solution_kernel<<<up->range.nblocks, up->range.nthreads, 0, gkyl_cu_active_stream()>>>(
    up->range, fem_proj_cu_tables{up->kernels_cu}, sol, out->on_dev, up->basis.num_basis
  );
}

#ifndef GKYL_DETERMINISTIC_REDUCTIONS_GPU
static void
fem_proj_load_cu_fast(
  struct gkyl_fem_proj *up, const struct gkyl_array *rhs, const struct gkyl_array *boundary_values,
  double *load
)
{
  fem_proj_load_fast_cu(
    &up->range, up->grid.ndim, up->periodic_mask, up->src_code_cu,
    up->weight_right ? up->weight_right->on_dev : NULL, rhs->on_dev, up->bc_values_cu,
    up->varying ? boundary_values->on_dev : NULL, load
  );
}

static void
fem_proj_bias_cu_fast(struct gkyl_fem_proj *up, double *rhs)
{
  fem_proj_bias_fast_cu(
    &up->range, up->grid.ndim, up->periodic_mask, up->src_code_cu, up->bias_faces_cu,
    up->num_bias_face, rhs, up->num_bias_blocks, up->range.nthreads
  );
}

static void
fem_proj_solution_cu_fast(struct gkyl_fem_proj *up, const double *sol, struct gkyl_array *out)
{
  fem_proj_solution_fast_cu(&up->range, up->grid.ndim, up->periodic_mask, up->src_code_cu, sol, out);
}
#endif

void
fem_proj_init_cu(struct gkyl_fem_proj *up)
{
  if (up->num_bias_face) {
    for (int b = 0; b < up->num_bias_face; b++) {
      up->num_bias_blocks = GKYL_MAX2(up->num_bias_blocks, up->bias_faces[b].range.nblocks);
    }
    size_t size = up->num_bias_face * sizeof(*up->bias_faces);
    up->bias_faces_cu = (struct fem_proj_bias_face *)gkyl_cu_malloc(size);
    gkyl_cu_memcpy(up->bias_faces_cu, up->bias_faces, size, GKYL_CU_MEMCPY_H2D);
  }
  up->bc_values_cu = (double *)gkyl_cu_malloc(sizeof(up->bc_values));
  gkyl_cu_memcpy(up->bc_values_cu, up->bc_values, sizeof(up->bc_values), GKYL_CU_MEMCPY_H2D);

  up->kernels_cu = NULL;

  int dim = up->grid.ndim;
  for (int location = 0; location < (1 << (2 * dim)); location++) {
    int src_code = 0, src_stride = 1;
    for (int d = 0; d < dim; d++) {
      int position = (location >> (2 * d)) & 3;
      for (int side = 0; side < 2; side++) {
        int type = side ? up->bcs.up_type[d] : up->bcs.lo_type[d];
        bool active = position & (1 << side);
        int face_type = active && type == GKYL_FEM_PROJ_DIRICHLET         ? 1 :
                        active && type == GKYL_FEM_PROJ_DIRICHLET_VARYING ? 2 :
                                                                            0;
        src_code += face_type * src_stride;
        src_stride *= 3;
      }
    }
    up->src_code_cu[location] = src_code;
  }

#ifndef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  if (up->basis.poly_order == 1 && up->basis.b_type == GKYL_BASIS_MODAL_SERENDIPITY &&
      (dim == 1 || dim == 2)) {
    up->load_cu = fem_proj_load_cu_fast;
    up->bias_cu = fem_proj_bias_cu_fast;
    up->solution_cu = fem_proj_solution_cu_fast;
  } else
#endif
  {
    up->kernels_cu = (struct fem_proj_kernels *)gkyl_cu_malloc(sizeof(*up->kernels_cu));
    fem_proj_set_kernels<<<1, 1, 0, gkyl_cu_active_stream()>>>(
      up->kernels_cu, up->grid.ndim, up->basis.poly_order, up->weight_left != NULL,
      up->weight_right != NULL, up->periodic_mask, up->bcs
    );
    up->load_cu = fem_proj_load_cu_tables;
    up->bias_cu = fem_proj_bias_cu_tables;
    up->solution_cu = fem_proj_solution_cu_tables;
  }
}

void
fem_proj_bias_src_cu(struct gkyl_fem_proj *up, double *rhs)
{
  up->bias_cu(up, rhs);
}

void
fem_proj_set_rhs_cu(
  struct gkyl_fem_proj *up, const struct gkyl_array *rhs, const struct gkyl_array *boundary_values
)
{
  gkyl_culinsolver_clear_rhs(up->prob_cu, 0.0);
  double *load = gkyl_culinsolver_get_rhs_ptr(up->prob_cu, 0);
  up->load_cu(up, rhs, boundary_values, load);
  up->bias_src(up, load);
}

void
fem_proj_solve_cu(struct gkyl_fem_proj *up, struct gkyl_array *out)
{
  gkyl_culinsolver_solve(up->prob_cu);
  up->solution_cu(up, gkyl_culinsolver_get_sol_ptr(up->prob_cu, 0), out);
}
