#pragma once

// Private header for bc_basic_gyrokinetic updater, not for direct use in user code.

#include <gkyl_bc_basic_gyrokinetic.h>
#include <gkyl_alloc.h>
#include <gkyl_array_ops.h>
#include <assert.h>
#include <math.h>
#include <stdint.h>

#define GKYL_BC_BASIC_GK_MAX_REFLECT_COMP 128

// Small by-value sign table for direct GPU reflection BCs.
struct gkyl_bc_basic_gk_reflect_signs {
  int8_t s[GKYL_BC_BASIC_GK_MAX_REFLECT_COMP];
};

// Primary struct in this updater.
struct gkyl_bc_basic_gyrokinetic {
  int dir, cdim, pdim, ncomp, poly_order;
  enum gkyl_basis_type b_type;
  enum gkyl_edge_loc edge;
  enum gkyl_gyrokinetic_bc_type bctype;
  const struct gkyl_range *skin_r, *ghost_r;
  struct gkyl_array_copy_func *array_copy_func;
  struct gkyl_bc_basic_gk_reflect_signs reflect_signs;
  bool use_direct_cu;
  bool use_gpu;
};

#ifdef GKYL_HAVE_CUDA

/**
 * CUDA device function to set up function to apply boundary conditions.

 * @param dir Direction in which to apply BC .
 * @param edge Lower or upper edge at which to apply BC (see gkyl_edge_loc).
 * @param cdim Number of configuration space dimensions.
 * @param bctype Type of BC .
 * @param basis Basis in which to expand coefficients in array we apply BC to.
 * @param num_comp Number of components (DOFs) within a cell.
 * @return Pointer to array_copy_func which can be passed to array_copy_fn methods.
 */
struct gkyl_array_copy_func *gkyl_bc_basic_gyrokinetic_create_arr_copy_func_cu(
  int dir, enum gkyl_edge_loc edge, int cdim, enum gkyl_gyrokinetic_bc_type bctype,
  const struct gkyl_basis *basis, int num_comp
);

void gkyl_bc_basic_gyrokinetic_buffer_fixed_func_cu(
  const struct gkyl_bc_basic_gyrokinetic *up, struct gkyl_array *buff_arr, struct gkyl_array *f_arr
);

void gkyl_bc_basic_gyrokinetic_advance_cu(
  const struct gkyl_bc_basic_gyrokinetic *up, struct gkyl_array *buff_arr, struct gkyl_array *f_arr
);

#endif

// context for use in BCs
struct dg_bc_ctx {
  int dir; // direction for BCs.
  enum gkyl_edge_loc edge; // lower/upper edge boundary.
  int cdim; // config-space dimensions.
  int ncomp; // number of components within a cell.
  const struct gkyl_basis *basis; // basis function.
};

GKYL_CU_D static void
copy_bc(size_t nc, double *out, const double *inp, void *ctx)
{
  // Copy skin cell into ghost cell
  struct dg_bc_ctx *mc = (struct dg_bc_ctx *)ctx;
  int num_comp = mc->ncomp;
  for (int c = 0; c < num_comp; ++c) {
    out[c] = inp[c];
  }
}

GKYL_CU_D static void
species_absorb_bc(size_t nc, double *out, const double *inp, void *ctx)
{
  // Set ghost cell to zero.
  struct dg_bc_ctx *mc = (struct dg_bc_ctx *)ctx;
  int num_comp = mc->ncomp;
  for (int c = 0; c < num_comp; ++c) {
    out[c] = 0.0;
  }
}

GKYL_CU_D static void
species_reflect_bc(size_t nc, double *out, const double *inp, void *ctx)
{
  // Fill the ghost cell with a reflection of the distribution function
  // in the skin cell so that particle are reflected back into the domain.
  // (only works for the parallel direction, whose advection is given by the
  // vpar coordinate).
  struct dg_bc_ctx *mc = (struct dg_bc_ctx *)ctx;
  int dir = mc->dir, cdim = mc->cdim;

  mc->basis->flip_odd_sign(dir, inp, out);
  mc->basis->flip_odd_sign(cdim, out, out);
}

GKYL_CU_DH static inline void
conf_boundary_value_bc_eval(
  int cdim, int dir, enum gkyl_edge_loc edge, double *out, const double *inp
)
{
  // Fill the ghost cell with the skin cell evaluated at the boundary,
  // so it has no variation in the direction of the BC.
  if (cdim == 1) {
    if (edge == GKYL_LOWER_EDGE) {
      out[0] = inp[0] - 1.7320508075688772 * inp[1];
    } else {
      out[0] = inp[0] + 1.7320508075688772 * inp[1];
    }
    out[1] = 0.0;
  } else if (cdim == 2) {
    if (dir == 0) {
      if (edge == GKYL_LOWER_EDGE) {
        out[0] = inp[0] - 1.7320508075688772 * inp[1];
        out[2] = inp[2] - 1.7320508075688772 * inp[3];
      } else {
        out[0] = inp[0] + 1.7320508075688772 * inp[1];
        out[2] = inp[2] + 1.7320508075688772 * inp[3];
      }
      out[1] = 0.0;
      out[3] = 0.0;
    } else if (dir == 1) {
      if (edge == GKYL_LOWER_EDGE) {
        out[0] = inp[0] - 1.7320508075688772 * inp[2];
        out[1] = inp[1] - 1.7320508075688772 * inp[3];
      } else {
        out[0] = inp[0] + 1.7320508075688772 * inp[2];
        out[1] = inp[1] + 1.7320508075688772 * inp[3];
      }
      out[2] = 0.0;
      out[3] = 0.0;
    }
  } else if (cdim == 3) {
    if (dir == 0) {
      if (edge == GKYL_LOWER_EDGE) {
        out[0] = inp[0] - 1.7320508075688772 * inp[1];
        out[2] = inp[2] - 1.7320508075688772 * inp[4];
        out[3] = inp[3] - 1.7320508075688772 * inp[5];
        out[6] = inp[6] - 1.7320508075688772 * inp[7];
      } else {
        out[0] = inp[0] + 1.7320508075688772 * inp[1];
        out[2] = inp[2] + 1.7320508075688772 * inp[4];
        out[3] = inp[3] + 1.7320508075688772 * inp[5];
        out[6] = inp[6] + 1.7320508075688772 * inp[7];
      }
      out[1] = 0.0;
      out[4] = 0.0;
      out[5] = 0.0;
      out[7] = 0.0;
    } else if (dir == 1) {
      if (edge == GKYL_LOWER_EDGE) {
        out[0] = inp[0] - 1.7320508075688772 * inp[2];
        out[1] = inp[1] - 1.7320508075688772 * inp[4];
        out[3] = inp[3] - 1.7320508075688772 * inp[6];
        out[5] = inp[5] - 1.7320508075688772 * inp[7];
      } else {
        out[0] = inp[0] + 1.7320508075688772 * inp[2];
        out[1] = inp[1] + 1.7320508075688772 * inp[4];
        out[3] = inp[3] + 1.7320508075688772 * inp[6];
        out[5] = inp[5] + 1.7320508075688772 * inp[7];
      }
      out[2] = 0.0;
      out[4] = 0.0;
      out[6] = 0.0;
      out[7] = 0.0;
    } else if (dir == 2) {
      if (edge == GKYL_LOWER_EDGE) {
        out[0] = inp[0] - 1.7320508075688772 * inp[3];
        out[1] = inp[1] - 1.7320508075688772 * inp[5];
        out[2] = inp[2] - 1.7320508075688772 * inp[6];
        out[4] = inp[4] - 1.7320508075688772 * inp[7];
      } else {
        out[0] = inp[0] + 1.7320508075688772 * inp[3];
        out[1] = inp[1] + 1.7320508075688772 * inp[5];
        out[2] = inp[2] + 1.7320508075688772 * inp[6];
        out[4] = inp[4] + 1.7320508075688772 * inp[7];
      }
      out[3] = 0.0;
      out[5] = 0.0;
      out[6] = 0.0;
      out[7] = 0.0;
    }
  }
}

GKYL_CU_D static void
conf_boundary_value_bc(size_t nc, double *out, const double *inp, void *ctx)
{
  struct dg_bc_ctx *mc = (struct dg_bc_ctx *)ctx;
  conf_boundary_value_bc_eval(mc->cdim, mc->dir, mc->edge, out, inp);
}

GKYL_CU_DH static inline void
phase_boundary_value_bc_eval(
  int pdim, int dir, enum gkyl_edge_loc edge, double *out, const double *inp
)
{
  // Fill the ghost cell with the skin cell evaluated at the boundary,
  // so it has no variation in the direction of the BC.
  if (pdim == 2) { // 1x1v
    if (dir == 0) {
      if (edge == GKYL_LOWER_EDGE) {
        out[0] = inp[0] - 1.7320508075688772 * inp[1];
        out[1] = 0.0;
        out[2] = inp[2] - 1.7320508075688772 * inp[3];
        out[3] = 0.0;
        out[4] = inp[4] - 1.7320508075688774 * inp[5];
        out[5] = 0.0;
      } else {
        out[0] = 1.7320508075688772 * inp[1] + inp[0];
        out[1] = 0.0;
        out[2] = 1.7320508075688772 * inp[3] + inp[2];
        out[3] = 0.0;
        out[4] = 1.7320508075688774 * inp[5] + inp[4];
        out[5] = 0.0;
      }
    } else if (dir == 1) {
      if (edge == GKYL_LOWER_EDGE) {
        out[0] = 2.23606797749979 * inp[4] - 1.7320508075688772 * inp[2] + inp[0];
        out[1] = 2.2360679774997902 * inp[5] - 1.7320508075688772 * inp[3] + inp[1];
        out[2] = 0.0;
        out[3] = 0.0;
        out[4] = 0.0;
        out[5] = 0.0;
      } else {
        out[0] = 2.23606797749979 * inp[4] + 1.7320508075688772 * inp[2] + inp[0];
        out[1] = 2.2360679774997902 * inp[5] + 1.7320508075688772 * inp[3] + inp[1];
        out[2] = 0.0;
        out[3] = 0.0;
        out[4] = 0.0;
        out[5] = 0.0;
      }
    } else {
      assert(false);
    }
  } else if (pdim == 3) { // 1x2v
    if (dir == 0) {
      if (edge == GKYL_LOWER_EDGE) {
        out[0] = inp[0] - 1.7320508075688772 * inp[1];
        out[1] = 0.0;
        out[2] = inp[2] - 1.7320508075688772 * inp[4];
        out[3] = inp[3] - 1.7320508075688772 * inp[5];
        out[4] = 0.0;
        out[5] = 0.0;
        out[6] = inp[6] - 1.7320508075688772 * inp[7];
        out[7] = 0.0;
        out[8] = inp[8] - 1.7320508075688774 * inp[9];
        out[9] = 0.0;
        out[10] = inp[10] - 1.7320508075688774 * inp[11];
        out[11] = 0.0;
      } else {
        out[0] = 1.7320508075688772 * inp[1] + inp[0];
        out[1] = 0.0;
        out[2] = 1.7320508075688772 * inp[4] + inp[2];
        out[3] = 1.7320508075688772 * inp[5] + inp[3];
        out[4] = 0.0;
        out[5] = 0.0;
        out[6] = 1.7320508075688772 * inp[7] + inp[6];
        out[7] = 0.0;
        out[8] = 1.7320508075688774 * inp[9] + inp[8];
        out[9] = 0.0;
        out[10] = 1.7320508075688774 * inp[11] + inp[10];
        out[11] = 0.0;
      }
    } else if (dir == 1) {
      if (edge == GKYL_LOWER_EDGE) {
        out[0] = 2.23606797749979 * inp[8] - 1.7320508075688772 * inp[2] + inp[0];
        out[1] = 2.2360679774997902 * inp[9] - 1.7320508075688772 * inp[4] + inp[1];
        out[2] = 0.0;
        out[3] = 2.2360679774997902 * inp[10] - 1.7320508075688772 * inp[6] + inp[3];
        out[4] = 0.0;
        out[5] = 2.23606797749979 * inp[11] - 1.7320508075688772 * inp[7] + inp[5];
        out[6] = 0.0;
        out[7] = 0.0;
        out[8] = 0.0;
        out[9] = 0.0;
        out[10] = 0.0;
        out[11] = 0.0;
      } else {
        out[0] = 2.23606797749979 * inp[8] + 1.7320508075688772 * inp[2] + inp[0];
        out[1] = 2.2360679774997902 * inp[9] + 1.7320508075688772 * inp[4] + inp[1];
        out[2] = 0.0;
        out[3] = 2.2360679774997902 * inp[10] + 1.7320508075688772 * inp[6] + inp[3];
        out[4] = 0.0;
        out[5] = 2.23606797749979 * inp[11] + 1.7320508075688772 * inp[7] + inp[5];
        out[6] = 0.0;
        out[7] = 0.0;
        out[8] = 0.0;
        out[9] = 0.0;
        out[10] = 0.0;
        out[11] = 0.0;
      }
    } else if (dir == 2) {
      if (edge == GKYL_LOWER_EDGE) {
        out[0] = inp[0] - 1.7320508075688772 * inp[3];
        out[1] = inp[1] - 1.7320508075688772 * inp[5];
        out[2] = inp[2] - 1.7320508075688772 * inp[6];
        out[3] = 0.0;
        out[4] = inp[4] - 1.7320508075688772 * inp[7];
        out[5] = 0.0;
        out[6] = 0.0;
        out[7] = 0.0;
        out[8] = inp[8] - 1.7320508075688774 * inp[10];
        out[9] = inp[9] - 1.7320508075688774 * inp[11];
        out[10] = 0.0;
        out[11] = 0.0;
      } else {
        out[0] = 1.7320508075688772 * inp[3] + inp[0];
        out[1] = 1.7320508075688772 * inp[5] + inp[1];
        out[2] = 1.7320508075688772 * inp[6] + inp[2];
        out[3] = 0.0;
        out[4] = 1.7320508075688772 * inp[7] + inp[4];
        out[5] = 0.0;
        out[6] = 0.0;
        out[7] = 0.0;
        out[8] = 1.7320508075688774 * inp[10] + inp[8];
        out[9] = 1.7320508075688774 * inp[11] + inp[9];
        out[10] = 0.0;
        out[11] = 0.0;
      }
    }
  } else if (pdim == 4) { // 2x2v
    if (dir == 0) {
      if (edge == GKYL_LOWER_EDGE) {
        out[0] = inp[0] - 1.7320508075688772 * inp[1];
        out[1] = 0.0;
        out[2] = inp[2] - 1.7320508075688772 * inp[5];
        out[3] = inp[3] - 1.7320508075688772 * inp[6];
        out[4] = inp[4] - 1.7320508075688772 * inp[8];
        out[5] = 0.0;
        out[6] = 0.0;
        out[7] = inp[7] - 1.7320508075688772 * inp[11];
        out[8] = 0.0;
        out[9] = inp[9] - 1.7320508075688772 * inp[12];
        out[10] = inp[10] - 1.7320508075688772 * inp[13];
        out[11] = 0.0;
        out[12] = 0.0;
        out[13] = 0.0;
        out[14] = inp[14] - 1.7320508075688772 * inp[15];
        out[15] = 0.0;
        out[16] = inp[16] - 1.7320508075688774 * inp[17];
        out[17] = 0.0;
        out[18] = inp[18] - 1.7320508075688774 * inp[20];
        out[19] = inp[19] - 1.7320508075688774 * inp[21];
        out[20] = 0.0;
        out[21] = 0.0;
        out[22] = inp[22] - 1.7320508075688774 * inp[23];
        out[23] = 0.0;
      } else {
        out[0] = 1.7320508075688772 * inp[1] + inp[0];
        out[1] = 0.0;
        out[2] = 1.7320508075688772 * inp[5] + inp[2];
        out[3] = 1.7320508075688772 * inp[6] + inp[3];
        out[4] = 1.7320508075688772 * inp[8] + inp[4];
        out[5] = 0.0;
        out[6] = 0.0;
        out[7] = 1.7320508075688772 * inp[11] + inp[7];
        out[8] = 0.0;
        out[9] = 1.7320508075688772 * inp[12] + inp[9];
        out[10] = 1.7320508075688772 * inp[13] + inp[10];
        out[11] = 0.0;
        out[12] = 0.0;
        out[13] = 0.0;
        out[14] = 1.7320508075688772 * inp[15] + inp[14];
        out[15] = 0.0;
        out[16] = 1.7320508075688774 * inp[17] + inp[16];
        out[17] = 0.0;
        out[18] = 1.7320508075688774 * inp[20] + inp[18];
        out[19] = 1.7320508075688774 * inp[21] + inp[19];
        out[20] = 0.0;
        out[21] = 0.0;
        out[22] = 1.7320508075688774 * inp[23] + inp[22];
        out[23] = 0.0;
      }
    } else if (dir == 1) {
      if (edge == GKYL_LOWER_EDGE) {
        out[0] = inp[0] - 1.7320508075688772 * inp[2];
        out[1] = inp[1] - 1.7320508075688772 * inp[5];
        out[2] = 0.0;
        out[3] = inp[3] - 1.7320508075688772 * inp[7];
        out[4] = inp[4] - 1.7320508075688772 * inp[9];
        out[5] = 0.0;
        out[6] = inp[6] - 1.7320508075688772 * inp[11];
        out[7] = 0.0;
        out[8] = inp[8] - 1.7320508075688772 * inp[12];
        out[9] = 0.0;
        out[10] = inp[10] - 1.7320508075688772 * inp[14];
        out[11] = 0.0;
        out[12] = 0.0;
        out[13] = inp[13] - 1.7320508075688772 * inp[15];
        out[14] = 0.0;
        out[15] = 0.0;
        out[16] = inp[16] - 1.7320508075688774 * inp[18];
        out[17] = inp[17] - 1.7320508075688774 * inp[20];
        out[18] = 0.0;
        out[19] = inp[19] - 1.7320508075688774 * inp[22];
        out[20] = 0.0;
        out[21] = inp[21] - 1.7320508075688774 * inp[23];
        out[22] = 0.0;
        out[23] = 0.0;
      } else {
        out[0] = 1.7320508075688772 * inp[2] + inp[0];
        out[1] = 1.7320508075688772 * inp[5] + inp[1];
        out[2] = 0.0;
        out[3] = 1.7320508075688772 * inp[7] + inp[3];
        out[4] = 1.7320508075688772 * inp[9] + inp[4];
        out[5] = 0.0;
        out[6] = 1.7320508075688772 * inp[11] + inp[6];
        out[7] = 0.0;
        out[8] = 1.7320508075688772 * inp[12] + inp[8];
        out[9] = 0.0;
        out[10] = 1.7320508075688772 * inp[14] + inp[10];
        out[11] = 0.0;
        out[12] = 0.0;
        out[13] = 1.7320508075688772 * inp[15] + inp[13];
        out[14] = 0.0;
        out[15] = 0.0;
        out[16] = 1.7320508075688774 * inp[18] + inp[16];
        out[17] = 1.7320508075688774 * inp[20] + inp[17];
        out[18] = 0.0;
        out[19] = 1.7320508075688774 * inp[22] + inp[19];
        out[20] = 0.0;
        out[21] = 1.7320508075688774 * inp[23] + inp[21];
        out[22] = 0.0;
        out[23] = 0.0;
      }
    } else if (dir == 2) {
      if (edge == GKYL_LOWER_EDGE) {
        out[0] = 2.23606797749979 * inp[16] - 1.7320508075688772 * inp[3] + inp[0];
        out[1] = 2.2360679774997902 * inp[17] - 1.7320508075688772 * inp[6] + inp[1];
        out[2] = 2.2360679774997902 * inp[18] - 1.7320508075688772 * inp[7] + inp[2];
        out[3] = 0.0;
        out[4] = 2.2360679774997902 * inp[19] - 1.7320508075688772 * inp[10] + inp[4];
        out[5] = 2.23606797749979 * inp[20] - 1.7320508075688772 * inp[11] + inp[5];
        out[6] = 0.0;
        out[7] = 0.0;
        out[8] = 2.23606797749979 * inp[21] - 1.7320508075688772 * inp[13] + inp[8];
        out[9] = 2.23606797749979 * inp[22] - 1.7320508075688772 * inp[14] + inp[9];
        out[10] = 0.0;
        out[11] = 0.0;
        out[12] = 2.2360679774997902 * inp[23] - 1.7320508075688772 * inp[15] + inp[12];
        out[13] = 0.0;
        out[14] = 0.0;
        out[15] = 0.0;
        out[16] = 0.0;
        out[17] = 0.0;
        out[18] = 0.0;
        out[19] = 0.0;
        out[20] = 0.0;
        out[21] = 0.0;
        out[22] = 0.0;
        out[23] = 0.0;
      } else {
        out[0] = 2.23606797749979 * inp[16] + 1.7320508075688772 * inp[3] + inp[0];
        out[1] = 2.2360679774997902 * inp[17] + 1.7320508075688772 * inp[6] + inp[1];
        out[2] = 2.2360679774997902 * inp[18] + 1.7320508075688772 * inp[7] + inp[2];
        out[3] = 0.0;
        out[4] = 2.2360679774997902 * inp[19] + 1.7320508075688772 * inp[10] + inp[4];
        out[5] = 2.23606797749979 * inp[20] + 1.7320508075688772 * inp[11] + inp[5];
        out[6] = 0.0;
        out[7] = 0.0;
        out[8] = 2.23606797749979 * inp[21] + 1.7320508075688772 * inp[13] + inp[8];
        out[9] = 2.23606797749979 * inp[22] + 1.7320508075688772 * inp[14] + inp[9];
        out[10] = 0.0;
        out[11] = 0.0;
        out[12] = 2.2360679774997902 * inp[23] + 1.7320508075688772 * inp[15] + inp[12];
        out[13] = 0.0;
        out[14] = 0.0;
        out[15] = 0.0;
        out[16] = 0.0;
        out[17] = 0.0;
        out[18] = 0.0;
        out[19] = 0.0;
        out[20] = 0.0;
        out[21] = 0.0;
        out[22] = 0.0;
        out[23] = 0.0;
      }
    } else if (dir == 3) {
      if (edge == GKYL_LOWER_EDGE) {
        out[0] = inp[0] - 1.7320508075688772 * inp[4];
        out[1] = inp[1] - 1.7320508075688772 * inp[8];
        out[2] = inp[2] - 1.7320508075688772 * inp[9];
        out[3] = inp[3] - 1.7320508075688772 * inp[10];
        out[4] = 0.0;
        out[5] = inp[5] - 1.7320508075688772 * inp[12];
        out[6] = inp[6] - 1.7320508075688772 * inp[13];
        out[7] = inp[7] - 1.7320508075688772 * inp[14];
        out[8] = 0.0;
        out[9] = 0.0;
        out[10] = 0.0;
        out[11] = inp[11] - 1.7320508075688772 * inp[15];
        out[12] = 0.0;
        out[13] = 0.0;
        out[14] = 0.0;
        out[15] = 0.0;
        out[16] = inp[16] - 1.7320508075688774 * inp[19];
        out[17] = inp[17] - 1.7320508075688774 * inp[21];
        out[18] = inp[18] - 1.7320508075688774 * inp[22];
        out[19] = 0.0;
        out[20] = inp[20] - 1.7320508075688774 * inp[23];
        out[21] = 0.0;
        out[22] = 0.0;
        out[23] = 0.0;
      } else {
        out[0] = 1.7320508075688772 * inp[4] + inp[0];
        out[1] = 1.7320508075688772 * inp[8] + inp[1];
        out[2] = 1.7320508075688772 * inp[9] + inp[2];
        out[3] = 1.7320508075688772 * inp[10] + inp[3];
        out[4] = 0.0;
        out[5] = 1.7320508075688772 * inp[12] + inp[5];
        out[6] = 1.7320508075688772 * inp[13] + inp[6];
        out[7] = 1.7320508075688772 * inp[14] + inp[7];
        out[8] = 0.0;
        out[9] = 0.0;
        out[10] = 0.0;
        out[11] = 1.7320508075688772 * inp[15] + inp[11];
        out[12] = 0.0;
        out[13] = 0.0;
        out[14] = 0.0;
        out[15] = 0.0;
        out[16] = 1.7320508075688774 * inp[19] + inp[16];
        out[17] = 1.7320508075688774 * inp[21] + inp[17];
        out[18] = 1.7320508075688774 * inp[22] + inp[18];
        out[19] = 0.0;
        out[20] = 1.7320508075688774 * inp[23] + inp[20];
        out[21] = 0.0;
        out[22] = 0.0;
        out[23] = 0.0;
      }
    }
  } else if (pdim == 5) { // 3x2v
    if (dir == 0) {
      if (edge == GKYL_LOWER_EDGE) {
        out[0] = inp[0] - 1.7320508075688772 * inp[1];
        out[1] = 0.0;
        out[2] = inp[2] - 1.7320508075688772 * inp[6];
        out[3] = inp[3] - 1.7320508075688772 * inp[7];
        out[4] = inp[4] - 1.7320508075688772 * inp[9];
        out[5] = inp[5] - 1.7320508075688772 * inp[12];
        out[6] = 0.0;
        out[7] = 0.0;
        out[8] = inp[8] - 1.7320508075688772 * inp[16];
        out[9] = 0.0;
        out[10] = inp[10] - 1.7320508075688772 * inp[17];
        out[11] = inp[11] - 1.7320508075688772 * inp[18];
        out[12] = 0.0;
        out[13] = inp[13] - 1.7320508075688772 * inp[20];
        out[14] = inp[14] - 1.7320508075688772 * inp[21];
        out[15] = inp[15] - 1.7320508075688772 * inp[23];
        out[16] = 0.0;
        out[17] = 0.0;
        out[18] = 0.0;
        out[19] = inp[19] - 1.7320508075688772 * inp[26];
        out[20] = 0.0;
        out[21] = 0.0;
        out[22] = inp[22] - 1.7320508075688772 * inp[27];
        out[23] = 0.0;
        out[24] = inp[24] - 1.7320508075688772 * inp[28];
        out[25] = inp[25] - 1.7320508075688772 * inp[29];
        out[26] = 0.0;
        out[27] = 0.0;
        out[28] = 0.0;
        out[29] = 0.0;
        out[30] = inp[30] - 1.7320508075688772 * inp[31];
        out[31] = 0.0;
        out[32] = inp[32] - 1.7320508075688774 * inp[33];
        out[33] = 0.0;
        out[34] = inp[34] - 1.7320508075688774 * inp[37];
        out[35] = inp[35] - 1.7320508075688774 * inp[38];
        out[36] = inp[36] - 1.7320508075688774 * inp[40];
        out[37] = 0.0;
        out[38] = 0.0;
        out[39] = inp[39] - 1.7320508075688774 * inp[43];
        out[40] = 0.0;
        out[41] = inp[41] - 1.7320508075688774 * inp[44];
        out[42] = inp[42] - 1.7320508075688774 * inp[45];
        out[43] = 0.0;
        out[44] = 0.0;
        out[45] = 0.0;
        out[46] = inp[46] - 1.7320508075688774 * inp[47];
        out[47] = 0.0;
      } else {
        out[0] = 1.7320508075688772 * inp[1] + inp[0];
        out[1] = 0.0;
        out[2] = 1.7320508075688772 * inp[6] + inp[2];
        out[3] = 1.7320508075688772 * inp[7] + inp[3];
        out[4] = 1.7320508075688772 * inp[9] + inp[4];
        out[5] = 1.7320508075688772 * inp[12] + inp[5];
        out[6] = 0.0;
        out[7] = 0.0;
        out[8] = 1.7320508075688772 * inp[16] + inp[8];
        out[9] = 0.0;
        out[10] = 1.7320508075688772 * inp[17] + inp[10];
        out[11] = 1.7320508075688772 * inp[18] + inp[11];
        out[12] = 0.0;
        out[13] = 1.7320508075688772 * inp[20] + inp[13];
        out[14] = 1.7320508075688772 * inp[21] + inp[14];
        out[15] = 1.7320508075688772 * inp[23] + inp[15];
        out[16] = 0.0;
        out[17] = 0.0;
        out[18] = 0.0;
        out[19] = 1.7320508075688772 * inp[26] + inp[19];
        out[20] = 0.0;
        out[21] = 0.0;
        out[22] = 1.7320508075688772 * inp[27] + inp[22];
        out[23] = 0.0;
        out[24] = 1.7320508075688772 * inp[28] + inp[24];
        out[25] = 1.7320508075688772 * inp[29] + inp[25];
        out[26] = 0.0;
        out[27] = 0.0;
        out[28] = 0.0;
        out[29] = 0.0;
        out[30] = 1.7320508075688772 * inp[31] + inp[30];
        out[31] = 0.0;
        out[32] = 1.7320508075688774 * inp[33] + inp[32];
        out[33] = 0.0;
        out[34] = 1.7320508075688774 * inp[37] + inp[34];
        out[35] = 1.7320508075688774 * inp[38] + inp[35];
        out[36] = 1.7320508075688774 * inp[40] + inp[36];
        out[37] = 0.0;
        out[38] = 0.0;
        out[39] = 1.7320508075688774 * inp[43] + inp[39];
        out[40] = 0.0;
        out[41] = 1.7320508075688774 * inp[44] + inp[41];
        out[42] = 1.7320508075688774 * inp[45] + inp[42];
        out[43] = 0.0;
        out[44] = 0.0;
        out[45] = 0.0;
        out[46] = 1.7320508075688774 * inp[47] + inp[46];
        out[47] = 0.0;
      }
    } else if (dir == 1) {
      if (edge == GKYL_LOWER_EDGE) {
        out[0] = inp[0] - 1.7320508075688772 * inp[2];
        out[1] = inp[1] - 1.7320508075688772 * inp[6];
        out[2] = 0.0;
        out[3] = inp[3] - 1.7320508075688772 * inp[8];
        out[4] = inp[4] - 1.7320508075688772 * inp[10];
        out[5] = inp[5] - 1.7320508075688772 * inp[13];
        out[6] = 0.0;
        out[7] = inp[7] - 1.7320508075688772 * inp[16];
        out[8] = 0.0;
        out[9] = inp[9] - 1.7320508075688772 * inp[17];
        out[10] = 0.0;
        out[11] = inp[11] - 1.7320508075688772 * inp[19];
        out[12] = inp[12] - 1.7320508075688772 * inp[20];
        out[13] = 0.0;
        out[14] = inp[14] - 1.7320508075688772 * inp[22];
        out[15] = inp[15] - 1.7320508075688772 * inp[24];
        out[16] = 0.0;
        out[17] = 0.0;
        out[18] = inp[18] - 1.7320508075688772 * inp[26];
        out[19] = 0.0;
        out[20] = 0.0;
        out[21] = inp[21] - 1.7320508075688772 * inp[27];
        out[22] = 0.0;
        out[23] = inp[23] - 1.7320508075688772 * inp[28];
        out[24] = 0.0;
        out[25] = inp[25] - 1.7320508075688772 * inp[30];
        out[26] = 0.0;
        out[27] = 0.0;
        out[28] = 0.0;
        out[29] = inp[29] - 1.7320508075688772 * inp[31];
        out[30] = 0.0;
        out[31] = 0.0;
        out[32] = inp[32] - 1.7320508075688774 * inp[34];
        out[33] = inp[33] - 1.7320508075688774 * inp[37];
        out[34] = 0.0;
        out[35] = inp[35] - 1.7320508075688774 * inp[39];
        out[36] = inp[36] - 1.7320508075688774 * inp[41];
        out[37] = 0.0;
        out[38] = inp[38] - 1.7320508075688774 * inp[43];
        out[39] = 0.0;
        out[40] = inp[40] - 1.7320508075688774 * inp[44];
        out[41] = 0.0;
        out[42] = inp[42] - 1.7320508075688774 * inp[46];
        out[43] = 0.0;
        out[44] = 0.0;
        out[45] = inp[45] - 1.7320508075688774 * inp[47];
        out[46] = 0.0;
        out[47] = 0.0;
      } else {
        out[0] = 1.7320508075688772 * inp[2] + inp[0];
        out[1] = 1.7320508075688772 * inp[6] + inp[1];
        out[2] = 0.0;
        out[3] = 1.7320508075688772 * inp[8] + inp[3];
        out[4] = 1.7320508075688772 * inp[10] + inp[4];
        out[5] = 1.7320508075688772 * inp[13] + inp[5];
        out[6] = 0.0;
        out[7] = 1.7320508075688772 * inp[16] + inp[7];
        out[8] = 0.0;
        out[9] = 1.7320508075688772 * inp[17] + inp[9];
        out[10] = 0.0;
        out[11] = 1.7320508075688772 * inp[19] + inp[11];
        out[12] = 1.7320508075688772 * inp[20] + inp[12];
        out[13] = 0.0;
        out[14] = 1.7320508075688772 * inp[22] + inp[14];
        out[15] = 1.7320508075688772 * inp[24] + inp[15];
        out[16] = 0.0;
        out[17] = 0.0;
        out[18] = 1.7320508075688772 * inp[26] + inp[18];
        out[19] = 0.0;
        out[20] = 0.0;
        out[21] = 1.7320508075688772 * inp[27] + inp[21];
        out[22] = 0.0;
        out[23] = 1.7320508075688772 * inp[28] + inp[23];
        out[24] = 0.0;
        out[25] = 1.7320508075688772 * inp[30] + inp[25];
        out[26] = 0.0;
        out[27] = 0.0;
        out[28] = 0.0;
        out[29] = 1.7320508075688772 * inp[31] + inp[29];
        out[30] = 0.0;
        out[31] = 0.0;
        out[32] = 1.7320508075688774 * inp[34] + inp[32];
        out[33] = 1.7320508075688774 * inp[37] + inp[33];
        out[34] = 0.0;
        out[35] = 1.7320508075688774 * inp[39] + inp[35];
        out[36] = 1.7320508075688774 * inp[41] + inp[36];
        out[37] = 0.0;
        out[38] = 1.7320508075688774 * inp[43] + inp[38];
        out[39] = 0.0;
        out[40] = 1.7320508075688774 * inp[44] + inp[40];
        out[41] = 0.0;
        out[42] = 1.7320508075688774 * inp[46] + inp[42];
        out[43] = 0.0;
        out[44] = 0.0;
        out[45] = 1.7320508075688774 * inp[47] + inp[45];
        out[46] = 0.0;
        out[47] = 0.0;
      }
    } else if (dir == 2) {
      if (edge == GKYL_LOWER_EDGE) {
        out[0] = inp[0] - 1.7320508075688772 * inp[3];
        out[1] = inp[1] - 1.7320508075688772 * inp[7];
        out[2] = inp[2] - 1.7320508075688772 * inp[8];
        out[3] = 0.0;
        out[4] = inp[4] - 1.7320508075688772 * inp[11];
        out[5] = inp[5] - 1.7320508075688772 * inp[14];
        out[6] = inp[6] - 1.7320508075688772 * inp[16];
        out[7] = 0.0;
        out[8] = 0.0;
        out[9] = inp[9] - 1.7320508075688772 * inp[18];
        out[10] = inp[10] - 1.7320508075688772 * inp[19];
        out[11] = 0.0;
        out[12] = inp[12] - 1.7320508075688772 * inp[21];
        out[13] = inp[13] - 1.7320508075688772 * inp[22];
        out[14] = 0.0;
        out[15] = inp[15] - 1.7320508075688772 * inp[25];
        out[16] = 0.0;
        out[17] = inp[17] - 1.7320508075688772 * inp[26];
        out[18] = 0.0;
        out[19] = 0.0;
        out[20] = inp[20] - 1.7320508075688772 * inp[27];
        out[21] = 0.0;
        out[22] = 0.0;
        out[23] = inp[23] - 1.7320508075688772 * inp[29];
        out[24] = inp[24] - 1.7320508075688772 * inp[30];
        out[25] = 0.0;
        out[26] = 0.0;
        out[27] = 0.0;
        out[28] = inp[28] - 1.7320508075688772 * inp[31];
        out[29] = 0.0;
        out[30] = 0.0;
        out[31] = 0.0;
        out[32] = inp[32] - 1.7320508075688774 * inp[35];
        out[33] = inp[33] - 1.7320508075688774 * inp[38];
        out[34] = inp[34] - 1.7320508075688774 * inp[39];
        out[35] = 0.0;
        out[36] = inp[36] - 1.7320508075688774 * inp[42];
        out[37] = inp[37] - 1.7320508075688774 * inp[43];
        out[38] = 0.0;
        out[39] = 0.0;
        out[40] = inp[40] - 1.7320508075688774 * inp[45];
        out[41] = inp[41] - 1.7320508075688774 * inp[46];
        out[42] = 0.0;
        out[43] = 0.0;
        out[44] = inp[44] - 1.7320508075688774 * inp[47];
        out[45] = 0.0;
        out[46] = 0.0;
        out[47] = 0.0;
      } else {
        out[0] = 1.7320508075688772 * inp[3] + inp[0];
        out[1] = 1.7320508075688772 * inp[7] + inp[1];
        out[2] = 1.7320508075688772 * inp[8] + inp[2];
        out[3] = 0.0;
        out[4] = 1.7320508075688772 * inp[11] + inp[4];
        out[5] = 1.7320508075688772 * inp[14] + inp[5];
        out[6] = 1.7320508075688772 * inp[16] + inp[6];
        out[7] = 0.0;
        out[8] = 0.0;
        out[9] = 1.7320508075688772 * inp[18] + inp[9];
        out[10] = 1.7320508075688772 * inp[19] + inp[10];
        out[11] = 0.0;
        out[12] = 1.7320508075688772 * inp[21] + inp[12];
        out[13] = 1.7320508075688772 * inp[22] + inp[13];
        out[14] = 0.0;
        out[15] = 1.7320508075688772 * inp[25] + inp[15];
        out[16] = 0.0;
        out[17] = 1.7320508075688772 * inp[26] + inp[17];
        out[18] = 0.0;
        out[19] = 0.0;
        out[20] = 1.7320508075688772 * inp[27] + inp[20];
        out[21] = 0.0;
        out[22] = 0.0;
        out[23] = 1.7320508075688772 * inp[29] + inp[23];
        out[24] = 1.7320508075688772 * inp[30] + inp[24];
        out[25] = 0.0;
        out[26] = 0.0;
        out[27] = 0.0;
        out[28] = 1.7320508075688772 * inp[31] + inp[28];
        out[29] = 0.0;
        out[30] = 0.0;
        out[31] = 0.0;
        out[32] = 1.7320508075688774 * inp[35] + inp[32];
        out[33] = 1.7320508075688774 * inp[38] + inp[33];
        out[34] = 1.7320508075688774 * inp[39] + inp[34];
        out[35] = 0.0;
        out[36] = 1.7320508075688774 * inp[42] + inp[36];
        out[37] = 1.7320508075688774 * inp[43] + inp[37];
        out[38] = 0.0;
        out[39] = 0.0;
        out[40] = 1.7320508075688774 * inp[45] + inp[40];
        out[41] = 1.7320508075688774 * inp[46] + inp[41];
        out[42] = 0.0;
        out[43] = 0.0;
        out[44] = 1.7320508075688774 * inp[47] + inp[44];
        out[45] = 0.0;
        out[46] = 0.0;
        out[47] = 0.0;
      }
    } else if (dir == 3) {
      if (edge == GKYL_LOWER_EDGE) {
        out[0] = 2.23606797749979 * inp[32] - 1.7320508075688772 * inp[4] + inp[0];
        out[1] = 2.2360679774997902 * inp[33] - 1.7320508075688772 * inp[9] + inp[1];
        out[2] = 2.2360679774997902 * inp[34] - 1.7320508075688772 * inp[10] + inp[2];
        out[3] = 2.2360679774997902 * inp[35] - 1.7320508075688772 * inp[11] + inp[3];
        out[4] = 0.0;
        out[5] = 2.2360679774997902 * inp[36] - 1.7320508075688772 * inp[15] + inp[5];
        out[6] = 2.23606797749979 * inp[37] - 1.7320508075688772 * inp[17] + inp[6];
        out[7] = 2.23606797749979 * inp[38] - 1.7320508075688772 * inp[18] + inp[7];
        out[8] = 2.23606797749979 * inp[39] - 1.7320508075688772 * inp[19] + inp[8];
        out[9] = 0.0;
        out[10] = 0.0;
        out[11] = 0.0;
        out[12] = 2.23606797749979 * inp[40] - 1.7320508075688772 * inp[23] + inp[12];
        out[13] = 2.23606797749979 * inp[41] - 1.7320508075688772 * inp[24] + inp[13];
        out[14] = 2.23606797749979 * inp[42] - 1.7320508075688772 * inp[25] + inp[14];
        out[15] = 0.0;
        out[16] = 2.2360679774997902 * inp[43] - 1.7320508075688772 * inp[26] + inp[16];
        out[17] = 0.0;
        out[18] = 0.0;
        out[19] = 0.0;
        out[20] = 2.2360679774997902 * inp[44] - 1.7320508075688772 * inp[28] + inp[20];
        out[21] = 2.2360679774997902 * inp[45] - 1.7320508075688772 * inp[29] + inp[21];
        out[22] = 2.2360679774997902 * inp[46] - 1.7320508075688772 * inp[30] + inp[22];
        out[23] = 0.0;
        out[24] = 0.0;
        out[25] = 0.0;
        out[26] = 0.0;
        out[27] = 2.23606797749979 * inp[47] - 1.7320508075688772 * inp[31] + inp[27];
        out[28] = 0.0;
        out[29] = 0.0;
        out[30] = 0.0;
        out[31] = 0.0;
        out[32] = 0.0;
        out[33] = 0.0;
        out[34] = 0.0;
        out[35] = 0.0;
        out[36] = 0.0;
        out[37] = 0.0;
        out[38] = 0.0;
        out[39] = 0.0;
        out[40] = 0.0;
        out[41] = 0.0;
        out[42] = 0.0;
        out[43] = 0.0;
        out[44] = 0.0;
        out[45] = 0.0;
        out[46] = 0.0;
        out[47] = 0.0;
      } else {
        out[0] = 2.23606797749979 * inp[32] + 1.7320508075688772 * inp[4] + inp[0];
        out[1] = 2.2360679774997902 * inp[33] + 1.7320508075688772 * inp[9] + inp[1];
        out[2] = 2.2360679774997902 * inp[34] + 1.7320508075688772 * inp[10] + inp[2];
        out[3] = 2.2360679774997902 * inp[35] + 1.7320508075688772 * inp[11] + inp[3];
        out[4] = 0.0;
        out[5] = 2.2360679774997902 * inp[36] + 1.7320508075688772 * inp[15] + inp[5];
        out[6] = 2.23606797749979 * inp[37] + 1.7320508075688772 * inp[17] + inp[6];
        out[7] = 2.23606797749979 * inp[38] + 1.7320508075688772 * inp[18] + inp[7];
        out[8] = 2.23606797749979 * inp[39] + 1.7320508075688772 * inp[19] + inp[8];
        out[9] = 0.0;
        out[10] = 0.0;
        out[11] = 0.0;
        out[12] = 2.23606797749979 * inp[40] + 1.7320508075688772 * inp[23] + inp[12];
        out[13] = 2.23606797749979 * inp[41] + 1.7320508075688772 * inp[24] + inp[13];
        out[14] = 2.23606797749979 * inp[42] + 1.7320508075688772 * inp[25] + inp[14];
        out[15] = 0.0;
        out[16] = 2.2360679774997902 * inp[43] + 1.7320508075688772 * inp[26] + inp[16];
        out[17] = 0.0;
        out[18] = 0.0;
        out[19] = 0.0;
        out[20] = 2.2360679774997902 * inp[44] + 1.7320508075688772 * inp[28] + inp[20];
        out[21] = 2.2360679774997902 * inp[45] + 1.7320508075688772 * inp[29] + inp[21];
        out[22] = 2.2360679774997902 * inp[46] + 1.7320508075688772 * inp[30] + inp[22];
        out[23] = 0.0;
        out[24] = 0.0;
        out[25] = 0.0;
        out[26] = 0.0;
        out[27] = 2.23606797749979 * inp[47] + 1.7320508075688772 * inp[31] + inp[27];
        out[28] = 0.0;
        out[29] = 0.0;
        out[30] = 0.0;
        out[31] = 0.0;
        out[32] = 0.0;
        out[33] = 0.0;
        out[34] = 0.0;
        out[35] = 0.0;
        out[36] = 0.0;
        out[37] = 0.0;
        out[38] = 0.0;
        out[39] = 0.0;
        out[40] = 0.0;
        out[41] = 0.0;
        out[42] = 0.0;
        out[43] = 0.0;
        out[44] = 0.0;
        out[45] = 0.0;
        out[46] = 0.0;
        out[47] = 0.0;
      }
    } else if (dir == 4) {
      if (edge == GKYL_LOWER_EDGE) {
        out[0] = inp[0] - 1.7320508075688772 * inp[5];
        out[1] = inp[1] - 1.7320508075688772 * inp[12];
        out[2] = inp[2] - 1.7320508075688772 * inp[13];
        out[3] = inp[3] - 1.7320508075688772 * inp[14];
        out[4] = inp[4] - 1.7320508075688772 * inp[15];
        out[5] = 0.0;
        out[6] = inp[6] - 1.7320508075688772 * inp[20];
        out[7] = inp[7] - 1.7320508075688772 * inp[21];
        out[8] = inp[8] - 1.7320508075688772 * inp[22];
        out[9] = inp[9] - 1.7320508075688772 * inp[23];
        out[10] = inp[10] - 1.7320508075688772 * inp[24];
        out[11] = inp[11] - 1.7320508075688772 * inp[25];
        out[12] = 0.0;
        out[13] = 0.0;
        out[14] = 0.0;
        out[15] = 0.0;
        out[16] = inp[16] - 1.7320508075688772 * inp[27];
        out[17] = inp[17] - 1.7320508075688772 * inp[28];
        out[18] = inp[18] - 1.7320508075688772 * inp[29];
        out[19] = inp[19] - 1.7320508075688772 * inp[30];
        out[20] = 0.0;
        out[21] = 0.0;
        out[22] = 0.0;
        out[23] = 0.0;
        out[24] = 0.0;
        out[25] = 0.0;
        out[26] = inp[26] - 1.7320508075688772 * inp[31];
        out[27] = 0.0;
        out[28] = 0.0;
        out[29] = 0.0;
        out[30] = 0.0;
        out[31] = 0.0;
        out[32] = inp[32] - 1.7320508075688774 * inp[36];
        out[33] = inp[33] - 1.7320508075688774 * inp[40];
        out[34] = inp[34] - 1.7320508075688774 * inp[41];
        out[35] = inp[35] - 1.7320508075688774 * inp[42];
        out[36] = 0.0;
        out[37] = inp[37] - 1.7320508075688774 * inp[44];
        out[38] = inp[38] - 1.7320508075688774 * inp[45];
        out[39] = inp[39] - 1.7320508075688774 * inp[46];
        out[40] = 0.0;
        out[41] = 0.0;
        out[42] = 0.0;
        out[43] = inp[43] - 1.7320508075688774 * inp[47];
        out[44] = 0.0;
        out[45] = 0.0;
        out[46] = 0.0;
        out[47] = 0.0;
      } else {
        out[0] = 1.7320508075688772 * inp[5] + inp[0];
        out[1] = 1.7320508075688772 * inp[12] + inp[1];
        out[2] = 1.7320508075688772 * inp[13] + inp[2];
        out[3] = 1.7320508075688772 * inp[14] + inp[3];
        out[4] = 1.7320508075688772 * inp[15] + inp[4];
        out[5] = 0.0;
        out[6] = 1.7320508075688772 * inp[20] + inp[6];
        out[7] = 1.7320508075688772 * inp[21] + inp[7];
        out[8] = 1.7320508075688772 * inp[22] + inp[8];
        out[9] = 1.7320508075688772 * inp[23] + inp[9];
        out[10] = 1.7320508075688772 * inp[24] + inp[10];
        out[11] = 1.7320508075688772 * inp[25] + inp[11];
        out[12] = 0.0;
        out[13] = 0.0;
        out[14] = 0.0;
        out[15] = 0.0;
        out[16] = 1.7320508075688772 * inp[27] + inp[16];
        out[17] = 1.7320508075688772 * inp[28] + inp[17];
        out[18] = 1.7320508075688772 * inp[29] + inp[18];
        out[19] = 1.7320508075688772 * inp[30] + inp[19];
        out[20] = 0.0;
        out[21] = 0.0;
        out[22] = 0.0;
        out[23] = 0.0;
        out[24] = 0.0;
        out[25] = 0.0;
        out[26] = 1.7320508075688772 * inp[31] + inp[26];
        out[27] = 0.0;
        out[28] = 0.0;
        out[29] = 0.0;
        out[30] = 0.0;
        out[31] = 0.0;
        out[32] = 1.7320508075688774 * inp[36] + inp[32];
        out[33] = 1.7320508075688774 * inp[40] + inp[33];
        out[34] = 1.7320508075688774 * inp[41] + inp[34];
        out[35] = 1.7320508075688774 * inp[42] + inp[35];
        out[36] = 0.0;
        out[37] = 1.7320508075688774 * inp[44] + inp[37];
        out[38] = 1.7320508075688774 * inp[45] + inp[38];
        out[39] = 1.7320508075688774 * inp[46] + inp[39];
        out[40] = 0.0;
        out[41] = 0.0;
        out[42] = 0.0;
        out[43] = 1.7320508075688774 * inp[47] + inp[43];
        out[44] = 0.0;
        out[45] = 0.0;
        out[46] = 0.0;
        out[47] = 0.0;
      }
    }
  }
}

GKYL_CU_D static void
phase_boundary_value_bc(size_t nc, double *out, const double *inp, void *ctx)
{
  struct dg_bc_ctx *mc = (struct dg_bc_ctx *)ctx;
  phase_boundary_value_bc_eval(mc->basis->ndim, mc->dir, mc->edge, out, inp);
}
