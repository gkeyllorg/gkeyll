#pragma once

// Private header for bc_basic updater, not for direct use in user code.

#include <gkyl_bc_basic.h>
#include <gkyl_alloc.h>
#include <gkyl_array_ops.h>
#include <assert.h>
#include <math.h>

// Primary struct in this updater.
struct gkyl_bc_basic {
  int dir, cdim;
  enum gkyl_edge_loc edge;
  enum gkyl_bc_basic_type bctype;
  const struct gkyl_range *skin_r, *ghost_r;
  struct gkyl_array_copy_func *array_copy_func;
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
struct gkyl_array_copy_func *gkyl_bc_basic_create_arr_copy_func_cu(
  int dir, enum gkyl_edge_loc edge, int cdim, enum gkyl_bc_basic_type bctype,
  const struct gkyl_basis *basis, int num_comp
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
  struct dg_bc_ctx *mc = (struct dg_bc_ctx *)ctx;
  int num_comp = mc->ncomp;
  for (int c = 0; c < num_comp; ++c) {
    out[c] = inp[c];
  }
}

// Even mirror image across the boundary of every component (each block of num_basis coefficients).
GKYL_CU_D static void
reflect_bc(size_t nc, double *out, const double *inp, void *ctx)
{
  struct dg_bc_ctx *mc = (struct dg_bc_ctx *)ctx;
  int dir = mc->dir, nb = mc->basis->num_basis;

  for (int b = 0; b < mc->ncomp; b += nb) {
    mc->basis->flip_odd_sign(dir, &inp[b], &out[b]);
  }
}

GKYL_CU_D static void
species_absorb_bc(size_t nc, double *out, const double *inp, void *ctx)
{
  struct dg_bc_ctx *mc = (struct dg_bc_ctx *)ctx;
  int num_comp = mc->ncomp;
  for (int c = 0; c < num_comp; ++c) {
    out[c] = 0.0;
  }
}

GKYL_CU_D static void
species_reflect_bc(size_t nc, double *out, const double *inp, void *ctx)
{
  struct dg_bc_ctx *mc = (struct dg_bc_ctx *)ctx;
  int dir = mc->dir, cdim = mc->cdim;

  mc->basis->flip_odd_sign(dir, inp, out);
  mc->basis->flip_odd_sign(dir + cdim, out, out);
}

GKYL_CU_D static void
conf_boundary_value_bc(size_t nc, double *out, const double *inp, void *ctx)
{
  struct dg_bc_ctx *mc = (struct dg_bc_ctx *)ctx;
  int dir = mc->dir;
  int cdim = mc->cdim;
  enum gkyl_edge_loc edge = mc->edge;

  if (cdim == 1) {
    if (edge == GKYL_LOWER_EDGE) {
      out[0] = inp[0] - sqrt(3.0) * inp[1];
    } else {
      out[0] = inp[0] + sqrt(3.0) * inp[1];
    }
    out[1] = 0.0;
  } else if (cdim == 2) {
    if (dir == 0) {
      if (edge == GKYL_LOWER_EDGE) {
        out[0] = inp[0] - sqrt(3.0) * inp[1];
        out[2] = inp[2] - sqrt(3.0) * inp[3];
      } else {
        out[0] = inp[0] + sqrt(3.0) * inp[1];
        out[2] = inp[2] + sqrt(3.0) * inp[3];
      }
      out[1] = 0.0;
      out[3] = 0.0;
    } else if (dir == 1) {
      if (edge == GKYL_LOWER_EDGE) {
        out[0] = inp[0] - sqrt(3.0) * inp[2];
        out[1] = inp[1] - sqrt(3.0) * inp[3];
      } else {
        out[0] = inp[0] + sqrt(3.0) * inp[2];
        out[1] = inp[1] + sqrt(3.0) * inp[3];
      }
      out[2] = 0.0;
      out[3] = 0.0;
    }
  } else if (cdim == 3) {
    if (dir == 0) {
      if (edge == GKYL_LOWER_EDGE) {
        out[0] = inp[0] - sqrt(3.0) * inp[1];
        out[2] = inp[2] - sqrt(3.0) * inp[4];
        out[3] = inp[3] - sqrt(3.0) * inp[5];
        out[6] = inp[6] - sqrt(3.0) * inp[7];
      } else {
        out[0] = inp[0] + sqrt(3.0) * inp[1];
        out[2] = inp[2] + sqrt(3.0) * inp[4];
        out[3] = inp[3] + sqrt(3.0) * inp[5];
        out[6] = inp[6] + sqrt(3.0) * inp[7];
      }
      out[1] = 0.0;
      out[4] = 0.0;
      out[5] = 0.0;
      out[7] = 0.0;
    } else if (dir == 1) {
      if (edge == GKYL_LOWER_EDGE) {
        out[0] = inp[0] - sqrt(3.0) * inp[2];
        out[1] = inp[1] - sqrt(3.0) * inp[4];
        out[3] = inp[3] - sqrt(3.0) * inp[6];
        out[5] = inp[5] - sqrt(3.0) * inp[7];
      } else {
        out[0] = inp[0] + sqrt(3.0) * inp[2];
        out[1] = inp[1] + sqrt(3.0) * inp[4];
        out[3] = inp[3] + sqrt(3.0) * inp[6];
        out[5] = inp[5] + sqrt(3.0) * inp[7];
      }
      out[2] = 0.0;
      out[4] = 0.0;
      out[6] = 0.0;
      out[7] = 0.0;
    } else if (dir == 2) {
      if (edge == GKYL_LOWER_EDGE) {
        out[0] = inp[0] - sqrt(3.0) * inp[3];
        out[1] = inp[1] - sqrt(3.0) * inp[5];
        out[2] = inp[2] - sqrt(3.0) * inp[6];
        out[4] = inp[4] - sqrt(3.0) * inp[7];
      } else {
        out[0] = inp[0] + sqrt(3.0) * inp[3];
        out[1] = inp[1] + sqrt(3.0) * inp[5];
        out[2] = inp[2] + sqrt(3.0) * inp[6];
        out[4] = inp[4] + sqrt(3.0) * inp[7];
      }
      out[3] = 0.0;
      out[5] = 0.0;
      out[6] = 0.0;
      out[7] = 0.0;
    }
  }
}

enum { M_EX, M_EY, M_EZ, M_BX, M_BY, M_BZ }; // components of EM field
GKYL_CU_D static const int m_flip_even[3][3] = {
  // zero tangent E and zero normal B
  {M_BX, M_EY, M_EZ},
  {M_BY, M_EX, M_EZ},
  {M_BZ, M_EX, M_EY}
};
GKYL_CU_D static const int m_flip_odd[3][3] = {
  // zero gradient
  {M_EX, M_BY, M_BZ},
  {M_EY, M_BX, M_BZ},
  {M_EZ, M_BX, M_BY}
};

// Maxwell's perfect electrical conductor (zero normal B and zero tangent E)
GKYL_CU_D static void
maxwell_pec_bc(size_t nc, double *out, const double *inp, void *ctx)
{
  struct dg_bc_ctx *mc = (struct dg_bc_ctx *)ctx;
  int dir = mc->dir;
  int nbasis = mc->basis->num_basis;

  const int *feven = m_flip_even[dir];
  const int *fodd = m_flip_odd[dir];

  for (int i = 0; i < 3; ++i) {
    int eloc = nbasis * feven[i], oloc = nbasis * fodd[i];
    mc->basis->flip_even_sign(dir, &inp[eloc], &out[eloc]);
    mc->basis->flip_odd_sign(dir, &inp[oloc], &out[oloc]);
  }
  // correction potentials
  int eloc = nbasis * 6, oloc = nbasis * 7;
  mc->basis->flip_even_sign(dir, &inp[eloc], &out[eloc]);
  mc->basis->flip_odd_sign(dir, &inp[oloc], &out[oloc]);
}

GKYL_CU_D static const int m_sym_flip_even[3][3] = {
  // zero tangent B and zero normal E
  {M_EX, M_BY, M_BZ},
  {M_EY, M_BX, M_BZ},
  {M_EZ, M_BX, M_BY}
};
GKYL_CU_D static const int m_sym_flip_odd[3][3] = {
  // zero gradient
  {M_BX, M_EY, M_EZ},
  {M_BY, M_EX, M_EZ},
  {M_BZ, M_EX, M_EY}
};

// Maxwell's symmetry BC (zero normal E and zero tangent B)
GKYL_CU_D static void
maxwell_sym_bc(size_t nc, double *out, const double *inp, void *ctx)
{
  struct dg_bc_ctx *mc = (struct dg_bc_ctx *)ctx;
  int dir = mc->dir;
  int nbasis = mc->basis->num_basis;

  const int *feven = m_sym_flip_even[dir];
  const int *fodd = m_sym_flip_odd[dir];

  for (int i = 0; i < 3; ++i) {
    int eloc = nbasis * feven[i], oloc = nbasis * fodd[i];
    mc->basis->flip_even_sign(dir, &inp[eloc], &out[eloc]);
    mc->basis->flip_odd_sign(dir, &inp[oloc], &out[oloc]);
  }
  // correction potentials
  int eloc = nbasis * 6, oloc = nbasis * 7;
  mc->basis->flip_even_sign(dir, &inp[eloc], &out[eloc]);
  mc->basis->flip_odd_sign(dir, &inp[oloc], &out[oloc]);
}

// Reservoir Maxwell's BCs for heat flux problem
// Based on Roberg-Clark et al. PRL 2018
// NOTE: ONLY WORKS WITH X BOUNDARY
GKYL_CU_D static void
maxwell_reservoir_bc(size_t nc, double *out, const double *inp, void *ctx)
{
  struct dg_bc_ctx *mc = (struct dg_bc_ctx *)ctx;
  int dir = mc->dir;
  int nbasis = mc->basis->num_basis;

  // Zero gradient for Ex, Ez, Bx, Bz
  mc->basis->flip_odd_sign(dir, &inp[nbasis * 0], &out[nbasis * 0]);
  mc->basis->flip_odd_sign(dir, &inp[nbasis * 2], &out[nbasis * 2]);
  mc->basis->flip_odd_sign(dir, &inp[nbasis * 3], &out[nbasis * 3]);
  mc->basis->flip_odd_sign(dir, &inp[nbasis * 5], &out[nbasis * 5]);

  // Zero Ey and By
  mc->basis->flip_even_sign(dir, &inp[nbasis * 1], &out[nbasis * 1]);
  mc->basis->flip_even_sign(dir, &inp[nbasis * 4], &out[nbasis * 4]);

  // correction potentials
  int eloc = nbasis * 6, oloc = nbasis * 7;
  mc->basis->flip_even_sign(dir, &inp[eloc], &out[eloc]);
  mc->basis->flip_odd_sign(dir, &inp[oloc], &out[oloc]);
}

// Maxwell's theta-Pole BC for spherical coordinates
GKYL_CU_D static void
maxwell_theta_pole_bc(size_t nc, double *out, const double *inp, void *ctx)
{
  struct dg_bc_ctx *mc = (struct dg_bc_ctx *)ctx;
  int dir = mc->dir;
  int nbasis = mc->basis->num_basis;

  // This BC only works in the theta direction.
  // r-theta-phi ordering is assumed for EM components in this code
  assert(dir == 1);

  // E^r  : even, E^\theta : odd, E^\phi : even
  // (flip_odd_sign gives the mirror image, flip_even_sign minus the mirror image)
  mc->basis->flip_odd_sign(dir, &inp[nbasis * 0], &out[nbasis * 0]);
  mc->basis->flip_even_sign(dir, &inp[nbasis * 1], &out[nbasis * 1]);
  mc->basis->flip_odd_sign(dir, &inp[nbasis * 2], &out[nbasis * 2]);

  // B^r  : even, B^\theta : odd, B^\phi : even
  // (flip_odd_sign gives the mirror image, flip_even_sign minus the mirror image)
  mc->basis->flip_odd_sign(dir, &inp[nbasis * 3], &out[nbasis * 3]);
  mc->basis->flip_even_sign(dir, &inp[nbasis * 4], &out[nbasis * 4]);
  mc->basis->flip_odd_sign(dir, &inp[nbasis * 5], &out[nbasis * 5]);

  // Correction potentials are scalars and remain continuous at the pole.
  mc->basis->flip_odd_sign(dir, &inp[nbasis * 6], &out[nbasis * 6]);
  mc->basis->flip_odd_sign(dir, &inp[nbasis * 7], &out[nbasis * 7]);
}

// Reflecting wall BCs for PKPM momentum
GKYL_CU_D static void
pkpm_mom_reflect_bc(size_t nc, double *out, const double *inp, void *ctx)
{
  struct dg_bc_ctx *mc = (struct dg_bc_ctx *)ctx;
  int dir = mc->dir;
  int nbasis = mc->basis->num_basis;

  // The PKPM fluid array is [rho, rho ux, rho uy, rho uz, E]: the normal momentum
  // component is odd (block 1 + dir), every other block (density, tangential momenta,
  // energy) is even.
  int ncomp = nc / nbasis;
  for (int i = 0; i < ncomp; ++i) {
    int loc = nbasis * i;
    if (i == dir + 1) {
      mc->basis->flip_even_sign(dir, &inp[loc], &out[loc]);
    } else {
      mc->basis->flip_odd_sign(dir, &inp[loc], &out[loc]);
    }
  }
}

// No-slip wall BCs for PKPM momentum
GKYL_CU_D static void
pkpm_mom_no_slip_bc(size_t nc, double *out, const double *inp, void *ctx)
{
  struct dg_bc_ctx *mc = (struct dg_bc_ctx *)ctx;
  int dir = mc->dir;
  int nbasis = mc->basis->num_basis;

  // zero normal and zero tangent
  for (int i = 0; i < 3; ++i) {
    int loc = nbasis * i;
    mc->basis->flip_even_sign(dir, &inp[loc], &out[loc]);
  }
}

// Reflecting wall BCs for Euler equations
GKYL_CU_D static void
euler_reflect_bc(size_t nc, double *out, const double *inp, void *ctx)
{
  struct dg_bc_ctx *mc = (struct dg_bc_ctx *)ctx;
  int dir = mc->dir;
  int nbasis = mc->basis->num_basis;

  // The fluid array is [rho, rho ux, rho uy, rho uz, E] (no E for isothermal Euler): the
  // ghost cell is the mirror image of the skin cell, with the normal momentum (block 1 + dir)
  // odd and every other block (density, tangential momenta, energy) even.
  int ncomp = nc / nbasis;
  for (int i = 0; i < ncomp; ++i) {
    int loc = nbasis * i;
    if (i == dir + 1) {
      mc->basis->flip_even_sign(dir, &inp[loc], &out[loc]);
    } else {
      mc->basis->flip_odd_sign(dir, &inp[loc], &out[loc]);
    }
  }
}

// Perfectly conducting reflecting wall of MHD, [rho, rho u, E, B, psi] (Newtonian) or
// [D, S, tau, B, psi] (SR): the ghost cell is the mirror image of the skin cell, with the normal
// momentum (block 1 + dir) and the normal field (block 5 + dir) odd and every other block even (B_n
// = 0 on the wall; psi has no jump).
GKYL_CU_D static void
mhd_reflect_bc(size_t nc, double *out, const double *inp, void *ctx)
{
  struct dg_bc_ctx *mc = (struct dg_bc_ctx *)ctx;
  int dir = mc->dir;
  int nbasis = mc->basis->num_basis;
  int ncomp = nc / nbasis;
  for (int i = 0; i < ncomp; ++i) {
    int loc = nbasis * i;
    if (i == dir + 1 || i == dir + 5) {
      mc->basis->flip_even_sign(dir, &inp[loc], &out[loc]);
    } else {
      mc->basis->flip_odd_sign(dir, &inp[loc], &out[loc]);
    }
  }
}

// Reflecting wall of the ten-moment equations, [rho, rho u, P_xx, P_xy, P_xz, P_yy, P_yz, P_zz]: the
// ghost cell is the mirror image of the skin cell, with the components that change sign under the
// reflection n -> -n of the velocities odd: the normal momentum (block 1 + dir) and the components
// P_nt of the second moment with one normal index (blocks 4 + the index of (dir, t), t != dir),
// every other block even.
GKYL_CU_D static void
ten_moment_reflect_bc(size_t nc, double *out, const double *inp, void *ctx)
{
  struct dg_bc_ctx *mc = (struct dg_bc_ctx *)ctx;
  int dir = mc->dir;
  int nbasis = mc->basis->num_basis;
  // Axes (0-based) of the tensor components 11, 12, 13, 22, 23, 33.
  const int ax[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
  for (int i = 0; i < 10; ++i) {
    int loc = nbasis * i;
    bool is_odd = i == dir + 1;
    if (i >= 4) {
      int a = ax[i - 4][0], b = ax[i - 4][1];
      is_odd = (a == dir) != (b == dir);
    }
    if (is_odd) {
      mc->basis->flip_even_sign(dir, &inp[loc], &out[loc]);
    } else {
      mc->basis->flip_odd_sign(dir, &inp[loc], &out[loc]);
    }
  }
}

// Perfectly conducting no-slip wall of MHD: every momentum component (blocks 1 to 3) and the normal
// field (block 5 + dir) odd, every other block even.
GKYL_CU_D static void
mhd_no_slip_bc(size_t nc, double *out, const double *inp, void *ctx)
{
  struct dg_bc_ctx *mc = (struct dg_bc_ctx *)ctx;
  int dir = mc->dir;
  int nbasis = mc->basis->num_basis;
  int ncomp = nc / nbasis;
  for (int i = 0; i < ncomp; ++i) {
    int loc = nbasis * i;
    if ((i >= 1 && i <= 3) || i == dir + 5) {
      mc->basis->flip_even_sign(dir, &inp[loc], &out[loc]);
    } else {
      mc->basis->flip_odd_sign(dir, &inp[loc], &out[loc]);
    }
  }
}

// No-slip wall BCs for Euler equations
GKYL_CU_D static void
euler_no_slip_bc(size_t nc, double *out, const double *inp, void *ctx)
{
  struct dg_bc_ctx *mc = (struct dg_bc_ctx *)ctx;
  int dir = mc->dir;
  int nbasis = mc->basis->num_basis;

  // The ghost cell is the mirror image of the skin cell, with every momentum component odd
  // (zero normal and zero tangent velocity at the wall) and the density and energy even.
  int ncomp = nc / nbasis;
  for (int i = 0; i < ncomp; ++i) {
    int loc = nbasis * i;
    if (i >= 1 && i <= 3) {
      mc->basis->flip_even_sign(dir, &inp[loc], &out[loc]);
    } else {
      mc->basis->flip_odd_sign(dir, &inp[loc], &out[loc]);
    }
  }
}
