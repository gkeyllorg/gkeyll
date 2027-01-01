// Private header: not for direct use
#pragma once

#include <math.h>

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_conf_nodal_priv.h>
#include <gkyl_dg_map.h>
#include <gkyl_dg_metric_records.h>
#include <gkyl_euler_kernels.h>
#include <gkyl_pkpm_layout.h>
#include <gkyl_pkpm_vars_kernels.h>
#include <gkyl_pkpm_kinetic_kernels.h>
#include <gkyl_pkpm_vel_map_priv.h>
#include <gkyl_range.h>
#include <gkyl_util.h>
#include <assert.h>

typedef void (*pkpm_in_cell_grad_t)(
  const double *dxv, const double *jacob_pos, double blend_lo, double blend_up, const double *q_l,
  const double *q_c, const double *q_r, double *GKYL_RESTRICT grad
);

typedef struct {
  pkpm_in_cell_grad_t kernels[3];
} gkyl_dg_pkpm_in_cell_grad_kern_list;

typedef void (*pkpm_diag_t)(
  const double *vlasov_pkpm_moms, const double *bvar, const double *grad_b, const double *u,
  const double *grad_u, const double *theta, const double *alpha_0, const double *xi,
  const double *c_h, double *GKYL_RESTRICT pkpm_prim_io, double *GKYL_RESTRICT pkpm_vars_io
);

typedef int (*pkpm_closure_t)(
  double w_lo, double w_up, const double *jacob_vel_lo, const double *jacob_vel_up,
  const double *norm_moms, const double *rhs_moms, const double *bvar, const double *wn,
  const double *theta, const double *alpha_0_prev, const double *c_h_prev, const double *f_lo,
  const double *f_up, double *GKYL_RESTRICT c_0, double *alpha_0, double *c_h,
  double *GKYL_RESTRICT a_perp, double *GKYL_RESTRICT flux_lo, double *GKYL_RESTRICT flux_up,
  double *GKYL_RESTRICT rate_coef, double *GKYL_RESTRICT cond
);

// Largest number of w-face nodes of a configuration cell (5^cdim) and the size of the rate
// coefficients of the closure kernel ([node][3] and the source rate).
#define PKPM_CLOSURE_MAX_NODES 125
#define PKPM_CLOSURE_RATE_COEF (3 * PKPM_CLOSURE_MAX_NODES + 1)

// Time-step rate of the velocity-space terms in the velocity cell of map vmap, from the rate
// coefficients of the closure kernel: (2 p_v + 1)/2 (2/dw) times the largest bound of the w-flux
// speed over the w-face nodes at the largest |w| of the cell, plus the rate of the closure
// sources. Each cell covers its two faces at its own width.
GKYL_CU_DH static inline double
pkpm_closure_cell_rate(const double *rate_coef, int num_nodes, const double *vmap)
{
  double w_abs, rdw;
  pkpm_vel_map_cell_extent(vmap, &w_abs, &rdw);
  double speed = 0.0;
  for (int n = 0; n < num_nodes; ++n) {
    const double *q = &rate_coef[3 * n];
    speed = fmax(speed, q[0] + (q[1] + q[2] * w_abs) * w_abs);
  }
  return 2.5 * rdw * speed + rate_coef[3 * num_nodes];
}
typedef int (*pkpm_prim_t)(const double *fluid, double *GKYL_RESTRICT u, double *GKYL_RESTRICT xi);
typedef void (*pkpm_int_t)(
  const double *fluid, const double *vlasov_pkpm_moms, const double *u,
  double *GKYL_RESTRICT int_pkpm_vars
);

typedef int (*pkpm_grad_ln_n_t)(
  const double *rho, const double *grad_rho, double *GKYL_RESTRICT grad_ln_n
);

typedef int (*pkpm_normalize_t)(
  const double *norm_moms, const double *f, double *GKYL_RESTRICT fbar
);
typedef void (*pkpm_transverse_t)(const double *bvar, double *GKYL_RESTRICT f);
typedef double (*pkpm_source_t)(
  const double *qmem, const double *omega_p_sq, const double *fluid, double *GKYL_RESTRICT out
);

struct gkyl_dg_calc_pkpm_vars {
  struct gkyl_rect_grid conf_grid; // Configuration space grid for cell spacing and cell center
  int cdim; // Configuration space dimensionality
  int poly_order; // polynomial order (p=1 serendipity only)
  const struct gkyl_vlasov_position_map
    *pos_map; // Position map (acquired; host pointer, 0 on the device copy)
  const struct gkyl_array
    *jacob_pos; // Per-direction Jacobians (borrowed from pos_map; device pointer on device)
  // Records of the geometry (acquired; host pointer, 0 on the device copy), their terms of the map
  // at the volume nodes (struct gkyl_dg_map_vol; borrowed, device pointer on the device copy) and
  // the cell stride of those.
  const struct gkyl_dg_metric_records *records;
  const struct gkyl_array *vol_map;
  int map_stride;
  int num_nodes; // Gauss-Legendre nodes of a cell (those of gkyl_dg_conf_nodal).
  dg_conf_nodal_kern_t conf_to_nodal; // Expansion to node values.
  dg_conf_nodal_kern_t conf_to_modal; // Node values to expansion.

  pkpm_in_cell_grad_t pkpm_in_cell_grad[3]; // in-cell gradient of a 3-vector in each direction
  // closures c_0, a_P/xi, c, a_perp from the configuration-pass rhs moments (host updater only)
  pkpm_closure_t pkpm_closure;
  pkpm_prim_t pkpm_prim; // nodal flow and thermal speed [xi, xi^2, p] of the fluid state
  pkpm_int_t pkpm_int; // cell integrals of the diagnostics of the [rho, M, E] state
  pkpm_grad_ln_n_t pkpm_grad_ln_n; // grad(ln n) by nodal quotient of the gradient of rho
  pkpm_normalize_t pkpm_normalize; // nodal constraint enforcement of the initial distributions
  pkpm_transverse_t pkpm_transverse; // transversality projection of the first-harmonic blocks
  pkpm_source_t pkpm_source; // explicit electromagnetic source of [rho, M, E]
  pkpm_diag_t pkpm_diag; // diagnostic arrays (host updater only)
  int *num_null_rho_dev; // device counter of the null nodes of the last nodal call (0 on host)
  double closure_cond_min; // smallest det/det0 of the closure solves of the last call (host copy)
  unsigned long long *closure_cond_min_dev; // device minimum (bit pattern of the positive double)

  uint32_t flags;
  struct gkyl_dg_calc_pkpm_vars *on_dev; // pointer to itself or device data
};

// Components of a vector along the dual vectors of the grid in one cell: at each Gauss-Legendre
// node the dual vector e^a = J e^a rjac of the terms of the map contracted with the node value
// of the vector, for each direction a of the grid, as the expansion through the node values.
GKYL_CU_DH static inline void
dg_calc_pkpm_vars_contra_cell(
  const struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_dg_map_vol *map, const double *vec,
  double *GKYL_RESTRICT vec_contra
)
{
  int num_nodes = up->num_nodes;
  double node_vec[3][PKPM_MAX_CONF_BASIS], node_contra[PKPM_MAX_CONF_BASIS];
  for (int i = 0; i < 3; ++i) {
    up->conf_to_nodal(&vec[i * num_nodes], node_vec[i]);
  }
  for (int a = 0; a < up->cdim; ++a) {
    for (int n = 0; n < num_nodes; ++n) {
      const double *jac_dual = map[n].jac_dual[a];
      node_contra[n] = map[n].rjac * (jac_dual[0] * node_vec[0][n] + jac_dual[1] * node_vec[1][n] +
                                      jac_dual[2] * node_vec[2][n]);
    }
    up->conf_to_modal(node_contra, &vec_contra[a * num_nodes]);
  }
}

// Dual vectors of the grid in one cell: the Cartesian components of e^a = J e^a rjac of the terms
// of the map at the Gauss-Legendre nodes, for each direction a of the grid, as the expansions
// through the node values.
GKYL_CU_DH static inline void
dg_calc_pkpm_vars_dual_cell(
  const struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_dg_map_vol *map,
  double *GKYL_RESTRICT dual
)
{
  int num_nodes = up->num_nodes;
  double node_dual[PKPM_MAX_CONF_BASIS];
  for (int a = 0; a < up->cdim; ++a) {
    for (int i = 0; i < 3; ++i) {
      for (int n = 0; n < num_nodes; ++n) {
        node_dual[n] = map[n].rjac * map[n].jac_dual[a][i];
      }
      up->conf_to_modal(node_dual, &dual[(3 * a + i) * num_nodes]);
    }
  }
}

// Set the geometry and the nodal kernels of the updater from its input (shared by the host and
// device constructors; the device copy takes the device array of the terms of the map).
static inline void
dg_calc_pkpm_vars_set_geom(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_dg_calc_pkpm_vars_inp *inp
)
{
  up->num_nodes = inp->conf_basis->num_basis;
  up->records = 0;
  up->vol_map = 0;
  up->map_stride = 0;
  if (inp->records) {
    assert(inp->records->cdim == up->cdim && inp->records->num_quad == 2);
    assert(inp->records->num_vol_nodes == up->num_nodes);
    up->records = gkyl_dg_metric_records_acquire(inp->records);
    up->vol_map = inp->records->vol_map;
    up->map_stride = inp->records->map_stride;
  }
  up->conf_to_nodal = dg_conf_nodal_conf_to_nodal_kernels.kernels[up->cdim - 1];
  up->conf_to_modal = dg_conf_nodal_conf_to_modal_kernels.kernels[up->cdim - 1];
}

// Diagnostic arrays (p=1 serendipity). Host updater only: the device kernel takes the diagnostic
// kernel as a template argument (dg_calc_pkpm_vars_cu.cu).
static const pkpm_diag_t ser_pkpm_diag_kernels[] = {
  pkpm_vars_diag_1x_ser_p1, pkpm_vars_diag_2x_ser_p1, pkpm_vars_diag_3x_ser_p1
};

// In-cell gradient of a 3-vector (p=1 serendipity only; indexed [cdim-1].kernels[dir])
GKYL_CU_D static const gkyl_dg_pkpm_in_cell_grad_kern_list ser_pkpm_in_cell_grad_kernels[] = {
  {pkpm_vars_in_cell_grad_x_1x_ser_p1, NULL, NULL}, // 0
  {pkpm_vars_in_cell_grad_x_2x_ser_p1, pkpm_vars_in_cell_grad_y_2x_ser_p1, NULL}, // 1
  {pkpm_vars_in_cell_grad_x_3x_ser_p1, pkpm_vars_in_cell_grad_y_3x_ser_p1,
   pkpm_vars_in_cell_grad_z_3x_ser_p1} // 2
};

GKYL_CU_D static pkpm_in_cell_grad_t
choose_pkpm_in_cell_grad_kern(enum gkyl_basis_type b_type, int cdim, int poly_order, int dir)
{
  if (poly_order == 1 &&
      (b_type == GKYL_BASIS_MODAL_SERENDIPITY || b_type == GKYL_BASIS_MODAL_TENSOR)) {
    return ser_pkpm_in_cell_grad_kernels[cdim - 1].kernels[dir];
  }
  return 0;
}

static inline pkpm_diag_t
choose_pkpm_diag_kern(enum gkyl_basis_type b_type, int cdim, int poly_order)
{
  if (poly_order == 1 &&
      (b_type == GKYL_BASIS_MODAL_SERENDIPITY || b_type == GKYL_BASIS_MODAL_TENSOR)) {
    return ser_pkpm_diag_kernels[cdim - 1];
  }
  return 0;
}

// Closures of the normalized kinetic update: c_0, a_P/xi, the heating rate c and a_perp, with
// the velocity-space edge fluxes (p=1 serendipity). Host updater only: the device kernel takes the
// closure kernel as a template argument (dg_calc_pkpm_vars_cu.cu).
static const pkpm_closure_t ser_pkpm_closure_kernels[] = {
  pkpm_vars_closure_1x_ser_p1, pkpm_vars_closure_2x_ser_p1, pkpm_vars_closure_3x_ser_p1
};
static inline pkpm_closure_t
choose_pkpm_closure_kern(enum gkyl_basis_type b_type, int cdim, int poly_order)
{
  if (poly_order == 1 &&
      (b_type == GKYL_BASIS_MODAL_SERENDIPITY || b_type == GKYL_BASIS_MODAL_TENSOR)) {
    return ser_pkpm_closure_kernels[cdim - 1];
  }
  return 0;
}
// Nodal flow u and thermal speed [xi, xi^2, p] of the fluid state (p=1 serendipity)
GKYL_CU_D static const pkpm_prim_t ser_pkpm_prim_kernels[] = {
  pkpm_vars_prim_1x_ser_p1, pkpm_vars_prim_2x_ser_p1, pkpm_vars_prim_3x_ser_p1
};
GKYL_CU_D static pkpm_prim_t
choose_pkpm_prim_kern(enum gkyl_basis_type b_type, int cdim, int poly_order)
{
  if (poly_order == 1 &&
      (b_type == GKYL_BASIS_MODAL_SERENDIPITY || b_type == GKYL_BASIS_MODAL_TENSOR)) {
    return ser_pkpm_prim_kernels[cdim - 1];
  }
  return 0;
}
GKYL_CU_D static const pkpm_int_t ser_pkpm_int_kernels[] = {
  pkpm_vars_int_1x_ser_p1, pkpm_vars_int_2x_ser_p1, pkpm_vars_int_3x_ser_p1
};
GKYL_CU_D static pkpm_int_t
choose_pkpm_int_kern(enum gkyl_basis_type b_type, int cdim, int poly_order)
{
  if (poly_order == 1 &&
      (b_type == GKYL_BASIS_MODAL_SERENDIPITY || b_type == GKYL_BASIS_MODAL_TENSOR)) {
    return ser_pkpm_int_kernels[cdim - 1];
  }
  return 0;
}

// grad(ln n) by nodal quotient of the gradient of rho (p=1 serendipity)
GKYL_CU_D static const pkpm_grad_ln_n_t ser_pkpm_grad_ln_n_kernels[] = {
  pkpm_vars_grad_ln_n_1x_ser_p1, pkpm_vars_grad_ln_n_2x_ser_p1, pkpm_vars_grad_ln_n_3x_ser_p1
};
GKYL_CU_D static pkpm_grad_ln_n_t
choose_pkpm_grad_ln_n_kern(enum gkyl_basis_type b_type, int cdim, int poly_order)
{
  if (poly_order == 1 &&
      (b_type == GKYL_BASIS_MODAL_SERENDIPITY || b_type == GKYL_BASIS_MODAL_TENSOR)) {
    return ser_pkpm_grad_ln_n_kernels[cdim - 1];
  }
  return 0;
}
// Nodal constraint enforcement of the initial normalized distributions (p=1 serendipity)
GKYL_CU_D static const pkpm_normalize_t ser_pkpm_normalize_kernels[] = {
  pkpm_dist_normalize_1x1v_ser_p1, pkpm_dist_normalize_2x1v_ser_p1, pkpm_dist_normalize_3x1v_ser_p1
};
GKYL_CU_D static pkpm_normalize_t
choose_pkpm_normalize_kern(enum gkyl_basis_type b_type, int cdim, int poly_order)
{
  if (poly_order == 1 &&
      (b_type == GKYL_BASIS_MODAL_SERENDIPITY || b_type == GKYL_BASIS_MODAL_TENSOR)) {
    return ser_pkpm_normalize_kernels[cdim - 1];
  }
  return 0;
}
// Transversality projection of the first-harmonic blocks (p=1 serendipity)
GKYL_CU_D static const pkpm_transverse_t ser_pkpm_transverse_kernels[] = {
  pkpm_dist_transverse_1x1v_ser_p1, pkpm_dist_transverse_2x1v_ser_p1,
  pkpm_dist_transverse_3x1v_ser_p1
};
GKYL_CU_D static pkpm_transverse_t
choose_pkpm_transverse_kern(enum gkyl_basis_type b_type, int cdim, int poly_order)
{
  if (poly_order == 1 &&
      (b_type == GKYL_BASIS_MODAL_SERENDIPITY || b_type == GKYL_BASIS_MODAL_TENSOR)) {
    return ser_pkpm_transverse_kernels[cdim - 1];
  }
  return 0;
}
// Explicit electromagnetic source of [rho, M, E] (p=1 serendipity): the kernels of the DG Euler
// fluid, whose state is the same; they return the rate of the source for the time-step.
GKYL_CU_D static const pkpm_source_t ser_pkpm_source_kernels[] = {
  fluid_vars_em_source_1x_ser_p1, fluid_vars_em_source_2x_ser_p1, fluid_vars_em_source_3x_ser_p1
};
GKYL_CU_D static pkpm_source_t
choose_pkpm_source_kern(enum gkyl_basis_type b_type, int cdim, int poly_order)
{
  if (poly_order == 1 &&
      (b_type == GKYL_BASIS_MODAL_SERENDIPITY || b_type == GKYL_BASIS_MODAL_TENSOR)) {
    return ser_pkpm_source_kernels[cdim - 1];
  }
  return 0;
}

// Every component of one phase cell times (or over) the velocity-space Jacobian of its velocity
// cell.
GKYL_CU_DH static inline void
pkpm_vars_scale_jacobvel_cell(
  int num_comp, double jacob_vel, bool divide, const double *fin, double *fout
)
{
  double fac = divide ? 1.0 / jacob_vel : jacob_vel;
  for (int k = 0; k < num_comp; ++k) {
    fout[k] = fac * fin[k];
  }
}

// The six constraints [M0(F), M1(F), (M2(F) + 2 M0(G))/3, int M0_perp dw (x, y, z)] of one cell
// from its moments, the constraint moments [M0, M2, M0_G, M1, int M0_perp dw (x, y, z)] first.
GKYL_CU_DH static inline void
pkpm_vars_constraints_cell(int num_basis, const double *norm_moms, double *GKYL_RESTRICT constraints)
{
  for (int k = 0; k < num_basis; ++k) {
    constraints[k] = norm_moms[k];
    constraints[num_basis + k] = norm_moms[3 * num_basis + k];
    constraints[2 * num_basis + k] =
      (norm_moms[num_basis + k] + 2.0 * norm_moms[2 * num_basis + k]) / 3.0;
    for (int a = 0; a < 3; ++a) {
      constraints[(3 + a) * num_basis + k] = norm_moms[(4 + a) * num_basis + k];
    }
  }
}
