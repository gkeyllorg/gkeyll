#pragma once

// Private header, not for direct use in user code

#include <math.h>

#include <gkyl_dg_conf_nodal_priv.h>
#include <gkyl_dg_lbo_pkpm_nodal.h>
#include <gkyl_lbo_pkpm_nodal_kernels.h>
#include <gkyl_pkpm_layout.h>
#include <gkyl_pkpm_vel_map_priv.h>

// Types for the kernels in the velocity alone at one configuration-space node
typedef void (*lbo_pkpm_nodal_vol_t)(
  const double *w, const double *dxv, const double *vmap, double nu, double nu_u, double nu_vtsq,
  int stride, const double *f, double *GKYL_RESTRICT out
);

typedef void (*lbo_pkpm_nodal_surf_t)(
  const double *w, const double *dxv, const double *vmap_l, const double *vmap_c,
  const double *vmap_r, const double *jacob_vel_l, const double *jacob_vel_c,
  const double *jacob_vel_r, double nu, double nu_u, double nu_vtsq, int stride, const double *fl,
  const double *fc, const double *fr, double *GKYL_RESTRICT out
);

typedef void (*lbo_pkpm_nodal_boundary_surf_t)(
  const double *w, const double *dxv, const double *vmap_edge, const double *vmap_skin,
  const double *jacob_vel_edge, const double *jacob_vel_skin, double nu, double nu_u,
  double nu_vtsq, int stride, int edge, const double *fedge, const double *fskin,
  double *GKYL_RESTRICT out
);

// for use in kernel tables, indexed by vdim
typedef struct {
  lbo_pkpm_nodal_vol_t kernels[3];
} gkyl_dg_lbo_pkpm_nodal_vol_kern_list;

typedef struct {
  lbo_pkpm_nodal_surf_t kernels[3];
} gkyl_dg_lbo_pkpm_nodal_surf_kern_list;

typedef struct {
  lbo_pkpm_nodal_boundary_surf_t kernels[3];
} gkyl_dg_lbo_pkpm_nodal_boundary_surf_kern_list;

// Volume kernel list (p=2 in the velocity): 1v, 2v, 3v
GKYL_CU_D static const gkyl_dg_lbo_pkpm_nodal_vol_kern_list lbo_pkpm_nodal_vol_kernels = {
  lbo_pkpm_nodal_vol_1v_p2, NULL, NULL
};

// Surface kernel list, vpar direction
GKYL_CU_D static const gkyl_dg_lbo_pkpm_nodal_surf_kern_list lbo_pkpm_nodal_surf_vpar_kernels = {
  lbo_pkpm_nodal_surfvpar_1v_p2, NULL, NULL
};

// Boundary surface kernel (zero-flux BCs) list, vpar direction
GKYL_CU_D static const gkyl_dg_lbo_pkpm_nodal_boundary_surf_kern_list
  lbo_pkpm_nodal_boundary_surf_vpar_kernels = {lbo_pkpm_nodal_boundary_surfvpar_1v_p2, NULL, NULL};

struct dg_lbo_pkpm_nodal {
  struct gkyl_dg_eqn eqn; // Base object
  int cdim; // Config-space dimensions
  int vdim; // Velocity-space dimensions
  int num_nodes; // nodes per configuration-space cell
  int num_vel_basis; // velocity modes at each node
  int stride; // offset between the blocks of a cell (number of phase-space basis functions)
  double vMaxSq; // square of the largest velocity of the (physical) grid
  struct pkpm_vel_map vel_map; // Velocity map of the normalized velocity.
  lbo_pkpm_nodal_vol_t vol; // Volume term at a node
  lbo_pkpm_nodal_surf_t surf; // Surface term at a node
  lbo_pkpm_nodal_boundary_surf_t boundary_surf; // Boundary surface term at a node
  // Conversions of a block of a cell between its expansion and the nodal form the terms act on
  // (for the updater, gkyl_dg_updater_lbo_pkpm_nodal).
  dg_conf_nodal_kern_t phase_to_nodal; // expansion to the nodal form
  dg_conf_nodal_kern_t phase_to_modal; // accumulate the nodal form onto an expansion
  struct gkyl_range conf_range; // Configuration space range.
  // Arrays the terms read (acquired).
  const struct gkyl_array *nu;
  const struct gkyl_array *prim_moms;
};

void gkyl_lbo_pkpm_nodal_free(const struct gkyl_ref_count *ref);

/**
 * Sizes and constants of the equation object (shared by the host and device constructors); the
 * terms, the kernels, the velocity map and the arrays are not set.
 *
 * @param lbo Equation object to fill.
 * @param inp Input parameters.
 */
void dg_lbo_pkpm_nodal_setup(
  struct dg_lbo_pkpm_nodal *lbo, const struct gkyl_dg_lbo_pkpm_nodal_inp *inp
);

// Set the kernels of the equation object (the device copy sets its own in a device kernel).
GKYL_CU_D static void
dg_lbo_pkpm_nodal_choose_kernels(struct dg_lbo_pkpm_nodal *lbo)
{
  lbo->vol = lbo_pkpm_nodal_vol_kernels.kernels[lbo->vdim - 1];
  lbo->surf = lbo_pkpm_nodal_surf_vpar_kernels.kernels[lbo->vdim - 1];
  lbo->boundary_surf = lbo_pkpm_nodal_boundary_surf_vpar_kernels.kernels[lbo->vdim - 1];
  lbo->phase_to_nodal = dg_conf_nodal_phase_to_nodal_kernels[lbo->cdim - 1].kernels[lbo->vdim - 1];
  lbo->phase_to_modal = dg_conf_nodal_phase_to_modal_kernels[lbo->cdim - 1].kernels[lbo->vdim - 1];
}

// The operator acts at a node only if its thermal speed squared is positive and inside the grid.
GKYL_CU_DH static inline bool
lbo_pkpm_nodal_check_vtsq(const struct dg_lbo_pkpm_nodal *lbo, double nu, double nu_vtsq)
{
  return nu_vtsq > 0.0 && nu_vtsq < nu * lbo->vMaxSq;
}

// The terms at one node q of a configuration cell, on the velocity modes of the blocks at the node
// (f, consecutive blocks stride apart), incremented onto out. nu_p and prim_moms_p are the
// collision frequency and the primitive moments [u, vtsq] of the cell at its nodes, w and dxv the
// velocity center and width of the cell, v its velocity index. The volume term returns the rate
// of the node (zero where the operator does not act).
GKYL_CU_DH static inline double
lbo_pkpm_nodal_vol_node(
  const struct dg_lbo_pkpm_nodal *lbo, int q, const double *nu_p, const double *prim_moms_p,
  const double *w, const double *dxv, int v, int stride, const double *f, double *GKYL_RESTRICT out
)
{
  int num_nodes = lbo->num_nodes;
  double nu = nu_p[q], nu_u = nu * prim_moms_p[q], nu_vtsq = nu * prim_moms_p[num_nodes + q];
  if (!lbo_pkpm_nodal_check_vtsq(lbo, nu, nu_vtsq)) {
    return 0.0;
  }
  const double *vmap = pkpm_vel_map_vmap(&lbo->vel_map, v);
  lbo->vol(w, dxv, vmap, nu, nu_u, nu_vtsq, stride, f, out);
  // the rate, with the physical center and width of the cell
  double w_abs, rdv;
  pkpm_vel_map_cell_extent(vmap, &w_abs, &rdv);
  double w_cell = 0.7071067811865475 * vmap[0];
  return 2.5 * rdv * fabs(nu_u - nu * w_cell) + 3.0 * nu + 9.0 * rdv * rdv * nu_vtsq;
}

// The surface term at node q (see lbo_pkpm_nodal_vol_node), with the left and right velocity
// neighbors vl, vr of the cell vc.
GKYL_CU_DH static inline void
lbo_pkpm_nodal_surf_node(
  const struct dg_lbo_pkpm_nodal *lbo, int q, const double *nu_p, const double *prim_moms_p,
  const double *w, const double *dxv, int vl, int vc, int vr, int stride, const double *fl,
  const double *fc, const double *fr, double *GKYL_RESTRICT out
)
{
  int num_nodes = lbo->num_nodes;
  double nu = nu_p[q], nu_u = nu * prim_moms_p[q], nu_vtsq = nu * prim_moms_p[num_nodes + q];
  if (lbo_pkpm_nodal_check_vtsq(lbo, nu, nu_vtsq)) {
    const struct pkpm_vel_map *vm = &lbo->vel_map;
    lbo->surf(
      w, dxv, pkpm_vel_map_vmap(vm, vl), pkpm_vel_map_vmap(vm, vc), pkpm_vel_map_vmap(vm, vr),
      pkpm_vel_map_jacob(vm, vl), pkpm_vel_map_jacob(vm, vc), pkpm_vel_map_jacob(vm, vr), nu, nu_u,
      nu_vtsq, stride, fl, fc, fr, out
    );
  }
}

// The zero-flux boundary term at node q (see lbo_pkpm_nodal_vol_node) of the cell v_skin at the
// edge (-1 lower, 1 upper) of the velocity range, with its interior neighbor v_edge.
GKYL_CU_DH static inline void
lbo_pkpm_nodal_boundary_surf_node(
  const struct dg_lbo_pkpm_nodal *lbo, int q, const double *nu_p, const double *prim_moms_p,
  const double *w, const double *dxv, int v_edge, int v_skin, int edge, int stride,
  const double *fedge, const double *fskin, double *GKYL_RESTRICT out
)
{
  int num_nodes = lbo->num_nodes;
  double nu = nu_p[q], nu_u = nu * prim_moms_p[q], nu_vtsq = nu * prim_moms_p[num_nodes + q];
  if (lbo_pkpm_nodal_check_vtsq(lbo, nu, nu_vtsq)) {
    const struct pkpm_vel_map *vm = &lbo->vel_map;
    lbo->boundary_surf(
      w, dxv, pkpm_vel_map_vmap(vm, v_edge), pkpm_vel_map_vmap(vm, v_skin),
      pkpm_vel_map_jacob(vm, v_edge), pkpm_vel_map_jacob(vm, v_skin), nu, nu_u, nu_vtsq, stride,
      edge, fedge, fskin, out
    );
  }
}

// The terms of a cell apply those of its nodes (in the nodal form: the velocity modes of node q
// of a block at q*num_vel_basis). The rate of the cell is the largest rate of its nodes.
GKYL_CU_D static double
vol(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_lbo_pkpm_nodal *lbo = container_of(eqn, struct dg_lbo_pkpm_nodal, eqn);
  long cidx = gkyl_range_idx(&lbo->conf_range, idx);
  const double *nu_p = (const double *)gkyl_array_cfetch(lbo->nu, cidx);
  const double *prim_moms_p = (const double *)gkyl_array_cfetch(lbo->prim_moms, cidx);
  int cdim = lbo->cdim, num_vel_basis = lbo->num_vel_basis;
  double rate_max = 0.0;
  for (int q = 0; q < lbo->num_nodes; ++q) {
    double rate = lbo_pkpm_nodal_vol_node(
      lbo, q, nu_p, prim_moms_p, &xc[cdim], &dx[cdim], idx[cdim], lbo->stride,
      &qIn[q * num_vel_basis], &qRhsOut[q * num_vel_basis]
    );
    rate_max = fmax(rate_max, rate);
  }
  return rate_max;
}

GKYL_CU_D static double
surf(
  const struct gkyl_dg_eqn *eqn, int dir, const double *xcL, const double *xcC, const double *xcR,
  const double *dxL, const double *dxC, const double *dxR, const int *idxL, const int *idxC,
  const int *idxR, const double *qInL, const double *qInC, const double *qInR,
  double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_lbo_pkpm_nodal *lbo = container_of(eqn, struct dg_lbo_pkpm_nodal, eqn);
  int cdim = lbo->cdim, num_vel_basis = lbo->num_vel_basis;
  if (dir < cdim) {
    return 0.;
  }
  long cidx = gkyl_range_idx(&lbo->conf_range, idxC);
  const double *nu_p = (const double *)gkyl_array_cfetch(lbo->nu, cidx);
  const double *prim_moms_p = (const double *)gkyl_array_cfetch(lbo->prim_moms, cidx);
  for (int q = 0; q < lbo->num_nodes; ++q) {
    int o = q * num_vel_basis;
    lbo_pkpm_nodal_surf_node(
      lbo, q, nu_p, prim_moms_p, &xcC[cdim], &dxC[cdim], idxL[cdim], idxC[cdim], idxR[cdim],
      lbo->stride, &qInL[o], &qInC[o], &qInR[o], &qRhsOut[o]
    );
  }
  return 0.;
}

GKYL_CU_D static double
boundary_surf(
  const struct gkyl_dg_eqn *eqn, int dir, const double *xcEdge, const double *xcSkin,
  const double *dxEdge, const double *dxSkin, const int *idxEdge, const int *idxSkin,
  const int edge, const double *qInEdge, const double *qInSkin, double *GKYL_RESTRICT qRhsOut
)
{
  struct dg_lbo_pkpm_nodal *lbo = container_of(eqn, struct dg_lbo_pkpm_nodal, eqn);
  int cdim = lbo->cdim, num_vel_basis = lbo->num_vel_basis;
  if (dir < cdim) {
    return 0.;
  }
  long cidx = gkyl_range_idx(&lbo->conf_range, idxSkin);
  const double *nu_p = (const double *)gkyl_array_cfetch(lbo->nu, cidx);
  const double *prim_moms_p = (const double *)gkyl_array_cfetch(lbo->prim_moms, cidx);
  for (int q = 0; q < lbo->num_nodes; ++q) {
    int o = q * num_vel_basis;
    lbo_pkpm_nodal_boundary_surf_node(
      lbo, q, nu_p, prim_moms_p, &xcSkin[cdim], &dxSkin[cdim], idxEdge[cdim], idxSkin[cdim], edge,
      lbo->stride, &qInEdge[o], &qInSkin[o], &qRhsOut[o]
    );
  }
  return 0.;
}
