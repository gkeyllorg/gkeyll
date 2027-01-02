// Private header: not for direct use
#pragma once

#include <math.h>

#include <gkyl_array.h>
#include <gkyl_dg_conf_nodal_priv.h>
#include <gkyl_fluid_coll_static.h>
#include <gkyl_fluid_em_coupling_kernels.h>
#include <gkyl_range.h>
#include <gkyl_util.h>

// Largest number of interior Gauss-Legendre nodes of a cell (3x, p = 1).
#define FLUID_COLL_STATIC_MAX_NODES 8

struct gkyl_fluid_coll_static {
  int num_nodes; // Number of nodes (and of basis functions) of a cell.
  double mass; // Mass of the species.
  int num_partners; // Number of static species it collides with.
  double partner_mass[GKYL_MAX_SPECIES]; // Their masses.
  const struct gkyl_array *prim; // Node values [n, u (3), vtsq] of the species.
  const struct gkyl_array *partner_prim[GKYL_MAX_SPECIES]; // Those of each static species.
  const struct gkyl_array *coef[GKYL_MAX_SPECIES]; // Exchange coefficient with each, at the nodes.
  dg_conf_nodal_kern_t conf_to_modal; // Node values to expansion.

  uint32_t flags;
  struct gkyl_fluid_coll_static *on_dev; // pointer to itself or device data
};

/**
 * Fill the host data of an updater from its input, and acquire the arrays (shared by the host
 * and the device constructors).
 *
 * @param up Updater.
 * @param inp Input parameters.
 */
void fluid_coll_static_setup(
  struct gkyl_fluid_coll_static *up, const struct gkyl_fluid_coll_static_inp *inp
);

/**
 * Create the updater on the device.
 *
 * @param inp Input parameters.
 * @return New updater pointer.
 */
struct gkyl_fluid_coll_static *gkyl_fluid_coll_static_cu_dev_inew(
  const struct gkyl_fluid_coll_static_inp *inp
);

/**
 * The coefficients on the device (see gkyl_fluid_coll_static_coefs).
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param fric Output: the coefficients.
 */
void gkyl_fluid_coll_static_coefs_cu(
  const struct gkyl_fluid_coll_static *up, const struct gkyl_range *conf_range,
  struct gkyl_array *fric
);

/**
 * The explicit source on the device (see gkyl_fluid_coll_static_rhs).
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param jacob Jacobian of the grid at the nodes that the right-hand side carries (NULL: none).
 * @param fric The coefficients.
 * @param state Output: node values [u (3), 0, e] of the species.
 * @param cflrate Rate of the step bound of the species, incremented.
 * @param rhs Right-hand side of the fluid state, incremented.
 */
void gkyl_fluid_coll_static_rhs_cu(
  const struct gkyl_fluid_coll_static *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *jacob, const struct gkyl_array *fric, struct gkyl_array *state,
  struct gkyl_array *cflrate, struct gkyl_array *rhs
);

/**
 * The gains from the static species on the device (see gkyl_fluid_coll_static_transfer).
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param dt Time the averages are taken over.
 * @param jacob Jacobian of the grid at the nodes.
 * @param avg The time averages.
 * @param transfer Output: four components for each static species.
 */
void gkyl_fluid_coll_static_transfer_cu(
  const struct gkyl_fluid_coll_static *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *jacob, const struct gkyl_array *avg, struct gkyl_array *transfer
);

// The coefficients of the cell at the linear index loc (see gkyl_fluid_coll_static_coefs). The
// updater must be the copy that lives where this runs (the device copy in a kernel).
GKYL_CU_DH static inline void
fluid_coll_static_coefs_cell(const struct gkyl_fluid_coll_static *up, double *fric, long loc)
{
  int num_nodes = up->num_nodes;
  const double *prim_d = (const double *)gkyl_array_cfetch(up->prim, loc);
  const double *partner_d[GKYL_MAX_SPECIES], *coef_d[GKYL_MAX_SPECIES];
  for (int i = 0; i < up->num_partners; ++i) {
    partner_d[i] = (const double *)gkyl_array_cfetch(up->partner_prim[i], loc);
    coef_d[i] = (const double *)gkyl_array_cfetch(up->coef[i], loc);
  }
  for (int q = 0; q < num_nodes; ++q) {
    double dens = prim_d[q];
    double coef_sum = 0.0, heat_sum = 0.0, temp_src = 0.0, wgt_sum = 0.0;
    double mom_src[3] = {0.0, 0.0, 0.0}, centre[3] = {0.0, 0.0, 0.0};
    for (int i = 0; i < up->num_partners; ++i) {
      double coef = coef_d[i][q];
      double rmass_sum = 1.0 / (up->mass + up->partner_mass[i]);
      double wgt = coef * up->partner_mass[i] * rmass_sum;
      double heat = 3.0 * coef * rmass_sum;
      coef_sum += coef;
      heat_sum += heat;
      temp_src += heat * up->partner_mass[i] * partner_d[i][4 * num_nodes + q];
      wgt_sum += wgt;
      for (int k = 0; k < 3; ++k) {
        double flow = partner_d[i][(1 + k) * num_nodes + q];
        mom_src[k] += coef * flow;
        centre[k] += wgt * flow;
      }
    }
    // the centre of the static flows (none where the coefficients vanish)
    double rwgt_sum = wgt_sum > 0.0 ? 1.0 / wgt_sum : 0.0;
    for (int k = 0; k < 3; ++k) {
      centre[k] *= rwgt_sum;
    }
    double spread = 0.0;
    for (int i = 0; i < up->num_partners; ++i) {
      double wgt = coef_d[i][q] * up->partner_mass[i] / (up->mass + up->partner_mass[i]);
      for (int k = 0; k < 3; ++k) {
        double du = partner_d[i][(1 + k) * num_nodes + q] - centre[k];
        spread += wgt * du * du;
      }
    }
    double *fr = &fric[FLUID_EM_COUPLING_NUM_FRIC * q];
    fr[0] = coef_sum / (up->mass * dens);
    fr[4] = 2.0 * heat_sum / (3.0 * dens);
    fr[5] = temp_src;
    fr[6] = wgt_sum;
    fr[10] = spread;
    for (int k = 0; k < 3; ++k) {
      fr[1 + k] = mom_src[k];
      fr[7 + k] = centre[k];
    }
  }
}

// The explicit source of the cell at the linear index loc (see gkyl_fluid_coll_static_rhs), with
// the Jacobian jacob at its nodes.
GKYL_CU_DH static inline void
fluid_coll_static_rhs_cell(
  const struct gkyl_fluid_coll_static *up, const double *jacob, const double *fric, double *state,
  double *cflrate, double *rhs, long loc
)
{
  int num_nodes = up->num_nodes;
  const double *prim_d = (const double *)gkyl_array_cfetch(up->prim, loc);
  double src[4][FLUID_COLL_STATIC_MAX_NODES];
  double rate = 0.0;
  for (int q = 0; q < num_nodes; ++q) {
    const double *fr = &fric[FLUID_EM_COUPLING_NUM_FRIC * q];
    double *st = &state[FLUID_EM_COUPLING_NUM_FRIC_AVG * q];
    double dens = prim_d[q];
    double rho = up->mass * dens;
    double energy = 1.5 * rho * prim_d[4 * num_nodes + q];
    double work = 0.0, rel_sq = 0.0;
    for (int k = 0; k < 3; ++k) {
      double flow = prim_d[(1 + k) * num_nodes + q];
      double rel = flow - fr[7 + k];
      src[k][q] = fr[1 + k] - fr[0] * rho * flow;
      work += flow * src[k][q];
      rel_sq += rel * rel;
      st[k] = flow;
    }
    src[3][q] = work + fr[5] - fr[4] * energy + fr[6] * rel_sq + fr[10];
    st[3] = 0.0;
    st[4] = energy;
    rate = fmax(rate, fmax(fr[0], fr[4]));
  }
  for (int c = 0; c < 4; ++c) {
    double src_modal[FLUID_COLL_STATIC_MAX_NODES];
    for (int q = 0; q < num_nodes; ++q) {
      src[c][q] *= jacob[q];
    }
    up->conf_to_modal(src[c], src_modal);
    for (int i = 0; i < num_nodes; ++i) {
      rhs[(1 + c) * num_nodes + i] += src_modal[i];
    }
  }
  cflrate[0] += rate;
}

// The gains of the cell at the linear index loc (see gkyl_fluid_coll_static_transfer), with the
// Jacobian jacob at its nodes.
GKYL_CU_DH static inline void
fluid_coll_static_transfer_cell(
  const struct gkyl_fluid_coll_static *up, double dt, const double *jacob, const double *avg,
  double *transfer, long loc
)
{
  int num_nodes = up->num_nodes;
  const double *prim_d = (const double *)gkyl_array_cfetch(up->prim, loc);
  for (int i = 0; i < up->num_partners; ++i) {
    const double *partner_d = (const double *)gkyl_array_cfetch(up->partner_prim[i], loc);
    const double *coef_d = (const double *)gkyl_array_cfetch(up->coef[i], loc);
    double rmass_sum = 1.0 / (up->mass + up->partner_mass[i]);
    double *gain = &transfer[4 * i];
    for (int c = 0; c < 4; ++c) {
      gain[c] = 0.0;
    }
    for (int q = 0; q < num_nodes; ++q) {
      const double *av = &avg[FLUID_EM_COUPLING_NUM_FRIC_AVG * q];
      double node_wgt = jacob[q] / num_nodes;
      double rate = dt * coef_d[q];
      double work = 0.0, du_sq = 0.0;
      for (int k = 0; k < 3; ++k) {
        double du = partner_d[(1 + k) * num_nodes + q] - av[k];
        work += du * av[k];
        du_sq += du * du;
        gain[k] += node_wgt * rate * du;
      }
      double temp_avg = 2.0 * av[4] / (3.0 * prim_d[q]);
      double dtemp = up->partner_mass[i] * partner_d[4 * num_nodes + q] - temp_avg;
      gain[3] += node_wgt * rate *
                 (work - av[3] + (3.0 * dtemp + up->partner_mass[i] * (du_sq + av[3])) * rmass_sum);
    }
  }
}
