// Private header: not for direct use
#pragma once

#include <math.h>

#include <gkyl_array.h>
#include <gkyl_dg_conf_nodal_priv.h>
#include <gkyl_pkpm_coll_cross.h>
#include <gkyl_pkpm_layout.h>
#include <gkyl_range.h>
#include <gkyl_util.h>

// components of the fluid state the exchange changes, [M (3), E]
#define PKPM_COLL_CROSS_NUM_INCR (PKPM_FLUID_NUM_COMP - PKPM_FLUID_MOM)

// blocks of the moments [M0, M1 (3), M2] and of the primitive moments [u (3), vtsq] of a kinetic
// species with three velocity dimensions
#define PKPM_COLL_CROSS_NUM_KIN_MOMS 5
#define PKPM_COLL_CROSS_NUM_KIN_PRIM 4

struct gkyl_pkpm_coll_cross {
  int num_nodes; // number of nodes (and of p=1 basis functions) per cell
  double heat_fac; // kinetic rate nu_sr (1 + heat_fac (vtsq_sr - vtsq_s) / vtsq_s)
  dg_conf_nodal_kern_t conf_to_nodal; // expansion to node values
  dg_conf_nodal_kern_t conf_to_modal; // node values to expansion

  int num_species; // number of species of the exchange step (0 without it)
  // The species of the exchange step. The arrays are acquired at creation; the device copy of
  // the updater holds their device pointers.
  struct gkyl_pkpm_coll_cross_species species[GKYL_MAX_SPECIES];

  uint32_t flags;
  struct gkyl_pkpm_coll_cross *on_dev; // pointer to itself or device data
};

// A = L U in place, without pivoting (for the diagonally dominant matrices of the exchange).
GKYL_CU_DH static inline void
pkpm_coll_cross_factor(int num, double mat[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES])
{
  for (int k = 0; k < num; ++k) {
    for (int i = k + 1; i < num; ++i) {
      mat[i][k] /= mat[k][k];
      for (int j = k + 1; j < num; ++j) {
        mat[i][j] -= mat[i][k] * mat[k][j];
      }
    }
  }
}

// Solve L U x = rhs in place with the factors of pkpm_coll_cross_factor.
GKYL_CU_DH static inline void
pkpm_coll_cross_solve(
  int num, const double mat[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES], double rhs[GKYL_MAX_SPECIES]
)
{
  for (int i = 1; i < num; ++i) {
    for (int j = 0; j < i; ++j) {
      rhs[i] -= mat[i][j] * rhs[j];
    }
  }
  for (int i = num - 1; i >= 0; --i) {
    for (int j = i + 1; j < num; ++j) {
      rhs[i] -= mat[i][j] * rhs[j];
    }
    rhs[i] /= mat[i][i];
  }
}

// Node values [n, u (3), vtsq] of one cell from its fluid state (times the Jacobian jacob).
GKYL_CU_DH static inline void
pkpm_coll_cross_prim_cell(
  const struct gkyl_pkpm_coll_cross *up, double mass, double jacob, const double *fluid,
  double *GKYL_RESTRICT prim
)
{
  int num_nodes = up->num_nodes;
  double fluid_n[PKPM_FLUID_NUM_COMP][PKPM_MAX_CONF_BASIS];
  for (int c = 0; c < PKPM_FLUID_NUM_COMP; ++c) {
    up->conf_to_nodal(&fluid[c * num_nodes], fluid_n[c]);
  }
  for (int q = 0; q < num_nodes; ++q) {
    double rho = fluid_n[PKPM_FLUID_RHO][q], mom_sq = 0.0;
    prim[q] = rho / (jacob * mass);
    for (int k = 0; k < 3; ++k) {
      prim[(PKPM_PRIM_U + k) * num_nodes + q] = fluid_n[PKPM_FLUID_MOM + k][q] / rho;
      mom_sq += fluid_n[PKPM_FLUID_MOM + k][q] * fluid_n[PKPM_FLUID_MOM + k][q];
    }
    // thermal energy (3/2) rho vtsq = E - |M|^2 / (2 rho)
    prim[PKPM_PRIM_VTSQ * num_nodes + q] =
      (2.0 * fluid_n[PKPM_FLUID_ENERGY][q] - mom_sq / rho) / (3.0 * rho);
  }
}

// Expansions of [M0, M1 (3), M2] and of [u (3), vtsq] of one cell from its node values.
GKYL_CU_DH static inline void
pkpm_coll_cross_kinetic_moms_cell(
  const struct gkyl_pkpm_coll_cross *up, double jacob, const double *prim,
  double *GKYL_RESTRICT moms, double *GKYL_RESTRICT prim_moms
)
{
  int num_nodes = up->num_nodes;
  // node values of [M0, M1 (3), M2]
  double moms_n[PKPM_COLL_CROSS_NUM_KIN_MOMS][PKPM_MAX_CONF_BASIS];
  for (int q = 0; q < num_nodes; ++q) {
    double den = jacob * prim[q], u_sq = 0.0;
    moms_n[0][q] = den;
    for (int k = 0; k < 3; ++k) {
      double u = prim[(PKPM_PRIM_U + k) * num_nodes + q];
      moms_n[1 + k][q] = den * u;
      u_sq += u * u;
    }
    moms_n[4][q] = 0.5 * den * (u_sq + 3.0 * prim[PKPM_PRIM_VTSQ * num_nodes + q]);
  }
  for (int c = 0; c < PKPM_COLL_CROSS_NUM_KIN_MOMS; ++c) {
    up->conf_to_modal(moms_n[c], &moms[c * num_nodes]);
  }
  // [u (3), vtsq] follow the density in the node values
  for (int c = 0; c < PKPM_COLL_CROSS_NUM_KIN_PRIM; ++c) {
    up->conf_to_modal(&prim[(PKPM_PRIM_U + c) * num_nodes], &prim_moms[c * num_nodes]);
  }
}

// Node values [n, u (3), vtsq] of one cell from the expansions of M0 and of [u (3), vtsq].
GKYL_CU_DH static inline void
pkpm_coll_cross_kinetic_prim_cell(
  const struct gkyl_pkpm_coll_cross *up, double jacob, const double *moms, const double *prim_moms,
  double *GKYL_RESTRICT prim
)
{
  int num_nodes = up->num_nodes;
  up->conf_to_nodal(moms, prim);
  for (int q = 0; q < num_nodes; ++q) {
    prim[q] /= jacob;
  }
  for (int c = 0; c < PKPM_COLL_CROSS_NUM_KIN_PRIM; ++c) {
    up->conf_to_nodal(&prim_moms[c * num_nodes], &prim[(PKPM_PRIM_U + c) * num_nodes]);
  }
}

// Exchange coefficient K = 2 A_s A_r / (A_s + A_r) at the nodes of one cell.
GKYL_CU_DH static inline void
pkpm_coll_cross_coef_cell(
  int num_nodes, double mass_self, double mass_other, const double *nu_self, const double *nu_other,
  const double *prim_self, const double *prim_other, double *GKYL_RESTRICT coef
)
{
  for (int q = 0; q < num_nodes; ++q) {
    // A_s = rho_s nu_sr, A_r = rho_r nu_rs
    double a_self = mass_self * prim_self[q] * nu_self[q];
    double a_other = mass_other * prim_other[q] * nu_other[q];
    double a_sum = a_self + a_other;
    coef[q] = a_sum > 0.0 ? 2.0 * a_self * a_other / a_sum : 0.0;
  }
}

// The rate one partner adds to the kinetic operator, accumulated at the nodes of one cell.
GKYL_CU_DH static inline void
pkpm_coll_cross_kinetic_rate_cell(
  int num_nodes, double heat_fac, double mass_self, double mass_other, const double *nu_self,
  const double *nu_other, const double *prim_self, const double *prim_other,
  double *GKYL_RESTRICT nu_kin
)
{
  double mass_sum = mass_self + mass_other;
  for (int q = 0; q < num_nodes; ++q) {
    // f_s = 2 A_r / (A_s + A_r)
    double a_self = mass_self * prim_self[q] * nu_self[q];
    double a_other = mass_other * prim_other[q] * nu_other[q];
    double a_sum = a_self + a_other;
    double fac_self = a_sum > 0.0 ? 2.0 * a_other / a_sum : 0.0;

    double du_sq = 0.0;
    for (int k = 0; k < 3; ++k) {
      double du = prim_other[(PKPM_PRIM_U + k) * num_nodes + q] -
                  prim_self[(PKPM_PRIM_U + k) * num_nodes + q];
      du_sq += du * du;
    }
    double vtsq_self = prim_self[PKPM_PRIM_VTSQ * num_nodes + q];
    double vtsq_other = prim_other[PKPM_PRIM_VTSQ * num_nodes + q];
    // vtsq_sr - vtsq_s = f_s [(T_r - T_s) + m_r |du|^2 / 3] / (m_s + m_r)
    double dvtsq =
      (mass_other * vtsq_other - mass_self * vtsq_self + mass_other * du_sq / 3.0) / mass_sum;
    nu_kin[q] += nu_self[q] * (1.0 + heat_fac * fac_self * dvtsq / vtsq_self);
  }
}

// Backward-Euler step of the exchange of the species of the updater in the cell at the linear
// index loc, on the fluid states fluid of that cell (one per species). The updater must be the
// copy that lives where this runs (the device copy in a kernel).
GKYL_CU_DH static inline void
pkpm_coll_cross_advance_cell(
  const struct gkyl_pkpm_coll_cross *up, double dt, double jacob, double *const fluid[], long loc
)
{
  int num_nodes = up->num_nodes;
  int num_species = up->num_species;
  const struct gkyl_pkpm_coll_cross_species *species = up->species;

  // increments of [M (3), E] of every species at the nodes
  double incr[GKYL_MAX_SPECIES][PKPM_COLL_CROSS_NUM_INCR][PKPM_MAX_CONF_BASIS];
  for (int q = 0; q < num_nodes; ++q) {
    double mom_mat[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES];
    double temp_mat[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES];
    double dens[GKYL_MAX_SPECIES], rho[GKYL_MAX_SPECIES], temp[GKYL_MAX_SPECIES];
    double flow[3][GKYL_MAX_SPECIES], flow_new[3][GKYL_MAX_SPECIES];

    // (rho_s + dt sum_r K_sr) u_s' - dt sum_r K_sr u_r' = rho_s u_s, and the same structure
    // for the temperatures with (3/2) n_s and 3 K_sr / (m_s + m_r)
    for (int s = 0; s < num_species; ++s) {
      const double *prim_d = (const double *)gkyl_array_cfetch(species[s].prim, loc);
      dens[s] = prim_d[q];
      rho[s] = species[s].mass * dens[s];
      temp[s] = species[s].mass * prim_d[PKPM_PRIM_VTSQ * num_nodes + q];
      for (int k = 0; k < 3; ++k) {
        flow[k][s] = prim_d[(PKPM_PRIM_U + k) * num_nodes + q];
        flow_new[k][s] = rho[s] * flow[k][s];
      }
      for (int r = 0; r < num_species; ++r) {
        mom_mat[s][r] = 0.0;
        temp_mat[s][r] = 0.0;
      }
      mom_mat[s][s] = rho[s];
      temp_mat[s][s] = 1.5 * dens[s];
      for (int i = 0; i < species[s].num_partners; ++i) {
        int r = species[s].partner[i];
        const double *coef_d = (const double *)gkyl_array_cfetch(species[s].coef[i], loc);
        double mom_rate = dt * coef_d[q];
        double temp_rate = 3.0 * mom_rate / (species[s].mass + species[r].mass);
        mom_mat[s][s] += mom_rate;
        mom_mat[s][r] -= mom_rate;
        temp_mat[s][s] += temp_rate;
        temp_mat[s][r] -= temp_rate;
      }
    }
    pkpm_coll_cross_factor(num_species, mom_mat);
    for (int k = 0; k < 3; ++k) {
      pkpm_coll_cross_solve(num_species, mom_mat, flow_new[k]);
    }

    // thermal energy: the kinetic energy the step of each species gives up, rho |du|^2 / 2,
    // and the frictional heating of each pair at the flows after the step
    double temp_new[GKYL_MAX_SPECIES], kin_incr[GKYL_MAX_SPECIES];
    for (int s = 0; s < num_species; ++s) {
      double step_sq = 0.0;
      kin_incr[s] = 0.0;
      for (int k = 0; k < 3; ++k) {
        double step = flow_new[k][s] - flow[k][s];
        step_sq += step * step;
        kin_incr[s] += rho[s] * step * (flow[k][s] + 0.5 * step);
        incr[s][k][q] = jacob * rho[s] * step;
      }
      double heat = 0.5 * rho[s] * step_sq;
      for (int i = 0; i < species[s].num_partners; ++i) {
        int r = species[s].partner[i];
        const double *coef_d = (const double *)gkyl_array_cfetch(species[s].coef[i], loc);
        double du_sq = 0.0;
        for (int k = 0; k < 3; ++k) {
          double du = flow_new[k][r] - flow_new[k][s];
          du_sq += du * du;
        }
        heat += dt * coef_d[q] * species[r].mass * du_sq / (species[s].mass + species[r].mass);
      }
      temp_new[s] = 1.5 * dens[s] * temp[s] + heat;
    }
    pkpm_coll_cross_factor(num_species, temp_mat);
    pkpm_coll_cross_solve(num_species, temp_mat, temp_new);

    for (int s = 0; s < num_species; ++s) {
      double *temp_ratio_d = (double *)gkyl_array_fetch(species[s].temp_ratio, loc);
      incr[s][PKPM_FLUID_ENERGY - PKPM_FLUID_MOM][q] =
        jacob * (kin_incr[s] + 1.5 * dens[s] * (temp_new[s] - temp[s]));
      temp_ratio_d[q] = temp[s] / temp_new[s];
    }
  }

  for (int s = 0; s < num_species; ++s) {
    for (int c = 0; c < PKPM_COLL_CROSS_NUM_INCR; ++c) {
      double incr_modal[PKPM_MAX_CONF_BASIS];
      up->conf_to_modal(incr[s][c], incr_modal);
      for (int i = 0; i < num_nodes; ++i) {
        fluid[s][(PKPM_FLUID_MOM + c) * num_nodes + i] += incr_modal[i];
      }
    }
  }
}

/**
 * Fill the members of the updater that are the same on the host and on the device: the sizes,
 * the heating factor and the species of the exchange step, whose arrays are acquired.
 *
 * @param up Updater to fill.
 * @param inp Input parameters.
 */
void pkpm_coll_cross_setup(
  struct gkyl_pkpm_coll_cross *up, const struct gkyl_pkpm_coll_cross_inp *inp
);

/**
 * Create the updater with its kernels on the device.
 *
 * @param inp Input parameters defined in gkyl_pkpm_coll_cross_inp struct.
 * @return New updater pointer.
 */
struct gkyl_pkpm_coll_cross *gkyl_pkpm_coll_cross_cu_dev_inew(
  const struct gkyl_pkpm_coll_cross_inp *inp
);

/**
 * Device version of gkyl_pkpm_coll_cross_prim: the arrays are on the device.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param mass Species mass.
 * @param jacob Position-map Jacobian (first component, constant in a cell).
 * @param fluid Fluid state [rho, M (3), E] times the Jacobian (p=1 expansions).
 * @param prim Output node values [n, ux, uy, uz, vtsq].
 */
void gkyl_pkpm_coll_cross_prim_cu(
  const struct gkyl_pkpm_coll_cross *up, const struct gkyl_range *conf_range, double mass,
  const struct gkyl_array *jacob, const struct gkyl_array *fluid, struct gkyl_array *prim
);

/**
 * Device version of gkyl_pkpm_coll_cross_kinetic_moms: the arrays are on the device.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param jacob Position-map Jacobian (first component, constant in a cell).
 * @param prim Node values [n, ux, uy, uz, vtsq] of the species.
 * @param moms Output expansions of [M0, M1 (3), M2] (5 blocks).
 * @param prim_moms Output expansions of [u (3), vtsq] (4 blocks).
 */
void gkyl_pkpm_coll_cross_kinetic_moms_cu(
  const struct gkyl_pkpm_coll_cross *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *jacob, const struct gkyl_array *prim, struct gkyl_array *moms,
  struct gkyl_array *prim_moms
);

/**
 * Device version of gkyl_pkpm_coll_cross_kinetic_prim: the arrays are on the device.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param jacob Position-map Jacobian (first component, constant in a cell).
 * @param moms Expansions of the moments; only M0, the first block, is read.
 * @param prim_moms Expansions of [u (3), vtsq] (4 blocks).
 * @param prim Output node values [n, ux, uy, uz, vtsq].
 */
void gkyl_pkpm_coll_cross_kinetic_prim_cu(
  const struct gkyl_pkpm_coll_cross *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *jacob, const struct gkyl_array *moms, const struct gkyl_array *prim_moms,
  struct gkyl_array *prim
);

/**
 * Device version of gkyl_pkpm_coll_cross_coef: the arrays are on the device.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param mass_self Mass of the species.
 * @param mass_other Mass of the partner.
 * @param nu_self Frequency nu_sr of the species colliding with the partner, at the nodes.
 * @param nu_other Frequency nu_rs of the partner colliding with the species, at the nodes.
 * @param prim_self Node values [n, u (3), vtsq] of the species.
 * @param prim_other Node values [n, u (3), vtsq] of the partner.
 * @param coef Output exchange coefficient at the nodes.
 */
void gkyl_pkpm_coll_cross_coef_cu(
  const struct gkyl_pkpm_coll_cross *up, const struct gkyl_range *conf_range, double mass_self,
  double mass_other, const struct gkyl_array *nu_self, const struct gkyl_array *nu_other,
  const struct gkyl_array *prim_self, const struct gkyl_array *prim_other, struct gkyl_array *coef
);

/**
 * Device version of gkyl_pkpm_coll_cross_kinetic_rate: the arrays are on the device.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param mass_self Mass of the species.
 * @param mass_other Mass of the partner.
 * @param nu_self Frequency nu_sr of the species colliding with the partner, at the nodes.
 * @param nu_other Frequency nu_rs of the partner colliding with the species, at the nodes.
 * @param prim_self Node values [n, u (3), vtsq] of the species.
 * @param prim_other Node values [n, u (3), vtsq] of the partner.
 * @param nu_kin Node values of the rate of the kinetic operator, incremented.
 */
void gkyl_pkpm_coll_cross_kinetic_rate_cu(
  const struct gkyl_pkpm_coll_cross *up, const struct gkyl_range *conf_range, double mass_self,
  double mass_other, const struct gkyl_array *nu_self, const struct gkyl_array *nu_other,
  const struct gkyl_array *prim_self, const struct gkyl_array *prim_other, struct gkyl_array *nu_kin
);

/**
 * Device version of gkyl_pkpm_coll_cross_floor: the array is on the device.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param nu_kin Node values of the rate of the kinetic operator.
 */
void gkyl_pkpm_coll_cross_floor_cu(
  const struct gkyl_pkpm_coll_cross *up, const struct gkyl_range *conf_range,
  struct gkyl_array *nu_kin
);

/**
 * Device version of gkyl_pkpm_coll_cross_advance: the arrays are on the device.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param dt Time step.
 * @param jacob Position-map Jacobian (first component, constant in a cell).
 * @param fluid Fluid state [rho, M (3), E] times the Jacobian of each species of the updater, in
 *   the order of its creation, updated in place.
 */
void gkyl_pkpm_coll_cross_advance_cu(
  const struct gkyl_pkpm_coll_cross *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *jacob, struct gkyl_array *const fluid[]
);
