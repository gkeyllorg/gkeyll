// Private header: not for direct use
#pragma once

#include <math.h>

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_calc_fluid_em_coupling.h>
#include <gkyl_eqn_type.h>
#include <gkyl_fluid_em_coupling_coll_kernels.h>
#include <gkyl_fluid_em_coupling_kernels.h>
#include <gkyl_fluid_em_coupling_sr_coll_kernels.h>
#include <gkyl_fluid_em_coupling_sr_kernels.h>
#include <gkyl_fluid_em_coupling_step_kernels.h>
#include <gkyl_range.h>
#include <gkyl_util.h>
#include <assert.h>

typedef void (*fluid_em_coupling_t)(
  int num_species, const double qbym[GKYL_MAX_SPECIES], const bool has_energy[GKYL_MAX_SPECIES],
  double epsilon0, bool is_field_static, double dt, const double *app_accel[GKYL_MAX_SPECIES],
  const double *ext_em, const double *app_current, const double *curl_current, const double *sigma,
  const double *jacob, const double *jacob_em, double *GKYL_RESTRICT fluid[GKYL_MAX_SPECIES],
  double *GKYL_RESTRICT em
);

typedef void (*fluid_em_coupling_sr_t)(
  int num_species, const double qbym[GKYL_MAX_SPECIES], const bool has_energy[GKYL_MAX_SPECIES],
  const bool is_sr[GKYL_MAX_SPECIES], const struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES],
  double epsilon0, bool is_field_static, double dt, const double *app_accel[GKYL_MAX_SPECIES],
  const double *ext_em, const double *app_current, const double *curl_current, const double *sigma,
  const double *jacob, const double *jacob_em, double *GKYL_RESTRICT fluid[GKYL_MAX_SPECIES],
  double *GKYL_RESTRICT em
);

typedef void (*fluid_em_coupling_fric_t)(
  int num_species, const double qbym[GKYL_MAX_SPECIES], const bool has_energy[GKYL_MAX_SPECIES],
  double epsilon0, bool is_field_static, double dt, const double *app_accel[GKYL_MAX_SPECIES],
  const double *ext_em, const double *app_current, const double *curl_current, const double *sigma,
  const double *jacob, const double *jacob_em, const double *fric[GKYL_MAX_SPECIES],
  double *GKYL_RESTRICT fric_avg[GKYL_MAX_SPECIES], double *GKYL_RESTRICT fluid[GKYL_MAX_SPECIES],
  double *GKYL_RESTRICT em
);

typedef void (*fluid_em_coupling_coll_t)(
  int num_species, const double mass[GKYL_MAX_SPECIES], const double *cv,
  const double qbym[GKYL_MAX_SPECIES], double epsilon0, bool is_field_static, double dt,
  double dt_share, const double *app_accel[GKYL_MAX_SPECIES], const double *ext_em,
  const double *app_current, const double *curl_current, const double *sigma, const double *jacob,
  const double *jacob_em, int num_pairs, const int (*pair)[2], const double *const *coef,
  const double *const *fric, const double *const *force, double *const *avg, double *const *share,
  double *GKYL_RESTRICT fluid[GKYL_MAX_SPECIES], double *GKYL_RESTRICT em
);

typedef int (*fluid_em_coupling_sr_coll_t)(
  int num_species, const double mass[GKYL_MAX_SPECIES], const double qbym[GKYL_MAX_SPECIES],
  const bool has_energy[GKYL_MAX_SPECIES], const bool is_sr[GKYL_MAX_SPECIES],
  const struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES], double epsilon0, bool is_field_static,
  double dt, double dt_share, const double *app_accel[GKYL_MAX_SPECIES], const double *ext_em,
  const double *app_current, const double *curl_current, const double *sigma, const double *jacob,
  const double *jacob_em, int num_pairs, const int (*pair)[2], const double *const *coef,
  const double *const *force, double *const *share, double *GKYL_RESTRICT fluid[GKYL_MAX_SPECIES],
  double *GKYL_RESTRICT em
);

typedef int (*fluid_em_coupling_sr_coll_step_t)(
  int num_species, const double mass[GKYL_MAX_SPECIES], const double qbym[GKYL_MAX_SPECIES],
  const bool has_energy[GKYL_MAX_SPECIES], const bool is_sr[GKYL_MAX_SPECIES],
  const struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES], double epsilon0, bool is_field_static,
  double dt_old, double dt_new, bool is_sync, const double *app_accel[GKYL_MAX_SPECIES],
  const double *ext_em, const double *app_current, const double *curl_current, const double *sigma,
  const double *jacob, const double *jacob_em, int num_pairs, const int (*pair)[2],
  const double *const *coef, const double *const *force, const double *const *share_old,
  double *const *share, double *rep, double *wshare, double *em_mean,
  double *GKYL_RESTRICT fluid[GKYL_MAX_SPECIES], double *GKYL_RESTRICT em
);

typedef void (*fluid_em_coupling_step_t)(
  int num_species, const double *mass, const double *cv, const double qbym[GKYL_MAX_SPECIES],
  const bool has_energy[GKYL_MAX_SPECIES], const bool is_sr[GKYL_MAX_SPECIES],
  const struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES], double epsilon0, bool is_field_static,
  double dt_old, double dt_new, bool is_sync, const double *app_accel[GKYL_MAX_SPECIES],
  const double *ext_em, const double *app_current, const double *curl_current, const double *sigma,
  const double *jacob, const double *jacob_em, int num_pairs, const int (*pair)[2],
  const double *const *coef, const double *const *fric, const double *const *force,
  const double *const *share_old, double *const *avg, double *const *share, double *rep,
  double *wshare, double *GKYL_RESTRICT fluid[GKYL_MAX_SPECIES], double *GKYL_RESTRICT em
);

typedef void (*fluid_em_coupling_blend_t)(
  int num_species, const int ncomp[GKYL_MAX_SPECIES], const bool has_energy[GKYL_MAX_SPECIES],
  const bool is_sr[GKYL_MAX_SPECIES], const struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES],
  const double *jacob, double w, const double *const *fluid_old, double *const *fluid,
  const double *em_old, double *em
);

struct gkyl_dg_calc_fluid_em_coupling {
  struct gkyl_range conf_range; // Configuration space range of the update

  fluid_em_coupling_t fluid_em_coupling; // kernel for the source update of the nodes of a cell
  // The same with special relativistic species; used when num_sr > 0.
  fluid_em_coupling_sr_t fluid_em_coupling_sr;
  // The same with collisions with static species; used when has_fric.
  fluid_em_coupling_fric_t fluid_em_coupling_fric;
  // The same with collisions among the species (and with static ones); used when has_coll.
  fluid_em_coupling_coll_t fluid_em_coupling_coll;
  // The same with collisions among relativistic species, and its source step of the split; used
  // when has_coll and num_sr > 0 (host only).
  fluid_em_coupling_sr_coll_t fluid_em_coupling_sr_coll;
  fluid_em_coupling_sr_coll_step_t fluid_em_coupling_sr_coll_step;
  // The source step of a staggered split, and the time-centred state for output (host only).
  fluid_em_coupling_step_t fluid_em_coupling_step;
  fluid_em_coupling_blend_t fluid_em_coupling_blend;

  bool is_field_static; // true if the EM fields are static: the species currents do not advance E

  int num_species; // number of species being implicitly solved for
  double qbym[GKYL_MAX_SPECIES]; // charge/mass ratio for each species
  bool has_energy[GKYL_MAX_SPECIES]; // whether the state of each species carries an energy
  int num_sr; // number of special relativistic species
  bool is_sr[GKYL_MAX_SPECIES]; // whether each species is special relativistic
  struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES]; // equation of state of each relativistic species
  double epsilon0; // permittivity of free space

  // The arrays of the solve that are the same in every step, acquired at creation; the device
  // copy of the updater holds their device pointers.
  const struct gkyl_array *app_accel[GKYL_MAX_SPECIES]; // applied acceleration of each species
  const struct gkyl_array *ext_em; // external EM fields at the nodes
  const struct gkyl_array *app_current; // applied current at the nodes
  const struct gkyl_array *curl_current; // expansions of the other known currents of the step
  const struct gkyl_array *sigma; // resistive layer at the nodes (NULL: none)
  const struct gkyl_array *jacob; // Jacobian the fluid states carry, at the nodes (NULL: 1)
  const struct gkyl_array *jacob_em; // Jacobian the field and known currents carry (NULL: 1)
  bool has_fric; // whether species collide with static species
  // collisions of each species with static species at the nodes, and the time averages of the
  // step (output)
  const struct gkyl_array *fric[GKYL_MAX_SPECIES];
  struct gkyl_array *fric_avg[GKYL_MAX_SPECIES];

  // Collisions among the species: the pairs and the node values of the exchange coefficient of
  // each. fric may then be NULL for a species without static partners. With relativistic species
  // the pairs are of relativistic species with the coefficient kappa of their Coulomb collisions,
  // and no species has static partners. The force of the transport step on each species
  // (expansions, NULL if none was given) is that of the collisions and of the source step of a
  // split. has_share: the collisions among the species or with static ones share the force of the
  // transport step; share (NULL if not given): output of the solve (advance), the part of that force
  // it took and its work per unit time (expansions [P (3), W]); proj (NULL if not given): output of
  // the source step of a split (step), the projector of the share at the nodes (num_species values
  // per node), which the stages of the transport step after it apply (stage_share).
  bool has_coll;
  bool has_share;
  double mass[GKYL_MAX_SPECIES]; // mass of each species
  // heat capacity per particle c of each species of the collisions, e = c n T (the temperatures of
  // the collisions are those of the equations of state)
  double cv[GKYL_MAX_SPECIES];
  int num_pairs; // number of pairs
  int pair[GKYL_MAX_SPECIES * GKYL_MAX_SPECIES][2]; // the two species of each
  const struct gkyl_array *coef[GKYL_MAX_SPECIES * GKYL_MAX_SPECIES];
  const struct gkyl_array *force[GKYL_MAX_SPECIES];
  struct gkyl_array *share[GKYL_MAX_SPECIES];
  struct gkyl_array *proj[GKYL_MAX_SPECIES];

  uint32_t flags;
  struct gkyl_dg_calc_fluid_em_coupling *on_dev; // pointer to itself or device data
};

// Nodal locally implicit source kernels (p=1 serendipity only; indexed [cdim-1])
GKYL_CU_D static const fluid_em_coupling_t ser_fluid_em_coupling_kernels[] = {
  fluid_em_coupling_1x_ser_p1, fluid_em_coupling_2x_ser_p1, fluid_em_coupling_3x_ser_p1
};

// The same with special relativistic species.
GKYL_CU_D static const fluid_em_coupling_sr_t ser_fluid_em_coupling_sr_kernels[] = {
  fluid_em_coupling_sr_1x_ser_p1, fluid_em_coupling_sr_2x_ser_p1, fluid_em_coupling_sr_3x_ser_p1
};

// The same with collisions with static species.
GKYL_CU_D static const fluid_em_coupling_fric_t ser_fluid_em_coupling_fric_kernels[] = {
  fluid_em_coupling_fric_1x_ser_p1, fluid_em_coupling_fric_2x_ser_p1,
  fluid_em_coupling_fric_3x_ser_p1
};

// The same with collisions among the species.
GKYL_CU_D static const fluid_em_coupling_coll_t ser_fluid_em_coupling_coll_kernels[] = {
  fluid_em_coupling_coll_1x_ser_p1, fluid_em_coupling_coll_2x_ser_p1,
  fluid_em_coupling_coll_3x_ser_p1
};

// The same with collisions among relativistic species, and its source step of the split.
static const fluid_em_coupling_sr_coll_t ser_fluid_em_coupling_sr_coll_kernels[] = {
  fluid_em_coupling_sr_coll_1x_ser_p1, fluid_em_coupling_sr_coll_2x_ser_p1,
  fluid_em_coupling_sr_coll_3x_ser_p1
};
static const fluid_em_coupling_sr_coll_step_t ser_fluid_em_coupling_sr_coll_step_kernels[] = {
  fluid_em_coupling_sr_coll_step_1x_ser_p1, fluid_em_coupling_sr_coll_step_2x_ser_p1,
  fluid_em_coupling_sr_coll_step_3x_ser_p1
};

// The source step of a split and the time-centred state for output.
GKYL_CU_D static const fluid_em_coupling_step_t ser_fluid_em_coupling_step_kernels[] = {
  fluid_em_coupling_step_1x_ser_p1, fluid_em_coupling_step_2x_ser_p1,
  fluid_em_coupling_step_3x_ser_p1
};
GKYL_CU_D static const fluid_em_coupling_blend_t ser_fluid_em_coupling_blend_kernels[] = {
  fluid_em_coupling_blend_1x_ser_p1, fluid_em_coupling_blend_2x_ser_p1,
  fluid_em_coupling_blend_3x_ser_p1
};

GKYL_CU_D static fluid_em_coupling_t
choose_fluid_em_coupling_kern(enum gkyl_basis_type b_type, int cdim, int poly_order)
{
  // The tensor and serendipity p = 1 bases are the same.
  assert(
    poly_order == 1 && (b_type == GKYL_BASIS_MODAL_SERENDIPITY || b_type == GKYL_BASIS_MODAL_TENSOR)
  );
  return ser_fluid_em_coupling_kernels[cdim - 1];
}

GKYL_CU_D static fluid_em_coupling_sr_t
choose_fluid_em_coupling_sr_kern(enum gkyl_basis_type b_type, int cdim, int poly_order)
{
  assert(
    poly_order == 1 && (b_type == GKYL_BASIS_MODAL_SERENDIPITY || b_type == GKYL_BASIS_MODAL_TENSOR)
  );
  return ser_fluid_em_coupling_sr_kernels[cdim - 1];
}

GKYL_CU_D static fluid_em_coupling_fric_t
choose_fluid_em_coupling_fric_kern(enum gkyl_basis_type b_type, int cdim, int poly_order)
{
  assert(
    poly_order == 1 && (b_type == GKYL_BASIS_MODAL_SERENDIPITY || b_type == GKYL_BASIS_MODAL_TENSOR)
  );
  return ser_fluid_em_coupling_fric_kernels[cdim - 1];
}

// The source solve of the nodes of the cell at the linear index loc, on the fluid states fluid
// (one array per species) and the field em. The updater and the arrays must be those that live
// where this runs (the device copy and the device arrays in a kernel). Returns the number of nodes
// whose solve did not take the whole step (collisions among relativistic species; 0 otherwise).
GKYL_CU_DH static inline int
dg_calc_fluid_em_coupling_cell(
  const struct gkyl_dg_calc_fluid_em_coupling *up, double dt, struct gkyl_array *const fluid[],
  struct gkyl_array *em, long loc
)
{
  const double *app_accels[GKYL_MAX_SPECIES];
  double *fluids[GKYL_MAX_SPECIES];
  for (int n = 0; n < up->num_species; ++n) {
    app_accels[n] = (const double *)gkyl_array_cfetch(up->app_accel[n], loc);
    fluids[n] = (double *)gkyl_array_fetch(fluid[n], loc);
  }
  const double *ext_em = (const double *)gkyl_array_cfetch(up->ext_em, loc);
  const double *app_current = (const double *)gkyl_array_cfetch(up->app_current, loc);
  const double *curl_current = (const double *)gkyl_array_cfetch(up->curl_current, loc);
  const double *sigma = up->sigma ? (const double *)gkyl_array_cfetch(up->sigma, loc) : 0;
  const double *jacob = up->jacob ? (const double *)gkyl_array_cfetch(up->jacob, loc) : 0;
  const double *jacob_em = up->jacob_em ? (const double *)gkyl_array_cfetch(up->jacob_em, loc) : 0;
  double *em_d = (double *)gkyl_array_fetch(em, loc);
  if (up->has_coll && up->num_sr > 0) {
    const double *coefs[GKYL_MAX_SPECIES * GKYL_MAX_SPECIES], *forces[GKYL_MAX_SPECIES];
    double *shares[GKYL_MAX_SPECIES];
    for (int p = 0; p < up->num_pairs; ++p) {
      coefs[p] = (const double *)gkyl_array_cfetch(up->coef[p], loc);
    }
    for (int n = 0; n < up->num_species; ++n) {
      forces[n] = (const double *)gkyl_array_cfetch(up->force[n], loc);
      shares[n] = (double *)gkyl_array_fetch(up->share[n], loc);
    }
    return up->fluid_em_coupling_sr_coll(
      up->num_species, up->mass, up->qbym, up->has_energy, up->is_sr, up->sr_eos, up->epsilon0,
      up->is_field_static, dt, dt, app_accels, ext_em, app_current, curl_current, sigma, jacob,
      jacob_em, up->num_pairs, up->pair, coefs, forces, shares, fluids, em_d
    );
  } else if (up->has_coll) {
    const double *coefs[GKYL_MAX_SPECIES * GKYL_MAX_SPECIES];
    const double *frics[GKYL_MAX_SPECIES], *forces[GKYL_MAX_SPECIES];
    double *avgs[GKYL_MAX_SPECIES], *shares[GKYL_MAX_SPECIES];
    for (int p = 0; p < up->num_pairs; ++p) {
      coefs[p] = (const double *)gkyl_array_cfetch(up->coef[p], loc);
    }
    for (int n = 0; n < up->num_species; ++n) {
      frics[n] = up->fric[n] ? (const double *)gkyl_array_cfetch(up->fric[n], loc) : 0;
      avgs[n] = up->fric_avg[n] ? (double *)gkyl_array_fetch(up->fric_avg[n], loc) : 0;
      forces[n] = (const double *)gkyl_array_cfetch(up->force[n], loc);
      shares[n] = (double *)gkyl_array_fetch(up->share[n], loc);
    }
    up->fluid_em_coupling_coll(
      up->num_species, up->mass, up->cv, up->qbym, up->epsilon0, up->is_field_static, dt, dt,
      app_accels, ext_em, app_current, curl_current, sigma, jacob, jacob_em, up->num_pairs,
      up->pair, coefs, frics, forces, avgs, shares, fluids, em_d
    );
  } else if (up->num_sr > 0) {
    up->fluid_em_coupling_sr(
      up->num_species, up->qbym, up->has_energy, up->is_sr, up->sr_eos, up->epsilon0,
      up->is_field_static, dt, app_accels, ext_em, app_current, curl_current, sigma, jacob,
      jacob_em, fluids, em_d
    );
  } else if (up->has_fric) {
    const double *frics[GKYL_MAX_SPECIES];
    double *fric_avgs[GKYL_MAX_SPECIES];
    for (int n = 0; n < up->num_species; ++n) {
      frics[n] = (const double *)gkyl_array_cfetch(up->fric[n], loc);
      fric_avgs[n] = (double *)gkyl_array_fetch(up->fric_avg[n], loc);
    }
    up->fluid_em_coupling_fric(
      up->num_species, up->qbym, up->has_energy, up->epsilon0, up->is_field_static, dt, app_accels,
      ext_em, app_current, curl_current, sigma, jacob, jacob_em, frics, fric_avgs, fluids, em_d
    );
  } else {
    up->fluid_em_coupling(
      up->num_species, up->qbym, up->has_energy, up->epsilon0, up->is_field_static, dt, app_accels,
      ext_em, app_current, curl_current, sigma, jacob, jacob_em, fluids, em_d
    );
  }
  return 0;
}

/**
 * Fill the members of the updater that are the same on the host and on the device: the range,
 * the constants of the species and of the solve, and the arrays of the solve, which are
 * acquired.
 *
 * @param up Updater to fill.
 * @param inp Input parameters.
 */
void dg_calc_fluid_em_coupling_setup(
  struct gkyl_dg_calc_fluid_em_coupling *up, const struct gkyl_dg_calc_fluid_em_coupling_inp *inp
);

/**
 * Create new updater for the implicit fluid-Maxwell source update on the device.
 *
 * @param inp Input parameters defined in gkyl_dg_calc_fluid_em_coupling_inp struct.
 * @return New updater pointer.
 */
struct gkyl_dg_calc_fluid_em_coupling *gkyl_dg_calc_fluid_em_coupling_cu_dev_inew(
  const struct gkyl_dg_calc_fluid_em_coupling_inp *inp
);

/**
 * Device version of gkyl_dg_calc_fluid_em_coupling_advance: the arrays are on the device.
 *
 * @param up Updater for computing fluid-EM coupling.
 * @param dt Time step.
 * @param fluid Fluid state of each species: old time in, new time out.
 * @param em EM fields: electric field at the old time in, new time out.
 */
void gkyl_dg_calc_fluid_em_coupling_advance_cu(
  const struct gkyl_dg_calc_fluid_em_coupling *up, double dt, struct gkyl_array *const fluid[],
  struct gkyl_array *em
);
