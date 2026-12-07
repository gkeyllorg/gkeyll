#pragma once

#include <gkyl_array.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_wv_eqn.h>
#include <gkyl_wv_euler.h>

// Object type.
typedef struct gkyl_flash_euler_mh gkyl_flash_euler_mh;

// Input parameters for the MUSCL-Hancock Euler updater.
struct gkyl_flash_euler_mh_inp {
  const struct gkyl_rect_grid *grid; // Finite-volume grid.
  const struct gkyl_range *local_ext; // Extended local range (sizes work arrays).
  const struct gkyl_wv_eqn *equation; // Euler equation object (gas_gamma, Riemann solver).
  enum gkyl_wv_euler_rp rp_type; // Riemann solver the equation object was built with.
  bool entropy_fix; // Harten-Hyman entropy fix (Roe only, default off).
  double cfl; // CFL number, must be < 1.
  bool use_gpu; // Whether to run on GPU (not supported yet).
};

/**
 * Create a new updater that advances the Euler equations by one step with
 * the second-order MUSCL-Hancock scheme with characteristic tracing
 * (Lee 2013, JCP 243, Sec. 2.2, Eqs. 22-24, 51, 52 with B = 0). This is
 * the gas-dynamics scheme in FLASH's unsplit hydro solver. Only 1D for now.
 *
 * @param inp Input parameters.
 * @return New updater.
 */
struct gkyl_flash_euler_mh *gkyl_flash_euler_mh_inew(const struct gkyl_flash_euler_mh_inp *inp);

/**
 * Compute the maximum stable time step, cfl*dx/max(|u|+c), over a range.
 * Does not communicate; the caller reduces across ranks/blocks.
 *
 * @param up Updater.
 * @param update_rng Range to compute the time step over.
 * @param qin Conserved Euler variables [rho, rho ux, rho uy, rho uz, E].
 * @return Maximum stable time step.
 */
double gkyl_flash_euler_mh_max_dt(
  const struct gkyl_flash_euler_mh *up, const struct gkyl_range *update_rng,
  const struct gkyl_array *qin
);

/**
 * Advance the Euler equations from qin to qout by one step of size dt.
 * qin must have valid ghost cells (2 layers). dt must not exceed the value
 * returned by gkyl_flash_euler_mh_max_dt for qin.
 *
 * @param up Updater.
 * @param dt Time step.
 * @param update_rng Range of cells to update (local, no ghosts).
 * @param qin Conserved variables at time t^n.
 * @param qout Conserved variables at time t^{n+1}.
 */
void gkyl_flash_euler_mh_advance(
  struct gkyl_flash_euler_mh *up, double dt, const struct gkyl_range *update_rng,
  const struct gkyl_array *qin, struct gkyl_array *qout
);

/**
 * Release the updater.
 *
 * @param up Updater to release.
 */
void gkyl_flash_euler_mh_release(struct gkyl_flash_euler_mh *up);
