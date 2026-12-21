#pragma once

#include <gkyl_array.h>
#include <gkyl_range.h>
#include <gkyl_wv_eqn.h>

// Source of ideal MHD (gkyl_wv_mhd.h), SR MHD (gkyl_wv_sr_mhd.h) and GR MHD (gkyl_wv_gr_mhd.h)
// with the GLM divergence cleaning, applied by operator splitting: the correction potential is
// damped, psi -> psi exp(-alpha c_h dt/dx_min) (Mignone & Tzeferacos 2010, eq. 27), with c_h and
// alpha those of the equation object at the time of the update (in GR, the densitized potential
// sqrt(gamma) psi, with dx_min in the coordinates); in Newtonian MHD the energy holds
// psi^2/(2 mu_0) and loses what the damping removes, so the pressure is unchanged. The update of a
// cell is that of the frame header of the system (gkyl_mhd_frame_glm_damp,
// gkyl_sr_mhd_frame_glm_damp). The other divergence schemes have no such source (the Powell source
// of the eight-wave scheme is in the fluctuations of its Riemann solver). The geometric source of
// GR MHD is gkyl_gr_mhd_source.h.

// Input of the MHD source updater.
struct gkyl_mhd_src_inp {
  const struct gkyl_wv_eqn *equation; // MHD equation object with GLM cleaning (host copy).
  double dxyz_min; // Smallest cell spacing.
};

// Object type
typedef struct gkyl_mhd_src gkyl_mhd_src;

/**
 * Create a new MHD source updater.
 *
 * @param inp Input parameters.
 * @return New updater.
 */
gkyl_mhd_src *gkyl_mhd_src_inew(const struct gkyl_mhd_src_inp *inp);

/**
 * Apply the sources over a time step to the cells of a range.
 *
 * @param up Updater.
 * @param dt Time step.
 * @param update_rng Range of cells to update.
 * @param q MHD state (9 components); updated in place.
 */
void gkyl_mhd_src_advance(
  const gkyl_mhd_src *up, double dt, const struct gkyl_range *update_rng, struct gkyl_array *q
);

/**
 * Release the updater.
 *
 * @param up Updater.
 */
void gkyl_mhd_src_release(gkyl_mhd_src *up);
