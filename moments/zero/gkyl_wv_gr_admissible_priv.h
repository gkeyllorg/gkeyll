#pragma once

// Invariant domains of the conserved states of the general-relativistic fluid equations, as
// conditions on the conserved state itself (no primitive recovery). Every comparison is written
// so that a NaN fails it.

#include <math.h>
#include <stdbool.h>

#include <gkyl_util.h>

/**
 * Square of a vector in a spatial metric, gamma_ij s^i s^j.
 *
 * @param metric Spatial metric gamma_ij, row by row (9 components).
 * @param con Vector s^i.
 * @return gamma_ij s^i s^j.
 */
GKYL_CU_DH static inline double
wv_gr_admissible_con_sq(const double *metric, const double *con)
{
  double sq = 0.0;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      sq += metric[3 * i + j] * con[i] * con[j];
    }
  }
  return sq;
}

/**
 * Distance of the state (D, S^i, tau) of the relativistic Euler equations from the zero-pressure
 * boundary of its invariant domain: tau - (sqrt(D^2 + S^2) - D), S^2 = gamma_ij S^i S^j, with
 * tau the energy density less D and S^i = rho h W^2 v^i the momentum with its index up.
 * Evaluated as tau - S^2 / (D + sqrt(D^2 + S^2)), which does not cancel when S^2 << D^2. It is
 * a concave function of the state, homogeneous of degree one.
 *
 * @param state D, S^x, S^y, S^z, tau (5 components), D > 0.
 * @param metric Spatial metric gamma_ij, row by row (9 components).
 * @return The distance; positive inside the domain.
 */
GKYL_CU_DH static inline double
wv_gr_admissible_euler_con_dist(const double *state, const double *metric)
{
  double mom_sq = wv_gr_admissible_con_sq(metric, &state[1]);
  return state[4] - mom_sq / (state[0] + sqrt(state[0] * state[0] + mom_sq));
}

/**
 * Invariant domain of the state (D, S^i, tau) of the relativistic Euler equations in a spatial
 * metric: D > 0 and D + tau > sqrt(D^2 + gamma_ij S^i S^j). On the boundary the pressure is
 * zero. The conditions are homogeneous, so the state may carry the factor sqrt(gamma).
 *
 * @param state D, S^x, S^y, S^z, tau (5 components).
 * @param metric Spatial metric gamma_ij, row by row (9 components).
 * @return True if the state is in the invariant domain.
 */
GKYL_CU_DH static inline bool
gkyl_wv_gr_admissible_euler_con(const double *state, const double *metric)
{
  double mom_sq = wv_gr_admissible_con_sq(metric, &state[1]);
  return state[0] > 0.0 && mom_sq >= 0.0 && wv_gr_admissible_euler_con_dist(state, metric) > 0.0;
}

/**
 * Scale the step from a state of the relativistic Euler equations in the invariant domain to a
 * new state, so that D and the distance from the zero-pressure boundary stay above 1e-10 of
 * their values at the old state. The distance is concave, so its chord bounds it from below;
 * D is linear. A step from a state outside the domain is left as it is.
 *
 * @param state_old D, S^x, S^y, S^z, tau before the step (5 components).
 * @param state_new State after the step; scaled in place.
 * @param metric Spatial metric gamma_ij, row by row (9 components).
 */
GKYL_CU_DH static inline void
gkyl_wv_gr_admissible_euler_con_limit_step(
  const double *state_old, double *state_new, const double *metric
)
{
  if (!gkyl_wv_gr_admissible_euler_con(state_old, metric)) {
    return;
  }
  const double keep = 1.0 - 1.0e-10;
  double dens_old = state_old[0];
  double dist_old = wv_gr_admissible_euler_con_dist(state_old, metric);
  double dist_new = wv_gr_admissible_euler_con_dist(state_new, metric);
  double theta_dens = dens_old * keep / fmax(dens_old - state_new[0], dens_old * keep);
  double theta_dist = dist_old * keep / fmax(dist_old - dist_new, dist_old * keep);
  double theta = fmin(theta_dens, theta_dist);
  for (int i = 0; i < 5; ++i) {
    state_new[i] = state_old[i] + theta * (state_new[i] - state_old[i]);
  }
}
