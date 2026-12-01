#pragma once

#include <float.h>
#include <gkyl_positivity_shift_gyrokinetic_priv.h>

// At unit drag rate the face velocity is (u-vpar) or -2*mu. In units
// of the signed physical cell width the two face velocities have opposite
// offsets of one half about the center. A contracting flow therefore has
// at most one outgoing face in each cell. Block flux through domain edges.
GKYL_CU_DH static inline double
pos_shift_gk_outflow(
  const double *vmap, int dir, double flow, int idx, int lower, int upper, int *step
)
{
  const double width = sqrt(6.0) * vmap[2 * dir + 1];
  const double center = vmap[2 * dir] / sqrt(2.0);
  if (width == 0.0) {
    return 0.0;
  }
  const double speed = (flow - center) / width;
  *step = speed > 0.0 ? 1 : -1;
  if (idx + *step < lower || idx + *step > upper) {
    return 0.0;
  }
  return (dir == 0 ? 1.0 : 2.0) * fmax(fabs(speed) - 0.5, 0.0);
}

// Measure the energy change of moving each donor polynomial to its downstream
// destination. The GK moments then account for mapped velocity widths, the
// subcell velocity dependence of f, and the configuration-space dependence
// of B. The ratio of injected energy to this discrete response gives alpha*dt.
GKYL_CU_DH static inline void
pos_shift_gk_drag_dir(
  const struct gkyl_positivity_shift_gyrokinetic_kernels *kers, const struct gkyl_rect_grid *grid,
  double mass, const double *bmag, int cdim, int *pidx, const struct gkyl_range *phase_rng,
  const struct gkyl_range *vel_rng, const struct gkyl_array *vmap, int dir, double flow,
  double injected, struct gkyl_array *deltaf, struct gkyl_array *distf, struct gkyl_array *buffer
)
{
  int *vidx = &pidx[cdim];
  double energy_loss = 0.0, max_outflow = 0.0;
  for (long i = 0; i < vel_rng->volume; ++i) {
    gkyl_sub_range_inv_idx(vel_rng, i, vidx);
    long plin = gkyl_range_idx(phase_rng, pidx);
    double *next = (double *)gkyl_array_fetch(buffer, plin);
    for (unsigned int k = 0; k < distf->ncomp; ++k) {
      next[k] = 0.0;
    }

    const double *fc = (const double *)gkyl_array_cfetch(distf, plin);
    const double *map = (const double *)gkyl_array_cfetch(vmap, gkyl_range_idx(vel_rng, vidx));
    int step = 0;
    double rate = pos_shift_gk_outflow(
      map, dir, flow, vidx[dir], vel_rng->lower[dir], vel_rng->upper[dir], &step
    );
    if (rate > 0.0 && fc[0] != 0.0) {
      double donor[4] = {0.0}, receiver[4] = {0.0};
      kers->int_four_moments(grid->dx, map, mass, 0.0, bmag, NULL, fc, donor);
      vidx[dir] += step;
      const double *neighbor_map =
        (const double *)gkyl_array_cfetch(vmap, gkyl_range_idx(vel_rng, vidx));
      kers->int_four_moments(grid->dx, neighbor_map, mass, 0.0, bmag, NULL, fc, receiver);
      energy_loss += rate * (donor[2 + dir] - receiver[2 + dir]);
      max_outflow = fmax(max_outflow, rate);
    }
  }
  if (!(energy_loss > 0.0 && max_outflow > 0.0)) {
    return;
  }

  const double alpha_dt = fmin(injected / energy_loss, 1.0 / max_outflow);
  // A single transfer fraction multiplies every modal coefficient. Thus at
  // each positivity node the result is a sum of nonnegative contributions.
  // Moving whole polynomials also preserves every transverse velocity moment.
  for (long i = 0; i < vel_rng->volume; ++i) {
    gkyl_sub_range_inv_idx(vel_rng, i, vidx);
    long plin = gkyl_range_idx(phase_rng, pidx);
    const double *fc = (const double *)gkyl_array_cfetch(distf, plin);
    double *next = (double *)gkyl_array_fetch(buffer, plin);
    const double *map = (const double *)gkyl_array_cfetch(vmap, gkyl_range_idx(vel_rng, vidx));
    int step = 0;
    double rate = pos_shift_gk_outflow(
      map, dir, flow, vidx[dir], vel_rng->lower[dir], vel_rng->upper[dir], &step
    );
    double fraction = fc[0] != 0.0 ? fmin(1.0, alpha_dt * rate) : 0.0;
    for (unsigned int k = 0; k < distf->ncomp; ++k) {
      next[k] += (1.0 - fraction) * fc[k];
    }
    if (fraction > 0.0) {
      vidx[dir] += step;
      double *neighbor = (double *)gkyl_array_fetch(buffer, gkyl_range_idx(phase_rng, pidx));
      for (unsigned int k = 0; k < distf->ncomp; ++k) {
        neighbor[k] += fraction * fc[k];
      }
    }
  }

  for (long i = 0; i < vel_rng->volume; ++i) {
    gkyl_sub_range_inv_idx(vel_rng, i, vidx);
    long plin = gkyl_range_idx(phase_rng, pidx);
    const double *next = (const double *)gkyl_array_cfetch(buffer, plin);
    double *df = (double *)gkyl_array_fetch(deltaf, plin);
    double *fc = (double *)gkyl_array_fetch(distf, plin);
    for (unsigned int k = 0; k < distf->ncomp; ++k) {
      df[k] += next[k] - fc[k];
      fc[k] = next[k];
    }
  }
}

GKYL_CU_DH static inline void
pos_shift_gk_drag_cell(
  const struct gkyl_positivity_shift_gyrokinetic_kernels *kers, const struct gkyl_rect_grid *grid,
  double mass, const int *cidx, const struct gkyl_range *conf_rng,
  const struct gkyl_range *phase_rng, const struct gkyl_range *vel_rng,
  const struct gkyl_array *bmag, const struct gkyl_array *vmap, struct gkyl_array *deltaf,
  struct gkyl_array *distf, struct gkyl_array *buffer
)
{
  int pidx[GKYL_MAX_DIM];
  int cdim = conf_rng->ndim;
  gkyl_copy_int_arr(cdim, cidx, pidx);
  const double *bmag_c = (const double *)gkyl_array_cfetch(bmag, gkyl_range_idx(conf_rng, cidx));
  double shifted[4] = {0.0}, injected[4] = {0.0};
  for (long i = 0; i < vel_rng->volume; ++i) {
    gkyl_sub_range_inv_idx(vel_rng, i, &pidx[cdim]);
    long plin = gkyl_range_idx(phase_rng, pidx);
    const double *map =
      (const double *)gkyl_array_cfetch(vmap, gkyl_range_idx(vel_rng, &pidx[cdim]));
    kers->int_four_moments(
      grid->dx, map, mass, 0.0, bmag_c, NULL, (const double *)gkyl_array_cfetch(deltaf, plin),
      injected
    );
    kers->int_four_moments(
      grid->dx, map, mass, 0.0, bmag_c, NULL, (const double *)gkyl_array_cfetch(distf, plin),
      shifted
    );
  }
  if (!(shifted[0] > 0.0)) {
    return;
  }
  // Shi (2017), section 2.4: fit the two cell-integrated excess energies
  // separately. Roundoff in the positivity rescale can give tiny increments.
  for (int dir = 0; dir < vel_rng->ndim; ++dir) {
    if (injected[2 + dir] > 32.0 * DBL_EPSILON * fabs(shifted[2 + dir])) {
      double flow = dir == 0 ? shifted[1] / shifted[0] : 0.0;
      pos_shift_gk_drag_dir(
        kers, grid, mass, bmag_c, cdim, pidx, phase_rng, vel_rng, vmap, dir, flow,
        injected[2 + dir], deltaf, distf, buffer
      );
    }
  }
}
