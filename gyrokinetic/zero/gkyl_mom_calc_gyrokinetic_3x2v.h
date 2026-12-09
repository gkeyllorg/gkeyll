#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_gk_geometry.h>
#include <gkyl_mom_type.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_velocity_map.h>

#include <stdbool.h>

// Object type
typedef struct gkyl_mom_calc_gyrokinetic_3x2v gkyl_mom_calc_gyrokinetic_3x2v;

/**
 * Create a GPU calculator of a gyrokinetic moment specialized for 3x2v p1 (serendipity
 * configuration basis, hybrid phase basis): the moment of gkyl_mom_gyrokinetic_new with the same
 * inputs, summed without atomics in an order fixed by the ranges, so its result is bitwise
 * reproducible. Returns NULL for any other dimensionality, basis or moment type. Free with
 * gkyl_mom_calc_gyrokinetic_3x2v_release.
 *
 * @param grid Phase-space grid
 * @param conf_basis Configuration-space basis
 * @param phase_basis Phase-space basis
 * @param mass Mass of the species
 * @param charge Charge of the species
 * @param vel_map Velocity-space mapping (device object)
 * @param gk_geom Geometry (device object)
 * @param mom_type Moment to compute
 * @param is_integrated True for the integrated moment
 * @return New calculator, or NULL
 */
struct gkyl_mom_calc_gyrokinetic_3x2v *gkyl_mom_calc_gyrokinetic_3x2v_cu_dev_new(
  const struct gkyl_rect_grid *grid, const struct gkyl_basis *conf_basis,
  const struct gkyl_basis *phase_basis, double mass, double charge,
  const struct gkyl_velocity_map *vel_map, const struct gk_geometry *gk_geom,
  enum gkyl_distribution_moments mom_type, bool is_integrated
);

/**
 * Compute the moment of fin over phase_range on the GPU, with the contract of
 * gkyl_mom_gyrokinetic_advance_cu: mout is zero on conf_range except in the configuration cells of
 * phase_range, which hold the sums of the moment over their velocity cells (components beyond the
 * moment's are zero).
 *
 * @param calc Moment calculator
 * @param phase_range Phase-space range to sum over
 * @param conf_range Configuration-space range of mout, bmag, and phi
 * @param phi Electrostatic potential (device array; read by the Hamiltonian moment only, or NULL)
 * @param fin Distribution function (device array)
 * @param mout Output moment (device array)
 */
void gkyl_mom_calc_gyrokinetic_3x2v_advance_cu(
  const struct gkyl_mom_calc_gyrokinetic_3x2v *calc, const struct gkyl_range *phase_range,
  const struct gkyl_range *conf_range, const struct gkyl_array *GKYL_RESTRICT phi,
  const struct gkyl_array *GKYL_RESTRICT fin, struct gkyl_array *GKYL_RESTRICT mout
);

/**
 * Delete the calculator.
 *
 * @param calc Calculator to delete
 */
void gkyl_mom_calc_gyrokinetic_3x2v_release(struct gkyl_mom_calc_gyrokinetic_3x2v *calc);
