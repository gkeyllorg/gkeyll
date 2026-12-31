#pragma once

// Face of the calls of the per-face functions of a wave equation object in a unit test.

#include <gkyl_wave_geom.h>

// Geometry record of a cell of a Cartesian grid: unit volume and area factors, the axes as the
// frames of the faces, no shift.
static const struct gkyl_wave_cell_geom ctest_wv_cart_geom = {
  .kappa = 1.0,
  .lenr = {1.0, 1.0, 1.0},
  .norm = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}},
  .tau1 = {{0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}, {1.0, 0.0, 0.0}},
  .tau2 = {{0.0, 0.0, 1.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}},
};

// Face of the calls: the lower face along x of a cell of a Cartesian grid, or a copy of the record
// of the last call of ctest_wv_set_face with its direction.
static struct gkyl_wave_cell_geom ctest_wv_geom_copy;
static const struct gkyl_wave_cell_geom *ctest_wv_geom = &ctest_wv_cart_geom;
static int ctest_wv_dir = 0;

/**
 * Set the face of the next calls.
 *
 * @param geom Geometry record that holds the face (copied).
 * @param dir Direction of the face.
 */
static inline void
ctest_wv_set_face(const struct gkyl_wave_cell_geom *geom, int dir)
{
  ctest_wv_geom_copy = *geom;
  ctest_wv_geom = &ctest_wv_geom_copy;
  ctest_wv_dir = dir;
}
