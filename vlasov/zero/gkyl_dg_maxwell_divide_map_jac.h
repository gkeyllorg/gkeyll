#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_metric_records.h>
#include <gkyl_range.h>

/**
 * Fields without the Jacobian of the map of the Maxwell state of a grid mapped by mapc2p: in each
 * cell of the range, the projection Q_h on the basis, by the Gauss-Legendre quadrature of the
 * volume nodes of the records, of the values of the state q at the nodes times rjac, the
 * reciprocal of the projection of the Jacobian of the map at the node (struct gkyl_dg_map_vol).
 * Q_h is the argument of the fluxes of the Maxwell solve of the mapped grid, and int Q_h q is its
 * energy. The arrays are on the GPU when em_no_J is.
 *
 * @param conf_basis Configuration-space basis.
 * @param conf_range Configuration-space range of the cells: a sub-range of the range of the
 *   records and of the arrays.
 * @param records Records of the geometry of the mapped grid.
 * @param em Input fields [Ex, Ey, Ez, Bx, By, Bz, phi, psi] times the Jacobian of the map.
 * @param em_no_J Output fields without the Jacobian of the map.
 */
void gkyl_dg_maxwell_divide_map_jac(
  const struct gkyl_basis *conf_basis, const struct gkyl_range *conf_range,
  const struct gkyl_dg_metric_records *records, const struct gkyl_array *em,
  struct gkyl_array *em_no_J
);

/**
 * Fields without the Jacobian of the map on NV-GPU. See gkyl_dg_maxwell_divide_map_jac for
 * documentation.
 */
void gkyl_dg_maxwell_divide_map_jac_cu(
  const struct gkyl_basis *conf_basis, const struct gkyl_range *conf_range,
  const struct gkyl_dg_metric_records *records, const struct gkyl_array *em,
  struct gkyl_array *em_no_J
);
