// Private header: not for direct use
#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_bc_maxwell_inflow.h>
#include <gkyl_range.h>
#include <gkyl_util.h>

struct gkyl_bc_maxwell_inflow {
  int dir; // Direction of the boundary.
  int sign; // +1 at the upper edge, -1 at the lower edge.
  double light_speed; // Speed of light.
  int num_basis; // Number of basis functions.
  // Basis functions, where this object lives (the host does not read those of a device object).
  const struct gkyl_basis *basis;
  struct gkyl_range ghost_range; // Ghost cells of the boundary.
  const struct gkyl_array *held; // Held field, where this object lives (acquired by the host).

  uint32_t flags;
  struct gkyl_bc_maxwell_inflow *on_dev; // Pointer to itself or device data.
};

/**
 * Ghost cell of the inflow boundary (see gkyl_bc_maxwell_inflow_inew).
 *
 * @param up Updater.
 * @param held_d Held field of the ghost cell.
 * @param skin_d Field of the adjacent boundary cell.
 * @param ghost_d On output, the field of the ghost cell.
 */
GKYL_CU_DH static inline void
bc_maxwell_inflow_cell(
  const struct gkyl_bc_maxwell_inflow *up, const double *held_d, const double *skin_d,
  double *ghost_d
)
{
  int nb = up->num_basis, dir = up->dir;
  // Mirror image of the boundary cell: the normal components and the potentials keep it.
  for (int c = 0; c < 8; ++c) {
    up->basis->flip_odd_sign(dir, &skin_d[c * nb], &ghost_d[c * nb]);
  }
  // Tangential components: the outgoing waves of the mirror image and the incoming waves of the
  // held field.
  int ea = nb * ((dir + 1) % 3), eb = nb * ((dir + 2) % 3);
  int ba = nb * (3 + (dir + 1) % 3), bb = nb * (3 + (dir + 2) % 3);
  double fac = up->sign * up->light_speed, rfac = up->sign / up->light_speed;
  for (int k = 0; k < nb; ++k) {
    double mir_ea = ghost_d[ea + k], mir_eb = ghost_d[eb + k];
    double mir_ba = ghost_d[ba + k], mir_bb = ghost_d[bb + k];
    ghost_d[ea + k] = held_d[ea + k] + fac * (mir_bb - held_d[bb + k]);
    ghost_d[bb + k] = held_d[bb + k] + rfac * (mir_ea - held_d[ea + k]);
    ghost_d[eb + k] = held_d[eb + k] - fac * (mir_ba - held_d[ba + k]);
    ghost_d[ba + k] = held_d[ba + k] - rfac * (mir_eb - held_d[eb + k]);
  }
}

/**
 * Set the members of an updater that do not depend on where it lives; the held field is
 * acquired.
 *
 * @param up Updater.
 * @param inp Input parameters.
 */
void bc_maxwell_inflow_setup(
  struct gkyl_bc_maxwell_inflow *up, const struct gkyl_bc_maxwell_inflow_inp *inp
);

/**
 * Create an updater on the device.
 *
 * @param inp Input parameters (the basis is the one on the device).
 * @return New updater pointer.
 */
struct gkyl_bc_maxwell_inflow *gkyl_bc_maxwell_inflow_cu_dev_inew(
  const struct gkyl_bc_maxwell_inflow_inp *inp
);

/**
 * Fill the ghost cells of the boundary on the device.
 *
 * @param up Updater.
 * @param em Field: read in the boundary cells, written in the ghost cells.
 */
void gkyl_bc_maxwell_inflow_advance_cu(
  const struct gkyl_bc_maxwell_inflow *up, struct gkyl_array *em
);
