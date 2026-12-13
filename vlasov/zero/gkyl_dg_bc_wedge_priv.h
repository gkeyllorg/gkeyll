// Private header: not for direct use
#pragma once

#include <assert.h>

#include <gkyl_array.h>
#include <gkyl_dg_bc_wedge.h>
#include <gkyl_range.h>
#include <gkyl_util.h>

struct gkyl_dg_bc_wedge {
  int num_basis; // Number of basis functions.
  int vec_comp; // First of the three components of the vector.
  double rot[3][3]; // Rotation applied to the vector.
  struct gkyl_range range_ext; // Extended range indexing the state.
  struct gkyl_range ghost_r; // Ghost range of the edge.
  // Rotates the vector in the ghost cells of a state (host function of the host array, or the
  // wrapper of the device kernel).
  void (*advance)(const struct gkyl_dg_bc_wedge *up, struct gkyl_array *state);
  uint32_t flags;
  struct gkyl_dg_bc_wedge *on_dev; // pointer to itself or device data
};

// Fill the updater (host object) from the input; asserts the sizes it relies on.
static inline void
dg_bc_wedge_set(struct gkyl_dg_bc_wedge *up, const struct gkyl_dg_bc_wedge_inp *inp)
{
  assert(inp->vec_comp >= 0 && inp->vec_comp + 3 <= inp->num_comp);
  up->num_basis = inp->num_basis;
  up->vec_comp = inp->vec_comp;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      up->rot[i][j] = inp->rot[i][j];
    }
  }
  up->range_ext = *inp->range_ext;
  up->ghost_r = *inp->ghost_r;
}

// Rotate the vector of every coefficient of the ghost cell gidx.
GKYL_CU_DH static inline void
dg_bc_wedge_cell(const struct gkyl_dg_bc_wedge *up, const int *gidx, struct gkyl_array *state)
{
  double *ghost = (double *)gkyl_array_fetch(state, gkyl_range_idx(&up->range_ext, gidx));
  int nb = up->num_basis, vc = up->vec_comp;
  for (int k = 0; k < nb; ++k) {
    double vec[3];
    for (int i = 0; i < 3; ++i) {
      vec[i] = ghost[(vc + i) * nb + k];
    }
    for (int i = 0; i < 3; ++i) {
      ghost[(vc + i) * nb + k] =
        up->rot[i][0] * vec[0] + up->rot[i][1] * vec[1] + up->rot[i][2] * vec[2];
    }
  }
}
