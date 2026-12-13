// Private header: not for direct use
#pragma once

#include <assert.h>

#include <gkyl_array.h>
#include <gkyl_dg_bc_wedge.h>
#include <gkyl_range.h>
#include <gkyl_util.h>

struct gkyl_dg_bc_wedge {
  int num_basis; // Number of basis functions.
  int num_vec; // Number of vectors.
  int vec_comp[GKYL_DG_BC_WEDGE_MAX_VEC]; // First of the three components of each vector.
  double rot[3][3]; // Rotation applied to the vectors.
  struct gkyl_range range_ext; // Extended range indexing the state.
  struct gkyl_range ghost_r; // Ghost range of the edge.
  // Rotates the vectors in the ghost cells of a state (host function of the host array, or the
  // wrapper of the device kernel).
  void (*advance)(const struct gkyl_dg_bc_wedge *up, struct gkyl_array *state);
  uint32_t flags;
  struct gkyl_dg_bc_wedge *on_dev; // pointer to itself or device data
};

// Fill the updater (host object) from the input; asserts the sizes it relies on.
static inline void
dg_bc_wedge_set(struct gkyl_dg_bc_wedge *up, const struct gkyl_dg_bc_wedge_inp *inp)
{
  assert(inp->num_vec >= 1 && inp->num_vec <= GKYL_DG_BC_WEDGE_MAX_VEC);
  up->num_basis = inp->num_basis;
  up->num_vec = inp->num_vec;
  for (int v = 0; v < inp->num_vec; ++v) {
    assert(inp->vec_comp[v] >= 0 && inp->vec_comp[v] + 3 <= inp->num_comp);
    up->vec_comp[v] = inp->vec_comp[v];
  }
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      up->rot[i][j] = inp->rot[i][j];
    }
  }
  up->range_ext = *inp->range_ext;
  up->ghost_r = *inp->ghost_r;
}

// Rotate the vectors of every coefficient of the ghost cell gidx.
GKYL_CU_DH static inline void
dg_bc_wedge_cell(const struct gkyl_dg_bc_wedge *up, const int *gidx, struct gkyl_array *state)
{
  double *ghost = (double *)gkyl_array_fetch(state, gkyl_range_idx(&up->range_ext, gidx));
  int nb = up->num_basis;
  for (int v = 0; v < up->num_vec; ++v) {
    int vc = up->vec_comp[v];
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
}
