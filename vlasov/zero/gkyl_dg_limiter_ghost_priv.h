// Private header: not for direct use
#pragma once

#include <assert.h>

#include <gkyl_array.h>
#include <gkyl_dg_limiter_ghost.h>
#include <gkyl_range.h>
#include <gkyl_util.h>
#include <gkyl_wave_geom.h>

// Largest number of components of a state.
#define DG_LIMITER_GHOST_MAX_NCOMP 16

struct gkyl_dg_limiter_ghost {
  int dir; // Direction normal to the edge.
  int step; // Index step from a ghost cell toward the interior (+1 lower edge, -1 upper edge).
  int num_comp; // Number of components of the state.
  int num_basis; // Number of basis functions.
  // Ghost average of component c: coef_b[c] qbar_b + coef_i[c] qbar_i ((2, -1) extrapolated,
  // (-1, 0) odd).
  double coef_b[DG_LIMITER_GHOST_MAX_NCOMP], coef_i[DG_LIMITER_GHOST_MAX_NCOMP];
  struct gkyl_range range_ext; // Extended range indexing the state.
  struct gkyl_range ghost_r; // Ghost range of the edge.
  // Wall of a mapped grid: the wave geometry (acquired; host pointer on the host struct, device
  // pointer on the device copy; 0 without such a wall) and the first component of the vector
  // mirrored about the normals of the faces of the edge.
  const struct gkyl_wave_geom *wall_geom;
  int wall_vec_comp;
  // Sets the ghost averages of a state (host function of the host array, or the wrapper of the
  // device kernel): by component, or with the vector of a wall of a mapped grid.
  void (*advance)(const struct gkyl_dg_limiter_ghost *up, struct gkyl_array *state);
  uint32_t flags;
  struct gkyl_dg_limiter_ghost *on_dev; // pointer to itself or device data
};

// Fill the updater (host object) from the input; asserts the sizes it relies on.
static inline void
dg_limiter_ghost_set(struct gkyl_dg_limiter_ghost *up, const struct gkyl_dg_limiter_ghost_inp *inp)
{
  int dir = inp->dir;
  assert(inp->num_comp <= DG_LIMITER_GHOST_MAX_NCOMP);
  assert(inp->range->upper[dir] - inp->range->lower[dir] >= 1);
  assert(inp->ghost_r->lower[dir] == inp->ghost_r->upper[dir]);
  up->dir = dir;
  up->step = inp->edge == GKYL_LOWER_EDGE ? 1 : -1;
  up->num_comp = inp->num_comp;
  up->num_basis = inp->num_basis;
  for (int c = 0; c < inp->num_comp; ++c) {
    bool odd = inp->is_odd ? inp->is_odd[c] : false;
    up->coef_b[c] = odd ? -1.0 : 2.0;
    up->coef_i[c] = odd ? 0.0 : -1.0;
  }
  up->range_ext = *inp->range_ext;
  up->ghost_r = *inp->ghost_r;
  up->wall_geom = 0;
  up->wall_vec_comp = 0;
  if (inp->wall_geom) {
    assert(inp->wall_vec_comp >= 0 && inp->wall_vec_comp + 3 <= inp->num_comp);
    for (int c = inp->wall_vec_comp; c < inp->wall_vec_comp + 3; ++c) {
      assert(!(inp->is_odd && inp->is_odd[c]));
    }
    up->wall_geom = gkyl_wave_geom_acquire(inp->wall_geom);
    up->wall_vec_comp = inp->wall_vec_comp;
  }
}

// Cell averages of the ghost cell gidx from its boundary cell and the cell next to it.
GKYL_CU_DH static inline void
dg_limiter_ghost_cell(
  const struct gkyl_dg_limiter_ghost *up, const int *gidx, struct gkyl_array *state
)
{
  int idx[GKYL_MAX_DIM];
  for (int d = 0; d < up->ghost_r.ndim; ++d) {
    idx[d] = gidx[d];
  }
  double *ghost = (double *)gkyl_array_fetch(state, gkyl_range_idx(&up->range_ext, idx));
  idx[up->dir] = gidx[up->dir] + up->step;
  const double *bnd = (const double *)gkyl_array_cfetch(state, gkyl_range_idx(&up->range_ext, idx));
  idx[up->dir] = gidx[up->dir] + 2 * up->step;
  const double *inr = (const double *)gkyl_array_cfetch(state, gkyl_range_idx(&up->range_ext, idx));
  for (int c = 0; c < up->num_comp; ++c) {
    int loc = c * up->num_basis;
    ghost[loc] = up->coef_b[c] * bnd[loc] + up->coef_i[c] * inr[loc];
  }
}

// The same at a wall of a mapped grid, with the frames of two faces along the direction of the
// edge: the face between the ghost cell and its boundary cell (the wall) and the next face inward
// (a face is the lower face of the cell above it). The parts of the vector along the tangents take
// the extrapolation of the components of the boundary cell in the frame of the wall and of the
// cell next to it in the frame of the next face, and the vector is mirrored about the normal of
// the wall.
GKYL_CU_DH static inline void
dg_limiter_ghost_wall_cell(
  const struct gkyl_dg_limiter_ghost *up, const int *gidx, struct gkyl_array *state
)
{
  dg_limiter_ghost_cell(up, gidx, state);
  int idx[GKYL_MAX_DIM];
  for (int d = 0; d < up->ghost_r.ndim; ++d) {
    idx[d] = gidx[d];
  }
  int dir = up->dir, nb = up->num_basis, vc = up->wall_vec_comp;
  double *ghost = (double *)gkyl_array_fetch(state, gkyl_range_idx(&up->range_ext, idx));
  idx[dir] = gidx[dir] + up->step;
  const double *bnd = (const double *)gkyl_array_cfetch(state, gkyl_range_idx(&up->range_ext, idx));
  idx[dir] = gidx[dir] + 2 * up->step;
  const double *inr = (const double *)gkyl_array_cfetch(state, gkyl_range_idx(&up->range_ext, idx));
  idx[dir] = gidx[dir] + (up->step + 1) / 2;
  const struct gkyl_wave_cell_geom *wall = gkyl_wave_geom_get(up->wall_geom, idx);
  idx[dir] += up->step;
  const struct gkyl_wave_cell_geom *next = gkyl_wave_geom_get(up->wall_geom, idx);
  const double *norm = wall->norm[dir];
  const double *tau_wall[2] = {wall->tau1[dir], wall->tau2[dir]};
  const double *tau_next[2] = {next->tau1[dir], next->tau2[dir]};

  double vec[3];
  for (int i = 0; i < 3; ++i) {
    vec[i] = bnd[(vc + i) * nb];
  }
  for (int k = 0; k < 2; ++k) {
    double tan_bnd = 0.0, tan_inr = 0.0;
    for (int i = 0; i < 3; ++i) {
      tan_bnd += bnd[(vc + i) * nb] * tau_wall[k][i];
      tan_inr += inr[(vc + i) * nb] * tau_next[k][i];
    }
    for (int i = 0; i < 3; ++i) {
      vec[i] += (tan_bnd - tan_inr) * tau_wall[k][i];
    }
  }
  double dot = 0.0;
  for (int i = 0; i < 3; ++i) {
    dot += vec[i] * norm[i];
  }
  for (int i = 0; i < 3; ++i) {
    ghost[(vc + i) * nb] = vec[i] - 2.0 * dot * norm[i];
  }
}
