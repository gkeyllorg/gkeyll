#include <assert.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_conf_flux_surf.h>
#include <gkyl_dg_maxwell.h>
#include <gkyl_dg_maxwell_priv.h>
#include <gkyl_util.h>

void
gkyl_maxwell_free(const struct gkyl_ref_count *ref)
{
  struct gkyl_dg_eqn *base = container_of(ref, struct gkyl_dg_eqn, ref_count);

  if (gkyl_dg_eqn_is_cu_dev(base)) {
    // free inner on_dev object
    struct dg_maxwell *maxwell = container_of(base->on_dev, struct dg_maxwell, eqn);
    gkyl_cu_free(maxwell);
  }

  struct dg_maxwell *maxwell = container_of(base, struct dg_maxwell, eqn);

  gkyl_array_release(maxwell->conf_flux_surf);
  gkyl_dg_node_geom_release(maxwell->node_geom);
  gkyl_array_release(maxwell->face);
  if (maxwell->held) {
    gkyl_array_release(maxwell->held);
  }
  if (maxwell->has_pole) {
    for (int d = 0; d < maxwell->cdim; ++d) {
      for (int g = 0; g < 5; ++g) {
        gkyl_array_release(maxwell->pole_surf[d][g]);
      }
    }
    gkyl_array_release(maxwell->pole_det_h_vol);
  }

  gkyl_free(maxwell);
}

struct gkyl_array *
dg_maxwell_faces_new(const struct gkyl_dg_maxwell_inp *inp)
{
  const struct gkyl_dg_node_geom *ng = inp->node_geom;
  const struct gkyl_array *frames = ng->face;
  int num_face_nodes = inp->cbasis->ndim * ng->num_surf_nodes;
  size_t esz = num_face_nodes * sizeof(struct gkyl_maxwell_frame_face);
  if (inp->use_gpu) {
    struct gkyl_array *faces = gkyl_array_cu_dev_new(GKYL_USER, esz, frames->size);
    dg_maxwell_prepare_faces_cu(inp->elcErrorSpeedFactor, inp->mgnErrorSpeedFactor, ng, faces);
    return faces;
  }
  struct gkyl_array *faces = gkyl_array_new(GKYL_USER, esz, frames->size);
  for (long loc = 0; loc < frames->size; ++loc) {
    for (int r = 0; r < num_face_nodes; ++r) {
      dg_maxwell_prepare_face(
        inp->elcErrorSpeedFactor, inp->mgnErrorSpeedFactor, frames, ng->face_map, ng->map_stride,
        faces, loc, r
      );
    }
  }
  return faces;
}

// Exterior state of a wall of a grid without a map in the boundary slot, whose faces have the
// direction dir: the mirror image of the boundary cell across the face, each component times the
// sign of the wall, wall_sign = [D^(n), D^(1), D^(2), B^(n), B^(1), B^(2), phi, psi] in the frame
// of the face (its normal and its two tangents). Its flux is that of the interfaces.
static void
dg_maxwell_wall_exterior(struct dg_maxwell *maxwell, int slot, int dir, const double *wall_sign)
{
  for (int k = 0; k < maxwell->num_basis; ++k) {
    maxwell->ext_sign[slot][k] = maxwell->mirror_sign[dir][k];
  }
  for (int i = 0; i < 3; ++i) {
    // Components of D and B along direction i: normal to the face or one of the tangents.
    int frame_comp = i == dir ? 0 : 1;
    maxwell->ext_mirror[slot][i] = wall_sign[frame_comp];
    maxwell->ext_mirror[slot][3 + i] = wall_sign[3 + frame_comp];
  }
  for (int c = 6; c < 8; ++c) {
    maxwell->ext_mirror[slot][c] = wall_sign[c];
  }
  maxwell->ext_is_interface[slot] = 1;
}

void
dg_maxwell_setup(struct dg_maxwell *maxwell, const struct gkyl_dg_maxwell_inp *inp)
{
  int cdim = inp->cbasis->ndim;
  maxwell->cdim = cdim;
  maxwell->num_basis = inp->cbasis->num_basis;
  assert(maxwell->num_basis <= MAXWELL_FLUX_MAX_CONF_BASIS);
  maxwell->eqn.num_equations = 8;
  maxwell->eqn.num_face_flux = 8 * gkyl_dg_conf_flux_surf_num_surf_basis(inp->cbasis);
  assert(inp->crange);
  maxwell->crange = *inp->crange;

  // GR Maxwell is written in units of the speed of light.
  if (inp->field_id == GKYL_FIELD_GR_D_B) {
    assert(fabs(inp->lightSpeed - 1.0) < 1e-12);
  }
  // The volume terms read the speed of light and the correction speeds; the interface fluxes also
  // the Riemann solver (by default the Roe flux) and tau. The flux boundary conditions take the
  // Roe flux with tau = 1.
  enum gkyl_maxwell_frame_rp rp_type =
    inp->rp_type == GKYL_MAXWELL_FRAME_RP_DEFAULT ? GKYL_MAXWELL_FRAME_RP_ROE : inp->rp_type;
  gkyl_maxwell_inp maxwell_data = {
    .rp_type = rp_type,
    .tau = inp->tau,
    .c = inp->lightSpeed,
    .chi = inp->elcErrorSpeedFactor,
    .gamma = inp->mgnErrorSpeedFactor,
  };
  maxwell->maxwell_data = maxwell_data;
  maxwell->params_bc = maxwell->maxwell_data;
  maxwell->params_bc.rp_type = GKYL_MAXWELL_FRAME_RP_ROE;
  maxwell->params_bc.tau = 1.0;

  // Node geometry (acquired) and their layout.
  assert(inp->node_geom->cdim == cdim);
  maxwell->node_geom = gkyl_dg_node_geom_acquire(inp->node_geom);
  maxwell->metric_stride = inp->node_geom->stride;
  maxwell->map_stride = inp->node_geom->map_stride;
  maxwell->num_surf_nodes = inp->node_geom->num_surf_nodes;
  maxwell->is_mapped = inp->node_geom->is_mapped;
  // The kernels of a mapped grid read poly_order + 2 nodes per direction.
  int num_vol_nodes_mapped = 1;
  for (int d = 0; d < cdim; ++d) {
    num_vol_nodes_mapped *= inp->cbasis->poly_order + 2;
  }
  assert(!maxwell->is_mapped || inp->node_geom->num_vol_nodes == num_vol_nodes_mapped);
  // The kernels read as many nodes per direction of a face as in the volume.
  assert(inp->node_geom->num_surf_quad == inp->node_geom->num_quad);

  double ones[MAXWELL_FLUX_MAX_CONF_BASIS];
  for (int k = 0; k < maxwell->num_basis; ++k) {
    ones[k] = 1.0;
  }
  for (int d = 0; d < cdim; ++d) {
    inp->cbasis->flip_odd_sign(d, ones, maxwell->mirror_sign[d]);
  }

  bool has_open = false;
  maxwell->has_pole = false;
  maxwell->num_relax = 0;
  // Signs of the components of the reflection of a wall in the frame of the face, [D^(n), D^(1),
  // D^(2), B^(n), B^(1), B^(2), phi, psi]: those of the mirror image of the ghost-cell walls
  // (gkyl_bc_basic).
  const double pec_sign[8] = {1.0, -1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0};
  const double sym_sign[8] = {-1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, 1.0};
  for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
    maxwell->bc[e] = GKYL_DG_MAXWELL_FLUX_BC_NONE;
  }
  for (int slot = 0; slot < 3 * GKYL_MAX_CDIM; ++slot) {
    for (int c = 0; c < 8; ++c) {
      maxwell->ext_mirror[slot][c] = 0.0;
      maxwell->ext_held[slot][c] = 0.0;
    }
    for (int k = 0; k < MAXWELL_FLUX_MAX_CONF_BASIS; ++k) {
      maxwell->ext_sign[slot][k] = 0.0;
    }
    maxwell->ext_is_interface[slot] = 0;
  }
  for (int e = 0; e < 2 * cdim; ++e) {
    int dir = e % cdim;
    enum gkyl_dg_maxwell_flux_bc bc = inp->bc[e];
    maxwell->bc[e] = bc;
    maxwell->has_pole = maxwell->has_pole || bc == GKYL_DG_MAXWELL_FLUX_BC_THETA_POLE;
    bool is_pec = bc == GKYL_DG_MAXWELL_FLUX_BC_PEC_WALL;
    bool is_wall = is_pec || bc == GKYL_DG_MAXWELL_FLUX_BC_SYM_WALL;
    for (int c = 0; c < 8; ++c) {
      maxwell->wall_sign[e][c] = is_pec ? pec_sign[c] : sym_sign[c];
    }
    for (int k = 0; k < maxwell->num_basis; ++k) {
      maxwell->ext_sign[e][k] = maxwell->mirror_sign[dir][k];
    }
    if (is_wall && !maxwell->is_mapped) {
      // A wall of a grid without a map: the mirror image of the boundary cell, with the signs of
      // the components of D and B along the direction of the face and across it, and the flux of
      // the interfaces.
      dg_maxwell_wall_exterior(maxwell, e, dir, maxwell->wall_sign[e]);
    }
    if (bc == GKYL_DG_MAXWELL_FLUX_BC_OPEN_RELAX) {
      int r = maxwell->num_relax;
      maxwell->relax_dir[r] = dir;
      maxwell->relax_sign[r] = e < cdim ? -1 : 1;
      if (e < cdim) {
        gkyl_range_shorten_from_above(&maxwell->relax_skin[r], &maxwell->crange, dir, 1);
      } else {
        gkyl_range_shorten_from_below(&maxwell->relax_skin[r], &maxwell->crange, dir, 1);
      }
      maxwell->num_relax += 1;
    }
    if (bc == GKYL_DG_MAXWELL_FLUX_BC_OPEN || bc == GKYL_DG_MAXWELL_FLUX_BC_OPEN_RELAX) {
      has_open = true;
      // Normal E, phi and normal B of the boundary cell; tangential E and B held; no psi.
      maxwell->ext_mirror[e][dir] = 1.0;
      maxwell->ext_mirror[e][6] = 1.0;
      maxwell->ext_mirror[e][3 + dir] = 1.0;
      for (int t = 1; t < 3; ++t) {
        maxwell->ext_held[e][(dir + t) % 3] = 1.0;
        maxwell->ext_held[e][3 + (dir + t) % 3] = 1.0;
      }
    }
    if (bc == GKYL_DG_MAXWELL_FLUX_BC_COPY) {
      // The boundary cell itself, with the flux of the interfaces.
      for (int c = 0; c < 8; ++c) {
        maxwell->ext_mirror[e][c] = 1.0;
      }
      for (int k = 0; k < maxwell->num_basis; ++k) {
        maxwell->ext_sign[e][k] = 1.0;
      }
      maxwell->ext_is_interface[e] = 1;
    }
  }
  // The surface of the excised cells (a grid without a map): no exterior state where the excised
  // cells hold a state; an empty exterior (absorbing); the boundary cell itself (copy); or the
  // mirror image of a wall, with the signs of the components of D and B along the direction of
  // the face and across it (those of the ghost-cell walls of gkyl_bc_basic).
  enum gkyl_dg_maxwell_flux_bc excision_bc = inp->excision_bc;
  bool is_excision_pec = excision_bc == GKYL_DG_MAXWELL_FLUX_BC_PEC_WALL;
  bool is_excision_wall = is_excision_pec || excision_bc == GKYL_DG_MAXWELL_FLUX_BC_SYM_WALL;
  bool is_excision_copy = excision_bc == GKYL_DG_MAXWELL_FLUX_BC_COPY;
  assert(
    excision_bc == GKYL_DG_MAXWELL_FLUX_BC_NONE ||
    (!maxwell->is_mapped &&
     (excision_bc == GKYL_DG_MAXWELL_FLUX_BC_ABSORB || is_excision_copy || is_excision_wall))
  );
  maxwell->excision_bc = excision_bc;
  for (int dir = 0; dir < cdim; ++dir) {
    int slot = DG_MAXWELL_EXCISION_SLOT + dir;
    for (int k = 0; k < maxwell->num_basis; ++k) {
      maxwell->ext_sign[slot][k] = is_excision_copy ? 1.0 : maxwell->mirror_sign[dir][k];
    }
    maxwell->ext_is_interface[slot] = is_excision_copy;
    for (int c = 0; c < 8; ++c) {
      maxwell->ext_mirror[slot][c] = is_excision_copy ? 1.0 : 0.0;
    }
    if (is_excision_wall) {
      dg_maxwell_wall_exterior(maxwell, slot, dir, is_excision_pec ? pec_sign : sym_sign);
    }
  }
  assert(!has_open || inp->held);
  maxwell->held = inp->held ? gkyl_array_acquire(inp->held) : 0;

  // Parameters and geometry of the theta-pole faces.
  gkyl_dg_gr_maxwell_inp pole_params = {
    .chi = inp->elcErrorSpeedFactor,
    .gamma = inp->mgnErrorSpeedFactor,
    .K_phi = 0.0,
    .K_psi = 0.0,
  };
  maxwell->pole_params = pole_params;
  const struct gkyl_surf_and_vol_node_arrays *pole_geom[5] = {
    inp->lapse, inp->shift, inp->h_ij, inp->h_ij_inv, inp->det_h
  };
  for (int d = 0; d < GKYL_MAX_CDIM; ++d) {
    for (int g = 0; g < 5; ++g) {
      maxwell->pole_surf[d][g] = 0;
    }
  }
  maxwell->pole_det_h_vol = 0;
  if (maxwell->has_pole) {
    for (int g = 0; g < 5; ++g) {
      assert(pole_geom[g]);
      const struct gkyl_array *surf[3] = {
        pole_geom[g]->nodal_arr_surf_x, pole_geom[g]->nodal_arr_surf_y,
        pole_geom[g]->nodal_arr_surf_z
      };
      for (int d = 0; d < cdim; ++d) {
        maxwell->pole_surf[d][g] = gkyl_array_acquire(surf[d]);
      }
    }
    maxwell->pole_det_h_vol = gkyl_array_acquire(inp->det_h->nodal_arr_vol);
  }

  maxwell->eqn.ref_count = gkyl_ref_count_init(gkyl_maxwell_free);
}

struct gkyl_dg_eqn *
gkyl_dg_maxwell_inew(const struct gkyl_dg_maxwell_inp *inp)
{
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_dg_maxwell_cu_dev_inew(inp);
  }
#endif
  struct dg_maxwell *maxwell = gkyl_malloc(sizeof(struct dg_maxwell));

  int cdim = inp->cbasis->ndim;
  int poly_order = inp->cbasis->poly_order;

  dg_maxwell_setup(maxwell, inp);

  // The position-map Jacobian (borrowed) is the per-conf-cell J of the C^0 linear position map.
  // It is required: callers without a nonuniform position map pass an identity position map's
  // Jacobian (J = 1 at every quadrature point), which keeps the kernels bit-identical to the
  // uniform-grid case.
  assert(inp->jacob_pos);
  maxwell->jacob_pos = inp->jacob_pos;
  maxwell->conf_flux_surf = gkyl_array_acquire(inp->conf_flux_surf);

  maxwell->metric_vol = inp->node_geom->vol;
  maxwell->vol_map = inp->node_geom->vol_map;
  maxwell->face_map = inp->node_geom->face_map;
  maxwell->face = dg_maxwell_faces_new(inp);

  dg_maxwell_set_kernels(maxwell, inp->cbasis->b_type, cdim, poly_order, maxwell->is_mapped);

  maxwell->eqn.flags = 0;
  GKYL_CLEAR_CU_ALLOC(maxwell->eqn.flags);
  maxwell->eqn.on_dev = &maxwell->eqn; // CPU eqn obj points to itself

  return &maxwell->eqn;
}

void
gkyl_dg_maxwell_relax_held(const struct gkyl_dg_eqn *eqn, double frac, const struct gkyl_array *em)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_dg_eqn_is_cu_dev(eqn)) {
    return gkyl_dg_maxwell_relax_held_cu(eqn, frac, em);
  }
#endif
  const struct dg_maxwell *maxwell = container_of(eqn, struct dg_maxwell, eqn);
  for (int r = 0; r < maxwell->num_relax; ++r) {
    int dir = maxwell->relax_dir[r];
    const struct gkyl_range *skin_range = &maxwell->relax_skin[r];
    int idx_ghost[GKYL_MAX_DIM];
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, skin_range);
    while (gkyl_range_iter_next(&iter)) {
      gkyl_copy_int_arr(maxwell->cdim, iter.idx, idx_ghost);
      idx_ghost[dir] += maxwell->relax_sign[r];
      dg_maxwell_relax_cell(
        maxwell, dir, frac, gkyl_array_cfetch(em, gkyl_range_idx(skin_range, iter.idx)),
        gkyl_array_fetch(maxwell->held, gkyl_range_idx(skin_range, idx_ghost))
      );
    }
  }
}

#ifndef GKYL_HAVE_CUDA

struct gkyl_dg_eqn *
gkyl_dg_maxwell_cu_dev_inew(const struct gkyl_dg_maxwell_inp *inp)
{
  assert(false);
  return 0;
}

void
dg_maxwell_prepare_faces_cu(
  double e_fact, double b_fact, const struct gkyl_dg_node_geom *node_geom, struct gkyl_array *faces
)
{
  assert(false);
}

void
gkyl_dg_maxwell_relax_held_cu(
  const struct gkyl_dg_eqn *eqn, double frac, const struct gkyl_array *em
)
{
  assert(false);
}

#endif
