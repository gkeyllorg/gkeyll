// Private header: not for direct use
#pragma once

#include <assert.h>

#include <gkyl_array.h>
#include <gkyl_dg_maxwell_conf_flux_surf.h>
#include <gkyl_maxwell_kernels.h>
#include <gkyl_range.h>
#include <gkyl_util.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_eqn.h>

// Largest number of configuration-space basis functions of the Maxwell kernels (3x tensor p2).
#define MAXWELL_FLUX_MAX_CONF_BASIS 27

// Flux of one interface.
typedef void (*maxwell_flux_surf_t)(
  const struct gkyl_wv_eqn *wv_eqn, const struct gkyl_wave_cell_geom *geom, double tau,
  const double *jacob_pos_l, const double *jacob_pos_r, const double *em_l, const double *em_r,
  double *GKYL_RESTRICT flux
);

// for use in kernel tables
typedef struct {
  maxwell_flux_surf_t kernels[4];
} gkyl_dg_maxwell_flux_surf_kern_list;

struct gkyl_dg_maxwell_conf_flux_surf {
  int cdim; // Configuration-space dimensions.
  int num_basis; // Number of configuration-space basis functions.
  int num_surf_basis; // Number of surface basis functions.
  struct gkyl_range conf_range; // Configuration-space range for indexing the arrays.
  double tau; // Fraction of the upwind penalty on the interfaces.

  maxwell_flux_surf_t flux_surf[3]; // Interface flux kernels by direction.

  // Acquired objects and arrays (host pointers on the host struct, device pointers on the device
  // copy; held is 0 without open edges).
  const struct gkyl_wv_eqn *wv_eqn; // Wave equation object.
  const struct gkyl_wave_geom *geom; // Wave geometry.
  const struct gkyl_array *jacob_pos; // Position-map Jacobian.
  struct gkyl_array *held; // Held field of the open edges.

  bool bc_flux[2 * GKYL_MAX_CDIM]; // Edges whose faces take a flux boundary condition.
  // Edges whose held field relaxes (GKYL_DG_MAXWELL_FLUX_BC_OPEN_RELAX): their number, and for each
  // its direction, its side (-1 lower, +1 upper) and its boundary cells (the layer of conf_range
  // next to it; the ghost cells are one index beyond along relax_dir).
  int num_relax;
  int relax_dir[2 * GKYL_MAX_CDIM];
  int relax_sign[2 * GKYL_MAX_CDIM];
  struct gkyl_range relax_skin[2 * GKYL_MAX_CDIM];
  // Exterior state of the faces of an edge, component by component: ext_mirror times the mirror
  // image of the boundary cell plus ext_held times the held field of the ghost cell.
  double ext_mirror[2 * GKYL_MAX_CDIM][8];
  double ext_held[2 * GKYL_MAX_CDIM][8];
  // Sign of each basis function under a reflection in each direction (the mirror image).
  double mirror_sign[GKYL_MAX_CDIM][MAXWELL_FLUX_MAX_CONF_BASIS];

  bool use_gpu; // Whether the updater runs on the GPU.
  uint32_t flags;
  struct gkyl_dg_maxwell_conf_flux_surf *on_dev; // pointer to itself or device data
};

/**
 * Set the members of the updater that do not depend on where it lives: the sizes, tau, the
 * exterior weights of the flux boundary conditions, the edges whose held field relaxes and the
 * reflection signs of the basis functions (host function).
 *
 * @param up Updater (host struct).
 * @param inp Input parameters.
 */
void maxwell_conf_flux_surf_setup(
  struct gkyl_dg_maxwell_conf_flux_surf *up, const struct gkyl_dg_maxwell_conf_flux_surf_inp *inp
);

// Interface flux kernel list: x-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_maxwell_flux_surf_kern_list ser_maxwell_flux_surf_x_kernels[] = {
  {NULL, maxwell_flux_surfx_1x_ser_p1, maxwell_flux_surfx_1x_ser_p2, maxwell_flux_surfx_1x_ser_p3},
  {NULL, maxwell_flux_surfx_2x_ser_p1, maxwell_flux_surfx_2x_ser_p2, maxwell_flux_surfx_2x_ser_p3},
  {NULL, maxwell_flux_surfx_3x_ser_p1, maxwell_flux_surfx_3x_ser_p2, NULL}
};

// Interface flux kernel list: y-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_maxwell_flux_surf_kern_list ser_maxwell_flux_surf_y_kernels[] = {
  {NULL, NULL, NULL, NULL},
  {NULL, maxwell_flux_surfy_2x_ser_p1, maxwell_flux_surfy_2x_ser_p2, maxwell_flux_surfy_2x_ser_p3},
  {NULL, maxwell_flux_surfy_3x_ser_p1, maxwell_flux_surfy_3x_ser_p2, NULL}
};

// Interface flux kernel list: z-direction (Serendipity basis)
GKYL_CU_D static const gkyl_dg_maxwell_flux_surf_kern_list ser_maxwell_flux_surf_z_kernels[] = {
  {NULL, NULL, NULL, NULL},
  {NULL, NULL, NULL, NULL},
  {NULL, maxwell_flux_surfz_3x_ser_p1, maxwell_flux_surfz_3x_ser_p2, NULL}
};

// Interface flux kernel list: x-direction (Tensor basis; p = 1 and 1x are the Serendipity ones)
GKYL_CU_D static const gkyl_dg_maxwell_flux_surf_kern_list tensor_maxwell_flux_surf_x_kernels[] = {
  {NULL, maxwell_flux_surfx_1x_ser_p1, maxwell_flux_surfx_1x_ser_p2, maxwell_flux_surfx_1x_ser_p3},
  {NULL, maxwell_flux_surfx_2x_ser_p1, maxwell_flux_surfx_2x_tensor_p2,
   maxwell_flux_surfx_2x_tensor_p3},
  {NULL, maxwell_flux_surfx_3x_ser_p1, maxwell_flux_surfx_3x_tensor_p2, NULL}
};

// Interface flux kernel list: y-direction (Tensor basis)
GKYL_CU_D static const gkyl_dg_maxwell_flux_surf_kern_list tensor_maxwell_flux_surf_y_kernels[] = {
  {NULL, NULL, NULL, NULL},
  {NULL, maxwell_flux_surfy_2x_ser_p1, maxwell_flux_surfy_2x_tensor_p2,
   maxwell_flux_surfy_2x_tensor_p3},
  {NULL, maxwell_flux_surfy_3x_ser_p1, maxwell_flux_surfy_3x_tensor_p2, NULL}
};

// Interface flux kernel list: z-direction (Tensor basis)
GKYL_CU_D static const gkyl_dg_maxwell_flux_surf_kern_list tensor_maxwell_flux_surf_z_kernels[] = {
  {NULL, NULL, NULL, NULL},
  {NULL, NULL, NULL, NULL},
  {NULL, maxwell_flux_surfz_3x_ser_p1, maxwell_flux_surfz_3x_tensor_p2, NULL}
};

// Set the interface flux kernels by the basis; host function called by the host constructor,
// device function called on the device copy.
GKYL_CU_D static void
maxwell_conf_flux_surf_set_kernels(
  struct gkyl_dg_maxwell_conf_flux_surf *up, enum gkyl_basis_type b_type, int poly_order
)
{
  int cdim = up->cdim;
  bool is_ser = b_type == GKYL_BASIS_MODAL_SERENDIPITY;
  assert(is_ser || b_type == GKYL_BASIS_MODAL_TENSOR);
  const gkyl_dg_maxwell_flux_surf_kern_list *flux_kernels[3] = {
    is_ser ? ser_maxwell_flux_surf_x_kernels : tensor_maxwell_flux_surf_x_kernels,
    is_ser ? ser_maxwell_flux_surf_y_kernels : tensor_maxwell_flux_surf_y_kernels,
    is_ser ? ser_maxwell_flux_surf_z_kernels : tensor_maxwell_flux_surf_z_kernels
  };
  for (int d = 0; d < 3; ++d) {
    up->flux_surf[d] = 0;
  }
  for (int d = 0; d < cdim; ++d) {
    up->flux_surf[d] = flux_kernels[d][cdim - 1].kernels[poly_order];
    assert(up->flux_surf[d]);
  }
}

// Exterior state of a boundary face of direction dir on the edge e (the index of bc_flux): the
// mirror image of the boundary cell and the held field of the ghost cell, weighted component by
// component.
GKYL_CU_DH static inline void
maxwell_conf_flux_surf_exterior(
  const struct gkyl_dg_maxwell_conf_flux_surf *up, int dir, int e, const double *em_skin,
  const double *held_ghost, double *GKYL_RESTRICT em_ext
)
{
  int nb = up->num_basis;
  for (int c = 0; c < 8; ++c) {
    double wm = up->ext_mirror[e][c], wh = up->ext_held[e][c];
    for (int k = 0; k < nb; ++k) {
      em_ext[c * nb + k] =
        wm * up->mirror_sign[dir][k] * em_skin[c * nb + k] + wh * held_ghost[c * nb + k];
    }
  }
}

// Relax the held field of the ghost cell beyond a boundary cell of direction dir towards the
// mirror image of the boundary cell: held <- held + frac (m - held), every component.
GKYL_CU_DH static inline void
maxwell_conf_flux_surf_relax_cell(
  const struct gkyl_dg_maxwell_conf_flux_surf *up, int dir, double frac, const double *em_skin,
  double *GKYL_RESTRICT held_ghost
)
{
  int nb = up->num_basis;
  for (int c = 0; c < 8; ++c) {
    for (int k = 0; k < nb; ++k) {
      double em_mirror = up->mirror_sign[dir][k] * em_skin[c * nb + k];
      held_ghost[c * nb + k] += frac * (em_mirror - held_ghost[c * nb + k]);
    }
  }
}

// Flux of the boundary face of direction dir on the edge e: the upwind flux between the boundary
// cell idx_skin and the exterior state, with idx_ghost the ghost cell beyond the face. edge_sign =
// -1 on a lower edge (the exterior is on the left; the face is the lower face of idx_skin), +1 on
// an upper edge (the face is the lower face of idx_ghost).
GKYL_CU_DH static inline void
maxwell_conf_flux_surf_boundary_face(
  const struct gkyl_dg_maxwell_conf_flux_surf *up, int dir, int e, int edge_sign,
  const int *idx_skin, const int *idx_ghost, const double *em_skin, double *GKYL_RESTRICT flux
)
{
  long loc_skin = gkyl_range_idx(&up->conf_range, idx_skin);
  long loc_ghost = gkyl_range_idx(&up->conf_range, idx_ghost);
  const double *jacob_skin = (const double *)gkyl_array_cfetch(up->jacob_pos, loc_skin);
  // The held field of the ghost cell (the boundary cell, with weight zero, when no field is held).
  const double *held_ghost = up->held ? (const double *)gkyl_array_cfetch(up->held, loc_ghost) :
                                        em_skin;

  double em_ext[8 * MAXWELL_FLUX_MAX_CONF_BASIS];
  maxwell_conf_flux_surf_exterior(up, dir, e, em_skin, held_ghost, em_ext);
  if (edge_sign < 0) {
    const struct gkyl_wave_cell_geom *geom = gkyl_wave_geom_get(up->geom, idx_skin);
    up->flux_surf[dir](up->wv_eqn, geom, 1.0, jacob_skin, jacob_skin, em_ext, em_skin, flux);
  } else {
    const struct gkyl_wave_cell_geom *geom = gkyl_wave_geom_get(up->geom, idx_ghost);
    up->flux_surf[dir](up->wv_eqn, geom, 1.0, jacob_skin, jacob_skin, em_skin, em_ext, flux);
  }
}
