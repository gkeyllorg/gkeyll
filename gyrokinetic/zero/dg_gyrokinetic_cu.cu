/* -*- c++ -*- */
#include <float.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_gyrokinetic.h>
#include <gkyl_dg_gyrokinetic_priv.h>
}

#include <cassert>

// CUDA kernel to set pointer to auxiliary fields.
// This is required because eqn object lives on device,
// and so its members cannot be modified without a full __global__ kernel on device.
__global__ static void
gkyl_gyrokinetic_set_auxfields_cu_kernel(
  const struct gkyl_dg_eqn *eqn, const struct gkyl_array *flux_surf, const struct gkyl_array *phi,
  const struct gkyl_array *apar, const struct gkyl_array *apardot
)
{
  struct dg_gyrokinetic *gyrokinetic = container_of(eqn, struct dg_gyrokinetic, eqn);
  gyrokinetic->auxfields.flux_surf = flux_surf;
  gyrokinetic->auxfields.phi = phi;
  gyrokinetic->auxfields.apar = apar;
  gyrokinetic->auxfields.apardot = apardot;
}

// Host-side wrapper for set_auxfields_cu_kernel
void
gkyl_gyrokinetic_set_auxfields_cu(
  const struct gkyl_dg_eqn *eqn, struct gkyl_dg_gyrokinetic_auxfields auxin
)
{
  gkyl_gyrokinetic_set_auxfields_cu_kernel<<<1, 1>>>(
    eqn, auxin.flux_surf->on_dev, auxin.phi->on_dev, auxin.apar->on_dev, auxin.apardot->on_dev
  );
}

// CUDA kernel to set device pointers to range object and gyrokinetic kernel function
// Doing function pointer stuff in here avoids troublesome cudaMemcpyFromSymbol
__global__ static void
dg_gyrokinetic_set_cu_dev_ptrs(
  struct dg_gyrokinetic *gyrokinetic, enum gkyl_basis_type b_type, int cv_index, int cdim, int vdim,
  int poly_order, enum gkyl_gk_collisionless_type collless_type, bool no_by, bool complete_em
)
{
  gyrokinetic->auxfields.flux_surf = 0;
  gyrokinetic->auxfields.phi = 0;
  gyrokinetic->auxfields.apar = 0;
  gyrokinetic->auxfields.apardot = 0;

  gyrokinetic->eqn.surf_term = surf;
  gyrokinetic->eqn.boundary_surf_term = boundary_surf;
  gyrokinetic->eqn.boundary_diag_term = boundary_diag;

  dg_gyrokinetic_choose_kernels(
    gyrokinetic, b_type, cv_index, cdim, poly_order, collless_type, no_by, complete_em
  );
}

struct gkyl_dg_eqn *
gkyl_dg_gyrokinetic_cu_dev_new(
  const struct gkyl_basis *cbasis, const struct gkyl_basis *pbasis,
  const struct gkyl_range *conf_range, const struct gkyl_range *phase_range, const double charge,
  const double mass, enum gkyl_gk_collisionless_type collless_type, const bool no_by,
  const bool complete_em, const struct gk_geometry *gk_geom, const struct gkyl_velocity_map *vel_map
)
{
  struct dg_gyrokinetic *gyrokinetic = (struct dg_gyrokinetic *)gkyl_malloc(sizeof(*gyrokinetic));

  int cdim = cbasis->ndim, pdim = pbasis->ndim, vdim = pdim - cdim;
  int poly_order = cbasis->poly_order;

  gyrokinetic->cdim = cdim;
  gyrokinetic->pdim = pdim;

  gyrokinetic->charge = charge;
  gyrokinetic->mass = mass;

  gyrokinetic->eqn.num_equations = 1;

  // Acquire pointers to on_dev objects so memcpy below copies those too.
  struct gk_geometry *geom_ho = gkyl_gk_geometry_acquire(gk_geom);
  struct gkyl_velocity_map *vel_map_ho = gkyl_velocity_map_acquire(vel_map);

  gyrokinetic->gk_geom = geom_ho->on_dev;
  gyrokinetic->vel_map = vel_map_ho->on_dev;

  gyrokinetic->conf_range = *conf_range;
  gyrokinetic->phase_range = *phase_range;

  gyrokinetic->eqn.flags = 0;
  GKYL_SET_CU_ALLOC(gyrokinetic->eqn.flags);
  gyrokinetic->eqn.ref_count = gkyl_ref_count_init(gkyl_gyrokinetic_free);

  // copy the host struct to device struct
  struct dg_gyrokinetic *gyrokinetic_cu =
    (struct dg_gyrokinetic *)gkyl_cu_malloc(sizeof(struct dg_gyrokinetic));
  gkyl_cu_memcpy(gyrokinetic_cu, gyrokinetic, sizeof(struct dg_gyrokinetic), GKYL_CU_MEMCPY_H2D);

  dg_gyrokinetic_set_cu_dev_ptrs<<<1, 1>>>(
    gyrokinetic_cu, cbasis->b_type, cv_index[cdim].vdim[vdim], cdim, vdim, poly_order,
    collless_type, no_by, complete_em
  );

  // set parent on_dev pointer
  gyrokinetic->eqn.on_dev = &gyrokinetic_cu->eqn;

  // Updater should store host pointers.
  gyrokinetic->gk_geom = geom_ho;
  gyrokinetic->vel_map = vel_map_ho;

  return &gyrokinetic->eqn;
}