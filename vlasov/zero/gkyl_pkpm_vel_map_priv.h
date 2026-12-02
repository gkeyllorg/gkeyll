// Private header: not for direct use
#pragma once

#include <math.h>

#include <gkyl_array.h>
#include <gkyl_range.h>
#include <gkyl_util.h>
#include <gkyl_vlasov_velocity_map.h>

// The velocity map of the normalized velocity as the PKPM updaters and equation objects hold
// it: the object (acquired on the host), the range of its arrays and the two arrays the kernels
// read, the map of every velocity cell (vmap) and its Jacobian (jacob_vel; constant in a cell
// for the continuous piecewise-linear map, so the kernels read its first value). The stored
// distributions are the Jacobian times the distributions, on the computational velocity grid.
struct pkpm_vel_map {
  struct gkyl_range vel_range; // Range for indexing the arrays of the map.
  const struct gkyl_vlasov_velocity_map *vel_map; // Acquired on the host; 0 on a device copy.
  const struct gkyl_array *vmap; // Borrowed from vel_map (device pointer on a device copy).
  const struct gkyl_array *jacob_vel; // Borrowed from vel_map (device pointer on a device copy).
};

// The map as a host object holds it: the object is acquired and its arrays are borrowed.
static inline struct pkpm_vel_map
pkpm_vel_map_host(const struct gkyl_range *vel_range, const struct gkyl_vlasov_velocity_map *vel_map)
{
  return (struct pkpm_vel_map){
    .vel_range = *vel_range,
    .vel_map = gkyl_vlasov_velocity_map_acquire(vel_map),
    .vmap = vel_map->vmap,
    .jacob_vel = vel_map->jacob_vel,
  };
}

// The map as the device copy of an object holds it: device pointers and no object (the host
// copy of the object keeps the map alive).
static inline struct pkpm_vel_map
pkpm_vel_map_dev(const struct gkyl_range *vel_range, const struct gkyl_vlasov_velocity_map *vel_map)
{
  return (struct pkpm_vel_map){
    .vel_range = *vel_range,
    .vel_map = 0,
    .vmap = vel_map->vmap->on_dev,
    .jacob_vel = vel_map->jacob_vel->on_dev,
  };
}

// The host arrays of a map for the length of one call: nothing is acquired or released. (The
// host copies of the arrays, which are the arrays themselves unless the map is on a device.)
static inline struct pkpm_vel_map
pkpm_vel_map_borrow(const struct gkyl_vlasov_velocity_map *vel_map)
{
  return (struct pkpm_vel_map){
    .vel_range = vel_map->local_vel,
    .vel_map = 0,
    .vmap = vel_map->vmap_host,
    .jacob_vel = vel_map->jacob_vel_host,
  };
}

// Release the object a host copy acquired.
static inline void
pkpm_vel_map_release(const struct pkpm_vel_map *vm)
{
  gkyl_vlasov_velocity_map_release(vm->vel_map);
}

// The map of the velocity cell vel_idx.
GKYL_CU_DH static inline const double *
pkpm_vel_map_vmap(const struct pkpm_vel_map *vm, int vel_idx)
{
  return (const double *)gkyl_array_cfetch(vm->vmap, gkyl_range_idx(&vm->vel_range, &vel_idx));
}

// The Jacobian of the velocity cell vel_idx.
GKYL_CU_DH static inline const double *
pkpm_vel_map_jacob(const struct pkpm_vel_map *vm, int vel_idx)
{
  return (const double *)gkyl_array_cfetch(vm->jacob_vel, gkyl_range_idx(&vm->vel_range, &vel_idx));
}

// The largest |w| of a velocity cell and 2 over its physical width, from its (linear) map
// w = vmap[0]/sqrt(2) + sqrt(3/2) vmap[1] eta.
GKYL_CU_DH static inline void
pkpm_vel_map_cell_extent(const double *vmap, double *w_abs, double *rdw)
{
  double half_dw = 1.224744871391589 * vmap[1];
  *w_abs = fabs(0.7071067811865475 * vmap[0]) + half_dw;
  *rdw = 1.0 / half_dw;
}

// The physical ends of the velocity grid (host).
static inline void
pkpm_vel_map_bounds(const struct gkyl_vlasov_velocity_map *vel_map, double *w_lower, double *w_upper)
{
  gkyl_vlasov_velocity_map_eval_c2p(vel_map, vel_map->grid_vel.lower, w_lower);
  gkyl_vlasov_velocity_map_eval_c2p(vel_map, vel_map->grid_vel.upper, w_upper);
}
