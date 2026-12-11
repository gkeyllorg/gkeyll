#pragma once

#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_metric_records.h>
#include <gkyl_range.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_eqn_type.h>

// Input packaged as a struct
struct gkyl_dg_maxwell_inp {
  const struct gkyl_basis *cbasis; // Configuration-space basis functions.
  // Configuration-space range for indexing the face fluxes, the Jacobian and the records.
  const struct gkyl_range *crange;
  const struct gkyl_array
    *jacob_pos; // Configuration-space (position-map) Jacobian, per conf cell (required).
  // Callers without a nonuniform map pass an identity position map's Jacobian.
  enum gkyl_field_id
    field_id; // enum to determine what type of maxwell model (e.g., non-relativistic vs. relativistic).
  double lightSpeed; // Speed of light
  double elcErrorSpeedFactor; // Factor multiplying lightSpeed for div E correction
  double mgnErrorSpeedFactor; // Factor multiplying lightSpeed for div B correction
  // Modal expansions of the numerical fluxes on the lower faces of the cells
  // (gkyl_dg_maxwell_conf_flux_surf, or the GR Maxwell flux updater).
  const struct gkyl_array *conf_flux_surf;
  // Records of the geometry at the nodes (the metric at the volume nodes, and on a grid mapped by
  // mapc2p the terms of the map), on the range of the arrays crange indexes.
  const struct gkyl_dg_metric_records *records;
  bool use_gpu; // bool to determine if on GPU.
};

/**
 * Create a new Maxwell equation object. On a grid mapped by mapc2p (records of a gkyl_dg_geom) the
 * volume terms of the state, the fields times the Jacobian of the map, read the fields without the
 * Jacobian (gkyl_dg_maxwell_divide_map_jac): the input of the volume terms is those fields.
 *
 * @param inp Input parameters defined in gkyl_dg_maxwell_inp struct.
 * @return Pointer to maxwell equation object
 */
struct gkyl_dg_eqn *gkyl_dg_maxwell_inew(const struct gkyl_dg_maxwell_inp *inp);

/*
 * Create a new Maxwell equation object that lives on NV-GPU.
 *
 * @param inp Input parameters defined in gkyl_dg_maxwell_inp struct.
 * @return Pointer to maxwell equation object
 */
struct gkyl_dg_eqn *gkyl_dg_maxwell_cu_dev_inew(const struct gkyl_dg_maxwell_inp *inp);
