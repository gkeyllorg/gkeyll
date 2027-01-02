#pragma once

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_dg_gr_maxwell_surf_and_vol_nodes.h>
#include <gkyl_dg_node_geom.h>
#include <gkyl_eqn_type.h>
#include <gkyl_maxwell_frame.h>
#include <gkyl_range.h>
#include <gkyl_util.h>

// Flux boundary conditions of a face on an edge of the domain.
enum gkyl_dg_maxwell_flux_bc {
  GKYL_DG_MAXWELL_FLUX_BC_NONE = 0, // Interface flux with the ghost cell (ghost-cell BCs).
  GKYL_DG_MAXWELL_FLUX_BC_ABSORB, // Outgoing waves only: a zero field outside.
  GKYL_DG_MAXWELL_FLUX_BC_OPEN, // Outgoing waves, and the incoming waves of a held field.
  // As GKYL_DG_MAXWELL_FLUX_BC_OPEN, with a held field that gkyl_dg_maxwell_relax_held relaxes to
  // the mirror image of the boundary cells.
  GKYL_DG_MAXWELL_FLUX_BC_OPEN_RELAX,
  GKYL_DG_MAXWELL_FLUX_BC_THETA_POLE, // A theta pole of GR fields: the reflection of the field outside.
  // A perfect electrical conductor (zero tangential E, normal B): the flux between the boundary
  // cell and its image in the wall. On a mapped grid the image is the reflection of the trace of
  // the boundary cell in the frame of each node of the face; on a grid without a map it is the
  // mirror image of the boundary cell across the face.
  GKYL_DG_MAXWELL_FLUX_BC_PEC_WALL,
  // A symmetry plane (zero normal E, tangential B): the same with the signs of that wall.
  GKYL_DG_MAXWELL_FLUX_BC_SYM_WALL,
  // Copy: the flux of the interfaces between the boundary cell and its expansion repeated in the
  // exterior (the flux with the boundary cell copied into the ghost cell).
  GKYL_DG_MAXWELL_FLUX_BC_COPY
};

// Input packaged as a struct
struct gkyl_dg_maxwell_inp {
  const struct gkyl_basis *cbasis; // Configuration-space basis functions.
  // Configuration-space range for indexing the face fluxes, the Jacobian and the node geometry.
  const struct gkyl_range *crange;
  const struct gkyl_array
    *jacob_pos; // Configuration-space (position-map) Jacobian, per conf cell (required).
  // Callers without a nonuniform map pass an identity position map's Jacobian.
  enum gkyl_field_id
    field_id; // enum to determine what type of maxwell model (e.g., non-relativistic vs. relativistic).
  double lightSpeed; // Speed of light
  double elcErrorSpeedFactor; // Factor multiplying lightSpeed for div E correction
  double mgnErrorSpeedFactor; // Factor multiplying lightSpeed for div B correction
  // Modal expansions of the numerical fluxes on the lower faces of the cells, filled by
  // gkyl_dg_conf_flux_surf before the surface terms are evaluated.
  const struct gkyl_array *conf_flux_surf;
  // Geometry at the nodes (the frames of the faces, the metric at the volume nodes,
  // and on a grid mapped by mapc2p the terms of the map), on the range of the arrays crange
  // indexes.
  const struct gkyl_dg_node_geom *node_geom;
  // Riemann solver of the interfaces (GKYL_MAXWELL_FRAME_RP_DEFAULT: the Roe flux).
  enum gkyl_maxwell_frame_rp rp_type;
  double tau; // Fraction of the Roe dissipation on the interfaces (0: central, 1: upwind).
  // Flux boundary condition of each edge: [d] the lower edge of direction d, [d + cdim] the upper
  // one. Set only on the ranks whose range holds that edge of the global domain.
  enum gkyl_dg_maxwell_flux_bc bc[2 * GKYL_MAX_CDIM];
  // Flux boundary condition of the surface of the excised cells, the faces between a live cell
  // and an excised one (gkyl_dg_conf_flux_surf with a mask), with the live cell as the boundary
  // cell. GKYL_DG_MAXWELL_FLUX_BC_NONE: the interface flux with the state the excised cell holds.
  // On a grid without a map also GKYL_DG_MAXWELL_FLUX_BC_ABSORB, GKYL_DG_MAXWELL_FLUX_BC_COPY, and
  // GKYL_DG_MAXWELL_FLUX_BC_PEC_WALL or GKYL_DG_MAXWELL_FLUX_BC_SYM_WALL: the flux of the
  // interfaces with the mirror image of the boundary cell, the components of D and B along the
  // direction of the face and across it taking the signs of the wall.
  enum gkyl_dg_maxwell_flux_bc excision_bc;
  // Held field [E (3), B (3), phi, psi] read in the ghost cells of the open edges (NULL without
  // open edges), and written there by gkyl_dg_maxwell_relax_held on the
  // GKYL_DG_MAXWELL_FLUX_BC_OPEN_RELAX edges.
  struct gkyl_array *held;
  // Geometry of GR fields at the nodes of the faces and cells, read on the
  // GKYL_DG_MAXWELL_FLUX_BC_THETA_POLE edges (NULL without them): the lapse, the shift, the spatial
  // metric, its inverse and the square root of its determinant, as gkyl_surf_and_vol_node_arrays_new
  // returns them (host structs whose arrays live on the device when use_gpu is true).
  const struct gkyl_surf_and_vol_node_arrays *lapse, *shift, *h_ij, *h_ij_inv, *det_h;
  bool use_gpu; // bool to determine if on GPU.
};

/**
 * Create a new Maxwell equation object. On a grid mapped by mapc2p (node geometry of a gkyl_dg_geom) the
 * volume terms of the state, the fields times the Jacobian of the map, read the fields without the
 * Jacobian (gkyl_dg_maxwell_divide_map_jac): the input of the volume terms is those fields.
 *
 * The surface term reads the numerical fluxes stored on the faces, which gkyl_dg_conf_flux_surf
 * fills with the face-flux terms of the object. Their input is the fields times the position-map
 * Jacobian (and for GR fields the square root of the determinant of the spatial metric), or on a
 * mapped grid the fields without the Jacobian of the map.
 *
 * The flux of an interface is computed at the surface Gauss-Legendre nodes, in the frame of the
 * face at each node (the node geometry), by the Riemann solver rp_type of gkyl_maxwell_frame_face_flux:
 * the Roe flux Fhat = (F_l + F_r)/2 - tau (A^+ dq - A^- dq)/2 (the central flux for tau = 0 and
 * the upwind, exact Riemann, flux for tau = 1) or the Lax flux. Each face has a CFL rate,
 * (2p+1) smax max(1/J_l, 1/J_r)/dx, with smax the largest wave speed through the face and J the
 * position-map Jacobian of the cells along the direction of the face; a cell takes, in each
 * direction, the larger of the rates of its two faces, and the rates of the directions add. On a
 * grid mapped by mapc2p (node geometry of a gkyl_dg_geom, with p + 2 nodes per direction) the states are
 * the fields without the Jacobian of the map (gkyl_dg_maxwell_divide_map_jac), the frames of the
 * faces carry the area of the face, and the CFL rate of a face is the largest over its nodes of
 * (2p+1) s max(r_l, r_r)/dx, with s the wave speed through the node and r_l, r_r the reciprocals
 * of the traces at the node of the projections of the Jacobian of the map of the two cells. A face
 * with a flux boundary condition takes a flux between the boundary cell and an exterior state:
 * - walls of a mapped grid (perfect electrical conductor or symmetry plane): at each node, the
 *   reflection of the trace of the boundary cell in the frame of the face
 *   (gkyl_maxwell_frame_face_wall_flux), with the Riemann solver rp_type and tau of the
 *   interfaces. On the identity map this is the flux of the interface with a ghost cell that
 *   holds the mirror image of the boundary cell of the ghost-cell walls (gkyl_bc_basic), to
 *   round-off.
 * The other flux boundary conditions take the upwind flux, whatever rp_type and tau:
 * - absorbing: a zero exterior, so only the waves that leave the domain cross the face;
 * - open: the tangential E and B of the held field (the incoming waves of the held field), and
 *   the normal E, the potential phi and the normal B of the boundary cell, with no potential psi
 *   (the errors of div B that reach the boundary leave the domain). The waves are those of the
 *   vacuum: a plasma wave slower than c is partly reflected. Not with a position map.
 * - open with relaxation: as open, with a held field that gkyl_dg_maxwell_relax_held moves to the
 *   mirror image of the boundary cells.
 * - theta pole (GR fields): the reflection of the boundary cell across the face, with the theta
 *   components of D and B odd and the others even. The flux is the Lax flux of the coordinate
 *   fluxes of the two states at the surface nodes, written with the fields divided by the square
 *   root of the determinant of the spatial metric (which vanishes at the pole) and with the largest
 *   speed of the metric at the node; its rate takes that speed.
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

/**
 * Relax the held field of the GKYL_DG_MAXWELL_FLUX_BC_OPEN_RELAX edges towards the field of the
 * boundary cells: in each ghost cell beyond a boundary cell of such an edge, held <- held +
 * frac (m - held), with m the mirror image of the boundary cell. For an outflow side, with
 * frac = 1 - exp(-dt/t_relax) once per time step the held field follows the boundary cells over
 * the time t_relax: waves faster than t_relax still leave against a fixed field, while the
 * boundary does not pull the slowly changing field of the plasma that flows out back to the
 * initial one (frac = 1 gives a zero-gradient boundary for the tangential field). The held field
 * of the other edges is not changed.
 *
 * @param eqn Maxwell equation object.
 * @param frac Fraction of the difference that is removed, in [0, 1].
 * @param em Fields [E (3), B (3), phi, psi], read in the boundary cells.
 */
void gkyl_dg_maxwell_relax_held(
  const struct gkyl_dg_eqn *eqn, double frac, const struct gkyl_array *em
);

/**
 * Host-side wrapper for relaxing the held field on device.
 *
 * @param eqn Maxwell equation object.
 * @param frac Fraction of the difference that is removed.
 * @param em Fields, read in the boundary cells.
 */
void gkyl_dg_maxwell_relax_held_cu(
  const struct gkyl_dg_eqn *eqn, double frac, const struct gkyl_array *em
);
