#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_range.h>

// Object type
typedef struct gkyl_bc_maxwell_open gkyl_bc_maxwell_open;

// Input packaged as a struct
struct gkyl_bc_maxwell_open_inp {
  int dir; // Direction of the boundary.
  enum gkyl_edge_loc edge; // Lower or upper edge.
  const struct gkyl_basis *basis; // Basis functions (those on the device for a device updater).
  const struct gkyl_range *ghost_range; // Ghost cells of the boundary (one layer).
  double light_speed; // Speed of light.
  // Held field [E (3), B (3), phi, psi], read in the ghost cells; its pointer is kept.
  const struct gkyl_array *held;
  bool use_gpu; // bool to determine if on GPU.
};

/**
 * Create an updater for the open (characteristic) boundary of Maxwell's equations: waves leave
 * through it, and the waves that enter are those of a held field. It serves as the inflow
 * boundary of an open system, where the held field is the upstream one, and lets structures
 * leave through an outflow boundary, where the held field is only a reference state. The DG
 * Maxwell solver takes the average of the two sides of a face, so the ghost cells are filled
 * with the state whose average with the boundary cell is the upwind state of the face: the
 * outgoing wave of the boundary cell and the incoming wave of the held field. With the outward
 * normal along direction d = dir (sign s = +1 at the upper edge, -1 at the lower one) and the
 * cyclic directions (d, a, b), the waves E_a +/- c B_b and E_b -/+ c B_a travel along +/- d, and
 *
 *   E_a = E_a^h + s c (B_b^m - B_b^h),   B_b = B_b^h + (s/c) (E_a^m - E_a^h),
 *   E_b = E_b^h - s c (B_a^m - B_a^h),   B_a = B_a^h - (s/c) (E_b^m - E_b^h),
 *
 * with h the held field and m the mirror image of the boundary cell. The normal components and
 * the correction potentials are the mirror image of the boundary cell (zero gradient). Waves
 * leave through the boundary, and the tangential B relaxes to the held one: a boundary cell with
 * less flux than the held field draws flux in, and in a steady state with the electric field E
 * at the boundary its tangential B differs from the held one by E/c. The held field does not
 * depend on time (the initial condition). The waves are those of the vacuum: a plasma wave
 * slower than c is partly reflected, and a field that is not a wave leaving along the normal
 * (the electric field of a plasma flowing out with a magnetic field across the flow) is partly
 * replaced by the held one.
 *
 * @param inp Input parameters defined in gkyl_bc_maxwell_open_inp struct.
 * @return New updater pointer.
 */
struct gkyl_bc_maxwell_open *gkyl_bc_maxwell_open_inew(const struct gkyl_bc_maxwell_open_inp *inp);

/**
 * Fill the ghost cells of the boundary.
 *
 * @param up Updater.
 * @param em Field [E (3), B (3), phi, psi]: read in the boundary cells, written in the ghost
 *   cells.
 */
void gkyl_bc_maxwell_open_advance(const struct gkyl_bc_maxwell_open *up, struct gkyl_array *em);

/**
 * Delete updater.
 *
 * @param up Updater to delete.
 */
void gkyl_bc_maxwell_open_release(struct gkyl_bc_maxwell_open *up);
