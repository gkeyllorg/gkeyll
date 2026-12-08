#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_range.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_eqn.h>

// Object type
typedef struct gkyl_dg_calc_sr_ultra_rel_fluid_vars gkyl_dg_calc_sr_ultra_rel_fluid_vars;

// Input packaged as a struct
struct gkyl_dg_calc_sr_ultra_rel_fluid_vars_inp {
  // Ultra-relativistic SR Euler wave equation object (its adiabatic index).
  const struct gkyl_wv_eqn *wv_eqn;
  const struct gkyl_basis *cbasis; // Configuration-space basis functions (polynomial order 1).
  // Geometry of the cells, whose face frames the characteristic limiter rotates to (NULL without
  // gkyl_dg_calc_sr_ultra_rel_fluid_vars_limiter).
  const struct gkyl_wave_geom *geom;
  // Factor of the differences of the neighboring cell averages in the characteristic limiter
  // (0: 1/sqrt(3)).
  double limiter_fac;
  bool use_gpu; // bool to determine if on GPU.
};

/**
 * Create an updater for the variables of the special relativistic Euler equations of an
 * ultra-relativistic gas at polynomial order 1, in the state [E, S_x, S_y, S_z]
 * (gkyl_wv_sr_ultra_rel_euler.h): the primitive variables at the 2^cdim interior Gauss-Legendre
 * nodes of each cell (the node order of gkyl_dg_conf_nodal), their expansions for output, the
 * characteristic slope limiter and the vertex positivity limiter. Every node takes one primitive
 * recovery from its own node value of the state.
 *
 * @param inp Input parameters defined in gkyl_dg_calc_sr_ultra_rel_fluid_vars_inp struct.
 * @return New updater pointer.
 */
struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *gkyl_dg_calc_sr_ultra_rel_fluid_vars_inew(
  const struct gkyl_dg_calc_sr_ultra_rel_fluid_vars_inp *inp
);

/**
 * Primitive variables at the interior Gauss-Legendre nodes, as the volume term of the equation
 * object takes them: five blocks of 2^cdim node values, [v_x, v_y, v_z, p, 1/W^2], with v the
 * velocity, p the pressure and W the Lorentz factor.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param fluid Input state [E, S_x, S_y, S_z] (admissible at the nodes).
 * @param prim Output node primitive variables (5*2^cdim components).
 */
void gkyl_dg_calc_sr_ultra_rel_fluid_vars_advance(
  const struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim
);

/**
 * Primitive variables for output: the expansions [e, v_x, v_y, v_z] that take the recovered
 * values at the interior Gauss-Legendre nodes, with e the rest-frame energy density.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param fluid Input state [E, S_x, S_y, S_z] (admissible at the nodes).
 * @param prim_out Output expansions (4 blocks).
 */
void gkyl_dg_calc_sr_ultra_rel_fluid_vars_prim_out(
  const struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim_out
);

/**
 * Vertex positivity limiter of the state (Zhang & Shu 2010): in every cell all slopes are scaled
 * so that q = E - |S| stays above eps times its value at the cell average at every vertex. q is
 * concave and the p = 1 expansion multilinear, so the minimum of q over the cell is at its
 * vertices, and the state is admissible (positive pressure, |v| < 1) at every point of the cell,
 * the Gauss-Legendre nodes included. The cell averages are untouched; a cell whose average is
 * itself inadmissible is left as is.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param eps Relative floor of the vertex q.
 * @param fluid In/out state [E, S_x, S_y, S_z].
 */
void gkyl_dg_calc_sr_ultra_rel_fluid_vars_positivity(
  const struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up, const struct gkyl_range *conf_range,
  double eps, struct gkyl_array *fluid
);

/**
 * Characteristic slope limiter (Cockburn & Shu 1998), direction by direction: the slope of a cell
 * and limiter_fac times the differences of its cell average with those of its two neighbors are
 * decomposed, in the frame of the face normal, on the eigenvectors of the flux Jacobian at the
 * primitive variables of the cell average (those of the Roe waves of two equal states): the two
 * acoustic waves by their amplitudes and the shear wave by the changes of the two tangential
 * velocities at fixed energy density and normal velocity. Each amplitude is limited by minmod,
 * and the cell loses the eigenvectors times the removed amplitudes; the mixed coefficient loses
 * the same fraction of its amplitudes. The cell averages are untouched, and a cell in which no
 * amplitude is limited keeps its coefficients exactly.
 *
 * @param up Updater (created with a geometry).
 * @param conf_range Configuration-space range: every cell of it and its neighbors hold
 *   admissible cell averages.
 * @param fluid In/out state [E, S_x, S_y, S_z].
 */
void gkyl_dg_calc_sr_ultra_rel_fluid_vars_limiter(
  const struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up, const struct gkyl_range *conf_range,
  struct gkyl_array *fluid
);

/**
 * Delete the updater.
 *
 * @param up Updater to delete.
 */
void gkyl_dg_calc_sr_ultra_rel_fluid_vars_release(struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up);
