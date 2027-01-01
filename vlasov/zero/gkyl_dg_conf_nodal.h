#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_range.h>

// Object type
typedef struct gkyl_dg_conf_nodal gkyl_dg_conf_nodal;

// Input packaged as a struct
struct gkyl_dg_conf_nodal_inp {
  const struct gkyl_basis *conf_basis; // Configuration-space basis functions (p=1 serendipity).
  const struct gkyl_basis *
    phase_basis; // Phase-space basis (p=1 serendipity hybrid), NULL for configuration arrays only.
  bool use_gpu; // bool to determine if on GPU.
};

/**
 * Create an updater that converts DG expansions to and from a form that is nodal in
 * configuration space and modal in velocity space, for operators that act in velocity space
 * alone at each configuration-space node (collisions).
 *
 * The configuration basis is p=1 and the nodes are its 2^cdim interior Gauss-Legendre points
 * x_d = -+1/sqrt(3), in the row-major order of gkyl_range (the last direction fastest): node
 * q = sum_d i_d 2^(cdim-1-d), with i_d = 0 (1) at the lower (upper) ordinate of direction d.
 * This is the order of the quadrature nodes of the projection updaters and of the nodes of every
 * kernel and updater that stores values per configuration node.
 *
 * A configuration-space expansion becomes its 2^cdim node values. A phase-space expansion, in a
 * basis that is the tensor product of the configuration basis and a velocity basis of NV
 * functions (the serendipity hybrid basis), becomes fnodal[q*NV + j]: the velocity mode j at
 * node q, so each node holds a contiguous velocity-space expansion. Nodal arrays have the same
 * number of components as the modal ones, and arrays with several expansions per cell (blocks)
 * are converted block by block.
 *
 * At p=1 the weak product (or division) of configuration-space expansions has the pointwise
 * product (or quotient) of their node values, so operators with configuration-dependent
 * coefficients can be applied node by node.
 *
 * @param inp Input parameters defined in gkyl_dg_conf_nodal_inp struct.
 * @return New updater pointer.
 */
struct gkyl_dg_conf_nodal *gkyl_dg_conf_nodal_inew(const struct gkyl_dg_conf_nodal_inp *inp);

/**
 * Create the updater on NV-GPU: it converts arrays on the device, and arrays on the host as the
 * host updater does. See the inew method for documentation.
 *
 * @param inp Input parameters defined in gkyl_dg_conf_nodal_inp struct.
 * @return New updater pointer.
 */
struct gkyl_dg_conf_nodal *gkyl_dg_conf_nodal_cu_dev_inew(const struct gkyl_dg_conf_nodal_inp *inp);

/**
 * Convert configuration-space expansions to their node values.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param fmodal Input expansions (any number of blocks).
 * @param fnodal Output node values.
 */
void gkyl_dg_conf_nodal_conf_to_nodal(
  const struct gkyl_dg_conf_nodal *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fmodal, struct gkyl_array *fnodal
);

/**
 * Convert configuration-space node values to expansions.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param fnodal Input node values (any number of blocks).
 * @param fmodal Output expansions.
 */
void gkyl_dg_conf_nodal_conf_to_modal(
  const struct gkyl_dg_conf_nodal *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fnodal, struct gkyl_array *fmodal
);

/**
 * Convert phase-space expansions to the configuration-nodal, velocity-modal form.
 *
 * @param up Updater.
 * @param phase_range Phase-space range.
 * @param fmodal Input expansions (any number of blocks).
 * @param fnodal Output nodal form.
 */
void gkyl_dg_conf_nodal_phase_to_nodal(
  const struct gkyl_dg_conf_nodal *up, const struct gkyl_range *phase_range,
  const struct gkyl_array *fmodal, struct gkyl_array *fnodal
);

/**
 * Accumulate the expansions of a configuration-nodal, velocity-modal array onto phase-space
 * expansions.
 *
 * @param up Updater.
 * @param phase_range Phase-space range.
 * @param fnodal Input nodal form (any number of blocks).
 * @param fmodal Expansions to increment.
 */
void gkyl_dg_conf_nodal_phase_to_modal_accumulate(
  const struct gkyl_dg_conf_nodal *up, const struct gkyl_range *phase_range,
  const struct gkyl_array *fnodal, struct gkyl_array *fmodal
);

/**
 * Scale configuration-space expansions by a factor given at the nodes of each cell: the output
 * is the expansion whose node values are those of the input times the factor there (the weak
 * product with the expansion through the node values of the factor). It is computed as the
 * input times the mean of the factor over the nodes plus the expansion of the node values times
 * the differences of the factor from its mean, so that in a cell where the factor is the same at
 * every node every coefficient is multiplied by that value.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range (a sub-range of the range of the factor).
 * @param factor Factor at the nodes (as many values per cell as the basis has functions).
 * @param fin Input expansions (any number of blocks).
 * @param fout Output expansions (may be the input array).
 */
void gkyl_dg_conf_nodal_conf_scale(
  const struct gkyl_dg_conf_nodal *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *factor, const struct gkyl_array *fin, struct gkyl_array *fout
);

/**
 * Scale phase-space expansions by a factor given at the configuration-space nodes of each cell:
 * the output is the expansion whose velocity-space expansion at each node is that of the input
 * times the factor there, computed as gkyl_dg_conf_nodal_conf_scale computes it.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range (a sub-range of the range of the factor) whose
 *   cells are those of the phase-space range.
 * @param phase_range Phase-space range.
 * @param factor Factor at the configuration-space nodes.
 * @param fin Input expansions (any number of blocks).
 * @param fout Output expansions (may be the input array).
 */
void gkyl_dg_conf_nodal_phase_scale(
  const struct gkyl_dg_conf_nodal *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *phase_range, const struct gkyl_array *factor,
  const struct gkyl_array *fin, struct gkyl_array *fout
);

/**
 * Delete updater.
 *
 * @param up Updater to delete.
 */
void gkyl_dg_conf_nodal_release(struct gkyl_dg_conf_nodal *up);
