// Private header: not for direct use
#pragma once

#include <gkyl_array.h>
#include <gkyl_dg_conf_nodal.h>
#include <gkyl_dg_conf_nodal_kernels.h>
#include <gkyl_range.h>
#include <gkyl_util.h>

typedef void (*dg_conf_nodal_kern_t)(const double *in, double *GKYL_RESTRICT out);

// for use in kernel tables
typedef struct {
  dg_conf_nodal_kern_t kernels[3];
} gkyl_dg_conf_nodal_kern_list;

// Configuration-space kernels (p=1 serendipity), by cdim.
GKYL_CU_D static const gkyl_dg_conf_nodal_kern_list dg_conf_nodal_conf_to_nodal_kernels = {
  dg_conf_nodal_conf_to_nodal_1x_ser_p1, dg_conf_nodal_conf_to_nodal_2x_ser_p1,
  dg_conf_nodal_conf_to_nodal_3x_ser_p1
};

GKYL_CU_D static const gkyl_dg_conf_nodal_kern_list dg_conf_nodal_conf_to_modal_kernels = {
  dg_conf_nodal_conf_to_modal_1x_ser_p1, dg_conf_nodal_conf_to_modal_2x_ser_p1,
  dg_conf_nodal_conf_to_modal_3x_ser_p1
};

// Phase-space kernels (serendipity hybrid basis), by cdim and then by vdim.
GKYL_CU_D static const gkyl_dg_conf_nodal_kern_list dg_conf_nodal_phase_to_nodal_kernels[] = {
  // 1x kernels
  {dg_conf_nodal_phase_to_nodal_1x1v_serhyb_p1, NULL, NULL}, // 0
  // 2x kernels
  {dg_conf_nodal_phase_to_nodal_2x1v_serhyb_p1, NULL, NULL}, // 1
  // 3x kernels
  {dg_conf_nodal_phase_to_nodal_3x1v_serhyb_p1, NULL, NULL} // 2
};

GKYL_CU_D static const gkyl_dg_conf_nodal_kern_list dg_conf_nodal_phase_to_modal_kernels[] = {
  // 1x kernels
  {dg_conf_nodal_phase_to_modal_accumulate_1x1v_serhyb_p1, NULL, NULL}, // 0
  // 2x kernels
  {dg_conf_nodal_phase_to_modal_accumulate_2x1v_serhyb_p1, NULL, NULL}, // 1
  // 3x kernels
  {dg_conf_nodal_phase_to_modal_accumulate_3x1v_serhyb_p1, NULL, NULL} // 2
};

// The conversions of the updater.
enum dg_conf_nodal_op {
  DG_CONF_NODAL_CONF_TO_NODAL,
  DG_CONF_NODAL_CONF_TO_MODAL,
  DG_CONF_NODAL_PHASE_TO_NODAL,
  DG_CONF_NODAL_PHASE_TO_MODAL
};

struct gkyl_dg_conf_nodal {
  int cdim; // configuration-space dimension
  int vdim; // velocity-space dimension (0 without a phase basis)
  int num_conf_basis; // number of configuration-space basis functions (and of nodes)
  int num_phase_basis; // number of phase-space basis functions (0 without a phase basis)
  dg_conf_nodal_kern_t conf_to_nodal; // configuration-space expansion to node values
  dg_conf_nodal_kern_t conf_to_modal; // configuration-space node values to expansion
  dg_conf_nodal_kern_t phase_to_nodal; // phase-space expansion to the nodal form
  dg_conf_nodal_kern_t phase_to_modal; // accumulate the nodal form onto a phase-space expansion

  uint32_t flags;
  struct gkyl_dg_conf_nodal *on_dev; // pointer to itself or device data
};

// Kernel and number of values per expansion of a conversion.
GKYL_CU_DH static inline dg_conf_nodal_kern_t
dg_conf_nodal_op_kernel(const struct gkyl_dg_conf_nodal *up, enum dg_conf_nodal_op op)
{
  switch (op) {
    case DG_CONF_NODAL_CONF_TO_NODAL:
      return up->conf_to_nodal;
    case DG_CONF_NODAL_CONF_TO_MODAL:
      return up->conf_to_modal;
    case DG_CONF_NODAL_PHASE_TO_NODAL:
      return up->phase_to_nodal;
    case DG_CONF_NODAL_PHASE_TO_MODAL:
      return up->phase_to_modal;
  }
  return 0;
}

GKYL_CU_DH static inline int
dg_conf_nodal_op_num_basis(const struct gkyl_dg_conf_nodal *up, enum dg_conf_nodal_op op)
{
  return (op == DG_CONF_NODAL_CONF_TO_NODAL || op == DG_CONF_NODAL_CONF_TO_MODAL) ?
           up->num_conf_basis :
           up->num_phase_basis;
}

// Largest numbers of nodes of a configuration cell and of functions of a phase-space basis (the
// hybrid basis with one velocity dimension in 3x).
#define DG_CONF_NODAL_MAX_NODES 8
#define DG_CONF_NODAL_MAX_PHASE_BASIS 24

// Mean over the nodes of a cell of a factor given there, and its differences from the mean
// (zero at every node when the factor is the same at every node).
GKYL_CU_DH static inline double
dg_conf_nodal_factor_mean(int num_nodes, const double *factor, double *GKYL_RESTRICT diff)
{
  double mean = 0.0;
  for (int n = 0; n < num_nodes; ++n) {
    mean += factor[n];
  }
  mean *= 1.0 / num_nodes;
  for (int n = 0; n < num_nodes; ++n) {
    diff[n] = factor[n] - mean;
  }
  return mean;
}

// A configuration-space expansion scaled by a factor at the nodes, from the mean of the factor
// and its differences from the mean: the expansion times the mean plus the expansion of the node
// values times the differences. fout may be fin.
GKYL_CU_DH static inline void
dg_conf_nodal_conf_scale_block(
  const struct gkyl_dg_conf_nodal *up, double mean, const double *diff, const double *fin,
  double *fout
)
{
  double nodal[DG_CONF_NODAL_MAX_NODES], vary[DG_CONF_NODAL_MAX_NODES];
  up->conf_to_nodal(fin, nodal);
  for (int n = 0; n < up->num_conf_basis; ++n) {
    nodal[n] *= diff[n];
  }
  up->conf_to_modal(nodal, vary);
  for (int k = 0; k < up->num_conf_basis; ++k) {
    fout[k] = mean * fin[k] + vary[k];
  }
}

// The same for a phase-space expansion and a factor at the configuration-space nodes.
GKYL_CU_DH static inline void
dg_conf_nodal_phase_scale_block(
  const struct gkyl_dg_conf_nodal *up, double mean, const double *diff, const double *fin,
  double *fout
)
{
  double nodal[DG_CONF_NODAL_MAX_PHASE_BASIS];
  int num_vel_basis = up->num_phase_basis / up->num_conf_basis;
  up->phase_to_nodal(fin, nodal);
  for (int n = 0; n < up->num_conf_basis; ++n) {
    for (int j = 0; j < num_vel_basis; ++j) {
      nodal[n * num_vel_basis + j] *= diff[n];
    }
  }
  for (int k = 0; k < up->num_phase_basis; ++k) {
    fout[k] = mean * fin[k];
  }
  up->phase_to_modal(nodal, fout);
}

// Set the kernels of the updater (the device copy sets its own in a device kernel).
GKYL_CU_D static void
dg_conf_nodal_choose_kernels(struct gkyl_dg_conf_nodal *up)
{
  up->conf_to_nodal = dg_conf_nodal_conf_to_nodal_kernels.kernels[up->cdim - 1];
  up->conf_to_modal = dg_conf_nodal_conf_to_modal_kernels.kernels[up->cdim - 1];
  up->phase_to_nodal = 0;
  up->phase_to_modal = 0;
  if (up->vdim > 0) {
    up->phase_to_nodal = dg_conf_nodal_phase_to_nodal_kernels[up->cdim - 1].kernels[up->vdim - 1];
    up->phase_to_modal = dg_conf_nodal_phase_to_modal_kernels[up->cdim - 1].kernels[up->vdim - 1];
  }
}

/**
 * Sizes and host kernels of the updater (shared by the host and device constructors).
 *
 * @param up Updater to fill.
 * @param inp Input parameters.
 */
void dg_conf_nodal_setup(struct gkyl_dg_conf_nodal *up, const struct gkyl_dg_conf_nodal_inp *inp);

/**
 * Apply a conversion to every block of every cell of the range, on the device.
 *
 * @param up Updater.
 * @param op Conversion to apply.
 * @param range Range of the cells.
 * @param fin Input array (on the device).
 * @param fout Output array (on the device).
 */
void dg_conf_nodal_apply_cu(
  const struct gkyl_dg_conf_nodal *up, enum dg_conf_nodal_op op, const struct gkyl_range *range,
  const struct gkyl_array *fin, struct gkyl_array *fout
);

/**
 * Scale configuration-space expansions by a factor at the nodes, on the device. See
 * gkyl_dg_conf_nodal_conf_scale for documentation.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param factor Factor at the nodes (on the device).
 * @param fin Input array (on the device).
 * @param fout Output array (on the device).
 */
void dg_conf_nodal_conf_scale_cu(
  const struct gkyl_dg_conf_nodal *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *factor, const struct gkyl_array *fin, struct gkyl_array *fout
);

/**
 * Scale phase-space expansions by a factor at the configuration-space nodes, on the device. See
 * gkyl_dg_conf_nodal_phase_scale for documentation.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param phase_range Phase-space range.
 * @param factor Factor at the configuration-space nodes (on the device).
 * @param fin Input array (on the device).
 * @param fout Output array (on the device).
 */
void dg_conf_nodal_phase_scale_cu(
  const struct gkyl_dg_conf_nodal *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *phase_range, const struct gkyl_array *factor,
  const struct gkyl_array *fin, struct gkyl_array *fout
);
