#pragma once

// Private header, not for direct use in user code

#include <gkyl_array.h>
#include <gkyl_mom_type.h>
#include <gkyl_ref_count.h>
#include <gkyl_mom_pkpm_kernels.h>
#include <gkyl_pkpm_vel_map_priv.h>
#include <gkyl_range.h>
#include <gkyl_util.h>

struct mom_type_pkpm {
  struct gkyl_mom_type momt;
  double mass; // mass of species
  struct pkpm_vel_map vel_map; // Velocity map of the normalized velocity.
};

// The velocity map of the velocity cell of the phase-space index idx.
GKYL_CU_DH static inline const double *
mom_pkpm_vmap(const struct mom_type_pkpm *mom_pkpm, const int *idx)
{
  return pkpm_vel_map_vmap(&mom_pkpm->vel_map, idx[mom_pkpm->momt.cdim]);
}

// for use in kernel tables
typedef struct {
  momf_t kernels[3];
} gkyl_mom_pkpm_kern_list;

GKYL_CU_DH static void
kernel_mom_pkpm_constraint_1x1v_ser_p1(
  const struct gkyl_mom_type *momt, const double *xc, const double *dx, const int *idx,
  const double *f, double *out, enum gkyl_vel_edge edge
)
{
  struct mom_type_pkpm *mom_pkpm = container_of(momt, struct mom_type_pkpm, momt);

  return mom_pkpm_constraint_1x1v_ser_p1(
    xc, dx, idx, mom_pkpm_vmap(mom_pkpm, idx), mom_pkpm->mass, f, out
  );
}

GKYL_CU_DH static void
kernel_mom_pkpm_constraint_2x1v_ser_p1(
  const struct gkyl_mom_type *momt, const double *xc, const double *dx, const int *idx,
  const double *f, double *out, enum gkyl_vel_edge edge
)
{
  struct mom_type_pkpm *mom_pkpm = container_of(momt, struct mom_type_pkpm, momt);

  return mom_pkpm_constraint_2x1v_ser_p1(
    xc, dx, idx, mom_pkpm_vmap(mom_pkpm, idx), mom_pkpm->mass, f, out
  );
}

GKYL_CU_DH static void
kernel_mom_pkpm_constraint_3x1v_ser_p1(
  const struct gkyl_mom_type *momt, const double *xc, const double *dx, const int *idx,
  const double *f, double *out, enum gkyl_vel_edge edge
)
{
  struct mom_type_pkpm *mom_pkpm = container_of(momt, struct mom_type_pkpm, momt);

  return mom_pkpm_constraint_3x1v_ser_p1(
    xc, dx, idx, mom_pkpm_vmap(mom_pkpm, idx), mom_pkpm->mass, f, out
  );
}

// PKPM constraint moment kernel list (Serendipity basis)
GKYL_CU_D static const gkyl_mom_pkpm_kern_list ser_mom_pkpm_constraint_kernels[] = {
  // 1x kernels
  {NULL, kernel_mom_pkpm_constraint_1x1v_ser_p1, NULL}, // 0
  // 2x kernels
  {NULL, kernel_mom_pkpm_constraint_2x1v_ser_p1, NULL}, // 1
  // 3x kernels
  {NULL, kernel_mom_pkpm_constraint_3x1v_ser_p1, NULL} // 2
};

GKYL_CU_DH static void
kernel_mom_pkpm_update_1x1v_ser_p1(
  const struct gkyl_mom_type *momt, const double *xc, const double *dx, const int *idx,
  const double *f, double *out, enum gkyl_vel_edge edge
)
{
  struct mom_type_pkpm *mom_pkpm = container_of(momt, struct mom_type_pkpm, momt);

  return mom_pkpm_update_1x1v_ser_p1(
    xc, dx, idx, mom_pkpm_vmap(mom_pkpm, idx), mom_pkpm->mass, f, out
  );
}

GKYL_CU_DH static void
kernel_mom_pkpm_update_2x1v_ser_p1(
  const struct gkyl_mom_type *momt, const double *xc, const double *dx, const int *idx,
  const double *f, double *out, enum gkyl_vel_edge edge
)
{
  struct mom_type_pkpm *mom_pkpm = container_of(momt, struct mom_type_pkpm, momt);

  return mom_pkpm_update_2x1v_ser_p1(
    xc, dx, idx, mom_pkpm_vmap(mom_pkpm, idx), mom_pkpm->mass, f, out
  );
}

GKYL_CU_DH static void
kernel_mom_pkpm_update_3x1v_ser_p1(
  const struct gkyl_mom_type *momt, const double *xc, const double *dx, const int *idx,
  const double *f, double *out, enum gkyl_vel_edge edge
)
{
  struct mom_type_pkpm *mom_pkpm = container_of(momt, struct mom_type_pkpm, momt);

  return mom_pkpm_update_3x1v_ser_p1(
    xc, dx, idx, mom_pkpm_vmap(mom_pkpm, idx), mom_pkpm->mass, f, out
  );
}

// PKPM update moment kernel list (Serendipity basis)
GKYL_CU_D static const gkyl_mom_pkpm_kern_list ser_mom_pkpm_update_kernels[] = {
  // 1x kernels
  {NULL, kernel_mom_pkpm_update_1x1v_ser_p1, NULL}, // 0
  // 2x kernels
  {NULL, kernel_mom_pkpm_update_2x1v_ser_p1, NULL}, // 1
  // 3x kernels
  {NULL, kernel_mom_pkpm_update_3x1v_ser_p1, NULL} // 2
};

GKYL_CU_DH static void
kernel_mom_pkpm_diag_1x1v_ser_p1(
  const struct gkyl_mom_type *momt, const double *xc, const double *dx, const int *idx,
  const double *f, double *out, enum gkyl_vel_edge edge
)
{
  struct mom_type_pkpm *mom_pkpm = container_of(momt, struct mom_type_pkpm, momt);

  return mom_pkpm_diag_1x1v_ser_p1(
    xc, dx, idx, mom_pkpm_vmap(mom_pkpm, idx), mom_pkpm->mass, f, out
  );
}

GKYL_CU_DH static void
kernel_mom_pkpm_diag_2x1v_ser_p1(
  const struct gkyl_mom_type *momt, const double *xc, const double *dx, const int *idx,
  const double *f, double *out, enum gkyl_vel_edge edge
)
{
  struct mom_type_pkpm *mom_pkpm = container_of(momt, struct mom_type_pkpm, momt);

  return mom_pkpm_diag_2x1v_ser_p1(
    xc, dx, idx, mom_pkpm_vmap(mom_pkpm, idx), mom_pkpm->mass, f, out
  );
}

GKYL_CU_DH static void
kernel_mom_pkpm_diag_3x1v_ser_p1(
  const struct gkyl_mom_type *momt, const double *xc, const double *dx, const int *idx,
  const double *f, double *out, enum gkyl_vel_edge edge
)
{
  struct mom_type_pkpm *mom_pkpm = container_of(momt, struct mom_type_pkpm, momt);

  return mom_pkpm_diag_3x1v_ser_p1(
    xc, dx, idx, mom_pkpm_vmap(mom_pkpm, idx), mom_pkpm->mass, f, out
  );
}

// PKPM diagnostic kernel list (Serendipity basis)
GKYL_CU_D static const gkyl_mom_pkpm_kern_list ser_mom_pkpm_diag_kernels[] = {
  // 1x kernels
  {NULL, kernel_mom_pkpm_diag_1x1v_ser_p1, NULL}, // 0
  // 2x kernels
  {NULL, kernel_mom_pkpm_diag_2x1v_ser_p1, NULL}, // 1
  // 3x kernels
  {NULL, kernel_mom_pkpm_diag_3x1v_ser_p1, NULL} // 2
};

// Number of moments of a set of moments.
GKYL_CU_DH static inline int
mom_pkpm_num_mom(enum gkyl_mom_pkpm_set mom_set)
{
  switch (mom_set) {
    case GKYL_MOM_PKPM_CONSTRAINT:
      return 7;
    case GKYL_MOM_PKPM_UPDATE:
      return 15;
    case GKYL_MOM_PKPM_DIAG:
      return 8;
  }
  return 0;
}

// Kernel of a set of moments (p=1 serendipity and tensor are the same configuration basis).
GKYL_CU_D static momf_t
mom_pkpm_choose_kernel(enum gkyl_mom_pkpm_set mom_set, int cdim, int poly_order)
{
  switch (mom_set) {
    case GKYL_MOM_PKPM_CONSTRAINT:
      return ser_mom_pkpm_constraint_kernels[cdim - 1].kernels[poly_order];
    case GKYL_MOM_PKPM_UPDATE:
      return ser_mom_pkpm_update_kernels[cdim - 1].kernels[poly_order];
    case GKYL_MOM_PKPM_DIAG:
      return ser_mom_pkpm_diag_kernels[cdim - 1].kernels[poly_order];
  }
  return 0;
}

/**
 * Free moment object.
 *
 * @param ref Reference counter for moment to free
 */
void gkyl_mom_pkpm_free(const struct gkyl_ref_count *ref);
