/* -*- c++ -*- */

#include <assert.h>
#include <stdlib.h>
#include <string.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_mom_pkpm.h>
#include <gkyl_mom_pkpm_priv.h>
#include <gkyl_util.h>
}

__global__ static void
set_cu_ptrs(struct mom_type_pkpm *mom_pkpm, enum gkyl_mom_pkpm_set mom_set, int cdim, int poly_order)
{
  mom_pkpm->momt.kernel = mom_pkpm_choose_kernel(mom_set, cdim, poly_order);
}

struct gkyl_mom_type *
gkyl_mom_pkpm_cu_dev_inew(const struct gkyl_mom_pkpm_inp *inp)
{
  assert(inp->conf_basis->poly_order == inp->phase_basis->poly_order);

  struct mom_type_pkpm *mom_pkpm =
    (struct mom_type_pkpm *)gkyl_malloc(sizeof(struct mom_type_pkpm));

  int cdim = inp->conf_basis->ndim, pdim = inp->phase_basis->ndim;
  int poly_order = inp->conf_basis->poly_order;

  mom_pkpm->momt.cdim = cdim;
  mom_pkpm->momt.pdim = pdim;
  mom_pkpm->momt.poly_order = poly_order;
  mom_pkpm->momt.num_config = inp->conf_basis->num_basis;
  mom_pkpm->momt.num_phase = inp->phase_basis->num_basis;

  assert(
    inp->conf_basis->b_type == GKYL_BASIS_MODAL_SERENDIPITY ||
    inp->conf_basis->b_type == GKYL_BASIS_MODAL_TENSOR
  );
  mom_pkpm->momt.num_mom = mom_pkpm_num_mom(inp->mom_set);
  mom_pkpm->mass = inp->mass;
  // The device copy of the struct holds the device pointers of the velocity map; its lifetime is
  // guaranteed by acquiring the object on the host side below.
  mom_pkpm->vel_map = pkpm_vel_map_dev(inp->vel_range, inp->vel_map);

  mom_pkpm->momt.flags = 0;
  GKYL_SET_CU_ALLOC(mom_pkpm->momt.flags);
  mom_pkpm->momt.ref_count = gkyl_ref_count_init(gkyl_mom_pkpm_free);

  // copy struct to device
  struct mom_type_pkpm *mom_pkpm_cu =
    (struct mom_type_pkpm *)gkyl_cu_malloc(sizeof(struct mom_type_pkpm));
  gkyl_cu_memcpy(mom_pkpm_cu, mom_pkpm, sizeof(struct mom_type_pkpm), GKYL_CU_MEMCPY_H2D);

  set_cu_ptrs<<<1, 1>>>(mom_pkpm_cu, inp->mom_set, cdim, poly_order);

  // The host copy keeps the acquired object and the host arrays.
  mom_pkpm->vel_map = pkpm_vel_map_host(inp->vel_range, inp->vel_map);

  mom_pkpm->momt.on_dev = &mom_pkpm_cu->momt;

  return &mom_pkpm->momt;
}
