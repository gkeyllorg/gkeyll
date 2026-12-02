#include <assert.h>
#include <stdlib.h>
#include <string.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_mom_pkpm.h>
#include <gkyl_mom_pkpm_priv.h>
#include <gkyl_util.h>

void
gkyl_mom_pkpm_free(const struct gkyl_ref_count *ref)
{
  struct gkyl_mom_type *momt = container_of(ref, struct gkyl_mom_type, ref_count);
  if (GKYL_IS_CU_ALLOC(momt->flags)) {
    gkyl_cu_free(momt->on_dev);
  }
  struct mom_type_pkpm *mom_pkpm = container_of(momt, struct mom_type_pkpm, momt);
  pkpm_vel_map_release(&mom_pkpm->vel_map);
  gkyl_free(mom_pkpm);
}

struct gkyl_mom_type *
gkyl_mom_pkpm_inew(const struct gkyl_mom_pkpm_inp *inp)
{
  assert(inp->conf_basis->poly_order == inp->phase_basis->poly_order);

#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_mom_pkpm_cu_dev_inew(inp);
  }
#endif
  struct mom_type_pkpm *mom_pkpm = gkyl_malloc(sizeof(struct mom_type_pkpm));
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
  mom_pkpm->momt.kernel = mom_pkpm_choose_kernel(inp->mom_set, cdim, poly_order);
  mom_pkpm->momt.num_mom = mom_pkpm_num_mom(inp->mom_set);

  mom_pkpm->mass = inp->mass;
  mom_pkpm->vel_map = pkpm_vel_map_host(inp->vel_range, inp->vel_map);

  mom_pkpm->momt.flags = 0;
  GKYL_CLEAR_CU_ALLOC(mom_pkpm->momt.flags);
  mom_pkpm->momt.ref_count = gkyl_ref_count_init(gkyl_mom_pkpm_free);

  mom_pkpm->momt.on_dev = &mom_pkpm->momt; // on host, self-reference

  return &mom_pkpm->momt;
}

#ifndef GKYL_HAVE_CUDA

struct gkyl_mom_type *
gkyl_mom_pkpm_cu_dev_inew(const struct gkyl_mom_pkpm_inp *inp)
{
  assert(false);
  return 0;
}

#endif
