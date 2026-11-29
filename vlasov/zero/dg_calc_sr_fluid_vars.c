#include <assert.h>

#include <gkyl_alloc.h>
#include <gkyl_dg_calc_sr_fluid_vars.h>
#include <gkyl_dg_calc_sr_fluid_vars_priv.h>
#include <gkyl_util.h>

struct gkyl_dg_calc_sr_fluid_vars *
gkyl_dg_calc_sr_fluid_vars_inew(const struct gkyl_dg_calc_sr_fluid_vars_inp *inp)
{
  // The recovery reads the equation-of-state tables of the host, so there is no device version.
  assert(!inp->use_gpu);
  assert(inp->wv_eqn->type == GKYL_EQN_SR_EULER);
  assert(inp->cbasis->poly_order == 1);

  struct gkyl_dg_calc_sr_fluid_vars *up = gkyl_malloc(sizeof(*up));
  int cdim = inp->cbasis->ndim;
  up->wv_eqn = gkyl_wv_eqn_acquire(inp->wv_eqn);
  up->eos = container_of(inp->wv_eqn, struct wv_sr_euler, eqn)->eos;
  up->num_nodes = 1 << cdim;
  up->to_nodal = sr_fluid_vars_to_nodal_kernels[cdim - 1];
  up->to_modal = sr_fluid_vars_to_modal_kernels[cdim - 1];
  up->positivity = sr_fluid_vars_positivity_kernels[cdim - 1];
  return up;
}

void
gkyl_dg_calc_sr_fluid_vars_advance(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim
)
{
  int nn = up->num_nodes;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    double qnodal[5 * DG_CALC_SR_FLUID_VARS_MAX_NODES];
    struct sr_euler_prim pn[DG_CALC_SR_FLUID_VARS_MAX_NODES];
    sr_fluid_vars_cell_prim(up, (const double *)gkyl_array_cfetch(fluid, loc), qnodal, pn);

    double *prim_d = (double *)gkyl_array_fetch(prim, loc);
    for (int n = 0; n < nn; ++n) {
      double winv = 1.0 / pn[n].w;
      prim_d[n] = pn[n].u[0] * winv;
      prim_d[nn + n] = pn[n].u[1] * winv;
      prim_d[2 * nn + n] = pn[n].u[2] * winv;
      prim_d[3 * nn + n] = pn[n].rho * pn[n].theta;
      prim_d[4 * nn + n] = pn[n].cs2;
    }
  }
}

void
gkyl_dg_calc_sr_fluid_vars_prim_out(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim_out
)
{
  int nn = up->num_nodes;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    double qnodal[5 * DG_CALC_SR_FLUID_VARS_MAX_NODES];
    struct sr_euler_prim pn[DG_CALC_SR_FLUID_VARS_MAX_NODES];
    sr_fluid_vars_cell_prim(up, (const double *)gkyl_array_cfetch(fluid, loc), qnodal, pn);

    // Node values of [rho, v_x, v_y, v_z, p], then their expansions.
    double vnodal[5 * DG_CALC_SR_FLUID_VARS_MAX_NODES];
    for (int n = 0; n < nn; ++n) {
      double winv = 1.0 / pn[n].w;
      vnodal[n] = pn[n].rho;
      vnodal[nn + n] = pn[n].u[0] * winv;
      vnodal[2 * nn + n] = pn[n].u[1] * winv;
      vnodal[3 * nn + n] = pn[n].u[2] * winv;
      vnodal[4 * nn + n] = pn[n].rho * pn[n].theta;
    }
    double *prim_out_d = (double *)gkyl_array_fetch(prim_out, loc);
    for (int m = 0; m < 5; ++m) {
      up->to_modal(&vnodal[m * nn], &prim_out_d[m * nn]);
    }
  }
}

void
gkyl_dg_calc_sr_fluid_vars_positivity(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range, double eps,
  struct gkyl_array *fluid
)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    up->positivity(eps, (double *)gkyl_array_fetch(fluid, loc));
  }
}

void
gkyl_dg_calc_sr_fluid_vars_release(struct gkyl_dg_calc_sr_fluid_vars *up)
{
  gkyl_wv_eqn_release(up->wv_eqn);
  gkyl_free(up);
}
