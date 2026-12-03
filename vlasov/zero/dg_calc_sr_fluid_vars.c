#include <assert.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_calc_sr_fluid_vars.h>
#include <gkyl_dg_calc_sr_fluid_vars_priv.h>
#include <gkyl_util.h>

struct gkyl_dg_calc_sr_fluid_vars *
gkyl_dg_calc_sr_fluid_vars_inew(const struct gkyl_dg_calc_sr_fluid_vars_inp *inp)
{
  assert(inp->wv_eqn->type == GKYL_EQN_SR_EULER);
  assert(inp->cbasis->poly_order == 1);
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_dg_calc_sr_fluid_vars_cu_dev_inew(inp);
  }
#endif

  struct gkyl_dg_calc_sr_fluid_vars *up = gkyl_malloc(sizeof(*up));
  int cdim = inp->cbasis->ndim;
  up->wv_eqn = gkyl_wv_eqn_acquire(inp->wv_eqn);
  up->eos = container_of(inp->wv_eqn, struct wv_sr_euler, eqn)->eos;
  up->num_nodes = 1 << cdim;
  up->to_nodal = sr_fluid_vars_to_nodal_kernels[cdim - 1];
  up->to_modal = sr_fluid_vars_to_modal_kernels[cdim - 1];
  up->positivity = sr_fluid_vars_positivity_kernels[cdim - 1];
  up->flags = 0;
  GKYL_CLEAR_CU_ALLOC(up->flags);
  up->on_dev = up; // self-reference on host
  return up;
}

void
gkyl_dg_calc_sr_fluid_vars_advance(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(prim)) {
    return gkyl_dg_calc_sr_fluid_vars_advance_cu(up, conf_range, fluid, prim);
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    sr_fluid_vars_advance_cell(up, gkyl_array_cfetch(fluid, loc), gkyl_array_fetch(prim, loc));
  }
}

void
gkyl_dg_calc_sr_fluid_vars_em_source(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *qmem, const struct gkyl_array *omega_p_sq,
  const struct gkyl_array *fluid, const struct gkyl_array *prim, struct gkyl_array *cflrate,
  struct gkyl_array *rhs
)
{
  int nn = up->num_nodes;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    const double *qmem_d = gkyl_array_cfetch(qmem, loc);
    const double *omega_p_sq_d = gkyl_array_cfetch(omega_p_sq, loc);
    const double *fluid_d = gkyl_array_cfetch(fluid, loc);
    const double *prim_d = gkyl_array_cfetch(prim, loc);
    double *cflrate_d = gkyl_array_fetch(cflrate, loc);
    double *rhs_d = gkyl_array_fetch(rhs, loc);

    double dens[DG_CALC_SR_FLUID_VARS_MAX_NODES], force[6][DG_CALC_SR_FLUID_VARS_MAX_NODES];
    double src[4][DG_CALC_SR_FLUID_VARS_MAX_NODES], modal[DG_CALC_SR_FLUID_VARS_MAX_NODES];
    up->to_nodal(fluid_d, dens);
    for (int c = 0; c < 6; ++c) {
      up->to_nodal(&qmem_d[c * nn], force[c]);
    }
    double rate = 0.0;
    for (int n = 0; n < nn; ++n) {
      double v[3] = {prim_d[n], prim_d[nn + n], prim_d[2 * nn + n]};
      double acc[3] = {force[0][n], force[1][n], force[2][n]};
      double qB[3] = {force[3][n], force[4][n], force[5][n]};
      // force and work per unit D
      double g[3] = {
        acc[0] + v[1] * qB[2] - v[2] * qB[1], acc[1] + v[2] * qB[0] - v[0] * qB[2],
        acc[2] + v[0] * qB[1] - v[1] * qB[0]
      };
      for (int c = 0; c < 3; ++c) {
        src[c][n] = dens[n] * g[c];
      }
      src[3][n] = dens[n] * (v[0] * acc[0] + v[1] * acc[1] + v[2] * acc[2]);
      // the inertia h W of the node, from its pressure and rest-frame density D/W
      double w = 1.0 / sqrt(1.0 - (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]));
      double hm1, dh;
      sr_euler_eos_hm1_dh(&up->eos, prim_d[3 * nn + n] * w / dens[n], &hm1, &dh);
      double inertia = (1.0 + hm1) * w;
      double rate_freq =
        sqrt(omega_p_sq_d[0]) + sqrt(qB[0] * qB[0] + qB[1] * qB[1] + qB[2] * qB[2]) / inertia;
      double rate_accel =
        sqrt((g[0] * g[0] + g[1] * g[1] + g[2] * g[2]) / prim_d[4 * nn + n]) / inertia;
      rate = fmax(rate, fmax(rate_freq, rate_accel));
    }
    for (int c = 0; c < 4; ++c) {
      up->to_modal(src[c], modal);
      for (int k = 0; k < nn; ++k) {
        rhs_d[(1 + c) * nn + k] += modal[k];
      }
    }
    // The step resolves the faster of the hyperbolic terms and the source.
    cflrate_d[0] = fmax(cflrate_d[0], rate);
  }
}

void
gkyl_dg_calc_sr_fluid_vars_mass_flux(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, const struct gkyl_array *prim, struct gkyl_array *mass_flux
)
{
  int nn = up->num_nodes;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    const double *prim_d = gkyl_array_cfetch(prim, loc);
    double *flux_d = gkyl_array_fetch(mass_flux, loc);
    double dens[DG_CALC_SR_FLUID_VARS_MAX_NODES], flux[DG_CALC_SR_FLUID_VARS_MAX_NODES];
    up->to_nodal((const double *)gkyl_array_cfetch(fluid, loc), dens);
    for (int c = 0; c < 3; ++c) {
      for (int n = 0; n < nn; ++n) {
        flux[n] = dens[n] * prim_d[c * nn + n];
      }
      up->to_modal(flux, &flux_d[c * nn]);
    }
  }
}

void
gkyl_dg_calc_sr_fluid_vars_prim_out(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim_out
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(prim_out)) {
    return gkyl_dg_calc_sr_fluid_vars_prim_out_cu(up, conf_range, fluid, prim_out);
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    sr_fluid_vars_prim_out_cell(up, gkyl_array_cfetch(fluid, loc), gkyl_array_fetch(prim_out, loc));
  }
}

void
gkyl_dg_calc_sr_fluid_vars_positivity(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range, double eps,
  struct gkyl_array *fluid
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(fluid)) {
    return gkyl_dg_calc_sr_fluid_vars_positivity_cu(up, conf_range, eps, fluid);
  }
#endif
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
  if (GKYL_IS_CU_ALLOC(up->flags)) {
    gkyl_cu_free(up->on_dev);
  }
  gkyl_free(up);
}

#ifndef GKYL_HAVE_CUDA

struct gkyl_dg_calc_sr_fluid_vars *
gkyl_dg_calc_sr_fluid_vars_cu_dev_inew(const struct gkyl_dg_calc_sr_fluid_vars_inp *inp)
{
  assert(false);
  return 0;
}

void
gkyl_dg_calc_sr_fluid_vars_advance_cu(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim
)
{
  assert(false);
}

void
gkyl_dg_calc_sr_fluid_vars_prim_out_cu(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *prim_out
)
{
  assert(false);
}

void
gkyl_dg_calc_sr_fluid_vars_positivity_cu(
  const struct gkyl_dg_calc_sr_fluid_vars *up, const struct gkyl_range *conf_range, double eps,
  struct gkyl_array *fluid
)
{
  assert(false);
}

#endif
