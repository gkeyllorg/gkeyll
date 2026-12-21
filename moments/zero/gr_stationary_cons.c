#include <assert.h>
#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_gr_stationary_cons.h>
#include <gkyl_wv_gr_euler.h>
#include <gkyl_wv_gr_mhd.h>
#include <gkyl_wv_gr_ultra_rel_euler.h>
#include <gkyl_wv_sr_euler.h>
#include <gkyl_wv_sr_mhd.h>
#include <gkyl_wv_sr_ultra_rel_euler.h>

typedef void (*stationary_cons_eval_t)(
  const struct gkyl_gr_stationary_cons *cons, double t, const double *xn, double *fout
);

struct gkyl_gr_stationary_cons {
  struct gkyl_gr_stationary *stationary; // Stationary state.
  struct gkyl_chart_metric_ctx chart_ctx; // Chart and spacetime of the state.
  struct gkyl_wv_eqn *eqn; // Equation object.
  stationary_cons_eval_t eval_func; // Conserved state of the equation at a point.
  double flow_field; // Field along the flow of an MHD species (flow_field of the input).
};

// Fluid [rho, U^i, p] of the state (or [e, U^i]), the metric of its chart and the velocity the
// normal observers measure, at a point.
static void
stationary_cons_fluid(
  const struct gkyl_gr_stationary_cons *cons, double t, const double *xn, double *prim,
  struct gkyl_gr_metric_point *mp, double *vel
)
{
  gkyl_gr_stationary_eval_fluid(t, xn, prim, cons->stationary);
  gkyl_chart_metric_point_dirs(&cons->chart_ctx, t, xn, mp);
  gkyl_gr_metric_point_eulerian_vel(mp, &prim[1], vel);
}

static void
stationary_cons_gr_euler(
  const struct gkyl_gr_stationary_cons *cons, double t, const double *xn, double *fout
)
{
  double prim[5], vel[3];
  struct gkyl_gr_metric_point mp;
  stationary_cons_fluid(cons, t, xn, prim, &mp, vel);
  gkyl_wv_gr_euler_cons_vars(cons->eqn, &mp, prim[0], prim[4], vel, fout);
}

static void
stationary_cons_gr_ultra_rel_euler(
  const struct gkyl_gr_stationary_cons *cons, double t, const double *xn, double *fout
)
{
  double prim[5], vel[3];
  struct gkyl_gr_metric_point mp;
  stationary_cons_fluid(cons, t, xn, prim, &mp, vel);
  gkyl_wv_gr_ultra_rel_euler_cons_vars(cons->eqn, &mp, prim[0], vel, fout);
}

// The fluid of the state with the field along the flow, B^i = k alpha rho U^i, and psi = 0.
static void
stationary_cons_gr_mhd(
  const struct gkyl_gr_stationary_cons *cons, double t, const double *xn, double *fout
)
{
  double prim[5], vel[3], mag[3];
  struct gkyl_gr_metric_point mp;
  stationary_cons_fluid(cons, t, xn, prim, &mp, vel);
  for (int i = 0; i < 3; ++i) {
    mag[i] = cons->flow_field * mp.lapse * prim[0] * prim[1 + i];
  }
  gkyl_wv_gr_mhd_cons_vars(cons->eqn, &mp, prim[0], prim[4], vel, mag, 0.0, fout);
}

static void
stationary_cons_gr_maxwell(
  const struct gkyl_gr_stationary_cons *cons, double t, const double *xn, double *fout
)
{
  struct gkyl_gr_metric_point mp;
  double inv[3][3];
  gkyl_gr_stationary_eval_field(t, xn, fout, cons->stationary);
  gkyl_chart_metric_point_dirs(&cons->chart_ctx, t, xn, &mp);
  double sqrt_det = sqrt(gkyl_gr_metric_point_inv(&mp, inv));
  for (int k = 0; k < 6; ++k) {
    fout[k] = sqrt_det * fout[k];
  }
  fout[6] = 0.0;
  fout[7] = 0.0;
}

struct gkyl_gr_stationary_cons *
gkyl_gr_stationary_cons_new(const struct gkyl_gr_stationary_inp *inp, const struct gkyl_wv_eqn *eqn)
{
  struct gkyl_gr_stationary_inp inp_eqn = *inp;
  stationary_cons_eval_t eval_func = 0;
  switch (eqn->type) {
    case GKYL_EQN_GR_EULER: {
      // The base of a GR Euler object is that of its special relativistic object, which holds
      // the equation of state.
      enum gkyl_wv_sr_euler_eos eos = gkyl_wv_sr_euler_eos_type(eqn);
      assert(
        eos == WV_SR_EULER_EOS_IDEAL ||
        (eos == WV_SR_EULER_EOS_SYNGE && gkyl_wv_sr_euler_vdim(eqn) == 3)
      );
      inp_eqn.eos = eos == WV_SR_EULER_EOS_IDEAL ? GKYL_GR_STATIONARY_EOS_IDEAL :
                                                   GKYL_GR_STATIONARY_EOS_SYNGE;
      inp_eqn.gas_gamma = gkyl_wv_sr_euler_gas_gamma(eqn);
      eval_func = stationary_cons_gr_euler;
      break;
    }

    case GKYL_EQN_GR_MHD: {
      // The base of a GR MHD object is its SR MHD object, which holds the equation of state.
      enum gkyl_wv_sr_euler_eos eos = gkyl_wv_sr_mhd_eos_type(eqn);
      assert(
        eos == WV_SR_EULER_EOS_IDEAL ||
        (eos == WV_SR_EULER_EOS_SYNGE && gkyl_wv_sr_mhd_vdim(eqn) == 3)
      );
      inp_eqn.eos = eos == WV_SR_EULER_EOS_IDEAL ? GKYL_GR_STATIONARY_EOS_IDEAL :
                                                   GKYL_GR_STATIONARY_EOS_SYNGE;
      inp_eqn.gas_gamma = gkyl_wv_sr_mhd_gas_gamma(eqn);
      eval_func = stationary_cons_gr_mhd;
      break;
    }

    case GKYL_EQN_GR_ULTRA_REL_EULER:
      inp_eqn.eos = GKYL_GR_STATIONARY_EOS_ULTRA_REL;
      inp_eqn.gas_gamma = gkyl_wv_sr_ultra_rel_euler_gas_gamma(eqn);
      eval_func = stationary_cons_gr_ultra_rel_euler;
      break;

    case GKYL_EQN_GR_MAXWELL:
      eval_func = stationary_cons_gr_maxwell;
      break;

    default:
      assert(false);
      break;
  }

  struct gkyl_gr_stationary_cons *cons = gkyl_malloc(sizeof(struct gkyl_gr_stationary_cons));
  cons->stationary = gkyl_gr_stationary_new(&inp_eqn);
  cons->chart_ctx = inp->chart_ctx;
  cons->eqn = gkyl_wv_eqn_acquire(eqn);
  cons->eval_func = eval_func;
  cons->flow_field = inp->flow_field;
  return cons;
}

void
gkyl_gr_stationary_cons_eval(double t, const double *xn, double *fout, void *ctx)
{
  const struct gkyl_gr_stationary_cons *cons = ctx;
  cons->eval_func(cons, t, xn, fout);
}

void
gkyl_gr_stationary_cons_eval_excised(double t, const double *xn, double *fout, void *ctx)
{
  const struct gkyl_gr_stationary_cons *cons = ctx;
  const struct gkyl_gr_spacetime *spacetime = cons->chart_ctx.spacetime;
  double pos[3] = {0.0, 0.0, 0.0};
  for (int d = 0; d < cons->chart_ctx.ndim; ++d) {
    pos[d] = xn[d];
  }
  bool in_excision_region;
  spacetime->excision_region_func(spacetime, t, pos[0], pos[1], pos[2], &in_excision_region);
  struct gkyl_gr_metric_point mp;
  gkyl_chart_metric_point_dirs(&cons->chart_ctx, t, xn, &mp);
  if (in_excision_region && !gkyl_gr_metric_point_is_regular(&mp)) {
    for (int k = 0; k < cons->eqn->num_equations; ++k) {
      fout[k] = 0.0;
    }
  } else {
    cons->eval_func(cons, t, xn, fout);
  }
}

void
gkyl_gr_stationary_cons_release(struct gkyl_gr_stationary_cons *cons)
{
  gkyl_gr_stationary_release(cons->stationary);
  gkyl_wv_eqn_release(cons->eqn);
  gkyl_free(cons);
}
