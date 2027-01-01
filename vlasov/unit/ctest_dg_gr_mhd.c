// Tests of the DG equation object of the GR ideal MHD equations (gkyl_dg_gr_mhd) and of its
// interface fluxes, with the GLM correction: with the identity metric the volume term, the
// interface fluxes and the CFL rates of the faces are those of the special relativistic object
// (gkyl_dg_sr_mhd), for every solver. On a Kerr spacetime in Kerr-Schild
// coordinates the volume term is the quadrature of the flux in the coordinates (written here from
// the 3+1 stress of the gas and of the field) and of the source of the finite-volume solver plus
// the pressure factor of the node geometry times J (p + b^2/2); the interface flux of two equal states
// per unit sqrt(gamma) is their flux in the coordinates; the two cells of a face take opposite
// increments; a gas at rest with a uniform pressure keeps its momentum but for the rest of its
// source; inside the horizon of a Schwarzschild hole the upwind solvers take the flux of the
// upper state; and a wall lets no rest mass, no energy at infinity, no tangential momentum and (but
// for the GLM waves) no field through. The characteristic limiter with the identity metric is that
// of the special relativistic object; on the Kerr spacetime it keeps a state linear in the
// coordinates after the division by sqrt(gamma) (with the field along the legs of the frames of
// the nodes) and the cell averages. With excised cells, their surface takes the flux of an edge with
// the same condition, they take no damping of psi and no part in the speed c_h, and the limiter
// takes for them the state of that condition (at a wall with the normal field reversed too).
#include <acutest.h>

#include <float.h>
#include <math.h>
#include <stdint.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_array_mask.h>
#include <gkyl_dg_calc_gr_fluid_vars.h>
#include <gkyl_dg_calc_gr_fluid_vars_priv.h>
#include <gkyl_dg_conf_flux_surf.h>
#include <gkyl_dg_fluid_limiter.h>
#include <gkyl_dg_fluid_limiter_priv.h>
#include <gkyl_dg_gr_mhd.h>
#include <gkyl_dg_gr_mhd_priv.h>
#include <gkyl_dg_node_geom.h>
#include <gkyl_dg_calc_mhd_vars.h>
#include <gkyl_dg_sr_mhd.h>
#include <gkyl_gr_blackhole.h>
#include <gkyl_gr_mhd_source_priv.h>
#include <gkyl_gr_minkowski.h>
#include <gkyl_gr_spacetime_eval.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_vlasov_position_map.h>
#include <gkyl_wv_gr_mhd.h>
#include <gkyl_wv_gr_mhd_priv.h>
#include <gkyl_wv_sr_mhd.h>

// The Riemann solvers of GR MHD and those of SR MHD, in the same order: an index rp names the same
// solver in both.
static const enum gkyl_wv_gr_mhd_rp gr_mhd_rps[3] = {
  WV_GR_MHD_RP_HLLD, WV_GR_MHD_RP_HLL, WV_GR_MHD_RP_LAX
};
static const enum gkyl_wv_sr_mhd_rp sr_mhd_rps[3] = {
  WV_SR_MHD_RP_HLLD, WV_SR_MHD_RP_HLL, WV_SR_MHD_RP_LAX
};

// Adiabatic index and speed of the GLM correction of the tests.
static const double gas_gamma = 5.0 / 3.0, glm_ch = 0.8;
#define NUM_EQ 9

// Uniform random number in [0, 1) (linear congruential generator).
static double
rnd(uint64_t *s)
{
  *s = *s * 6364136223846793005ULL + 1442695040888963407ULL;
  return (*s >> 11) * 0x1.0p-53;
}

// A GR MHD equation object on a grid in a spacetime with the identity position map, with its
// geometry, and the special relativistic object of the same solver.
struct gr_mhd_test {
  int cdim;
  struct gkyl_basis basis;
  struct gkyl_rect_grid grid;
  struct gkyl_range local, local_ext;
  struct gkyl_vlasov_position_map *pos_map;
  struct gkyl_gr_spacetime *spacetime;
  struct gkyl_dg_node_geom *node_geom, *node_geom_flat;
  struct gkyl_wv_eqn *wv, *wv_flat;
  struct gkyl_array *conf_flux_surf, *conf_flux_surf_flat;
  struct gkyl_dg_eqn *eqn, *eqn_flat;
  // Node primitive variables of the volume terms and their updaters.
  struct gkyl_array *prim, *prim_flat;
  struct gkyl_dg_calc_gr_fluid_vars *vars;
  struct gkyl_dg_calc_mhd_vars *vars_flat;
  struct gkyl_dg_fluid_limiter *limiter, *limiter_flat;
};

// Solver rp: 0 HLLD, 1 HLL, 2 Lax (the same order in GR and SR).
static struct gr_mhd_test
gr_mhd_test_new(int cdim, int rp, bool is_curved)
{
  struct gr_mhd_test et = {.cdim = cdim};
  gkyl_cart_modal_serendip(&et.basis, cdim, 1);
  int cells[3] = {4, 3, 2};
  double lower[3] = {1.3, 0.4, -0.5}, upper[3] = {3.3, 1.3, 0.3};
  gkyl_rect_grid_init(&et.grid, cdim, lower, upper, cells);
  int ghost[3] = {1, 1, 1};
  gkyl_create_grid_ranges(&et.grid, ghost, &et.local_ext, &et.local);
  struct gkyl_vlasov_position_map_inp inp_pmap[GKYL_MAX_CDIM] = {0};
  et.pos_map =
    gkyl_vlasov_position_map_new(&et.grid, &et.local, &et.local_ext, &et.basis, inp_pmap, false);
  et.spacetime = is_curved ? gkyl_gr_blackhole_new(false, 1.0, 0.5, 0.0, 0.0, 0.0) :
                             gkyl_gr_minkowski_new(false);

  struct gkyl_gr_spacetime_eval_ctx eval_ctx = {.spacetime = et.spacetime, .ndim = cdim};
  et.node_geom = gkyl_dg_node_geom_new(&(struct gkyl_dg_node_geom_inp){
    .grid = &et.grid,
    .conf_basis = &et.basis,
    .range = &et.local_ext,
    .metric_func = gkyl_gr_spacetime_eval_metric_point,
    .metric_ctx = &eval_ctx,
    .with_center = true,
    .with_fluid_terms = true,
    .jacob_pos = et.pos_map->jacob_pos_host,
  });
  et.node_geom_flat = gkyl_dg_node_geom_new(&(struct gkyl_dg_node_geom_inp){
    .grid = &et.grid,
    .conf_basis = &et.basis,
    .range = &et.local_ext,
    .with_center = true,
  });

  et.wv = gkyl_wv_gr_mhd_inew(&(struct gkyl_wv_gr_mhd_inp){
    .eos = WV_SR_EULER_EOS_IDEAL,
    .gas_gamma = gas_gamma,
    .rp_type = gr_mhd_rps[rp],
    .divergence_constraint = GKYL_MHD_DIVB_GLM,
    .glm_ch = glm_ch,
  });
  et.wv_flat = gkyl_wv_sr_mhd_inew(&(struct gkyl_wv_sr_mhd_inp){
    .eos = WV_SR_EULER_EOS_IDEAL,
    .gas_gamma = gas_gamma,
    .rp_type = sr_mhd_rps[rp],
    .divergence_constraint = GKYL_MHD_DIVB_GLM,
    .glm_ch = glm_ch,
  });

  int num_flux = gkyl_dg_conf_flux_surf_num_comp(&et.basis, NUM_EQ);
  et.conf_flux_surf = gkyl_array_new(GKYL_DOUBLE, num_flux, et.local_ext.volume);
  et.conf_flux_surf_flat = gkyl_array_new(GKYL_DOUBLE, num_flux, et.local_ext.volume);
  et.prim = gkyl_array_new(GKYL_DOUBLE, 6 * et.basis.num_basis, et.local_ext.volume);
  et.prim_flat = gkyl_array_new(GKYL_DOUBLE, 5 * et.basis.num_basis, et.local_ext.volume);
  et.vars = gkyl_dg_calc_gr_fluid_vars_inew(&(struct gkyl_dg_calc_gr_fluid_vars_inp){
    .wv_eqn = et.wv,
    .cbasis = &et.basis,
    .node_geom = et.node_geom,
  });
  et.vars_flat = gkyl_dg_calc_mhd_vars_inew(&(struct gkyl_dg_calc_mhd_vars_inp){
    .wv_eqn = et.wv_flat,
    .cbasis = &et.basis,
    .node_geom = et.node_geom_flat,
  });
  et.eqn = gkyl_dg_gr_mhd_inew(&(struct gkyl_dg_gr_mhd_inp){
    .cbasis = &et.basis,
    .conf_range = &et.local_ext,
    .wv_eqn = et.wv,
    .node_geom = et.node_geom,
    .prim = et.prim,
    .conf_flux_surf = et.conf_flux_surf,
  });
  et.eqn_flat = gkyl_dg_sr_mhd_inew(&(struct gkyl_dg_sr_mhd_inp){
    .cbasis = &et.basis,
    .conf_range = &et.local_ext,
    .wv_eqn = et.wv_flat,
    .node_geom = et.node_geom_flat,
    .prim = et.prim_flat,
    .conf_flux_surf = et.conf_flux_surf_flat,
  });
  et.limiter = gkyl_dg_fluid_limiter_inew(&(struct gkyl_dg_fluid_limiter_inp){
    .wv_eqn = et.wv,
    .cbasis = &et.basis,
    .range = &et.local_ext,
    .node_geom = et.node_geom,
  });
  et.limiter_flat = gkyl_dg_fluid_limiter_inew(&(struct gkyl_dg_fluid_limiter_inp){
    .wv_eqn = et.wv_flat,
    .cbasis = &et.basis,
    .range = &et.local_ext,
    .node_geom = et.node_geom_flat,
  });
  return et;
}

static void
gr_mhd_test_release(struct gr_mhd_test *et)
{
  gkyl_dg_eqn_release(et->eqn);
  gkyl_dg_eqn_release(et->eqn_flat);
  gkyl_dg_calc_gr_fluid_vars_release(et->vars);
  gkyl_dg_calc_mhd_vars_release(et->vars_flat);
  gkyl_array_release(et->prim);
  gkyl_array_release(et->prim_flat);
  gkyl_dg_fluid_limiter_release(et->limiter);
  gkyl_dg_fluid_limiter_release(et->limiter_flat);
  gkyl_array_release(et->conf_flux_surf);
  gkyl_array_release(et->conf_flux_surf_flat);
  gkyl_dg_node_geom_release(et->node_geom);
  gkyl_dg_node_geom_release(et->node_geom_flat);
  gkyl_wv_eqn_release(et->wv);
  gkyl_wv_eqn_release(et->wv_flat);
  gkyl_gr_spacetime_release(et->spacetime);
  gkyl_vlasov_position_map_release(et->pos_map);
}

// Equation of state of a GR MHD equation object.
static const struct sr_euler_eos *
gr_mhd_eos(const struct gkyl_wv_eqn *wv)
{
  return &container_of(wv, struct wv_gr_mhd, sr.eqn)->sr.eos;
}

// Metric of the spacetime at the point z of the reference cell idx, with the gradient of the slab.
static void
metric_at(
  const struct gr_mhd_test *et, const int *idx, const double *z, struct gkyl_gr_metric_point *mp
)
{
  double xc[3] = {0.0, 0.0, 0.0}, xp[3] = {0.0, 0.0, 0.0};
  gkyl_rect_grid_cell_center(&et->grid, idx, xc);
  for (int d = 0; d < et->cdim; ++d) {
    xp[d] = xc[d] + 0.5 * et->grid.dx[d] * z[d];
  }
  gkyl_gr_spacetime_metric_point(et->spacetime, 0.0, xp[0], xp[1], xp[2], mp);
  gkyl_gr_metric_point_slab(et->cdim, mp);
}

static double
dot3(const double *a, const double *b)
{
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

// Lower an index with the metric.
static void
lower_index(const struct gkyl_gr_metric_point *mp, const double *con, double *cov)
{
  for (int i = 0; i < 3; ++i) {
    cov[i] = mp->metric[i][0] * con[0] + mp->metric[i][1] * con[1] + mp->metric[i][2] * con[2];
  }
}

// Conserved state of random primitive variables in a metric: rest-frame density in [0.5, 1.5],
// p/rho in [0.1, 1.1], gamma_ij v^i v^j below 0.6, gamma_ij B^i B^j below 0.8 and psi in
// [-0.1, 0.1].
static void
random_state(
  const struct gr_mhd_test *et, const struct gkyl_gr_metric_point *mp, uint64_t *st, double *q
)
{
  double vel[3], mag[3], cov[3];
  for (int i = 0; i < 3; ++i) {
    vel[i] = 2.0 * rnd(st) - 1.0;
    mag[i] = 2.0 * rnd(st) - 1.0;
  }
  lower_index(mp, vel, cov);
  double fac_v = sqrt(0.6 * rnd(st) / dot3(vel, cov));
  lower_index(mp, mag, cov);
  double fac_b = sqrt(0.8 * rnd(st) / dot3(mag, cov));
  for (int i = 0; i < 3; ++i) {
    vel[i] *= fac_v;
    mag[i] *= fac_b;
  }
  double rho = 0.5 + rnd(st);
  gkyl_wv_gr_mhd_cons_vars(et->wv, mp, rho, rho * (0.1 + rnd(st)), vel, mag, 0.2 * rnd(st) - 0.1, q);
}

// Random cell: the state of random primitive variables in the metric of the centre of the cell as
// its average, plus slopes of relative size amp (of the internal energy for tau).
static void
random_cell(const struct gr_mhd_test *et, const int *idx, double amp, uint64_t *st, double *f)
{
  int nb = et->basis.num_basis;
  double zc[3] = {0.0, 0.0, 0.0}, q0[NUM_EQ];
  struct gkyl_gr_metric_point mp;
  metric_at(et, idx, zc, &mp);
  random_state(et, &mp, st, q0);
  double norm = sqrt((double)nb);
  for (int m = 0; m < NUM_EQ; ++m) {
    double scale = m == 4 ? 0.2 * q0[4] : fmax(fabs(q0[m]), 0.1 * q0[0]);
    f[m * nb] = q0[m] * norm;
    for (int k = 1; k < nb; ++k) {
      f[m * nb + k] = amp * (2.0 * rnd(st) - 1.0) * scale * norm;
    }
  }
}

static void
random_fill(const struct gr_mhd_test *et, double amp, uint64_t *st, struct gkyl_array *fluid)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &et->local_ext);
  while (gkyl_range_iter_next(&iter)) {
    random_cell(
      et, iter.idx, amp, st, gkyl_array_fetch(fluid, gkyl_range_idx(&et->local_ext, iter.idx))
    );
  }
}

// Largest difference of two arrays over a range, relative to the largest entry of the second.
static double
array_diff(const struct gkyl_range *range, const struct gkyl_array *a, const struct gkyl_array *b)
{
  double diff = 0.0, scale = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(range, iter.idx);
    const double *ac = gkyl_array_cfetch(a, loc), *bc = gkyl_array_cfetch(b, loc);
    for (int i = 0; i < a->ncomp; ++i) {
      diff = fmax(diff, fabs(ac[i] - bc[i]));
      scale = fmax(scale, fabs(bc[i]));
    }
  }
  return diff / scale;
}

// The 3+1 quantities of a state seen by the Eulerian observer, from the primitive variables of the
// finite-volume object, in the coordinate basis: velocity, field and electric field E = -v x B with
// both index positions, W, rho h W^2, the total pressure p + (E^2 + B^2)/2 and p + b^2/2.
struct eulerian_state {
  double sqrt_det, inv[3][3];
  double rho, pr, psi, w, rhw2, ptot, pstar;
  double vcon[3], vcov[3], bcon[3], bcov[3], econ[3], ecov[3];
};

static void
eulerian_state(
  const struct gkyl_wv_eqn *wv, const struct gkyl_gr_metric_point *mp, const double *q,
  struct eulerian_state *es
)
{
  double v[NUM_EQ];
  es->sqrt_det = sqrt(gkyl_gr_metric_point_inv(mp, es->inv));
  gkyl_wv_gr_mhd_prim_vars(wv, mp, q, v);
  es->rho = v[0];
  es->pr = v[1];
  es->psi = v[8];
  for (int i = 0; i < 3; ++i) {
    es->vcon[i] = v[2 + i];
    es->bcon[i] = v[5 + i];
  }
  lower_index(mp, es->vcon, es->vcov);
  lower_index(mp, es->bcon, es->bcov);
  es->w = 1.0 / sqrt(1.0 - dot3(es->vcon, es->vcov));
  // E^i = -eps^ijk v_j B_k, eps^ijk = [ijk]/sqrt(gamma).
  const double *a = es->vcov, *b = es->bcov;
  double cr[3] = {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
  for (int i = 0; i < 3; ++i) {
    es->econ[i] = -cr[i] / es->sqrt_det;
  }
  lower_index(mp, es->econ, es->ecov);
  double h = 1.0 + gas_gamma / (gas_gamma - 1.0) * es->pr / es->rho;
  es->rhw2 = es->rho * h * es->w * es->w;
  double e2 = dot3(es->econ, es->ecov), b2 = dot3(es->bcon, es->bcov);
  es->ptot = es->pr + 0.5 * (e2 + b2);
  double vb = dot3(es->vcov, es->bcon);
  es->pstar = es->pr + 0.5 * (b2 / (es->w * es->w) + vb * vb);
}

// Flux of a state through the coordinate surfaces of direction dir in the coordinates of the
// spacetime, with the GLM correction of speed ch, from the 3+1 stress of the gas and of the field:
//   sqrt(gamma) [D (alpha v^i - beta^i), alpha T^i_j - beta^i S_j,
//                alpha (S^i - D v^i) - beta^i tau,
//                (alpha v^i - beta^i) B^j - alpha v^j B^i + alpha c_h gamma^ij psi,
//                alpha c_h B^i - beta^i psi],
// T^i_j = rho h W^2 v^i v_j + p_tot delta^i_j - E^i E_j - B^i B_j, S = rho h W^2 v + E x B.
// Checks on the way that S_j and tau so formed are those of q.
static void
coord_flux(
  const struct gkyl_wv_eqn *wv, const struct gkyl_gr_metric_point *mp, int dir, double ch,
  const double *q, double *flux, double *recon_err
)
{
  struct eulerian_state es;
  eulerian_state(wv, mp, q, &es);
  double sq = es.sqrt_det, alpha = mp->lapse, i_beta = mp->shift[dir];
  // (E x B)_j = sqrt(gamma) [jkl] E^k B^l and (E x B)^i = [ijk] E_j B_k / sqrt(gamma).
  const double *e = es.econ, *b = es.bcon, *ec = es.ecov, *bc = es.bcov;
  double exb_cov[3] = {
    sq * (e[1] * b[2] - e[2] * b[1]), sq * (e[2] * b[0] - e[0] * b[2]),
    sq * (e[0] * b[1] - e[1] * b[0])
  };
  double exb_con[3] = {
    (ec[1] * bc[2] - ec[2] * bc[1]) / sq, (ec[2] * bc[0] - ec[0] * bc[2]) / sq,
    (ec[0] * bc[1] - ec[1] * bc[0]) / sq
  };
  double dens = es.rho * es.w, scov[3], scon[3];
  for (int j = 0; j < 3; ++j) {
    scov[j] = es.rhw2 * es.vcov[j] + exb_cov[j];
    scon[j] = es.rhw2 * es.vcon[j] + exb_con[j];
  }
  double tau = es.rhw2 - es.pr + (es.ptot - es.pr) - dens;
  double err = fabs(sq * dens - q[0]) + fabs(sq * tau - q[4]);
  for (int j = 0; j < 3; ++j) {
    err += fabs(sq * scov[j] - q[1 + j]) + fabs(sq * es.bcon[j] - q[5 + j]);
  }
  *recon_err = fmax(*recon_err, err / (1.0 + fabs(q[4])));

  double adv = alpha * es.vcon[dir] - i_beta;
  flux[0] = sq * dens * adv;
  for (int j = 0; j < 3; ++j) {
    double t_ij = es.rhw2 * es.vcon[dir] * es.vcov[j] + (j == dir ? es.ptot : 0.0) -
                  es.econ[dir] * es.ecov[j] - es.bcon[dir] * es.bcov[j];
    flux[1 + j] = sq * (alpha * t_ij - i_beta * scov[j]);
    flux[5 + j] = sq * (adv * es.bcon[j] - alpha * es.vcon[j] * es.bcon[dir] +
                        alpha * ch * es.inv[dir][j] * es.psi);
  }
  flux[4] = sq * (alpha * (scon[dir] - dens * es.vcon[dir]) - i_beta * tau);
  flux[8] = sq * (alpha * ch * es.bcon[dir] - i_beta * es.psi);
}

// Value at the surface node z (transverse coordinates zs) of a surface expansion of p = 1.
static double
surf_eval(int cdim, const double *fs, const double *zs)
{
  if (cdim == 1) {
    return fs[0];
  } else if (cdim == 2) {
    return fs[0] / sqrt(2.0) + fs[1] * sqrt(1.5) * zs[0];
  }
  return 0.5 * fs[0] + 0.5 * sqrt(3.0) * (fs[1] * zs[0] + fs[2] * zs[1]) +
         1.5 * fs[3] * zs[0] * zs[1];
}

// Identity metric: the volume term is that of the special relativistic object.
static void
test_flat_vol(int cdim)
{
  struct gr_mhd_test et = gr_mhd_test_new(cdim, 0, false);
  int nb = et.basis.num_basis;
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, NUM_EQ * nb, et.local_ext.volume);
  uint64_t st = 7;
  random_fill(&et, 0.02, &st, fluid);
  gkyl_dg_calc_gr_fluid_vars_advance(et.vars, &et.local_ext, fluid, et.prim);
  gkyl_dg_calc_mhd_vars_advance(et.vars_flat, &et.local_ext, fluid, et.prim_flat);

  double worst = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &et.local);
  while (gkyl_range_iter_next(&iter)) {
    const double *f = gkyl_array_cfetch(fluid, gkyl_range_idx(&et.local_ext, iter.idx));
    double xc[3], rhs[NUM_EQ * 8] = {0.0}, rhs_flat[NUM_EQ * 8] = {0.0};
    gkyl_rect_grid_cell_center(&et.grid, iter.idx, xc);
    et.eqn->vol_term(et.eqn, xc, et.grid.dx, iter.idx, f, rhs);
    et.eqn_flat->vol_term(et.eqn_flat, xc, et.grid.dx, iter.idx, f, rhs_flat);
    double scale = 0.0;
    for (int i = 0; i < NUM_EQ * nb; ++i) {
      scale = fmax(scale, fabs(rhs_flat[i]));
    }
    for (int i = 0; i < NUM_EQ * nb; ++i) {
      worst = fmax(worst, fabs(rhs[i] - rhs_flat[i]) / scale);
    }
  }
  TEST_CHECK(worst < 1.0e-13);
  TEST_MSG("volume term: %g", worst);

  gkyl_array_release(fluid);
  gr_mhd_test_release(&et);
}

// Identity metric: the fluxes of every face and the CFL rates of the cells are those of the
// special relativistic object, for each solver, through the face-flux updater.
static void
test_flat_flux(int cdim)
{
  for (int rp = 0; rp < 3; ++rp) {
    struct gr_mhd_test et = gr_mhd_test_new(cdim, rp, false);
    int nb = et.basis.num_basis;
    struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, NUM_EQ * nb, et.local_ext.volume);
    uint64_t st = 11;
    random_fill(&et, 0.05, &st, fluid);

    struct gkyl_dg_conf_flux_surf *flux_gr = gkyl_dg_conf_flux_surf_new(&et.grid, et.eqn, false);
    struct gkyl_dg_conf_flux_surf *flux_flat =
      gkyl_dg_conf_flux_surf_new(&et.grid, et.eqn_flat, false);
    struct gkyl_array *rate_surf = gkyl_array_new(GKYL_DOUBLE, cdim, et.local_ext.volume);
    struct gkyl_array *cflrate = gkyl_array_new(GKYL_DOUBLE, 1, et.local_ext.volume);
    struct gkyl_array *cflrate_flat = gkyl_array_new(GKYL_DOUBLE, 1, et.local_ext.volume);
    gkyl_array_clear(et.conf_flux_surf, 0.0);
    gkyl_array_clear(et.conf_flux_surf_flat, 0.0);
    gkyl_array_clear(cflrate, 0.0);
    gkyl_array_clear(cflrate_flat, 0.0);
    gkyl_dg_conf_flux_surf_advance(flux_gr, &et.local, fluid, rate_surf, cflrate, et.conf_flux_surf);
    gkyl_dg_conf_flux_surf_advance(
      flux_flat, &et.local, fluid, rate_surf, cflrate_flat, et.conf_flux_surf_flat
    );
    double worst = array_diff(&et.local_ext, et.conf_flux_surf, et.conf_flux_surf_flat);
    TEST_CHECK(worst < 1.0e-13);
    TEST_MSG("solver %d: %g", rp, worst);
    double worst_rate = 0.0;
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &et.local);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&et.local_ext, iter.idx);
      const double *rate = gkyl_array_cfetch(cflrate, loc);
      const double *rate_flat = gkyl_array_cfetch(cflrate_flat, loc);
      TEST_CHECK(rate_flat[0] > 0.0);
      worst_rate = fmax(worst_rate, fabs(rate[0] - rate_flat[0]) / rate_flat[0]);
    }
    TEST_CHECK(worst_rate < 1.0e-13);
    TEST_MSG("CFL rate, solver %d: %g", rp, worst_rate);

    gkyl_dg_conf_flux_surf_release(flux_gr);
    gkyl_dg_conf_flux_surf_release(flux_flat);
    gkyl_array_release(rate_surf);
    gkyl_array_release(cflrate);
    gkyl_array_release(cflrate_flat);
    gkyl_array_release(fluid);
    gr_mhd_test_release(&et);
  }
}

// Kerr spacetime: the volume term against the 2^cdim-point Gauss-Legendre quadrature of the flux in
// the coordinates and of the source of the finite-volume solver (in the frame of the metric of the
// node, with the gradients of the node in the terms with B^j), plus the pressure factor of the
// node geometry times J (p + b^2/2), with the metric of the spacetime at each node. The node primitive
// variables are those of the recovery in that frame.
static void
test_curved_vol(int cdim)
{
  struct gr_mhd_test et = gr_mhd_test_new(cdim, 0, true);
  int nb = et.basis.num_basis, nn = 1 << cdim;
  const struct sr_euler_eos *eos = gr_mhd_eos(et.wv);
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, NUM_EQ * nb, et.local_ext.volume);
  uint64_t st = 13;
  random_fill(&et, 0.02, &st, fluid);
  gkyl_dg_calc_gr_fluid_vars_advance(et.vars, &et.local_ext, fluid, et.prim);

  double worst = 0.0, recon_err = 0.0, press_fac_max = 0.0, worst_prim = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &et.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&et.local_ext, iter.idx);
    const double *f = gkyl_array_cfetch(fluid, loc);
    const double *press_fac = gkyl_array_cfetch(et.node_geom->press_fac, loc);
    double xc[3], rhs[NUM_EQ * 8] = {0.0}, ref[NUM_EQ * 8] = {0.0};
    gkyl_rect_grid_cell_center(&et.grid, iter.idx, xc);
    et.eqn->vol_term(et.eqn, xc, et.grid.dx, iter.idx, f, rhs);

    for (int n = 0; n < nn; ++n) {
      // Node n in the row-major order of the nodes (the last direction fastest).
      double z[3] = {0.0, 0.0, 0.0}, q[NUM_EQ], rate[NUM_EQ];
      for (int d = 0; d < cdim; ++d) {
        z[d] = (n >> (cdim - 1 - d)) & 1 ? 1.0 / sqrt(3.0) : -1.0 / sqrt(3.0);
      }
      struct gkyl_gr_metric_point mp;
      metric_at(&et, iter.idx, z, &mp);
      for (int m = 0; m < NUM_EQ; ++m) {
        q[m] = et.basis.eval_expand(z, &f[m * nb]);
      }
      // The source of the finite-volume solver in the frame of the metric of the node.
      struct gr_mhd_frame frame;
      gr_mhd_frame_from_metric(&mp, &frame);
      double sq = frame.sqrt_det, ql[NUM_EQ];
      gr_mhd_to_frame(&frame, q, ql);
      for (int m = 0; m < NUM_EQ; ++m) {
        ql[m] /= sq;
      }
      struct gkyl_sr_mhd_prim p;
      gkyl_sr_mhd_frame_prim(eos, ql, &p);
      gr_mhd_source_rate_prim(
        glm_ch, &mp, &frame, sq, q, ql, &p, mp.dlapse, (const double(*)[3])mp.dshift, rate
      );
      // The node primitive variables [v^x, v^y, v^z, J p, cs^2, 1/W^2], here with J = sqrt(gamma).
      const double *pn = gkyl_array_cfetch(et.prim, loc);
      for (int i = 0; i < 3; ++i) {
        double vi = p.v[0] * frame.e[0][i] + p.v[1] * frame.e[1][i] + p.v[2] * frame.e[2][i];
        worst_prim = fmax(worst_prim, fabs(pn[i * nb + n] - vi));
      }
      double pr = p.rho * p.theta;
      worst_prim = fmax(worst_prim, fabs(pn[3 * nb + n] / sq - pr) / pr);
      worst_prim = fmax(worst_prim, fabs(pn[4 * nb + n] - p.cs2));
      worst_prim = fmax(worst_prim, fabs(pn[5 * nb + n] - 1.0 / (p.w * p.w)));
      struct eulerian_state es;
      eulerian_state(et.wv, &mp, q, &es);
      for (int i = 0; i < 3; ++i) {
        rate[1 + i] += sq * es.pstar * press_fac[3 * n + i];
        press_fac_max = fmax(press_fac_max, fabs(press_fac[3 * n + i]));
      }
      double flux[3][NUM_EQ];
      for (int d = 0; d < cdim; ++d) {
        coord_flux(et.wv, &mp, d, glm_ch, q, flux[d], &recon_err);
      }
      for (int k = 0; k < nb; ++k) {
        double ek[8] = {0.0};
        ek[k] = 1.0;
        double psi = et.basis.eval_expand(z, ek);
        for (int m = 0; m < NUM_EQ; ++m) {
          ref[m * nb + k] += psi * rate[m];
        }
        for (int d = 0; d < cdim; ++d) {
          double dpsi = et.basis.eval_grad_expand(d, z, ek);
          for (int m = 0; m < NUM_EQ; ++m) {
            ref[m * nb + k] += 2.0 / et.grid.dx[d] * dpsi * flux[d][m];
          }
        }
      }
    }
    double scale = 0.0;
    for (int i = 0; i < NUM_EQ * nb; ++i) {
      scale = fmax(scale, fabs(ref[i]));
    }
    for (int i = 0; i < NUM_EQ * nb; ++i) {
      worst = fmax(worst, fabs(rhs[i] - ref[i]) / scale);
    }
  }
  TEST_CHECK(worst_prim < 1.0e-11);
  TEST_MSG("%dx: largest difference of the node primitive variables %.3e", cdim, worst_prim);
  TEST_CHECK(recon_err < 1.0e-12);
  TEST_MSG("3+1 state of the reference flux minus q: %g", recon_err);
  TEST_CHECK(worst < 1.0e-12);
  TEST_MSG("volume term: %g (largest pressure factor %g)", worst, press_fac_max);

  gkyl_array_release(fluid);
  gr_mhd_test_release(&et);
}

// Kerr spacetime, each solver and direction. The interface flux of two cells with the same state
// per unit sqrt(gamma) is, at each surface node, the flux in the coordinates of that state times
// sqrt(gamma) of the surface node. The two cells of a face take opposite increments of their cell
// averages from its stored flux.
static void
test_curved_flux(int cdim)
{
  for (int rp = 0; rp < 3; ++rp) {
    struct gr_mhd_test et = gr_mhd_test_new(cdim, rp, true);
    int nb = et.basis.num_basis, nsurf = 1 << (cdim - 1);
    struct dg_gr_mhd *gr_mhd = container_of(et.eqn, struct dg_gr_mhd, eqn);
    uint64_t st = 17;
    double worst_same = 0.0, worst_cons = 0.0, recon_err = 0.0;
    for (int trial = 0; trial < 20; ++trial) {
      for (int dir = 0; dir < cdim; ++dir) {
        int idxl[3] = {2, 2, 1}, idxc[3] = {2, 2, 1};
        idxl[dir] -= 1;
        long locl = gkyl_range_idx(&et.local_ext, idxl), locc = gkyl_range_idx(&et.local_ext, idxc);

        // The same state per unit sqrt(gamma) in the two cells.
        double ful[NUM_EQ * 8], fuc[NUM_EQ * 8], flux[NUM_EQ * 4], q[NUM_EQ];
        double zc[3] = {0.0, 0.0, 0.0}, inv[3][3];
        struct gkyl_gr_metric_point mp;
        metric_at(&et, idxc, zc, &mp);
        random_state(&et, &mp, &st, q);
        double sqrt_det_c = sqrt(gkyl_gr_metric_point_inv(&mp, inv));
        const struct gkyl_gr_node_metric *metric_l = gkyl_array_cfetch(et.node_geom->vol, locl);
        const struct gkyl_gr_node_metric *metric_c = gkyl_array_cfetch(et.node_geom->vol, locc);
        for (int m = 0; m < NUM_EQ; ++m) {
          double nodal_l[8], nodal_c[8];
          for (int k = 0; k < nb; ++k) {
            nodal_l[k] = metric_l[k].sqrt_det * q[m] / sqrt_det_c;
            nodal_c[k] = metric_c[k].sqrt_det * q[m] / sqrt_det_c;
          }
          gr_fluid_vars_to_modal_kernels[cdim - 1](nodal_l, &ful[m * nb]);
          gr_fluid_vars_to_modal_kernels[cdim - 1](nodal_c, &fuc[m * nb]);
        }
        et.eqn->face_flux_term(et.eqn, dir, et.grid.dx, idxc, locl, locc, ful, fuc, flux);
        for (int n = 0; n < nsurf; ++n) {
          double z[3] = {0.0, 0.0, 0.0}, zs[2] = {0.0, 0.0}, ref[NUM_EQ], q_face[NUM_EQ];
          int bit = cdim - 2;
          for (int d = 0, ds = 0; d < cdim; ++d) {
            if (d == dir) {
              z[d] = -1.0;
            } else {
              z[d] = (n >> bit) & 1 ? 1.0 / sqrt(3.0) : -1.0 / sqrt(3.0);
              zs[ds++] = z[d];
              bit -= 1;
            }
          }
          metric_at(&et, idxc, z, &mp);
          double sqrt_det_face = sqrt(gkyl_gr_metric_point_inv(&mp, inv));
          for (int m = 0; m < NUM_EQ; ++m) {
            q_face[m] = sqrt_det_face * q[m] / sqrt_det_c;
          }
          coord_flux(et.wv, &mp, dir, glm_ch, q_face, ref, &recon_err);
          for (int m = 0; m < NUM_EQ; ++m) {
            double val = surf_eval(cdim, &flux[m * nsurf], zs);
            worst_same = fmax(worst_same, fabs(val - ref[m]) / (1.0 + fabs(q[4])));
          }
        }

        // Two random cells: the increments of their averages from the flux of their face.
        double fl[NUM_EQ * 8], fc[NUM_EQ * 8], zero[NUM_EQ * 8] = {0.0};
        double out_l[NUM_EQ * 8] = {0.0}, out_c[NUM_EQ * 8] = {0.0}, xl[3], xcc[3];
        random_cell(&et, idxl, 0.05, &st, fl);
        random_cell(&et, idxc, 0.05, &st, fc);
        gkyl_rect_grid_cell_center(&et.grid, idxl, xl);
        gkyl_rect_grid_cell_center(&et.grid, idxc, xcc);
        et.eqn->face_flux_term(et.eqn, dir, et.grid.dx, idxc, locl, locc, fl, fc, flux);
        gr_mhd->surf[dir](xl, et.grid.dx, zero, flux, out_l);
        gr_mhd->surf[dir](xcc, et.grid.dx, flux, zero, out_c);
        for (int m = 0; m < NUM_EQ; ++m) {
          double scale = fabs(out_l[m * nb]) + fabs(out_c[m * nb]) + DBL_MIN;
          worst_cons = fmax(worst_cons, fabs(out_l[m * nb] + out_c[m * nb]) / scale);
        }
      }
    }
    TEST_CHECK(recon_err < 1.0e-12);
    TEST_MSG("3+1 state of the reference flux minus q, solver %d: %g", rp, recon_err);
    TEST_CHECK(worst_same < 1.0e-12);
    TEST_MSG("flux of the same state per unit sqrt(gamma), solver %d: %g", rp, worst_same);
    TEST_CHECK(worst_cons < 1.0e-14);
    TEST_MSG("increments of the two cells, solver %d: %g", rp, worst_cons);

    gr_mhd_test_release(&et);
  }
}

// Kerr spacetime: a gas at rest for the Eulerian observers with a uniform pressure and no field,
// the state of every node being sqrt(gamma) of the node times the same state. The pressure terms of
// the fluxes and of the source cancel: the momentum of a cell changes at the rate of the rest of
// its source, -sqrt(gamma) (E + p) d_i alpha at the nodes, to round-off, and the field and psi do
// not change.
static void
test_curved_balance(int cdim)
{
  struct gr_mhd_test et = gr_mhd_test_new(cdim, 0, true);
  int nb = et.basis.num_basis, ncomp = NUM_EQ * nb;
  gr_fluid_vars_nodal_t to_nodal = gr_fluid_vars_to_nodal_kernels[cdim - 1];
  gr_fluid_vars_nodal_t to_modal = gr_fluid_vars_to_modal_kernels[cdim - 1];
  struct dg_gr_mhd *gr_mhd = container_of(et.eqn, struct dg_gr_mhd, eqn);
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, ncomp, et.local_ext.volume);

  int idxc[3] = {2, 2, 1};
  double zc[3] = {0.0, 0.0, 0.0}, zero3[3] = {0.0, 0.0, 0.0}, q0[NUM_EQ], inv[3][3], pr0 = 0.3;
  struct gkyl_gr_metric_point mp;
  metric_at(&et, idxc, zc, &mp);
  gkyl_wv_gr_mhd_cons_vars(et.wv, &mp, 1.0, pr0, zero3, zero3, 0.0, q0);
  double sqrt_det0 = sqrt(gkyl_gr_metric_point_inv(&mp, inv));
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &et.local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&et.local_ext, iter.idx);
    const struct gkyl_gr_node_metric *metric = gkyl_array_cfetch(et.node_geom->vol, loc);
    double *f = gkyl_array_fetch(fluid, loc);
    for (int m = 0; m < NUM_EQ; ++m) {
      double nodal[8];
      for (int n = 0; n < nb; ++n) {
        nodal[n] = metric[n].sqrt_det * q0[m] / sqrt_det0;
      }
      to_modal(nodal, &f[m * nb]);
    }
  }

  // Right side of the cell: the volume term and the fluxes of its faces.
  long locc = gkyl_range_idx(&et.local_ext, idxc);
  const double *fc = gkyl_array_cfetch(fluid, locc);
  double rhs[NUM_EQ * 8] = {0.0}, xc[3];
  gkyl_rect_grid_cell_center(&et.grid, idxc, xc);
  gkyl_dg_calc_gr_fluid_vars_advance(et.vars, &et.local_ext, fluid, et.prim);
  et.eqn->vol_term(et.eqn, xc, et.grid.dx, idxc, fc, rhs);
  for (int dir = 0; dir < cdim; ++dir) {
    int idxl[3] = {2, 2, 1}, idxu[3] = {2, 2, 1};
    idxl[dir] -= 1;
    idxu[dir] += 1;
    long locl = gkyl_range_idx(&et.local_ext, idxl), locu = gkyl_range_idx(&et.local_ext, idxu);
    double flux_lo[NUM_EQ * 4], flux_up[NUM_EQ * 4];
    et.eqn->face_flux_term(
      et.eqn, dir, et.grid.dx, idxc, locl, locc, gkyl_array_cfetch(fluid, locl), fc, flux_lo
    );
    et.eqn->face_flux_term(
      et.eqn, dir, et.grid.dx, idxu, locc, locu, fc, gkyl_array_cfetch(fluid, locu), flux_up
    );
    gr_mhd->surf[dir](xc, et.grid.dx, flux_lo, flux_up, rhs);
  }

  const struct gkyl_gr_node_geom *geom = gkyl_array_cfetch(et.node_geom->vol_gr_geom, locc);
  const struct gkyl_gr_node_metric *metric = gkyl_array_cfetch(et.node_geom->vol, locc);
  double energy[8], dens[8], worst = 0.0, worst_b = 0.0;
  double scale = sqrt_det0 * pr0 / et.grid.dx[0];
  to_nodal(&fc[4 * nb], energy);
  to_nodal(&fc[0], dens);
  for (int i = 0; i < 3; ++i) {
    double nodal[8], ref[8];
    for (int n = 0; n < nb; ++n) {
      double pr = metric[n].sqrt_det * pr0;
      nodal[n] = -(energy[n] + dens[n] + pr) * geom[n].metric.dlapse[i];
    }
    to_modal(nodal, ref);
    for (int k = 0; k < nb; ++k) {
      worst = fmax(worst, fabs(rhs[(1 + i) * nb + k] - ref[k]));
    }
  }
  for (int k = 5 * nb; k < NUM_EQ * nb; ++k) {
    worst_b = fmax(worst_b, fabs(rhs[k]));
  }
  TEST_CHECK(worst < 1.0e-12 * scale);
  TEST_MSG("momentum rate minus the rest of the source: %g (scale %g)", worst, scale);
  TEST_CHECK(worst_b < 1.0e-14 * scale);
  TEST_MSG("rate of the field and of psi: %g", worst_b);

  gkyl_array_release(fluid);
  gr_mhd_test_release(&et);
}

// Frame of the face of direction x of a grid at a point, as the node geometry holds it for a face of unit
// area (lenr and shift times sqrt(gamma)), and the terms of the map there (rjac = 1/sqrt(gamma) on
// both sides): the kernels divide the trace of a state by sqrt(gamma) (the solvers of MHD act on
// the state per unit sqrt(gamma), their flux not being homogeneous of degree 1 in the state).
static void
face_x_at(
  const struct gkyl_gr_metric_point *mp, struct gkyl_gr_face_frame *frame,
  struct gkyl_dg_map_face *map
)
{
  const double ex[3] = {1.0, 0.0, 0.0}, ey[3] = {0.0, 1.0, 0.0}, ez[3] = {0.0, 0.0, 1.0};
  double inv[3][3];
  double sqrt_det = sqrt(gkyl_gr_metric_point_inv(mp, inv));
  gkyl_gr_metric_point_face_frame(mp, ex, ey, ez, frame);
  frame->lenr *= sqrt_det;
  for (int i = 0; i < 3; ++i) {
    frame->shift[i] *= sqrt_det;
  }
  *map = (struct gkyl_dg_map_face){.rjac = {1.0 / sqrt_det, 1.0 / sqrt_det}, .area = 1.0};
}

// Parameters of the kernels of the solver rp with GLM.
static gkyl_gr_mhd_inp
kernel_par(const struct gkyl_wv_eqn *wv, int rp, enum gkyl_wv_mhd_div_constraint divb)
{
  return (gkyl_gr_mhd_inp){
    .rp_type = gr_mhd_rps[rp],
    .divb = divb,
    .eos = *gr_mhd_eos(wv),
    .ch = glm_ch,
    .numerical_flux = gr_mhd_numerical_flux_func(gr_mhd_rps[rp]),
  };
}

// Inside the horizon of a Schwarzschild hole on the x axis every characteristic (and the GLM waves)
// moves toward lower x in the Kerr-Schild coordinates, so the flux of a face is the flux of its
// upper state in the coordinates, for each upwind solver; the Lax flux keeps its dissipation.
static void
test_horizon_flux(void)
{
  for (int rp = 0; rp < 3; ++rp) {
    struct gr_mhd_test et = {.cdim = 1};
    et.spacetime = gkyl_gr_blackhole_new(false, 1.0, 0.0, 0.0, 0.0, 0.0);
    et.wv = gkyl_wv_gr_mhd_inew(&(struct gkyl_wv_gr_mhd_inp){
      .eos = WV_SR_EULER_EOS_IDEAL,
      .gas_gamma = gas_gamma,
      .rp_type = gr_mhd_rps[rp],
      .divergence_constraint = GKYL_MHD_DIVB_GLM,
      .glm_ch = glm_ch,
    });
    gkyl_gr_mhd_inp par = kernel_par(et.wv, rp, GKYL_MHD_DIVB_GLM);
    const double dx[1] = {1.0};
    uint64_t st = 19;
    double worst = 0.0, lax_diff = 0.0, recon_err = 0.0;
    for (int trial = 0; trial < 50; ++trial) {
      struct gkyl_gr_metric_point mp;
      struct gkyl_gr_face_frame frame;
      struct gkyl_dg_map_face map;
      gkyl_gr_spacetime_metric_point(et.spacetime, 0.0, 0.5 + rnd(&st), 0.0, 0.0, &mp);
      face_x_at(&mp, &frame, &map);
      double ql[NUM_EQ], qr[NUM_EQ], fl[2 * NUM_EQ] = {0.0}, fr[2 * NUM_EQ] = {0.0};
      double flux[NUM_EQ], ref[NUM_EQ];
      random_state(&et, &mp, &st, ql);
      random_state(&et, &mp, &st, qr);
      for (int m = 0; m < NUM_EQ; ++m) {
        fl[2 * m] = ql[m] * sqrt(2.0);
        fr[2 * m] = qr[m] * sqrt(2.0);
      }
      dg_gr_mhd_flux_surf_kernels[0].kernels[0](&par, dx, &frame, &map, fl, fr, flux);
      coord_flux(et.wv, &mp, 0, glm_ch, qr, ref, &recon_err);
      for (int m = 0; m < NUM_EQ; ++m) {
        double diff = fabs(flux[m] - ref[m]) / (1.0 + fabs(qr[4]));
        if (rp == 2) {
          lax_diff = fmax(lax_diff, diff);
        } else {
          worst = fmax(worst, diff);
        }
      }
    }
    TEST_CHECK(recon_err < 1.0e-12);
    TEST_CHECK(worst < 1.0e-12);
    TEST_MSG("solver %d: %g", rp, worst);
    TEST_CHECK(rp != 2 || lax_diff > 1.0e-3);
    gkyl_wv_eqn_release(et.wv);
    gkyl_gr_spacetime_release(et.spacetime);
  }
}

// A wall outside the horizons of a Kerr hole, at random points and for random states, each solver,
// with and without GLM, on both edges: the flux lets no rest mass, no energy at infinity
// (alpha F_tau - beta^i F_{S_i}) and no momentum along the face through; without GLM no field
// either, and with GLM the field only along the normal leg of the face. The CFL rate is positive.
static void
test_wall_flux(void)
{
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 1.0, 0.5, 0.0, 0.0, 0.0);
  const double dx[1] = {1.0};
  uint64_t st = 23;
  double worst_mass = 0.0, worst_energy = 0.0, worst_tan = 0.0, worst_field = 0.0;
  double worst_glm_dir = 0.0, min_rate = INFINITY, max_bn = 0.0;
  for (int rp = 0; rp < 3; ++rp) {
    for (int glm = 0; glm < 2; ++glm) {
      enum gkyl_wv_mhd_div_constraint divb = glm ? GKYL_MHD_DIVB_GLM : GKYL_MHD_DIVB_NONE;
      struct gr_mhd_test et = {.cdim = 1};
      et.wv = gkyl_wv_gr_mhd_inew(&(struct gkyl_wv_gr_mhd_inp){
        .eos = WV_SR_EULER_EOS_IDEAL,
        .gas_gamma = gas_gamma,
        .rp_type = gr_mhd_rps[rp],
        .divergence_constraint = divb,
        .glm_ch = glm_ch,
      });
      gkyl_gr_mhd_inp par = kernel_par(et.wv, rp, divb);
      for (int trial = 0; trial < 40; ++trial) {
        // A point of radius about 2.5 to 4.5, outside the horizon and the ergosphere.
        double dir[3] = {2.0 * rnd(&st) - 1.0, 2.0 * rnd(&st) - 1.0, 2.0 * rnd(&st) - 1.0};
        double rad = (2.5 + 2.0 * rnd(&st)) / sqrt(dot3(dir, dir));
        struct gkyl_gr_metric_point mp;
        struct gkyl_gr_face_frame frame;
        struct gkyl_dg_map_face map;
        gkyl_gr_spacetime_metric_point(
          spacetime, 0.0, rad * dir[0], rad * dir[1], rad * dir[2], &mp
        );
        face_x_at(&mp, &frame, &map);
        double q[NUM_EQ], fskin[2 * NUM_EQ] = {0.0}, flux[NUM_EQ];
        random_state(&et, &mp, &st, q);
        for (int m = 0; m < NUM_EQ; ++m) {
          fskin[2 * m] = q[m] * sqrt(2.0);
        }
        for (int edge = -1; edge <= 1; edge += 2) {
          double rate = dg_gr_mhd_edge_flux_surf_kernels[0].kernels[0](
            &par, dx, &frame, &map, &frame, &map, edge, edge, 1, fskin, flux
          );
          min_rate = fmin(min_rate, rate);
          double scale = 1.0 + fabs(q[4]);
          worst_mass = fmax(worst_mass, fabs(flux[0]) / scale);
          double e_inf = mp.lapse * flux[4] - dot3(mp.shift, &flux[1]);
          worst_energy = fmax(worst_energy, fabs(e_inf) / scale);
          worst_tan = fmax(worst_tan, fmax(fabs(flux[2]), fabs(flux[3])) / scale);
          if (glm) {
            // F_B along the normal leg: no part along tau1 and tau2 (with lowered index).
            double fb_cov[3];
            lower_index(&mp, &flux[5], fb_cov);
            worst_glm_dir = fmax(
              worst_glm_dir,
              fmax(fabs(dot3(fb_cov, frame.tau1)), fabs(dot3(fb_cov, frame.tau2))) / scale
            );
            max_bn = fmax(max_bn, fabs(flux[5]));
          } else {
            worst_field =
              fmax(worst_field, fmax(fabs(flux[5]), fmax(fabs(flux[6]), fabs(flux[7]))) / scale);
          }
        }
      }
      gkyl_wv_eqn_release(et.wv);
    }
  }
  TEST_CHECK(worst_mass < 1.0e-14);
  TEST_MSG("rest mass through the wall: %g", worst_mass);
  TEST_CHECK(worst_energy < 1.0e-13);
  TEST_MSG("energy at infinity through the wall: %g", worst_energy);
  TEST_CHECK(worst_tan < 1.0e-13);
  TEST_MSG("tangential momentum through the wall: %g", worst_tan);
  TEST_CHECK(worst_field < 1.0e-14);
  TEST_MSG("field through the wall without GLM: %g", worst_field);
  TEST_CHECK(worst_glm_dir < 1.0e-13);
  TEST_MSG("field flux of the GLM waves off the normal leg: %g", worst_glm_dir);
  TEST_CHECK(max_bn > 1.0e-3);
  TEST_CHECK(min_rate > 0.0);
  gkyl_gr_spacetime_release(spacetime);
}

// Identity metric: the characteristic limiter of the GR object is that of the special relativistic
// object, on random cells (random averages and slopes, so that many cells are limited).
static void
test_flat_limiter(int cdim)
{
  struct gr_mhd_test et = gr_mhd_test_new(cdim, 0, false);
  int ncomp = NUM_EQ * et.basis.num_basis;
  struct gkyl_array *f_gr = gkyl_array_new(GKYL_DOUBLE, ncomp, et.local_ext.volume);
  struct gkyl_array *f_sr = gkyl_array_new(GKYL_DOUBLE, ncomp, et.local_ext.volume);
  struct gkyl_array *f_in = gkyl_array_new(GKYL_DOUBLE, ncomp, et.local_ext.volume);
  uint64_t st = 7;
  random_fill(&et, 0.3, &st, f_in);
  gkyl_array_copy(f_gr, f_in);
  gkyl_array_copy(f_sr, f_in);

  gkyl_dg_fluid_limiter_slope(et.limiter, &et.local, 0, 0, f_gr);
  gkyl_dg_fluid_limiter_slope(et.limiter_flat, &et.local, 0, 0, f_sr);
  double diff = array_diff(&et.local, f_gr, f_sr);
  double change = array_diff(&et.local, f_gr, f_in);
  TEST_CHECK(diff < 1.0e-14);
  TEST_MSG("GR - SR limiter: %g", diff);
  TEST_CHECK(change > 1.0e-2);
  TEST_MSG("largest change by the limiter: %g", change);

  gkyl_array_release(f_gr);
  gkyl_array_release(f_sr);
  gkyl_array_release(f_in);
  gr_mhd_test_release(&et);
}

// Node values of q, the state W of a cell divided by sqrt(gamma) at the interior nodes with the
// momentum by its components along the legs of the frame of each node and the field by its
// components along their reciprocals.
static void
limiter_q_nodal(
  const struct gr_mhd_test *et, const struct gkyl_gr_node_geom *geom, const double *fluid,
  double qn[NUM_EQ][8]
)
{
  int nb = et->basis.num_basis;
  gr_fluid_vars_nodal_t to_nodal = gr_fluid_vars_to_nodal_kernels[et->cdim - 1];
  double inv[3][3], recip[3][3];
  for (int m = 0; m < NUM_EQ; ++m) {
    to_nodal(&fluid[m * nb], qn[m]);
  }
  for (int n = 0; n < nb; ++n) {
    const struct gkyl_gr_face_frame *fr = &geom[n].frame;
    const double *leg[3] = {fr->norm, fr->tau1, fr->tau2};
    gkyl_gr_metric_point_recip_triple(fr->norm, fr->tau1, fr->tau2, recip[0], recip[1], recip[2]);
    double sqrt_det = sqrt(gkyl_gr_metric_point_inv(&geom[n].metric, inv));
    double mom[3] = {qn[1][n], qn[2][n], qn[3][n]}, mag[3] = {qn[5][n], qn[6][n], qn[7][n]};
    for (int a = 0; a < 3; ++a) {
      qn[1 + a][n] = dot3(mom, leg[a]);
      qn[5 + a][n] = dot3(mag, recip[a]);
    }
    for (int m = 0; m < NUM_EQ; ++m) {
      qn[m][n] = qn[m][n] / sqrt_det;
    }
  }
}

// Coefficients of q in a cell for the limiter: those of the expansion of its node values, but for
// the cell average, the constant q of the cell averages of W (sums over the nodes): sum(W) =
// sum(sqrt(gamma)) q of a scalar, sum(S_i) = sum(sqrt(gamma) e^a_i) q_a of the momentum and
// sum(B^i) = sum(sqrt(gamma) e_a^i) q_a of the field, with e_a the legs of the frame of a node and
// e^a their reciprocals.
static void
limiter_q_modal(
  const struct gr_mhd_test *et, const struct gkyl_gr_node_geom *geom, const double *fluid, double *q
)
{
  int nb = et->basis.num_basis;
  gr_fluid_vars_nodal_t to_nodal = gr_fluid_vars_to_nodal_kernels[et->cdim - 1];
  gr_fluid_vars_nodal_t to_modal = gr_fluid_vars_to_modal_kernels[et->cdim - 1];
  double qn[NUM_EQ][8], sum_w[NUM_EQ] = {0.0}, sum_det = 0.0, inv[3][3], recip[3][3];
  double sum_co[3][3] = {{0.0}}, sum_leg[3][3] = {{0.0}};
  limiter_q_nodal(et, geom, fluid, qn);
  for (int m = 0; m < NUM_EQ; ++m) {
    double wn[8];
    to_modal(qn[m], &q[m * nb]);
    to_nodal(&fluid[m * nb], wn);
    for (int n = 0; n < nb; ++n) {
      sum_w[m] += wn[n];
    }
  }
  for (int n = 0; n < nb; ++n) {
    const struct gkyl_gr_face_frame *fr = &geom[n].frame;
    const double *leg[3] = {fr->norm, fr->tau1, fr->tau2};
    double sqrt_det = sqrt(gkyl_gr_metric_point_inv(&geom[n].metric, inv));
    gkyl_gr_metric_point_recip_triple(fr->norm, fr->tau1, fr->tau2, recip[0], recip[1], recip[2]);
    sum_det += sqrt_det;
    for (int a = 0; a < 3; ++a) {
      for (int i = 0; i < 3; ++i) {
        sum_co[a][i] += sqrt_det * recip[a][i];
        sum_leg[a][i] += sqrt_det * leg[a][i];
      }
    }
  }
  double r_co[3][3], r_leg[3][3];
  gkyl_gr_metric_point_recip_triple(sum_co[0], sum_co[1], sum_co[2], r_co[0], r_co[1], r_co[2]);
  gkyl_gr_metric_point_recip_triple(
    sum_leg[0], sum_leg[1], sum_leg[2], r_leg[0], r_leg[1], r_leg[2]
  );
  double psi0 = pow(2.0, -0.5 * et->cdim); // value of the constant basis function
  const int scalars[3] = {0, 4, 8};
  for (int j = 0; j < 3; ++j) {
    int m = scalars[j];
    q[m * nb] = sum_w[m] / sum_det / psi0;
  }
  for (int a = 0; a < 3; ++a) {
    q[(1 + a) * nb] = dot3(r_co[a], &sum_w[1]) / psi0;
    q[(5 + a) * nb] = dot3(r_leg[a], &sum_w[5]) / psi0;
  }
}

// Kerr spacetime: the limiter acts on q, the state W divided by sqrt(gamma) at the interior nodes
// with the momentum by its components along the legs of the frame of each node and the field by its
// components along their reciprocals. (1) A q linear in the coordinates about an admissible state
// of the center of the grid: the limiter leaves W unchanged to round-off. The cell averages of q it
// limits (the sqrt(gamma)-weighted sums of limiter_q_modal) differ from those of the linear q by
// O(dx^2), which the minmod clips in a characteristic field whose slope is about as small: the
// slopes of the components are chosen to keep every characteristic slope of every cell clear of it
// (an alternating pattern of equal slopes is not, near the horizon). (2) Random cells: the cell
// averages of W are unchanged bitwise, and q of the limited W at the nodes differs by a constant
// per cell and component from q limited with the characteristic limiter of the updater in every
// direction.
static void
test_curved_limiter(int cdim)
{
  struct gr_mhd_test et = gr_mhd_test_new(cdim, 0, true);
  int nb = et.basis.num_basis, ncomp = NUM_EQ * nb;
  gr_fluid_vars_nodal_t to_modal = gr_fluid_vars_to_modal_kernels[cdim - 1];
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, ncomp, et.local_ext.volume);
  struct gkyl_array *fluid0 = gkyl_array_new(GKYL_DOUBLE, ncomp, et.local_ext.volume);

  // (1) q at the center of the grid in the frame of its metric, of slopes c_m D (d + 1) per unit
  // length along d.
  const double slope[NUM_EQ] = {0.03, 0.01, 0.02, 0.03, 0.02, 0.01, 0.03, -0.02, 0.01};
  double xm[3] = {0.0, 0.0, 0.0}, vel[3] = {0.1, 0.05, -0.05}, mag[3] = {0.3, -0.2, 0.1};
  double q0[NUM_EQ], ql0[NUM_EQ], inv[3][3];
  for (int d = 0; d < cdim; ++d) {
    xm[d] = 0.5 * (et.grid.lower[d] + et.grid.upper[d]);
  }
  struct gkyl_gr_metric_point mp0;
  gkyl_gr_spacetime_metric_point(et.spacetime, 0.0, xm[0], xm[1], xm[2], &mp0);
  gkyl_wv_gr_mhd_cons_vars(et.wv, &mp0, 1.0, 0.5, vel, mag, 0.02, q0);
  struct gr_mhd_frame frame0;
  gr_mhd_frame_from_metric(&mp0, &frame0);
  gr_mhd_to_frame(&frame0, q0, ql0);
  for (int m = 0; m < NUM_EQ; ++m) {
    ql0[m] /= frame0.sqrt_det;
  }
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &et.local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&et.local_ext, iter.idx);
    const struct gkyl_gr_node_geom *geom = gkyl_array_cfetch(et.node_geom->vol_gr_geom, loc);
    double *f = gkyl_array_fetch(fluid, loc), xc[3], wn[NUM_EQ][8];
    gkyl_rect_grid_cell_center(&et.grid, iter.idx, xc);
    for (int n = 0; n < nb; ++n) {
      double sqrt_det = sqrt(gkyl_gr_metric_point_inv(&geom[n].metric, inv)), qn[NUM_EQ];
      for (int m = 0; m < NUM_EQ; ++m) {
        qn[m] = ql0[m];
        for (int d = 0; d < cdim; ++d) {
          double z = ((n >> (cdim - 1 - d)) & 1) ? 1.0 / sqrt(3.0) : -1.0 / sqrt(3.0);
          double x = xc[d] + 0.5 * et.grid.dx[d] * z;
          qn[m] += slope[m] * ql0[0] * (d + 1) * (x - xm[d]);
        }
        wn[m][n] = sqrt_det * qn[m];
      }
      // The momentum of W with the index down along the reciprocals of the legs, the field with
      // the index up along the legs.
      const struct gkyl_gr_face_frame *fr = &geom[n].frame;
      const double *leg[3] = {fr->norm, fr->tau1, fr->tau2};
      double recip[3][3];
      gkyl_gr_metric_point_recip_triple(fr->norm, fr->tau1, fr->tau2, recip[0], recip[1], recip[2]);
      for (int i = 0; i < 3; ++i) {
        wn[1 + i][n] = sqrt_det * (qn[1] * recip[0][i] + qn[2] * recip[1][i] + qn[3] * recip[2][i]);
        wn[5 + i][n] = sqrt_det * (qn[5] * leg[0][i] + qn[6] * leg[1][i] + qn[7] * leg[2][i]);
      }
    }
    for (int m = 0; m < NUM_EQ; ++m) {
      to_modal(wn[m], &f[m * nb]);
    }
  }
  gkyl_array_copy(fluid0, fluid);
  gkyl_dg_fluid_limiter_slope(et.limiter, &et.local, 0, 0, fluid);
  double change_linear = array_diff(&et.local, fluid, fluid0);
  TEST_CHECK(change_linear < 1.0e-14);
  TEST_MSG("linear q: W changes by %g", change_linear);

  // (2) Random cells, of slopes of a relative 0.05.
  gr_fluid_vars_nodal_t to_nodal = gr_fluid_vars_to_nodal_kernels[cdim - 1];
  struct gkyl_array *q = gkyl_array_new(GKYL_DOUBLE, ncomp, et.local_ext.volume);
  struct gkyl_array *q_lim = gkyl_array_new(GKYL_DOUBLE, ncomp, et.local_ext.volume);
  uint64_t st = 13;
  random_fill(&et, 0.05, &st, fluid);
  gkyl_array_copy(fluid0, fluid);
  gkyl_range_iter_init(&iter, &et.local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&et.local_ext, iter.idx);
    const struct gkyl_gr_node_geom *geom = gkyl_array_cfetch(et.node_geom->vol_gr_geom, loc);
    limiter_q_modal(&et, geom, gkyl_array_cfetch(fluid, loc), gkyl_array_fetch(q, loc));
  }
  gkyl_dg_fluid_limiter_slope(et.limiter, &et.local, 0, 0, fluid);
  // q of every cell limited in each direction, from the unlimited cell, with the changes added.
  gkyl_array_copy(q_lim, q);
  gkyl_range_iter_init(&iter, &et.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&et.local_ext, iter.idx);
    const double *qc = gkyl_array_cfetch(q, loc);
    double *qc_lim = gkyl_array_fetch(q_lim, loc);
    for (int d = 0; d < cdim; ++d) {
      int idx_nb[GKYL_MAX_DIM];
      double q_dir[NUM_EQ * 8];
      gkyl_copy_int_arr(cdim, iter.idx, idx_nb);
      gkyl_copy_double_arr(ncomp, qc, q_dir);
      idx_nb[d] = iter.idx[d] - 1;
      double *ql = gkyl_array_fetch(q, gkyl_range_idx(&et.local_ext, idx_nb));
      idx_nb[d] = iter.idx[d] + 1;
      double *qr = gkyl_array_fetch(q, gkyl_range_idx(&et.local_ext, idx_nb));
      et.limiter->limit[d](
        et.limiter->limiter_fac, et.limiter, gkyl_array_cfetch(et.limiter->frame, loc), ql, q_dir,
        qr
      );
      for (int k = 0; k < ncomp; ++k) {
        qc_lim[k] += q_dir[k] - qc[k];
      }
    }
  }
  bool avg_kept = true;
  double spread = 0.0, scale = 0.0;
  gkyl_range_iter_init(&iter, &et.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&et.local_ext, iter.idx);
    const struct gkyl_gr_node_geom *geom = gkyl_array_cfetch(et.node_geom->vol_gr_geom, loc);
    const double *f = gkyl_array_cfetch(fluid, loc), *f0 = gkyl_array_cfetch(fluid0, loc);
    const double *qc = gkyl_array_cfetch(q_lim, loc);
    double qwn[NUM_EQ][8];
    limiter_q_nodal(&et, geom, f, qwn);
    for (int m = 0; m < NUM_EQ; ++m) {
      avg_kept = avg_kept && f[m * nb] == f0[m * nb];
      double qn[8], lo = INFINITY, hi = -INFINITY;
      to_nodal(&qc[m * nb], qn);
      for (int n = 0; n < nb; ++n) {
        double offset = qwn[m][n] - qn[n];
        lo = fmin(lo, offset);
        hi = fmax(hi, offset);
        scale = fmax(scale, fabs(qn[n]));
      }
      spread = fmax(spread, hi - lo);
    }
  }
  double change = array_diff(&et.local, fluid, fluid0);
  TEST_CHECK(avg_kept);
  TEST_CHECK(spread < 1.0e-14 * scale);
  TEST_MSG(
    "random cells: q of the limited W - q_lim varies by %g over the nodes (scale %g)", spread, scale
  );
  TEST_CHECK(change > 1.0e-3);
  TEST_MSG("random cells: the limiter changes W by %g", change);

  gkyl_array_release(q);
  gkyl_array_release(q_lim);
  gkyl_array_release(fluid);
  gkyl_array_release(fluid0);
  gr_mhd_test_release(&et);
}

// The faces of the surface of the excised cells take the face-flux term of an edge with the same
// flux boundary condition, and none where the excised cells hold a state.
static void
test_excision_terms(void)
{
  enum gkyl_dg_fluid_flux_bc bcs[3] = {
    GKYL_DG_FLUID_FLUX_BC_NONE, GKYL_DG_FLUID_FLUX_BC_COPY, GKYL_DG_FLUID_FLUX_BC_REFLECT
  };
  struct gr_mhd_test et = gr_mhd_test_new(2, 0, true);
  // The object of the other tests has no condition there: the interface flux with a held state.
  TEST_CHECK(et.eqn->excision_face_flux_term == 0);
  TEST_CHECK(et.eqn_flat->excision_face_flux_term == 0);
  for (int b = 0; b < 3; ++b) {
    struct gkyl_dg_gr_mhd_inp inp = {
      .cbasis = &et.basis,
      .conf_range = &et.local_ext,
      .wv_eqn = et.wv,
      .node_geom = et.node_geom,
      .prim = et.prim,
      .conf_flux_surf = et.conf_flux_surf,
      .excision_bc = bcs[b],
    };
    // The lower edge of the second direction has the condition of the excised cells.
    inp.bc[1] = bcs[b];
    struct gkyl_dg_eqn *eqn = gkyl_dg_gr_mhd_inew(&inp);
    TEST_CHECK(eqn->excision_face_flux_term == eqn->boundary_face_flux_term[1]);
    TEST_CHECK((eqn->excision_face_flux_term == 0) == (bcs[b] == GKYL_DG_FLUID_FLUX_BC_NONE));
    TEST_CHECK(eqn->boundary_face_flux_term[0] == 0);
    gkyl_dg_eqn_release(eqn);
  }
  gr_mhd_test_release(&et);
}

// First index of the slab of excised cells of the tests with a mask.
#define EXCISED_IDX 3

// Mask of the extended range that is false in the cells with first index EXCISED_IDX.
static struct gkyl_dg_array_mask *
excision_mask_new(const struct gr_mhd_test *et)
{
  struct gkyl_array *live = gkyl_array_new(GKYL_DOUBLE, 1, et->local_ext.volume);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &et->local_ext);
  while (gkyl_range_iter_next(&iter)) {
    double *l = gkyl_array_fetch(live, gkyl_range_idx(&et->local_ext, iter.idx));
    l[0] = iter.idx[0] == EXCISED_IDX ? 0.0 : 1.0;
  }
  struct gkyl_dg_array_mask *mask = gkyl_dg_array_mask_new((struct gkyl_dg_array_mask_inp){
    .type = GKYL_DG_ARRAY_MASK_C0_GREATER,
    .threshold = 0.25,
    .conf_rng = &et->local_ext,
    .conf_rng_ext = &et->local_ext,
  });
  gkyl_dg_array_mask_advance(mask, live);
  gkyl_array_release(live);
  return mask;
}

// Fluid variables with excised cells on the Kerr spacetime: an excised cell that holds a state gets
// no damping of psi and the speed 0, and every other cell what it gets without a mask.
static void
test_excision_vars(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    struct gr_mhd_test et = gr_mhd_test_new(cdim, 0, true);
    struct gkyl_dg_array_mask *mask = excision_mask_new(&et);
    struct gkyl_dg_calc_gr_fluid_vars *vars[2];
    struct gkyl_array *rhs[2], *speed[2];
    int ncomp = NUM_EQ * et.basis.num_basis;
    struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, ncomp, et.local_ext.volume);
    uint64_t st = 3 + cdim;
    random_fill(&et, 0.05, &st, fluid);
    // The source of the equation object: the damping of psi at the rate alpha c_h/dx_damp.
    gkyl_wv_mhd_set_glm_dx_damp(et.wv, 0.5);
    for (int k = 0; k < 2; ++k) {
      vars[k] = gkyl_dg_calc_gr_fluid_vars_inew(&(struct gkyl_dg_calc_gr_fluid_vars_inp){
        .wv_eqn = et.wv,
        .cbasis = &et.basis,
        .node_geom = et.node_geom,
        .mask = k == 0 ? 0 : mask,
      });
      rhs[k] = gkyl_array_new(GKYL_DOUBLE, ncomp, et.local_ext.volume);
      speed[k] = gkyl_array_new(GKYL_DOUBLE, 1, et.local_ext.volume);
      gkyl_array_clear(rhs[k], 0.0);
      gkyl_array_clear(speed[k], 9.0);
      gkyl_dg_calc_gr_fluid_vars_eqn_source(vars[k], &et.local, fluid, rhs[k]);
      gkyl_dg_calc_gr_fluid_vars_max_speed(vars[k], &et.local, fluid, speed[k]);
    }
    int num_excised = 0;
    double damp = 0.0;
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &et.local);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&et.local_ext, iter.idx);
      const double *r0 = gkyl_array_cfetch(rhs[0], loc), *r1 = gkyl_array_cfetch(rhs[1], loc);
      const double *s0 = gkyl_array_cfetch(speed[0], loc), *s1 = gkyl_array_cfetch(speed[1], loc);
      bool is_excised = iter.idx[0] == EXCISED_IDX;
      num_excised += is_excised;
      TEST_CHECK(s0[0] > 0.0 && s0[0] <= 1.0);
      TEST_CHECK(s1[0] == (is_excised ? 0.0 : s0[0]));
      for (int i = 0; i < ncomp; ++i) {
        TEST_CHECK(r1[i] == (is_excised ? 0.0 : r0[i]));
        damp = fmax(damp, is_excised ? fabs(r0[i]) : 0.0);
      }
    }
    // Without the mask the damping acts in those cells.
    TEST_CHECK(num_excised > 0 && damp > 0.0);
    for (int k = 0; k < 2; ++k) {
      gkyl_dg_calc_gr_fluid_vars_release(vars[k]);
      gkyl_array_release(rhs[k]);
      gkyl_array_release(speed[k]);
    }
    gkyl_array_release(fluid);
    gkyl_dg_array_mask_release(mask);
    gr_mhd_test_release(&et);
  }
}

// Slope limiter with excised cells, with the identity metric: an excised cell is left as it is, and
// its live neighbor gets what it gets without a mask when the excised cell holds the averages that
// stand for it: with a copy the averages of the neighbor extrapolated from its other neighbor, at a
// wall those of the neighbor with the normal momentum and the normal field reversed. An excised
// cell that holds a state (no condition) stands for itself. The other cells do not change.
static void
test_excision_limiter(void)
{
  enum gkyl_dg_fluid_flux_bc bcs[3] = {
    GKYL_DG_FLUID_FLUX_BC_COPY, GKYL_DG_FLUID_FLUX_BC_REFLECT, GKYL_DG_FLUID_FLUX_BC_NONE
  };
  for (int c = 0; c < 9; ++c) {
    int cdim = 1 + c % 3;
    enum gkyl_dg_fluid_flux_bc bc = bcs[c / 3];
    struct gr_mhd_test et = gr_mhd_test_new(cdim, 0, false);
    int nb = et.basis.num_basis, ncomp = NUM_EQ * nb;
    struct gkyl_dg_array_mask *mask = excision_mask_new(&et);
    struct gkyl_dg_fluid_limiter *limiter =
      gkyl_dg_fluid_limiter_inew(&(struct gkyl_dg_fluid_limiter_inp){
        .wv_eqn = et.wv,
        .cbasis = &et.basis,
        .range = &et.local_ext,
        .node_geom = et.node_geom,
        .mask = mask,
        .excision_bc = bc,
      });
    struct gkyl_array *fluid0 = gkyl_array_new(GKYL_DOUBLE, ncomp, et.local_ext.volume);
    struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, ncomp, et.local_ext.volume);
    struct gkyl_array *ref[2]; // Without a mask, the cells that stand for the lower/upper neighbor.
    uint64_t st = 21 + c;
    random_fill(&et, 0.1, &st, fluid0);
    gkyl_array_copy(fluid, fluid0);
    for (int side = 0; side < 2; ++side) {
      ref[side] = gkyl_array_new(GKYL_DOUBLE, ncomp, et.local_ext.volume);
      gkyl_array_copy(ref[side], fluid0);
      struct gkyl_range_iter iter;
      gkyl_range_iter_init(&iter, &et.local_ext);
      while (gkyl_range_iter_next(&iter)) {
        if (iter.idx[0] != EXCISED_IDX || bc == GKYL_DG_FLUID_FLUX_BC_NONE) {
          continue;
        }
        int idx_c[GKYL_MAX_DIM], idx_o[GKYL_MAX_DIM], step = side == 0 ? -1 : 1;
        gkyl_copy_int_arr(cdim, iter.idx, idx_c);
        gkyl_copy_int_arr(cdim, iter.idx, idx_o);
        idx_c[0] += step;
        idx_o[0] += 2 * step;
        if (idx_o[0] > et.local_ext.upper[0]) {
          idx_o[0] = et.local_ext.upper[0]; // not read: the upper neighbor is the last cell
        }
        const double *qc = gkyl_array_cfetch(fluid0, gkyl_range_idx(&et.local_ext, idx_c));
        const double *qo = gkyl_array_cfetch(fluid0, gkyl_range_idx(&et.local_ext, idx_o));
        double *qx = gkyl_array_fetch(ref[side], gkyl_range_idx(&et.local_ext, iter.idx));
        for (int m = 0; m < NUM_EQ; ++m) {
          double img = m == 1 || m == 5 ? -qc[m * nb] : qc[m * nb];
          for (int k = 0; k < nb; ++k) {
            qx[m * nb + k] = 0.0;
          }
          qx[m * nb] = bc == GKYL_DG_FLUID_FLUX_BC_REFLECT ? img : 2.0 * qc[m * nb] - qo[m * nb];
        }
      }
      gkyl_dg_fluid_limiter_slope(et.limiter, &et.local, 0, 0, ref[side]);
    }
    gkyl_dg_fluid_limiter_slope(limiter, &et.local, 0, 0, fluid);

    double diff_next = 0.0, scale = 0.0, changed = 0.0;
    bool is_same_far = true, is_same_excised = true;
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &et.local);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&et.local_ext, iter.idx);
      const double *q0 = gkyl_array_cfetch(fluid0, loc), *q = gkyl_array_cfetch(fluid, loc);
      const double *q_lo = gkyl_array_cfetch(ref[0], loc), *q_up = gkyl_array_cfetch(ref[1], loc);
      int offset = iter.idx[0] - EXCISED_IDX;
      for (int i = 0; i < ncomp; ++i) {
        scale = fmax(scale, fabs(q0[i]));
        if (offset == 0) {
          is_same_excised = is_same_excised && q[i] == q0[i];
        } else if (offset == -1 || offset == 1) {
          diff_next = fmax(diff_next, fabs(q[i] - (offset < 0 ? q_lo[i] : q_up[i])));
          changed = fmax(changed, fabs(q[i] - q0[i]));
        } else {
          is_same_far = is_same_far && q[i] == q_lo[i];
        }
      }
    }
    TEST_CHECK(is_same_excised && is_same_far);
    TEST_CHECK(diff_next < 1.0e-13 * scale);
    TEST_MSG("%dx, condition %d: neighbors differ by %g of %g", cdim, bc, diff_next, scale);
    TEST_CHECK(changed > 1.0e-3 * scale);

    gkyl_array_release(fluid0);
    gkyl_array_release(fluid);
    gkyl_array_release(ref[0]);
    gkyl_array_release(ref[1]);
    gkyl_dg_fluid_limiter_release(limiter);
    gkyl_dg_array_mask_release(mask);
    gr_mhd_test_release(&et);
  }
}

void
test_flat_vol_1x(void)
{
  test_flat_vol(1);
}
void
test_flat_vol_2x(void)
{
  test_flat_vol(2);
}
void
test_flat_vol_3x(void)
{
  test_flat_vol(3);
}
void
test_flat_flux_1x(void)
{
  test_flat_flux(1);
}
void
test_flat_flux_2x(void)
{
  test_flat_flux(2);
}
void
test_flat_flux_3x(void)
{
  test_flat_flux(3);
}
void
test_curved_vol_1x(void)
{
  test_curved_vol(1);
}
void
test_curved_vol_2x(void)
{
  test_curved_vol(2);
}
void
test_curved_vol_3x(void)
{
  test_curved_vol(3);
}
void
test_curved_flux_1x(void)
{
  test_curved_flux(1);
}
void
test_curved_flux_2x(void)
{
  test_curved_flux(2);
}
void
test_curved_flux_3x(void)
{
  test_curved_flux(3);
}
void
test_curved_balance_1x(void)
{
  test_curved_balance(1);
}
void
test_curved_balance_2x(void)
{
  test_curved_balance(2);
}
void
test_curved_balance_3x(void)
{
  test_curved_balance(3);
}
void
test_flat_limiter_1x(void)
{
  test_flat_limiter(1);
}
void
test_flat_limiter_2x(void)
{
  test_flat_limiter(2);
}
void
test_flat_limiter_3x(void)
{
  test_flat_limiter(3);
}
void
test_curved_limiter_1x(void)
{
  test_curved_limiter(1);
}
void
test_curved_limiter_2x(void)
{
  test_curved_limiter(2);
}
void
test_curved_limiter_3x(void)
{
  test_curved_limiter(3);
}

TEST_LIST = {
  {"flat_vol_1x", test_flat_vol_1x},
  {"flat_vol_2x", test_flat_vol_2x},
  {"flat_vol_3x", test_flat_vol_3x},
  {"flat_flux_1x", test_flat_flux_1x},
  {"flat_flux_2x", test_flat_flux_2x},
  {"flat_flux_3x", test_flat_flux_3x},
  {"curved_vol_1x", test_curved_vol_1x},
  {"curved_vol_2x", test_curved_vol_2x},
  {"curved_vol_3x", test_curved_vol_3x},
  {"curved_flux_1x", test_curved_flux_1x},
  {"curved_flux_2x", test_curved_flux_2x},
  {"curved_flux_3x", test_curved_flux_3x},
  {"curved_balance_1x", test_curved_balance_1x},
  {"curved_balance_2x", test_curved_balance_2x},
  {"curved_balance_3x", test_curved_balance_3x},
  {"horizon_flux", test_horizon_flux},
  {"wall_flux", test_wall_flux},
  {"excision_terms", test_excision_terms},
  {"excision_vars", test_excision_vars},
  {"excision_limiter", test_excision_limiter},
  {"flat_limiter_1x", test_flat_limiter_1x},
  {"flat_limiter_2x", test_flat_limiter_2x},
  {"flat_limiter_3x", test_flat_limiter_3x},
  {"curved_limiter_1x", test_curved_limiter_1x},
  {"curved_limiter_2x", test_curved_limiter_2x},
  {"curved_limiter_3x", test_curved_limiter_3x},
  {NULL, NULL}
};
