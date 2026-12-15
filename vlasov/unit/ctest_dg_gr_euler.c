// Tests of the DG equation object of the GR Euler equations (the gas with a rest-mass density and
// the ultra-relativistic gas) and of its interface fluxes: with the identity metric the volume
// term, the interface fluxes and the CFL rates of the faces are those of the special relativistic
// objects; on a Kerr
// spacetime in Kerr-Schild coordinates the volume term is the quadrature of the flux in the
// coordinates and of the source of the finite-volume solver, the interface flux of two equal
// states is their flux in the coordinates, a face that every wave crosses toward lower x takes
// the flux of its upper state, and the two cells of a face take opposite increments. The
// characteristic limiter is that of the special relativistic updater with the identity metric,
// and on the Kerr spacetime that of the special relativistic kernel applied to the components of
// the states in the frame of the cell center, with the momentum rebuilt with the reciprocal
// triple. The updater limits the state divided by sqrt(gamma) at the nodes: on the Kerr spacetime
// it keeps a state linear in the coordinates after that division, also when the ghost rules of the
// edges set the ghost cell averages of that quotient, and the cell averages.
#include <acutest.h>

#include <float.h>
#include <math.h>
#include <stdint.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_calc_gr_fluid_vars.h>
#include <gkyl_dg_calc_gr_fluid_vars_priv.h>
#include <gkyl_dg_calc_sr_fluid_vars.h>
#include <gkyl_dg_calc_sr_fluid_vars_priv.h>
#include <gkyl_dg_calc_sr_ultra_rel_fluid_vars.h>
#include <gkyl_dg_calc_sr_ultra_rel_fluid_vars_priv.h>
#include <gkyl_dg_conf_flux_surf.h>
#include <gkyl_dg_gr_euler.h>
#include <gkyl_dg_gr_euler_priv.h>
#include <gkyl_dg_metric_records.h>
#include <gkyl_dg_limiter_ghost.h>
#include <gkyl_dg_sr_euler.h>
#include <gkyl_dg_sr_ultra_rel_euler.h>
#include <gkyl_gr_blackhole.h>
#include <gkyl_gr_euler_source_priv.h>
#include <gkyl_gr_minkowski.h>
#include <gkyl_gr_spacetime_eval.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_vlasov_position_map.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_gr_euler.h>
#include <gkyl_wv_gr_ultra_rel_euler.h>
#include <gkyl_wv_sr_euler.h>
#include <gkyl_wv_sr_ultra_rel_euler.h>

// Adiabatic indices of the two systems.
static const double gas_gamma_euler = 5.0 / 3.0, gas_gamma_ultra_rel = 4.0 / 3.0;

// Uniform random number in [0, 1) (linear congruential generator).
static double
rnd(uint64_t *s)
{
  *s = *s * 6364136223846793005ULL + 1442695040888963407ULL;
  return (*s >> 11) * 0x1.0p-53;
}

// A GR equation object on a grid in a spacetime with the identity position map, with its
// geometry, its node primitive array and the updater that fills it, and the special relativistic
// objects of the same system and solver.
struct gr_eqn_test {
  int cdim, num_eq;
  bool is_ultra_rel;
  struct gkyl_basis basis;
  struct gkyl_rect_grid grid;
  struct gkyl_range local, local_ext;
  struct gkyl_wave_geom *geom;
  struct gkyl_vlasov_position_map *pos_map;
  struct gkyl_gr_spacetime *spacetime;
  // Records of the spacetime with the frames of the cell centers, and their arrays.
  struct gkyl_dg_metric_records *records;
  const struct gkyl_array *node_geom, *face_frame, *center_frame;
  struct gkyl_wv_eqn *wv, *wv_flat;
  struct gkyl_array *prim, *prim_flat;
  struct gkyl_array *conf_flux_surf, *conf_flux_surf_flat;
  struct gkyl_dg_eqn *eqn, *eqn_flat;
  struct gkyl_dg_calc_gr_fluid_vars *calc;
  struct gkyl_dg_calc_sr_fluid_vars *calc_flat;
  struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *calc_flat_ultra_rel;
};

// Solver rp of the system: 0 HLLC (the default), 1 HLL, 2 Lax.
static struct gr_eqn_test
gr_eqn_test_new(int cdim, bool is_ultra_rel, int rp, bool is_curved)
{
  struct gr_eqn_test et = {.cdim = cdim, .is_ultra_rel = is_ultra_rel};
  et.num_eq = is_ultra_rel ? 4 : 5;
  gkyl_cart_modal_serendip(&et.basis, cdim, 1);
  int cells[3] = {4, 3, 2};
  double lower[3] = {1.3, 0.4, -0.5}, upper[3] = {3.3, 1.3, 0.3};
  gkyl_rect_grid_init(&et.grid, cdim, lower, upper, cells);
  int ghost[3] = {1, 1, 1};
  gkyl_create_grid_ranges(&et.grid, ghost, &et.local_ext, &et.local);
  et.geom = gkyl_wave_geom_new(&et.grid, &et.local_ext, NULL, NULL, false);
  struct gkyl_vlasov_position_map_inp inp_pmap[GKYL_MAX_CDIM] = {0};
  et.pos_map =
    gkyl_vlasov_position_map_new(&et.grid, &et.local, &et.local_ext, &et.basis, inp_pmap, false);
  et.spacetime = is_curved ? gkyl_gr_blackhole_new(false, 1.0, 0.5, 0.0, 0.0, 0.0) :
                             gkyl_gr_minkowski_new(false);

  struct gkyl_gr_spacetime_eval_ctx eval_ctx = {.spacetime = et.spacetime, .ndim = cdim};
  et.records = gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
    .grid = &et.grid,
    .conf_basis = &et.basis,
    .range = &et.local_ext,
    .metric_func = gkyl_gr_spacetime_eval_metric_point,
    .metric_ctx = &eval_ctx,
    .with_center = true,
    .with_fluid_terms = true,
    .jacob_pos = et.pos_map->jacob_pos_host,
  });
  et.node_geom = et.records->node_geom;
  et.face_frame = et.records->face;
  et.center_frame = et.records->center;

  if (is_ultra_rel) {
    enum gkyl_wv_gr_ultra_rel_euler_rp gr_rps[3] = {
      WV_GR_ULTRA_REL_EULER_RP_HLLC, WV_GR_ULTRA_REL_EULER_RP_HLL, WV_GR_ULTRA_REL_EULER_RP_LAX
    };
    enum gkyl_wv_sr_ultra_rel_euler_rp sr_rps[3] = {
      WV_SR_ULTRA_REL_EULER_RP_HLLC, WV_SR_ULTRA_REL_EULER_RP_HLL, WV_SR_ULTRA_REL_EULER_RP_LAX
    };
    et.wv = gkyl_wv_gr_ultra_rel_euler_inew(&(struct gkyl_wv_gr_ultra_rel_euler_inp){
      .gas_gamma = gas_gamma_ultra_rel,
      .rp_type = gr_rps[rp],
    });
    et.wv_flat = gkyl_wv_sr_ultra_rel_euler_inew(&(struct gkyl_wv_sr_ultra_rel_euler_inp){
      .gas_gamma = gas_gamma_ultra_rel,
      .rp_type = sr_rps[rp],
    });
  } else {
    enum gkyl_wv_gr_euler_rp gr_rps[3] = {
      WV_GR_EULER_RP_HLLC, WV_GR_EULER_RP_HLL, WV_GR_EULER_RP_LAX
    };
    enum gkyl_wv_sr_euler_rp sr_rps[3] = {
      WV_SR_EULER_RP_HLLC, WV_SR_EULER_RP_HLL, WV_SR_EULER_RP_LAX
    };
    et.wv = gkyl_wv_gr_euler_inew(&(struct gkyl_wv_gr_euler_inp){
      .eos = WV_SR_EULER_EOS_IDEAL,
      .gas_gamma = gas_gamma_euler,
      .rp_type = gr_rps[rp],
    });
    et.wv_flat = gkyl_wv_sr_euler_inew(&(struct gkyl_wv_sr_euler_inp){
      .eos = WV_SR_EULER_EOS_IDEAL,
      .gas_gamma = gas_gamma_euler,
      .rp_type = sr_rps[rp],
    });
  }

  int nb = et.basis.num_basis;
  long vol = et.local_ext.volume;
  int num_flux = gkyl_dg_conf_flux_surf_num_comp(&et.basis, et.num_eq);
  et.prim = gkyl_array_new(GKYL_DOUBLE, 6 * nb, vol);
  et.prim_flat = gkyl_array_new(GKYL_DOUBLE, 5 * nb, vol);
  et.conf_flux_surf = gkyl_array_new(GKYL_DOUBLE, num_flux, vol);
  et.conf_flux_surf_flat = gkyl_array_new(GKYL_DOUBLE, num_flux, vol);
  et.eqn = gkyl_dg_gr_euler_inew(&(struct gkyl_dg_gr_euler_inp){
    .cbasis = &et.basis,
    .conf_range = &et.local_ext,
    .wv_eqn = et.wv,
    .pos_map = et.pos_map,
    .records = et.records,
    .prim = et.prim,
    .conf_flux_surf = et.conf_flux_surf,
  });
  et.calc = gkyl_dg_calc_gr_fluid_vars_inew(&(struct gkyl_dg_calc_gr_fluid_vars_inp){
    .wv_eqn = et.wv,
    .cbasis = &et.basis,
    .records = et.records,
  });
  if (is_ultra_rel) {
    et.eqn_flat = gkyl_dg_sr_ultra_rel_euler_inew(&(struct gkyl_dg_sr_ultra_rel_euler_inp){
      .cbasis = &et.basis,
      .conf_range = &et.local_ext,
      .wv_eqn = et.wv_flat,
      .geom = et.geom,
      .pos_map = et.pos_map,
      .prim = et.prim_flat,
      .conf_flux_surf = et.conf_flux_surf_flat,
    });
    et.calc_flat_ultra_rel =
      gkyl_dg_calc_sr_ultra_rel_fluid_vars_inew(&(struct gkyl_dg_calc_sr_ultra_rel_fluid_vars_inp){
        .wv_eqn = et.wv_flat,
        .cbasis = &et.basis,
        .geom = et.geom,
      });
  } else {
    et.eqn_flat = gkyl_dg_sr_euler_inew(&(struct gkyl_dg_sr_euler_inp){
      .cbasis = &et.basis,
      .conf_range = &et.local_ext,
      .wv_eqn = et.wv_flat,
      .geom = et.geom,
      .pos_map = et.pos_map,
      .prim = et.prim_flat,
      .conf_flux_surf = et.conf_flux_surf_flat,
    });
    et.calc_flat = gkyl_dg_calc_sr_fluid_vars_inew(&(struct gkyl_dg_calc_sr_fluid_vars_inp){
      .wv_eqn = et.wv_flat,
      .cbasis = &et.basis,
      .geom = et.geom,
    });
  }
  return et;
}

static void
gr_eqn_test_release(struct gr_eqn_test *et)
{
  gkyl_dg_eqn_release(et->eqn);
  gkyl_dg_eqn_release(et->eqn_flat);
  gkyl_dg_calc_gr_fluid_vars_release(et->calc);
  if (et->is_ultra_rel) {
    gkyl_dg_calc_sr_ultra_rel_fluid_vars_release(et->calc_flat_ultra_rel);
  } else {
    gkyl_dg_calc_sr_fluid_vars_release(et->calc_flat);
  }
  gkyl_array_release(et->prim);
  gkyl_array_release(et->prim_flat);
  gkyl_array_release(et->conf_flux_surf);
  gkyl_array_release(et->conf_flux_surf_flat);
  gkyl_dg_metric_records_release(et->records);
  gkyl_wv_eqn_release(et->wv);
  gkyl_wv_eqn_release(et->wv_flat);
  gkyl_gr_spacetime_release(et->spacetime);
  gkyl_vlasov_position_map_release(et->pos_map);
  gkyl_wave_geom_release(et->geom);
}

// Metric of the spacetime of the test at the point z of the reference cell idx, with the gradient
// of the slab (no derivatives along the coordinates the grid does not have).
static void
metric_at(
  const struct gr_eqn_test *et, const int *idx, const double *z, struct gkyl_gr_metric_point *mp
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

// Conserved state of random primitive variables in a metric: a rest-frame density (or energy
// density) in [0.5, 1.5], a temperature in [0.1, 1.1] and gamma_ij v^i v^j below 0.6.
static void
random_state(
  const struct gr_eqn_test *et, const struct gkyl_gr_metric_point *mp, uint64_t *st, double *q
)
{
  double vel[3], vel_sq = 0.0;
  for (int i = 0; i < 3; ++i) {
    vel[i] = 2.0 * rnd(st) - 1.0;
  }
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      vel_sq += mp->metric[i][j] * vel[i] * vel[j];
    }
  }
  double fac = sqrt(0.6 * rnd(st) / vel_sq);
  for (int i = 0; i < 3; ++i) {
    vel[i] *= fac;
  }
  double dens = 0.5 + rnd(st);
  if (et->is_ultra_rel) {
    gkyl_wv_gr_ultra_rel_euler_cons_vars(et->wv, mp, dens, vel, q);
  } else {
    gkyl_wv_gr_euler_cons_vars(et->wv, mp, dens, dens * (0.1 + rnd(st)), vel, q);
  }
}

// Random cell: the state of random primitive variables in the metric of the centre of the cell
// as its average, plus slopes of relative size amp.
static void
random_cell(const struct gr_eqn_test *et, const int *idx, double amp, uint64_t *st, double *f)
{
  int nb = et->basis.num_basis;
  double zc[3] = {0.0, 0.0, 0.0}, q0[5];
  struct gkyl_gr_metric_point mp;
  metric_at(et, idx, zc, &mp);
  random_state(et, &mp, st, q0);
  double norm = sqrt((double)nb);
  for (int m = 0; m < et->num_eq; ++m) {
    f[m * nb] = q0[m] * norm;
    for (int k = 1; k < nb; ++k) {
      f[m * nb + k] = amp * (2.0 * rnd(st) - 1.0) * q0[0] * norm;
    }
  }
}

static void
random_fill(const struct gr_eqn_test *et, double amp, uint64_t *st, struct gkyl_array *fluid)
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

// Identity metric: the volume term is that of the special relativistic equation object.
static void
test_flat_vol(int cdim, bool is_ultra_rel)
{
  struct gr_eqn_test et = gr_eqn_test_new(cdim, is_ultra_rel, 0, false);
  int nb = et.basis.num_basis, ne = et.num_eq;
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, ne * nb, et.local_ext.volume);
  uint64_t st = 7;
  random_fill(&et, 0.02, &st, fluid);
  gkyl_dg_calc_gr_fluid_vars_advance(et.calc, &et.local, fluid, et.prim);
  if (is_ultra_rel) {
    gkyl_dg_calc_sr_ultra_rel_fluid_vars_advance(
      et.calc_flat_ultra_rel, &et.local, fluid, et.prim_flat
    );
  } else {
    gkyl_dg_calc_sr_fluid_vars_advance(et.calc_flat, &et.local, fluid, et.prim_flat);
  }

  double worst = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &et.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&et.local_ext, iter.idx);
    const double *f = gkyl_array_cfetch(fluid, loc);
    double xc[3], rhs[40] = {0.0}, rhs_flat[40] = {0.0};
    gkyl_rect_grid_cell_center(&et.grid, iter.idx, xc);
    et.eqn->vol_term(et.eqn, xc, et.grid.dx, iter.idx, f, rhs);
    et.eqn_flat->vol_term(et.eqn_flat, xc, et.grid.dx, iter.idx, f, rhs_flat);
    double scale = 0.0;
    for (int i = 0; i < ne * nb; ++i) {
      scale = fmax(scale, fabs(rhs_flat[i]));
    }
    for (int i = 0; i < ne * nb; ++i) {
      worst = fmax(worst, fabs(rhs[i] - rhs_flat[i]) / scale);
    }
  }
  TEST_CHECK(worst < 1.0e-13);
  TEST_MSG("volume term: %g", worst);

  gkyl_array_release(fluid);
  gr_eqn_test_release(&et);
}

// Identity metric: the fluxes of every face and the CFL rates of the cells are those of the
// special relativistic system, for each solver, through the face-flux updater.
static void
test_flat_flux(int cdim, bool is_ultra_rel)
{
  for (int rp = 0; rp < 3; ++rp) {
    struct gr_eqn_test et = gr_eqn_test_new(cdim, is_ultra_rel, rp, false);
    int nb = et.basis.num_basis, ne = et.num_eq;
    struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, ne * nb, et.local_ext.volume);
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
    TEST_CHECK(worst < 1.0e-14);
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
    TEST_CHECK(worst_rate < 1.0e-14);
    TEST_MSG("CFL rate, solver %d: %g", rp, worst_rate);

    gkyl_dg_conf_flux_surf_release(flux_gr);
    gkyl_dg_conf_flux_surf_release(flux_flat);
    gkyl_array_release(rate_surf);
    gkyl_array_release(cflrate);
    gkyl_array_release(cflrate_flat);
    gkyl_array_release(fluid);
    gr_eqn_test_release(&et);
  }
}

// Flux of a state through the coordinate surfaces of direction dir in the coordinates of the
// spacetime (Banyuls et al. 1997), from the primitive variables of the finite-volume object:
// q (alpha v^dir - beta^dir) + alpha sqrt(gamma) p [0, delta^dir_j, v^dir], with the energy in
// the last place (first for the ultra-relativistic gas).
static void
coord_flux(
  const struct gr_eqn_test *et, const struct gkyl_gr_metric_point *mp, int dir, const double *q,
  double *flux
)
{
  double v[5], inv[3][3], vel[3], pr;
  double sqrt_det = sqrt(gkyl_gr_metric_point_inv(mp, inv));
  if (et->is_ultra_rel) {
    gkyl_wv_gr_ultra_rel_euler_prim_vars(et->wv, mp, q, v);
    pr = (gas_gamma_ultra_rel - 1.0) * v[0];
  } else {
    gkyl_wv_gr_euler_prim_vars(et->wv, mp, q, v);
    pr = v[4];
  }
  for (int i = 0; i < 3; ++i) {
    vel[i] = v[1 + i];
  }
  double adv = mp->lapse * vel[dir] - mp->shift[dir], lapse_p = mp->lapse * sqrt_det * pr;
  for (int m = 0; m < et->num_eq; ++m) {
    flux[m] = q[m] * adv;
  }
  flux[1 + dir] += lapse_p;
  flux[et->is_ultra_rel ? 0 : 4] += lapse_p * vel[dir];
}

// Geometric source of the finite-volume solver for a state in a metric.
static void
fv_source(
  const struct gr_eqn_test *et, const struct gkyl_gr_metric_point *mp, const double *q, double *rate
)
{
  if (et->is_ultra_rel) {
    gr_euler_source_ultra_rel_rate(gas_gamma_ultra_rel, mp, q, rate);
  } else {
    struct sr_euler_eos eos = sr_euler_eos_init(WV_SR_EULER_EOS_IDEAL, gas_gamma_euler, 3);
    gr_euler_source_rate(&eos, mp, q, rate);
  }
}

// Kerr spacetime: the volume term against the 2^cdim-point Gauss-Legendre quadrature of the flux
// in the coordinates and of the source of the finite-volume solver, with the metric of the
// spacetime at each node: out_k = sum_n [sum_d 2/dx_d d_d psi_k F^d + psi_k s] at the nodes.
static void
test_curved_vol(int cdim, bool is_ultra_rel)
{
  struct gr_eqn_test et = gr_eqn_test_new(cdim, is_ultra_rel, 0, true);
  int nb = et.basis.num_basis, ne = et.num_eq, nn = 1 << cdim;
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, ne * nb, et.local_ext.volume);
  uint64_t st = 13;
  random_fill(&et, 0.02, &st, fluid);
  gkyl_dg_calc_gr_fluid_vars_advance(et.calc, &et.local, fluid, et.prim);

  double worst = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &et.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&et.local_ext, iter.idx);
    const double *f = gkyl_array_cfetch(fluid, loc);
    double xc[3], rhs[40] = {0.0}, ref[40] = {0.0};
    gkyl_rect_grid_cell_center(&et.grid, iter.idx, xc);
    et.eqn->vol_term(et.eqn, xc, et.grid.dx, iter.idx, f, rhs);

    for (int n = 0; n < nn; ++n) {
      // Node n in the row-major order of the nodes (the last direction fastest).
      double z[3] = {0.0, 0.0, 0.0}, q[5], rate[5];
      for (int d = 0; d < cdim; ++d) {
        z[d] = (n >> (cdim - 1 - d)) & 1 ? 1.0 / sqrt(3.0) : -1.0 / sqrt(3.0);
      }
      struct gkyl_gr_metric_point mp;
      metric_at(&et, iter.idx, z, &mp);
      for (int m = 0; m < ne; ++m) {
        q[m] = et.basis.eval_expand(z, &f[m * nb]);
      }
      fv_source(&et, &mp, q, rate);
      for (int k = 0; k < nb; ++k) {
        double ek[8] = {0.0};
        ek[k] = 1.0;
        double psi = et.basis.eval_expand(z, ek);
        for (int m = 0; m < ne; ++m) {
          ref[m * nb + k] += psi * rate[m];
        }
        for (int d = 0; d < cdim; ++d) {
          double flux[5];
          coord_flux(&et, &mp, d, q, flux);
          double dpsi = et.basis.eval_grad_expand(d, z, ek);
          for (int m = 0; m < ne; ++m) {
            ref[m * nb + k] += 2.0 / et.grid.dx[d] * dpsi * flux[m];
          }
        }
      }
    }
    double scale = 0.0;
    for (int i = 0; i < ne * nb; ++i) {
      scale = fmax(scale, fabs(ref[i]));
    }
    for (int i = 0; i < ne * nb; ++i) {
      worst = fmax(worst, fabs(rhs[i] - ref[i]) / scale);
    }
  }
  TEST_CHECK(worst < 1.0e-13);
  TEST_MSG("volume term: %g", worst);

  gkyl_array_release(fluid);
  gr_eqn_test_release(&et);
}

// Kerr spacetime, each solver and direction. The interface flux of two cells with the same
// state per unit sqrt(gamma) (at each node, sqrt(gamma) of the node times it) is, at each surface
// node, the flux in the coordinates of that state times sqrt(gamma) of the surface node, with the
// metric of the node. The two cells of a face take opposite increments of their cell averages
// from its stored flux.
static void
test_curved_flux(int cdim, bool is_ultra_rel)
{
  for (int rp = 0; rp < 3; ++rp) {
    struct gr_eqn_test et = gr_eqn_test_new(cdim, is_ultra_rel, rp, true);
    int nb = et.basis.num_basis, ne = et.num_eq, nsurf = 1 << (cdim - 1);
    struct dg_gr_euler *gr_euler = container_of(et.eqn, struct dg_gr_euler, eqn);
    uint64_t st = 17;
    double worst_same = 0.0, worst_cons = 0.0;
    for (int trial = 0; trial < 20; ++trial) {
      for (int dir = 0; dir < cdim; ++dir) {
        int idxl[3] = {2, 2, 1}, idxc[3] = {2, 2, 1};
        idxl[dir] -= 1;
        long locl = gkyl_range_idx(&et.local_ext, idxl), locc = gkyl_range_idx(&et.local_ext, idxc);

        // The same state per unit sqrt(gamma) in the two cells: at each node of a cell,
        // sqrt(gamma) of the node times it.
        double ful[40], fuc[40], flux[40], q[5], zc[3] = {0.0, 0.0, 0.0}, inv[3][3];
        struct gkyl_gr_metric_point mp;
        metric_at(&et, idxc, zc, &mp);
        random_state(&et, &mp, &st, q);
        double sqrt_det_c = sqrt(gkyl_gr_metric_point_inv(&mp, inv));
        const struct gkyl_gr_node_metric *metric_l = gkyl_array_cfetch(et.records->vol, locl);
        const struct gkyl_gr_node_metric *metric_c = gkyl_array_cfetch(et.records->vol, locc);
        for (int m = 0; m < ne; ++m) {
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
          // Surface node n of the lower face of the cell (the last direction fastest) and the
          // surface expansion of the flux there.
          double z[3] = {0.0, 0.0, 0.0}, zs[2] = {0.0, 0.0}, ref[5];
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
          // The flux of the state with sqrt(gamma) of the surface node.
          double q_face[5];
          metric_at(&et, idxc, z, &mp);
          double sqrt_det_face = sqrt(gkyl_gr_metric_point_inv(&mp, inv));
          for (int m = 0; m < ne; ++m) {
            q_face[m] = sqrt_det_face * q[m] / sqrt_det_c;
          }
          coord_flux(&et, &mp, dir, q_face, ref);
          for (int m = 0; m < ne; ++m) {
            // Surface basis of p = 1: 1, then the transverse coordinates, then their product,
            // orthonormal on [-1, 1]^(cdim-1).
            const double *fs = &flux[m * nsurf];
            double val = fs[0];
            if (cdim == 2) {
              val = fs[0] / sqrt(2.0) + fs[1] * sqrt(1.5) * zs[0];
            } else if (cdim == 3) {
              val = 0.5 * fs[0] + 0.5 * sqrt(3.0) * (fs[1] * zs[0] + fs[2] * zs[1]) +
                    1.5 * fs[3] * zs[0] * zs[1];
            }
            worst_same = fmax(worst_same, fabs(val - ref[m]) / (1.0 + fabs(q[m])));
          }
        }

        // Two random cells: the increments of their averages from the flux of their face.
        double fl[40], fc[40], zero[40] = {0.0}, out_l[40] = {0.0}, out_c[40] = {0.0};
        double xl[3], xcc[3], jacob_pos[6] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
        random_cell(&et, idxl, 0.05, &st, fl);
        random_cell(&et, idxc, 0.05, &st, fc);
        gkyl_rect_grid_cell_center(&et.grid, idxl, xl);
        gkyl_rect_grid_cell_center(&et.grid, idxc, xcc);
        et.eqn->face_flux_term(et.eqn, dir, et.grid.dx, idxc, locl, locc, fl, fc, flux);
        gr_euler->surf[dir](xl, et.grid.dx, jacob_pos, zero, flux, out_l);
        gr_euler->surf[dir](xcc, et.grid.dx, jacob_pos, flux, zero, out_c);
        for (int m = 0; m < ne; ++m) {
          double scale = fabs(out_l[m * nb]) + fabs(out_c[m * nb]) + DBL_MIN;
          worst_cons = fmax(worst_cons, fabs(out_l[m * nb] + out_c[m * nb]) / scale);
        }
      }
    }
    TEST_CHECK(worst_same < 1.0e-13);
    TEST_MSG("flux of the same state per unit sqrt(gamma), solver %d: %g", rp, worst_same);
    TEST_CHECK(worst_cons < 1.0e-14);
    TEST_MSG("increments of the two cells, solver %d: %g", rp, worst_cons);

    gr_eqn_test_release(&et);
  }
}

// Kerr spacetime: a gas at rest for the Eulerian observers with a uniform pressure, the state of
// every node being sqrt(gamma) of the node times the same state. The pressure terms of the fluxes
// and of the source cancel: the momentum of a cell changes at the rate of the rest of its source,
// -sqrt(gamma) (E + p) d_i alpha at the nodes, to round-off.
static void
test_curved_balance(int cdim, bool is_ultra_rel)
{
  struct gr_eqn_test et = gr_eqn_test_new(cdim, is_ultra_rel, 0, true);
  int nb = et.basis.num_basis, ne = et.num_eq, ncomp = ne * nb, nsurf = 1 << (cdim - 1);
  gr_fluid_vars_nodal_t to_nodal = gr_fluid_vars_to_nodal_kernels[cdim - 1];
  gr_fluid_vars_nodal_t to_modal = gr_fluid_vars_to_modal_kernels[cdim - 1];
  struct dg_gr_euler *gr_euler = container_of(et.eqn, struct dg_gr_euler, eqn);
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, ncomp, et.local_ext.volume);

  // The state per unit sqrt(gamma): at rest it does not depend on the metric.
  int idxc[3] = {2, 2, 1};
  double zc[3] = {0.0, 0.0, 0.0}, vel[3] = {0.0, 0.0, 0.0}, q0[5], inv[3][3];
  struct gkyl_gr_metric_point mp;
  metric_at(&et, idxc, zc, &mp);
  if (is_ultra_rel) {
    gkyl_wv_gr_ultra_rel_euler_cons_vars(et.wv, &mp, 1.2, vel, q0);
  } else {
    gkyl_wv_gr_euler_cons_vars(et.wv, &mp, 1.0, 0.3, vel, q0);
  }
  double sqrt_det0 = sqrt(gkyl_gr_metric_point_inv(&mp, inv));
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &et.local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&et.local_ext, iter.idx);
    const struct gkyl_gr_node_metric *metric = gkyl_array_cfetch(et.records->vol, loc);
    double *f = gkyl_array_fetch(fluid, loc);
    for (int m = 0; m < ne; ++m) {
      double nodal[8];
      for (int n = 0; n < nb; ++n) {
        nodal[n] = metric[n].sqrt_det * q0[m] / sqrt_det0;
      }
      to_modal(nodal, &f[m * nb]);
    }
  }
  gkyl_dg_calc_gr_fluid_vars_advance(et.calc, &et.local, fluid, et.prim);

  // Right side of the cell: the volume term and the fluxes of its faces.
  long locc = gkyl_range_idx(&et.local_ext, idxc);
  const double *fc = gkyl_array_cfetch(fluid, locc);
  double rhs[40] = {0.0}, xc[3], jacob_pos[6] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
  gkyl_rect_grid_cell_center(&et.grid, idxc, xc);
  et.eqn->vol_term(et.eqn, xc, et.grid.dx, idxc, fc, rhs);
  for (int dir = 0; dir < cdim; ++dir) {
    int idxl[3] = {2, 2, 1}, idxu[3] = {2, 2, 1};
    idxl[dir] -= 1;
    idxu[dir] += 1;
    long locl = gkyl_range_idx(&et.local_ext, idxl), locu = gkyl_range_idx(&et.local_ext, idxu);
    double flux_lo[40], flux_up[40];
    et.eqn->face_flux_term(
      et.eqn, dir, et.grid.dx, idxc, locl, locc, gkyl_array_cfetch(fluid, locl), fc, flux_lo
    );
    et.eqn->face_flux_term(
      et.eqn, dir, et.grid.dx, idxu, locc, locu, fc, gkyl_array_cfetch(fluid, locu), flux_up
    );
    gr_euler->surf[dir](xc, et.grid.dx, jacob_pos, flux_lo, flux_up, rhs);
  }
  TEST_CHECK(nsurf * ne <= 40);

  // The rest of the source at the nodes: -sqrt(gamma) (E + p) d_i alpha.
  const struct gkyl_gr_node_geom *geom = gkyl_array_cfetch(et.node_geom, locc);
  const double *prim = gkyl_array_cfetch(et.prim, locc);
  double energy[8], dens[8] = {0.0}, worst = 0.0, scale = 0.0;
  to_nodal(&fc[(is_ultra_rel ? 0 : 4) * nb], energy);
  if (!is_ultra_rel) {
    to_nodal(&fc[0], dens);
  }
  for (int i = 0; i < 3; ++i) {
    double nodal[8], ref[8];
    for (int n = 0; n < nb; ++n) {
      nodal[n] = -(energy[n] + dens[n] + prim[3 * nb + n]) * geom[n].metric.dlapse[i];
    }
    to_modal(nodal, ref);
    for (int k = 0; k < nb; ++k) {
      worst = fmax(worst, fabs(rhs[(1 + i) * nb + k] - ref[k]));
      scale = fmax(scale, fabs(prim[3 * nb]) / et.grid.dx[0]);
    }
  }
  TEST_CHECK(worst < 1.0e-12 * scale);
  TEST_MSG("momentum rate minus the rest of the source: %g (scale %g)", worst, scale);

  gkyl_array_release(fluid);
  gr_eqn_test_release(&et);
}

// Inside the horizon of a Schwarzschild hole on the x axis every characteristic moves toward
// lower x in the Kerr-Schild coordinates, so the flux of a face is the flux of its upper state in
// the coordinates, for each solver.
static void
test_horizon_flux(bool is_ultra_rel)
{
  for (int rp = 0; rp < 3; ++rp) {
    struct gr_eqn_test et = {
      .cdim = 1,
      .is_ultra_rel = is_ultra_rel,
      .num_eq = is_ultra_rel ? 4 : 5,
    };
    et.spacetime = gkyl_gr_blackhole_new(false, 1.0, 0.0, 0.0, 0.0, 0.0);
    // Riemann solver and adiabatic index or equation of state of the flux kernels.
    gkyl_gr_ultra_rel_euler_inp par_ultra_rel = {.rp_type = WV_GR_ULTRA_REL_EULER_RP_LAX};
    gkyl_gr_euler_inp par_euler = {.rp_type = WV_GR_EULER_RP_LAX};
    if (is_ultra_rel) {
      enum gkyl_wv_gr_ultra_rel_euler_rp gr_rps[3] = {
        WV_GR_ULTRA_REL_EULER_RP_HLLC, WV_GR_ULTRA_REL_EULER_RP_HLL, WV_GR_ULTRA_REL_EULER_RP_LAX
      };
      et.wv = gkyl_wv_gr_ultra_rel_euler_inew(&(struct gkyl_wv_gr_ultra_rel_euler_inp){
        .gas_gamma = gas_gamma_ultra_rel,
        .rp_type = gr_rps[rp],
      });
      par_ultra_rel.rp_type = gr_rps[rp];
      par_ultra_rel.gas_gamma = gas_gamma_ultra_rel;
    } else {
      enum gkyl_wv_gr_euler_rp gr_rps[3] = {
        WV_GR_EULER_RP_HLLC, WV_GR_EULER_RP_HLL, WV_GR_EULER_RP_LAX
      };
      et.wv = gkyl_wv_gr_euler_inew(&(struct gkyl_wv_gr_euler_inp){
        .eos = WV_SR_EULER_EOS_IDEAL,
        .gas_gamma = gas_gamma_euler,
        .rp_type = gr_rps[rp],
      });
      par_euler.rp_type = gr_rps[rp];
      par_euler.eos = container_of(et.wv, struct wv_gr_euler, sr.eqn)->sr.eos;
    }
    const double ex[3] = {1.0, 0.0, 0.0}, ey[3] = {0.0, 1.0, 0.0}, ez[3] = {0.0, 0.0, 1.0};
    const double dx[1] = {1.0}, jacob_pos[2] = {1.0, 1.0};
    uint64_t st = 19;
    double worst = 0.0, lax_diff = 0.0;
    for (int trial = 0; trial < 50; ++trial) {
      struct gkyl_gr_metric_point mp;
      struct gkyl_gr_face_frame frame;
      gkyl_gr_spacetime_metric_point(et.spacetime, 0.0, 0.5 + rnd(&st), 0.0, 0.0, &mp);
      gkyl_gr_metric_point_face_frame(&mp, ex, ey, ez, &frame);
      double ql[5], qr[5], fl[10] = {0.0}, fr[10] = {0.0}, flux[5], ref[5];
      // The states of the two sides carry sqrt(gamma) of the node: unit factors of the traces.
      const double dens[2] = {1.0, 1.0};
      random_state(&et, &mp, &st, ql);
      random_state(&et, &mp, &st, qr);
      for (int m = 0; m < et.num_eq; ++m) {
        fl[2 * m] = ql[m] * sqrt(2.0);
        fr[2 * m] = qr[m] * sqrt(2.0);
      }
      if (is_ultra_rel) {
        dg_gr_ultra_rel_euler_flux_surf_kernels[0].kernels[0](
          &par_ultra_rel, dx, jacob_pos, jacob_pos, &frame, dens, fl, fr, flux
        );
      } else {
        dg_gr_euler_flux_surf_kernels[0].kernels[0](
          &par_euler, dx, jacob_pos, jacob_pos, &frame, dens, fl, fr, flux
        );
      }
      coord_flux(&et, &mp, 0, qr, ref);
      for (int m = 0; m < et.num_eq; ++m) {
        double diff = fabs(flux[m] - ref[m]) / (1.0 + fabs(qr[m]));
        if (rp == 2) {
          lax_diff = fmax(lax_diff, diff);
        } else {
          worst = fmax(worst, diff);
        }
      }
    }
    // The Lax flux is not upwind: it keeps its dissipation.
    TEST_CHECK(worst < 1.0e-13);
    TEST_MSG("solver %d: %g", rp, worst);
    TEST_CHECK(rp != 2 || lax_diff > 1.0e-3);
    gkyl_wv_eqn_release(et.wv);
    gkyl_gr_spacetime_release(et.spacetime);
  }
}

// Identity metric: the characteristic limiter of the updater is that of the special relativistic
// updater, on random cells (random averages and slopes, so that many cells are limited).
static void
test_flat_limiter(int cdim, bool is_ultra_rel)
{
  struct gr_eqn_test et = gr_eqn_test_new(cdim, is_ultra_rel, 0, false);
  int ncomp = et.num_eq * et.basis.num_basis;
  struct gkyl_array *f_gr = gkyl_array_new(GKYL_DOUBLE, ncomp, et.local_ext.volume);
  struct gkyl_array *f_sr = gkyl_array_new(GKYL_DOUBLE, ncomp, et.local_ext.volume);
  struct gkyl_array *f_in = gkyl_array_new(GKYL_DOUBLE, ncomp, et.local_ext.volume);
  uint64_t st = 7;
  random_fill(&et, 0.3, &st, f_in);
  gkyl_array_copy(f_gr, f_in);
  gkyl_array_copy(f_sr, f_in);

  gkyl_dg_calc_gr_fluid_vars_limiter(et.calc, &et.local, 0, 0, f_gr);
  if (is_ultra_rel) {
    gkyl_dg_calc_sr_ultra_rel_fluid_vars_limiter(et.calc_flat_ultra_rel, &et.local, f_sr);
  } else {
    gkyl_dg_calc_sr_fluid_vars_limiter(et.calc_flat, &et.local, f_sr);
  }
  double diff = array_diff(&et.local, f_gr, f_sr);
  double change = array_diff(&et.local, f_gr, f_in);
  // The two limiters are different kernels: they agree to a few units of round-off (the compiler
  // need not order their sums the same way).
  TEST_CHECK(diff < 1.0e-14);
  TEST_MSG("GR - SR limiter: %g", diff);
  TEST_CHECK(change > 1.0e-2);
  TEST_MSG("largest change by the limiter: %g", change);

  gkyl_array_release(f_gr);
  gkyl_array_release(f_sr);
  gkyl_array_release(f_in);
  gr_eqn_test_release(&et);
}

// Components of the vectors of the coefficients of a cell in a frame: the momentum (components 1
// to 3) contracted with the triple (to_frame) or rebuilt from frame components with the
// reciprocal triple (from_frame).
static void
cell_to_frame(
  const struct gkyl_gr_face_frame *frame, int num_eq, int nb, const double *in, double *out
)
{
  for (int k = 0; k < num_eq * nb; ++k) {
    out[k] = in[k];
  }
  const double *legs[3] = {frame->norm, frame->tau1, frame->tau2};
  for (int m = 0; m < nb; ++m) {
    for (int a = 0; a < 3; ++a) {
      out[(1 + a) * nb + m] =
        in[nb + m] * legs[a][0] + in[2 * nb + m] * legs[a][1] + in[3 * nb + m] * legs[a][2];
    }
  }
}

static void
cell_from_frame(
  const struct gkyl_gr_face_frame *frame, int num_eq, int nb, const double *in, double *out
)
{
  double co[3][3];
  gkyl_gr_metric_point_recip_triple(frame->norm, frame->tau1, frame->tau2, co[0], co[1], co[2]);
  for (int k = 0; k < num_eq * nb; ++k) {
    out[k] = in[k];
  }
  for (int m = 0; m < nb; ++m) {
    for (int i = 0; i < 3; ++i) {
      out[(1 + i) * nb + m] =
        in[nb + m] * co[0][i] + in[2 * nb + m] * co[1][i] + in[3 * nb + m] * co[2][i];
    }
  }
}

// Characteristic limiter kernel of the GR updater of et along direction dir, with the factor
// limiter_fac of the neighbor differences.
static void
gr_limiter_kernel(
  const struct gr_eqn_test *et, int dir, double limiter_fac, const struct gkyl_gr_face_frame *frame,
  double *fluid_l, double *fluid_c, double *fluid_r
)
{
  if (et->is_ultra_rel) {
    gr_fluid_vars_limiter_ultra_rel_kernels[et->cdim - 1][dir](
      limiter_fac, et->calc->gas_gamma, frame, fluid_l, fluid_c, fluid_r
    );
  } else {
    gr_fluid_vars_limiter_euler_kernels[et->cdim - 1][dir](
      limiter_fac, &et->calc->eos, frame, fluid_l, fluid_c, fluid_r
    );
  }
}

// Kerr spacetime, in every cell and direction: (1) the limited cell is the special relativistic
// kernel applied to the components of the three states in the frame of the cell center (the
// identity triple in that kernel), rebuilt with the reciprocal triple; (2) with neighbors of the
// same average the slope along the direction is removed; (3) a slope of half limiter_fac times the
// differences of the neighboring averages is kept to the last bit.
static void
test_curved_limiter(int cdim, bool is_ultra_rel)
{
  struct gr_eqn_test et = gr_eqn_test_new(cdim, is_ultra_rel, 0, true);
  int nb = et.basis.num_basis, ne = et.num_eq, ncomp = ne * nb;
  const double limiter_fac = 1.0 / sqrt(3.0);
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, ncomp, et.local_ext.volume);
  uint64_t st = 11;
  random_fill(&et, 0.3, &st, fluid);

  // Identity triple in every direction: the special relativistic kernel takes frame components.
  struct gkyl_wave_cell_geom id = {0};
  for (int d = 0; d < 3; ++d) {
    id.norm[d][0] = 1.0;
    id.tau1[d][1] = 1.0;
    id.tau2[d][2] = 1.0;
  }

  double worst_frame = 0.0, worst_removed = 0.0;
  int num_limited = 0, num_cases = 0, num_kept = 0;
  double l[5 * 8], c[5 * 8], r[5 * 8], lf[5 * 8], cf[5 * 8], rf[5 * 8], back[5 * 8];
  int idx_nb[GKYL_MAX_DIM];
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &et.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&et.local, iter.idx);
    const struct gkyl_gr_face_frame *frame = gkyl_array_cfetch(et.center_frame, loc);
    const double *fc = gkyl_array_cfetch(fluid, loc);
    for (int d = 0; d < cdim; ++d) {
      gkyl_copy_int_arr(cdim, iter.idx, idx_nb);
      idx_nb[d] = iter.idx[d] - 1;
      const double *fl = gkyl_array_cfetch(fluid, gkyl_range_idx(&et.local, idx_nb));
      idx_nb[d] = iter.idx[d] + 1;
      const double *fr = gkyl_array_cfetch(fluid, gkyl_range_idx(&et.local, idx_nb));
      num_cases += 1;

      // (1) Against the special relativistic kernel in the frame.
      for (int k = 0; k < ncomp; ++k) {
        l[k] = fl[k];
        c[k] = fc[k];
        r[k] = fr[k];
      }
      cell_to_frame(&frame[d], ne, nb, fl, lf);
      cell_to_frame(&frame[d], ne, nb, fc, cf);
      cell_to_frame(&frame[d], ne, nb, fr, rf);
      gr_limiter_kernel(&et, d, limiter_fac, frame, l, c, r);
      if (is_ultra_rel) {
        sr_ultra_rel_fluid_vars_limiter_kernels[cdim - 1][d](
          limiter_fac, et.calc_flat_ultra_rel->gas_gamma, &id, lf, cf, rf
        );
      } else {
        sr_fluid_vars_limiter_kernels[cdim - 1][d](limiter_fac, &et.calc_flat->eos, &id, lf, cf, rf);
      }
      cell_from_frame(&frame[d], ne, nb, cf, back);
      double scale = 0.0, diff = 0.0;
      bool is_limited = false;
      for (int k = 0; k < ncomp; ++k) {
        scale = fmax(scale, fabs(fc[k]));
        diff = fmax(diff, fabs(c[k] - back[k]));
        is_limited = is_limited || c[k] != fc[k];
      }
      worst_frame = fmax(worst_frame, diff / scale);
      num_limited += is_limited ? 1 : 0;

      // (2) Neighbors with the average of the cell.
      for (int k = 0; k < ncomp; ++k) {
        c[k] = fc[k];
      }
      gr_limiter_kernel(&et, d, limiter_fac, frame, (double *)fc, c, (double *)fc);
      for (int m = 0; m < ne; ++m) {
        worst_removed = fmax(worst_removed, fabs(c[m * nb + 1 + d]) / scale);
      }

      // (3) Neighbors at -+ delta, the slope half limiter_fac delta (random delta).
      for (int k = 0; k < ncomp; ++k) {
        l[k] = 0.0;
        r[k] = 0.0;
        c[k] = fc[k];
      }
      for (int m = 0; m < ne; ++m) {
        double delta = 0.1 * (2.0 * rnd(&st) - 1.0) * fc[0];
        l[m * nb] = fc[m * nb] - delta;
        r[m * nb] = fc[m * nb] + delta;
        c[m * nb + 1 + d] = 0.5 * limiter_fac * delta;
      }
      double kept[5 * 8];
      for (int k = 0; k < ncomp; ++k) {
        kept[k] = c[k];
      }
      gr_limiter_kernel(&et, d, limiter_fac, frame, l, c, r);
      bool is_kept = true;
      for (int k = 0; k < ncomp; ++k) {
        is_kept = is_kept && c[k] == kept[k];
      }
      num_kept += is_kept ? 1 : 0;
    }
  }
  TEST_CHECK(worst_frame < 1.0e-13);
  TEST_MSG("GR kernel - SR kernel in the frame: %g", worst_frame);
  TEST_CHECK(2 * num_limited > num_cases);
  TEST_MSG("limited in %d of %d cases", num_limited, num_cases);
  TEST_CHECK(worst_removed < 1.0e-13);
  TEST_MSG("slope left with equal neighbors: %g", worst_removed);
  TEST_CHECK(num_kept == num_cases);
  TEST_MSG("kept in %d of %d cases", num_kept, num_cases);

  gkyl_array_release(fluid);
  gr_eqn_test_release(&et);
}

void
test_flat_vol_euler_1x(void)
{
  test_flat_vol(1, false);
}
void
test_flat_vol_euler_2x(void)
{
  test_flat_vol(2, false);
}
void
test_flat_vol_euler_3x(void)
{
  test_flat_vol(3, false);
}
void
test_flat_vol_ultra_rel_1x(void)
{
  test_flat_vol(1, true);
}
void
test_flat_vol_ultra_rel_2x(void)
{
  test_flat_vol(2, true);
}
void
test_flat_vol_ultra_rel_3x(void)
{
  test_flat_vol(3, true);
}
void
test_flat_flux_euler_1x(void)
{
  test_flat_flux(1, false);
}
void
test_flat_flux_euler_2x(void)
{
  test_flat_flux(2, false);
}
void
test_flat_flux_euler_3x(void)
{
  test_flat_flux(3, false);
}
void
test_flat_flux_ultra_rel_1x(void)
{
  test_flat_flux(1, true);
}
void
test_flat_flux_ultra_rel_2x(void)
{
  test_flat_flux(2, true);
}
void
test_flat_flux_ultra_rel_3x(void)
{
  test_flat_flux(3, true);
}
void
test_curved_vol_euler_1x(void)
{
  test_curved_vol(1, false);
}
void
test_curved_vol_euler_2x(void)
{
  test_curved_vol(2, false);
}
void
test_curved_vol_euler_3x(void)
{
  test_curved_vol(3, false);
}
void
test_curved_vol_ultra_rel_1x(void)
{
  test_curved_vol(1, true);
}
void
test_curved_vol_ultra_rel_2x(void)
{
  test_curved_vol(2, true);
}
void
test_curved_vol_ultra_rel_3x(void)
{
  test_curved_vol(3, true);
}
void
test_curved_flux_euler_1x(void)
{
  test_curved_flux(1, false);
}
void
test_curved_flux_euler_2x(void)
{
  test_curved_flux(2, false);
}
void
test_curved_flux_euler_3x(void)
{
  test_curved_flux(3, false);
}
void
test_curved_flux_ultra_rel_1x(void)
{
  test_curved_flux(1, true);
}
void
test_curved_flux_ultra_rel_2x(void)
{
  test_curved_flux(2, true);
}
void
test_curved_flux_ultra_rel_3x(void)
{
  test_curved_flux(3, true);
}
void
test_curved_balance_euler_1x(void)
{
  test_curved_balance(1, false);
}
void
test_curved_balance_euler_2x(void)
{
  test_curved_balance(2, false);
}
void
test_curved_balance_euler_3x(void)
{
  test_curved_balance(3, false);
}
void
test_curved_balance_ultra_rel_1x(void)
{
  test_curved_balance(1, true);
}
void
test_curved_balance_ultra_rel_2x(void)
{
  test_curved_balance(2, true);
}
void
test_curved_balance_ultra_rel_3x(void)
{
  test_curved_balance(3, true);
}
void
test_horizon_flux_euler(void)
{
  test_horizon_flux(false);
}
void
test_horizon_flux_ultra_rel(void)
{
  test_horizon_flux(true);
}

void
test_flat_limiter_euler_1x(void)
{
  test_flat_limiter(1, false);
}
void
test_flat_limiter_euler_2x(void)
{
  test_flat_limiter(2, false);
}
void
test_flat_limiter_euler_3x(void)
{
  test_flat_limiter(3, false);
}
void
test_flat_limiter_ultra_rel_1x(void)
{
  test_flat_limiter(1, true);
}
void
test_flat_limiter_ultra_rel_2x(void)
{
  test_flat_limiter(2, true);
}
void
test_flat_limiter_ultra_rel_3x(void)
{
  test_flat_limiter(3, true);
}
void
test_curved_limiter_euler_1x(void)
{
  test_curved_limiter(1, false);
}
void
test_curved_limiter_euler_2x(void)
{
  test_curved_limiter(2, false);
}
void
test_curved_limiter_euler_3x(void)
{
  test_curved_limiter(3, false);
}
void
test_curved_limiter_ultra_rel_1x(void)
{
  test_curved_limiter(1, true);
}
void
test_curved_limiter_ultra_rel_2x(void)
{
  test_curved_limiter(2, true);
}
void
test_curved_limiter_ultra_rel_3x(void)
{
  test_curved_limiter(3, true);
}

// Node values of q, the state W of a cell divided by sqrt(gamma) at the interior nodes with the
// momentum by its components along the legs of the frame of each node.
static void
test_limiter_q_nodal(
  const struct gr_eqn_test *et, const struct gkyl_gr_node_geom *geom, const double *fluid,
  double qn[5][8]
)
{
  int nb = et->basis.num_basis;
  gr_fluid_vars_nodal_t to_nodal = gr_fluid_vars_to_nodal_kernels[et->cdim - 1];
  double inv[3][3];
  for (int m = 0; m < et->num_eq; ++m) {
    to_nodal(&fluid[m * nb], qn[m]);
  }
  for (int n = 0; n < nb; ++n) {
    const struct gkyl_gr_face_frame *frame = &geom[n].frame;
    double sqrt_det = sqrt(gkyl_gr_metric_point_inv(&geom[n].metric, inv));
    double mom[3] = {qn[1][n], qn[2][n], qn[3][n]};
    qn[1][n] = mom[0] * frame->norm[0] + mom[1] * frame->norm[1] + mom[2] * frame->norm[2];
    qn[2][n] = mom[0] * frame->tau1[0] + mom[1] * frame->tau1[1] + mom[2] * frame->tau1[2];
    qn[3][n] = mom[0] * frame->tau2[0] + mom[1] * frame->tau2[1] + mom[2] * frame->tau2[2];
    for (int m = 0; m < et->num_eq; ++m) {
      qn[m][n] = qn[m][n] / sqrt_det;
    }
  }
}

// Kerr spacetime: the limiter of the updater acts on q, the state W divided by sqrt(gamma) at the
// interior nodes with the momentum by its components along the legs of the frame of each node.
// (1) A q linear in the coordinates about an admissible state of the center of the
// grid: the limiter leaves W unchanged to round-off.
// (1b) The same q in the local cells, the ghost cells holding copies of their boundary cells, and
// the ghost rules of the 2 cdim edges: the ghost rules set the ghost cell averages of q and W is
// unchanged to round-off, while ghost rules that set those of W before the limiter clip it.
// (2) Random cells: the cell averages of W are unchanged bitwise, and q of the limited W at the
// nodes differs from the limited q by a constant per cell and component.
static void
test_curved_limiter_q(int cdim, bool is_ultra_rel)
{
  struct gr_eqn_test et = gr_eqn_test_new(cdim, is_ultra_rel, 0, true);
  int nb = et.basis.num_basis, ne = et.num_eq, ncomp = ne * nb;
  gr_fluid_vars_nodal_t to_nodal = gr_fluid_vars_to_nodal_kernels[cdim - 1];
  gr_fluid_vars_nodal_t to_modal = gr_fluid_vars_to_modal_kernels[cdim - 1];
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, ncomp, et.local_ext.volume);
  struct gkyl_array *fluid0 = gkyl_array_new(GKYL_DOUBLE, ncomp, et.local_ext.volume);
  struct gkyl_array *q = gkyl_array_new(GKYL_DOUBLE, ncomp, et.local_ext.volume);

  // (1) q at the center of the grid, of slopes 0.03 q[0] (d + 1) per unit length along d.
  double xm[3] = {0.0, 0.0, 0.0}, vel[3] = {0.1, 0.05, -0.05}, q0[5], inv[3][3];
  for (int d = 0; d < cdim; ++d) {
    xm[d] = 0.5 * (et.grid.lower[d] + et.grid.upper[d]);
  }
  struct gkyl_gr_metric_point mp0;
  gkyl_gr_spacetime_metric_point(et.spacetime, 0.0, xm[0], xm[1], xm[2], &mp0);
  if (is_ultra_rel) {
    gkyl_wv_gr_ultra_rel_euler_cons_vars(et.wv, &mp0, 1.0, vel, q0);
  } else {
    gkyl_wv_gr_euler_cons_vars(et.wv, &mp0, 1.0, 0.5, vel, q0);
  }
  double sqrt_det0 = sqrt(gkyl_gr_metric_point_inv(&mp0, inv));
  for (int m = 0; m < ne; ++m) {
    q0[m] = q0[m] / sqrt_det0;
  }
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &et.local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&et.local_ext, iter.idx);
    const struct gkyl_gr_node_geom *geom = gkyl_array_cfetch(et.node_geom, loc);
    double *f = gkyl_array_fetch(fluid, loc), xc[3], wn[5][8];
    gkyl_rect_grid_cell_center(&et.grid, iter.idx, xc);
    for (int n = 0; n < nb; ++n) {
      double sqrt_det = sqrt(gkyl_gr_metric_point_inv(&geom[n].metric, inv)), qn[5];
      for (int m = 0; m < ne; ++m) {
        qn[m] = q0[m];
        for (int d = 0; d < cdim; ++d) {
          double z = ((n >> (cdim - 1 - d)) & 1) ? 1.0 / sqrt(3.0) : -1.0 / sqrt(3.0);
          double x = xc[d] + 0.5 * et.grid.dx[d] * z;
          qn[m] += (m % 2 ? -0.03 : 0.03) * q0[0] * (d + 1) * (x - xm[d]);
        }
        wn[m][n] = sqrt_det * qn[m];
      }
      // The momentum of W: index down in the coordinate basis.
      double recip[3][3];
      gkyl_gr_metric_point_recip_triple(
        geom[n].frame.norm, geom[n].frame.tau1, geom[n].frame.tau2, recip[0], recip[1], recip[2]
      );
      for (int i = 0; i < 3; ++i) {
        wn[1 + i][n] = sqrt_det * (qn[1] * recip[0][i] + qn[2] * recip[1][i] + qn[3] * recip[2][i]);
      }
    }
    for (int m = 0; m < ne; ++m) {
      to_modal(wn[m], &f[m * nb]);
    }
  }
  gkyl_array_copy(fluid0, fluid);
  gkyl_dg_calc_gr_fluid_vars_limiter(et.calc, &et.local, 0, 0, fluid);
  double change_linear = array_diff(&et.local, fluid, fluid0);
  TEST_CHECK(change_linear < 1.0e-14);
  TEST_MSG("linear q: W changes by %g", change_linear);

  // (1b) Ghost cells: copies of their boundary cells, and the ghost rules of every edge.
  int ghost_w[3] = {1, 1, 1}, num_ghost = 0;
  struct gkyl_range skin_r[6], ghost_r[6];
  struct gkyl_dg_limiter_ghost *lim_ghost[6];
  for (int d = 0; d < cdim; ++d) {
    for (int e = 0; e < 2; ++e) {
      enum gkyl_edge_loc edge = e == 0 ? GKYL_LOWER_EDGE : GKYL_UPPER_EDGE;
      gkyl_skin_ghost_ranges(
        &skin_r[num_ghost], &ghost_r[num_ghost], d, edge, &et.local_ext, ghost_w
      );
      lim_ghost[num_ghost] = gkyl_dg_limiter_ghost_inew(&(struct gkyl_dg_limiter_ghost_inp){
        .dir = d,
        .edge = edge,
        .num_comp = ne,
        .num_basis = nb,
        .range = &et.local,
        .range_ext = &et.local_ext,
        .ghost_r = &ghost_r[num_ghost],
      });
      int idx_b[GKYL_MAX_DIM];
      gkyl_range_iter_init(&iter, &ghost_r[num_ghost]);
      while (gkyl_range_iter_next(&iter)) {
        for (int k = 0; k < cdim; ++k) {
          idx_b[k] = iter.idx[k];
        }
        idx_b[d] = e == 0 ? et.local.lower[d] : et.local.upper[d];
        const double *fb = gkyl_array_cfetch(fluid0, gkyl_range_idx(&et.local_ext, idx_b));
        double *fg = gkyl_array_fetch(fluid0, gkyl_range_idx(&et.local_ext, iter.idx));
        for (int k = 0; k < ncomp; ++k) {
          fg[k] = fb[k];
        }
      }
      num_ghost += 1;
    }
  }
  gkyl_array_copy(fluid, fluid0);
  gkyl_dg_calc_gr_fluid_vars_limiter(et.calc, &et.local, num_ghost, lim_ghost, fluid);
  double change_ghost_q = array_diff(&et.local, fluid, fluid0);
  gkyl_array_copy(q, fluid0);
  for (int i = 0; i < num_ghost; ++i) {
    gkyl_dg_limiter_ghost_advance(lim_ghost[i], q);
  }
  gkyl_dg_calc_gr_fluid_vars_limiter(et.calc, &et.local, 0, 0, q);
  double change_ghost_w = array_diff(&et.local, q, fluid0);
  TEST_CHECK(change_ghost_q < 1.0e-14);
  TEST_MSG("linear q, ghost rules on q: W changes by %g", change_ghost_q);
  TEST_CHECK(change_ghost_w > 1.0e-5);
  TEST_MSG("linear q, ghost rules on W: W changes by %g", change_ghost_w);
  for (int i = 0; i < num_ghost; ++i) {
    gkyl_dg_limiter_ghost_release(lim_ghost[i]);
  }

  // (2) Random cells, of slopes of a relative 0.05.
  uint64_t st = 13;
  random_fill(&et, 0.05, &st, fluid);
  gkyl_array_copy(fluid0, fluid);
  gkyl_range_iter_init(&iter, &et.local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&et.local_ext, iter.idx);
    const struct gkyl_gr_node_geom *geom = gkyl_array_cfetch(et.node_geom, loc);
    double *qc = gkyl_array_fetch(q, loc), qn[5][8];
    test_limiter_q_nodal(&et, geom, gkyl_array_cfetch(fluid, loc), qn);
    for (int m = 0; m < ne; ++m) {
      to_modal(qn[m], &qc[m * nb]);
    }
  }
  gkyl_dg_calc_gr_fluid_vars_limiter(et.calc, &et.local, 0, 0, fluid);
  gkyl_range_iter_init(&iter, &et.local);
  while (gkyl_range_iter_next(&iter)) {
    gr_fluid_vars_limiter_cell(et.calc, &et.local, iter.idx, q);
  }
  bool avg_kept = true;
  double spread = 0.0, scale = 0.0;
  gkyl_range_iter_init(&iter, &et.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&et.local, iter.idx);
    const struct gkyl_gr_node_geom *geom = gkyl_array_cfetch(et.node_geom, loc);
    const double *f = gkyl_array_cfetch(fluid, loc), *f0 = gkyl_array_cfetch(fluid0, loc);
    const double *qc = gkyl_array_cfetch(q, loc);
    double qwn[5][8];
    test_limiter_q_nodal(&et, geom, f, qwn);
    for (int m = 0; m < ne; ++m) {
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

  gkyl_array_release(fluid);
  gkyl_array_release(fluid0);
  gkyl_array_release(q);
  gr_eqn_test_release(&et);
}

void
test_curved_limiter_q_euler_1x(void)
{
  test_curved_limiter_q(1, false);
}
void
test_curved_limiter_q_euler_2x(void)
{
  test_curved_limiter_q(2, false);
}
void
test_curved_limiter_q_euler_3x(void)
{
  test_curved_limiter_q(3, false);
}
void
test_curved_limiter_q_ultra_rel_1x(void)
{
  test_curved_limiter_q(1, true);
}
void
test_curved_limiter_q_ultra_rel_2x(void)
{
  test_curved_limiter_q(2, true);
}
void
test_curved_limiter_q_ultra_rel_3x(void)
{
  test_curved_limiter_q(3, true);
}

TEST_LIST = {
  {"flat_vol_euler_1x", test_flat_vol_euler_1x},
  {"flat_vol_euler_2x", test_flat_vol_euler_2x},
  {"flat_vol_euler_3x", test_flat_vol_euler_3x},
  {"flat_vol_ultra_rel_1x", test_flat_vol_ultra_rel_1x},
  {"flat_vol_ultra_rel_2x", test_flat_vol_ultra_rel_2x},
  {"flat_vol_ultra_rel_3x", test_flat_vol_ultra_rel_3x},
  {"flat_flux_euler_1x", test_flat_flux_euler_1x},
  {"flat_flux_euler_2x", test_flat_flux_euler_2x},
  {"flat_flux_euler_3x", test_flat_flux_euler_3x},
  {"flat_flux_ultra_rel_1x", test_flat_flux_ultra_rel_1x},
  {"flat_flux_ultra_rel_2x", test_flat_flux_ultra_rel_2x},
  {"flat_flux_ultra_rel_3x", test_flat_flux_ultra_rel_3x},
  {"curved_vol_euler_1x", test_curved_vol_euler_1x},
  {"curved_vol_euler_2x", test_curved_vol_euler_2x},
  {"curved_vol_euler_3x", test_curved_vol_euler_3x},
  {"curved_vol_ultra_rel_1x", test_curved_vol_ultra_rel_1x},
  {"curved_vol_ultra_rel_2x", test_curved_vol_ultra_rel_2x},
  {"curved_vol_ultra_rel_3x", test_curved_vol_ultra_rel_3x},
  {"curved_flux_euler_1x", test_curved_flux_euler_1x},
  {"curved_flux_euler_2x", test_curved_flux_euler_2x},
  {"curved_flux_euler_3x", test_curved_flux_euler_3x},
  {"curved_flux_ultra_rel_1x", test_curved_flux_ultra_rel_1x},
  {"curved_flux_ultra_rel_2x", test_curved_flux_ultra_rel_2x},
  {"curved_flux_ultra_rel_3x", test_curved_flux_ultra_rel_3x},
  {"curved_balance_euler_1x", test_curved_balance_euler_1x},
  {"curved_balance_euler_2x", test_curved_balance_euler_2x},
  {"curved_balance_euler_3x", test_curved_balance_euler_3x},
  {"curved_balance_ultra_rel_1x", test_curved_balance_ultra_rel_1x},
  {"curved_balance_ultra_rel_2x", test_curved_balance_ultra_rel_2x},
  {"curved_balance_ultra_rel_3x", test_curved_balance_ultra_rel_3x},
  {"horizon_flux_euler", test_horizon_flux_euler},
  {"horizon_flux_ultra_rel", test_horizon_flux_ultra_rel},
  {"flat_limiter_euler_1x", test_flat_limiter_euler_1x},
  {"flat_limiter_euler_2x", test_flat_limiter_euler_2x},
  {"flat_limiter_euler_3x", test_flat_limiter_euler_3x},
  {"flat_limiter_ultra_rel_1x", test_flat_limiter_ultra_rel_1x},
  {"flat_limiter_ultra_rel_2x", test_flat_limiter_ultra_rel_2x},
  {"flat_limiter_ultra_rel_3x", test_flat_limiter_ultra_rel_3x},
  {"curved_limiter_euler_1x", test_curved_limiter_euler_1x},
  {"curved_limiter_euler_2x", test_curved_limiter_euler_2x},
  {"curved_limiter_euler_3x", test_curved_limiter_euler_3x},
  {"curved_limiter_ultra_rel_1x", test_curved_limiter_ultra_rel_1x},
  {"curved_limiter_ultra_rel_2x", test_curved_limiter_ultra_rel_2x},
  {"curved_limiter_ultra_rel_3x", test_curved_limiter_ultra_rel_3x},
  {"curved_limiter_q_euler_1x", test_curved_limiter_q_euler_1x},
  {"curved_limiter_q_euler_2x", test_curved_limiter_q_euler_2x},
  {"curved_limiter_q_euler_3x", test_curved_limiter_q_euler_3x},
  {"curved_limiter_q_ultra_rel_1x", test_curved_limiter_q_ultra_rel_1x},
  {"curved_limiter_q_ultra_rel_2x", test_curved_limiter_q_ultra_rel_2x},
  {"curved_limiter_q_ultra_rel_3x", test_curved_limiter_q_ultra_rel_3x},
  {NULL, NULL}
};
