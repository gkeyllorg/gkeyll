// Tests of the limiters of the DG fluids (gkyl_dg_fluid_limiter) at p = 1. All but those of the
// positivity limiter are tests of the characteristic slope limiter for the systems of flat space:
// Euler, isothermal Euler, the SR Euler equations of a gas with a rest-mass density and those of an
// ultra-relativistic gas. ctest_dg_gr_euler and ctest_dg_gr_euler_mapped test the slope limiter in
// curved spacetimes, and ctest_dg_euler_mapped in charts of flat space.
//   waves    : on single cells, for random states with tangential velocities, the limiter acts on
//              the amplitudes of the eigenvectors of the flux Jacobian: of a slope in two of them
//              it keeps the one that the neighbors support, up to what they support, and removes
//              the other; a slope whose amplitudes are all supported is kept bitwise, and one
//              without support is removed.
//   mixed    : Euler and isothermal Euler. A slope along the sweep direction of the momentum along
//              it that the neighbors do not support is removed: the sound waves that carry it lose
//              all of their slope and the fraction |removed| / (|slope| + sum |beta|) of each
//              amplitude beta of the mixed coefficients, which changes those of the density, of
//              that momentum and of the energy and leaves those of the tangential momenta. A
//              density slope above the support of the neighbors by a relative 1e-9 loses the
//              excess, and no mixed coefficient changes by more than twice the excess (the limiter
//              is continuous).
//   mirror   : random cells and their images under x -> -x (1x) and under the exchange of x and y
//              (2x and 3x) give limited states that are images of each other to round-off: the
//              limiter does not depend on the order of the directions.
//   maps     : on grids with a position map and mapped by a smooth mapc2p, a uniform physical state
//              does not change, and random states keep every cell average of the evolved state
//              bitwise while the limiter acts. With reflecting walls on the edges of direction 0
//              the cell averages are kept too.
//   average  : on a mapped grid in 1x, a steep density of an Euler gas at rest with a uniform
//              pressure, and a steep tangential momentum of an isothermal gas of uniform density,
//              each in one linearly degenerate wave: the limited difference between the two nodes
//              of a cell is 2/sqrt(3) times the smaller difference of its cell average with those
//              of its neighbors, the average of the values at the nodes with the Jacobian there as
//              the weight.
//   no_waves : random states on a smoothly mapped grid, with the cell averages of one cell outside
//              the admissible set (no real characteristic speeds): that cell takes the constant
//              physical state of its averages, every cell average is kept bitwise, and all cells
//              stay finite.
//   affine   : on the map x = b + R diag(s) xi, with a different stretch s_d in every direction and
//              a rotation R, the limited state is J times that of the grid without a map, with the
//              momentum rotated, to round-off, with and without reflecting walls on the edges of
//              direction 0.
//   polar    : on a polar grid, an axisymmetric state with a jump along the radius stays
//              axisymmetric to round-off: the frames of the limiter are those of the cell centers.
//   positivity: the positivity limiter against a bisection, on random cells with slopes of every
//              size. The differences of a cell from the constant physical state with its cell
//              averages, built here from the metric and the Jacobian at the nodes, are scaled by the
//              largest factors, first that of the density, then that of every component, for which
//              the density and the margin of the system stay above the floor at the points of the
//              cell: its vertices on a uniform grid and on one with a mapc2p, its volume and
//              surface nodes, with the metric there, in the cylindrical and spherical charts of flat
//              space, also next to an axis, the origin and the poles, and in the Kerr-Schild
//              coordinates of a black hole (the general relativistic systems). In the last two also
//              for a cold fast gas, whose constant physical state is inadmissible at some points of
//              the faces, which set no bound. The cell averages, the cells above the floors and the
//              cells whose constant physical state is inadmissible are kept bitwise, and the counts
//              are those of the three kinds of cells.
//   positivity_cold: the same limiter for cold relativistic gases, whose equation for the factor of
//              the slopes loses digits: the floor is met to a few times the round-off of the energy
//              and the slopes are not cut below the bound that the concavity of the margin gives.
//   mhd_smooth: ideal MHD and SR MHD (9 equations, the momentum and the magnetic field the two
//              vectors), with and without GLM: a state linear in the coordinates, with a strong
//              field, keeps its slopes in every direction. The margin of MHD is not homogeneous of
//              degree 1 in the state: the limiter takes it at the cell averages themselves.
//   mhd_waves: the same systems on single cells, with the eigenvectors of the frame headers at the
//              cell average in the frame of every direction: of a slope in two of the 9 waves the
//              limiter keeps the one that the neighbors support, up to what they support, and
//              removes the other (the eigensystem is that of the cell average, not of the
//              coefficient of the first basis function).
//   mhd_positivity: random cells with steep fields whose margin is negative at some vertices: the
//              cell averages are kept bitwise, the density and the margin at every vertex are at
//              or above the floor, and the factor of the slopes is that of a bisection, from below.
//   device   : on the GPU, the states of both limiters on the uniform and on the smoothly mapped
//              grid are those of the host.
#include <acutest.h>

#include <float.h>
#include <math.h>
#include <stdint.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_chart.h>
#include <gkyl_dg_array_mask.h>
#include <gkyl_dg_fluid_limiter.h>
#include <gkyl_dg_geom.h>
#include <gkyl_dg_limiter_ghost.h>
#include <gkyl_dg_metric_records.h>
#include <gkyl_gr_blackhole.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_gr_spacetime_eval.h>
#include <gkyl_mhd_frame.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_euler.h>
#include <gkyl_wv_gr_euler.h>
#include <gkyl_wv_gr_ultra_rel_euler.h>
#include <gkyl_wv_iso_euler.h>
#include <gkyl_wv_mhd.h>
#include <gkyl_wv_sr_euler.h>
#include <gkyl_wv_sr_euler_priv.h>
#include <gkyl_wv_sr_mhd.h>
#include <gkyl_wv_sr_mhd_priv.h>
#include <gkyl_wv_sr_ultra_rel_euler.h>
#include <gkyl_wv_sr_ultra_rel_euler_priv.h>

// Systems of the tests: [rho, S_i, E], [rho, S_i], [D, S_i, tau] and [E, S_i].
enum lim_system { LIM_EULER, LIM_ISO_EULER, LIM_SR_EULER, LIM_ULTRA_REL, LIM_NUM_SYSTEMS };
static const char *lim_system_names[LIM_NUM_SYSTEMS] = {
  "euler", "iso_euler", "sr_euler", "sr_ultra_rel_euler"
};

// Adiabatic index of the gases (the ultra-relativistic gas and Euler) and thermal speed of
// isothermal Euler; the relativistic gas has the equation of state of Synge.
static const double gas_gamma = 4.0 / 3.0, vt = 0.7;

// Uniform random number in [0, 1) (linear congruential generator).
static double
rnd(uint64_t *s)
{
  *s = *s * 6364136223846793005ULL + 1442695040888963407ULL;
  return (*s >> 11) * 0x1.0p-53;
}

static struct gkyl_wv_eqn *
lim_eqn_new(enum lim_system sys, bool use_gpu)
{
  switch (sys) {
    case LIM_EULER:
      return gkyl_wv_euler_new(gas_gamma, use_gpu);
    case LIM_ISO_EULER:
      return gkyl_wv_iso_euler_new(vt, use_gpu);
    case LIM_SR_EULER:
      return gkyl_wv_sr_euler_inew(&(struct gkyl_wv_sr_euler_inp){
        .eos = WV_SR_EULER_EOS_SYNGE,
        .gas_gamma = gas_gamma,
        .vdim = 3,
        .rp_type = WV_SR_EULER_RP_HLLC,
        .use_gpu = use_gpu,
      });
    default:
      return gkyl_wv_sr_ultra_rel_euler_inew(&(struct gkyl_wv_sr_ultra_rel_euler_inp){
        .gas_gamma = gas_gamma,
        .rp_type = WV_SR_ULTRA_REL_EULER_RP_HLLC,
        .use_gpu = use_gpu,
      });
  }
}

// Primitive variables of a state: the rest-frame density (the energy density of the
// ultra-relativistic gas), the velocity and the pressure (Euler and the relativistic gas).
struct lim_prim {
  double dens, v[3], p;
};

// Random primitive variables: a density in [0.5, 1.5], a temperature p/rho in [0.05, 5], and
// velocity components up to 1 (Euler systems) or a proper velocity up to 1.5 along x and 1 along y
// and z (relativistic systems).
static struct lim_prim
random_prim(enum lim_system sys, uint64_t *st)
{
  struct lim_prim w = {.dens = 0.5 + rnd(st)};
  w.p = w.dens * 0.05 * pow(100.0, rnd(st));
  bool is_rel = sys == LIM_SR_EULER || sys == LIM_ULTRA_REL;
  double u[3] = {3.0 * (rnd(st) - 0.5), 2.0 * (rnd(st) - 0.5), 2.0 * (rnd(st) - 0.5)};
  double gam = is_rel ? sqrt(1.0 + u[0] * u[0] + u[1] * u[1] + u[2] * u[2]) : 1.0;
  for (int i = 0; i < 3; ++i) {
    w.v[i] = u[i] / gam;
  }
  return w;
}

// State of primitive variables.
static void
lim_cons(enum lim_system sys, const struct gkyl_wv_eqn *eqn, const struct lim_prim *w, double *q)
{
  double v2 = w->v[0] * w->v[0] + w->v[1] * w->v[1] + w->v[2] * w->v[2];
  if (sys == LIM_SR_EULER) {
    double gam = 1.0 / sqrt(1.0 - v2);
    double u[3] = {gam * w->v[0], gam * w->v[1], gam * w->v[2]};
    gkyl_wv_sr_euler_cons_vars(eqn, w->dens, w->p / w->dens, u, q);
  } else if (sys == LIM_ULTRA_REL) {
    gkyl_wv_sr_ultra_rel_euler_cons_vars(eqn, w->dens, w->v, q);
  } else {
    q[0] = w->dens;
    for (int i = 0; i < 3; ++i) {
      q[1 + i] = w->dens * w->v[i];
    }
    if (sys == LIM_EULER) {
      q[4] = w->p / (gas_gamma - 1.0) + 0.5 * w->dens * v2;
    }
  }
}

// Flux along x of a state.
static void
lim_flux(enum lim_system sys, const struct gkyl_wv_eqn *eqn, const double *q, double *flux)
{
  if (sys == LIM_SR_EULER) {
    struct sr_euler_prim prim;
    sr_euler_prim_vars(&container_of(eqn, struct wv_sr_euler, eqn)->eos, q, &prim);
    sr_euler_flux(q, &prim, flux);
  } else if (sys == LIM_ULTRA_REL) {
    struct sr_ultra_rel_euler_prim prim;
    sr_ultra_rel_euler_prim_vars(gas_gamma, q, &prim);
    sr_ultra_rel_euler_flux(q, &prim, flux);
  } else {
    double vx = q[1] / q[0], p = vt * vt * q[0];
    if (sys == LIM_EULER) {
      p = (gas_gamma - 1.0) * (q[4] - 0.5 * (q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) / q[0]);
      flux[4] = (q[4] + p) * vx;
    }
    flux[0] = q[1];
    flux[1] = q[1] * vx + p;
    flux[2] = q[2] * vx;
    flux[3] = q[3] * vx;
  }
}

// Eigenvectors of the flux Jacobian along x at a state, as rows r[k], with their speeds lam[k]:
// r[0], r[1] the acoustic eigenvectors (for the relativistic gas those of Donat, Font, Ibanez &
// Marquina 1998), and the others the derivatives of the state along the density (not for the
// systems without an energy of their own, whose pressure follows from the density), v_y and v_z
// at fixed pressure and other velocity components (central differences). Returns their number.
static int
lim_eigvecs(
  enum lim_system sys, const struct gkyl_wv_eqn *eqn, const struct lim_prim *w, double r[5][5],
  double lam[5]
)
{
  const double *v = w->v;
  double v2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
  if (sys == LIM_SR_EULER) {
    const struct sr_euler_eos *eos = &container_of(eqn, struct wv_sr_euler, eqn)->eos;
    double hm1, dh, theta = w->p / w->dens, gam = 1.0 / sqrt(1.0 - v2);
    sr_euler_eos_hm1_dh(eos, theta, &hm1, &dh);
    double h = 1.0 + hm1;
    struct sr_euler_prim prim = {
      .rho = w->dens,
      .theta = theta,
      .u = {gam * v[0], gam * v[1], gam * v[2]},
      .w = gam,
      .h = h,
      .cs2 = sr_euler_cs2(theta, h, dh),
    };
    sr_euler_speeds(&prim, &lam[0], &lam[1]);
    for (int s = 0; s < 2; ++s) {
      double a = (1.0 - v[0] * v[0]) / (1.0 - v[0] * lam[s]);
      double rs[5] = {1.0, h * gam * a * lam[s], h * gam * v[1], h * gam * v[2], h * gam * a - 1.0};
      gkyl_copy_double_arr(5, rs, r[s]);
    }
  } else if (sys == LIM_ULTRA_REL) {
    struct sr_ultra_rel_euler_prim prim = {
      .e = w->dens,
      .p = (gas_gamma - 1.0) * w->dens,
      .v = {v[0], v[1], v[2]},
      .w2inv = 1.0 - v2,
    };
    double mid, half;
    sr_ultra_rel_euler_speeds_mid(gas_gamma, &prim, &mid, &half);
    for (int s = 0; s < 2; ++s) {
      lam[s] = s == 0 ? mid - half : mid + half;
      double t = (1.0 - lam[s] * v[0]) / (1.0 - v[0] * v[0]);
      double rs[4] = {1.0, lam[s], v[1] * t, v[2] * t};
      gkyl_copy_double_arr(4, rs, r[s]);
    }
  } else {
    double cs = sys == LIM_EULER ? sqrt(gas_gamma * w->p / w->dens) : vt;
    double enth = cs * cs / (gas_gamma - 1.0) + 0.5 * v2;
    for (int s = 0; s < 2; ++s) {
      double sgn = s == 0 ? -1.0 : 1.0;
      lam[s] = v[0] + sgn * cs;
      double rs[5] = {1.0, lam[s], v[1], v[2], enth + sgn * cs * v[0]};
      gkyl_copy_double_arr(sys == LIM_EULER ? 5 : 4, rs, r[s]);
    }
  }

  int num_eq = eqn->num_equations, num_vec = 2;
  for (int k = sys == LIM_EULER || sys == LIM_SR_EULER ? 0 : 1; k < 3; ++k) {
    double eps = 1.0e-5, qp[5], qm[5];
    struct lim_prim wp = *w, wm = *w;
    if (k == 0) {
      wp.dens += eps;
      wm.dens -= eps;
    } else {
      wp.v[k] += eps;
      wm.v[k] -= eps;
    }
    lim_cons(sys, eqn, &wp, qp);
    lim_cons(sys, eqn, &wm, qm);
    for (int m = 0; m < num_eq; ++m) {
      r[num_vec][m] = (qp[m] - qm[m]) / (2.0 * eps);
    }
    lam[num_vec] = v[0];
    num_vec += 1;
  }
  return num_vec;
}

// Largest magnitude of n values.
static double
max_of(int n, const double *a)
{
  double val = 0.0;
  for (int i = 0; i < n; ++i) {
    val = fmax(val, fabs(a[i]));
  }
  return val;
}

// |A r - lambda r| (largest component) by central differences of the flux along r, against the
// largest component of r.
static double
lim_eig_residual(
  enum lim_system sys, const struct gkyl_wv_eqn *eqn, const double *q, const double *r, double lam
)
{
  int num_eq = eqn->num_equations;
  double rmax = max_of(num_eq, r), eps = 1.0e-6 * max_of(num_eq, q) / rmax, res = 0.0;
  double qp[5], qm[5], fp[5], fm[5];
  for (int m = 0; m < num_eq; ++m) {
    qp[m] = q[m] + eps * r[m];
    qm[m] = q[m] - eps * r[m];
  }
  lim_flux(sys, eqn, qp, fp);
  lim_flux(sys, eqn, qm, fm);
  for (int m = 0; m < num_eq; ++m) {
    res = fmax(res, fabs((fp[m] - fm[m]) / (2.0 * eps) - lam * r[m]));
  }
  return res / rmax;
}

// Input of a grid and its limiter. Without map and jacob_pos the grid has no map.
struct lim_test_inp {
  enum lim_system sys;
  int cdim;
  double lower[3], upper[3];
  int cells[3];
  evalf_t map; // Map of the grid (mapc2p) and its context.
  void *map_ctx;
  bool has_pos_map; // Whether the grid has a position map, of a random Jacobian in every cell.
  double limiter_fac;
  bool has_walls; // Whether the edges of direction 0 have the ghost averages of reflecting walls.
  int excised_idx; // First index of a slab of excised cells (0: no excised cells).
  enum gkyl_dg_fluid_flux_bc excision_bc; // Flux boundary condition of their surface.
  bool use_gpu;
};

// The grid, its geometry and its limiter.
struct lim_test {
  enum lim_system sys;
  int cdim, num_eq, num_basis, num_ghost;
  struct gkyl_basis basis;
  struct gkyl_rect_grid grid;
  struct gkyl_range local, local_ext;
  double node[8][3], psi[8][8]; // Interior nodes of the reference cell and basis functions there.
  struct gkyl_wv_eqn *eqn;
  struct gkyl_wave_geom *geom;
  struct gkyl_dg_geom *dg_geom; // 0 without mapc2p.
  struct gkyl_array *jacob_pos; // 0 without a position map.
  struct gkyl_dg_metric_records *records;
  struct gkyl_dg_fluid_limiter *up;
  struct gkyl_dg_limiter_ghost *lim_ghost[2];
  struct gkyl_dg_array_mask *mask; // 0 without excised cells.
};

static void
lim_test_init(struct lim_test *lt, const struct lim_test_inp *inp)
{
  int cdim = inp->cdim, nghost[3] = {1, 1, 1};
  *lt = (struct lim_test){.sys = inp->sys, .cdim = cdim};
  gkyl_cart_modal_serendip(&lt->basis, cdim, 1);
  lt->num_basis = lt->basis.num_basis;
  gkyl_rect_grid_init(&lt->grid, cdim, inp->lower, inp->upper, inp->cells);
  gkyl_create_grid_ranges(&lt->grid, nghost, &lt->local_ext, &lt->local);
  for (int n = 0; n < lt->num_basis; ++n) {
    for (int d = 0; d < cdim; ++d) {
      lt->node[n][d] = (n / (1 << (cdim - 1 - d))) % 2 ? 1.0 / sqrt(3.0) : -1.0 / sqrt(3.0);
    }
    lt->basis.eval(lt->node[n], lt->psi[n]);
  }
  lt->eqn = lim_eqn_new(inp->sys, inp->use_gpu);
  lt->num_eq = lt->eqn->num_equations;
  lt->geom = gkyl_wave_geom_new(&lt->grid, &lt->local_ext, inp->map, inp->map_ctx, inp->use_gpu);
  if (inp->map) {
    lt->dg_geom = gkyl_dg_geom_new(&(struct gkyl_dg_geom_inp){
      .grid = &lt->grid,
      .range = &lt->local_ext,
      .nquad = 2,
      .ncurl = 3,
      .mapc2p = inp->map,
      .ctx = inp->map_ctx,
    });
  }
  if (inp->has_pos_map) {
    uint64_t st = 3;
    double jac[3][16];
    for (int d = 0; d < cdim; ++d) {
      for (int i = 0; i < 16; ++i) {
        jac[d][i] = 0.6 + rnd(&st);
      }
    }
    lt->jacob_pos = gkyl_array_new(GKYL_DOUBLE, cdim * lt->num_basis, lt->local_ext.volume);
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &lt->local_ext);
    while (gkyl_range_iter_next(&iter)) {
      double *jac_d = gkyl_array_fetch(lt->jacob_pos, gkyl_range_idx(&lt->local_ext, iter.idx));
      for (int d = 0; d < cdim; ++d) {
        for (int k = 0; k < lt->num_basis; ++k) {
          jac_d[d * lt->num_basis + k] = jac[d][iter.idx[d]];
        }
      }
    }
  }
  lt->records = gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
    .grid = &lt->grid,
    .conf_basis = &lt->basis,
    .range = &lt->local_ext,
    .dg_geom = lt->dg_geom,
    .jacob_pos = lt->jacob_pos,
    .with_center = true,
    .use_gpu = inp->use_gpu,
  });
  if (inp->excised_idx) {
    // The cells with first index excised_idx are excised.
    struct gkyl_array *indicator = gkyl_array_new(GKYL_DOUBLE, 1, lt->local_ext.volume);
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &lt->local_ext);
    while (gkyl_range_iter_next(&iter)) {
      double *ind = gkyl_array_fetch(indicator, gkyl_range_idx(&lt->local_ext, iter.idx));
      ind[0] = iter.idx[0] == inp->excised_idx ? 0.0 : pow(sqrt(2.0), cdim);
    }
    lt->mask = gkyl_dg_array_mask_new((struct gkyl_dg_array_mask_inp){
      .type = GKYL_DG_ARRAY_MASK_C0_GREATER,
      .threshold = 0.5,
      .conf_rng = &lt->local_ext,
      .conf_rng_ext = &lt->local_ext,
    });
    gkyl_dg_array_mask_advance(lt->mask, indicator);
    gkyl_array_release(indicator);
  }
  lt->up = gkyl_dg_fluid_limiter_inew(&(struct gkyl_dg_fluid_limiter_inp){
    .wv_eqn = lt->eqn,
    .cbasis = &lt->basis,
    .range = &lt->local_ext,
    .records = lt->records,
    .limiter_fac = inp->limiter_fac,
    .mask = lt->mask,
    .excision_bc = inp->excision_bc,
    .use_gpu = inp->use_gpu,
  });
  for (int e = 0; e < 2 && inp->has_walls; ++e) {
    enum gkyl_edge_loc edge = e == 0 ? GKYL_LOWER_EDGE : GKYL_UPPER_EDGE;
    struct gkyl_range skin_r, ghost_r;
    gkyl_skin_ghost_ranges(&skin_r, &ghost_r, 0, edge, &lt->local_ext, nghost);
    lt->lim_ghost[lt->num_ghost++] = gkyl_dg_limiter_ghost_inew(&(struct gkyl_dg_limiter_ghost_inp){
      .dir = 0,
      .edge = edge,
      .num_comp = lt->num_eq,
      .num_basis = lt->num_basis,
      .wall_geom = lt->geom,
      .wall_vec_comp = 1,
      .range = &lt->local,
      .range_ext = &lt->local_ext,
      .ghost_r = &ghost_r,
      .use_gpu = inp->use_gpu,
    });
  }
}

static void
lim_test_release(struct lim_test *lt)
{
  for (int i = 0; i < lt->num_ghost; ++i) {
    gkyl_dg_limiter_ghost_release(lt->lim_ghost[i]);
  }
  gkyl_dg_fluid_limiter_release(lt->up);
  if (lt->mask) {
    gkyl_dg_array_mask_release(lt->mask);
  }
  gkyl_dg_metric_records_release(lt->records);
  if (lt->jacob_pos) {
    gkyl_array_release(lt->jacob_pos);
  }
  if (lt->dg_geom) {
    gkyl_dg_geom_release(lt->dg_geom);
  }
  gkyl_wave_geom_release(lt->geom);
  gkyl_wv_eqn_release(lt->eqn);
}

static struct gkyl_array *
lim_array_new(const struct lim_test *lt)
{
  return gkyl_array_new(GKYL_DOUBLE, lt->num_eq * lt->num_basis, lt->local_ext.volume);
}

static void
lim_apply(const struct lim_test *lt, const struct gkyl_range *range, struct gkyl_array *fluid)
{
  gkyl_dg_fluid_limiter_slope(lt->up, range, lt->num_ghost, lt->lim_ghost, fluid);
}

// Evolved state of a cell whose physical state takes the values phys (its momentum along the
// Cartesian axes) at the nodes: the expansion that takes the values J phys there.
static void
lim_set_cell(
  const struct lim_test *lt, long loc, const double phys[8][5], double *GKYL_RESTRICT fluid
)
{
  int nb = lt->num_basis;
  const struct gkyl_dg_map_vol *map =
    gkyl_array_cfetch(lt->records->vol_map, lt->records->map_stride * loc);
  for (int m = 0; m < lt->num_eq; ++m) {
    for (int k = 0; k < nb; ++k) {
      fluid[m * nb + k] = 0.0;
      for (int n = 0; n < nb; ++n) {
        fluid[m * nb + k] += phys[n][m] / map[n].rjac * lt->psi[n][k];
      }
    }
  }
}

// States of random primitive variables at every node of every cell, also of the ghost cells.
static void
lim_random_state(const struct lim_test *lt, uint64_t seed, struct gkyl_array *fluid)
{
  for (long loc = 0; loc < lt->local_ext.volume; ++loc) {
    double phys[8][5];
    for (int n = 0; n < lt->num_basis; ++n) {
      struct lim_prim w = random_prim(lt->sys, &seed);
      lim_cons(lt->sys, lt->eqn, &w, phys[n]);
    }
    lim_set_cell(lt, loc, phys, gkyl_array_fetch(fluid, loc));
  }
}

// Largest difference of two arrays over a range.
static double
max_diff(const struct gkyl_range *range, const struct gkyl_array *a, const struct gkyl_array *b)
{
  double diff = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(range, iter.idx);
    const double *a_d = gkyl_array_cfetch(a, loc), *b_d = gkyl_array_cfetch(b, loc);
    for (int k = 0; k < a->ncomp; ++k) {
      diff = fmax(diff, fabs(a_d[k] - b_d[k]));
    }
  }
  return diff;
}

// Largest magnitude in an array.
static double
max_abs(const struct gkyl_array *a)
{
  double val = 0.0;
  for (long loc = 0; loc < a->size; ++loc) {
    val = fmax(val, max_of(a->ncomp, gkyl_array_cfetch(a, loc)));
  }
  return val;
}

// Limit the middle cell of a grid of 3^cdim cells without a map, in which the slope along d is
// slope, all cells carrying the average q except the two neighbors along d, whose averages are
// offset so that fac times their differences with the middle cell are diff. Returns the limited
// slope; checks that every other coefficient of the middle cell is untouched.
static void
waves_run_cell(
  const struct lim_test *lt, double fac, int d, const double *q, const double *slope,
  const double *diff, struct gkyl_array *fluid, double *out
)
{
  int nb = lt->num_basis, ncomp = lt->num_eq * nb, mid[3] = {2, 2, 2}, idx_nb[3] = {2, 2, 2};
  for (long loc = 0; loc < fluid->size; ++loc) {
    double *fluid_d = gkyl_array_fetch(fluid, loc);
    for (int k = 0; k < ncomp; ++k) {
      fluid_d[k] = k % nb == 0 ? q[k / nb] * sqrt((double)nb) : 0.0;
    }
  }
  double *fluid_c = gkyl_array_fetch(fluid, gkyl_range_idx(&lt->local_ext, mid)), before[5 * 8];
  for (int e = -1; e <= 1; e += 2) {
    idx_nb[d] = 2 + e;
    double *fluid_n = gkyl_array_fetch(fluid, gkyl_range_idx(&lt->local_ext, idx_nb));
    for (int m = 0; m < lt->num_eq; ++m) {
      fluid_n[m * nb] += e * diff[m] / fac;
    }
  }
  for (int m = 0; m < lt->num_eq; ++m) {
    fluid_c[m * nb + 1 + d] = slope[m];
  }
  gkyl_copy_double_arr(ncomp, fluid_c, before);
  struct gkyl_range middle;
  gkyl_sub_range_init(&middle, &lt->local_ext, mid, mid);
  lim_apply(lt, &middle, fluid);
  double others = 0.0;
  for (int k = 0; k < ncomp; ++k) {
    if (k % nb == 1 + d) {
      out[k / nb] = fluid_c[k];
    } else {
      others = fmax(others, fabs(fluid_c[k] - before[k]));
    }
  }
  TEST_CHECK(others < 1.0e-15 * max_of(ncomp, before));
}

// Random sign times a magnitude in [0.5, 1.5].
static double
random_amp(uint64_t *st)
{
  double sgn = rnd(st) < 0.5 ? -1.0 : 1.0;
  return sgn * (0.5 + rnd(st));
}

// Characteristic limiter on single cells, for random states with tangential velocities in every
// direction, with limiter_fac = 0.4:
// - the vectors of lim_eigvecs are eigenvectors (central differences of the flux, 1e-6);
// - for every pair of them (a, b), the slope alpha r_a + beta r_b with neighbor differences
//   0.5 alpha r_a - beta r_b keeps 0.5 alpha r_a (the minmod of the amplitudes of b, of differing
//   signs, is zero): the limiter decomposes on these eigenvectors, the middle wave by its
//   primitive amplitudes;
// - a slope with all amplitudes and neighbor differences of the same signs and larger is kept
//   bitwise, and with zero neighbor differences it is removed to round-off.
static void
test_waves_case(enum lim_system sys, int cdim)
{
  double fac = 0.4;
  struct lim_test lt;
  lim_test_init(
    &lt,
    &(struct lim_test_inp){
      .sys = sys,
      .cdim = cdim,
      .upper = {1.0, 1.0, 1.0},
      .cells = {3, 3, 3},
      .limiter_fac = fac,
    }
  );
  struct gkyl_array *fluid = lim_array_new(&lt);
  // Frames of the directions (one element for all cells of a grid without a map).
  const struct gkyl_gr_face_frame *frame = gkyl_array_cfetch(lt.records->center, 0);

  int ne = lt.num_eq, n_kept = 0, n_cases = 0;
  uint64_t st = 17 + cdim;
  double max_eig = 0.0, max_pair = 0.0, max_zero = 0.0;
  for (int t = 0; t < 20; ++t) {
    struct lim_prim w = random_prim(sys, &st);
    double q_loc[5], r[5][5], lam[5];
    lim_cons(sys, lt.eqn, &w, q_loc);
    int num_vec = lim_eigvecs(sys, lt.eqn, &w, r, lam);
    TEST_CHECK(num_vec == ne);
    for (int k = 0; k < ne; ++k) {
      max_eig = fmax(max_eig, lim_eig_residual(sys, lt.eqn, q_loc, r[k], lam[k]));
      double scale = 0.01 * max_of(ne, q_loc) / max_of(ne, r[k]);
      for (int m = 0; m < ne; ++m) {
        r[k][m] *= scale;
      }
    }
    for (int d = 0; d < cdim; ++d) {
      // The state and the vectors, from the frame of the direction to the Cartesian axes.
      const double *legs[3] = {frame[d].norm, frame[d].tau1, frame[d].tau2};
      double q[5], rg[5][5];
      for (int k = 0; k <= ne; ++k) {
        const double *in = k < ne ? r[k] : q_loc;
        double *out = k < ne ? rg[k] : q;
        gkyl_copy_double_arr(ne, in, out);
        for (int i = 0; i < 3; ++i) {
          out[1 + i] = in[1] * legs[0][i] + in[2] * legs[1][i] + in[3] * legs[2][i];
        }
      }
      double slope[5], diff[5], out[5];
      for (int ab = 0; ab < ne * ne; ++ab) {
        int a = ab / ne, b = ab % ne;
        if (a == b) {
          continue;
        }
        double alpha = random_amp(&st), beta = random_amp(&st), err = 0.0;
        for (int m = 0; m < ne; ++m) {
          slope[m] = alpha * rg[a][m] + beta * rg[b][m];
          diff[m] = 0.5 * alpha * rg[a][m] - beta * rg[b][m];
        }
        waves_run_cell(&lt, fac, d, q, slope, diff, fluid, out);
        for (int m = 0; m < ne; ++m) {
          err = fmax(err, fabs(out[m] - 0.5 * alpha * rg[a][m]));
        }
        max_pair = fmax(max_pair, err / max_of(ne, slope));
      }
      // All amplitudes: neighbor differences 1.5 to 2.5 times larger, then zero.
      for (int m = 0; m < ne; ++m) {
        slope[m] = diff[m] = 0.0;
      }
      for (int k = 0; k < ne; ++k) {
        double c = random_amp(&st), g = 1.5 + rnd(&st);
        for (int m = 0; m < ne; ++m) {
          slope[m] += c * rg[k][m];
          diff[m] += g * c * rg[k][m];
        }
      }
      waves_run_cell(&lt, fac, d, q, slope, diff, fluid, out);
      bool is_kept = true;
      for (int m = 0; m < ne; ++m) {
        is_kept = is_kept && out[m] == slope[m];
        diff[m] = 0.0;
      }
      n_kept += is_kept;
      n_cases += 1;
      waves_run_cell(&lt, fac, d, q, slope, diff, fluid, out);
      max_zero = fmax(max_zero, max_of(ne, out) / max_of(ne, slope));
    }
  }
  const char *name = lim_system_names[sys];
  TEST_CHECK(max_eig < 1.0e-6);
  TEST_MSG("%dx %s: eigenvector residual %g", cdim, name, max_eig);
  TEST_CHECK(max_pair < 1.0e-8);
  TEST_MSG("%dx %s: pair limiting error %g of the slope", cdim, name, max_pair);
  TEST_CHECK(n_kept == n_cases);
  TEST_MSG("%dx %s: %d of %d supported slopes kept bitwise", cdim, name, n_kept, n_cases);
  TEST_CHECK(max_zero < 1.0e-11);
  TEST_MSG("%dx %s: %g of the slope left without support", cdim, name, max_zero);

  gkyl_array_release(fluid);
  lim_test_release(&lt);
}

static void
test_waves(void)
{
  for (int sys = 0; sys < LIM_NUM_SYSTEMS; ++sys) {
    for (int cdim = 1; cdim <= 3; ++cdim) {
      test_waves_case(sys, cdim);
    }
  }
}

// Mixed coefficients that the limiter leaves after removing an unsupported slope s of the normal
// momentum of a uniform state at rest with the same mixed coefficients h in every component: the
// two sound waves (amplitudes -+ s / (2 a) of the slope and beta_m, beta_p of each mixed
// coefficient) lose the fraction (s / (2 a)) / (s / (2 a) + num_mixed |beta|) of each mixed
// amplitude. out: [density, normal momentum, energy] (the tangential momenta keep h). a is the
// sound speed, enth the enthalpy per mass (energy row of the sound eigenvectors).
static void
mixed_expected(
  double s, double h, int num_mixed, double a, double beta_m, double beta_p, double enth,
  double out[3]
)
{
  double amp = s / (2.0 * a);
  double dbeta_m = amp / (amp + num_mixed * fabs(beta_m)) * beta_m;
  double dbeta_p = amp / (amp + num_mixed * fabs(beta_p)) * beta_p;
  out[0] = h - (dbeta_m + dbeta_p);
  out[1] = h - a * (dbeta_p - dbeta_m);
  out[2] = h - enth * (dbeta_m + dbeta_p);
}

static void
test_mixed_case(enum lim_system sys, int cdim)
{
  struct lim_test lt;
  lim_test_init(
    &lt,
    &(struct lim_test_inp){.sys = sys, .cdim = cdim, .upper = {1.0, 1.0, 1.0}, .cells = {4, 4, 4}}
  );
  int nb = lt.num_basis, ne = lt.num_eq, num_mixed = nb - 1 - cdim, idx_cell[3] = {2, 2, 2};
  double c0 = sqrt((double)nb), slope = 0.05, mixed = 0.1;
  struct gkyl_array *fluid = lim_array_new(&lt);
  double *fluid_d = gkyl_array_fetch(fluid, gkyl_range_idx(&lt.local_ext, idx_cell));

  // Sound speed and enthalpy of the gas at rest with rho = 1 (and E = 1), and the sound amplitudes
  // of mixed coefficients that are all equal to mixed.
  double g1 = gas_gamma - 1.0, enth = gas_gamma, a = sqrt(g1 * enth), a4 = 0.0;
  if (sys == LIM_ISO_EULER) {
    a = vt;
  } else {
    a4 = g1 / (a * a) * (enth - 1.0) * mixed;
  }
  double beta_m = 0.5 * (a * mixed - mixed - a * a4) / a;
  double beta_p = 0.5 * (a * mixed + mixed - a * a4) / a;
  double expected[3];
  mixed_expected(slope, mixed, num_mixed, a, beta_m, beta_p, enth, expected);

  for (int dir = 0; dir < cdim; ++dir) {
    // A uniform gas at rest, and in one cell a slope along dir of the momentum along dir, which its
    // neighbors do not support, and the same mixed coefficients in all components.
    for (long loc = 0; loc < fluid->size; ++loc) {
      double *q = gkyl_array_fetch(fluid, loc);
      for (int k = 0; k < ne * nb; ++k) {
        q[k] = k == 0 || k == 4 * nb ? c0 : 0.0;
      }
    }
    fluid_d[(1 + dir) * nb + 1 + dir] = slope;
    for (int m = 0; m < ne; ++m) {
      for (int k = cdim + 1; k < nb; ++k) {
        fluid_d[m * nb + k] = mixed;
      }
    }
    lim_apply(&lt, &lt.local, fluid);

    TEST_CHECK(fabs(fluid_d[(1 + dir) * nb + 1 + dir]) < 1.0e-15);
    for (int m = 0; m < ne; ++m) {
      for (int k = cdim + 1; k < nb; ++k) {
        double ex = m == 0       ? expected[0] :
                    m == 1 + dir ? expected[1] :
                    m == 4       ? expected[2] :
                                   mixed;
        TEST_CHECK(fabs(fluid_d[m * nb + k] - ex) < 1.0e-14);
        TEST_MSG(
          "%s sweep %d, component %d, coefficient %d: %.17g, expected %.17g", lim_system_names[sys],
          dir, m, k, fluid_d[m * nb + k], ex
        );
      }
    }
    TEST_CHECK(fluid_d[0] == c0 && (ne == 4 || fluid_d[4 * nb] == c0));

    // A density ramp along dir across all cells (the differences of neighboring averages over
    // sqrt(3), the estimate of a slope of the limiter, are support) and in the cell a density slope
    // above the support by a relative 1e-9: the slope loses the excess, and no mixed coefficient
    // changes by more than twice the excess (to round-off: the excess is in one wave with an
    // energy of its own, and in the two sound waves without one).
    double ramp = 0.02, support = ramp * c0 / sqrt(3.0), excess = 1.0e-9 * support;
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &lt.local_ext);
    while (gkyl_range_iter_next(&iter)) {
      double *q = gkyl_array_fetch(fluid, gkyl_range_idx(&lt.local_ext, iter.idx));
      for (int k = 0; k < ne * nb; ++k) {
        q[k] = k == 4 * nb ? c0 : 0.0;
      }
      q[0] = (1.0 + ramp * iter.idx[dir]) * c0;
    }
    fluid_d[1 + dir] = support + excess;
    for (int m = 0; m < ne; ++m) {
      for (int k = cdim + 1; k < nb; ++k) {
        fluid_d[m * nb + k] = mixed;
      }
    }
    lim_apply(&lt, &lt.local, fluid);
    TEST_CHECK(fabs(fluid_d[1 + dir] - support) < 1.0e-15 * c0);
    TEST_MSG("sweep %d: density slope %.17g of %.17g", dir, fluid_d[1 + dir], support);
    for (int m = 0; m < ne; ++m) {
      for (int k = cdim + 1; k < nb; ++k) {
        double change = fabs(fluid_d[m * nb + k] - mixed);
        TEST_CHECK(change <= 2.0 * excess + 1.0e-15);
        TEST_MSG("sweep %d, component %d, coefficient %d: %g, %g", dir, m, k, change, excess);
      }
    }
  }
  gkyl_array_release(fluid);
  lim_test_release(&lt);
}

static void
test_mixed(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    test_mixed_case(LIM_EULER, cdim);
    test_mixed_case(LIM_ISO_EULER, cdim);
  }
}

// Image of a state on a range of equal extents: in 1x under x -> -x, in 2x and 3x under the
// exchange of x and y.
static void
mirror_image(const struct lim_test *lt, const struct gkyl_array *in, struct gkyl_array *out)
{
  int cdim = lt->cdim, nb = lt->num_basis;
  // The image of the basis function k is sgn[k] times the function perm[k]: a generic point and its
  // image identify the functions.
  double z[3] = {0.31, -0.67, 0.43}, zm[3] = {-0.67, 0.31, 0.43}, b[8], bm[8], sgn[8];
  zm[0] = cdim == 1 ? -0.31 : zm[0];
  int perm[8], comp[5] = {0, 2, 1, 3, 4};
  lt->basis.eval(z, b);
  lt->basis.eval(zm, bm);
  for (int k = 0; k < nb; ++k) {
    for (int j = 0; j < nb; ++j) {
      if (fabs(fabs(bm[k]) - fabs(b[j])) < 1.0e-12) {
        perm[k] = j;
        sgn[k] = bm[k] * b[j] > 0.0 ? 1.0 : -1.0;
      }
    }
  }
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &lt->local_ext);
  while (gkyl_range_iter_next(&iter)) {
    int idx_m[GKYL_MAX_DIM];
    gkyl_copy_int_arr(cdim, iter.idx, idx_m);
    if (cdim == 1) {
      idx_m[0] = lt->local_ext.lower[0] + lt->local_ext.upper[0] - iter.idx[0];
    } else {
      idx_m[0] = iter.idx[1];
      idx_m[1] = iter.idx[0];
    }
    const double *in_d = gkyl_array_cfetch(in, gkyl_range_idx(&lt->local_ext, idx_m));
    double *out_d = gkyl_array_fetch(out, gkyl_range_idx(&lt->local_ext, iter.idx));
    for (int m = 0; m < lt->num_eq; ++m) {
      int m_out = cdim == 1 ? m : comp[m];
      double sgn_m = cdim == 1 && m == 1 ? -1.0 : 1.0;
      for (int k = 0; k < nb; ++k) {
        out_d[m_out * nb + perm[k]] = sgn_m * sgn[k] * in_d[m * nb + k];
      }
    }
  }
}

static void
test_mirror_case(enum lim_system sys, int cdim)
{
  struct lim_test lt;
  lim_test_init(
    &lt,
    &(struct lim_test_inp){
      .sys = sys,
      .cdim = cdim,
      .upper = {1.0, 1.0, 1.0},
      .cells = {cdim == 1 ? 200 : 5, 5, 5},
    }
  );
  struct gkyl_array *fluid = lim_array_new(&lt), *before = lim_array_new(&lt);
  struct gkyl_array *image = lim_array_new(&lt), *image_out = lim_array_new(&lt);
  lim_random_state(&lt, 6 + 3 * cdim, fluid);
  gkyl_array_copy(before, fluid);
  mirror_image(&lt, fluid, image);
  lim_apply(&lt, &lt.local, fluid);
  lim_apply(&lt, &lt.local, image);
  mirror_image(&lt, fluid, image_out);

  // Cells in which the last coefficient of the momentum along x, a slope in 1x and a mixed one in
  // 2x and 3x, changed.
  int num_changed = 0, kc = 2 * lt.num_basis - 1;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &lt.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&lt.local, iter.idx);
    const double *f = gkyl_array_cfetch(fluid, loc), *f0 = gkyl_array_cfetch(before, loc);
    num_changed += f[kc] != f0[kc];
  }
  double diff = max_diff(&lt.local, image, image_out), scale = max_abs(before);
  TEST_CHECK(2 * num_changed > lt.local.volume);
  TEST_CHECK(diff < 1.0e-13 * scale);
  TEST_MSG(
    "%dx %s: images differ by %g of %g, limited in %d of %ld cells", cdim, lim_system_names[sys],
    diff, scale, num_changed, lt.local.volume
  );

  gkyl_array_release(fluid);
  gkyl_array_release(before);
  gkyl_array_release(image);
  gkyl_array_release(image_out);
  lim_test_release(&lt);
}

static void
test_mirror(void)
{
  for (int sys = 0; sys < LIM_NUM_SYSTEMS; ++sys) {
    for (int cdim = 1; cdim <= 3; ++cdim) {
      test_mirror_case(sys, cdim);
    }
  }
}

// Smooth maps of the unit cube.
static void
wavy1_map(double t, const double *xc, double *xp, void *ctx)
{
  xp[0] = xc[0] + 0.05 * sin(2 * M_PI * xc[0]);
}

static void
wavy2_map(double t, const double *xc, double *xp, void *ctx)
{
  double u = xc[0], v = xc[1], a = 0.05;
  xp[0] = u + a * sin(2 * M_PI * u) * sin(2 * M_PI * v);
  xp[1] = v - a * sin(2 * M_PI * u) * sin(4 * M_PI * v);
}

static void
wavy3_map(double t, const double *xc, double *xp, void *ctx)
{
  double u = xc[0], v = xc[1], w = xc[2], a = 0.03;
  double su = sin(2 * M_PI * u), sv = sin(2 * M_PI * v), sw = sin(2 * M_PI * w);
  xp[0] = u + a * su * sv * sw;
  xp[1] = v + a * su * sin(4 * M_PI * v) * sw;
  xp[2] = w + a * su * sv * sin(4 * M_PI * w);
}

static const evalf_t wavy_maps[3] = {wavy1_map, wavy2_map, wavy3_map};

static void
test_maps_case(enum lim_system sys, int cdim, bool has_pos_map, bool has_walls)
{
  struct lim_test lt;
  lim_test_init(
    &lt,
    &(struct lim_test_inp){
      .sys = sys,
      .cdim = cdim,
      .upper = {1.0, 1.0, 1.0},
      .cells = {6, 5, 4},
      .map = has_pos_map ? 0 : wavy_maps[cdim - 1],
      .has_pos_map = has_pos_map,
      .has_walls = has_walls,
    }
  );
  int nb = lt.num_basis;
  struct gkyl_array *fluid = lim_array_new(&lt), *before = lim_array_new(&lt);
  char name[128];
  snprintf(
    name, sizeof(name), "%dx %s, %s, walls %d", cdim, lim_system_names[sys],
    has_pos_map ? "position map" : "mapc2p", has_walls
  );

  // A uniform physical state. With walls the limiter may act on it in the boundary cells, whose
  // ghost averages mirror the momentum of the flow.
  uint64_t st = 11;
  struct lim_prim w = random_prim(sys, &st);
  double phys[8][5];
  for (int n = 0; n < nb; ++n) {
    lim_cons(sys, lt.eqn, &w, phys[n]);
  }
  for (long loc = 0; loc < fluid->size; ++loc) {
    lim_set_cell(&lt, loc, phys, gkyl_array_fetch(fluid, loc));
  }
  gkyl_array_copy(before, fluid);
  lim_apply(&lt, &lt.local, fluid);
  double change = max_diff(&lt.local, fluid, before), scale = max_abs(before);
  TEST_CHECK(has_walls || change < 1.0e-13 * scale);
  TEST_MSG("%s: a uniform state changes by %g of %g", name, change, scale);

  // Random states.
  lim_random_state(&lt, 41 + cdim, fluid);
  gkyl_array_copy(before, fluid);
  lim_apply(&lt, &lt.local, fluid);
  bool is_avg_kept = true;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &lt.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&lt.local, iter.idx);
    const double *f = gkyl_array_cfetch(fluid, loc), *f0 = gkyl_array_cfetch(before, loc);
    for (int m = 0; m < lt.num_eq; ++m) {
      is_avg_kept = is_avg_kept && f[m * nb] == f0[m * nb];
    }
  }
  change = max_diff(&lt.local, fluid, before);
  scale = max_abs(before);
  TEST_CHECK(is_avg_kept && change > 1.0e-2 * scale);
  TEST_MSG("%s: averages kept %d, a random state changes by %g", name, is_avg_kept, change);

  gkyl_array_release(fluid);
  gkyl_array_release(before);
  lim_test_release(&lt);
}

static void
test_maps(void)
{
  for (int sys = 0; sys < LIM_NUM_SYSTEMS; ++sys) {
    for (int cdim = 1; cdim <= 3; ++cdim) {
      for (int opt = 0; opt < 4; ++opt) {
        test_maps_case(sys, cdim, opt % 2 == 1, opt / 2 == 1);
      }
    }
  }
}

// Component comp of the physical state takes the values base_i -+ 1 at the two nodes of cell i, with
// base_i rising from cell to cell by a varying step below 0.5, in a gas at rest along x of uniform
// density (but for comp = 0) and pressure: a single wave of speed 0.
static void
test_average_case(enum lim_system sys, int comp)
{
  struct lim_test lt;
  lim_test_init(
    &lt,
    &(struct lim_test_inp){.sys = sys, .cdim = 1, .upper = {1.0}, .cells = {6}, .map = wavy1_map}
  );
  struct gkyl_array *fluid = lim_array_new(&lt);
  double avg[8], jac[8][2]; // by the index of the cell: 0 to 7 with the ghost cells
  for (int i = 0; i < 8; ++i) {
    long loc = gkyl_range_idx(&lt.local_ext, &i);
    const struct gkyl_dg_map_vol *map = gkyl_array_cfetch(lt.records->vol_map, loc);
    double base = 5.0 + 0.3 * i + 0.1 * sin(2.0 * i), phys[8][5];
    for (int n = 0; n < 2; ++n) {
      struct lim_prim w = {.dens = 1.0, .p = 0.5};
      lim_cons(sys, lt.eqn, &w, phys[n]);
      phys[n][comp] = base + (n == 0 ? -1.0 : 1.0);
      jac[i][n] = 1.0 / map[n].rjac;
    }
    lim_set_cell(&lt, loc, phys, gkyl_array_fetch(fluid, loc));
    avg[i] = (jac[i][0] * phys[0][comp] + jac[i][1] * phys[1][comp]) / (jac[i][0] + jac[i][1]);
  }
  lim_apply(&lt, &lt.local, fluid);
  for (int i = 1; i < 7; ++i) {
    const double *f = gkyl_array_cfetch(fluid, gkyl_range_idx(&lt.local_ext, &i));
    const double *fc = &f[comp * lt.num_basis];
    double val[2];
    for (int n = 0; n < 2; ++n) {
      val[n] = (fc[0] * lt.psi[n][0] + fc[1] * lt.psi[n][1]) / jac[i][n];
    }
    double limit = 2.0 / sqrt(3.0) * fmin(avg[i] - avg[i - 1], avg[i + 1] - avg[i]);
    TEST_CHECK(limit > 0.0 && limit < 1.0);
    TEST_CHECK(gkyl_compare(val[1] - val[0], limit, 1.0e-13));
    TEST_MSG(
      "%s, cell %d: limited difference %.16g, expected %.16g", lim_system_names[sys], i,
      val[1] - val[0], limit
    );
  }
  gkyl_array_release(fluid);
  lim_test_release(&lt);
}

static void
test_average(void)
{
  test_average_case(LIM_EULER, 0);
  test_average_case(LIM_ISO_EULER, 2);
}

// Random states, with the cell average of the energy (for the isothermal gas of the density) of one
// cell lowered to leave the admissible set.
static void
test_no_waves_case(enum lim_system sys, int cdim)
{
  struct lim_test lt;
  lim_test_init(
    &lt,
    &(struct lim_test_inp){
      .sys = sys,
      .cdim = cdim,
      .upper = {1.0, 1.0, 1.0},
      .cells = {6, 5, 4},
      .map = wavy_maps[cdim - 1],
    }
  );
  int nb = lt.num_basis, ne = lt.num_eq, idx[3] = {3, 3, 2}, comp = ne == 5 ? 4 : 0;
  struct gkyl_array *fluid = lim_array_new(&lt), *before = lim_array_new(&lt);
  lim_random_state(&lt, 71 + cdim, fluid);
  long loc = gkyl_range_idx(&lt.local_ext, idx);
  double *fluid_d = gkyl_array_fetch(fluid, loc);
  fluid_d[comp * nb] = sys == LIM_ISO_EULER ? -0.1 * fluid_d[0] : 0.0;
  gkyl_array_copy(before, fluid);
  lim_apply(&lt, &lt.local, fluid);

  // The physical state at the nodes of the cell.
  const struct gkyl_dg_map_vol *map = gkyl_array_cfetch(lt.records->vol_map, loc);
  double spread = 0.0, scale = max_abs(before), val[8][5] = {{0.0}};
  for (int n = 0; n < nb; ++n) {
    for (int k = 0; k < ne * nb; ++k) {
      val[n][k / nb] += map[n].rjac * fluid_d[k] * lt.psi[n][k % nb];
    }
    for (int m = 0; m < ne; ++m) {
      spread = fmax(spread, fabs(val[n][m] - val[0][m]));
    }
  }
  TEST_CHECK(spread < 1.0e-13 * scale);
  TEST_MSG(
    "%dx %s: the physical state varies by %g of %g", cdim, lim_system_names[sys], spread, scale
  );

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &lt.local);
  while (gkyl_range_iter_next(&iter)) {
    const double *f = gkyl_array_cfetch(fluid, gkyl_range_idx(&lt.local, iter.idx));
    const double *b = gkyl_array_cfetch(before, gkyl_range_idx(&lt.local, iter.idx));
    for (int k = 0; k < ne * nb; ++k) {
      TEST_CHECK(isfinite(f[k]));
      TEST_CHECK(k % nb != 0 || f[k] == b[k]);
    }
  }
  gkyl_array_release(fluid);
  gkyl_array_release(before);
  lim_test_release(&lt);
}

static void
test_no_waves(void)
{
  for (int sys = 0; sys < LIM_NUM_SYSTEMS; ++sys) {
    for (int cdim = 1; cdim <= 3; ++cdim) {
      test_no_waves_case(sys, cdim);
    }
  }
}

// The affine map x = shift + rot diag(stretch) xi of the first cdim coordinates: no rotation in
// 1x, about z in 2x, about three axes in 3x.
struct affine_map_ctx {
  int cdim;
  double rot[3][3], stretch[3], shift[3];
};

static void
affine_map(double t, const double *xc, double *xp, void *ctx)
{
  const struct affine_map_ctx *am = ctx;
  for (int i = 0; i < am->cdim; ++i) {
    xp[i] = am->shift[i];
    for (int j = 0; j < am->cdim; ++j) {
      xp[i] += am->rot[i][j] * am->stretch[j] * xc[j];
    }
  }
}

static struct affine_map_ctx
affine_map_ctx_new(int cdim)
{
  struct affine_map_ctx am = {.cdim = cdim, .stretch = {0.7, 1.6, 1.25}, .shift = {0.3, -0.2, 0.15}};
  double cz = cos(0.35), sz = sin(0.35), cy = cos(-0.5), sy = sin(-0.5), cx = cos(0.2),
         sx = sin(0.2);
  double rot_z[3][3] = {{cz, -sz, 0.0}, {sz, cz, 0.0}, {0.0, 0.0, 1.0}};
  double rot_y[3][3] = {{cy, 0.0, sy}, {0.0, 1.0, 0.0}, {-sy, 0.0, cy}};
  double rot_x[3][3] = {{1.0, 0.0, 0.0}, {0.0, cx, -sx}, {0.0, sx, cx}};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      am.rot[i][j] = cdim == 2 ? rot_z[i][j] : (i == j ? 1.0 : 0.0);
      for (int kl = 0; kl < 9 && cdim == 3; ++kl) {
        int k = kl / 3, l = kl % 3;
        am.rot[i][j] = (kl == 0 ? 0.0 : am.rot[i][j]) + rot_z[i][k] * rot_y[k][l] * rot_x[l][j];
      }
    }
  }
  return am;
}

// J times a state with its momentum rotated.
static void
affine_state(
  const struct lim_test *lt, const struct affine_map_ctx *am, double jac,
  const struct gkyl_array *in, struct gkyl_array *out
)
{
  int nb = lt->num_basis;
  for (long loc = 0; loc < in->size; ++loc) {
    const double *in_d = gkyl_array_cfetch(in, loc);
    double *out_d = gkyl_array_fetch(out, loc);
    for (int m = 0; m < lt->num_eq; ++m) {
      for (int k = 0; k < nb; ++k) {
        double val = in_d[m * nb + k];
        if (m >= 1 && m <= 3) {
          val = am->rot[m - 1][0] * in_d[nb + k] + am->rot[m - 1][1] * in_d[2 * nb + k] +
                am->rot[m - 1][2] * in_d[3 * nb + k];
        }
        out_d[m * nb + k] = jac * val;
      }
    }
  }
}

static void
test_affine_case(enum lim_system sys, int cdim, bool has_walls)
{
  struct affine_map_ctx am = affine_map_ctx_new(cdim);
  struct lim_test_inp inp = {
    .sys = sys,
    .cdim = cdim,
    .upper = {1.0, 1.0, 1.0},
    .cells = {6, 5, 4},
    .has_walls = has_walls,
  };
  struct lim_test_inp inp_map = inp;
  inp_map.map = affine_map;
  inp_map.map_ctx = &am;
  double jac = 1.0;
  for (int d = 0; d < cdim; ++d) {
    inp.upper[d] = am.stretch[d];
    jac *= am.stretch[d];
  }
  struct lim_test lt, lt_map;
  lim_test_init(&lt, &inp);
  lim_test_init(&lt_map, &inp_map);
  struct gkyl_array *fluid = lim_array_new(&lt), *before = lim_array_new(&lt);
  struct gkyl_array *fluid_map = lim_array_new(&lt), *expected = lim_array_new(&lt);

  lim_random_state(&lt, 91 + cdim, fluid);
  gkyl_array_copy(before, fluid);
  affine_state(&lt, &am, jac, fluid, fluid_map);
  lim_apply(&lt, &lt.local, fluid);
  lim_apply(&lt_map, &lt_map.local, fluid_map);
  affine_state(&lt, &am, jac, fluid, expected);
  double change = max_diff(&lt.local, fluid, before);
  double diff = max_diff(&lt.local, fluid_map, expected), scale = max_abs(expected);
  TEST_CHECK(change > 1.0e-2 * max_abs(before));
  TEST_CHECK(diff < 1.0e-12 * scale);
  TEST_MSG(
    "%dx %s walls %d: largest difference %g of %g (the limiter changes %g)", cdim,
    lim_system_names[sys], has_walls, diff, scale, change
  );

  gkyl_array_release(fluid);
  gkyl_array_release(before);
  gkyl_array_release(fluid_map);
  gkyl_array_release(expected);
  lim_test_release(&lt);
  lim_test_release(&lt_map);
}

static void
test_affine(void)
{
  for (int sys = 0; sys < LIM_NUM_SYSTEMS; ++sys) {
    for (int cdim = 1; cdim <= 3; ++cdim) {
      test_affine_case(sys, cdim, false);
      test_affine_case(sys, cdim, true);
    }
  }
}

// Polar map of (r, theta) onto an annulus.
static void
polar_map(double t, const double *xc, double *xp, void *ctx)
{
  xp[0] = xc[0] * cos(xc[1]);
  xp[1] = xc[0] * sin(xc[1]);
}

// State of the node n of a cell, with its momentum turned by the angle th from (or, with a minus
// sign, to) the axes of the radius and of the angle.
static void
polar_turn(int num_eq, double th, const double *in, double *out)
{
  gkyl_copy_double_arr(num_eq, in, out);
  out[1] = cos(th) * in[1] - sin(th) * in[2];
  out[2] = sin(th) * in[1] + cos(th) * in[2];
}

// An axisymmetric state with a swirling flow and a jump of the density and of the pressure at the
// radius 0.9, inside a cell: the limited physical states at the nodes of all cells of a ring, by
// their components along the radius and the angle of the center of the cell, are equal.
static void
test_polar_case(enum lim_system sys)
{
  struct lim_test lt;
  lim_test_init(
    &lt,
    &(struct lim_test_inp){
      .sys = sys,
      .cdim = 2,
      .lower = {0.5, 0.0},
      .upper = {1.5, 2.0 * M_PI},
      .cells = {6, 12},
      .map = polar_map,
    }
  );
  int nb = lt.num_basis, ne = lt.num_eq;
  struct gkyl_array *fluid = lim_array_new(&lt), *before = lim_array_new(&lt);
  double xc[2], phys[8][5];
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &lt.local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&lt.local_ext, iter.idx);
    gkyl_rect_grid_cell_center(&lt.grid, iter.idx, xc);
    for (int n = 0; n < nb; ++n) {
      double r = xc[0] + 0.5 * lt.grid.dx[0] * lt.node[n][0], q[5];
      double th = xc[1] + 0.5 * lt.grid.dx[1] * lt.node[n][1], val = r < 0.9 ? 3.0 : 1.0;
      struct lim_prim w = {.dens = val, .v = {0.4, 0.2, 0.1}, .p = val};
      lim_cons(sys, lt.eqn, &w, q);
      polar_turn(ne, th, q, phys[n]);
    }
    lim_set_cell(&lt, loc, phys, gkyl_array_fetch(fluid, loc));
  }
  gkyl_array_copy(before, fluid);
  lim_apply(&lt, &lt.local, fluid);

  double spread = 0.0;
  gkyl_range_iter_init(&iter, &lt.local);
  while (gkyl_range_iter_next(&iter)) {
    double ring[2][8][5];
    for (int c = 0; c < 2; ++c) {
      int idx[2] = {iter.idx[0], c == 0 ? lt.local.lower[1] : iter.idx[1]};
      long loc = gkyl_range_idx(&lt.local, idx);
      const struct gkyl_dg_map_vol *map = gkyl_array_cfetch(lt.records->vol_map, loc);
      const double *f = gkyl_array_cfetch(fluid, loc);
      gkyl_rect_grid_cell_center(&lt.grid, idx, xc);
      for (int n = 0; n < nb; ++n) {
        double q[5] = {0.0};
        for (int k = 0; k < ne * nb; ++k) {
          q[k / nb] += map[n].rjac * f[k] * lt.psi[n][k % nb];
        }
        polar_turn(ne, -xc[1], q, ring[c][n]);
      }
    }
    for (int n = 0; n < nb; ++n) {
      for (int m = 0; m < ne; ++m) {
        spread = fmax(spread, fabs(ring[1][n][m] - ring[0][n][m]));
      }
    }
  }
  double change = max_diff(&lt.local, fluid, before), scale = max_abs(before);
  TEST_CHECK(change > 1.0e-2 * scale);
  TEST_CHECK(spread < 1.0e-12);
  TEST_MSG(
    "%s: physical states of a ring differ by %g (the limiter changes %g of %g)",
    lim_system_names[sys], spread, change, scale
  );

  gkyl_array_release(fluid);
  gkyl_array_release(before);
  lim_test_release(&lt);
}

static void
test_polar(void)
{
  for (int sys = 0; sys < LIM_NUM_SYSTEMS; ++sys) {
    test_polar_case(sys);
  }
}

// Grids of the positivity limiter: uniform or with a smooth mapc2p, where its points are the
// vertices of a cell; cylindrical and spherical coordinates with the axis, the origin and the poles
// in the grid and the Kerr-Schild coordinates of a black hole, where they are the volume and surface
// Gauss-Legendre nodes.
enum pos_grid { POS_UNIFORM, POS_MAPC2P, POS_CYL, POS_SPH, POS_KERR, POS_NUM_GRIDS };
static const char *pos_grid_names[POS_NUM_GRIDS] = {
  "uniform", "mapc2p", "cylindrical", "spherical", "Kerr-Schild"
};

// Largest number of points of a cell.
#define POS_MAX_NPOINT 32

// The grid, the records of its geometry and the updater.
struct pos_test {
  enum lim_system sys;
  int cdim, num_eq;
  struct gkyl_basis basis;
  struct gkyl_rect_grid grid;
  struct gkyl_range local, local_ext;
  bool axis[2 * GKYL_MAX_CDIM];
  evalf_t metric_func; // Metric of a chart (0: the points are the vertices).
  void *metric_ctx;
  struct gkyl_chart_metric_ctx chart_ctx;
  struct gkyl_gr_spacetime_eval_ctx spacetime_ctx;
  struct gkyl_gr_spacetime *spacetime; // 0 in flat space.
  struct gkyl_wv_eqn *eqn;
  struct gkyl_dg_geom *dg_geom; // 0 without mapc2p.
  struct gkyl_dg_metric_records *records;
  struct gkyl_dg_fluid_limiter *up;
};

static void
pos_test_init(
  struct pos_test *pt, enum lim_system sys, enum pos_grid type, int cdim, double eps, bool use_gpu
)
{
  *pt = (struct pos_test){.sys = sys, .cdim = cdim};
  double lower[3] = {0.0, 0.0, 0.0}, upper[3] = {1.5, 1.2, 1.1};
  int cells[3] = {7, 6, 5}, nghost[3] = {1, 1, 1};
  if (type == POS_SPH) {
    upper[1] = M_PI;
  }
  if (type == POS_KERR) {
    for (int d = 0; d < 3; ++d) {
      lower[d] = 1.3 + 0.2 * d;
      upper[d] = 3.0;
    }
  }
  gkyl_cart_modal_serendip(&pt->basis, cdim, 1);
  gkyl_rect_grid_init(&pt->grid, cdim, lower, upper, cells);
  gkyl_create_grid_ranges(&pt->grid, nghost, &pt->local_ext, &pt->local);
  if (type == POS_MAPC2P) {
    pt->dg_geom = gkyl_dg_geom_new(&(struct gkyl_dg_geom_inp){
      .grid = &pt->grid,
      .range = &pt->local_ext,
      .nquad = 2,
      .ncurl = 3,
      .mapc2p = wavy_maps[cdim - 1],
    });
  }
  if (type == POS_CYL || type == POS_SPH) {
    pt->chart_ctx = (struct gkyl_chart_metric_ctx){
      .chart = type == POS_CYL ? GKYL_CHART_CYL : GKYL_CHART_SPH,
      .ndim = cdim,
    };
    pt->metric_func = gkyl_chart_eval_metric_point;
    pt->metric_ctx = &pt->chart_ctx;
    pt->axis[0] = true;
    if (type == POS_SPH && cdim > 1) {
      pt->axis[1] = true;
      pt->axis[1 + cdim] = true;
    }
  }
  pt->eqn = lim_eqn_new(sys, use_gpu);
  if (type == POS_KERR) {
    pt->spacetime = gkyl_gr_blackhole_new(false, 1.0, 0.5, 0.0, 0.0, 0.0);
    pt->spacetime_ctx =
      (struct gkyl_gr_spacetime_eval_ctx){.spacetime = pt->spacetime, .ndim = cdim};
    pt->metric_func = gkyl_gr_spacetime_eval_metric_point;
    pt->metric_ctx = &pt->spacetime_ctx;
    gkyl_wv_eqn_release(pt->eqn);
    pt->eqn = sys == LIM_SR_EULER ?
                gkyl_wv_gr_euler_inew(&(struct gkyl_wv_gr_euler_inp){.gas_gamma = gas_gamma}) :
                gkyl_wv_gr_ultra_rel_euler_inew(&(struct gkyl_wv_gr_ultra_rel_euler_inp){
                  .gas_gamma = gas_gamma,
                });
  }
  pt->num_eq = pt->eqn->num_equations;
  pt->records = gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
    .grid = &pt->grid,
    .conf_basis = &pt->basis,
    .range = &pt->local_ext,
    .dg_geom = pt->dg_geom,
    .metric_func = pt->metric_func,
    .metric_ctx = pt->metric_ctx,
    .map_with_sqrt_det = type == POS_CYL || type == POS_SPH,
    .with_fluid_terms = type == POS_KERR,
    .use_gpu = use_gpu,
  });
  struct gkyl_dg_fluid_limiter_inp inp = {
    .wv_eqn = pt->eqn,
    .cbasis = &pt->basis,
    .range = &pt->local_ext,
    .records = pt->records,
    .positivity_eps = eps,
    .use_gpu = use_gpu,
  };
  for (int e = 0; e < 2 * cdim; ++e) {
    inp.axis[e] = pt->axis[e];
  }
  pt->up = gkyl_dg_fluid_limiter_inew(&inp);
}

static void
pos_test_release(struct pos_test *pt)
{
  gkyl_dg_fluid_limiter_release(pt->up);
  gkyl_dg_metric_records_release(pt->records);
  gkyl_wv_eqn_release(pt->eqn);
  if (pt->dg_geom) {
    gkyl_dg_geom_release(pt->dg_geom);
  }
  if (pt->spacetime) {
    gkyl_gr_spacetime_release(pt->spacetime);
  }
}

// Metric at the point z of the reference cell idx: 1 for the Cartesian basis.
static struct gkyl_gr_metric_point
pos_metric(const struct pos_test *pt, const int *idx, const double *z)
{
  struct gkyl_gr_metric_point mp = {.metric = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}};
  if (pt->metric_func) {
    double x[GKYL_MAX_CDIM];
    gkyl_rect_grid_cell_center(&pt->grid, idx, x);
    for (int d = 0; d < pt->cdim; ++d) {
      x[d] += 0.5 * pt->grid.dx[d] * z[d];
    }
    pt->metric_func(0.0, x, (double *)&mp, pt->metric_ctx);
  }
  return mp;
}

// Points of a cell: the values of the basis functions and the inverse metric there.
struct pos_points {
  int num;
  double psi[POS_MAX_NPOINT][8];
  double inv[POS_MAX_NPOINT][3][3];
};

static void
pos_points_add(const struct pos_test *pt, const int *idx, const double *z, struct pos_points *pts)
{
  struct gkyl_gr_metric_point mp = pos_metric(pt, idx, z);
  pt->basis.eval(z, pts->psi[pts->num]);
  gkyl_gr_metric_point_inv(&mp, pts->inv[pts->num]);
  pts->num += 1;
}

// The vertices of a cell, or its volume nodes and the nodes of its faces that are not on an axis.
static struct pos_points
pos_points_of(const struct pos_test *pt, const int *idx)
{
  struct pos_points pts = {.num = 0};
  int cdim = pt->cdim, two[3] = {2, 2, 2};
  double z1 = pt->metric_func ? 1.0 / sqrt(3.0) : 1.0, z[3];
  struct gkyl_range corners;
  gkyl_range_init_from_shape(&corners, cdim, two);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &corners);
  while (gkyl_range_iter_next(&iter)) {
    for (int d = 0; d < cdim; ++d) {
      z[d] = iter.idx[d] == 0 ? -z1 : z1;
    }
    pos_points_add(pt, idx, z, &pts);
  }
  for (int dir = 0; dir < cdim && pt->metric_func; ++dir) {
    // The nodes of the two faces: those of the cell with the coordinate dir at -1 and at 1.
    gkyl_range_iter_init(&iter, &corners);
    while (gkyl_range_iter_next(&iter)) {
      for (int side = 0; side < 2; ++side) {
        int edge_idx = side == 0 ? pt->local.lower[dir] : pt->local.upper[dir];
        bool on_axis = pt->axis[dir + side * cdim] && idx[dir] == edge_idx;
        if (iter.idx[dir] == side && !on_axis) {
          for (int d = 0; d < cdim; ++d) {
            z[d] = (iter.idx[d] == 0 ? -1.0 : 1.0) * (d == dir ? 1.0 : z1);
          }
          pos_points_add(pt, idx, z, &pts);
        }
      }
    }
  }
  return pts;
}

// Margin of the admissible set of a system (positive in it) for a state with the covariant momentum
// s[1..3] where the inverse metric is inv: the internal energy of Euler, tau + D - sqrt(D^2 + S^2)
// and E - |S| of the relativistic gases. Isothermal Euler has the condition on the density alone.
static double
pos_margin(enum lim_system sys, const double inv[3][3], const double *s)
{
  double mom_sq = 0.0;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      mom_sq += inv[i][j] * s[1 + i] * s[1 + j];
    }
  }
  switch (sys) {
    case LIM_EULER:
      return s[4] - 0.5 * mom_sq / s[0];
    case LIM_SR_EULER:
      return s[4] + s[0] - sqrt(s[0] * s[0] + mom_sq);
    case LIM_ULTRA_REL:
      return s[0] - sqrt(mom_sq);
    default:
      return 1.0;
  }
}

// Evolved state fluid_const of the constant physical state with the cell averages of fluid: at node
// n, with the Jacobian J, J b for a scalar b and J e^a_i b_a for the momentum, with e^a the reciprocal
// legs of the frame of the node. Returns whether b is in the admissible set.
static bool
pos_const_state(
  const struct pos_test *pt, const int *idx, const double *fluid, double *b, double *fluid_const
)
{
  const double ex[3] = {1.0, 0.0, 0.0}, ey[3] = {0.0, 1.0, 0.0}, ez[3] = {0.0, 0.0, 1.0};
  const double identity[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
  int nb = pt->basis.num_basis, two[3] = {2, 2, 2};
  struct gkyl_range corners;
  gkyl_range_init_from_shape(&corners, pt->cdim, two);
  double jac[8], coleg[8][3][3], psi[8][8], jac_sum = 0.0, sum[3][3] = {{0.0}}, sum_inv[3][3];
  for (int n = 0; n < nb; ++n) {
    int node[GKYL_MAX_DIM];
    double z[3] = {0.0};
    gkyl_sub_range_inv_idx(&corners, n, node);
    for (int d = 0; d < pt->cdim; ++d) {
      z[d] = (node[d] == 0 ? -1.0 : 1.0) / sqrt(3.0);
    }
    pt->basis.eval(z, psi[n]);
    struct gkyl_gr_metric_point mp = pos_metric(pt, idx, z);
    struct gkyl_gr_face_frame frame;
    gkyl_gr_metric_point_face_frame(&mp, ex, ey, ez, &frame);
    gkyl_gr_metric_point_recip_triple(
      frame.norm, frame.tau1, frame.tau2, coleg[n][0], coleg[n][1], coleg[n][2]
    );
    double inv[3][3], det = gkyl_gr_metric_point_inv(&mp, inv);
    jac[n] = pt->dg_geom ? gkyl_dg_geom_get_vol(pt->dg_geom, idx)[n].Jc : sqrt(det);
    jac_sum += jac[n];
    for (int a = 0; a < 3; ++a) {
      for (int i = 0; i < 3; ++i) {
        sum[a][i] += jac[n] * coleg[n][a][i];
      }
    }
  }
  // b: the sum over the nodes of the evolved state is nb fluid[0] psi[0].
  gkyl_gr_metric_point_recip_triple(sum[0], sum[1], sum[2], sum_inv[0], sum_inv[1], sum_inv[2]);
  for (int m = 0; m < pt->num_eq; ++m) {
    b[m] = nb * psi[0][0] * fluid[m * nb] / jac_sum;
  }
  for (int a = 0; a < 3; ++a) {
    b[1 + a] = 0.0;
    for (int i = 0; i < 3; ++i) {
      b[1 + a] += nb * psi[0][0] * sum_inv[a][i] * fluid[(1 + i) * nb];
    }
  }
  // The volume of the reference cell is nb, and the weights of its nodes are 1.
  for (int m = 0; m < pt->num_eq; ++m) {
    for (int k = 0; k < nb; ++k) {
      fluid_const[m * nb + k] = 0.0;
      for (int n = 0; n < nb; ++n) {
        double val = jac[n] * b[m];
        if (m >= 1 && m <= 3) {
          val = jac[n] *
                (coleg[n][0][m - 1] * b[1] + coleg[n][1][m - 1] * b[2] + coleg[n][2][m - 1] * b[3]);
        }
        fluid_const[m * nb + k] += val * psi[n][k];
      }
    }
  }
  return b[0] > 0.0 && pos_margin(pt->sys, identity, b) > 0.0;
}

// Values at point k of a cell of fluid_const + th (fluid - fluid_const).
static void
pos_eval(
  const struct pos_test *pt, const struct pos_points *pts, int k, const double *fluid,
  const double *fluid_const, double th, double *q
)
{
  int nb = pt->basis.num_basis;
  for (int m = 0; m < pt->num_eq; ++m) {
    q[m] = 0.0;
    for (int i = 0; i < nb; ++i) {
      double ref = fluid_const[m * nb + i];
      q[m] += (ref + th * (fluid[m * nb + i] - ref)) * pts->psi[k][i];
    }
  }
}

// Whether fluid_const + th (fluid - fluid_const) is above the floors, eps times the values of
// fluid_const, at every point of a cell where fluid_const is admissible: that of the first component,
// or that of the margin.
static bool
pos_is_above(
  const struct pos_test *pt, const struct pos_points *pts, const double *fluid,
  const double *fluid_const, double th, double eps, bool is_margin
)
{
  for (int k = 0; k < pts->num; ++k) {
    double q[5], q_const[5];
    pos_eval(pt, pts, k, fluid, fluid_const, th, q);
    pos_eval(pt, pts, k, fluid, fluid_const, 0.0, q_const);
    double margin = q_const[0] > 0.0 ? pos_margin(pt->sys, pts->inv[k], q_const) : 0.0;
    double val = is_margin ? pos_margin(pt->sys, pts->inv[k], q) : q[0];
    if (margin > 0.0 && !(val >= eps * (is_margin ? margin : q_const[0]))) {
      return false;
    }
  }
  return true;
}

// Largest th in [0, 1] for which the cell stays above the floors, by bisection.
static double
pos_theta(
  const struct pos_test *pt, const struct pos_points *pts, const double *fluid,
  const double *fluid_const, double eps, bool is_margin
)
{
  if (pos_is_above(pt, pts, fluid, fluid_const, 1.0, eps, is_margin)) {
    return 1.0;
  }
  double lo = 0.0, hi = 1.0;
  for (int it = 0; it < 60; ++it) {
    double mid = 0.5 * (lo + hi);
    if (pos_is_above(pt, pts, fluid, fluid_const, mid, eps, is_margin)) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return lo;
}

// Evolved states with slopes from 0.01 to 4 times the cell averages. One cell in ten has an average
// that is not admissible: no energy, or a negative density in the isothermal gas. With is_cold the
// constant physical state of a cell has an internal energy (the margin, for a relativistic gas) of
// 1e-1 to 1e-4 of its kinetic energy (of its energy with the rest mass).
static void
pos_random_state(const struct pos_test *pt, bool is_cold, uint64_t *st, struct gkyl_array *fluid)
{
  int nb = pt->basis.num_basis;
  double c0 = sqrt(nb), z0[3] = {0.0};
  struct gkyl_wv_eqn *eqn = lim_eqn_new(pt->sys, false);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &pt->local);
  while (gkyl_range_iter_next(&iter)) {
    double *fluid_d = gkyl_array_fetch(fluid, gkyl_range_idx(&pt->local_ext, iter.idx)), q[5];
    struct gkyl_gr_metric_point mp = pos_metric(pt, iter.idx, z0);
    struct lim_prim w = random_prim(pt->sys, st);
    lim_cons(pt->sys, eqn, &w, q);
    double size = 4.0 * pow(400.0, -rnd(st));
    for (int m = 0; m < pt->num_eq; ++m) {
      bool is_mom = m >= 1 && m <= 3;
      double fac = c0 * (is_mom ? sqrt(mp.metric[m - 1][m - 1]) : 1.0);
      fluid_d[m * nb] = fac * q[m];
      for (int k = 1; k < nb; ++k) {
        fluid_d[m * nb + k] =
          size * fac * (is_mom ? w.dens : fabs(q[m])) * (2.0 * rnd(st) - 1.0) / (nb - 1);
      }
    }
    if (is_cold) {
      double b[5], fluid_const[40], cold = pow(10.0, -1.0 - 3.0 * rnd(st)), energy;
      pos_const_state(pt, iter.idx, fluid_d, b, fluid_const);
      double mom_sq = b[1] * b[1] + b[2] * b[2] + b[3] * b[3];
      if (pt->sys == LIM_EULER) {
        energy = 0.5 * mom_sq / b[0] * (1.0 + cold);
      } else if (pt->sys == LIM_SR_EULER) {
        energy = sqrt(b[0] * b[0] + mom_sq) * (1.0 + cold) - b[0];
      } else {
        energy = sqrt(mom_sq) * (1.0 + cold);
      }
      int m = pt->num_eq == 5 ? 4 : 0;
      fluid_d[m * nb] *= energy / b[m];
    }
    if (rnd(st) < 0.1) {
      int m = pt->num_eq == 5 ? 4 : 0;
      fluid_d[m * nb] = pt->sys == LIM_ISO_EULER ? -0.1 * fluid_d[0] : 0.0;
    }
  }
  gkyl_wv_eqn_release(eqn);
}

// Random cells against the factors of a bisection. The constant physical state of a cold fast gas is
// not admissible at some points of the faces where the frame turns in a cell: they set no bound.
static void
test_positivity_case(enum lim_system sys, enum pos_grid type, int cdim, bool is_cold)
{
  double eps = cdim == 2 ? 1.0e-3 : 1.0e-2; // 1e-2 is the default
  struct pos_test pt;
  pos_test_init(&pt, sys, type, cdim, cdim == 2 ? eps : 0.0, false);
  int nb = pt.basis.num_basis, ncomp = pt.num_eq * nb;
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, ncomp, pt.local_ext.volume);
  struct gkyl_array *before = gkyl_array_new(GKYL_DOUBLE, ncomp, pt.local_ext.volume);
  struct gkyl_array *count = gkyl_array_new(GKYL_DOUBLE, 3, pt.local_ext.volume);

  // Cells left alone, with scaled slopes of the density, with all slopes scaled, and with an
  // inadmissible average.
  long num_alone = 0, num_dens = 0, num_all = 0, num_bad_avg = 0, num_wrong_count = 0;
  long num_no_bound = 0; // points where the constant physical state is not admissible
  // Error of a coefficient above the cell average, relative to the largest one before the limiter.
  double max_err = 0.0;
  bool is_kept = true; // the cell averages and the cells to leave alone, bitwise
  uint64_t st = 29 + cdim;
  int num_rep = cdim == 1 ? 60 : cdim == 2 ? 10 : 2;
  for (int rep = 0; rep < num_rep; ++rep) {
    pos_random_state(&pt, is_cold, &st, fluid);
    gkyl_array_copy(before, fluid);
    gkyl_array_clear(count, 2.0);
    gkyl_dg_fluid_limiter_positivity(pt.up, &pt.local, fluid, count);

    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &pt.local);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&pt.local_ext, iter.idx);
      const double *f = gkyl_array_cfetch(fluid, loc), *cnt = gkyl_array_cfetch(count, loc);
      double ref[40], expected[3] = {2.0, 2.0, 2.0};
      gkyl_copy_double_arr(ncomp, gkyl_array_cfetch(before, loc), ref);
      struct pos_points pts = pos_points_of(&pt, iter.idx);
      double th_dens = 1.0, th_all = 1.0, b[5], ref_const[40];
      bool is_admissible = pos_const_state(&pt, iter.idx, ref, b, ref_const);
      if (is_admissible) {
        th_dens = sys == LIM_ULTRA_REL ? 1.0 : pos_theta(&pt, &pts, ref, ref_const, eps, false);
        for (int k = 0; k < nb; ++k) {
          ref[k] = ref_const[k] + th_dens * (ref[k] - ref_const[k]);
        }
        th_all = pos_theta(&pt, &pts, ref, ref_const, eps, true);
        for (int k = 0; k < ncomp; ++k) {
          ref[k] = ref_const[k] + th_all * (ref[k] - ref_const[k]);
        }
        for (int k = 0; k < pts.num; ++k) {
          double q_const[5];
          pos_eval(&pt, &pts, k, ref_const, ref_const, 0.0, q_const);
          num_no_bound += q_const[0] > 0.0 && pos_margin(sys, pts.inv[k], q_const) > 0.0 ? 0 : 1;
        }
      }
      expected[0] += th_dens < 1.0 ? 1.0 : 0.0;
      expected[1] += th_all < 1.0 ? 1.0 : 0.0;
      expected[2] += is_admissible ? 0.0 : 1.0;
      num_dens += th_dens < 1.0 ? 1 : 0;
      num_all += th_all < 1.0 ? 1 : 0;
      num_bad_avg += is_admissible ? 0 : 1;
      num_alone += is_admissible && th_dens == 1.0 && th_all == 1.0 ? 1 : 0;
      for (int k = 0; k < 3; ++k) {
        num_wrong_count += cnt[k] == expected[k] ? 0 : 1;
      }
      const double *f0 = gkyl_array_cfetch(before, loc);
      for (int k = 0; k < ncomp; ++k) {
        double th = k < nb ? th_dens * th_all : th_all;
        if (k % nb == 0 || th == 1.0) {
          is_kept = is_kept && f[k] == f0[k];
        } else {
          double scale = 0.0;
          for (int i = k - k % nb; i < k - k % nb + nb; ++i) {
            scale = fmax(scale, fabs(f0[i]));
          }
          max_err = fmax(max_err, fabs(f[k] - ref[k]) / scale);
        }
      }
    }
  }
  bool has_every_kind = (num_alone > 20 || is_cold) && num_bad_avg > 20 &&
                        (num_dens > 5) == (sys != LIM_ULTRA_REL) &&
                        (num_all > 50) == (sys != LIM_ISO_EULER) && (num_no_bound > 10 || !is_cold);
  TEST_CHECK(is_kept && num_wrong_count == 0 && max_err < 1.0e-10 && has_every_kind);
  TEST_MSG(
    "%dx %s%s, %s: averages and admissible cells kept %d, %ld wrong counts, largest error of a slope "
    "%g; cells left alone %ld, density scaled %ld, all scaled %ld, inadmissible average %ld, points "
    "without a bound %ld",
    cdim, is_cold ? "cold " : "", lim_system_names[sys], pos_grid_names[type], is_kept,
    num_wrong_count, max_err, num_alone, num_dens, num_all, num_bad_avg, num_no_bound
  );

  gkyl_array_release(fluid);
  gkyl_array_release(before);
  gkyl_array_release(count);
  pos_test_release(&pt);
}

static void
test_positivity(void)
{
  for (int sys = 0; sys < LIM_NUM_SYSTEMS; ++sys) {
    for (int cdim = 1; cdim <= 3; ++cdim) {
      for (int type = 0; type < POS_NUM_GRIDS; ++type) {
        if (type != POS_KERR || sys == LIM_SR_EULER || sys == LIM_ULTRA_REL) {
          test_positivity_case(sys, type, cdim, false);
        }
        bool has_cold = (type == POS_SPH && cdim > 1) || (type == POS_KERR && sys != LIM_EULER);
        if (has_cold && sys != LIM_ISO_EULER) {
          test_positivity_case(sys, type, cdim, true);
        }
      }
    }
  }
}

// Cold relativistic gases in 1x, whose margin q at the cell average is 1e-6 to 1e-14 of the energy
// with the rest mass, with slopes nearly along the state (a uniform velocity): the equation of the
// factor of the slopes loses digits. The vertices are above the floor to a few times the round-off of
// the energy, and the factor is not below the smaller of those of the chords of q between the cell
// average and a vertex, which is a lower bound of the exact one (q is concave).
static void
test_positivity_cold_case(enum lim_system sys)
{
  struct pos_test pt;
  pos_test_init(&pt, sys, POS_UNIFORM, 1, 0.0, false);
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, 2 * pt.num_eq, pt.local_ext.volume);
  struct gkyl_array *before = gkyl_array_new(GKYL_DOUBLE, 2 * pt.num_eq, pt.local_ext.volume);
  struct gkyl_array *count = gkyl_array_new(GKYL_DOUBLE, 3, pt.local_ext.volume);
  const double inv[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}, eps = 1.0e-2;
  double max_miss = 0.0, min_ratio = 1.0;
  long num_scaled = 0;
  uint64_t st = 5;
  for (int rep = 0; rep < 5000; ++rep) {
    for (int i = pt.local.lower[0]; i <= pt.local.upper[0]; ++i) {
      double *f = gkyl_array_fetch(fluid, gkyl_range_idx(&pt.local_ext, &i));
      double cold = pow(10.0, -6.0 - 8.0 * rnd(&st)), size = pow(10.0, 2.0 * rnd(&st) - 1.0);
      double mom[3], mom_sq = 0.0, q[5];
      for (int a = 0; a < 3; ++a) {
        mom[a] = size * (2.0 * rnd(&st) - 1.0);
        mom_sq += mom[a] * mom[a];
        q[1 + a] = mom[a];
      }
      q[0] = sys == LIM_ULTRA_REL ? sqrt(mom_sq) * (1.0 + cold) : 1.0;
      q[4] = mom_sq / (1.0 + sqrt(1.0 + mom_sq)) + cold * sqrt(1.0 + mom_sq);
      double along = 0.99 * rnd(&st), off = pow(cold, 1.5 * rnd(&st)) * sqrt(mom_sq);
      for (int m = 0; m < pt.num_eq; ++m) {
        double slope = along * q[m] + off * (rnd(&st) - 0.5);
        f[2 * m] = sqrt(2.0) * q[m];
        f[2 * m + 1] = sqrt(2.0 / 3.0) * slope;
      }
    }
    gkyl_array_copy(before, fluid);
    gkyl_array_clear(count, 0.0);
    gkyl_dg_fluid_limiter_positivity(pt.up, &pt.local, fluid, count);
    for (int i = pt.local.lower[0]; i <= pt.local.upper[0]; ++i) {
      const double *f = gkyl_array_cfetch(fluid, gkyl_range_idx(&pt.local_ext, &i));
      const double *f0 = gkyl_array_cfetch(before, gkyl_range_idx(&pt.local_ext, &i));
      const double *cnt = gkyl_array_cfetch(count, gkyl_range_idx(&pt.local_ext, &i));
      double avg[5], chord = 1.0, miss = 0.0;
      for (int v = 0; v < 2; ++v) {
        double q[5], q0[5], z = v == 0 ? -1.0 : 1.0;
        for (int m = 0; m < pt.num_eq; ++m) {
          avg[m] = f0[2 * m] / sqrt(2.0);
          q[m] = avg[m] + z * sqrt(1.5) * f[2 * m + 1];
          q0[m] = avg[m] + z * sqrt(1.5) * f0[2 * m + 1];
        }
        double margin = pos_margin(sys, inv, avg), margin0 = pos_margin(sys, inv, q0);
        chord = fmin(chord, (1.0 - eps) * margin / (margin - fmin(margin0, eps * margin)));
        miss = fmax(miss, eps * margin - pos_margin(sys, inv, q));
      }
      // Cells with slopes scaled for the margin alone.
      if (cnt[0] == 0.0 && cnt[1] == 1.0) {
        max_miss = fmax(max_miss, miss / (sys == LIM_ULTRA_REL ? avg[0] : avg[0] + avg[4]));
        min_ratio = fmin(min_ratio, f[3] / f0[3] / chord);
        num_scaled += 1;
      }
    }
  }
  TEST_CHECK(num_scaled > 1000 && max_miss < 10.0 * DBL_EPSILON && min_ratio > 0.8);
  TEST_MSG(
    "%s: %ld cells scaled, floor missed by %g of the energy, factor %g of that of the chord",
    lim_system_names[sys], num_scaled, max_miss, min_ratio
  );
  gkyl_array_release(fluid);
  gkyl_array_release(before);
  gkyl_array_release(count);
  pos_test_release(&pt);
}

static void
test_positivity_cold(void)
{
  test_positivity_cold_case(LIM_SR_EULER);
  test_positivity_cold_case(LIM_ULTRA_REL);
}

// Limiters of the MHD systems: [rho, M, E, B, psi] (adiabatic index 5/3) and [D, S, tau, B, psi]
// (ideal gas of adiabatic index 4/3), on 3^cdim cells of the unit box without a map.
enum mhd_lim_kind { MHD_LIM_NEWTONIAN, MHD_LIM_SR };
static const double mhd_gamma = 5.0 / 3.0, sr_mhd_gamma = 4.0 / 3.0;

struct mhd_lim {
  enum mhd_lim_kind kind;
  enum gkyl_wv_mhd_div_constraint divb;
  int cdim, nb;
  struct gkyl_basis basis;
  struct gkyl_rect_grid grid;
  struct gkyl_range local, local_ext;
  double psi[8][8]; // Basis functions at the interior nodes.
  double vert[8][8]; // Basis functions at the vertices.
  struct gkyl_wv_eqn *eqn;
  struct sr_euler_eos eos; // SR MHD.
  struct gkyl_dg_metric_records *records;
  struct gkyl_dg_fluid_limiter *up;
};

// mu0: the permeability of free space of Newtonian MHD.
static void
mhd_lim_init_mu0(
  struct mhd_lim *ml, enum mhd_lim_kind kind, enum gkyl_wv_mhd_div_constraint divb, int cdim,
  double mu0
)
{
  int nghost[3] = {1, 1, 1}, cells[3] = {3, 3, 3};
  double lower[3] = {0.0}, upper[3] = {1.0, 1.0, 1.0};
  *ml = (struct mhd_lim){.kind = kind, .divb = divb, .cdim = cdim};
  gkyl_cart_modal_serendip(&ml->basis, cdim, 1);
  ml->nb = ml->basis.num_basis;
  gkyl_rect_grid_init(&ml->grid, cdim, lower, upper, cells);
  gkyl_create_grid_ranges(&ml->grid, nghost, &ml->local_ext, &ml->local);
  for (int n = 0; n < ml->nb; ++n) {
    double node[3], vert[3];
    for (int d = 0; d < cdim; ++d) {
      double sgn = (n / (1 << (cdim - 1 - d))) % 2 ? 1.0 : -1.0;
      node[d] = sgn / sqrt(3.0);
      vert[d] = sgn;
    }
    ml->basis.eval(node, ml->psi[n]);
    ml->basis.eval(vert, ml->vert[n]);
  }
  if (kind == MHD_LIM_NEWTONIAN) {
    ml->eqn = gkyl_wv_mhd_inew(&(struct gkyl_wv_mhd_inp){
      .gas_gamma = mhd_gamma,
      .mu0 = mu0,
      .rp_type = WV_MHD_RP_ROE,
      .divergence_constraint = divb,
      .glm_ch = divb == GKYL_MHD_DIVB_GLM ? 2.0 : 0.0,
    });
  } else {
    ml->eqn = gkyl_wv_sr_mhd_inew(&(struct gkyl_wv_sr_mhd_inp){
      .eos = WV_SR_EULER_EOS_IDEAL,
      .gas_gamma = sr_mhd_gamma,
      .rp_type = WV_SR_MHD_RP_HLL,
      .divergence_constraint = divb,
      .glm_ch = divb == GKYL_MHD_DIVB_GLM ? 1.0 : 0.0,
    });
    ml->eos = container_of(ml->eqn, struct wv_sr_mhd, eqn)->eos;
  }
  ml->records = gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
    .grid = &ml->grid,
    .conf_basis = &ml->basis,
    .range = &ml->local_ext,
    .with_center = true,
  });
  ml->up = gkyl_dg_fluid_limiter_inew(&(struct gkyl_dg_fluid_limiter_inp){
    .wv_eqn = ml->eqn,
    .cbasis = &ml->basis,
    .range = &ml->local_ext,
    .records = ml->records,
  });
}

static void
mhd_lim_init(
  struct mhd_lim *ml, enum mhd_lim_kind kind, enum gkyl_wv_mhd_div_constraint divb, int cdim
)
{
  mhd_lim_init_mu0(ml, kind, divb, cdim, 1.0);
}

static void
mhd_lim_release(struct mhd_lim *ml)
{
  gkyl_dg_fluid_limiter_release(ml->up);
  gkyl_dg_metric_records_release(ml->records);
  gkyl_wv_eqn_release(ml->eqn);
}

// State of rho (rest-frame), the velocity (SR: the spatial four-velocity), the pressure, the field
// and psi.
static void
mhd_lim_cons(
  const struct mhd_lim *ml, double rho, const double *v, double p, const double *B, double psi,
  double *q
)
{
  if (ml->kind == MHD_LIM_NEWTONIAN) {
    double v2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    double b2 = B[0] * B[0] + B[1] * B[1] + B[2] * B[2];
    q[0] = rho;
    for (int i = 0; i < 3; ++i) {
      q[1 + i] = rho * v[i];
      q[5 + i] = B[i];
    }
    q[4] = p / (mhd_gamma - 1.0) + 0.5 * rho * v2 + 0.5 * b2 + 0.5 * psi * psi;
    q[8] = psi;
  } else {
    struct gkyl_sr_mhd_prim pr;
    gkyl_sr_mhd_prim_init(&ml->eos, rho, p / rho, v, B, &pr);
    gkyl_sr_mhd_frame_cons(&pr, B, psi, q);
  }
}

// Margin of the positivity limiter of a state: the internal energy (MHD) and tau + D -
// sqrt(D^2 + |S|^2) (SR MHD).
static double
mhd_lim_margin(const struct mhd_lim *ml, const double *q)
{
  if (ml->kind == MHD_LIM_NEWTONIAN) {
    return q[4] - 0.5 * (q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) / q[0] -
           0.5 * (q[5] * q[5] + q[6] * q[6] + q[7] * q[7] + q[8] * q[8]);
  }
  return q[4] + q[0] - sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
}

// Expansion of a cell that takes the values q[n] at the interior nodes.
static void
mhd_lim_set_cell(const struct mhd_lim *ml, const double q[8][9], double *fluid)
{
  for (int m = 0; m < 9; ++m) {
    for (int k = 0; k < ml->nb; ++k) {
      fluid[m * ml->nb + k] = 0.0;
      for (int n = 0; n < ml->nb; ++n) {
        fluid[m * ml->nb + k] += q[n][m] * ml->psi[n][k];
      }
    }
  }
}

// Values of a cell at its vertices.
static void
mhd_lim_vertices(const struct mhd_lim *ml, const double *fluid, double q[8][9])
{
  for (int n = 0; n < ml->nb; ++n) {
    for (int m = 0; m < 9; ++m) {
      q[n][m] = 0.0;
      for (int k = 0; k < ml->nb; ++k) {
        q[n][m] += fluid[m * ml->nb + k] * ml->vert[n][k];
      }
    }
  }
}

// Eigenvectors (9, in the order of the amplitudes of the frame headers) at a state, in the frame of
// direction d (normal e_d, tangents e_{d+1} and e_{d+2}), as global vectors.
static void
mhd_lim_eigvecs(const struct mhd_lim *ml, int d, const double *q, double r[9][9])
{
  double norm[3] = {0.0}, tau1[3] = {0.0}, tau2[3] = {0.0}, qloc[9];
  norm[d] = 1.0;
  tau1[(d + 1) % 3] = 1.0;
  tau2[(d + 2) % 3] = 1.0;
  gkyl_mhd_frame_rot_to_local(tau1, tau2, norm, q, qloc);
  struct gkyl_mhd_frame_eig eig;
  struct gkyl_sr_mhd_frame_eig eig_sr;
  if (ml->kind == MHD_LIM_NEWTONIAN) {
    gkyl_mhd_frame_eig_state(mhd_gamma, qloc, &eig);
  } else {
    struct gkyl_sr_mhd_prim pr;
    gkyl_sr_mhd_frame_prim(&ml->eos, qloc, &pr);
    gkyl_sr_mhd_frame_eig_init(&ml->eos, &pr, &qloc[5], &eig_sr);
  }
  for (int k = 0; k < 9; ++k) {
    double amp[9] = {0.0}, rloc[9];
    amp[k] = 1.0;
    if (ml->kind == MHD_LIM_NEWTONIAN) {
      gkyl_mhd_frame_char_recomp(ml->divb, &eig, amp, rloc);
    } else {
      gkyl_sr_mhd_frame_char_recomp(ml->divb, &eig_sr, amp, rloc);
    }
    gkyl_mhd_frame_rot_to_global(tau1, tau2, norm, rloc, r[k]);
  }
}

// A reference state with a strong field: |B|^2/2 is 10 times the pressure. The velocity (SR: the
// four-velocity) and the field have components along every direction.
static void
mhd_lim_ref_state(const struct mhd_lim *ml, double *q)
{
  double v[3] = {0.3, -0.2, 0.25}, B[3] = {0.75, 1.0, -0.5};
  double rho = 1.0, p = 0.1 * 0.5 * (B[0] * B[0] + B[1] * B[1] + B[2] * B[2]);
  mhd_lim_cons(ml, rho, v, p, B, ml->divb == GKYL_MHD_DIVB_GLM ? 0.05 : 0.0, q);
}

// A state linear in the coordinates, with a strong field, keeps its slopes in every direction.
static void
test_mhd_smooth_case(enum mhd_lim_kind kind, enum gkyl_wv_mhd_div_constraint divb, int cdim)
{
  struct mhd_lim ml;
  mhd_lim_init(&ml, kind, divb, cdim);
  int nb = ml.nb;
  double q0[9], grad[3][9];
  mhd_lim_ref_state(&ml, q0);
  // Gradients: differences of states of nearby primitive variables, different in every direction.
  for (int d = 0; d < cdim; ++d) {
    double v[3] = {0.3 + 0.04 * (d + 1), -0.2 + 0.03 * d, 0.25 - 0.02 * (d + 1)};
    double B[3] = {0.75 + 0.05 * d, 1.0 - 0.06 * (d + 1), -0.5 + 0.04 * (d + 1)};
    double qd[9];
    mhd_lim_cons(&ml, 1.0 + 0.1 * (d + 1), v, 0.09 + 0.004 * d, B, 0.02 * (d + 1), qd);
    for (int m = 0; m < 9; ++m) {
      grad[d][m] = 0.5 * (qd[m] - q0[m]);
    }
    if (divb != GKYL_MHD_DIVB_GLM) {
      grad[d][8] = 0.0;
    }
  }
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, 9 * nb, ml.local_ext.volume);
  struct gkyl_array *fluid0 = gkyl_array_new(GKYL_DOUBLE, 9 * nb, ml.local_ext.volume);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &ml.local_ext);
  bool is_admissible = true;
  while (gkyl_range_iter_next(&iter)) {
    double xc[3], q[8][9];
    gkyl_rect_grid_cell_center(&ml.grid, iter.idx, xc);
    for (int n = 0; n < nb; ++n) {
      for (int m = 0; m < 9; ++m) {
        q[n][m] = q0[m];
        for (int d = 0; d < cdim; ++d) {
          double x =
            xc[d] + 0.5 * ml.grid.dx[d] * (2.0 * ((n >> (cdim - 1 - d)) & 1) - 1.0) / sqrt(3.0);
          q[n][m] += grad[d][m] * (x - 0.5);
        }
      }
      is_admissible = is_admissible && q[n][0] > 0.0 && mhd_lim_margin(&ml, q[n]) > 0.0;
    }
    mhd_lim_set_cell(&ml, q, gkyl_array_fetch(fluid, gkyl_range_idx(&ml.local_ext, iter.idx)));
  }
  TEST_CHECK(is_admissible);
  TEST_MSG(
    "%dx %s divb %d: inadmissible node", cdim, kind == MHD_LIM_NEWTONIAN ? "mhd" : "sr_mhd", divb
  );
  gkyl_array_copy(fluid0, fluid);
  int mid[3] = {2, 2, 2};
  struct gkyl_range middle;
  gkyl_sub_range_init(&middle, &ml.local_ext, mid, mid);
  gkyl_dg_fluid_limiter_slope(ml.up, &middle, 0, 0, fluid);
  long loc = gkyl_range_idx(&ml.local_ext, mid);
  const double *f = gkyl_array_cfetch(fluid, loc), *f0 = gkyl_array_cfetch(fluid0, loc);
  double diff = 0.0, slope = 0.0;
  for (int k = 0; k < 9 * nb; ++k) {
    diff = fmax(diff, fabs(f[k] - f0[k]));
    if (k % nb != 0) {
      slope = fmax(slope, fabs(f0[k]));
    }
  }
  TEST_CHECK(diff < 1.0e-12 * slope);
  TEST_MSG(
    "%dx %s divb %d: the limiter changed a linear state by %g (largest slope %g)", cdim,
    kind == MHD_LIM_NEWTONIAN ? "mhd" : "sr_mhd", divb, diff, slope
  );
  gkyl_array_release(fluid);
  gkyl_array_release(fluid0);
  mhd_lim_release(&ml);
}

static void
test_mhd_smooth(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    for (int kind = 0; kind < 2; ++kind) {
      test_mhd_smooth_case(kind, GKYL_MHD_DIVB_GLM, cdim);
      test_mhd_smooth_case(kind, GKYL_MHD_DIVB_NONE, cdim);
    }
  }
}

// On single cells with the reference state as their average, in every direction d: for every pair
// of waves (a, b), the slope alpha r_a + beta r_b with neighbor differences 0.5 alpha r_a - beta r_b
// (limiter_fac times the differences of the coefficients of the first basis function) keeps
// 0.5 alpha r_a.
static void
test_mhd_waves_case(enum mhd_lim_kind kind, enum gkyl_wv_mhd_div_constraint divb, int cdim)
{
  struct mhd_lim ml;
  mhd_lim_init(&ml, kind, divb, cdim);
  int nb = ml.nb, mid[3] = {2, 2, 2};
  double fac = 1.0 / sqrt(3.0), q0[9];
  mhd_lim_ref_state(&ml, q0);
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, 9 * nb, ml.local_ext.volume);
  struct gkyl_range middle;
  gkyl_sub_range_init(&middle, &ml.local_ext, mid, mid);
  double *fluid_c = gkyl_array_fetch(fluid, gkyl_range_idx(&ml.local_ext, mid));
  double err_max = 0.0, others_max = 0.0;
  uint64_t st = 11 + cdim;
  for (int d = 0; d < cdim; ++d) {
    double r[9][9];
    mhd_lim_eigvecs(&ml, d, q0, r);
    for (int a = 0; a < 9; ++a) {
      for (int b = 0; b < 9; ++b) {
        if (a == b) {
          continue;
        }
        double alpha = 0.01 * random_amp(&st), beta = 0.01 * random_amp(&st);
        double slope[9], diff[9];
        for (int m = 0; m < 9; ++m) {
          slope[m] = alpha * r[a][m] + beta * r[b][m];
          diff[m] = 0.5 * alpha * r[a][m] - beta * r[b][m];
        }
        for (long loc = 0; loc < fluid->size; ++loc) {
          double *fl = gkyl_array_fetch(fluid, loc);
          for (int k = 0; k < 9 * nb; ++k) {
            fl[k] = k % nb == 0 ? q0[k / nb] * sqrt((double)nb) : 0.0;
          }
        }
        int idx_nb[3] = {2, 2, 2};
        for (int e = -1; e <= 1; e += 2) {
          idx_nb[d] = 2 + e;
          double *fl = gkyl_array_fetch(fluid, gkyl_range_idx(&ml.local_ext, idx_nb));
          for (int m = 0; m < 9; ++m) {
            fl[m * nb] += e * diff[m] / fac;
          }
        }
        for (int m = 0; m < 9; ++m) {
          fluid_c[m * nb + 1 + d] = slope[m];
        }
        gkyl_dg_fluid_limiter_slope(ml.up, &middle, 0, 0, fluid);
        double err = 0.0, scale = max_of(9, slope);
        for (int m = 0; m < 9; ++m) {
          err = fmax(err, fabs(fluid_c[m * nb + 1 + d] - 0.5 * alpha * r[a][m]));
          for (int k = 1; k < nb; ++k) {
            if (k != 1 + d) {
              others_max = fmax(others_max, fabs(fluid_c[m * nb + k]) / scale);
            }
          }
        }
        err_max = fmax(err_max, err / scale);
      }
    }
  }
  // The other slopes are those of the physical state through its nodes: round-off.
  double tol = kind == MHD_LIM_NEWTONIAN ? 1.0e-12 : 1.0e-10;
  TEST_CHECK(err_max < tol && others_max < 1.0e-13);
  TEST_MSG(
    "%dx %s divb %d: limited slope off by %g, other slopes %g (relative)", cdim,
    kind == MHD_LIM_NEWTONIAN ? "mhd" : "sr_mhd", divb, err_max, others_max
  );
  gkyl_array_release(fluid);
  mhd_lim_release(&ml);
}

static void
test_mhd_waves(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    for (int kind = 0; kind < 2; ++kind) {
      test_mhd_waves_case(kind, GKYL_MHD_DIVB_GLM, cdim);
      test_mhd_waves_case(kind, GKYL_MHD_DIVB_NONE, cdim);
    }
  }
}

// Largest theta in [0, 1] (bisection) for which the density and the margin of avg + theta (q[n] -
// avg) are at or above eps times those of avg at every vertex n.
static double
mhd_lim_theta_bisect(
  const struct mhd_lim *ml, const double *avg, const double q[8][9], double eps, bool density
)
{
  double lo = 0.0, hi = 1.0, m_avg = mhd_lim_margin(ml, avg);
  for (int it = 0; it < 60; ++it) {
    double t = it == 0 ? 1.0 : 0.5 * (lo + hi);
    bool ok = true;
    for (int n = 0; n < ml->nb && ok; ++n) {
      double qt[9];
      for (int m = 0; m < 9; ++m) {
        qt[m] = avg[m] + t * (q[n][m] - avg[m]);
      }
      ok = density ? qt[0] >= eps * avg[0] : qt[0] > 0.0 && mhd_lim_margin(ml, qt) >= eps * m_avg;
    }
    if (it == 0 && ok) {
      return 1.0;
    }
    if (ok) {
      lo = t;
    } else {
      hi = t;
    }
  }
  return lo;
}

// Random cells about the reference state with steep fields and densities: the margin is negative
// at some vertices. The positivity limiter keeps every cell average bitwise, leaves the density
// and the margin at every vertex at or above 1e-2 of those of the cell average, and the factor of
// the slopes is at most that of a bisection and close to it.
static void
test_mhd_positivity_case(enum mhd_lim_kind kind, int cdim)
{
  struct mhd_lim ml;
  mhd_lim_init(&ml, kind, GKYL_MHD_DIVB_GLM, cdim);
  int nb = ml.nb;
  double eps = 1.0e-2, q0[9];
  mhd_lim_ref_state(&ml, q0);
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, 9 * nb, ml.local_ext.volume);
  struct gkyl_array *fluid0 = gkyl_array_new(GKYL_DOUBLE, 9 * nb, ml.local_ext.volume);
  uint64_t st = 7 + cdim;
  for (long loc = 0; loc < fluid->size; ++loc) {
    double *fl = gkyl_array_fetch(fluid, loc);
    for (int m = 0; m < 9; ++m) {
      fl[m * nb] = q0[m] * sqrt((double)nb);
      for (int k = 1; k < nb; ++k) {
        // MHD: field slopes of up to 0.8 of the field (the margin holds |B|^2/2). SR MHD: momentum
        // and tau slopes of up to half of them (the margin is that of D, S and tau).
        double size = 0.1;
        if (m == 0) {
          size = 0.3;
        } else if (kind == MHD_LIM_NEWTONIAN && m >= 5 && m <= 7) {
          size = 0.8;
        } else if (kind == MHD_LIM_SR && m >= 1 && m <= 4) {
          size = 0.5;
        }
        fl[m * nb + k] = size * fabs(q0[m] * sqrt((double)nb)) * (2.0 * rnd(&st) - 1.0);
      }
    }
  }
  gkyl_array_copy(fluid0, fluid);
  gkyl_dg_fluid_limiter_positivity(ml.up, &ml.local, fluid, 0);

  int num_cut = 0;
  double avg_diff = 0.0, floor_miss = 0.0, theta_over = 0.0, theta_under = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &ml.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&ml.local, iter.idx);
    const double *f = gkyl_array_cfetch(fluid, loc);
    double *f0 = gkyl_array_fetch(fluid0, loc);
    double avg[9], q[8][9], q0v[8][9];
    for (int m = 0; m < 9; ++m) {
      avg_diff = fmax(avg_diff, fabs(f[m * nb] - f0[m * nb]));
      avg[m] = f[m * nb] / sqrt((double)nb);
    }
    double m_avg = mhd_lim_margin(&ml, avg);
    mhd_lim_vertices(&ml, f, q);
    for (int n = 0; n < nb; ++n) {
      floor_miss = fmax(floor_miss, eps * avg[0] - q[n][0]);
      floor_miss = fmax(floor_miss, (eps * m_avg - mhd_lim_margin(&ml, q[n])) / m_avg);
    }
    // The density factor, then the factor of every component, against the bisection.
    mhd_lim_vertices(&ml, f0, q0v);
    double theta_rho = mhd_lim_theta_bisect(&ml, avg, q0v, eps, true);
    for (int n = 0; n < nb; ++n) {
      q0v[n][0] = avg[0] + theta_rho * (q0v[n][0] - avg[0]);
    }
    double theta_ref = mhd_lim_theta_bisect(&ml, avg, q0v, eps, false);
    // The factor applied, from the largest slope of the energy.
    double num = 0.0, den = 0.0;
    for (int k = 1; k < nb; ++k) {
      if (fabs(f0[4 * nb + k]) > den) {
        den = fabs(f0[4 * nb + k]);
        num = f[4 * nb + k] / f0[4 * nb + k];
      }
    }
    if (theta_ref < 1.0) {
      num_cut += 1;
    }
    theta_over = fmax(theta_over, num - theta_ref);
    theta_under = fmax(theta_under, theta_ref - num);
  }
  // Newton's iterations bound the root from above and the chord shrinks it to a safe value: the
  // factor is below that of the bisection by at most a few percent.
  TEST_CHECK(avg_diff == 0.0 && floor_miss <= 1.0e-12 && num_cut > 0);
  TEST_CHECK(theta_over <= 1.0e-12 && theta_under < 0.05);
  TEST_MSG(
    "%dx %s: average changed by %g, floor missed by %g, %d cells cut, theta above bisection by %g, "
    "below by %g",
    cdim, kind == MHD_LIM_NEWTONIAN ? "mhd" : "sr_mhd", avg_diff, floor_miss, num_cut, theta_over,
    theta_under
  );
  gkyl_array_release(fluid);
  gkyl_array_release(fluid0);
  mhd_lim_release(&ml);
}

static void
test_mhd_positivity(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    test_mhd_positivity_case(MHD_LIM_NEWTONIAN, cdim);
    test_mhd_positivity_case(MHD_LIM_SR, cdim);
  }
}

#ifdef GKYL_HAVE_CUDA
// Random states limited on the device against the host, on the uniform and on the smoothly mapped
// grid, with walls. The recovery of the primitive variables of the relativistic gas is an
// iteration, exact to 1e-9 of the pressure: the two agree to a part of that.
static void
test_device(void)
{
  enum lim_system systems[3] = {LIM_EULER, LIM_SR_EULER, LIM_ULTRA_REL};
  for (int opt = 0; opt < 18; ++opt) {
    int cdim = 1 + opt % 3;
    struct lim_test_inp inp = {
      .sys = systems[opt / 6],
      .cdim = cdim,
      .upper = {1.0, 1.0, 1.0},
      .cells = {6, 5, 4},
      .map = (opt / 3) % 2 ? wavy_maps[cdim - 1] : 0,
      .has_walls = true,
    };
    struct lim_test lt, lt_dev;
    lim_test_init(&lt, &inp);
    inp.use_gpu = true;
    lim_test_init(&lt_dev, &inp);
    struct gkyl_array *fluid = lim_array_new(&lt), *fluid_ho = lim_array_new(&lt);
    struct gkyl_array *fluid_dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, fluid->ncomp, fluid->size);
    lim_random_state(&lt, 41 + cdim, fluid);
    gkyl_array_copy(fluid_dev, fluid);
    // The positivity limiter on the random state, then the slope limiter on the state it leaves.
    struct gkyl_array *count = gkyl_array_new(GKYL_DOUBLE, 3, fluid->size);
    struct gkyl_array *count_dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, 3, fluid->size);
    struct gkyl_array *count_ho = gkyl_array_new(GKYL_DOUBLE, 3, fluid->size);
    gkyl_array_clear(count, 0.0);
    gkyl_array_clear(count_dev, 0.0);
    for (int step = 0; step < 2; ++step) {
      if (step == 0) {
        gkyl_dg_fluid_limiter_positivity(lt.up, &lt.local, fluid, count);
        gkyl_dg_fluid_limiter_positivity(lt_dev.up, &lt_dev.local, fluid_dev, count_dev);
        gkyl_array_copy(count_ho, count_dev);
        TEST_CHECK(max_diff(&lt.local, count, count_ho) == 0.0 && max_abs(count) == 1.0);
      } else {
        lim_apply(&lt, &lt.local, fluid);
        lim_apply(&lt_dev, &lt_dev.local, fluid_dev);
      }
      gkyl_array_copy(fluid_ho, fluid_dev);
      double diff = max_diff(&lt.local, fluid, fluid_ho), scale = max_abs(fluid);
      TEST_CHECK(diff < 1.0e-10 * scale);
      TEST_MSG(
        "%dx %s map %d, %s limiter: device differs from host by %g of %g", cdim,
        lim_system_names[inp.sys], inp.map != 0, step == 0 ? "positivity" : "slope", diff, scale
      );
    }
    gkyl_array_release(count);
    gkyl_array_release(count_dev);
    gkyl_array_release(count_ho);
    gkyl_array_release(fluid);
    gkyl_array_release(fluid_ho);
    gkyl_array_release(fluid_dev);
    lim_test_release(&lt);
    lim_test_release(&lt_dev);
  }
}
#endif

// The limiters with excised cells (the cells with first index 4 of a grid of 6 cells along the
// first direction): an excised cell is left as it is by both limiters; the slope limiter gives a
// live neighbor what it gets without a mask when the excised cell holds, as its averages, those of
// the live cell extrapolated through it from its other neighbor (a copy on the surface of the
// excised cells) or the state it has (is_held: the excised cells hold a state); the cells with no
// excised neighbor get what they get without a mask.
static void
test_mask_case(enum lim_system sys, int cdim, bool is_held)
{
  struct lim_test_inp inp = {
    .sys = sys,
    .cdim = cdim,
    .upper = {1.0, 1.0, 1.0},
    .cells = {6, 3, 3},
    .limiter_fac = 0.4,
  };
  struct lim_test lt_plain, lt_mask;
  lim_test_init(&lt_plain, &inp);
  inp.excised_idx = 4;
  inp.excision_bc = is_held ? GKYL_DG_FLUID_FLUX_BC_NONE : GKYL_DG_FLUID_FLUX_BC_COPY;
  lim_test_init(&lt_mask, &inp);
  int nb = lt_plain.num_basis, ne = lt_plain.num_eq;

  struct gkyl_array *fluid0 = lim_array_new(&lt_plain), *fluid_mask = lim_array_new(&lt_plain);
  struct gkyl_array *fluid_lo = lim_array_new(&lt_plain), *fluid_up = lim_array_new(&lt_plain);
  lim_random_state(&lt_plain, 91 + cdim, fluid0);
  gkyl_array_copy(fluid_mask, fluid0);
  gkyl_array_copy(fluid_lo, fluid0);
  gkyl_array_copy(fluid_up, fluid0);
  // The stand-ins of the excised cells for their lower (index 3) and upper (index 5) neighbors.
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &lt_plain.local_ext);
  while (gkyl_range_iter_next(&iter)) {
    if (iter.idx[0] != 4 || is_held) {
      continue;
    }
    for (int side = 0; side < 2; ++side) {
      int idx_c[3] = {iter.idx[0], iter.idx[1], iter.idx[2]}, idx_o[3];
      idx_c[0] = side == 0 ? 3 : 5;
      gkyl_copy_int_arr(3, idx_c, idx_o);
      idx_o[0] = side == 0 ? 2 : 6;
      const double *q_c = gkyl_array_cfetch(fluid0, gkyl_range_idx(&lt_plain.local_ext, idx_c));
      const double *q_o = gkyl_array_cfetch(fluid0, gkyl_range_idx(&lt_plain.local_ext, idx_o));
      double *q_x = gkyl_array_fetch(
        side == 0 ? fluid_lo : fluid_up, gkyl_range_idx(&lt_plain.local_ext, iter.idx)
      );
      for (int m = 0; m < ne; ++m) {
        for (int k = 0; k < nb; ++k) {
          q_x[m * nb + k] = k == 0 ? 2.0 * q_c[m * nb] - q_o[m * nb] : 0.0;
        }
      }
    }
  }
  lim_apply(&lt_mask, &lt_plain.local, fluid_mask);
  lim_apply(&lt_plain, &lt_plain.local, fluid_lo);
  lim_apply(&lt_plain, &lt_plain.local, fluid_up);
  gkyl_dg_fluid_limiter_positivity(lt_mask.up, &lt_plain.local, fluid_mask, 0);
  gkyl_dg_fluid_limiter_positivity(lt_plain.up, &lt_plain.local, fluid_lo, 0);
  gkyl_dg_fluid_limiter_positivity(lt_plain.up, &lt_plain.local, fluid_up, 0);

  double scale = max_abs(fluid0), changed = 0.0;
  int num_excised = 0, num_next = 0, num_far = 0;
  gkyl_range_iter_init(&iter, &lt_plain.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&lt_plain.local_ext, iter.idx);
    const double *q0 = gkyl_array_cfetch(fluid0, loc), *qm = gkyl_array_cfetch(fluid_mask, loc);
    const double *ql = gkyl_array_cfetch(fluid_lo, loc), *qu = gkyl_array_cfetch(fluid_up, loc);
    for (int k = 0; k < ne * nb; ++k) {
      if (iter.idx[0] == 4) {
        TEST_CHECK(qm[k] == q0[k]);
      } else if (iter.idx[0] == 3) {
        TEST_CHECK(fabs(qm[k] - ql[k]) <= 1.0e-13 * scale);
        TEST_MSG("lower neighbor: %.17g, expected %.17g", qm[k], ql[k]);
      } else if (iter.idx[0] == 5) {
        TEST_CHECK(fabs(qm[k] - qu[k]) <= 1.0e-13 * scale);
        TEST_MSG("upper neighbor: %.17g, expected %.17g", qm[k], qu[k]);
      } else {
        TEST_CHECK(qm[k] == ql[k] && qm[k] == qu[k]);
      }
      changed = fmax(changed, fabs(qm[k] - q0[k]));
    }
    num_excised += iter.idx[0] == 4;
    num_next += iter.idx[0] == 3 || iter.idx[0] == 5;
    num_far += iter.idx[0] < 3 || iter.idx[0] > 5;
  }
  TEST_CHECK(num_excised > 0 && num_next == 2 * num_excised && num_far == 3 * num_excised);
  // the limiter acts on the random state
  TEST_CHECK(changed > 1.0e-3 * scale);

  gkyl_array_release(fluid0);
  gkyl_array_release(fluid_mask);
  gkyl_array_release(fluid_lo);
  gkyl_array_release(fluid_up);
  lim_test_release(&lt_plain);
  lim_test_release(&lt_mask);
}

static void
test_mask(void)
{
  for (int sys = 0; sys < LIM_NUM_SYSTEMS; ++sys) {
    for (int cdim = 1; cdim <= 3; ++cdim) {
      TEST_CASE(lim_system_names[sys]);
      test_mask_case(sys, cdim, false);
      test_mask_case(sys, cdim, true);
    }
  }
}

// Units of Newtonian MHD: with the permeability mu_0 = 4 and a state whose field and psi are twice
// those of a state of mu_0 = 1 (the same field over sqrt(mu_0)), the slope limiter and the
// positivity limiter give the same state with the field and psi doubled (the factors are powers of
// 2: bit for bit), and both limiters act.
static void
test_mhd_mu0_case(enum gkyl_wv_mhd_div_constraint divb, int cdim)
{
  struct mhd_lim mls[2];
  struct gkyl_array *fluid[2], *fluid0;
  for (int k = 0; k < 2; ++k) {
    mhd_lim_init_mu0(&mls[k], MHD_LIM_NEWTONIAN, divb, cdim, k == 0 ? 1.0 : 4.0);
    fluid[k] = gkyl_array_new(GKYL_DOUBLE, 9 * mls[k].nb, mls[k].local_ext.volume);
  }
  int nb = mls[0].nb;
  fluid0 = gkyl_array_new(GKYL_DOUBLE, 9 * nb, mls[0].local_ext.volume);
  double q0[9];
  mhd_lim_ref_state(&mls[0], q0);
  uint64_t st = 29 + cdim;
  for (long loc = 0; loc < fluid0->size; ++loc) {
    double *fl = gkyl_array_fetch(fluid0, loc);
    for (int m = 0; m < 9; ++m) {
      fl[m * nb] = q0[m] * sqrt((double)nb) * (1.0 + 0.1 * (2.0 * rnd(&st) - 1.0));
      for (int k = 1; k < nb; ++k) {
        double size = m == 0 ? 0.3 : (m >= 5 && m <= 7 ? 0.8 : 0.1);
        fl[m * nb + k] = size * fabs(q0[m] * sqrt((double)nb)) * (2.0 * rnd(&st) - 1.0);
      }
    }
  }
  for (int pass = 0; pass < 2; ++pass) {
    // The slope limiter, then the positivity limiter, each from the same state.
    for (int k = 0; k < 2; ++k) {
      gkyl_array_copy(fluid[k], fluid0);
      for (long loc = 0; loc < fluid0->size && k == 1; ++loc) {
        double *fl = gkyl_array_fetch(fluid[k], loc);
        for (int i = 5 * nb; i < 9 * nb; ++i) {
          fl[i] *= 2.0;
        }
      }
      if (pass == 0) {
        gkyl_dg_fluid_limiter_slope(mls[k].up, &mls[k].local, 0, 0, fluid[k]);
      } else {
        gkyl_dg_fluid_limiter_positivity(mls[k].up, &mls[k].local, fluid[k], 0);
      }
    }
    bool is_same = true, is_changed = false;
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &mls[0].local);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&mls[0].local, iter.idx);
      const double *f1 = gkyl_array_cfetch(fluid[0], loc), *f4 = gkyl_array_cfetch(fluid[1], loc);
      const double *f0 = gkyl_array_cfetch(fluid0, loc);
      for (int i = 0; i < 9 * nb; ++i) {
        is_same = is_same && f4[i] == (i < 5 * nb ? 1.0 : 2.0) * f1[i];
        is_changed = is_changed || f1[i] != f0[i];
      }
    }
    TEST_CHECK(is_same && is_changed);
    TEST_MSG(
      "%dx, divergence scheme %d, %s limiter", cdim, divb, pass == 0 ? "slope" : "positivity"
    );
  }
  for (int k = 0; k < 2; ++k) {
    gkyl_array_release(fluid[k]);
    mhd_lim_release(&mls[k]);
  }
  gkyl_array_release(fluid0);
}

static void
test_mhd_mu0(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    test_mhd_mu0_case(GKYL_MHD_DIVB_GLM, cdim);
    test_mhd_mu0_case(GKYL_MHD_DIVB_NONE, cdim);
  }
}

TEST_LIST = {
  {"waves", test_waves},
  {"mixed", test_mixed},
  {"mirror", test_mirror},
  {"maps", test_maps},
  {"average", test_average},
  {"no_waves", test_no_waves},
  {"affine", test_affine},
  {"polar", test_polar},
  {"positivity", test_positivity},
  {"positivity_cold", test_positivity_cold},
  {"mask", test_mask},
  {"mhd_smooth", test_mhd_smooth},
  {"mhd_waves", test_mhd_waves},
  {"mhd_positivity", test_mhd_positivity},
  {"mhd_mu0", test_mhd_mu0},
#ifdef GKYL_HAVE_CUDA
  {"device", test_device},
#endif
  {NULL, NULL}
};
