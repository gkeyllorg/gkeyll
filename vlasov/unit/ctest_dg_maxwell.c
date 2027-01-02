#include <acutest.h>

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_bc_basic.h>
#include <gkyl_dg_bc_wedge.h>
#include <gkyl_dg_array_mask.h>
#include <gkyl_dg_conf_flux_surf.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_dg_geom.h>
#include <gkyl_dg_gr_maxwell_divide_Jc.h>
#include <gkyl_dg_maxwell.h>
#include <gkyl_dg_maxwell_divide_map_jac.h>
#include <gkyl_dg_maxwell_priv.h>
#include <gkyl_dg_node_geom.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_hyper_dg.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_vlasov_position_map.h>

void
test_dg_max_ho()
{
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, 1, 1);

  // Identity position map providing the (required) conf-space Jacobian.
  double lower[] = {0.0}, upper[] = {1.0};
  int cells[] = {8}, ghost[] = {1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 1, lower, upper, cells);
  struct gkyl_range crange, crange_ext;
  gkyl_create_grid_ranges(&grid, ghost, &crange_ext, &crange);
  struct gkyl_vlasov_position_map_inp inp_pmap[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_position_map *pos_map =
    gkyl_vlasov_position_map_new(&grid, &crange, &crange_ext, &basis, inp_pmap, false);
  struct gkyl_array *conf_flux_surf =
    gkyl_array_new(GKYL_DOUBLE, gkyl_dg_conf_flux_surf_num_comp(&basis, 8), crange_ext.volume);
  struct gkyl_dg_node_geom *node_geom = gkyl_dg_node_geom_new(&(struct gkyl_dg_node_geom_inp){
    .grid = &grid,
    .conf_basis = &basis,
    .range = &crange_ext,
  });

  // Input structure for building the dg eqn object
  struct gkyl_dg_maxwell_inp inp_dg_maxwell = {
    .cbasis = &basis,
    .crange = &crange,
    .jacob_pos = pos_map->jacob_pos,
    .conf_flux_surf = conf_flux_surf,
    .node_geom = node_geom,
    .lightSpeed = 1.0,
    .field_id = GKYL_FIELD_E_B,
    .elcErrorSpeedFactor = 0.5,
    .mgnErrorSpeedFactor = 0.25,
    .use_gpu = false,
  };
  struct gkyl_dg_eqn *eqn = gkyl_dg_maxwell_inew(&inp_dg_maxwell);

  TEST_CHECK(eqn->num_equations == 8);

  // this is not possible from user code and should NOT be done. This
  // is for testing only
  struct dg_maxwell *maxwell = container_of(eqn, struct dg_maxwell, eqn);

  TEST_CHECK(maxwell->maxwell_data.c == 1.0);
  TEST_CHECK(maxwell->maxwell_data.chi == 0.5);
  TEST_CHECK(maxwell->maxwell_data.gamma == 0.25);

  struct dg_maxwell *m_on_dev = container_of(eqn->on_dev, struct dg_maxwell, eqn);

  TEST_CHECK(m_on_dev->maxwell_data.c == 1.0);
  TEST_CHECK(m_on_dev->maxwell_data.chi == 0.5);
  TEST_CHECK(m_on_dev->maxwell_data.gamma == 0.25);

  gkyl_dg_eqn_release(eqn);
  gkyl_dg_node_geom_release(node_geom);
  gkyl_array_release(conf_flux_surf);
  gkyl_vlasov_position_map_release(pos_map);
}

// Energy of the face-flux update. With the interface flux
//   Fhat = (F_l + F_r)/2 - tau s (Q_r - Q_l)/2
// (s the speed of each component: c for the tangential fields, c chi for (E_n, phi) and c gamma
// for (B_n, psi)) and absorbing boundaries on every edge of the domain, the rate of change of the
// energy
//   (1/2) int [ |E|^2 + c^2 phi^2 + c^2 |B|^2 + psi^2 ] dx
// of any state is minus one half of the boundary integral of the speeds times the energy
// densities of the components, minus tau/2 times the integral over the interior faces of the
// speeds times the energy densities of the jumps. The ghost cells hold large values that must not
// enter. The CFL rate of every cell is (2p+1) c max(1, chi, gamma) sum_d 1/dx_d.

// Speeds times the energy densities of the components of q on a face of direction dir.
static double
maxwell_face_energy_density(int dir, double c, double chi, double gamma, const double *q)
{
  double c2 = c * c, density = 0.0;
  for (int d = 0; d < 3; ++d) {
    if (d == dir) {
      density += c * chi * q[d] * q[d] + c * gamma * c2 * q[3 + d] * q[3 + d];
    } else {
      density += c * q[d] * q[d] + c * c2 * q[3 + d] * q[3 + d];
    }
  }
  return density + c * chi * c2 * q[6] * q[6] + c * gamma * q[7] * q[7];
}

static void
test_dg_maxwell_energy(int cdim, int poly_order, bool use_tensor, double tau)
{
  struct gkyl_basis basis;
  if (use_tensor) {
    gkyl_cart_modal_tensor(&basis, cdim, poly_order);
  } else {
    gkyl_cart_modal_serendip(&basis, cdim, poly_order);
  }
  int num_basis = basis.num_basis;

  double lower[] = {0.0, -1.0, 0.5}, upper[] = {1.0, 2.0, 1.75};
  int cells[] = {4, 3, 2}, ghost[] = {1, 1, 1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_range crange, crange_ext;
  gkyl_create_grid_ranges(&grid, ghost, &crange_ext, &crange);
  struct gkyl_vlasov_position_map_inp inp_pmap[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_position_map *pos_map =
    gkyl_vlasov_position_map_new(&grid, &crange, &crange_ext, &basis, inp_pmap, false);

  double light_speed = 1.5, chi = 0.75, gamma = 1.25;
  struct gkyl_dg_node_geom *node_geom = gkyl_dg_node_geom_new(&(struct gkyl_dg_node_geom_inp){
    .grid = &grid,
    .conf_basis = &basis,
    .range = &crange_ext,
  });
  struct gkyl_array *conf_flux_surf =
    gkyl_array_new(GKYL_DOUBLE, gkyl_dg_conf_flux_surf_num_comp(&basis, 8), crange_ext.volume);
  struct gkyl_dg_maxwell_inp inp_dg_maxwell = {
    .cbasis = &basis,
    .crange = &crange,
    .jacob_pos = pos_map->jacob_pos,
    .conf_flux_surf = conf_flux_surf,
    .node_geom = node_geom,
    .lightSpeed = light_speed,
    .field_id = GKYL_FIELD_E_B,
    .elcErrorSpeedFactor = chi,
    .mgnErrorSpeedFactor = gamma,
    .rp_type = GKYL_MAXWELL_FRAME_RP_ROE,
    .tau = tau,
    .use_gpu = false,
  };
  for (int d = 0; d < 2 * cdim; ++d) {
    inp_dg_maxwell.bc[d] = GKYL_DG_MAXWELL_FLUX_BC_ABSORB;
  }
  struct gkyl_dg_eqn *eqn = gkyl_dg_maxwell_inew(&inp_dg_maxwell);
  struct gkyl_dg_conf_flux_surf *calc_flux = gkyl_dg_conf_flux_surf_new(&grid, eqn, false);
  double light_speed_sq = light_speed * light_speed;

  int up_dirs[GKYL_MAX_DIM] = {0, 1, 2}, zero_flux_flags[2 * GKYL_MAX_DIM] = {0};
  struct gkyl_hyper_dg *slvr =
    gkyl_hyper_dg_new(&grid, &basis, eqn, cdim, up_dirs, zero_flux_flags, 1, false);

  struct gkyl_array *em = gkyl_array_new(GKYL_DOUBLE, 8 * num_basis, crange_ext.volume);
  struct gkyl_array *rhs = gkyl_array_new(GKYL_DOUBLE, 8 * num_basis, crange_ext.volume);
  struct gkyl_array *cflrate = gkyl_array_new(GKYL_DOUBLE, 1, crange_ext.volume);
  struct gkyl_array *rate_surf = gkyl_array_new(GKYL_DOUBLE, cdim, crange_ext.volume);

  // Large values everywhere (the ghost cells keep them), a different value in every coefficient
  // of every interior cell.
  gkyl_array_clear(em, 1.0e3);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &crange);
  while (gkyl_range_iter_next(&iter)) {
    long linc = gkyl_range_idx(&crange, iter.idx);
    double *em_d = gkyl_array_fetch(em, linc);
    for (int k = 0; k < 8 * num_basis; ++k) {
      em_d[k] = sin(1.0 + 0.7 * linc + 1.3 * k);
    }
  }

  gkyl_array_clear(rhs, 0.0);
  gkyl_array_clear(cflrate, 0.0);
  gkyl_dg_conf_flux_surf_advance(calc_flux, &crange, em, rate_surf, cflrate, conf_flux_surf);
  gkyl_hyper_dg_advance(slvr, &crange, em, cflrate, rhs);

  double cfl_ref = 0.0;
  for (int d = 0; d < cdim; ++d) {
    cfl_ref += (2 * poly_order + 1) * light_speed * fmax(1.0, fmax(chi, gamma)) / grid.dx[d];
  }
  double max_cfl_err = 0.0;

  // Energy weights of the eight components.
  double weight[8] = {1.0, 1.0, 1.0, light_speed_sq, light_speed_sq, light_speed_sq, light_speed_sq,
                      1.0};
  double cell_fac = grid.cellVolume / pow(2.0, cdim);
  double energy_rate = 0.0;
  gkyl_range_iter_init(&iter, &crange);
  while (gkyl_range_iter_next(&iter)) {
    long linc = gkyl_range_idx(&crange, iter.idx);
    const double *em_d = gkyl_array_cfetch(em, linc);
    const double *rhs_d = gkyl_array_cfetch(rhs, linc);
    const double *cfl_d = gkyl_array_cfetch(cflrate, linc);
    max_cfl_err = fmax(max_cfl_err, fabs(cfl_d[0] - cfl_ref) / cfl_ref);
    for (int c = 0; c < 8; ++c) {
      for (int k = 0; k < num_basis; ++k) {
        energy_rate += cell_fac * weight[c] * em_d[c * num_basis + k] * rhs_d[c * num_basis + k];
      }
    }
  }

  // Face integrals with a four-point Gauss-Legendre rule in each direction of the face.
  double gl_node[4] = {
    -0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526
  };
  double gl_weight[4] = {
    0.3478548451374538, 0.6521451548625461, 0.6521451548625461, 0.3478548451374538
  };
  int num_face_quad = cdim == 1 ? 1 : (cdim == 2 ? 4 : 16);

  double face_rate = 0.0;
  for (int dir = 0; dir < cdim; ++dir) {
    double face_fac = grid.cellVolume / grid.dx[dir] / pow(2.0, cdim - 1);
    // The lower face of every cell and the upper face of the last cell of the direction.
    gkyl_range_iter_init(&iter, &crange);
    while (gkyl_range_iter_next(&iter)) {
      const double *em_d = gkyl_array_cfetch(em, gkyl_range_idx(&crange, iter.idx));
      bool is_lower_edge = iter.idx[dir] == crange.lower[dir];
      bool is_upper_edge = iter.idx[dir] == crange.upper[dir];
      int idx_l[GKYL_MAX_DIM];
      gkyl_copy_int_arr(cdim, iter.idx, idx_l);
      idx_l[dir] -= 1;
      const double *em_l = gkyl_array_cfetch(em, gkyl_range_idx(&crange, idx_l));

      for (int n = 0; n < num_face_quad; ++n) {
        // Reference coordinates of the quadrature node on the face.
        double xi_lo[3], xi_up[3], xi_l[3], quad_weight = 1.0;
        int node = n;
        for (int d = 0; d < cdim; ++d) {
          if (d == dir) {
            xi_lo[d] = -1.0;
            xi_up[d] = xi_l[d] = 1.0;
          } else {
            xi_lo[d] = xi_up[d] = xi_l[d] = gl_node[node % 4];
            quad_weight *= gl_weight[node % 4];
            node /= 4;
          }
        }
        double q_lo[8], q_up[8], jump[8];
        for (int c = 0; c < 8; ++c) {
          q_lo[c] = basis.eval_expand(xi_lo, &em_d[c * num_basis]);
          q_up[c] = basis.eval_expand(xi_up, &em_d[c * num_basis]);
          jump[c] = is_lower_edge ? 0.0 : q_lo[c] - basis.eval_expand(xi_l, &em_l[c * num_basis]);
        }
        double density = 0.0;
        if (is_lower_edge) {
          density += maxwell_face_energy_density(dir, light_speed, chi, gamma, q_lo);
        }
        if (is_upper_edge) {
          density += maxwell_face_energy_density(dir, light_speed, chi, gamma, q_up);
        }
        density += tau * maxwell_face_energy_density(dir, light_speed, chi, gamma, jump);
        face_rate -= 0.5 * face_fac * quad_weight * density;
      }
    }
  }

  TEST_CHECK(max_cfl_err < 1.0e-15);
  TEST_MSG("%dx p%d: largest relative error of the CFL rate %.3e", cdim, poly_order, max_cfl_err);
  TEST_CHECK(face_rate < 0.0);
  TEST_CHECK(gkyl_compare(energy_rate, face_rate, 1e-12));
  TEST_MSG(
    "%dx p%d tau = %g: energy rate %.15e, face integrals %.15e", cdim, poly_order, tau, energy_rate,
    face_rate
  );

  gkyl_array_release(em);
  gkyl_array_release(rhs);
  gkyl_array_release(cflrate);
  gkyl_array_release(rate_surf);
  gkyl_hyper_dg_release(slvr);
  gkyl_dg_eqn_release(eqn);
  gkyl_dg_conf_flux_surf_release(calc_flux);
  gkyl_array_release(conf_flux_surf);
  gkyl_dg_node_geom_release(node_geom);
  gkyl_vlasov_position_map_release(pos_map);
}

static void
test_dg_maxwell_energy_all(int cdim, int poly_order, bool use_tensor)
{
  test_dg_maxwell_energy(cdim, poly_order, use_tensor, 0.0);
  test_dg_maxwell_energy(cdim, poly_order, use_tensor, 0.6);
  test_dg_maxwell_energy(cdim, poly_order, use_tensor, 1.0);
}

void
test_dg_maxwell_energy_1x()
{
  test_dg_maxwell_energy_all(1, 1, false);
  test_dg_maxwell_energy_all(1, 2, false);
  test_dg_maxwell_energy_all(1, 3, false);
}

void
test_dg_maxwell_energy_2x()
{
  test_dg_maxwell_energy_all(2, 1, false);
  test_dg_maxwell_energy_all(2, 2, false);
  test_dg_maxwell_energy_all(2, 3, false);
  test_dg_maxwell_energy_all(2, 2, true);
  test_dg_maxwell_energy_all(2, 3, true);
}

void
test_dg_maxwell_energy_3x()
{
  test_dg_maxwell_energy_all(3, 1, false);
  test_dg_maxwell_energy_all(3, 2, false);
  test_dg_maxwell_energy_all(3, 2, true);
}

// Non-orthogonal sinusoidal maps of [0, 1]^cdim that repeat up to a translation over the unit
// period of each coordinate.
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

// The uniform field of the eight components in ctx.
static void
uniform_field(double t, const double *xn, double *fout, void *ctx)
{
  const double *q = ctx;
  for (int i = 0; i < 8; ++i) {
    fout[i] = q[i];
  }
}

// The Maxwell solve of a grid mapped by a periodic map (wavy1_map, wavy2_map or wavy3_map), every
// direction periodic: the geometry of the map with p + 2 nodes per direction (and 4
// Gauss-Lobatto nodes per direction of the curl form in 3D), its node geometry, the face fluxes and the
// equation object, with the speed of light 1.5 and the correction speeds 0.75 and 1.25 (in units
// of the speed of light).
struct mapped_solve {
  int cdim, num_basis;
  struct gkyl_basis basis;
  struct gkyl_rect_grid grid;
  struct gkyl_range crange, crange_ext;
  double light_speed, chi, gamma;
  struct gkyl_vlasov_position_map *pos_map;
  struct gkyl_dg_geom *dg_geom;
  struct gkyl_dg_node_geom *node_geom;
  struct gkyl_array *conf_flux_surf, *rate_surf, *cflrate, *em_no_J;
  struct gkyl_dg_conf_flux_surf *calc_flux;
  struct gkyl_dg_eqn *eqn;
  struct gkyl_hyper_dg *slvr;
};

// Array of the solve: on the device with use_gpu.
static struct gkyl_array *
mapped_solve_mkarr(bool use_gpu, int ncomp, long size)
{
#ifdef GKYL_HAVE_CUDA
  if (use_gpu) {
    return gkyl_array_cu_dev_new(GKYL_DOUBLE, ncomp, size);
  }
#endif
  return gkyl_array_new(GKYL_DOUBLE, ncomp, size);
}

// The solve on the grid of the given extents and cells mapped by mapc2p, with the flux boundary
// conditions bc of the edges ([dir + edge * cdim]; 0 for ghost cells), on the host or, with
// use_gpu, on the device (the geometry of the map stays on the host; its node geometry, the position
// map, the arrays and the updaters live on the device).
static void
mapped_solve_init_grid_on(
  struct mapped_solve *s, int cdim, int poly_order, bool use_tensor,
  enum gkyl_maxwell_frame_rp rp_type, double tau, const double *lower, const double *upper,
  const int *cells, void (*mapc2p)(double t, const double *xc, double *xp, void *ctx), void *ctx,
  const enum gkyl_dg_maxwell_flux_bc *bc, bool use_gpu
)
{
  s->cdim = cdim;
  if (use_tensor) {
    gkyl_cart_modal_tensor(&s->basis, cdim, poly_order);
  } else {
    gkyl_cart_modal_serendip(&s->basis, cdim, poly_order);
  }
  s->num_basis = s->basis.num_basis;

  int ghost[] = {1, 1, 1};
  gkyl_rect_grid_init(&s->grid, cdim, lower, upper, cells);
  gkyl_create_grid_ranges(&s->grid, ghost, &s->crange_ext, &s->crange);
  struct gkyl_vlasov_position_map_inp inp_pmap[GKYL_MAX_CDIM] = {0};
  s->pos_map = gkyl_vlasov_position_map_new(
    &s->grid, &s->crange, &s->crange_ext, &s->basis, inp_pmap, use_gpu
  );

  s->dg_geom = gkyl_dg_geom_new(&(struct gkyl_dg_geom_inp){
    .grid = &s->grid,
    .range = &s->crange_ext,
    .nquad = poly_order + 2,
    .ncurl = 4,
    .mapc2p = mapc2p,
    .ctx = ctx,
  });
  s->node_geom = gkyl_dg_node_geom_new(&(struct gkyl_dg_node_geom_inp){
    .grid = &s->grid,
    .conf_basis = &s->basis,
    .range = &s->crange_ext,
    .dg_geom = s->dg_geom,
    .use_gpu = use_gpu,
  });

  s->light_speed = 1.5;
  s->chi = 0.75;
  s->gamma = 1.25;
  s->conf_flux_surf = mapped_solve_mkarr(
    use_gpu, gkyl_dg_conf_flux_surf_num_comp(&s->basis, 8), s->crange_ext.volume
  );
  struct gkyl_dg_maxwell_inp inp_eqn = {
    .cbasis = &s->basis,
    .crange = &s->crange,
    .jacob_pos = s->pos_map->jacob_pos,
    .conf_flux_surf = s->conf_flux_surf,
    .node_geom = s->node_geom,
    .lightSpeed = s->light_speed,
    .field_id = GKYL_FIELD_E_B,
    .elcErrorSpeedFactor = s->chi,
    .mgnErrorSpeedFactor = s->gamma,
    .rp_type = rp_type,
    .tau = tau,
    .use_gpu = use_gpu,
  };
  for (int i = 0; i < 2 * cdim; ++i) {
    inp_eqn.bc[i] = bc[i];
  }
  s->eqn = gkyl_dg_maxwell_inew(&inp_eqn);
  s->calc_flux = gkyl_dg_conf_flux_surf_new(&s->grid, s->eqn, use_gpu);
  int up_dirs[GKYL_MAX_DIM] = {0, 1, 2}, zero_flux_flags[2 * GKYL_MAX_DIM] = {0};
  s->slvr =
    gkyl_hyper_dg_new(&s->grid, &s->basis, s->eqn, cdim, up_dirs, zero_flux_flags, 1, use_gpu);

  s->rate_surf = mapped_solve_mkarr(use_gpu, cdim, s->crange_ext.volume);
  s->cflrate = mapped_solve_mkarr(use_gpu, 1, s->crange_ext.volume);
  s->em_no_J = mapped_solve_mkarr(use_gpu, 8 * s->num_basis, s->crange_ext.volume);
}

// The same on the host.
static void
mapped_solve_init_grid(
  struct mapped_solve *s, int cdim, int poly_order, bool use_tensor,
  enum gkyl_maxwell_frame_rp rp_type, double tau, const double *lower, const double *upper,
  const int *cells, void (*mapc2p)(double t, const double *xc, double *xp, void *ctx), void *ctx,
  const enum gkyl_dg_maxwell_flux_bc *bc
)
{
  mapped_solve_init_grid_on(
    s, cdim, poly_order, use_tensor, rp_type, tau, lower, upper, cells, mapc2p, ctx, bc, false
  );
}

// The solve on [0, 1]^cdim mapped by the periodic map of the dimension, every direction with
// ghost cells.
static void
mapped_solve_init(
  struct mapped_solve *s, int cdim, int poly_order, bool use_tensor,
  enum gkyl_maxwell_frame_rp rp_type, double tau
)
{
  double lower[] = {0.0, 0.0, 0.0}, upper[] = {1.0, 1.0, 1.0};
  int cells[] = {6, 5, 4};
  enum gkyl_dg_maxwell_flux_bc bc[2 * GKYL_MAX_CDIM] = {0};
  mapped_solve_init_grid(
    s, cdim, poly_order, use_tensor, rp_type, tau, lower, upper, cells,
    cdim == 1 ? wavy1_map : (cdim == 2 ? wavy2_map : wavy3_map), 0, bc
  );
}

// The right side of the state em (the fields times the Jacobian of the map, its ghost cells set):
// the fields without the Jacobian of the map (em_no_J), the face fluxes and the volume and
// surface terms.
static void
mapped_solve_rhs(struct mapped_solve *s, const struct gkyl_array *em, struct gkyl_array *rhs)
{
  gkyl_dg_maxwell_divide_map_jac(&s->basis, &s->crange_ext, s->node_geom, em, s->em_no_J);
  gkyl_array_clear(rhs, 0.0);
  gkyl_array_clear(s->cflrate, 0.0);
  gkyl_dg_conf_flux_surf_advance(
    s->calc_flux, &s->crange, s->em_no_J, s->rate_surf, s->cflrate, s->conf_flux_surf
  );
  gkyl_hyper_dg_advance(s->slvr, &s->crange, s->em_no_J, s->cflrate, rhs);
}

static void
mapped_solve_release(struct mapped_solve *s)
{
  gkyl_array_release(s->em_no_J);
  gkyl_array_release(s->cflrate);
  gkyl_array_release(s->rate_surf);
  gkyl_hyper_dg_release(s->slvr);
  gkyl_dg_eqn_release(s->eqn);
  gkyl_dg_conf_flux_surf_release(s->calc_flux);
  gkyl_array_release(s->conf_flux_surf);
  gkyl_dg_node_geom_release(s->node_geom);
  gkyl_dg_geom_release(s->dg_geom);
  gkyl_vlasov_position_map_release(s->pos_map);
}

// A uniform field on the mapped grid: with the evolved field the projection of the field times
// the Jacobian of the map (gkyl_dg_geom_proj_jac, the ghost cells included), the face fluxes and
// the volume term cancel in every cell to round-off, with the Roe and Lax fluxes.
static void
test_dg_maxwell_mapped_uniform(
  int cdim, int poly_order, bool use_tensor, enum gkyl_maxwell_frame_rp rp_type
)
{
  struct mapped_solve s;
  mapped_solve_init(&s, cdim, poly_order, use_tensor, rp_type, 1.0);
  struct gkyl_array *em = gkyl_array_new(GKYL_DOUBLE, 8 * s.num_basis, s.crange_ext.volume);
  struct gkyl_array *rhs = gkyl_array_new(GKYL_DOUBLE, 8 * s.num_basis, s.crange_ext.volume);

  double q0[8] = {0.7, -0.4, 0.25, 0.3, 0.55, -0.6, 0.2, -0.35};
  gkyl_dg_geom_proj_jac(s.dg_geom, &s.basis, &s.crange_ext, 0.0, uniform_field, q0, 8, em);
  mapped_solve_rhs(&s, em, rhs);

  // Each term of the right side is of the size of the largest speed times the largest flux of the
  // field (c^2 B in the flux of E) over the cell length.
  double q_max = 0.0, dx_min = s.grid.dx[0];
  for (int i = 0; i < 8; ++i) {
    q_max = fmax(q_max, fabs(q0[i]));
  }
  for (int d = 1; d < cdim; ++d) {
    dx_min = fmin(dx_min, s.grid.dx[d]);
  }
  double scale = s.light_speed * fmax(1.0, fmax(s.chi, s.gamma)) * s.light_speed * s.light_speed *
                 q_max / dx_min;
  double max_rhs = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s.crange);
  while (gkyl_range_iter_next(&iter)) {
    const double *rhs_d = gkyl_array_cfetch(rhs, gkyl_range_idx(&s.crange, iter.idx));
    for (int k = 0; k < 8 * s.num_basis; ++k) {
      max_rhs = fmax(max_rhs, fabs(rhs_d[k]));
    }
  }
  TEST_CHECK(max_rhs < 1.0e-12 * scale);
  TEST_MSG(
    "%dx p%d %s rp %d: largest |rhs| %.3e, scale %.3e", cdim, poly_order,
    use_tensor ? "tensor" : "ser", rp_type, max_rhs, scale
  );

  gkyl_array_release(em);
  gkyl_array_release(rhs);
  mapped_solve_release(&s);
}

static void
test_dg_maxwell_mapped_uniform_all(void)
{
  enum gkyl_maxwell_frame_rp rps[2] = {GKYL_MAXWELL_FRAME_RP_ROE, GKYL_MAXWELL_FRAME_RP_LAX};
  for (int r = 0; r < 2; ++r) {
    for (int p = 1; p <= 3; ++p) {
      test_dg_maxwell_mapped_uniform(1, p, false, rps[r]);
      test_dg_maxwell_mapped_uniform(2, p, false, rps[r]);
    }
    test_dg_maxwell_mapped_uniform(2, 2, true, rps[r]);
    test_dg_maxwell_mapped_uniform(2, 3, true, rps[r]);
    test_dg_maxwell_mapped_uniform(3, 1, false, rps[r]);
    test_dg_maxwell_mapped_uniform(3, 2, false, rps[r]);
    test_dg_maxwell_mapped_uniform(3, 2, true, rps[r]);
  }
}

// The energy (1/2) int Q_h W q on the mapped grid, of the state q (the fields times the Jacobian
// of the map) and its fields without the Jacobian Q_h, with W the weights of the components (1 for
// E and psi, c^2 for B and phi): its rate int Q_h W dq/dt, for a state with a different value in
// every coefficient of every cell (the ghost cells hold the periodic image), vanishes to
// round-off with the central flux (the Roe flux with tau = 0), and is negative with the upwind flux
// (tau = 1) and the Lax flux.
static void
test_dg_maxwell_mapped_energy(
  int cdim, int poly_order, bool use_tensor, enum gkyl_maxwell_frame_rp rp_type, double tau
)
{
  struct mapped_solve s;
  mapped_solve_init(&s, cdim, poly_order, use_tensor, rp_type, tau);
  int nb = s.num_basis;
  struct gkyl_array *em = gkyl_array_new(GKYL_DOUBLE, 8 * nb, s.crange_ext.volume);
  struct gkyl_array *rhs = gkyl_array_new(GKYL_DOUBLE, 8 * nb, s.crange_ext.volume);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s.crange_ext);
  while (gkyl_range_iter_next(&iter)) {
    int idx_per[GKYL_MAX_DIM];
    for (int d = 0; d < cdim; ++d) {
      int n = s.crange.upper[d] - s.crange.lower[d] + 1;
      idx_per[d] = s.crange.lower[d] + ((iter.idx[d] - s.crange.lower[d]) % n + n) % n;
    }
    long linc = gkyl_range_idx(&s.crange, idx_per);
    double *em_d = gkyl_array_fetch(em, gkyl_range_idx(&s.crange_ext, iter.idx));
    for (int k = 0; k < 8 * nb; ++k) {
      em_d[k] = sin(1.0 + 0.7 * linc + 1.3 * k);
    }
  }
  mapped_solve_rhs(&s, em, rhs);

  double c2 = s.light_speed * s.light_speed;
  double weight[8] = {1.0, 1.0, 1.0, c2, c2, c2, c2, 1.0};
  double cell_fac = s.grid.cellVolume / pow(2.0, cdim);
  double rate = 0.0, scale = 0.0;
  gkyl_range_iter_init(&iter, &s.crange);
  while (gkyl_range_iter_next(&iter)) {
    long linc = gkyl_range_idx(&s.crange, iter.idx);
    const double *q_d = gkyl_array_cfetch(s.em_no_J, linc);
    const double *rhs_d = gkyl_array_cfetch(rhs, linc);
    for (int c = 0; c < 8; ++c) {
      for (int k = 0; k < nb; ++k) {
        double term = cell_fac * weight[c] * q_d[c * nb + k] * rhs_d[c * nb + k];
        rate += term;
        scale += fabs(term);
      }
    }
  }
  bool is_central = rp_type == GKYL_MAXWELL_FRAME_RP_ROE && tau == 0.0;
  if (is_central) {
    TEST_CHECK(fabs(rate) < 1.0e-12 * scale);
  } else {
    TEST_CHECK(rate < 0.0);
  }
  TEST_MSG(
    "%dx p%d %s rp %d tau %g: energy rate %.3e, sum of the magnitudes of its terms %.3e", cdim,
    poly_order, use_tensor ? "tensor" : "ser", rp_type, tau, rate, scale
  );

  gkyl_array_release(em);
  gkyl_array_release(rhs);
  mapped_solve_release(&s);
}

static void
test_dg_maxwell_mapped_energy_conf(int cdim, int poly_order, bool use_tensor)
{
  test_dg_maxwell_mapped_energy(cdim, poly_order, use_tensor, GKYL_MAXWELL_FRAME_RP_ROE, 0.0);
  test_dg_maxwell_mapped_energy(cdim, poly_order, use_tensor, GKYL_MAXWELL_FRAME_RP_ROE, 1.0);
  test_dg_maxwell_mapped_energy(cdim, poly_order, use_tensor, GKYL_MAXWELL_FRAME_RP_LAX, 0.0);
}

static void
test_dg_maxwell_mapped_energy_all(void)
{
  for (int p = 1; p <= 3; ++p) {
    test_dg_maxwell_mapped_energy_conf(1, p, false);
    test_dg_maxwell_mapped_energy_conf(2, p, false);
  }
  test_dg_maxwell_mapped_energy_conf(2, 2, true);
  test_dg_maxwell_mapped_energy_conf(2, 3, true);
  test_dg_maxwell_mapped_energy_conf(3, 1, false);
  test_dg_maxwell_mapped_energy_conf(3, 2, false);
  test_dg_maxwell_mapped_energy_conf(3, 2, true);
}

// Map of (r, theta[, z]) onto a sector of an annulus (a cylinder shell) whose radius is perturbed
// with four periods around the circle: it repeats up to the rotation by pi/2 over that angle.
static void
sector_map(double t, const double *xc, double *xp, void *ctx)
{
  const int *cdim = ctx;
  double r = xc[0], th = xc[1];
  double rad = r + 0.04 * sin(4.0 * th) * sin(M_PI * (r - 0.5));
  xp[0] = rad * cos(th);
  xp[1] = rad * sin(th);
  if (*cdim == 3) {
    xp[2] = xc[2] + 0.03 * sin(4.0 * th) * sin(2.0 * M_PI * xc[2]);
  }
}

// The ghost cells of the directions from 1 on take the periodic image of em, direction by
// direction; those of direction 0 (walls, not read) take NaN.
static void
sector_fill_ghost(const struct mapped_solve *s, struct gkyl_array *em)
{
  int nghost[] = {1, 1, 1};
  for (int d = 0; d < s->cdim; ++d) {
    int num_cells = s->crange.upper[d] - s->crange.lower[d] + 1;
    for (int e = 0; e < 2; ++e) {
      struct gkyl_range skin_r, ghost_r;
      gkyl_skin_ghost_ranges(
        &skin_r, &ghost_r, d, e == 0 ? GKYL_LOWER_EDGE : GKYL_UPPER_EDGE, &s->crange_ext, nghost
      );
      struct gkyl_range_iter iter;
      gkyl_range_iter_init(&iter, &ghost_r);
      while (gkyl_range_iter_next(&iter)) {
        int idx_per[GKYL_MAX_DIM];
        gkyl_copy_int_arr(s->cdim, iter.idx, idx_per);
        idx_per[d] += e == 0 ? num_cells : -num_cells;
        double *g = gkyl_array_fetch(em, gkyl_range_idx(&s->crange_ext, iter.idx));
        const double *p = gkyl_array_cfetch(em, gkyl_range_idx(&s->crange_ext, idx_per));
        for (int k = 0; k < em->ncomp; ++k) {
          g[k] = d == 0 ? NAN : p[k];
        }
      }
    }
  }
}

// A sector of an annulus (a cylinder shell in 3x) whose map repeats up to the rotation by pi/2
// over the angle of the sector, with perfectly conducting walls in r, the periodic image in the
// ghost cells of the angle and E and B rotated there (gkyl_dg_bc_wedge: upper ghost cells by the
// rotation, lower ghost cells by its transpose), against the full annulus of four such sectors
// with periodic ghost cells, the fields of sector m those of the sector rotated m times: the
// right sides and the CFL rates of the cells of the sector are equal.
static void
test_dg_maxwell_mapped_wedge(
  int cdim, int poly_order, bool use_tensor, enum gkyl_maxwell_frame_rp rp_type, double tau
)
{
  int num_sectors = 4, cells_sec[] = {5, 3, 4}, cells_full[] = {5, 12, 4};
  double lower[] = {0.5, 0.0, 0.0}, upper_sec[] = {1.5, 0.5 * M_PI, 1.0};
  double upper_full[] = {1.5, 2.0 * M_PI, 1.0};
  enum gkyl_dg_maxwell_flux_bc bc[2 * GKYL_MAX_CDIM] = {0};
  bc[0] = bc[cdim] = GKYL_DG_MAXWELL_FLUX_BC_PEC_WALL;

  struct mapped_solve sec, full;
  mapped_solve_init_grid(
    &sec, cdim, poly_order, use_tensor, rp_type, tau, lower, upper_sec, cells_sec, sector_map,
    &cdim, bc
  );
  mapped_solve_init_grid(
    &full, cdim, poly_order, use_tensor, rp_type, tau, lower, upper_full, cells_full, sector_map,
    &cdim, bc
  );
  int nb = sec.num_basis, ncomp = 8 * nb;
  struct gkyl_array *em_sec = gkyl_array_new(GKYL_DOUBLE, ncomp, sec.crange_ext.volume);
  struct gkyl_array *rhs_sec = gkyl_array_new(GKYL_DOUBLE, ncomp, sec.crange_ext.volume);
  struct gkyl_array *em_full = gkyl_array_new(GKYL_DOUBLE, ncomp, full.crange_ext.volume);
  struct gkyl_array *rhs_full = gkyl_array_new(GKYL_DOUBLE, ncomp, full.crange_ext.volume);
  gkyl_array_clear(em_sec, 0.0);
  gkyl_array_clear(em_full, 0.0);

  // A different value in every coefficient of every cell of the sector; in sector m of the full
  // annulus the same state with E and B rotated m times by pi/2 about z.
  double quarter[3][3] = {{0.0, -1.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 0.0, 1.0}};
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &sec.crange);
  while (gkyl_range_iter_next(&iter)) {
    long linc = gkyl_range_idx(&sec.crange, iter.idx);
    double *q_sec = gkyl_array_fetch(em_sec, gkyl_range_idx(&sec.crange_ext, iter.idx));
    for (int k = 0; k < ncomp; ++k) {
      q_sec[k] = sin(1.0 + 0.7 * linc + 1.3 * k);
    }
    double rot_m[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
    for (int m = 0; m < num_sectors; ++m) {
      int idx_full[GKYL_MAX_DIM];
      gkyl_copy_int_arr(cdim, iter.idx, idx_full);
      idx_full[1] = iter.idx[1] + m * cells_sec[1];
      double *q_full = gkyl_array_fetch(em_full, gkyl_range_idx(&full.crange_ext, idx_full));
      for (int k = 0; k < ncomp; ++k) {
        q_full[k] = q_sec[k];
      }
      for (int v = 0; v < 6; v += 3) {
        for (int k = 0; k < nb; ++k) {
          for (int i = 0; i < 3; ++i) {
            q_full[(v + i) * nb + k] = rot_m[i][0] * q_sec[v * nb + k] +
                                       rot_m[i][1] * q_sec[(v + 1) * nb + k] +
                                       rot_m[i][2] * q_sec[(v + 2) * nb + k];
          }
        }
      }
      double next[3][3];
      for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
          next[i][j] =
            quarter[i][0] * rot_m[0][j] + quarter[i][1] * rot_m[1][j] + quarter[i][2] * rot_m[2][j];
        }
      }
      for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
          rot_m[i][j] = next[i][j];
        }
      }
    }
  }

  sector_fill_ghost(&full, em_full);
  sector_fill_ghost(&sec, em_sec);
  int nghost[] = {1, 1, 1};
  for (int e = 0; e < 2; ++e) {
    struct gkyl_range skin_r, ghost_r;
    gkyl_skin_ghost_ranges(
      &skin_r, &ghost_r, 1, e == 0 ? GKYL_LOWER_EDGE : GKYL_UPPER_EDGE, &sec.crange_ext, nghost
    );
    struct gkyl_dg_bc_wedge_inp inp = {
      .num_comp = 8,
      .num_basis = nb,
      .num_vec = 2,
      .vec_comp = {0, 3},
      .range_ext = &sec.crange_ext,
      .ghost_r = &ghost_r,
    };
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        inp.rot[i][j] = e == 0 ? quarter[j][i] : quarter[i][j];
      }
    }
    struct gkyl_dg_bc_wedge *wedge = gkyl_dg_bc_wedge_inew(&inp);
    gkyl_dg_bc_wedge_advance(wedge, em_sec);
    gkyl_dg_bc_wedge_release(wedge);
  }

  mapped_solve_rhs(&sec, em_sec, rhs_sec);
  mapped_solve_rhs(&full, em_full, rhs_full);

  double scale = 0.0, max_err = 0.0, max_rate_err = 0.0;
  gkyl_range_iter_init(&iter, &sec.crange);
  while (gkyl_range_iter_next(&iter)) {
    long loc_sec = gkyl_range_idx(&sec.crange_ext, iter.idx);
    long loc_full = gkyl_range_idx(&full.crange_ext, iter.idx);
    const double *r_sec = gkyl_array_cfetch(rhs_sec, loc_sec);
    const double *r_full = gkyl_array_cfetch(rhs_full, loc_full);
    for (int k = 0; k < ncomp; ++k) {
      scale = fmax(scale, fabs(r_sec[k]));
      max_err = fmax(max_err, fabs(r_sec[k] - r_full[k]));
    }
    const double *rate_sec = gkyl_array_cfetch(sec.cflrate, loc_sec);
    const double *rate_full = gkyl_array_cfetch(full.cflrate, loc_full);
    max_rate_err = fmax(max_rate_err, fabs(rate_sec[0] / rate_full[0] - 1.0));
  }
  TEST_CHECK(scale > 0.0 && max_err < 1.0e-11 * scale);
  TEST_MSG(
    "%dx p%d %s rp %d tau %g: largest difference %.3e of %.3e", cdim, poly_order,
    use_tensor ? "tensor" : "ser", rp_type, tau, max_err, scale
  );
  TEST_CHECK(max_rate_err < 1.0e-11);
  TEST_MSG(
    "%dx p%d %s rp %d tau %g: CFL rate difference %.3e", cdim, poly_order,
    use_tensor ? "tensor" : "ser", rp_type, tau, max_rate_err
  );

  gkyl_array_release(em_sec);
  gkyl_array_release(rhs_sec);
  gkyl_array_release(em_full);
  gkyl_array_release(rhs_full);
  mapped_solve_release(&sec);
  mapped_solve_release(&full);
}

static void
test_dg_maxwell_mapped_wedge_conf(int cdim, int poly_order, bool use_tensor)
{
  test_dg_maxwell_mapped_wedge(cdim, poly_order, use_tensor, GKYL_MAXWELL_FRAME_RP_ROE, 0.0);
  test_dg_maxwell_mapped_wedge(cdim, poly_order, use_tensor, GKYL_MAXWELL_FRAME_RP_ROE, 1.0);
  test_dg_maxwell_mapped_wedge(cdim, poly_order, use_tensor, GKYL_MAXWELL_FRAME_RP_LAX, 0.0);
}

static void
test_dg_maxwell_mapped_wedge_all(void)
{
  for (int p = 1; p <= 3; ++p) {
    test_dg_maxwell_mapped_wedge_conf(2, p, false);
  }
  test_dg_maxwell_mapped_wedge_conf(2, 2, true);
  test_dg_maxwell_mapped_wedge_conf(3, 1, false);
  test_dg_maxwell_mapped_wedge_conf(3, 2, false);
}

#ifdef GKYL_HAVE_CUDA

// The mapped solve on the device against the same solve on the host: the right side and the CFL
// rates of a state with a different value in every coefficient of every cell (the ghost cells hold
// the periodic image) agree to round-off. The node geometry, the prepared faces, the
// fields without the Jacobian of the map, the face fluxes and the volume and surface terms are
// those of the device. With with_walls the edges of direction 0 are perfect electrical conductors
// and, in 2x and 3x, those of direction 1 symmetry planes (flux boundary conditions).
static void
test_dg_maxwell_mapped_device_conf(
  int cdim, int poly_order, bool use_tensor, enum gkyl_maxwell_frame_rp rp_type, double tau,
  bool with_walls
)
{
  double lower[] = {0.0, 0.0, 0.0}, upper[] = {1.0, 1.0, 1.0};
  int cells[] = {6, 5, 4};
  enum gkyl_dg_maxwell_flux_bc bc[2 * GKYL_MAX_CDIM] = {0};
  if (with_walls) {
    bc[0] = bc[cdim] = GKYL_DG_MAXWELL_FLUX_BC_PEC_WALL;
    if (cdim > 1) {
      bc[1] = bc[1 + cdim] = GKYL_DG_MAXWELL_FLUX_BC_SYM_WALL;
    }
  }
  void (*map)(double t, const double *xc, double *xp, void *ctx) =
    cdim == 1 ? wavy1_map : (cdim == 2 ? wavy2_map : wavy3_map);
  struct mapped_solve s_ho, s_dev;
  mapped_solve_init_grid_on(
    &s_ho, cdim, poly_order, use_tensor, rp_type, tau, lower, upper, cells, map, 0, bc, false
  );
  mapped_solve_init_grid_on(
    &s_dev, cdim, poly_order, use_tensor, rp_type, tau, lower, upper, cells, map, 0, bc, true
  );
  int ncomp = 8 * s_ho.num_basis;
  long size = s_ho.crange_ext.volume;
  struct gkyl_array *em = gkyl_array_new(GKYL_DOUBLE, ncomp, size);
  struct gkyl_array *rhs = gkyl_array_new(GKYL_DOUBLE, ncomp, size);
  struct gkyl_array *rhs_cmp = gkyl_array_new(GKYL_DOUBLE, ncomp, size);
  struct gkyl_array *cflrate_cmp = gkyl_array_new(GKYL_DOUBLE, 1, size);
  struct gkyl_array *em_dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, ncomp, size);
  struct gkyl_array *rhs_dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, ncomp, size);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s_ho.crange_ext);
  while (gkyl_range_iter_next(&iter)) {
    int idx_per[GKYL_MAX_DIM];
    for (int d = 0; d < cdim; ++d) {
      int n = s_ho.crange.upper[d] - s_ho.crange.lower[d] + 1;
      idx_per[d] = s_ho.crange.lower[d] + ((iter.idx[d] - s_ho.crange.lower[d]) % n + n) % n;
    }
    long linc = gkyl_range_idx(&s_ho.crange, idx_per);
    double *em_d = gkyl_array_fetch(em, gkyl_range_idx(&s_ho.crange_ext, iter.idx));
    for (int k = 0; k < ncomp; ++k) {
      em_d[k] = sin(1.0 + 0.7 * linc + 1.3 * k);
    }
  }
  mapped_solve_rhs(&s_ho, em, rhs);
  gkyl_array_copy(em_dev, em);
  mapped_solve_rhs(&s_dev, em_dev, rhs_dev);
  gkyl_array_copy(rhs_cmp, rhs_dev);
  gkyl_array_copy(cflrate_cmp, s_dev.cflrate);

  double max_rhs = 0.0, max_diff = 0.0, max_rate_diff = 0.0;
  gkyl_range_iter_init(&iter, &s_ho.crange);
  while (gkyl_range_iter_next(&iter)) {
    long linc = gkyl_range_idx(&s_ho.crange, iter.idx);
    const double *rhs_d = gkyl_array_cfetch(rhs, linc);
    const double *rhs_cmp_d = gkyl_array_cfetch(rhs_cmp, linc);
    for (int k = 0; k < ncomp; ++k) {
      max_rhs = fmax(max_rhs, fabs(rhs_d[k]));
      max_diff = fmax(max_diff, fabs(rhs_d[k] - rhs_cmp_d[k]));
    }
    const double *rate_d = gkyl_array_cfetch(s_ho.cflrate, linc);
    const double *rate_cmp_d = gkyl_array_cfetch(cflrate_cmp, linc);
    TEST_CHECK(rate_d[0] > 0.0);
    max_rate_diff = fmax(max_rate_diff, fabs(rate_d[0] - rate_cmp_d[0]) / rate_d[0]);
  }
  TEST_CHECK(max_rhs > 0.0 && max_diff < 1.0e-12 * max_rhs);
  TEST_MSG(
    "%dx p%d %s rp %d tau %g walls %d: device - host right side %.3e of %.3e", cdim, poly_order,
    use_tensor ? "tensor" : "ser", rp_type, tau, with_walls, max_diff, max_rhs
  );
  TEST_CHECK(max_rate_diff < 1.0e-12);
  TEST_MSG(
    "%dx p%d %s rp %d tau %g walls %d: device - host CFL rate %.3e (relative)", cdim, poly_order,
    use_tensor ? "tensor" : "ser", rp_type, tau, with_walls, max_rate_diff
  );

  gkyl_array_release(em);
  gkyl_array_release(rhs);
  gkyl_array_release(rhs_cmp);
  gkyl_array_release(cflrate_cmp);
  gkyl_array_release(em_dev);
  gkyl_array_release(rhs_dev);
  mapped_solve_release(&s_ho);
  mapped_solve_release(&s_dev);
}

static void
test_dg_maxwell_mapped_device(void)
{
  enum gkyl_maxwell_frame_rp roe = GKYL_MAXWELL_FRAME_RP_ROE, lax = GKYL_MAXWELL_FRAME_RP_LAX;
  for (int walls = 0; walls < 2; ++walls) {
    for (int p = 1; p <= 3; ++p) {
      test_dg_maxwell_mapped_device_conf(1, p, false, roe, 1.0, walls);
      test_dg_maxwell_mapped_device_conf(2, p, false, roe, 1.0, walls);
      test_dg_maxwell_mapped_device_conf(2, p, false, lax, 0.0, walls);
    }
    test_dg_maxwell_mapped_device_conf(2, 2, true, roe, 0.0, walls);
    test_dg_maxwell_mapped_device_conf(2, 3, true, roe, 1.0, walls);
    test_dg_maxwell_mapped_device_conf(3, 1, false, roe, 1.0, walls);
    test_dg_maxwell_mapped_device_conf(3, 1, false, lax, 0.0, walls);
    test_dg_maxwell_mapped_device_conf(3, 2, false, roe, 0.6, walls);
    test_dg_maxwell_mapped_device_conf(3, 2, true, roe, 1.0, walls);
  }
}

int cu_maxwell_test(const struct gkyl_dg_eqn *eqn);

void
test_dg_max_dev()
{
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, 1, 1);

  // Identity position map providing the (required) conf-space Jacobian.
  double lower[] = {0.0}, upper[] = {1.0};
  int cells[] = {8}, ghost[] = {1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 1, lower, upper, cells);
  struct gkyl_range crange, crange_ext;
  gkyl_create_grid_ranges(&grid, ghost, &crange_ext, &crange);
  struct gkyl_vlasov_position_map_inp inp_pmap[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_position_map *pos_map =
    gkyl_vlasov_position_map_new(&grid, &crange, &crange_ext, &basis, inp_pmap, true);
  struct gkyl_array *conf_flux_surf = gkyl_array_cu_dev_new(
    GKYL_DOUBLE, gkyl_dg_conf_flux_surf_num_comp(&basis, 8), crange_ext.volume
  );
  struct gkyl_dg_node_geom_inp node_geom_inp = {
    .grid = &grid,
    .conf_basis = &basis,
    .range = &crange_ext,
    .use_gpu = true,
  };
  struct gkyl_dg_node_geom *node_geom = gkyl_dg_node_geom_new(&node_geom_inp);

  // Input structure for building the dg eqn object
  struct gkyl_dg_maxwell_inp inp_dg_maxwell = {
    .cbasis = &basis,
    .crange = &crange,
    .jacob_pos = pos_map->jacob_pos,
    .conf_flux_surf = conf_flux_surf,
    .node_geom = node_geom,
    .lightSpeed = 1.0,
    .field_id = GKYL_FIELD_E_B,
    .elcErrorSpeedFactor = 0.5,
    .mgnErrorSpeedFactor = 0.25,
    .use_gpu = true,
  };
  struct gkyl_dg_eqn *eqn = gkyl_dg_maxwell_inew(&inp_dg_maxwell);

  // this is not possible from user code and should NOT be done. This
  // is for testing only
  struct dg_maxwell *maxwell = container_of(eqn, struct dg_maxwell, eqn);

  TEST_CHECK(maxwell->maxwell_data.c == 1.0);
  TEST_CHECK(maxwell->maxwell_data.chi == 0.5);
  TEST_CHECK(maxwell->maxwell_data.gamma == 0.25);

  // call CUDA test
  /* int nfail = cu_maxwell_test(eqn->on_dev); */

  /* TEST_CHECK( nfail == 0 ); */

  gkyl_dg_eqn_release(eqn);
  gkyl_dg_node_geom_release(node_geom);
  gkyl_array_release(conf_flux_surf);
  gkyl_vlasov_position_map_release(pos_map);
}

#endif

// At polynomial order 1 the Serendipity and tensor bases coincide: the kernel selection of the
// equation object gives the same kernels for both, in 1x to 3x, on grids without a map and on
// mapped grids (whose volume kernels differ from those without a map), and the same interface,
// theta-pole and Jacobian kernels.
static void
test_dg_maxwell_p1_tensor_kernels(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    struct dg_maxwell ser[2] = {0}, ten[2] = {0};
    for (int m = 0; m < 2; ++m) {
      dg_maxwell_set_kernels(&ser[m], GKYL_BASIS_MODAL_SERENDIPITY, cdim, 1, m == 1);
      dg_maxwell_set_kernels(&ten[m], GKYL_BASIS_MODAL_TENSOR, cdim, 1, m == 1);
      TEST_CHECK(ser[m].eqn.vol_term && ser[m].eqn.vol_term == ten[m].eqn.vol_term);
      TEST_CHECK(ser[m].eqn.surf_term && ser[m].eqn.surf_term == ten[m].eqn.surf_term);
      for (int d = 0; d < cdim; ++d) {
        TEST_CHECK(ser[m].surf_from_flux[d] && ser[m].surf_from_flux[d] == ten[m].surf_from_flux[d]);
      }
    }
    TEST_CHECK(ser[0].eqn.vol_term != ser[1].eqn.vol_term);

    struct dg_maxwell ser_pole = {0}, ten_pole = {0};
    ser_pole.has_pole = ten_pole.has_pole = true;
    dg_maxwell_set_kernels(&ser_pole, GKYL_BASIS_MODAL_SERENDIPITY, cdim, 1, false);
    dg_maxwell_set_kernels(&ten_pole, GKYL_BASIS_MODAL_TENSOR, cdim, 1, false);
    for (int d = 0; d < cdim; ++d) {
      TEST_CHECK(ser_pole.flux_surf[d] && ser_pole.flux_surf[d] == ten_pole.flux_surf[d]);
      TEST_CHECK(
        ser_pole.pole_alpha_quad[d] && ser_pole.pole_alpha_quad[d] == ten_pole.pole_alpha_quad[d]
      );
      TEST_CHECK(ser_pole.pole_flux[d] && ser_pole.pole_flux[d] == ten_pole.pole_flux[d]);
    }
    TEST_CHECK(ser_pole.divide_Jc && ser_pole.divide_Jc == ten_pole.divide_Jc);
  }
}

// Tests of the face fluxes of Maxwell's equations (the face-flux terms of gkyl_dg_maxwell, through
// gkyl_dg_conf_flux_surf), 1x, 2x and 3x, Serendipity p = 1 and p = 2, every face of the grid. At
// points of each face the stored surface expansion is
//   Fhat = (F(Q_l) + F(Q_r))/2 - tau s (Q_r - Q_l)/2
// for the Roe flux, with F the flux along the normal of the face, s the speed of each component
// (c for the tangential fields, c e_fact for (E_n, phi), c b_fact for (B_n, psi)) and Q_l, Q_r the
// traces of the fields of the cells left and right of the face divided by the position-map
// Jacobian of that direction, and the same with tau s = c max(1, e_fact, b_fact) for every
// component for the Lax flux. The rate of each face is (2p+1) c max(1, e_fact, b_fact)
// max(1/J_l, 1/J_r)/dx, and a cell adds the larger of the rates of its two faces in each direction
// to its CFL rate. The faces are checked for:
//   * interior faces and faces with the ghost cells, with a different Jacobian in every cell and
//     direction;
//   * flux boundary conditions (tau = 1 on the faces of the edges): a zero exterior on the
//     absorbing lower edges, and on the open upper edges an exterior with the tangential E and B
//     of the held field in the ghost cell, the normal E, phi and normal B of the boundary cell and
//     no psi. The ghost cells of the fields hold large values that must not enter;
//   * the relaxation of the held field on the GKYL_DG_MAXWELL_FLUX_BC_OPEN_RELAX edges: by a
//     fraction towards the mirror image of the boundary cells, nothing else changed, and fully
//     relaxed a zero-gradient flux of the tangential fields;
//   * the equation object and the updater on the device pass the same checks;
//   * on the identity map (the node geometry of a gkyl_dg_geom without mapc2p) the wall fluxes are the
//     interface fluxes with the mirror images of the boundary cells in the ghost cells
//     (gkyl_bc_basic).
// With GR fields (the node geometry of a metric at the nodes, c = 1):
//   * the Lax flux in the frame of each face is the Lax flux of the coordinate fluxes and speeds
//     at the nodes, with the same rate, for random states, metrics and Jacobians (Serendipity and
//     Tensor, p = 1 and p = 2);
//   * in a conformally flat metric with a shift along the normal, the upwind flux at a node is the
//     Lax flux plus (smax - |A|)/2 times the jump, |A| from the characteristic speeds;
//   * the CFL rate of a cell takes the larger rate of its two faces in each direction;
//   * the theta-pole faces take the Lax flux of the coordinate fluxes of the boundary cell and its
//     reflection, with the geometry of each face (on the host and on the device).
// The Maxwell equation object of an input, with conf_flux_surf the array its surface term reads,
// and the updater that fills that array with the face-flux terms of the object.
struct maxwell_flux {
  struct gkyl_dg_eqn *eqn;
  struct gkyl_dg_conf_flux_surf *up;
};

static struct maxwell_flux
maxwell_flux_new(
  const struct gkyl_rect_grid *grid, const struct gkyl_dg_maxwell_inp *inp,
  const struct gkyl_array *conf_flux_surf
)
{
  struct gkyl_dg_maxwell_inp eqn_inp = *inp;
  eqn_inp.conf_flux_surf = conf_flux_surf;
  struct maxwell_flux mf;
  mf.eqn = gkyl_dg_maxwell_inew(&eqn_inp);
  mf.up = gkyl_dg_conf_flux_surf_new(grid, mf.eqn, inp->use_gpu);
  return mf;
}

static void
maxwell_flux_release(struct maxwell_flux *mf)
{
  gkyl_dg_conf_flux_surf_release(mf->up);
  gkyl_dg_eqn_release(mf->eqn);
}

// A different, non-symmetric value in every coefficient of every cell.
static void
fill_array(struct gkyl_array *arr, double phase)
{
  for (long i = 0; i < arr->size; ++i) {
    double *arr_d = gkyl_array_fetch(arr, i);
    for (int k = 0; k < arr->ncomp; ++k) {
      arr_d[k] = sin(phase + 0.7 * i + 1.3 * k);
    }
  }
}

// Flux of Maxwell's equations along the direction dir, written out with (dir, a, b) cyclic.
static void
maxwell_flux_ref(int dir, double c, double e_fact, double b_fact, const double *q, double *flux)
{
  int a = (dir + 1) % 3, b = (dir + 2) % 3;
  double c2 = c * c;
  flux[dir] = e_fact * c2 * q[6];
  flux[a] = c2 * q[3 + b];
  flux[b] = -c2 * q[3 + a];
  flux[3 + dir] = b_fact * q[7];
  flux[3 + a] = -q[b];
  flux[3 + b] = q[a];
  flux[6] = e_fact * q[dir];
  flux[7] = b_fact * c2 * q[3 + dir];
}

static void
test_dg_maxwell_flux(
  int cdim, int poly_order, bool use_flux_bc, enum gkyl_maxwell_frame_rp rp_type, double tau,
  bool use_gpu
)
{
  double lower[] = {-2.0, -1.0, 0.5}, upper[] = {2.0, 2.0, 1.75};
  int cells[] = {4, 3, 2}, ghost[] = {1, 1, 1};
  double light_speed = 1.7, e_fact = 0.6, b_fact = 1.3;

  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_basis basis, surf_basis;
  gkyl_cart_modal_serendip(&basis, cdim, poly_order);
  if (cdim > 1) {
    gkyl_cart_modal_serendip(&surf_basis, cdim - 1, poly_order);
  }
  int nb = basis.num_basis, ns = cdim > 1 ? surf_basis.num_basis : 1, np = poly_order + 1;

  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  struct gkyl_array *em = gkyl_array_new(GKYL_DOUBLE, 8 * nb, local_ext.volume);
  struct gkyl_array *held = gkyl_array_new(GKYL_DOUBLE, 8 * nb, local_ext.volume);
  struct gkyl_array *jacob = gkyl_array_new(GKYL_DOUBLE, cdim * np, local_ext.volume);
  int num_comp = gkyl_dg_conf_flux_surf_num_comp(&basis, 8);
  TEST_CHECK(num_comp == cdim * 8 * ns);
  struct gkyl_array *flux = gkyl_array_new(GKYL_DOUBLE, num_comp, local_ext.volume);
  struct gkyl_array *rate_surf = gkyl_array_new(GKYL_DOUBLE, cdim, local_ext.volume);
  struct gkyl_array *cflrate = gkyl_array_new(GKYL_DOUBLE, 1, local_ext.volume);

  fill_array(em, 1.0);
  fill_array(held, 2.5);
  gkyl_array_clear(jacob, 1.0);
  if (use_flux_bc) {
    // Large values in the ghost cells of the fields: the flux boundary conditions do not read them.
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &local_ext);
    while (gkyl_range_iter_next(&iter)) {
      if (!gkyl_range_contains_idx(&local, iter.idx)) {
        double *em_d = gkyl_array_fetch(em, gkyl_range_idx(&local_ext, iter.idx));
        for (int k = 0; k < em->ncomp; ++k) {
          em_d[k] = 1.0e3;
        }
      }
    }
  } else {
    // A different Jacobian in every cell and direction.
    for (long i = 0; i < jacob->size; ++i) {
      double *jacob_d = gkyl_array_fetch(jacob, i);
      for (int d = 0; d < cdim; ++d) {
        for (int k = 0; k < np; ++k) {
          jacob_d[d * np + k] = 1.0 + 0.4 * sin(0.9 * i + 1.7 * d);
        }
      }
    }
  }

  struct gkyl_dg_node_geom *node_geom = gkyl_dg_node_geom_new(&(struct gkyl_dg_node_geom_inp){
    .grid = &grid,
    .conf_basis = &basis,
    .range = &local_ext,
    .use_gpu = use_gpu,
  });

  struct gkyl_array *em_run = em, *held_run = held, *jacob_run = jacob, *flux_run = flux;
  struct gkyl_array *rate_surf_run = rate_surf, *cflrate_run = cflrate;
#ifdef GKYL_HAVE_CUDA
  if (use_gpu) {
    em_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, em->ncomp, em->size);
    held_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, held->ncomp, held->size);
    jacob_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, jacob->ncomp, jacob->size);
    flux_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, flux->ncomp, flux->size);
    rate_surf_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, rate_surf->ncomp, rate_surf->size);
    cflrate_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, cflrate->ncomp, cflrate->size);
    gkyl_array_copy(em_run, em);
    gkyl_array_copy(held_run, held);
    gkyl_array_copy(jacob_run, jacob);
  }
#endif

  struct gkyl_dg_maxwell_inp inp = {
    .cbasis = &basis,
    .crange = &local,
    .node_geom = node_geom,
    .jacob_pos = jacob_run,
    .rp_type = rp_type,
    .tau = tau,
    .lightSpeed = light_speed,
    .elcErrorSpeedFactor = e_fact,
    .mgnErrorSpeedFactor = b_fact,
    .held = use_flux_bc ? held_run : 0,
    .use_gpu = use_gpu,
  };
  for (int d = 0; d < cdim; ++d) {
    inp.bc[d] = use_flux_bc ? GKYL_DG_MAXWELL_FLUX_BC_ABSORB : GKYL_DG_MAXWELL_FLUX_BC_NONE;
    inp.bc[d + cdim] = use_flux_bc ? GKYL_DG_MAXWELL_FLUX_BC_OPEN : GKYL_DG_MAXWELL_FLUX_BC_NONE;
  }
  struct maxwell_flux mf = maxwell_flux_new(&grid, &inp, flux_run);
  gkyl_array_clear(flux_run, 0.0);
  gkyl_array_clear(rate_surf_run, 0.0);
  gkyl_array_clear(cflrate_run, 0.0);
  gkyl_dg_conf_flux_surf_advance(mf.up, &local, em_run, rate_surf_run, cflrate_run, flux_run);
  gkyl_array_copy(flux, flux_run);
  gkyl_array_copy(rate_surf, rate_surf_run);
  gkyl_array_copy(cflrate, cflrate_run);
  bool is_lax = rp_type == GKYL_MAXWELL_FRAME_RP_LAX;
  double smax = light_speed * fmax(1.0, fmax(e_fact, b_fact));

  // Two points of each face away from every symmetry line.
  double eta_pts[2][2] = {{0.3, -0.45}, {-0.7, 0.55}};
  double max_err = 0.0, max_flux = 0.0, max_rate_err = 0.0;
  int num_faces = 0;
  for (int dir = 0; dir < cdim; ++dir) {
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &local_ext);
    while (gkyl_range_iter_next(&iter)) {
      // Faces of direction dir, each stored on the cell to its right.
      bool is_face = iter.idx[dir] >= local.lower[dir] && iter.idx[dir] <= local.upper[dir] + 1;
      for (int d = 0; d < cdim; ++d) {
        if (d != dir) {
          is_face = is_face && iter.idx[d] >= local.lower[d] && iter.idx[d] <= local.upper[d];
        }
      }
      if (!is_face) {
        continue;
      }
      num_faces += 1;
      bool is_lower_edge = iter.idx[dir] == local.lower[dir];
      bool is_upper_edge = iter.idx[dir] == local.upper[dir] + 1;
      int idx_l[GKYL_MAX_DIM];
      gkyl_copy_int_arr(cdim, iter.idx, idx_l);
      idx_l[dir] -= 1;
      long loc_l = gkyl_range_idx(&local_ext, idx_l), loc_r = gkyl_range_idx(&local_ext, iter.idx);
      const double *em_l = gkyl_array_cfetch(em, loc_l), *em_r = gkyl_array_cfetch(em, loc_r);
      const double *held_r = gkyl_array_cfetch(held, loc_r);
      double rjac_l = 1.0 / ((const double *)gkyl_array_cfetch(jacob, loc_l))[dir * np];
      double rjac_r = 1.0 / ((const double *)gkyl_array_cfetch(jacob, loc_r))[dir * np];
      const double *flux_d = gkyl_array_cfetch(flux, loc_r);

      // A boundary face of a flux boundary condition has the Jacobian of the boundary cell on both
      // sides.
      double rjac_max = fmax(rjac_l, rjac_r);
      if (use_flux_bc && (is_lower_edge || is_upper_edge)) {
        rjac_max = is_lower_edge ? rjac_r : rjac_l;
      }
      double rate_ref = (2 * poly_order + 1) * smax * rjac_max / grid.dx[dir];
      const double *rate_d = gkyl_array_cfetch(rate_surf, loc_r);
      max_rate_err = fmax(max_rate_err, fabs(rate_d[dir] - rate_ref) / rate_ref);

      for (int pt = 0; pt < 2; ++pt) {
        double xi_l[3], xi_r[3], eta[2];
        int t = 0;
        for (int d = 0; d < cdim; ++d) {
          if (d == dir) {
            xi_l[d] = 1.0;
            xi_r[d] = -1.0;
          } else {
            xi_l[d] = xi_r[d] = eta[t] = eta_pts[pt][t];
            t += 1;
          }
        }
        double q_l[8], q_r[8], h_r[8];
        for (int c = 0; c < 8; ++c) {
          q_l[c] = rjac_l * basis.eval_expand(xi_l, &em_l[c * nb]);
          q_r[c] = rjac_r * basis.eval_expand(xi_r, &em_r[c * nb]);
          h_r[c] = basis.eval_expand(xi_r, &held_r[c * nb]);
        }
        double tau_face = tau;
        bool lax_face = is_lax;
        if (use_flux_bc && is_lower_edge) {
          // absorbing: zero exterior
          tau_face = 1.0;
          lax_face = false;
          for (int c = 0; c < 8; ++c) {
            q_l[c] = 0.0;
          }
        }
        if (use_flux_bc && is_upper_edge) {
          // open: held tangential fields, the normal fields of the boundary cell, no psi
          tau_face = 1.0;
          lax_face = false;
          for (int c = 0; c < 8; ++c) {
            q_r[c] = h_r[c];
          }
          q_r[dir] = q_l[dir];
          q_r[6] = q_l[6];
          q_r[3 + dir] = q_l[3 + dir];
          q_r[7] = 0.0;
        }
        double speed[8];
        for (int c = 0; c < 3; ++c) {
          speed[c] = speed[3 + c] = light_speed;
        }
        speed[dir] = speed[6] = light_speed * e_fact;
        speed[3 + dir] = speed[7] = light_speed * b_fact;

        double flux_l[8], flux_r[8];
        maxwell_flux_ref(dir, light_speed, e_fact, b_fact, q_l, flux_l);
        maxwell_flux_ref(dir, light_speed, e_fact, b_fact, q_r, flux_r);
        for (int c = 0; c < 8; ++c) {
          double diss = lax_face ? smax : tau_face * speed[c];
          double fhat = 0.5 * (flux_l[c] + flux_r[c]) - 0.5 * diss * (q_r[c] - q_l[c]);
          const double *flux_c = &flux_d[dir * 8 * ns + c * ns];
          double stored = cdim > 1 ? surf_basis.eval_expand(eta, flux_c) : flux_c[0];
          max_err = fmax(max_err, fabs(stored - fhat));
          max_flux = fmax(max_flux, fabs(fhat));
        }
      }
    }
  }
  TEST_CHECK(num_faces > 0);
  TEST_CHECK(max_err < 1.0e-13 * max_flux);
  TEST_MSG(
    "%dx p%d, %s, %s, tau = %g: largest error %.3e of fluxes up to %.3e", cdim, poly_order,
    use_flux_bc ? "flux BCs" : "ghost cells", is_lax ? "Lax" : "Roe", tau, max_err, max_flux
  );
  TEST_CHECK(max_rate_err < 1.0e-15);
  TEST_MSG("%dx p%d: largest relative error of the face rates %.3e", cdim, poly_order, max_rate_err);

  // CFL rate of each cell: the larger of the rates of its two faces in each direction, summed.
  double max_cfl_err = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local, iter.idx);
    const double *rate_lo = gkyl_array_cfetch(rate_surf, loc);
    double cfl_ref = 0.0;
    for (int dir = 0; dir < cdim; ++dir) {
      int idx_r[GKYL_MAX_DIM];
      gkyl_copy_int_arr(cdim, iter.idx, idx_r);
      idx_r[dir] += 1;
      const double *rate_up = gkyl_array_cfetch(rate_surf, gkyl_range_idx(&local, idx_r));
      cfl_ref += fmax(rate_lo[dir], rate_up[dir]);
    }
    const double *cfl_d = gkyl_array_cfetch(cflrate, loc);
    max_cfl_err = fmax(max_cfl_err, fabs(cfl_d[0] - cfl_ref));
  }
  TEST_CHECK(max_cfl_err == 0.0);

  maxwell_flux_release(&mf);
  // the equation object released the references it held
  TEST_CHECK(held_run->ref_count.count == 1);
  TEST_CHECK(jacob_run->ref_count.count == 1);

  gkyl_dg_node_geom_release(node_geom);
#ifdef GKYL_HAVE_CUDA
  if (use_gpu) {
    gkyl_array_release(em_run);
    gkyl_array_release(held_run);
    gkyl_array_release(jacob_run);
    gkyl_array_release(flux_run);
    gkyl_array_release(rate_surf_run);
    gkyl_array_release(cflrate_run);
  }
#endif
  gkyl_array_release(em);
  gkyl_array_release(held);
  gkyl_array_release(jacob);
  gkyl_array_release(flux);
  gkyl_array_release(rate_surf);
  gkyl_array_release(cflrate);
}

// Relaxation of the held field (gkyl_dg_maxwell_relax_held). Every edge relaxes
// except the upper edge of the last direction, which is open. With the fraction 0.3 the held field
// of each ghost cell beyond a boundary cell of a relaxing edge moves by that fraction to the mirror
// image of the boundary cell, and the held field of every other cell is unchanged; after the
// fraction 1 the tangential components of the flux on the faces of a relaxing edge are the fluxes
// of the trace of the boundary cell (a zero-gradient boundary for the tangential fields).
static void
test_dg_maxwell_relax(int cdim, int poly_order, bool use_gpu)
{
  double lower[] = {-2.0, -1.0, 0.5}, upper[] = {2.0, 2.0, 1.75};
  int cells[] = {4, 3, 2}, ghost[] = {1, 1, 1};
  double light_speed = 1.7, e_fact = 0.6, b_fact = 1.3, frac = 0.3;

  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_basis basis, surf_basis;
  gkyl_cart_modal_serendip(&basis, cdim, poly_order);
  if (cdim > 1) {
    gkyl_cart_modal_serendip(&surf_basis, cdim - 1, poly_order);
  }
  int nb = basis.num_basis, ns = cdim > 1 ? surf_basis.num_basis : 1, np = poly_order + 1;

  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  struct gkyl_array *em = gkyl_array_new(GKYL_DOUBLE, 8 * nb, local_ext.volume);
  struct gkyl_array *held = gkyl_array_new(GKYL_DOUBLE, 8 * nb, local_ext.volume);
  struct gkyl_array *held_old = gkyl_array_new(GKYL_DOUBLE, 8 * nb, local_ext.volume);
  struct gkyl_array *jacob = gkyl_array_new(GKYL_DOUBLE, cdim * np, local_ext.volume);
  struct gkyl_array *flux =
    gkyl_array_new(GKYL_DOUBLE, gkyl_dg_conf_flux_surf_num_comp(&basis, 8), local_ext.volume);
  fill_array(em, 1.0);
  fill_array(held, 2.5);
  gkyl_array_copy(held_old, held);
  gkyl_array_clear(jacob, 1.0);

  struct gkyl_dg_node_geom *node_geom = gkyl_dg_node_geom_new(&(struct gkyl_dg_node_geom_inp){
    .grid = &grid,
    .conf_basis = &basis,
    .range = &local_ext,
    .use_gpu = use_gpu,
  });
  struct gkyl_array *rate_surf = gkyl_array_new(GKYL_DOUBLE, cdim, local_ext.volume);
  struct gkyl_array *cflrate = gkyl_array_new(GKYL_DOUBLE, 1, local_ext.volume);

  struct gkyl_array *em_run = em, *held_run = held, *jacob_run = jacob, *flux_run = flux;
  struct gkyl_array *rate_surf_run = rate_surf, *cflrate_run = cflrate;
#ifdef GKYL_HAVE_CUDA
  if (use_gpu) {
    em_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, em->ncomp, em->size);
    held_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, held->ncomp, held->size);
    jacob_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, jacob->ncomp, jacob->size);
    flux_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, flux->ncomp, flux->size);
    rate_surf_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, rate_surf->ncomp, rate_surf->size);
    cflrate_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, cflrate->ncomp, cflrate->size);
    gkyl_array_copy(em_run, em);
    gkyl_array_copy(held_run, held);
    gkyl_array_copy(jacob_run, jacob);
  }
#endif

  struct gkyl_dg_maxwell_inp inp = {
    .cbasis = &basis,
    .crange = &local,
    .node_geom = node_geom,
    .jacob_pos = jacob_run,
    .rp_type = GKYL_MAXWELL_FRAME_RP_DEFAULT,
    .tau = 0.0,
    .lightSpeed = light_speed,
    .elcErrorSpeedFactor = e_fact,
    .mgnErrorSpeedFactor = b_fact,
    .held = held_run,
    .use_gpu = use_gpu,
  };
  bool relaxes[2 * GKYL_MAX_CDIM];
  for (int e = 0; e < 2 * cdim; ++e) {
    relaxes[e] = e != 2 * cdim - 1;
    inp.bc[e] = relaxes[e] ? GKYL_DG_MAXWELL_FLUX_BC_OPEN_RELAX : GKYL_DG_MAXWELL_FLUX_BC_OPEN;
  }
  struct maxwell_flux mf = maxwell_flux_new(&grid, &inp, flux_run);

  gkyl_dg_maxwell_relax_held(mf.eqn, frac, em_run);
  gkyl_array_copy(held, held_run);

  double max_relax = 0.0, max_other = 0.0;
  int num_relaxed = 0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local_ext, iter.idx);
    const double *new_d = gkyl_array_cfetch(held, loc), *old_d = gkyl_array_cfetch(held_old, loc);
    // A ghost cell beyond a boundary cell lies outside of the local range in one direction only.
    int num_out = 0, dir = 0, edge = 0;
    for (int d = 0; d < cdim; ++d) {
      if (iter.idx[d] < local.lower[d] || iter.idx[d] > local.upper[d]) {
        num_out += 1;
        dir = d;
        edge = iter.idx[d] < local.lower[d] ? d : d + cdim;
      }
    }
    if (num_out == 1 && relaxes[edge]) {
      num_relaxed += 1;
      int idx_skin[GKYL_MAX_DIM];
      gkyl_copy_int_arr(cdim, iter.idx, idx_skin);
      idx_skin[dir] += edge < cdim ? 1 : -1;
      const double *skin_d = gkyl_array_cfetch(em, gkyl_range_idx(&local_ext, idx_skin));
      for (int c = 0; c < 8; ++c) {
        double mirror[64];
        basis.flip_odd_sign(dir, &skin_d[c * nb], mirror);
        for (int k = 0; k < nb; ++k) {
          double expect = old_d[c * nb + k] + frac * (mirror[k] - old_d[c * nb + k]);
          max_relax = fmax(max_relax, fabs(new_d[c * nb + k] - expect));
        }
      }
    } else {
      for (int k = 0; k < held->ncomp; ++k) {
        max_other = fmax(max_other, fabs(new_d[k] - old_d[k]));
      }
    }
  }
  TEST_CHECK(num_relaxed > 0);
  TEST_CHECK(max_relax < 1.0e-14);
  TEST_MSG("%dx p%d: relaxed held field off by %.3e", cdim, poly_order, max_relax);
  TEST_CHECK(max_other == 0.0);
  TEST_MSG(
    "%dx p%d: held field changed by %.3e off the relaxing edges", cdim, poly_order, max_other
  );

  // Fully relaxed: zero-gradient tangential fields on the faces of the relaxing edges.
  gkyl_dg_maxwell_relax_held(mf.eqn, 1.0, em_run);
  gkyl_array_clear(flux_run, 0.0);
  gkyl_array_clear(cflrate_run, 0.0);
  gkyl_dg_conf_flux_surf_advance(mf.up, &local, em_run, rate_surf_run, cflrate_run, flux_run);
  gkyl_array_copy(flux, flux_run);

  double eta_pts[2][2] = {{0.3, -0.45}, {-0.7, 0.55}};
  double max_err = 0.0, max_flux = 0.0;
  for (int e = 0; e < 2 * cdim; ++e) {
    if (!relaxes[e]) {
      continue;
    }
    int dir = e % cdim, a = (dir + 1) % 3, b = (dir + 2) % 3;
    bool is_lower = e < cdim;
    struct gkyl_range skin_range;
    if (is_lower) {
      gkyl_range_shorten_from_above(&skin_range, &local, dir, 1);
    } else {
      gkyl_range_shorten_from_below(&skin_range, &local, dir, 1);
    }
    gkyl_range_iter_init(&iter, &skin_range);
    while (gkyl_range_iter_next(&iter)) {
      const double *skin_d = gkyl_array_cfetch(em, gkyl_range_idx(&local_ext, iter.idx));
      // The face is stored on the cell to its right: the boundary cell on a lower edge, the ghost
      // cell on an upper edge.
      int idx_face[GKYL_MAX_DIM];
      gkyl_copy_int_arr(cdim, iter.idx, idx_face);
      idx_face[dir] += is_lower ? 0 : 1;
      const double *flux_d = gkyl_array_cfetch(flux, gkyl_range_idx(&local_ext, idx_face));
      for (int pt = 0; pt < 2; ++pt) {
        double xi[3], eta[2];
        int t = 0;
        for (int d = 0; d < cdim; ++d) {
          if (d == dir) {
            xi[d] = is_lower ? -1.0 : 1.0;
          } else {
            xi[d] = eta[t] = eta_pts[pt][t];
            t += 1;
          }
        }
        double q_skin[8], flux_skin[8];
        for (int c = 0; c < 8; ++c) {
          q_skin[c] = basis.eval_expand(xi, &skin_d[c * nb]);
        }
        maxwell_flux_ref(dir, light_speed, e_fact, b_fact, q_skin, flux_skin);
        int tang[4] = {a, b, 3 + a, 3 + b};
        for (int i = 0; i < 4; ++i) {
          const double *flux_c = &flux_d[dir * 8 * ns + tang[i] * ns];
          double stored = cdim > 1 ? surf_basis.eval_expand(eta, flux_c) : flux_c[0];
          max_err = fmax(max_err, fabs(stored - flux_skin[tang[i]]));
          max_flux = fmax(max_flux, fabs(flux_skin[tang[i]]));
        }
      }
    }
  }
  TEST_CHECK(max_err < 1.0e-13 * max_flux);
  TEST_MSG(
    "%dx p%d: tangential fluxes of the fully relaxed edges off by %.3e of fluxes up to %.3e", cdim,
    poly_order, max_err, max_flux
  );

  maxwell_flux_release(&mf);
  TEST_CHECK(held_run->ref_count.count == 1);

  gkyl_dg_node_geom_release(node_geom);
#ifdef GKYL_HAVE_CUDA
  if (use_gpu) {
    gkyl_array_release(em_run);
    gkyl_array_release(held_run);
    gkyl_array_release(jacob_run);
    gkyl_array_release(flux_run);
    gkyl_array_release(rate_surf_run);
    gkyl_array_release(cflrate_run);
  }
#endif
  gkyl_array_release(rate_surf);
  gkyl_array_release(cflrate);
  gkyl_array_release(em);
  gkyl_array_release(held);
  gkyl_array_release(held_old);
  gkyl_array_release(jacob);
  gkyl_array_release(flux);
}

static void
test_dg_maxwell_flux_all(int cdim, bool use_gpu)
{
  const enum gkyl_maxwell_frame_rp roe = GKYL_MAXWELL_FRAME_RP_ROE;
  for (int poly_order = 1; poly_order <= 2; ++poly_order) {
    test_dg_maxwell_flux(cdim, poly_order, false, GKYL_MAXWELL_FRAME_RP_DEFAULT, 0.0, use_gpu);
    test_dg_maxwell_flux(cdim, poly_order, false, roe, 0.6, use_gpu);
    test_dg_maxwell_flux(cdim, poly_order, false, roe, 1.0, use_gpu);
    test_dg_maxwell_flux(cdim, poly_order, false, GKYL_MAXWELL_FRAME_RP_LAX, 0.0, use_gpu);
    test_dg_maxwell_flux(cdim, poly_order, true, roe, 0.0, use_gpu);
    test_dg_maxwell_flux(cdim, poly_order, true, roe, 0.6, use_gpu);
    test_dg_maxwell_flux(cdim, poly_order, true, GKYL_MAXWELL_FRAME_RP_LAX, 0.0, use_gpu);
    test_dg_maxwell_relax(cdim, poly_order, use_gpu);
  }
}

static void
test_dg_maxwell_flux_1x(void)
{
  test_dg_maxwell_flux_all(1, false);
}

static void
test_dg_maxwell_flux_2x(void)
{
  test_dg_maxwell_flux_all(2, false);
}

static void
test_dg_maxwell_flux_3x(void)
{
  test_dg_maxwell_flux_all(3, false);
}

// GR fields: the geometry of a metric at the nodes (the node geometry and, at the theta poles, the node
// arrays), with c = 1.
#define GR_MAX_NODES MAXWELL_POLE_MAX_SURF_NODES
#define GR_MAX_COEFF (8 * MAXWELL_FLUX_MAX_CONF_BASIS)

// Kernel tables by direction and basis (0: Serendipity, 1: Tensor).
static const gkyl_dg_maxwell_flux_surf_kern_list *gr_face_tbl[3][2] = {
  {ser_maxwell_flux_surf_x_kernels, tensor_maxwell_flux_surf_x_kernels},
  {ser_maxwell_flux_surf_y_kernels, tensor_maxwell_flux_surf_y_kernels},
  {ser_maxwell_flux_surf_z_kernels, tensor_maxwell_flux_surf_z_kernels}
};
static const gkyl_dg_maxwell_pole_alpha_quad_kern_list *gr_alpha_tbl[3][2] = {
  {ser_maxwell_pole_alpha_quad_x_kernels, tensor_maxwell_pole_alpha_quad_x_kernels},
  {ser_maxwell_pole_alpha_quad_y_kernels, tensor_maxwell_pole_alpha_quad_y_kernels},
  {ser_maxwell_pole_alpha_quad_z_kernels, tensor_maxwell_pole_alpha_quad_z_kernels}
};
static const gkyl_dg_maxwell_pole_flux_kern_list *gr_pole_tbl[3][2] = {
  {ser_maxwell_pole_flux_x_kernels, tensor_maxwell_pole_flux_x_kernels},
  {ser_maxwell_pole_flux_y_kernels, tensor_maxwell_pole_flux_y_kernels},
  {ser_maxwell_pole_flux_z_kernels, tensor_maxwell_pole_flux_z_kernels}
};

static double
rand_range(double lo, double hi)
{
  return lo + (hi - lo) * rand() / (double)RAND_MAX;
}

static void
make_basis(struct gkyl_basis *basis, int bidx, int cdim, int poly_order)
{
  if (bidx == 0) {
    gkyl_cart_modal_serendip(basis, cdim, poly_order);
  } else {
    gkyl_cart_modal_tensor(basis, cdim, poly_order);
  }
}

// Geometry at the nodes of a face or a cell, in the layout of the node arrays: lapse, shift
// [x, y, z], metric and inverse metric [xx, xy, xz, yy, yz, zz], and sqrt(det(gamma)).
struct gr_node_geom {
  double lapse[GR_MAX_NODES];
  double shift[3 * GR_MAX_NODES];
  double h_ij[6 * GR_MAX_NODES];
  double h_ij_inv[6 * GR_MAX_NODES];
  double det_h[GR_MAX_NODES];
};

// Set the metric at node n from a symmetric matrix, with its inverse and sqrt(det).
static void
gr_set_metric(struct gr_node_geom *geo, int num_nodes, int n, const double g[3][3])
{
  const int comp[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
  double c00 = g[1][1] * g[2][2] - g[1][2] * g[2][1];
  double c01 = g[1][2] * g[2][0] - g[1][0] * g[2][2];
  double c02 = g[1][0] * g[2][1] - g[1][1] * g[2][0];
  double det = g[0][0] * c00 + g[0][1] * c01 + g[0][2] * c02;
  double inv[3][3];
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      // Cofactor of g[j][i] over the determinant.
      int i1 = (j + 1) % 3, i2 = (j + 2) % 3, j1 = (i + 1) % 3, j2 = (i + 2) % 3;
      inv[i][j] = (g[i1][j1] * g[i2][j2] - g[i1][j2] * g[i2][j1]) / det;
    }
  }
  for (int c = 0; c < 6; ++c) {
    geo->h_ij[c * num_nodes + n] = g[comp[c][0]][comp[c][1]];
    geo->h_ij_inv[c * num_nodes + n] = inv[comp[c][0]][comp[c][1]];
  }
  geo->det_h[n] = sqrt(det);
}

// Random metric at every node: diagonal in [0.5, 2] and off-diagonal in [-0.2, 0.2] (positive
// definite by diagonal dominance), lapse in [0.5, 1.5], shift components in [-0.3, 0.3].
static void
gr_random_geom(struct gr_node_geom *geo, int num_nodes)
{
  for (int n = 0; n < num_nodes; ++n) {
    double g[3][3];
    for (int i = 0; i < 3; ++i) {
      g[i][i] = rand_range(0.5, 2.0);
      for (int j = i + 1; j < 3; ++j) {
        g[i][j] = g[j][i] = rand_range(-0.2, 0.2);
      }
    }
    gr_set_metric(geo, num_nodes, n, g);
    geo->lapse[n] = rand_range(0.5, 1.5);
    for (int i = 0; i < 3; ++i) {
      geo->shift[i * num_nodes + n] = rand_range(-0.3, 0.3);
    }
  }
}

// Copy the geometry of num_nodes nodes into the node arrays geo[0..4] (lapse, shift, metric,
// inverse metric, sqrt(det)) at loc.
static void
gr_store_geom(struct gkyl_array *const *geo, long loc, int num_nodes, const struct gr_node_geom *g)
{
  const int ncomp[5] = {1, 3, 6, 6, 1};
  const double *vals[5] = {g->lapse, g->shift, g->h_ij, g->h_ij_inv, g->det_h};
  for (int k = 0; k < 5; ++k) {
    double *d = gkyl_array_fetch(geo[k], loc);
    for (int i = 0; i < ncomp[k] * num_nodes; ++i) {
      d[i] = vals[k][i];
    }
  }
}

// Frames of a face normal to direction dir at its nodes: those of the metric of each node and the
// triple of the directions dir, dir + 1 and dir + 2 (cyclic).
static void
gr_face_frames(
  int dir, int num_nodes, const struct gr_node_geom *geo, struct gkyl_gr_face_frame *frames
)
{
  const int comp[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
  double norm[3] = {0.0}, tau1[3] = {0.0}, tau2[3] = {0.0};
  norm[dir] = tau1[(dir + 1) % 3] = tau2[(dir + 2) % 3] = 1.0;
  for (int n = 0; n < num_nodes; ++n) {
    struct gkyl_gr_metric_point mp = {.lapse = geo->lapse[n]};
    for (int i = 0; i < 3; ++i) {
      mp.shift[i] = geo->shift[i * num_nodes + n];
    }
    for (int c = 0; c < 6; ++c) {
      int i = comp[c][0], j = comp[c][1];
      mp.metric[i][j] = mp.metric[j][i] = geo->h_ij[c * num_nodes + n];
    }
    gkyl_gr_metric_point_face_frame(&mp, norm, tau1, tau2, &frames[n]);
  }
}

// The Lax flux in the frame of each face (the face kernels of the updater with the frames of a
// metric) is the Lax flux of the coordinate fluxes and speeds at the nodes (the coordinate kernels
// of the theta poles off a pole: dg_gr_maxwell_alpha_quad with theta_pole = 0, and
// gr_maxwell_pole_flux, which then takes the fields themselves in place of the fields without the
// square root of the determinant), with the same CFL rate, for random states, metrics and
// position-map Jacobians.
static void
test_dg_maxwell_gr_lax_equals_coord(void)
{
  srand(11);
  gkyl_maxwell_inp meq = {
    .rp_type = GKYL_MAXWELL_FRAME_RP_LAX,
    .tau = 1.0,
    .c = 1.0,
    .chi = 1.3,
    .gamma = 0.7,
    .numerical_flux = gkyl_maxwell_frame_numerical_flux_func(GKYL_MAXWELL_FRAME_RP_LAX),
  };
  gkyl_dg_gr_maxwell_inp meq_coord = {
    .chi = meq.chi,
    .gamma = meq.gamma,
    .K_phi = 0.0,
    .K_psi = 0.0,
  };
  for (int bidx = 0; bidx < 2; ++bidx) {
    for (int cdim = 1; cdim <= 3; ++cdim) {
      for (int poly_order = 1; poly_order <= 2; ++poly_order) {
        struct gkyl_basis basis;
        make_basis(&basis, bidx, cdim, poly_order);
        int num_nodes = (int)pow(poly_order + 1, cdim - 1);
        int num_out = gkyl_dg_conf_flux_surf_num_comp(&basis, 8) / cdim;
        double dxv[3] = {0.3, 0.2, 0.5};
        for (int dir = 0; dir < cdim; ++dir) {
          for (int trial = 0; trial < 4; ++trial) {
            double field_l[GR_MAX_COEFF], field_r[GR_MAX_COEFF];
            for (int k = 0; k < 8 * basis.num_basis; ++k) {
              field_l[k] = rand_range(-1.0, 1.0);
              field_r[k] = rand_range(-1.0, 1.0);
            }
            double jacob_pos_l[9], jacob_pos_r[9];
            for (int k = 0; k < 9; ++k) {
              jacob_pos_l[k] = jacob_pos_r[k] = 1.0;
            }
            double jl = rand_range(0.5, 2.0), jr = rand_range(0.5, 2.0);
            for (int k = 0; k < poly_order + 1; ++k) {
              jacob_pos_l[(poly_order + 1) * dir + k] = jl;
              jacob_pos_r[(poly_order + 1) * dir + k] = jr;
            }
            struct gr_node_geom geo;
            gr_random_geom(&geo, num_nodes);
            struct gkyl_gr_face_frame frames[GR_MAX_NODES];
            gr_face_frames(dir, num_nodes, &geo, frames);

            double flux_l[8 * GR_MAX_NODES] = {0.0}, flux_r[8 * GR_MAX_NODES] = {0.0};
            double alpha_quad[GR_MAX_NODES] = {0.0};
            gr_alpha_tbl[dir][bidx][cdim - 1].kernels[poly_order](
              &meq_coord, 0, jacob_pos_l, jacob_pos_r, geo.lapse, geo.shift, geo.h_ij, geo.h_ij_inv,
              geo.det_h, field_l, field_r, field_l, field_r, flux_l, flux_r, alpha_quad
            );
            double out_coord[8 * GR_MAX_NODES] = {0.0}, out_frame[8 * GR_MAX_NODES] = {0.0};
            double cfl_coord = gr_pole_tbl[dir][bidx][cdim - 1].kernels[poly_order](
              dxv, jacob_pos_l, jacob_pos_r, flux_l, flux_r, alpha_quad, field_l, field_r, out_coord
            );
            struct gkyl_maxwell_frame_face faces[GR_MAX_NODES];
            for (int n = 0; n < num_nodes; ++n) {
              gkyl_maxwell_frame_face_init(
                meq.chi, meq.gamma, 1.0, frames[n].norm, frames[n].tau1, frames[n].tau2,
                frames[n].lenr, frames[n].shift, &faces[n]
              );
            }
            double cfl_frame = gr_face_tbl[dir][bidx][cdim - 1].kernels[poly_order](
              &meq, dxv, jacob_pos_l, jacob_pos_r, faces, 1, field_l, field_r, out_frame
            );
            TEST_CHECK(fabs(cfl_frame - cfl_coord) < 1.0e-13 * cfl_coord);
            TEST_MSG(
              "cfl %d %dx p%d dir %d: %.16e %.16e", bidx, cdim, poly_order, dir, cfl_frame,
              cfl_coord
            );
            for (int i = 0; i < num_out; ++i) {
              double tol = 1.0e-13 * fmax(1.0, fabs(out_coord[i]));
              TEST_CHECK(fabs(out_frame[i] - out_coord[i]) < tol);
              TEST_MSG(
                "flux %d %dx p%d dir %d i %d: %.16e %.16e", bidx, cdim, poly_order, dir, i,
                out_frame[i], out_coord[i]
              );
            }
          }
        }
      }
    }
  }
}

// Face flux of gkyl_maxwell_frame_face_flux through a face of the frame given, prepared with the
// correction speeds e_fact and b_fact.
static double
frame_face_flux(
  enum gkyl_maxwell_frame_rp rp_type, double tau, double c, double e_fact, double b_fact,
  const struct gkyl_gr_face_frame *frame, const double *ql, const double *qr, double *flux
)
{
  struct gkyl_maxwell_frame_face face;
  gkyl_maxwell_frame_face_init(
    e_fact, b_fact, 1.0, frame->norm, frame->tau1, frame->tau2, frame->lenr, frame->shift, &face
  );
  return gkyl_maxwell_frame_face_flux(
    gkyl_maxwell_frame_numerical_flux_func(rp_type), tau, c, &face, ql, qr, flux
  );
}

// Upwind flux at a node of a face in a conformally flat metric gamma_ij = s^2 delta_ij with lapse
// alpha and a shift b along the normal (s, alpha, b differ from node to node). The coordinate
// equations then split: D^n with phi and B^n with psi travel at -+chi/s and -+gamma/s, and the
// tangential pairs at -b +- alpha/s, with characteristics D^t1 +- B^t2 and D^t2 -+ B^t1 (t1, t2 the
// tangential directions following the normal cyclically), as in flat space. |A| of each pair gives
// the upwind dissipation, and the upwind flux is the Lax flux plus (smax - |A|)/2 times the jump,
// smax the largest speed. With equal states the two fluxes agree.
static void
test_dg_maxwell_gr_roe_conformal(void)
{
  srand(23);
  double chi = 1.3, gam = 0.7;
  int poly_order = 2;
  for (int cdim = 1; cdim <= 3; ++cdim) {
    int num_nodes = (int)pow(poly_order + 1, cdim - 1);
    for (int dir = 0; dir < cdim; ++dir) {
      int t1 = (dir + 1) % 3, t2 = (dir + 2) % 3;
      struct gr_node_geom geo;
      double s[GR_MAX_NODES], b[GR_MAX_NODES];
      for (int n = 0; n < num_nodes; ++n) {
        s[n] = rand_range(0.6, 1.8);
        b[n] = rand_range(-0.8, 0.8);
        double g[3][3] = {{0.0}};
        for (int i = 0; i < 3; ++i) {
          g[i][i] = s[n] * s[n];
        }
        gr_set_metric(&geo, num_nodes, n, g);
        geo.lapse[n] = rand_range(0.5, 1.5);
        for (int i = 0; i < 3; ++i) {
          geo.shift[i * num_nodes + n] = i == dir ? b[n] : 0.0;
        }
      }
      struct gkyl_gr_face_frame frames[GR_MAX_NODES];
      gr_face_frames(dir, num_nodes, &geo, frames);

      for (int n = 0; n < num_nodes; ++n) {
        double ql[8], qr[8], dq[8];
        for (int c = 0; c < 8; ++c) {
          ql[c] = rand_range(-1.0, 1.0);
          qr[c] = rand_range(-1.0, 1.0);
          dq[c] = qr[c] - ql[c];
        }
        double flux_lax[8], flux_up[8];
        double smax_lax = frame_face_flux(
          GKYL_MAXWELL_FRAME_RP_LAX, 1.0, 1.0, chi, gam, &frames[n], ql, qr, flux_lax
        );
        double smax_up = frame_face_flux(
          GKYL_MAXWELL_FRAME_RP_ROE, 1.0, 1.0, chi, gam, &frames[n], ql, qr, flux_up
        );
        double a = geo.lapse[n] / s[n];
        double c_phi = chi / s[n], c_psi = gam / s[n];
        double smax = fmax(fmax(c_phi, c_psi), a + fabs(b[n]));
        TEST_CHECK(smax_up == smax_lax);
        TEST_CHECK(fabs(smax_lax - smax) < 1.0e-14 * smax);
        TEST_MSG("speed %dx dir %d node %d: %.16e %.16e", cdim, dir, n, smax_lax, smax);

        double diss[8];
        diss[dir] = c_phi * dq[dir];
        diss[6] = c_phi * dq[6];
        diss[3 + dir] = c_psi * dq[3 + dir];
        diss[7] = c_psi * dq[7];
        double mu_p = fabs(a - b[n]), mu_m = fabs(-a - b[n]);
        double wp = mu_p * (dq[t1] + dq[3 + t2]), wm = mu_m * (dq[t1] - dq[3 + t2]);
        double vp = mu_p * (dq[t2] - dq[3 + t1]), vm = mu_m * (dq[t2] + dq[3 + t1]);
        diss[t1] = 0.5 * (wp + wm);
        diss[3 + t2] = 0.5 * (wp - wm);
        diss[t2] = 0.5 * (vp + vm);
        diss[3 + t1] = 0.5 * (vm - vp);
        for (int c = 0; c < 8; ++c) {
          double ref = flux_lax[c] + 0.5 * (smax * dq[c] - diss[c]);
          TEST_CHECK(fabs(flux_up[c] - ref) < 1.0e-13 * fmax(1.0, fabs(ref)));
          TEST_MSG(
            "upwind %dx dir %d node %d comp %d: %.16e %.16e", cdim, dir, n, c, flux_up[c], ref
          );
        }

        // Equal states.
        frame_face_flux(GKYL_MAXWELL_FRAME_RP_LAX, 1.0, 1.0, chi, gam, &frames[n], ql, ql, flux_lax);
        frame_face_flux(GKYL_MAXWELL_FRAME_RP_ROE, 1.0, 1.0, chi, gam, &frames[n], ql, ql, flux_up);
        for (int c = 0; c < 8; ++c) {
          TEST_CHECK(fabs(flux_up[c] - flux_lax[c]) < 1.0e-14 * fmax(1.0, fabs(flux_lax[c])));
        }
      }
    }
  }
}

// Lapse between 1.1 and 2.3 whose irregular pattern puts the larger lapse of a cell on its lower
// face in some cells and on its upper face in others, in the last cells of each direction too.
static double
gr_cfl_lapse(const double *x)
{
  return 1.7 + 0.6 * sin(17.3 * x[0] + 5.1 * x[1] + 0.4) * cos(11.0 * x[1] - 3.0 * x[0]);
}

// Flat metric with this lapse and no shift (the members of a struct gkyl_gr_metric_point).
static void
gr_cfl_metric(double t, const double *x, double *fout, void *ctx)
{
  struct gkyl_gr_metric_point mp = {
    .lapse = gr_cfl_lapse(x),
    .metric = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}},
  };
  memcpy(fout, &mp, sizeof(mp));
}

// Largest lapse at the two Gauss-Legendre nodes of the lower face of a cell in direction dir (2D).
static double
gr_cfl_face_lapse(const struct gkyl_rect_grid *grid, const int *idx, int dir)
{
  double xc[2], lapse = 0.0;
  gkyl_rect_grid_cell_center(grid, idx, xc);
  for (int n = 0; n < 2; ++n) {
    double x[2];
    x[dir] = xc[dir] - 0.5 * grid->dx[dir];
    x[1 - dir] = xc[1 - dir] + (2 * n - 1) * 0.5 * grid->dx[1 - dir] / sqrt(3.0);
    lapse = fmax(lapse, gr_cfl_lapse(x));
  }
  return lapse;
}

// The CFL rate of a cell is the sum over the directions of the larger of the rates of its two
// faces. With a flat metric, zero shift and a lapse above chi and gamma, the rate of a face is
// (2p+1) max(lapse) / dx.
static void
test_dg_maxwell_gr_cfl_face_max(void)
{
  int cdim = 2, poly_order = 1, num_nodes = poly_order + 1;
  int cells[] = {3, 4}, nghost[] = {1, 1};
  double lower[] = {0.0, 0.0}, upper[] = {1.0, 2.0};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, nghost, &local_ext, &local);
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, cdim, poly_order);

  struct gkyl_dg_node_geom *node_geom = gkyl_dg_node_geom_new(&(struct gkyl_dg_node_geom_inp){
    .grid = &grid,
    .conf_basis = &basis,
    .range = &local_ext,
    .metric_func = gr_cfl_metric,
  });

  struct gkyl_array *em = gkyl_array_new(GKYL_DOUBLE, 8 * basis.num_basis, local_ext.volume);
  struct gkyl_array *jacob = gkyl_array_new(GKYL_DOUBLE, cdim * num_nodes, local_ext.volume);
  struct gkyl_array *rate_surf = gkyl_array_new(GKYL_DOUBLE, cdim, local_ext.volume);
  struct gkyl_array *cflrate = gkyl_array_new(GKYL_DOUBLE, 1, local_ext.volume);
  struct gkyl_array *flux =
    gkyl_array_new(GKYL_DOUBLE, gkyl_dg_conf_flux_surf_num_comp(&basis, 8), local_ext.volume);
  gkyl_array_clear(em, 0.0);
  gkyl_array_clear(jacob, 1.0);
  gkyl_array_clear(rate_surf, 0.0);

  const enum gkyl_maxwell_frame_rp rp_types[2] = {
    GKYL_MAXWELL_FRAME_RP_LAX, GKYL_MAXWELL_FRAME_RP_ROE
  };
  for (int r = 0; r < 2; ++r) {
    struct gkyl_dg_maxwell_inp inp = {
      .cbasis = &basis,
      .crange = &local,
      .node_geom = node_geom,
      .jacob_pos = jacob,
      .rp_type = rp_types[r],
      .tau = 1.0,
      .lightSpeed = 1.0,
      .elcErrorSpeedFactor = 0.5,
      .mgnErrorSpeedFactor = 0.5,
      .use_gpu = false,
    };
    struct maxwell_flux mf = maxwell_flux_new(&grid, &inp, flux);
    gkyl_array_clear(cflrate, 0.0);
    gkyl_dg_conf_flux_surf_advance(mf.up, &local, em, rate_surf, cflrate, flux);

    // Last cells of a direction whose larger rate is on the lower or on the upper face.
    int last_lower = 0, last_upper = 0;
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &local);
    while (gkyl_range_iter_next(&iter)) {
      double expected = 0.0;
      for (int dir = 0; dir < cdim; ++dir) {
        int face_up[2] = {iter.idx[0], iter.idx[1]};
        face_up[dir] += 1;
        double lapse_lo = gr_cfl_face_lapse(&grid, iter.idx, dir);
        double lapse_up = gr_cfl_face_lapse(&grid, face_up, dir);
        expected += (2 * poly_order + 1) * fmax(lapse_lo, lapse_up) / grid.dx[dir];
        if (iter.idx[dir] == local.upper[dir]) {
          last_lower += lapse_lo > lapse_up;
          last_upper += lapse_up > lapse_lo;
        }
      }
      const double *rate = gkyl_array_cfetch(cflrate, gkyl_range_idx(&local, iter.idx));
      TEST_CHECK(fabs(rate[0] - expected) < 1.0e-14 * expected);
      TEST_MSG("rp %d cell (%d, %d): %.16e %.16e", r, iter.idx[0], iter.idx[1], rate[0], expected);
    }
    TEST_CHECK(last_lower > 0 && last_upper > 0);
    maxwell_flux_release(&mf);
  }

  gkyl_array_release(flux);
  gkyl_array_release(cflrate);
  gkyl_array_release(rate_surf);
  gkyl_array_release(jacob);
  gkyl_array_release(em);
  gkyl_dg_node_geom_release(node_geom);
}

// A theta-pole face (both edges of the theta direction, the second one) takes the Lax flux of the
// coordinate fluxes of the boundary cell and of its reflection (the theta components of D and B
// odd, the others even), computed from the fields of the boundary cell without the square root of
// the determinant of the metric of its nodes, with the geometry of that face (stored on the cell
// that owns it: the boundary cell on the lower edge, the ghost cell beyond it on the upper edge)
// and the position-map Jacobian of the boundary cell on both sides. Every cell has its own
// geometry and Jacobian, and the ghost cells of the fields hold large values that must not enter.
// The node geometry of the other faces, not read here, is that of flat space.
static void
test_dg_maxwell_gr_theta_pole(int bidx, int poly_order, bool use_gpu)
{
  srand(31);
  int cdim = 2, pole_dir = 1, np = poly_order + 1;
  int cells[] = {3, 4}, nghost[] = {1, 1};
  double lower[] = {1.0, 0.0}, upper[] = {2.0, 3.0};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, nghost, &local_ext, &local);
  struct gkyl_basis basis;
  make_basis(&basis, bidx, cdim, poly_order);
  int nb = basis.num_basis, num_nodes = np, num_vol_nodes = np * np;
  int num_comp = gkyl_dg_conf_flux_surf_num_comp(&basis, 8), num_comp_dir = num_comp / cdim;

  // Random geometry at the surface nodes of each direction (geo[dir]) and at the volume nodes
  // (geo[cdim]) of every cell.
  const int ncomp[5] = {1, 3, 6, 6, 1};
  struct gkyl_array *geo[3][5];
  struct gkyl_surf_and_vol_node_arrays nodes[5] = {{0}}, nodes_run[5];
  for (int k = 0; k < 5; ++k) {
    for (int g = 0; g < cdim + 1; ++g) {
      int nn = g < cdim ? num_nodes : num_vol_nodes;
      geo[g][k] = gkyl_array_new(GKYL_DOUBLE, ncomp[k] * nn, local_ext.volume);
    }
    nodes[k].nodal_arr_surf_x = nodes[k].nodal_arr_surf_x_host = geo[0][k];
    nodes[k].nodal_arr_surf_y = nodes[k].nodal_arr_surf_y_host = geo[1][k];
    nodes[k].nodal_arr_vol = nodes[k].nodal_arr_vol_host = geo[cdim][k];
  }
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local_ext, iter.idx);
    for (int g = 0; g < cdim + 1; ++g) {
      int nn = g < cdim ? num_nodes : num_vol_nodes;
      struct gr_node_geom gg;
      gr_random_geom(&gg, nn);
      struct gkyl_array *arrs[5] = {geo[g][0], geo[g][1], geo[g][2], geo[g][3], geo[g][4]};
      gr_store_geom(arrs, loc, nn, &gg);
    }
  }
  struct gkyl_dg_node_geom *node_geom = gkyl_dg_node_geom_new(&(struct gkyl_dg_node_geom_inp){
    .grid = &grid,
    .conf_basis = &basis,
    .range = &local_ext,
    .use_gpu = use_gpu,
  });

  struct gkyl_array *em = gkyl_array_new(GKYL_DOUBLE, 8 * nb, local_ext.volume);
  struct gkyl_array *jacob = gkyl_array_new(GKYL_DOUBLE, cdim * np, local_ext.volume);
  struct gkyl_array *flux = gkyl_array_new(GKYL_DOUBLE, num_comp, local_ext.volume);
  struct gkyl_array *rate_surf = gkyl_array_new(GKYL_DOUBLE, cdim, local_ext.volume);
  struct gkyl_array *cflrate = gkyl_array_new(GKYL_DOUBLE, 1, local_ext.volume);
  fill_array(em, 0.4);
  gkyl_range_iter_init(&iter, &local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local_ext, iter.idx);
    double *em_d = gkyl_array_fetch(em, loc);
    if (!gkyl_range_contains_idx(&local, iter.idx)) {
      for (int k = 0; k < em->ncomp; ++k) {
        em_d[k] = 1.0e3;
      }
    }
    double *jacob_d = gkyl_array_fetch(jacob, loc);
    for (int d = 0; d < cdim; ++d) {
      double j = rand_range(0.5, 2.0);
      for (int k = 0; k < np; ++k) {
        jacob_d[d * np + k] = j;
      }
    }
  }

  struct gkyl_array *em_run = em, *jacob_run = jacob, *flux_run = flux;
  struct gkyl_array *rate_surf_run = rate_surf, *cflrate_run = cflrate;
  struct gkyl_array *geo_run[3][5];
  for (int k = 0; k < 5; ++k) {
    nodes_run[k] = nodes[k];
    for (int g = 0; g < cdim + 1; ++g) {
      geo_run[g][k] = geo[g][k];
    }
  }
#ifdef GKYL_HAVE_CUDA
  if (use_gpu) {
    em_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, em->ncomp, em->size);
    jacob_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, jacob->ncomp, jacob->size);
    flux_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, flux->ncomp, flux->size);
    rate_surf_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, rate_surf->ncomp, rate_surf->size);
    cflrate_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, cflrate->ncomp, cflrate->size);
    gkyl_array_copy(em_run, em);
    gkyl_array_copy(jacob_run, jacob);
    for (int k = 0; k < 5; ++k) {
      for (int g = 0; g < cdim + 1; ++g) {
        geo_run[g][k] = gkyl_array_cu_dev_new(GKYL_DOUBLE, geo[g][k]->ncomp, geo[g][k]->size);
        gkyl_array_copy(geo_run[g][k], geo[g][k]);
      }
      nodes_run[k].nodal_arr_surf_x = geo_run[0][k];
      nodes_run[k].nodal_arr_surf_y = geo_run[1][k];
      nodes_run[k].nodal_arr_vol = geo_run[cdim][k];
    }
  }
#endif

  struct gkyl_dg_maxwell_inp inp = {
    .cbasis = &basis,
    .crange = &local,
    .node_geom = node_geom,
    .jacob_pos = jacob_run,
    .rp_type = GKYL_MAXWELL_FRAME_RP_LAX,
    .tau = 1.0,
    .lightSpeed = 1.0,
    .elcErrorSpeedFactor = 1.3,
    .mgnErrorSpeedFactor = 0.7,
    .lapse = &nodes_run[0],
    .shift = &nodes_run[1],
    .h_ij = &nodes_run[2],
    .h_ij_inv = &nodes_run[3],
    .det_h = &nodes_run[4],
    .use_gpu = use_gpu,
  };
  inp.bc[pole_dir] = inp.bc[pole_dir + cdim] = GKYL_DG_MAXWELL_FLUX_BC_THETA_POLE;
  struct maxwell_flux mf = maxwell_flux_new(&grid, &inp, flux_run);
  gkyl_array_clear(flux_run, 0.0);
  gkyl_array_clear(rate_surf_run, 0.0);
  gkyl_array_clear(cflrate_run, 0.0);
  gkyl_dg_conf_flux_surf_advance(mf.up, &local, em_run, rate_surf_run, cflrate_run, flux_run);
  gkyl_array_copy(flux, flux_run);
  gkyl_array_copy(rate_surf, rate_surf_run);

  // The fields without the square root of the determinant, and the reflection signs of the basis
  // functions and of the components.
  struct gkyl_array *em_no_J = gkyl_array_new(GKYL_DOUBLE, 8 * nb, local_ext.volume);
  gkyl_dg_gr_maxwell_divide_Jc(&basis, &local, &nodes[4], em, em_no_J, false);
  double ones[MAXWELL_FLUX_MAX_CONF_BASIS], sign[MAXWELL_FLUX_MAX_CONF_BASIS];
  for (int k = 0; k < nb; ++k) {
    ones[k] = 1.0;
  }
  basis.flip_odd_sign(pole_dir, ones, sign);
  const double parity[8] = {1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0};
  gkyl_dg_gr_maxwell_inp meq_coord = {.chi = 1.3, .gamma = 0.7, .K_phi = 0.0, .K_psi = 0.0};

  int num_faces = 0;
  double max_err = 0.0, max_flux = 0.0, max_rate_err = 0.0;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    for (int e = 0; e < 2; ++e) {
      int edge_idx = e == 0 ? local.lower[pole_dir] : local.upper[pole_dir];
      if (iter.idx[pole_dir] != edge_idx) {
        continue;
      }
      num_faces += 1;
      long loc_skin = gkyl_range_idx(&local_ext, iter.idx);
      int idx_face[GKYL_MAX_DIM];
      gkyl_copy_int_arr(cdim, iter.idx, idx_face);
      idx_face[pole_dir] += e;
      long loc_face = gkyl_range_idx(&local_ext, idx_face);

      const double *em_s = gkyl_array_cfetch(em, loc_skin);
      const double *em_no_J_s = gkyl_array_cfetch(em_no_J, loc_skin);
      double em_m[GR_MAX_COEFF], em_no_J_m[GR_MAX_COEFF];
      for (int c = 0; c < 8; ++c) {
        for (int k = 0; k < nb; ++k) {
          em_m[c * nb + k] = parity[c] * sign[k] * em_s[c * nb + k];
          em_no_J_m[c * nb + k] = parity[c] * sign[k] * em_no_J_s[c * nb + k];
        }
      }
      const double *em_l = e == 0 ? em_m : em_s, *em_r = e == 0 ? em_s : em_m;
      const double *nj_l = e == 0 ? em_no_J_m : em_no_J_s, *nj_r = e == 0 ? em_no_J_s : em_no_J_m;
      const double *jacob_s = gkyl_array_cfetch(jacob, loc_skin);

      double flux_l[8 * GR_MAX_NODES] = {0.0}, flux_r[8 * GR_MAX_NODES] = {0.0};
      double alpha_quad[GR_MAX_NODES] = {0.0};
      gr_alpha_tbl[pole_dir][bidx][cdim - 1].kernels[poly_order](
        &meq_coord, 1, jacob_s, jacob_s, gkyl_array_cfetch(geo[pole_dir][0], loc_face),
        gkyl_array_cfetch(geo[pole_dir][1], loc_face),
        gkyl_array_cfetch(geo[pole_dir][2], loc_face),
        gkyl_array_cfetch(geo[pole_dir][3], loc_face),
        gkyl_array_cfetch(geo[pole_dir][4], loc_face), em_l, em_r, nj_l, nj_r, flux_l, flux_r,
        alpha_quad
      );
      double ref[8 * GR_MAX_NODES];
      double rate_ref = gr_pole_tbl[pole_dir][bidx][cdim - 1].kernels[poly_order](
        grid.dx, jacob_s, jacob_s, flux_l, flux_r, alpha_quad, nj_l, nj_r, ref
      );

      const double *flux_d = gkyl_array_cfetch(flux, loc_face);
      for (int i = 0; i < num_comp_dir; ++i) {
        max_err = fmax(max_err, fabs(flux_d[pole_dir * num_comp_dir + i] - ref[i]));
        max_flux = fmax(max_flux, fabs(ref[i]));
      }
      const double *rate_d = gkyl_array_cfetch(rate_surf, loc_face);
      max_rate_err = fmax(max_rate_err, fabs(rate_d[pole_dir] - rate_ref) / rate_ref);
    }
  }
  TEST_CHECK(num_faces == 2 * cells[0]);
  TEST_CHECK(max_flux > 1.0e-2);
  TEST_CHECK(max_err < 1.0e-14 * max_flux);
  TEST_MSG("b%d p%d gpu %d: flux error %.3e of %.3e", bidx, poly_order, use_gpu, max_err, max_flux);
  TEST_CHECK(max_rate_err < 1.0e-15);
  TEST_MSG("b%d p%d gpu %d: rate error %.3e", bidx, poly_order, use_gpu, max_rate_err);

  maxwell_flux_release(&mf);
#ifdef GKYL_HAVE_CUDA
  if (use_gpu) {
    gkyl_array_release(em_run);
    gkyl_array_release(jacob_run);
    gkyl_array_release(flux_run);
    gkyl_array_release(rate_surf_run);
    gkyl_array_release(cflrate_run);
    for (int k = 0; k < 5; ++k) {
      for (int g = 0; g < cdim + 1; ++g) {
        gkyl_array_release(geo_run[g][k]);
      }
    }
  }
#endif
  gkyl_array_release(em_no_J);
  gkyl_array_release(cflrate);
  gkyl_array_release(rate_surf);
  gkyl_array_release(flux);
  gkyl_array_release(jacob);
  gkyl_array_release(em);
  gkyl_dg_node_geom_release(node_geom);
  for (int k = 0; k < 5; ++k) {
    for (int g = 0; g < cdim + 1; ++g) {
      gkyl_array_release(geo[g][k]);
    }
  }
}

static void
test_dg_maxwell_gr_theta_pole_all(void)
{
  test_dg_maxwell_gr_theta_pole(0, 1, false);
  test_dg_maxwell_gr_theta_pole(0, 2, false);
  test_dg_maxwell_gr_theta_pole(1, 2, false);
}

// On the identity map (the node geometry of a gkyl_dg_geom without mapc2p, p + 2 nodes per direction)
// the wall fluxes (GKYL_DG_MAXWELL_FLUX_BC_PEC_WALL and _SYM_WALL) of the faces of the edges are
// the interface fluxes with ghost cells that hold the mirror image of the boundary cells
// (gkyl_bc_basic, GKYL_BC_MAXWELL_PEC and GKYL_BC_MAXWELL_SYM), with the same rates, to
// round-off: the Roe flux at tau = 0, 0.4 and 1 and the Lax flux.
static void
test_dg_maxwell_wall_vs_ghost(int cdim, int poly_order, bool use_tensor, bool is_pec)
{
  double lower[] = {-2.0, -1.0, 0.5}, upper[] = {2.0, 2.0, 1.75};
  int cells[] = {4, 3, 2}, ghost[] = {1, 1, 1};
  double light_speed = 1.7, e_fact = 0.6, b_fact = 1.3;

  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_basis basis;
  if (use_tensor) {
    gkyl_cart_modal_tensor(&basis, cdim, poly_order);
  } else {
    gkyl_cart_modal_serendip(&basis, cdim, poly_order);
  }
  int nb = basis.num_basis, np = poly_order + 1;
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  int num_comp = gkyl_dg_conf_flux_surf_num_comp(&basis, 8);
  struct gkyl_array *em_wall = gkyl_array_new(GKYL_DOUBLE, 8 * nb, local_ext.volume);
  struct gkyl_array *em_ghost = gkyl_array_new(GKYL_DOUBLE, 8 * nb, local_ext.volume);
  struct gkyl_array *jacob = gkyl_array_new(GKYL_DOUBLE, cdim * np, local_ext.volume);
  struct gkyl_array *buff = gkyl_array_new(GKYL_DOUBLE, 8 * nb, local_ext.volume);
  struct gkyl_array *flux[2], *rate_surf[2], *cflrate[2];
  for (int w = 0; w < 2; ++w) {
    flux[w] = gkyl_array_new(GKYL_DOUBLE, num_comp, local_ext.volume);
    rate_surf[w] = gkyl_array_new(GKYL_DOUBLE, cdim, local_ext.volume);
    cflrate[w] = gkyl_array_new(GKYL_DOUBLE, 1, local_ext.volume);
  }

  // Large values in the ghost cells of the fields: the wall fluxes do not read them. The
  // position-map Jacobian is 1.
  fill_array(em_wall, 1.0);
  gkyl_array_clear(jacob, 1.0);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local_ext, iter.idx);
    if (!gkyl_range_contains_idx(&local, iter.idx)) {
      double *em_d = gkyl_array_fetch(em_wall, loc);
      for (int k = 0; k < em_wall->ncomp; ++k) {
        em_d[k] = 1.0e3;
      }
    }
  }

  // The mirror images of the boundary cells in the ghost cells.
  gkyl_array_copy(em_ghost, em_wall);
  for (int d = 0; d < cdim; ++d) {
    for (int e = 0; e < 2; ++e) {
      enum gkyl_edge_loc edge = e == 0 ? GKYL_LOWER_EDGE : GKYL_UPPER_EDGE;
      struct gkyl_range skin_r, ghost_r;
      gkyl_skin_ghost_ranges(&skin_r, &ghost_r, d, edge, &local_ext, ghost);
      struct gkyl_bc_basic *bc = gkyl_bc_basic_new(
        d, edge, is_pec ? GKYL_BC_MAXWELL_PEC : GKYL_BC_MAXWELL_SYM, &basis, &skin_r, &ghost_r,
        8 * nb, cdim, false
      );
      gkyl_bc_basic_advance(bc, buff, em_ghost);
      gkyl_bc_basic_release(bc);
    }
  }

  struct gkyl_dg_geom *dg_geom = gkyl_dg_geom_new(&(struct gkyl_dg_geom_inp){
    .grid = &grid,
    .range = &local_ext,
    .nquad = poly_order + 2,
    .ncurl = poly_order + 2,
  });
  struct gkyl_dg_node_geom *node_geom = gkyl_dg_node_geom_new(&(struct gkyl_dg_node_geom_inp){
    .grid = &grid,
    .conf_basis = &basis,
    .range = &local_ext,
    .dg_geom = dg_geom,
  });

  enum gkyl_maxwell_frame_rp rps[4] = {
    GKYL_MAXWELL_FRAME_RP_ROE, GKYL_MAXWELL_FRAME_RP_ROE, GKYL_MAXWELL_FRAME_RP_ROE,
    GKYL_MAXWELL_FRAME_RP_LAX
  };
  double taus[4] = {0.0, 0.4, 1.0, 0.0};
  for (int c = 0; c < 4; ++c) {
    // w = 0: the wall fluxes; w = 1: the interface fluxes with the ghost cells.
    for (int w = 0; w < 2; ++w) {
      struct gkyl_dg_maxwell_inp inp = {
        .cbasis = &basis,
        .crange = &local,
        .node_geom = node_geom,
        .jacob_pos = jacob,
        .rp_type = rps[c],
        .tau = taus[c],
        .lightSpeed = light_speed,
        .elcErrorSpeedFactor = e_fact,
        .mgnErrorSpeedFactor = b_fact,
        .use_gpu = false,
      };
      for (int e = 0; e < 2 * cdim; ++e) {
        inp.bc[e] =
          w == 1 ? GKYL_DG_MAXWELL_FLUX_BC_NONE :
                   (is_pec ? GKYL_DG_MAXWELL_FLUX_BC_PEC_WALL : GKYL_DG_MAXWELL_FLUX_BC_SYM_WALL);
      }
      struct maxwell_flux mf = maxwell_flux_new(&grid, &inp, flux[w]);
      gkyl_array_clear(flux[w], 0.0);
      gkyl_array_clear(rate_surf[w], 0.0);
      gkyl_array_clear(cflrate[w], 0.0);
      gkyl_dg_conf_flux_surf_advance(
        mf.up, &local, w == 0 ? em_wall : em_ghost, rate_surf[w], cflrate[w], flux[w]
      );
      maxwell_flux_release(&mf);
    }

    double max_flux = 0.0, max_err = 0.0, max_rate = 0.0, max_rate_err = 0.0;
    gkyl_range_iter_init(&iter, &local_ext);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&local_ext, iter.idx);
      const double *f_wall = gkyl_array_cfetch(flux[0], loc);
      const double *f_ghost = gkyl_array_cfetch(flux[1], loc);
      for (int k = 0; k < num_comp; ++k) {
        max_flux = fmax(max_flux, fabs(f_ghost[k]));
        max_err = fmax(max_err, fabs(f_wall[k] - f_ghost[k]));
      }
      const double *r_wall = gkyl_array_cfetch(rate_surf[0], loc);
      const double *r_ghost = gkyl_array_cfetch(rate_surf[1], loc);
      for (int d = 0; d < cdim; ++d) {
        max_rate = fmax(max_rate, fabs(r_ghost[d]));
        max_rate_err = fmax(max_rate_err, fabs(r_wall[d] - r_ghost[d]));
      }
      const double *c_wall = gkyl_array_cfetch(cflrate[0], loc);
      const double *c_ghost = gkyl_array_cfetch(cflrate[1], loc);
      max_rate_err = fmax(max_rate_err, fabs(c_wall[0] - c_ghost[0]));
    }
    TEST_CHECK(max_flux > 0.0 && max_err < 1.0e-14 * max_flux);
    TEST_MSG(
      "%dx p%d %s %s rp %d tau %g: largest flux difference %.3e of %.3e", cdim, poly_order,
      use_tensor ? "tensor" : "ser", is_pec ? "PEC" : "SYM", rps[c], taus[c], max_err, max_flux
    );
    TEST_CHECK(max_rate > 0.0 && max_rate_err < 1.0e-14 * max_rate);
    TEST_MSG("largest rate difference %.3e of %.3e", max_rate_err, max_rate);
  }

  gkyl_dg_node_geom_release(node_geom);
  gkyl_dg_geom_release(dg_geom);
  for (int w = 0; w < 2; ++w) {
    gkyl_array_release(flux[w]);
    gkyl_array_release(rate_surf[w]);
    gkyl_array_release(cflrate[w]);
  }
  gkyl_array_release(buff);
  gkyl_array_release(jacob);
  gkyl_array_release(em_ghost);
  gkyl_array_release(em_wall);
}

static void
test_dg_maxwell_wall_vs_ghost_all(void)
{
  for (int pec = 0; pec < 2; ++pec) {
    for (int p = 1; p <= 3; ++p) {
      test_dg_maxwell_wall_vs_ghost(1, p, false, pec);
      test_dg_maxwell_wall_vs_ghost(2, p, false, pec);
    }
    test_dg_maxwell_wall_vs_ghost(2, 2, true, pec);
    test_dg_maxwell_wall_vs_ghost(2, 3, true, pec);
    test_dg_maxwell_wall_vs_ghost(3, 1, false, pec);
    test_dg_maxwell_wall_vs_ghost(3, 2, false, pec);
    test_dg_maxwell_wall_vs_ghost(3, 2, true, pec);
  }
}

#ifdef GKYL_HAVE_CUDA
static void
test_dg_maxwell_gr_theta_pole_device(void)
{
  test_dg_maxwell_gr_theta_pole(0, 1, true);
  test_dg_maxwell_gr_theta_pole(1, 2, true);
}

static void
test_dg_maxwell_flux_device_2x(void)
{
  test_dg_maxwell_flux_all(2, true);
}

static void
test_dg_maxwell_flux_device_3x(void)
{
  test_dg_maxwell_flux_all(3, true);
}
#endif

// A face between a live cell and an excised one is a face of a boundary, with the flux boundary
// condition excision_bc of the equation object. On a grid with one excised cell the flux of each
// face of that cell equals the interface flux of the grid without a mask whose cell holds the
// exterior state of the condition: what the excised cell holds (GKYL_DG_MAXWELL_FLUX_BC_NONE);
// the expansion of the neighbor across the face (copy); its mirror image with the signs of a wall
// on the components along the direction of the face and across it (conducting and symmetry
// walls); all with the flux of the interfaces; or nothing, with the Roe flux at tau = 1
// (absorbing). The other faces have the fluxes of the grid without a mask. The copy and the walls
// are also checked as the condition of an edge, whose ghost cells then hold no state.
static void
test_dg_maxwell_excision(int cdim, int poly_order, enum gkyl_dg_maxwell_flux_bc bc)
{
  double lower[] = {-2.0, -1.0, 0.5}, upper[] = {2.0, 2.0, 1.75};
  int cells[] = {4, 3, 3}, ghost[] = {1, 1, 1}, idx_excised[] = {2, 2, 2};

  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_basis basis, surf_basis;
  gkyl_cart_modal_serendip(&basis, cdim, poly_order);
  if (cdim > 1) {
    gkyl_cart_modal_serendip(&surf_basis, cdim - 1, poly_order);
  }
  int nb = basis.num_basis, ns = cdim > 1 ? surf_basis.num_basis : 1, np = poly_order + 1;
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  struct gkyl_array *em = gkyl_array_new(GKYL_DOUBLE, 8 * nb, local_ext.volume);
  struct gkyl_array *em_ext = gkyl_array_new(GKYL_DOUBLE, 8 * nb, local_ext.volume);
  struct gkyl_array *jacob = gkyl_array_new(GKYL_DOUBLE, cdim * np, local_ext.volume);
  int num_comp = gkyl_dg_conf_flux_surf_num_comp(&basis, 8);
  struct gkyl_array *flux_mask = gkyl_array_new(GKYL_DOUBLE, num_comp, local_ext.volume);
  struct gkyl_array *flux_plain = gkyl_array_new(GKYL_DOUBLE, num_comp, local_ext.volume);
  struct gkyl_array *flux_ext = gkyl_array_new(GKYL_DOUBLE, num_comp, local_ext.volume);
  struct gkyl_array *rate_surf = gkyl_array_new(GKYL_DOUBLE, cdim, local_ext.volume);
  struct gkyl_array *cflrate = gkyl_array_new(GKYL_DOUBLE, 1, local_ext.volume);
  fill_array(em, 0.3);
  gkyl_array_clear(jacob, 1.0);

  // The mask: every cell live but one.
  struct gkyl_array *indicator = gkyl_array_new(GKYL_DOUBLE, 1, local_ext.volume);
  gkyl_array_clear(indicator, pow(sqrt(2.0), cdim));
  long loc_excised = gkyl_range_idx(&local_ext, idx_excised);
  ((double *)gkyl_array_fetch(indicator, loc_excised))[0] = 0.0;
  struct gkyl_dg_array_mask *mask = gkyl_dg_array_mask_new((struct gkyl_dg_array_mask_inp){
    .type = GKYL_DG_ARRAY_MASK_C0_GREATER,
    .threshold = 0.5,
    .conf_rng = &local_ext,
    .conf_rng_ext = &local_ext,
  });
  gkyl_dg_array_mask_advance(mask, indicator);

  struct gkyl_dg_node_geom *node_geom = gkyl_dg_node_geom_new(&(struct gkyl_dg_node_geom_inp){
    .grid = &grid,
    .conf_basis = &basis,
    .range = &local_ext,
  });
  // The interfaces take a part of the upwind penalty; the absorbing faces all of it.
  struct gkyl_dg_maxwell_inp inp = {
    .cbasis = &basis,
    .crange = &local,
    .node_geom = node_geom,
    .jacob_pos = jacob,
    .rp_type = GKYL_MAXWELL_FRAME_RP_ROE,
    .tau = 0.3,
    .lightSpeed = 1.7,
    .elcErrorSpeedFactor = 0.6,
    .mgnErrorSpeedFactor = 1.3,
  };
  struct gkyl_dg_maxwell_inp inp_upwind = inp, inp_excision = inp;
  inp_upwind.tau = 1.0;
  inp_excision.excision_bc = bc;
  bool is_absorb = bc == GKYL_DG_MAXWELL_FLUX_BC_ABSORB;
  struct maxwell_flux mf = maxwell_flux_new(&grid, &inp, flux_plain);
  struct maxwell_flux mf_ext = maxwell_flux_new(&grid, is_absorb ? &inp_upwind : &inp, flux_ext);
  struct maxwell_flux mf_excision = maxwell_flux_new(&grid, &inp_excision, flux_mask);
  struct gkyl_dg_conf_flux_surf *up_mask =
    gkyl_dg_conf_flux_surf_inew(&(struct gkyl_dg_conf_flux_surf_inp){
      .conf_grid = &grid,
      .equation = mf_excision.eqn,
      .mask = mask,
    });
  gkyl_array_clear(flux_mask, 0.0);
  gkyl_array_clear(flux_plain, 0.0);
  gkyl_dg_conf_flux_surf_advance(up_mask, &local, em, rate_surf, cflrate, flux_mask);
  gkyl_dg_conf_flux_surf_advance(mf.up, &local, em, rate_surf, cflrate, flux_plain);

  // Signs of [D^(n), D^(t), B^(n), B^(t), phi, psi] in the image of a wall.
  const double pec_sign[6] = {1.0, -1.0, -1.0, 1.0, -1.0, 1.0};
  const double sym_sign[6] = {-1.0, 1.0, 1.0, -1.0, -1.0, 1.0};
  const double *wall_sign = bc == GKYL_DG_MAXWELL_FLUX_BC_PEC_WALL ? pec_sign : sym_sign;
  bool is_wall = bc == GKYL_DG_MAXWELL_FLUX_BC_PEC_WALL || bc == GKYL_DG_MAXWELL_FLUX_BC_SYM_WALL;

  // The faces of the excised cell.
  double worst_face = 0.0, size_face = 0.0;
  for (int d = 0; d < cdim; ++d) {
    for (int side = -1; side <= 1; side += 2) {
      int idx_live[GKYL_MAX_CDIM];
      for (int k = 0; k < cdim; ++k) {
        idx_live[k] = idx_excised[k];
      }
      idx_live[d] += side;
      long loc_live = gkyl_range_idx(&local_ext, idx_live);
      gkyl_array_copy(em_ext, em);
      const double *em_live = gkyl_array_cfetch(em, loc_live);
      double *ext = gkyl_array_fetch(em_ext, loc_excised);
      for (int c = 0; c < 8; ++c) {
        int sign_idx = c < 3 ? (c == d ? 0 : 1) : c < 6 ? (c - 3 == d ? 2 : 3) : c - 2;
        double mirror[MAXWELL_FLUX_MAX_CONF_BASIS];
        basis.flip_odd_sign(d, &em_live[c * nb], mirror);
        for (int k = 0; k < nb; ++k) {
          if (bc == GKYL_DG_MAXWELL_FLUX_BC_COPY) {
            ext[c * nb + k] = em_live[c * nb + k];
          } else if (is_wall) {
            ext[c * nb + k] = wall_sign[sign_idx] * mirror[k];
          } else if (is_absorb) {
            ext[c * nb + k] = 0.0;
          }
        }
      }
      gkyl_array_clear(flux_ext, 0.0);
      gkyl_dg_conf_flux_surf_advance(mf_ext.up, &local, em_ext, rate_surf, cflrate, flux_ext);
      // The face is the lower face of the upper one of the two cells.
      long loc_face = side < 0 ? loc_excised : loc_live;
      const double *flux_mask_d = gkyl_array_cfetch(flux_mask, loc_face);
      const double *flux_ext_d = gkyl_array_cfetch(flux_ext, loc_face);
      for (int k = d * 8 * ns; k < (d + 1) * 8 * ns; ++k) {
        worst_face = fmax(worst_face, fabs(flux_mask_d[k] - flux_ext_d[k]));
        size_face = fmax(size_face, fabs(flux_mask_d[k]));
      }
    }
  }
  TEST_CHECK(worst_face < 1.0e-13 && size_face > 0.1);
  TEST_MSG(
    "%dx p%d, condition %d: faces of the excised cell, largest difference %g of %g", cdim,
    poly_order, bc, worst_face, size_face
  );

  // The other faces.
  double worst_other = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local_ext, iter.idx);
    const double *flux_mask_d = gkyl_array_cfetch(flux_mask, loc);
    const double *flux_plain_d = gkyl_array_cfetch(flux_plain, loc);
    for (int d = 0; d < cdim; ++d) {
      // The lower face along d of this cell touches the excised cell when the cell is the excised
      // one or its upper neighbor along d.
      bool is_same_line = true;
      for (int k = 0; k < cdim; ++k) {
        is_same_line = is_same_line && (k == d || iter.idx[k] == idx_excised[k]);
      }
      bool touches = is_same_line &&
                     (iter.idx[d] == idx_excised[d] || iter.idx[d] == idx_excised[d] + 1);
      if (!touches) {
        for (int k = d * 8 * ns; k < (d + 1) * 8 * ns; ++k) {
          worst_other = fmax(worst_other, fabs(flux_mask_d[k] - flux_plain_d[k]));
        }
      }
    }
  }
  TEST_CHECK(worst_other == 0.0);
  TEST_MSG(
    "%dx p%d, condition %d: other faces, largest difference %g", cdim, poly_order, bc, worst_other
  );

  if (bc == GKYL_DG_MAXWELL_FLUX_BC_COPY || is_wall) {
    // The same condition on the two edges of the first direction, without a mask: the faces of
    // the edges take the interface flux with ghost cells that repeat the boundary cells (copy) or
    // hold their image in the wall, and do not read the ghost cells of those edges.
    struct gkyl_dg_maxwell_inp inp_edge = inp;
    inp_edge.bc[0] = inp_edge.bc[cdim] = bc;
    struct maxwell_flux mf_edge = maxwell_flux_new(&grid, &inp_edge, flux_mask);
    struct gkyl_array *em_edge = gkyl_array_new(GKYL_DOUBLE, em->ncomp, em->size);
    gkyl_array_copy(em_edge, em);
    gkyl_array_copy(em_ext, em);
    double worst_edge = 0.0, size_edge = 0.0;
    for (int pass = 0; pass < 2; ++pass) {
      gkyl_range_iter_init(&iter, &local);
      while (gkyl_range_iter_next(&iter)) {
        bool on_lower = iter.idx[0] == local.lower[0], on_upper = iter.idx[0] == local.upper[0];
        for (int side = -1; side <= 1; side += 2) {
          if ((side < 0 && !on_lower) || (side > 0 && !on_upper)) {
            continue;
          }
          int idx_ghost[GKYL_MAX_CDIM];
          gkyl_copy_int_arr(cdim, iter.idx, idx_ghost);
          idx_ghost[0] += side;
          long loc_skin = gkyl_range_idx(&local_ext, iter.idx);
          long loc_ghost = gkyl_range_idx(&local_ext, idx_ghost);
          if (pass == 0) {
            const double *em_skin = gkyl_array_cfetch(em, loc_skin);
            double *ext = gkyl_array_fetch(em_ext, loc_ghost);
            double *unset = gkyl_array_fetch(em_edge, loc_ghost);
            for (int c = 0; c < 8; ++c) {
              int sign_idx = c < 3 ? (c == 0 ? 0 : 1) : c < 6 ? (c - 3 == 0 ? 2 : 3) : c - 2;
              double mirror[MAXWELL_FLUX_MAX_CONF_BASIS];
              basis.flip_odd_sign(0, &em_skin[c * nb], mirror);
              for (int k = 0; k < nb; ++k) {
                ext[c * nb + k] = is_wall ? wall_sign[sign_idx] * mirror[k] : em_skin[c * nb + k];
                unset[c * nb + k] = NAN;
              }
            }
          } else {
            // The face is the lower face of the upper one of the two cells.
            long loc_face = side < 0 ? loc_skin : loc_ghost;
            const double *flux_edge_d = gkyl_array_cfetch(flux_mask, loc_face);
            const double *flux_ext_d = gkyl_array_cfetch(flux_ext, loc_face);
            for (int k = 0; k < 8 * ns; ++k) {
              worst_edge = fmax(worst_edge, fabs(flux_edge_d[k] - flux_ext_d[k]));
              size_edge = fmax(size_edge, fabs(flux_edge_d[k]));
            }
          }
        }
      }
      if (pass == 0) {
        gkyl_array_clear(flux_mask, 0.0);
        gkyl_array_clear(flux_ext, 0.0);
        gkyl_dg_conf_flux_surf_advance(mf_edge.up, &local, em_edge, rate_surf, cflrate, flux_mask);
        gkyl_dg_conf_flux_surf_advance(mf.up, &local, em_ext, rate_surf, cflrate, flux_ext);
      }
    }
    TEST_CHECK(worst_edge == 0.0 && size_edge > 0.1);
    TEST_MSG(
      "%dx p%d, condition %d: faces of the edges, largest difference %g of %g", cdim, poly_order,
      bc, worst_edge, size_edge
    );
    maxwell_flux_release(&mf_edge);
    gkyl_array_release(em_edge);
  }

  gkyl_dg_conf_flux_surf_release(up_mask);
  maxwell_flux_release(&mf);
  maxwell_flux_release(&mf_ext);
  maxwell_flux_release(&mf_excision);
  gkyl_dg_node_geom_release(node_geom);
  gkyl_dg_array_mask_release(mask);
  gkyl_array_release(indicator);
  gkyl_array_release(em);
  gkyl_array_release(em_ext);
  gkyl_array_release(jacob);
  gkyl_array_release(flux_mask);
  gkyl_array_release(flux_plain);
  gkyl_array_release(flux_ext);
  gkyl_array_release(rate_surf);
  gkyl_array_release(cflrate);
}

static void
test_dg_maxwell_excision_all(void)
{
  enum gkyl_dg_maxwell_flux_bc bcs[5] = {
    GKYL_DG_MAXWELL_FLUX_BC_NONE, GKYL_DG_MAXWELL_FLUX_BC_COPY, GKYL_DG_MAXWELL_FLUX_BC_ABSORB,
    GKYL_DG_MAXWELL_FLUX_BC_PEC_WALL, GKYL_DG_MAXWELL_FLUX_BC_SYM_WALL
  };
  for (int cdim = 1; cdim <= 3; ++cdim) {
    for (int poly_order = 1; poly_order <= 2; ++poly_order) {
      for (int b = 0; b < 5; ++b) {
        test_dg_maxwell_excision(cdim, poly_order, bcs[b]);
      }
    }
  }
}

TEST_LIST = {
  {"dg_max_ho", test_dg_max_ho},
  {"dg_maxwell_p1_tensor_kernels", test_dg_maxwell_p1_tensor_kernels},
  {"dg_maxwell_energy_1x", test_dg_maxwell_energy_1x},
  {"dg_maxwell_energy_2x", test_dg_maxwell_energy_2x},
  {"dg_maxwell_energy_3x", test_dg_maxwell_energy_3x},
  {"dg_maxwell_mapped_uniform", test_dg_maxwell_mapped_uniform_all},
  {"dg_maxwell_mapped_energy", test_dg_maxwell_mapped_energy_all},
  {"dg_maxwell_mapped_wedge", test_dg_maxwell_mapped_wedge_all},
  {"dg_maxwell_flux_1x", test_dg_maxwell_flux_1x},
  {"dg_maxwell_flux_2x", test_dg_maxwell_flux_2x},
  {"dg_maxwell_flux_3x", test_dg_maxwell_flux_3x},
  {"dg_maxwell_gr_lax_equals_coord", test_dg_maxwell_gr_lax_equals_coord},
  {"dg_maxwell_gr_roe_conformal", test_dg_maxwell_gr_roe_conformal},
  {"dg_maxwell_gr_cfl_face_max", test_dg_maxwell_gr_cfl_face_max},
  {"dg_maxwell_gr_theta_pole", test_dg_maxwell_gr_theta_pole_all},
  {"dg_maxwell_wall_vs_ghost", test_dg_maxwell_wall_vs_ghost_all},
  {"dg_maxwell_excision", test_dg_maxwell_excision_all},
#ifdef GKYL_HAVE_CUDA
  {"dg_max_dev", test_dg_max_dev},
  {"dg_maxwell_mapped_device", test_dg_maxwell_mapped_device},
  {"dg_maxwell_flux_device_2x", test_dg_maxwell_flux_device_2x},
  {"dg_maxwell_flux_device_3x", test_dg_maxwell_flux_device_3x},
  {"dg_maxwell_gr_theta_pole_device", test_dg_maxwell_gr_theta_pole_device},
#endif
  {NULL, NULL}
};
