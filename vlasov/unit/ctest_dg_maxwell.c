#include <acutest.h>

#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_basis.h>
#include <gkyl_dg_geom.h>
#include <gkyl_dg_maxwell.h>
#include <gkyl_dg_maxwell_conf_flux_surf.h>
#include <gkyl_dg_maxwell_divide_map_jac.h>
#include <gkyl_dg_maxwell_priv.h>
#include <gkyl_dg_metric_records.h>
#include <gkyl_hyper_dg.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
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
    gkyl_array_new(GKYL_DOUBLE, gkyl_dg_maxwell_conf_flux_surf_num_comp(&basis), crange_ext.volume);
  struct gkyl_dg_metric_records *records = gkyl_dg_metric_records_new(
    &(struct gkyl_dg_metric_records_inp){.grid = &grid, .conf_basis = &basis, .range = &crange_ext}
  );

  // Input structure for building the dg eqn object
  struct gkyl_dg_maxwell_inp inp_dg_maxwell = {
    .cbasis = &basis,
    .crange = &crange,
    .jacob_pos = pos_map->jacob_pos,
    .conf_flux_surf = conf_flux_surf,
    .records = records,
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
  gkyl_dg_metric_records_release(records);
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
  struct gkyl_dg_metric_records *records = gkyl_dg_metric_records_new(
    &(struct gkyl_dg_metric_records_inp){.grid = &grid, .conf_basis = &basis, .range = &crange_ext}
  );
  struct gkyl_array *conf_flux_surf =
    gkyl_array_new(GKYL_DOUBLE, gkyl_dg_maxwell_conf_flux_surf_num_comp(&basis), crange_ext.volume);
  struct gkyl_dg_maxwell_conf_flux_surf_inp inp_flux = {
    .conf_grid = &grid,
    .conf_basis = &basis,
    .conf_range = &crange,
    .records = records,
    .jacob_pos = pos_map->jacob_pos,
    .rp_type = GKYL_MAXWELL_FRAME_RP_ROE,
    .tau = tau,
    .c = light_speed,
    .chi = chi,
    .gamma = gamma,
    .use_gpu = false,
  };
  for (int d = 0; d < 2 * cdim; ++d) {
    inp_flux.bc[d] = GKYL_DG_MAXWELL_FLUX_BC_ABSORB;
  }
  struct gkyl_dg_maxwell_conf_flux_surf *calc_flux = gkyl_dg_maxwell_conf_flux_surf_inew(&inp_flux);

  struct gkyl_dg_maxwell_inp inp_dg_maxwell = {
    .cbasis = &basis,
    .crange = &crange,
    .jacob_pos = pos_map->jacob_pos,
    .conf_flux_surf = conf_flux_surf,
    .records = records,
    .lightSpeed = light_speed,
    .field_id = GKYL_FIELD_E_B,
    .elcErrorSpeedFactor = chi,
    .mgnErrorSpeedFactor = gamma,
    .use_gpu = false,
  };
  struct gkyl_dg_eqn *eqn = gkyl_dg_maxwell_inew(&inp_dg_maxwell);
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
  gkyl_dg_maxwell_conf_flux_surf_advance(calc_flux, &crange, em, rate_surf, cflrate, conf_flux_surf);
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
  gkyl_dg_maxwell_conf_flux_surf_release(calc_flux);
  gkyl_array_release(conf_flux_surf);
  gkyl_dg_metric_records_release(records);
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
// direction periodic: the geometry of the map with p + 2 nodes per direction (and as many
// Gauss-Lobatto nodes per direction of the curl form in 3D), its records, the face fluxes and the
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
  struct gkyl_dg_metric_records *records;
  struct gkyl_array *conf_flux_surf, *rate_surf, *cflrate, *em_no_J;
  struct gkyl_dg_maxwell_conf_flux_surf *calc_flux;
  struct gkyl_dg_eqn *eqn;
  struct gkyl_hyper_dg *slvr;
};

static void
mapped_solve_init(
  struct mapped_solve *s, int cdim, int poly_order, bool use_tensor,
  enum gkyl_maxwell_frame_rp rp_type, double tau
)
{
  s->cdim = cdim;
  if (use_tensor) {
    gkyl_cart_modal_tensor(&s->basis, cdim, poly_order);
  } else {
    gkyl_cart_modal_serendip(&s->basis, cdim, poly_order);
  }
  s->num_basis = s->basis.num_basis;

  double lower[] = {0.0, 0.0, 0.0}, upper[] = {1.0, 1.0, 1.0};
  int cells[] = {6, 5, 4}, ghost[] = {1, 1, 1};
  gkyl_rect_grid_init(&s->grid, cdim, lower, upper, cells);
  gkyl_create_grid_ranges(&s->grid, ghost, &s->crange_ext, &s->crange);
  struct gkyl_vlasov_position_map_inp inp_pmap[GKYL_MAX_CDIM] = {0};
  s->pos_map =
    gkyl_vlasov_position_map_new(&s->grid, &s->crange, &s->crange_ext, &s->basis, inp_pmap, false);

  s->dg_geom = gkyl_dg_geom_new(&(struct gkyl_dg_geom_inp){
    .grid = &s->grid,
    .range = &s->crange_ext,
    .nquad = poly_order + 2,
    .ncurl = poly_order + 2,
    .mapc2p = cdim == 1 ? wavy1_map : (cdim == 2 ? wavy2_map : wavy3_map),
  });
  s->records = gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
    .grid = &s->grid,
    .conf_basis = &s->basis,
    .range = &s->crange_ext,
    .dg_geom = s->dg_geom,
  });

  s->light_speed = 1.5;
  s->chi = 0.75;
  s->gamma = 1.25;
  s->conf_flux_surf = gkyl_array_new(
    GKYL_DOUBLE, gkyl_dg_maxwell_conf_flux_surf_num_comp(&s->basis), s->crange_ext.volume
  );
  s->calc_flux = gkyl_dg_maxwell_conf_flux_surf_inew(&(struct gkyl_dg_maxwell_conf_flux_surf_inp){
    .conf_grid = &s->grid,
    .conf_basis = &s->basis,
    .conf_range = &s->crange,
    .records = s->records,
    .jacob_pos = s->pos_map->jacob_pos,
    .rp_type = rp_type,
    .tau = tau,
    .c = s->light_speed,
    .chi = s->chi,
    .gamma = s->gamma,
    .use_gpu = false,
  });
  s->eqn = gkyl_dg_maxwell_inew(&(struct gkyl_dg_maxwell_inp){
    .cbasis = &s->basis,
    .crange = &s->crange,
    .jacob_pos = s->pos_map->jacob_pos,
    .conf_flux_surf = s->conf_flux_surf,
    .records = s->records,
    .lightSpeed = s->light_speed,
    .field_id = GKYL_FIELD_E_B,
    .elcErrorSpeedFactor = s->chi,
    .mgnErrorSpeedFactor = s->gamma,
    .use_gpu = false,
  });
  int up_dirs[GKYL_MAX_DIM] = {0, 1, 2}, zero_flux_flags[2 * GKYL_MAX_DIM] = {0};
  s->slvr =
    gkyl_hyper_dg_new(&s->grid, &s->basis, s->eqn, cdim, up_dirs, zero_flux_flags, 1, false);

  s->rate_surf = gkyl_array_new(GKYL_DOUBLE, cdim, s->crange_ext.volume);
  s->cflrate = gkyl_array_new(GKYL_DOUBLE, 1, s->crange_ext.volume);
  s->em_no_J = gkyl_array_new(GKYL_DOUBLE, 8 * s->num_basis, s->crange_ext.volume);
}

// The right side of the state em (the fields times the Jacobian of the map, its ghost cells set):
// the fields without the Jacobian of the map (em_no_J), the face fluxes and the volume and
// surface terms.
static void
mapped_solve_rhs(struct mapped_solve *s, const struct gkyl_array *em, struct gkyl_array *rhs)
{
  gkyl_dg_maxwell_divide_map_jac(&s->basis, &s->crange_ext, s->records, em, s->em_no_J);
  gkyl_array_clear(rhs, 0.0);
  gkyl_array_clear(s->cflrate, 0.0);
  gkyl_dg_maxwell_conf_flux_surf_advance(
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
  gkyl_dg_maxwell_conf_flux_surf_release(s->calc_flux);
  gkyl_array_release(s->conf_flux_surf);
  gkyl_dg_metric_records_release(s->records);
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

#ifdef GKYL_HAVE_CUDA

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
    GKYL_DOUBLE, gkyl_dg_maxwell_conf_flux_surf_num_comp(&basis), crange_ext.volume
  );
  struct gkyl_dg_metric_records_inp records_inp = {
    .grid = &grid,
    .conf_basis = &basis,
    .range = &crange_ext,
    .use_gpu = true,
  };
  struct gkyl_dg_metric_records *records = gkyl_dg_metric_records_new(&records_inp);

  // Input structure for building the dg eqn object
  struct gkyl_dg_maxwell_inp inp_dg_maxwell = {
    .cbasis = &basis,
    .crange = &crange,
    .jacob_pos = pos_map->jacob_pos,
    .conf_flux_surf = conf_flux_surf,
    .records = records,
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
  gkyl_dg_metric_records_release(records);
  gkyl_array_release(conf_flux_surf);
  gkyl_vlasov_position_map_release(pos_map);
}

#endif

// At polynomial order 1 the Serendipity and tensor bases coincide: the kernel selection of the
// equation object gives the same kernels for both, in 1x to 3x, on grids without a map and on
// mapped grids (whose volume kernels differ from those without a map).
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
#ifdef GKYL_HAVE_CUDA
  {"dg_max_dev", test_dg_max_dev},
#endif
  {NULL, NULL}
};
