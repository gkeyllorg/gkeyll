// Systematic test of the special-relativistic auxiliary variable
// computations (gamma = sqrt(1+p^2) via the SR Hamiltonian, rest-frame
// density, bulk four-velocity Lorentz factor, and the relativistic pressure),
// scanned across polynomial order, basis type, uniform vs non-uniform
// momentum grids, and CPU vs GPU.
//
// The distribution is a drifting Maxwell-Juttner projected with the LTE
// projection and we compute:
//   M0 = GammaV*n0, M1 = n0*u  =>  sr_vars_n recovers the rest-frame n0;
//   GammaV_sq = 1 + u^2 holds weakly (exact modal identity);
//   the relativistic ideal gas obeys P = n0*T exactly.
// The gamma check is nodal: the SR Hamiltonian is built at its construction
// nodes from the stored momentum map, so hamil(eta_node) = sqrt(1+vmap^2)
// there to machine precision (geometry is known nodally; exact by definition).
#include <math.h>

#include <acutest.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_const.h>
#include <gkyl_dg_bin_ops.h>
#define GKYL_DG_CALC_SR_VARS_NO_KERN_TABLES
#include <gkyl_dg_calc_sr_vars.h>
#include <gkyl_dg_calc_sr_vars_priv.h>
#include <gkyl_dg_vlasov_calc_hamil.h>
#include <gkyl_eqn_type.h>
#include <gkyl_gauss_quad_data.h>
#include <gkyl_mom_calc.h>
#include <gkyl_mom_vlasov.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_vlasov_lte_proj_on_basis.h>
#include <gkyl_vlasov_velocity_map.h>

#define PMAX 16.0 // Mapped momentum extent.

// Maxwell-Juttner parameters: rest-frame density, spatial four-velocity
// (u = GammaV*V, leading vdim components used), and temperature.
#define N0 1.0
#define TEMP 0.5
static const double udrift[3] = {0.5, -0.3, 0.2};

static struct gkyl_array *
mkarr(bool use_gpu, long nc, long size)
{
#ifdef GKYL_HAVE_CUDA
  struct gkyl_array *a = use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, size) :
                                   gkyl_array_new(GKYL_DOUBLE, nc, size);
#else
  struct gkyl_array *a = gkyl_array_new(GKYL_DOUBLE, nc, size);
#endif
  return a;
}

static void
eval_quad_vmap(double t, const double *vc, double *vp, void *ctx)
{
  vp[0] = vc[0] < 0.0 ? -PMAX * vc[0] * vc[0] : PMAX * vc[0] * vc[0];
}

// Evaluate the per-direction momentum map (stored as a degenerate cubic) at
// logical coordinate z in [-1,1].
static inline double
vmap_eval(const struct gkyl_basis *b1, const double *vmap_c, int d, double z)
{
  double zv[1] = {z};
  return b1->eval_expand(zv, &vmap_c[4 * d]);
}

static void
test_sr_vars(int vdim, int poly_order, bool use_tensor, bool use_nonuniform, bool use_gpu)
{
  int cdim = 1, pdim = cdim + vdim;

  double lower[GKYL_MAX_DIM], upper[GKYL_MAX_DIM];
  int cells[GKYL_MAX_DIM];
  lower[0] = 0.0;
  upper[0] = 1.0;
  cells[0] = 2;
  for (int d = cdim; d < pdim; ++d) {
    if (use_nonuniform) {
      lower[d] = -1.0;
      upper[d] = 1.0;
      cells[d] = 32;
    } else {
      lower[d] = -PMAX;
      upper[d] = PMAX;
      cells[d] = 64;
    }
  }

  struct gkyl_rect_grid phase_grid, conf_grid, vel_grid;
  gkyl_rect_grid_init(&phase_grid, pdim, lower, upper, cells);
  gkyl_rect_grid_init(&conf_grid, cdim, lower, upper, cells);
  gkyl_rect_grid_init(&vel_grid, vdim, &lower[cdim], &upper[cdim], &cells[cdim]);

  struct gkyl_basis pbasis, cbasis, vbasis;
  if (use_tensor) {
    gkyl_cart_modal_tensor(&pbasis, pdim, poly_order);
    gkyl_cart_modal_tensor(&cbasis, cdim, poly_order);
    gkyl_cart_modal_tensor(&vbasis, vdim, poly_order);
  } else {
    gkyl_cart_modal_serendip(&pbasis, pdim, poly_order);
    gkyl_cart_modal_serendip(&cbasis, cdim, poly_order);
    gkyl_cart_modal_serendip(&vbasis, vdim, poly_order);
  }

  int conf_ghost[] = {1};
  struct gkyl_range conf_local, conf_local_ext;
  gkyl_create_grid_ranges(&conf_grid, conf_ghost, &conf_local_ext, &conf_local);

  int vel_ghost[] = {0, 0, 0};
  struct gkyl_range vel_local, vel_local_ext;
  gkyl_create_grid_ranges(&vel_grid, vel_ghost, &vel_local_ext, &vel_local);

  int phase_ghost[GKYL_MAX_DIM] = {1, 0, 0, 0};
  struct gkyl_range phase_local, phase_local_ext;
  gkyl_create_grid_ranges(&phase_grid, phase_ghost, &phase_local_ext, &phase_local);

  struct gkyl_vlasov_velocity_map_inp inp_vmap[GKYL_MAX_CDIM] = {0};
  if (use_nonuniform) {
    for (int d = 0; d < vdim; ++d) {
      inp_vmap[d].eval_vmap = eval_quad_vmap;
    }
  }
  struct gkyl_vlasov_velocity_map *vvm =
    gkyl_vlasov_velocity_map_new(&vel_grid, &vel_local, &vbasis, inp_vmap, false, use_gpu);

  // SR Hamiltonian: hamil = gamma = sqrt(1 + p^2), hamil_inv = 1/gamma.
  struct gkyl_array *gamma = mkarr(use_gpu, vbasis.num_basis, vel_local.volume);
  struct gkyl_array *gamma_inv = mkarr(use_gpu, vbasis.num_basis, vel_local.volume);
  gkyl_dg_vlasov_calc_hamil(
    &vel_grid, &vbasis, &vel_local, GKYL_MODEL_SR, vvm, gamma, gamma_inv, use_gpu
  );

  struct gkyl_array *gamma_ho = gkyl_array_new(GKYL_DOUBLE, vbasis.num_basis, vel_local.volume);
  struct gkyl_array *gamma_inv_ho = gkyl_array_new(GKYL_DOUBLE, vbasis.num_basis, vel_local.volume);
  gkyl_array_copy(gamma_ho, gamma);
  gkyl_array_copy(gamma_inv_ho, gamma_inv);

  // 1D cubic basis for evaluating the stored momentum map.
  struct gkyl_basis b1;
  gkyl_cart_modal_tensor(&b1, 1, 3);

  // (a) Nodal check of gamma at the Hamiltonian construction nodes: the SR
  // Hamiltonian kernels build gamma = sqrt(1 + |p|^2) from the stored map at
  // exactly the num_basis nodal points of the velocity basis (node_list), so
  // the construction interpolates there for every vdim, order, and basis
  // type, and the agreement is to machine precision; gamma_inv likewise.
  {
    double nodes[160 * 3];
    vbasis.node_list(nodes);
    struct gkyl_range_iter viter;
    gkyl_range_iter_init(&viter, &vel_local);
    while (gkyl_range_iter_next(&viter)) {
      long vloc = gkyl_range_idx(&vel_local, viter.idx);
      const double *vmap_c = gkyl_array_cfetch(vvm->vmap_host, vloc);
      const double *g_c = gkyl_array_cfetch(gamma_ho, vloc);
      const double *gi_c = gkyl_array_cfetch(gamma_inv_ho, vloc);
      for (int i = 0; i < vbasis.num_basis; ++i) {
        const double *zn = &nodes[i * vdim];
        double psq = 0.0;
        for (int d = 0; d < vdim; ++d) {
          double pd = vmap_eval(&b1, vmap_c, d, zn[d]);
          psq += pd * pd;
        }
        double gex = sqrt(1.0 + psq);
        TEST_CHECK(gkyl_compare_double(vbasis.eval_expand(zn, g_c), gex, 1e-13));
        TEST_MSG(
          "gamma %dv p%d %s %s cell=%d node=%d: %.15e vs %.15e", vdim, poly_order,
          use_tensor ? "tensor" : "ser", use_nonuniform ? "nonuni" : "uni", viter.idx[0], i,
          vbasis.eval_expand(zn, g_c), gex
        );
        TEST_CHECK(gkyl_compare_double(vbasis.eval_expand(zn, gi_c), 1.0 / gex, 1e-13));
      }
    }
  }

  // Project the drifting Maxwell-Juttner with the LTE updater.
  struct gkyl_array *moms_ho =
    gkyl_array_new(GKYL_DOUBLE, (vdim + 2) * cbasis.num_basis, conf_local_ext.volume);
  gkyl_array_clear(moms_ho, 0.0);
  for (int ix = 1; ix <= cells[0]; ++ix) {
    double *m = gkyl_array_fetch(moms_ho, gkyl_range_idx(&conf_local, (int[]){ix}));
    m[0] = N0 * sqrt(2.0);
    for (int d = 0; d < vdim; ++d) {
      m[(1 + d) * cbasis.num_basis] = udrift[d] * sqrt(2.0); // u_i (spatial four-velocity)
    }
    m[(vdim + 1) * cbasis.num_basis] = TEMP * sqrt(2.0);
  }
  struct gkyl_array *moms = use_gpu ? mkarr(use_gpu, moms_ho->ncomp, moms_ho->size) :
                                      gkyl_array_acquire(moms_ho);
  gkyl_array_copy(moms, moms_ho);

  struct gkyl_vlasov_lte_proj_on_basis_inp inp_proj = {
    .phase_grid = &phase_grid,
    .vel_grid = &vel_grid,
    .conf_basis = &cbasis,
    .vel_basis = &vbasis,
    .phase_basis = &pbasis,
    .conf_range = &conf_local,
    .conf_range_ext = &conf_local_ext,
    .vel_range = &vel_local,
    .phase_range = &phase_local,
    .vel_map = vvm,
    .hamil_range = &vel_local,
    .hamil = gamma,
    .gamma_inv = gamma_inv,
    .model_id = GKYL_MODEL_SR,
    .hamil_id = gkyl_hamil_id_from_model_id(GKYL_MODEL_SR),
    .use_gpu = use_gpu,
  };
  struct gkyl_vlasov_lte_proj_on_basis *proj_lte = gkyl_vlasov_lte_proj_on_basis_inew(&inp_proj);
  struct gkyl_array *Jf = mkarr(use_gpu, pbasis.num_basis, phase_local_ext.volume);
  gkyl_vlasov_lte_proj_on_basis_advance(proj_lte, &phase_local, &conf_local, moms, Jf);

  // Lab-frame M0 and M1i from the moment kernels (SR: M1i = int (p/gamma) Jf).
  struct gkyl_mom_vlasov_inp inp_mom = {
    .conf_basis = &cbasis,
    .phase_basis = &pbasis,
    .vel_range = &vel_local,
    .hamil_range = &vel_local,
    .hamil = gamma,
    .model_id = GKYL_MODEL_SR,
    .hamil_id = gkyl_hamil_id_from_model_id(GKYL_MODEL_SR),
    .mom_type = GKYL_F_MOMENT_M0,
    .use_gpu = use_gpu,
    .vel_map = vvm,
  };
  struct gkyl_mom_type *m0_t = gkyl_mom_vlasov_inew(&inp_mom);
  inp_mom.mom_type = GKYL_F_MOMENT_M1;
  struct gkyl_mom_type *m1_t = gkyl_mom_vlasov_inew(&inp_mom);
  gkyl_mom_calc *m0_calc = gkyl_mom_calc_new(&phase_grid, m0_t, use_gpu);
  gkyl_mom_calc *m1_calc = gkyl_mom_calc_new(&phase_grid, m1_t, use_gpu);

  struct gkyl_array *M0 = mkarr(use_gpu, cbasis.num_basis, conf_local_ext.volume);
  struct gkyl_array *M1i = mkarr(use_gpu, vdim * cbasis.num_basis, conf_local_ext.volume);
#ifdef GKYL_HAVE_CUDA
  if (use_gpu) {
    gkyl_mom_calc_advance_cu(m0_calc, &phase_local, &conf_local, Jf, M0);
    gkyl_mom_calc_advance_cu(m1_calc, &phase_local, &conf_local, Jf, M1i);
  } else {
    gkyl_mom_calc_advance(m0_calc, &phase_local, &conf_local, Jf, M0);
    gkyl_mom_calc_advance(m1_calc, &phase_local, &conf_local, Jf, M1i);
  }
#else
  gkyl_mom_calc_advance(m0_calc, &phase_local, &conf_local, Jf, M0);
  gkyl_mom_calc_advance(m1_calc, &phase_local, &conf_local, Jf, M1i);
#endif

  // SR variables updater.
  struct gkyl_dg_calc_sr_vars *sr_vars = gkyl_dg_calc_sr_vars_new(
    &phase_grid, &vel_grid, &cbasis, &vbasis, &conf_local, &vel_local, vvm, use_gpu
  );

  // (b) Rest-frame density: n = sqrt(M0^2 - M1^2) must recover n0.
  struct gkyl_array *n_rest = mkarr(use_gpu, cbasis.num_basis, conf_local_ext.volume);
  gkyl_dg_calc_sr_vars_n(sr_vars, M0, M1i, n_rest);
  struct gkyl_array *n_ho = gkyl_array_new(GKYL_DOUBLE, cbasis.num_basis, conf_local_ext.volume);
  gkyl_array_copy(n_ho, n_rest);
  double usq0 = 0.0;
  for (int d = 0; d < vdim; ++d) {
    usq0 += udrift[d] * udrift[d];
  }
  double GammaV0 = sqrt(1.0 + usq0);
  struct gkyl_range_iter citer;
  gkyl_range_iter_init(&citer, &conf_local);
  while (gkyl_range_iter_next(&citer)) {
    const double *nc = gkyl_array_cfetch(n_ho, gkyl_range_idx(&conf_local, citer.idx));
    TEST_CHECK(gkyl_compare_double(nc[0] / sqrt(2.0), N0, 1e-4));
    TEST_MSG(
      "n_rest p%d %s %s cell=%d: %.15e vs n0=%.15e (rel %.2e)", poly_order,
      use_tensor ? "tensor" : "ser", use_nonuniform ? "nonuni" : "uni", citer.idx[0],
      nc[0] / sqrt(2.0), N0, nc[0] / sqrt(2.0) / N0 - 1.0
    );
    for (int k = 1; k < cbasis.num_basis; ++k) {
      TEST_CHECK(fabs(nc[k]) < 1e-6); // constant moments => constant n.
    }
  }

  // Bulk four-velocity u_i = M1i/n by weak division.
  struct gkyl_array *u_i = mkarr(use_gpu, vdim * cbasis.num_basis, conf_local_ext.volume);
  gkyl_dg_bin_op_mem *div_mem =
    use_gpu ? gkyl_dg_bin_op_mem_cu_dev_new(conf_local.volume, cbasis.num_basis) :
              gkyl_dg_bin_op_mem_new(conf_local.volume, cbasis.num_basis);
  for (int d = 0; d < vdim; ++d)
#ifdef GKYL_HAVE_CUDA
    if (use_gpu) {
      gkyl_dg_div_op_range_cu(div_mem, &cbasis, d, u_i, d, M1i, 0, n_rest, &conf_local);
    } else {
      gkyl_dg_div_op_range(div_mem, &cbasis, d, u_i, d, M1i, 0, n_rest, &conf_local);
    }
#else
    gkyl_dg_div_op_range(div_mem, &cbasis, d, u_i, d, M1i, 0, n_rest, &conf_local);
#endif

  // (c) GammaV algebra: u_i_sq is the weak square of u_i and
  // GammaV_sq = 1 + sum_i u_i_sq must hold as an exact modal identity.
  struct gkyl_array *u_i_sq = mkarr(use_gpu, vdim * cbasis.num_basis, conf_local_ext.volume);
  struct gkyl_array *GammaV = mkarr(use_gpu, cbasis.num_basis, conf_local_ext.volume);
  struct gkyl_array *GammaV_sq = mkarr(use_gpu, cbasis.num_basis, conf_local_ext.volume);
  gkyl_dg_calc_sr_vars_GammaV(sr_vars, &conf_local, u_i, u_i_sq, GammaV, GammaV_sq);

  struct gkyl_array *u_i_sq_ho = gkyl_array_new(GKYL_DOUBLE, u_i_sq->ncomp, u_i_sq->size);
  struct gkyl_array *GammaV_ho = gkyl_array_new(GKYL_DOUBLE, GammaV->ncomp, GammaV->size);
  struct gkyl_array *GammaV_sq_ho = gkyl_array_new(GKYL_DOUBLE, GammaV_sq->ncomp, GammaV_sq->size);
  gkyl_array_copy(u_i_sq_ho, u_i_sq);
  gkyl_array_copy(GammaV_ho, GammaV);
  gkyl_array_copy(GammaV_sq_ho, GammaV_sq);

  gkyl_range_iter_init(&citer, &conf_local);
  while (gkyl_range_iter_next(&citer)) {
    long cloc = gkyl_range_idx(&conf_local, citer.idx);
    const double *usq = gkyl_array_cfetch(u_i_sq_ho, cloc);
    const double *gv = gkyl_array_cfetch(GammaV_ho, cloc);
    const double *gvsq = gkyl_array_cfetch(GammaV_sq_ho, cloc);
    for (int k = 0; k < cbasis.num_basis; ++k) {
      double expected = k == 0 ? sqrt(2.0) : 0.0; // the constant 1 in modal form (cdim=1)
      for (int d = 0; d < vdim; ++d) {
        expected += usq[d * cbasis.num_basis + k];
      }
      TEST_CHECK(gkyl_compare_double(gvsq[k], expected, 1e-12));
      TEST_MSG(
        "GammaV_sq cell=%d coeff=%d: %.15e vs 1+u_sq %.15e", citer.idx[0], k, gvsq[k], expected
      );
    }
    // GammaV itself: constant flow => cell value sqrt(1+|u|^2) up to the
    // accuracy of the recovered u.
    TEST_CHECK(gkyl_compare_double(gv[0] / sqrt(2.0), GammaV0, poly_order == 1 ? 5e-3 : 1e-4));
    TEST_MSG(
      "GammaV cell=%d: %.15e vs %.15e (rel %.2e)", citer.idx[0], gv[0] / sqrt(2.0), GammaV0,
      gv[0] / sqrt(2.0) / GammaV0 - 1.0
    );
  }

  // (d) Relativistic pressure: P = n0*T exactly for the Maxwell-Juttner.
  struct gkyl_array *pressure = mkarr(use_gpu, cbasis.num_basis, conf_local_ext.volume);
  gkyl_dg_calc_sr_vars_pressure(
    sr_vars, &conf_local, &phase_local, gamma, gamma_inv, u_i, u_i_sq, GammaV, GammaV_sq, Jf,
    pressure
  );
  struct gkyl_array *pressure_ho =
    gkyl_array_new(GKYL_DOUBLE, cbasis.num_basis, conf_local_ext.volume);
  gkyl_array_copy(pressure_ho, pressure);

  gkyl_range_iter_init(&citer, &conf_local);
  while (gkyl_range_iter_next(&citer)) {
    const double *pc = gkyl_array_cfetch(pressure_ho, gkyl_range_idx(&conf_local, citer.idx));
    TEST_CHECK(
      gkyl_compare_double(pc[0] / sqrt(2.0) / (N0 * TEMP), 1.0, poly_order == 1 ? 5e-2 : 2e-3)
    );
    TEST_MSG(
      "pressure p%d %s %s cell=%d: P=%.15e vs n0*T=%.15e (rel %.2e)", poly_order,
      use_tensor ? "tensor" : "ser", use_nonuniform ? "nonuni" : "uni", citer.idx[0],
      pc[0] / sqrt(2.0), N0 * TEMP, pc[0] / sqrt(2.0) / (N0 * TEMP) - 1.0
    );
  }

  gkyl_array_release(gamma);
  gkyl_array_release(gamma_inv);
  gkyl_array_release(gamma_ho);
  gkyl_array_release(gamma_inv_ho);
  gkyl_array_release(moms_ho);
  gkyl_array_release(moms);
  gkyl_array_release(Jf);
  gkyl_array_release(M0);
  gkyl_array_release(M1i);
  gkyl_array_release(n_rest);
  gkyl_array_release(n_ho);
  gkyl_array_release(u_i);
  gkyl_array_release(u_i_sq);
  gkyl_array_release(GammaV);
  gkyl_array_release(GammaV_sq);
  gkyl_array_release(u_i_sq_ho);
  gkyl_array_release(GammaV_ho);
  gkyl_array_release(GammaV_sq_ho);
  gkyl_array_release(pressure);
  gkyl_array_release(pressure_ho);
  gkyl_dg_bin_op_mem_release(div_mem);
  gkyl_dg_calc_sr_vars_release(sr_vars);
  gkyl_mom_calc_release(m0_calc);
  gkyl_mom_calc_release(m1_calc);
  gkyl_mom_type_release(m0_t);
  gkyl_mom_type_release(m1_t);
  gkyl_vlasov_lte_proj_on_basis_release(proj_lte);
  gkyl_vlasov_velocity_map_release(vvm);
}

// Exercise every supported dispatch row on a small grid, including nonzero
// matrix offsets, configuration ghosts, p3, and tensor-p1 hybrid pressure.
static void
check_sr_dispatch(int cdim, int vdim, int order, bool tensor, bool use_gpu)
{
  int pdim = cdim + vdim, cells[GKYL_MAX_DIM], ghost[GKYL_MAX_DIM] = {0};
  double lower[GKYL_MAX_DIM], upper[GKYL_MAX_DIM];
  for (int d = 0; d < pdim; ++d) {
    cells[d] = 2;
    ghost[d] = d < cdim ? 1 : 0;
    lower[d] = d < cdim ? 0.0 : -1.0;
    upper[d] = 1.0 + 0.1 * d;
  }
  struct gkyl_rect_grid grid, cgrid, vgrid;
  gkyl_rect_grid_init(&grid, pdim, lower, upper, cells);
  gkyl_rect_grid_init(&cgrid, cdim, lower, upper, cells);
  gkyl_rect_grid_init(&vgrid, vdim, lower + cdim, upper + cdim, cells + cdim);
  struct gkyl_range phase, phase_ext, conf, conf_ext, vel, vel_ext;
  gkyl_create_grid_ranges(&grid, ghost, &phase_ext, &phase);
  gkyl_create_grid_ranges(&cgrid, ghost, &conf_ext, &conf);
  gkyl_create_grid_ranges(&vgrid, ghost + cdim, &vel_ext, &vel);
  struct gkyl_basis cbasis, pbasis, vbasis;
  if (tensor) {
    gkyl_cart_modal_tensor(&cbasis, cdim, order);
    if (order == 1) {
      gkyl_cart_modal_hybrid(&pbasis, cdim, vdim);
      gkyl_cart_modal_tensor(&vbasis, vdim, 2);
    } else {
      gkyl_cart_modal_tensor(&pbasis, pdim, order);
      gkyl_cart_modal_tensor(&vbasis, vdim, order);
    }
  } else {
    gkyl_cart_modal_serendip(&cbasis, cdim, order);
    gkyl_cart_modal_serendip(&pbasis, pdim, order);
    gkyl_cart_modal_serendip(&vbasis, vdim, order);
  }
  struct gkyl_vlasov_velocity_map_inp map_in[GKYL_MAX_CDIM] = {0};
  for (int d = 0; d < vdim; ++d) {
    map_in[d].eval_vmap = eval_quad_vmap;
  }
  struct gkyl_vlasov_velocity_map *map =
    gkyl_vlasov_velocity_map_new(&vgrid, &vel, &vbasis, map_in, false, use_gpu);
  struct gkyl_vlasov_velocity_map *map_ho =
    gkyl_vlasov_velocity_map_new(&vgrid, &vel, &vbasis, map_in, false, false);
  struct gkyl_dg_calc_sr_vars *up =
    gkyl_dg_calc_sr_vars_new(&grid, &vgrid, &cbasis, &vbasis, &conf, &vel, map, use_gpu);
  struct gkyl_dg_calc_sr_vars *ref =
    gkyl_dg_calc_sr_vars_new(&grid, &vgrid, &cbasis, &vbasis, &conf, &vel, map_ho, false);

  // Inputs: M0, M1i, u_i, gamma, gamma_inv, f. Distinct modal data exercise
  // every pressure argument; constant flows give analytic n and GammaV.
  int nc = cbasis.num_basis;
  int comps[] = {nc, vdim * nc, vdim * nc, vbasis.num_basis, vbasis.num_basis, pbasis.num_basis};
  long sizes[] = {conf_ext.volume, conf_ext.volume, conf_ext.volume,
                  vel.volume,      vel.volume,      phase_ext.volume};
  struct gkyl_array *input[6], *input_ho[6];
  double norm = pow(sqrt(2.0), cdim);
  for (int field = 0; field < 6; ++field) {
    input_ho[field] = mkarr(false, comps[field], sizes[field]);
    input[field] = mkarr(use_gpu, comps[field], sizes[field]);
    for (long cell = 0; cell < sizes[field]; ++cell) {
      double *coeff = gkyl_array_fetch(input_ho[field], cell);
      if (field == 0) {
        coeff[0] = norm * (2.0 + 0.001 * cell);
      } else if (field < 3) {
        for (int d = 0; d < vdim; ++d) {
          coeff[d * nc] =
            norm * (0.1 / (d + 1) + 0.0001 * cell) * (field == 1 ? 2.0 + 0.001 * cell : 1.0);
        }
      } else {
        coeff[0] = field == 3 ? 2.5 : (field == 4 ? 0.7 : 1.3);
        for (int k = 1; k < comps[field]; ++k) {
          coeff[k] = 0.001 * (field + 1) / (k + 1 + cell);
        }
      }
    }
    gkyl_array_copy(input[field], input_ho[field]);
  }
  struct gkyl_array *out[5], *want[5];
  for (int field = 0; field < 5; ++field) {
    out[field] = mkarr(use_gpu, field == 1 ? vdim * nc : nc, conf_ext.volume);
    want[field] = mkarr(false, out[field]->ncomp, conf_ext.volume);
    gkyl_array_clear(want[field], 0.625);
    gkyl_array_copy(out[field], want[field]);
  }
  gkyl_dg_calc_sr_vars_n(up, input[0], input[1], out[0]);
  gkyl_dg_calc_sr_vars_n(ref, input_ho[0], input_ho[1], want[0]);
  gkyl_dg_calc_sr_vars_GammaV(up, &conf, input[2], out[1], out[2], out[3]);
  gkyl_dg_calc_sr_vars_GammaV(ref, &conf, input_ho[2], want[1], want[2], want[3]);
  gkyl_dg_calc_sr_vars_pressure(
    up, &conf, &phase, input[3], input[4], input[2], out[1], out[2], out[3], input[5], out[4]
  );
  gkyl_dg_calc_sr_vars_pressure(
    ref, &conf, &phase, input_ho[3], input_ho[4], input_ho[2], want[1], want[2], want[3],
    input_ho[5], want[4]
  );

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &conf);
  while (gkyl_range_iter_next(&iter)) {
    long cell = gkyl_range_idx(&conf, iter.idx);
    double speed_sq = 0.0;
    for (int d = 0; d < vdim; ++d) {
      speed_sq += pow(0.1 / (d + 1) + 0.0001 * cell, 2);
    }
    const double *density = gkyl_array_cfetch(want[0], cell);
    const double *lorentz = gkyl_array_cfetch(want[2], cell);
    TEST_CHECK(
      gkyl_compare_double(density[0], norm * (2.0 + 0.001 * cell) * sqrt(1.0 - speed_sq), 1e-12)
    );
    TEST_CHECK(gkyl_compare_double(lorentz[0], norm * sqrt(1.0 + speed_sq), 1e-12));
  }
  for (int field = 0; field < 5; ++field) {
    struct gkyl_array *got = mkarr(false, out[field]->ncomp, out[field]->size);
    gkyl_array_copy(got, out[field]);
    for (long cell = 0; cell < conf_ext.volume; ++cell) {
      const double *expected = gkyl_array_cfetch(want[field], cell);
      const double *actual = gkyl_array_cfetch(got, cell);
      double scale = 1.0;
      for (int k = 0; k < got->ncomp; ++k) {
        scale = fmax(scale, fabs(expected[k]));
      }
      for (int k = 0; k < got->ncomp; ++k) {
        TEST_CHECK(fabs(actual[k] - expected[k]) <= 1e-12 * scale);
        TEST_MSG(
          "%dx%dv p%d tensor=%d GPU=%d field=%d cell=%ld mode=%d: %.17g != %.17g", cdim, vdim,
          order, tensor, use_gpu, field, cell, k, actual[k], expected[k]
        );
      }
    }
    gkyl_array_release(got);
    gkyl_array_release(out[field]);
    gkyl_array_release(want[field]);
  }
  for (int field = 0; field < 6; ++field) {
    gkyl_array_release(input[field]);
    gkyl_array_release(input_ho[field]);
  }
  gkyl_dg_calc_sr_vars_release(up);
  gkyl_dg_calc_sr_vars_release(ref);
  gkyl_vlasov_velocity_map_release(map);
  gkyl_vlasov_velocity_map_release(map_ho);
}

static void
test_sr_dispatch(bool use_gpu)
{
  const int shapes[][3] = {{1, 1, 3}, {1, 2, 2}, {1, 3, 2}, {2, 1, 3},
                           {2, 2, 2}, {2, 3, 2}, {3, 3, 1}};
  for (int shape = 0; shape < 7; ++shape) {
    for (int tensor = 0; tensor < 2; ++tensor) {
      for (int order = 1; order <= shapes[shape][2]; ++order) {
#ifndef GKYL_BUILD_VLASOV_TEN_2X3V_P2
        if (tensor && shapes[shape][0] == 2 && shapes[shape][1] == 3 && order == 2) {
          continue;
        }
#endif
        check_sr_dispatch(shapes[shape][0], shapes[shape][1], order, tensor, use_gpu);
      }
    }
  }
}

static void
t_sr_dispatch_ho(void)
{
  test_sr_dispatch(false);
}
#ifdef GKYL_HAVE_CUDA
static void
t_sr_dispatch_dev(void)
{
  test_sr_dispatch(true);
}
#endif

// Full scan: {1v,2v,3v} x {ser p1, ser p2, tensor p2} x {uniform, nonuniform}
// x {CPU, GPU}. Tensor p1 is covered above with hybrid phase-space data.
// Uniform 3v is skipped: it needs 64^3 velocity cells to resolve the
// Maxwell-Juttner that the quadratic map handles at 32^3.
static void
t_sr_1x1v_ser_p1_uni(void)
{
  test_sr_vars(1, 1, false, false, false);
}
static void
t_sr_1x1v_ser_p1_non(void)
{
  test_sr_vars(1, 1, false, true, false);
}
static void
t_sr_1x1v_ser_p2_uni(void)
{
  test_sr_vars(1, 2, false, false, false);
}
static void
t_sr_1x1v_ser_p2_non(void)
{
  test_sr_vars(1, 2, false, true, false);
}
static void
t_sr_1x1v_ten_p2_uni(void)
{
  test_sr_vars(1, 2, true, false, false);
}
static void
t_sr_1x1v_ten_p2_non(void)
{
  test_sr_vars(1, 2, true, true, false);
}
static void
t_sr_1x2v_ser_p1_uni(void)
{
  test_sr_vars(2, 1, false, false, false);
}
static void
t_sr_1x2v_ser_p1_non(void)
{
  test_sr_vars(2, 1, false, true, false);
}
static void
t_sr_1x2v_ser_p2_uni(void)
{
  test_sr_vars(2, 2, false, false, false);
}
static void
t_sr_1x2v_ser_p2_non(void)
{
  test_sr_vars(2, 2, false, true, false);
}
static void
t_sr_1x2v_ten_p2_uni(void)
{
  test_sr_vars(2, 2, true, false, false);
}
static void
t_sr_1x2v_ten_p2_non(void)
{
  test_sr_vars(2, 2, true, true, false);
}
static void
t_sr_1x3v_ser_p1_non(void)
{
  test_sr_vars(3, 1, false, true, false);
}
static void
t_sr_1x3v_ser_p2_non(void)
{
  test_sr_vars(3, 2, false, true, false);
}
static void
t_sr_1x3v_ten_p2_non(void)
{
  test_sr_vars(3, 2, true, true, false);
}
#ifdef GKYL_HAVE_CUDA
static void
t_sr_1x1v_ser_p1_uni_gpu(void)
{
  test_sr_vars(1, 1, false, false, true);
}
static void
t_sr_1x1v_ser_p1_non_gpu(void)
{
  test_sr_vars(1, 1, false, true, true);
}
static void
t_sr_1x1v_ser_p2_uni_gpu(void)
{
  test_sr_vars(1, 2, false, false, true);
}
static void
t_sr_1x1v_ser_p2_non_gpu(void)
{
  test_sr_vars(1, 2, false, true, true);
}
static void
t_sr_1x1v_ten_p2_uni_gpu(void)
{
  test_sr_vars(1, 2, true, false, true);
}
static void
t_sr_1x1v_ten_p2_non_gpu(void)
{
  test_sr_vars(1, 2, true, true, true);
}
static void
t_sr_1x2v_ser_p1_uni_gpu(void)
{
  test_sr_vars(2, 1, false, false, true);
}
static void
t_sr_1x2v_ser_p1_non_gpu(void)
{
  test_sr_vars(2, 1, false, true, true);
}
static void
t_sr_1x2v_ser_p2_uni_gpu(void)
{
  test_sr_vars(2, 2, false, false, true);
}
static void
t_sr_1x2v_ser_p2_non_gpu(void)
{
  test_sr_vars(2, 2, false, true, true);
}
static void
t_sr_1x2v_ten_p2_uni_gpu(void)
{
  test_sr_vars(2, 2, true, false, true);
}
static void
t_sr_1x2v_ten_p2_non_gpu(void)
{
  test_sr_vars(2, 2, true, true, true);
}
static void
t_sr_1x3v_ser_p1_non_gpu(void)
{
  test_sr_vars(3, 1, false, true, true);
}
static void
t_sr_1x3v_ser_p2_non_gpu(void)
{
  test_sr_vars(3, 2, false, true, true);
}
static void
t_sr_1x3v_ten_p2_non_gpu(void)
{
  test_sr_vars(3, 2, true, true, true);
}

static double
sr_fast_rel_l2(const struct gkyl_array *a, const struct gkyl_array *b, const struct gkyl_range *r)
{
  double num = 0.0, den = 0.0;
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, r);
  while (gkyl_range_iter_next(&it)) {
    long loc = gkyl_range_idx(r, it.idx);
    const double *pa = gkyl_array_cfetch(a, loc), *pb = gkyl_array_cfetch(b, loc);
    for (size_t k = 0; k < a->ncomp; ++k) {
      double d = pa[k] - pb[k];
      num += d * d;
      den += pb[k] * pb[k];
    }
  }
  return den > 0.0 ? sqrt(num / den) : sqrt(num);
}

static void
test_dg_calc_sr_vars_fast_dev(void)
{
  const enum gkyl_basis_type ser = GKYL_BASIS_MODAL_SERENDIPITY;
  TEST_CHECK(gkyl_dg_calc_sr_vars_has_fast_cu(ser, 1, 1, 1));
  TEST_CHECK(gkyl_dg_calc_sr_vars_has_fast_cu(ser, 2, 3, 2));
  TEST_CHECK(gkyl_dg_calc_sr_vars_has_fast_cu(ser, 3, 3, 1));
  TEST_CHECK(!gkyl_dg_calc_sr_vars_has_fast_cu(ser, 3, 3, 2));

  const int cases[3][3] = {{1, 1, 2}, {2, 3, 2}, {3, 3, 1}};
  for (int t = 0; t < 3; ++t) {
    int cdim = cases[t][0], vdim = cases[t][1], poly = cases[t][2];
    double lo[6] = {0}, hi[6] = {0};
    int cells[6] = {2, 2, 2, 2, 2, 2}, gh[6] = {0}, cgh[3] = {1, 1, 1}, vgh[3] = {0};
    for (int d = 0; d < cdim + vdim; ++d) {
      lo[d] = d < cdim ? 0.1 : -1.0;
      hi[d] = d < cdim ? 0.4 : 1.0;
      gh[d] = d < cdim ? 1 : 0;
    }
    struct gkyl_rect_grid pgrid, cgrid, vgrid;
    gkyl_rect_grid_init(&pgrid, cdim + vdim, lo, hi, cells);
    gkyl_rect_grid_init(&cgrid, cdim, lo, hi, cells);
    gkyl_rect_grid_init(&vgrid, vdim, lo + cdim, hi + cdim, cells + cdim);
    struct gkyl_range pr, pr_e, cr, cr_e, vr, vr_e;
    gkyl_create_grid_ranges(&pgrid, gh, &pr_e, &pr);
    gkyl_create_grid_ranges(&cgrid, cgh, &cr_e, &cr);
    gkyl_create_grid_ranges(&vgrid, vgh, &vr_e, &vr);
    struct gkyl_basis cb, vb, pb;
    gkyl_cart_modal_serendip(&cb, cdim, poly);
    gkyl_cart_modal_serendip(&vb, vdim, poly);
    gkyl_cart_modal_serendip(&pb, cdim + vdim, poly);

    struct gkyl_vlasov_velocity_map_inp vinp[GKYL_MAX_CDIM] = {0};
    struct gkyl_vlasov_velocity_map *vm_h =
      gkyl_vlasov_velocity_map_new(&vgrid, &vr, &vb, vinp, false, false);
    struct gkyl_vlasov_velocity_map *vm_d =
      gkyl_vlasov_velocity_map_new(&vgrid, &vr, &vb, vinp, false, true);
    struct gkyl_dg_calc_sr_vars *uph =
      gkyl_dg_calc_sr_vars_new(&pgrid, &vgrid, &cb, &vb, &cr, &vr, vm_h, false);
    struct gkyl_dg_calc_sr_vars *upd =
      gkyl_dg_calc_sr_vars_new(&pgrid, &vgrid, &cb, &vb, &cr, &vr, vm_d, true);

    long nb = cb.num_basis, vol = cr_e.volume;
    struct gkyl_array *m0h = mkarr(false, nb, vol), *m1h = mkarr(false, vdim * nb, vol);
    struct gkyl_array *nh = mkarr(false, nb, vol), *uh = mkarr(false, vdim * nb, vol);
    struct gkyl_array *usqh = mkarr(false, vdim * nb, vol), *gvh = mkarr(false, nb, vol);
    struct gkyl_array *gvsqh = mkarr(false, nb, vol), *ph = mkarr(false, nb, vol);
    struct gkyl_array *gamh = mkarr(false, vb.num_basis, vr_e.volume);
    struct gkyl_array *gamih = mkarr(false, vb.num_basis, vr_e.volume);
    struct gkyl_array *fh = mkarr(false, pb.num_basis, pr_e.volume);
    for (size_t i = 0; i < m0h->size * m0h->ncomp; ++i) {
      ((double *)m0h->data)[i] = 1.0 + 0.05 * sin(0.2 * (double)(i + 1));
    }
    for (size_t i = 0; i < m1h->size * m1h->ncomp; ++i) {
      ((double *)m1h->data)[i] = 0.1 + 0.02 * cos(0.3 * (double)(i + 1));
      ((double *)uh->data)[i] = 0.1 + 0.02 * sin(0.25 * (double)(i + 1));
    }
    for (size_t i = 0; i < gamh->size * gamh->ncomp; ++i) {
      ((double *)gamh->data)[i] = 1.0 + 0.04 * sin(0.1 * (double)(i + 1));
      ((double *)gamih->data)[i] = 1.0 + 0.03 * cos(0.1 * (double)(i + 1));
    }
    for (size_t i = 0; i < fh->size * fh->ncomp; ++i) {
      ((double *)fh->data)[i] = 0.2 + 0.03 * sin(0.15 * (double)(i + 1));
    }
    struct gkyl_array *m0d = gkyl_array_copy(mkarr(true, nb, vol), m0h);
    struct gkyl_array *m1d = gkyl_array_copy(mkarr(true, vdim * nb, vol), m1h);
    struct gkyl_array *nd = mkarr(true, nb, vol);
    struct gkyl_array *ud = gkyl_array_copy(mkarr(true, vdim * nb, vol), uh);
    struct gkyl_array *usqd = mkarr(true, vdim * nb, vol), *gvd = mkarr(true, nb, vol);
    struct gkyl_array *gvsqd = mkarr(true, nb, vol), *pd = mkarr(true, nb, vol);
    struct gkyl_array *gamd = gkyl_array_copy(mkarr(true, vb.num_basis, vr_e.volume), gamh);
    struct gkyl_array *gamid = gkyl_array_copy(mkarr(true, vb.num_basis, vr_e.volume), gamih);
    struct gkyl_array *fd = gkyl_array_copy(mkarr(true, pb.num_basis, pr_e.volume), fh);

    gkyl_dg_calc_sr_vars_n(uph, m0h, m1h, nh);
    gkyl_dg_calc_sr_vars_n(upd, m0d, m1d, nd);
    gkyl_dg_calc_sr_vars_GammaV(uph, &cr, uh, usqh, gvh, gvsqh);
    gkyl_dg_calc_sr_vars_GammaV(upd, &cr, ud, usqd, gvd, gvsqd);
    gkyl_dg_calc_sr_vars_pressure(uph, &cr, &pr, gamh, gamih, uh, usqh, gvh, gvsqh, fh, ph);
    gkyl_dg_calc_sr_vars_pressure(upd, &cr, &pr, gamd, gamid, ud, usqd, gvd, gvsqd, fd, pd);

    struct gkyl_array *ng = gkyl_array_copy(mkarr(false, nb, vol), nd);
    struct gkyl_array *gvg = gkyl_array_copy(mkarr(false, nb, vol), gvsqd);
    struct gkyl_array *pg = gkyl_array_copy(mkarr(false, nb, vol), pd);
    TEST_CHECK(sr_fast_rel_l2(ng, nh, &cr) < 1e-12);
    TEST_CHECK(sr_fast_rel_l2(gvg, gvsqh, &cr) < 1e-12);
    TEST_CHECK(sr_fast_rel_l2(pg, ph, &cr) < 1e-12);

    gkyl_dg_calc_sr_vars_release(upd);
    gkyl_dg_calc_sr_vars_release(uph);
    gkyl_vlasov_velocity_map_release(vm_d);
    gkyl_vlasov_velocity_map_release(vm_h);
    struct gkyl_array *all[] = {m0h,   m1h,  nh,    uh,  usqh, gvh, gvsqh, ph,  gamh,
                                gamih, fh,   m0d,   m1d, nd,   ud,  usqd,  gvd, gvsqd,
                                pd,    gamd, gamid, fd,  ng,   gvg, pg};
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); ++i) {
      gkyl_array_release(all[i]);
    }
  }
}
#endif

TEST_LIST = {
  {"sr_vars_dispatch_all", t_sr_dispatch_ho},
#ifdef GKYL_HAVE_CUDA
  {"sr_vars_dispatch_all_gpu", t_sr_dispatch_dev},
#endif
  {"sr_vars_1x1v_ser_p1_uniform", t_sr_1x1v_ser_p1_uni},
  {"sr_vars_1x1v_ser_p1_nonuniform", t_sr_1x1v_ser_p1_non},
  {"sr_vars_1x1v_ser_p2_uniform", t_sr_1x1v_ser_p2_uni},
  {"sr_vars_1x1v_ser_p2_nonuniform", t_sr_1x1v_ser_p2_non},
  {"sr_vars_1x1v_tensor_p2_uniform", t_sr_1x1v_ten_p2_uni},
  {"sr_vars_1x1v_tensor_p2_nonuniform", t_sr_1x1v_ten_p2_non},
  {"sr_vars_1x2v_ser_p1_uniform", t_sr_1x2v_ser_p1_uni},
  {"sr_vars_1x2v_ser_p1_nonuniform", t_sr_1x2v_ser_p1_non},
  {"sr_vars_1x2v_ser_p2_uniform", t_sr_1x2v_ser_p2_uni},
  {"sr_vars_1x2v_ser_p2_nonuniform", t_sr_1x2v_ser_p2_non},
  {"sr_vars_1x2v_tensor_p2_uniform", t_sr_1x2v_ten_p2_uni},
  {"sr_vars_1x2v_tensor_p2_nonuniform", t_sr_1x2v_ten_p2_non},
  {"sr_vars_1x3v_ser_p1_nonuniform", t_sr_1x3v_ser_p1_non},
  {"sr_vars_1x3v_ser_p2_nonuniform", t_sr_1x3v_ser_p2_non},
  {"sr_vars_1x3v_tensor_p2_nonuniform", t_sr_1x3v_ten_p2_non},
#ifdef GKYL_HAVE_CUDA
  {"sr_vars_1x1v_ser_p1_uniform_gpu", t_sr_1x1v_ser_p1_uni_gpu},
  {"sr_vars_1x1v_ser_p1_nonuniform_gpu", t_sr_1x1v_ser_p1_non_gpu},
  {"sr_vars_1x1v_ser_p2_uniform_gpu", t_sr_1x1v_ser_p2_uni_gpu},
  {"sr_vars_1x1v_ser_p2_nonuniform_gpu", t_sr_1x1v_ser_p2_non_gpu},
  {"sr_vars_1x1v_tensor_p2_uniform_gpu", t_sr_1x1v_ten_p2_uni_gpu},
  {"sr_vars_1x1v_tensor_p2_nonuniform_gpu", t_sr_1x1v_ten_p2_non_gpu},
  {"sr_vars_1x2v_ser_p1_uniform_gpu", t_sr_1x2v_ser_p1_uni_gpu},
  {"sr_vars_1x2v_ser_p1_nonuniform_gpu", t_sr_1x2v_ser_p1_non_gpu},
  {"sr_vars_1x2v_ser_p2_uniform_gpu", t_sr_1x2v_ser_p2_uni_gpu},
  {"sr_vars_1x2v_ser_p2_nonuniform_gpu", t_sr_1x2v_ser_p2_non_gpu},
  {"sr_vars_1x2v_tensor_p2_uniform_gpu", t_sr_1x2v_ten_p2_uni_gpu},
  {"sr_vars_1x2v_tensor_p2_nonuniform_gpu", t_sr_1x2v_ten_p2_non_gpu},
  {"sr_vars_1x3v_ser_p1_nonuniform_gpu", t_sr_1x3v_ser_p1_non_gpu},
  {"sr_vars_1x3v_ser_p2_nonuniform_gpu", t_sr_1x3v_ser_p2_non_gpu},
  {"sr_vars_1x3v_tensor_p2_nonuniform_gpu", t_sr_1x3v_ten_p2_non_gpu},
  {"dg_calc_sr_vars_fast_dev", test_dg_calc_sr_vars_fast_dev},
#endif
  {NULL, NULL}
};
