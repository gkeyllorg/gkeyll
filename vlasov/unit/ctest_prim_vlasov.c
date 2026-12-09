// A test of calculation of moments of a distribution function.
//
#include <acutest.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#include <gkyl_array_rio.h>
#include <gkyl_array_ops.h>
#include <gkyl_dg_vlasov_calc_hamil.h>
#include <gkyl_mom_calc_bcorr.h>
#include <gkyl_mom_calc.h>
#include <gkyl_mom_vlasov.h>
#include <gkyl_prim_lbo_calc.h>
#include <gkyl_prim_lbo_calc_priv.h>
#include <gkyl_prim_lbo_cross_calc.h>
#include <gkyl_prim_lbo_cross_calc_priv.h>
#include <gkyl_prim_lbo_type.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>

static inline double
maxwellian1D(double n, double vx, double ux, double vth)
{
  double v2 = (vx - ux) * (vx - ux);
  return n / sqrt(2 * M_PI * vth * vth) * exp(-v2 / (2 * vth * vth));
}

static inline double
maxwellian2D(double n, double vx, double vy, double ux, double uy, double vth)
{
  double v2 = (vx - ux) * (vx - ux) + (vy - uy) * (vy - uy);
  return n / (2 * M_PI * vth * vth) * exp(-v2 / (2 * vth * vth));
}

void
evalDistFunc1x1v(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0], vx = xn[1];

  fout[0] = maxwellian1D(1.0, vx, 0.0, 1.0);
}

void
evalDistFunc1x2v(double t, const double *GKYL_RESTRICT xn, double *GKYL_RESTRICT fout, void *ctx)
{
  double x = xn[0], vx = xn[1], vy = xn[2];

  fout[0] = maxwellian2D(1.0, vx, vy, 0.0, 0.0, 1.0);
}

void
nu_prof_1x1v(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  double vx = xn[1];
  fout[0] = 1.0;
}

void
nu_prof_1x2v(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  double vx = xn[1];
  double vy = xn[2];
  fout[0] = 1.0;
}

// allocate array (filled with zeros)
static struct gkyl_array *
mkarr(long nc, long size)
{
  struct gkyl_array *a = gkyl_array_new(GKYL_DOUBLE, nc, size);
  return a;
}
// allocate cu_dev array
static struct gkyl_array *
mkarr_cu(long nc, long size)
{
  struct gkyl_array *a = gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, size);
  return a;
}

struct skin_ghost_ranges {
  struct gkyl_range lower_skin[GKYL_MAX_DIM];
  struct gkyl_range lower_ghost[GKYL_MAX_DIM];

  struct gkyl_range upper_skin[GKYL_MAX_DIM];
  struct gkyl_range upper_ghost[GKYL_MAX_DIM];
};

// Create ghost and skin sub-ranges given a parent range
static void
skin_ghost_ranges_init(
  struct skin_ghost_ranges *sgr, const struct gkyl_range *parent, const int *ghost
)
{
  int ndim = parent->ndim;

  for (int d = 0; d < ndim; ++d) {
    gkyl_skin_ghost_ranges(
      &sgr->lower_skin[d], &sgr->lower_ghost[d], d, GKYL_LOWER_EDGE, parent, ghost
    );
    gkyl_skin_ghost_ranges(
      &sgr->upper_skin[d], &sgr->upper_ghost[d], d, GKYL_UPPER_EDGE, parent, ghost
    );
  }
}

void
test_func(
  int cdim, int vdim, int poly_order, evalf_t evalDistFunc, double f_check[], double vf_check[],
  double u_check[], double vth_check[], double ucross_check[], double vthcross_check[]
)
{
  int pdim = cdim + vdim;
  double lower[GKYL_MAX_DIM], upper[GKYL_MAX_DIM], confLower[GKYL_MAX_DIM], confUpper[GKYL_MAX_DIM];
  double velLower[GKYL_MAX_DIM], velUpper[GKYL_MAX_DIM];
  int cells[GKYL_MAX_DIM], confCells[GKYL_MAX_DIM], velCells[GKYL_MAX_DIM];

  double v_bounds[2 * vdim];

  for (int i = 0; i < pdim; ++i) {
    if (i < cdim) {
      cells[i] = 4;
      lower[i] = 0.0;
      upper[i] = 1.0;
      confLower[i] = lower[i];
      confUpper[i] = upper[i];
      confCells[i] = cells[i];
    } else {
      cells[i] = 24;
      lower[i] = -2.0;
      upper[i] = 2.0;
      v_bounds[i - cdim] = lower[i];
      v_bounds[i - cdim + vdim] = upper[i];
      velLower[i - cdim] = lower[i];
      velUpper[i - cdim] = upper[i];
      velCells[i - cdim] = cells[i];
    }
  }

  // grids
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, pdim, lower, upper, cells);
  struct gkyl_rect_grid confGrid;
  gkyl_rect_grid_init(&confGrid, cdim, confLower, confUpper, confCells);
  struct gkyl_rect_grid vel_grid;
  gkyl_rect_grid_init(&vel_grid, vdim, velLower, velUpper, velCells);

  // basis functions
  struct gkyl_basis basis, confBasis, velBasis;
  gkyl_cart_modal_serendip(&basis, pdim, poly_order);
  gkyl_cart_modal_serendip(&velBasis, vdim, poly_order);
  gkyl_cart_modal_serendip(&confBasis, cdim, poly_order);

  int confGhost[] = {0};
  struct gkyl_range confLocal, confLocal_ext; // local, local-ext conf-space ranges
  gkyl_create_grid_ranges(&confGrid, confGhost, &confLocal_ext, &confLocal);
  struct skin_ghost_ranges confSkin_ghost; // conf-space skin/ghost
  skin_ghost_ranges_init(&confSkin_ghost, &confLocal_ext, confGhost);

  int velGhost[] = {0, 0, 0};
  struct gkyl_range velLocal, velLocal_ext;
  gkyl_create_grid_ranges(&vel_grid, velGhost, &velLocal_ext, &velLocal);

  int ghost[GKYL_MAX_DIM];
  for (int i = 0; i < pdim; ++i) {
    if (i < cdim) {
      ghost[i] = confGhost[i];
    } else {
      ghost[i] = 0;
    }
  }
  struct gkyl_range local, local_ext; // local, local-ext phase-space ranges
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);
  struct skin_ghost_ranges skin_ghost; // phase-space skin/ghost
  skin_ghost_ranges_init(&skin_ghost, &local_ext, ghost);

  // projection updater for dist-function
  gkyl_proj_on_basis *projDistf =
    gkyl_proj_on_basis_new(&grid, &basis, poly_order + 1, 1, evalDistFunc, NULL);

  // create distribution function array
  struct gkyl_array *distf;
  distf = mkarr(basis.num_basis, local_ext.volume);

  // project distribution function on basis
  gkyl_proj_on_basis_advance(projDistf, 0.0, &local, distf);

  // projection updater for collision frequency
  gkyl_proj_on_basis *projNu;
  if (cdim == 1 && vdim == 1) {
    projNu = gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, 1, nu_prof_1x1v, NULL);
  } else if (cdim == 1 && vdim == 2) {
    projNu = gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, 1, nu_prof_1x2v, NULL);
  }

  // create collision frequency array
  struct gkyl_array *nu;
  nu = mkarr(confBasis.num_basis, confLocal_ext.volume);

  // project collision frequency on basis
  gkyl_proj_on_basis_advance(projNu, 0.0, &confLocal_ext, nu);

  // build hamil and gamma_inv
  struct gkyl_array *hamil = mkarr(velBasis.num_basis, velLocal.volume);
  struct gkyl_array *gamma_inv = mkarr(velBasis.num_basis, velLocal.volume);
  // Identity velocity map: used to build the Hamiltonian and by the moment/LTE updaters.
  struct gkyl_vlasov_velocity_map_inp inp_vmap[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map *vel_map =
    gkyl_vlasov_velocity_map_new(&vel_grid, &velLocal, &velBasis, inp_vmap, false, false);
  gkyl_dg_vlasov_calc_hamil(
    &vel_grid, &velBasis, &velLocal, GKYL_MODEL_DEFAULT, vel_map, hamil, gamma_inv, false
  );

  struct gkyl_mom_vlasov_inp inp_mom = {
    .conf_basis = &confBasis,
    .phase_basis = &basis,
    .vel_range = &velLocal,
    .hamil_range = &velLocal,
    .hamil = hamil,
    .model_id = GKYL_MODEL_DEFAULT,
    .hamil_id = gkyl_hamil_id_from_model_id(GKYL_MODEL_DEFAULT),
    .mom_type = GKYL_F_MOMENT_M0M1M2,
    .use_gpu = false,
    .vel_map = vel_map,
  };

  struct gkyl_mom_type *vm_moms_t = gkyl_mom_vlasov_inew(&inp_mom);
  gkyl_mom_calc *moms_calc = gkyl_mom_calc_new(&grid, vm_moms_t, false);

  // create moment arrays
  struct gkyl_array *moms;
  moms = mkarr(confBasis.num_basis * (vdim + 2), confLocal_ext.volume);

  // compute the moments
  gkyl_mom_calc_advance(moms_calc, &local, &confLocal, distf, moms);

  gkyl_mom_calc_bcorr *bcorr_calc =
    gkyl_mom_calc_bcorr_lbo_vlasov_new(&grid, &confBasis, &basis, v_bounds, false);

  // create moment arrays
  struct gkyl_array *boundary_corrections;
  boundary_corrections = mkarr((vdim + 1) * confBasis.num_basis, confLocal_ext.volume);

  // compute the moment corrections
  gkyl_mom_calc_bcorr_advance(bcorr_calc, &local, &confLocal, distf, boundary_corrections);

  // Check boundary corrections of momentum and energy.
  // 1-indexed for interfacing with G2 Lua layer
  for (unsigned int i = 1; i < cells[0] + 1; ++i) {
    int cidx[] = {i};
    long linc = gkyl_range_idx(&confLocal, cidx);
    double *fptr = gkyl_array_fetch(boundary_corrections, linc);
    for (unsigned int k = 0; k < confBasis.num_basis; ++k) {
      TEST_CHECK(gkyl_compare(f_check[k], fptr[k], 1e-12));
      TEST_CHECK(gkyl_compare(vf_check[k], fptr[k + vdim * confBasis.num_basis], 1e-12));
    }
  }

  gkyl_prim_lbo_calc *primcalc =
    gkyl_prim_lbo_vlasov_calc_new(&grid, &confBasis, &basis, &confLocal, false);
  gkyl_prim_lbo_cross_calc *crossprimcalc =
    gkyl_prim_lbo_vlasov_cross_calc_new(&grid, &confBasis, &basis, &confLocal, false);

  const struct gkyl_prim_lbo_type *prim = gkyl_prim_lbo_calc_get_prim(primcalc);

  TEST_CHECK(prim->cdim == cdim);
  TEST_CHECK(prim->pdim == pdim);
  TEST_CHECK(prim->poly_order == poly_order);
  TEST_CHECK(prim->num_config == confBasis.num_basis);
  TEST_CHECK(prim->num_phase == basis.num_basis);

  // create moment arrays
  struct gkyl_array *u, *vth, *prim_moms;
  u = mkarr(vdim * confBasis.num_basis, confLocal_ext.volume);
  vth = mkarr(confBasis.num_basis, confLocal_ext.volume);
  prim_moms = mkarr((vdim + 1) * confBasis.num_basis, confLocal_ext.volume);

  // compute the moment corrections
  gkyl_prim_lbo_calc_advance(primcalc, &confLocal, moms, boundary_corrections, nu, prim_moms);

  gkyl_array_set_offset(u, 1., prim_moms, 0);
  gkyl_array_set_offset(vth, 1., prim_moms, vdim * confBasis.num_basis);

  // Check u
  // 1-indexed for interfacing with G2 Lua layer
  for (unsigned int i = 1; i < cells[0] + 1; ++i) {
    int cidx[] = {i};
    long linc = gkyl_range_idx(&confLocal, cidx);
    double *uptr = gkyl_array_fetch(u, linc);
    for (unsigned int k = 0; k < confBasis.num_basis; ++k) {
      TEST_CHECK(gkyl_compare(u_check[k], uptr[k], 1e-12));
      TEST_MSG("Expected: %.13e in cell (%d)", u_check[k], i);
      TEST_MSG("Produced: %.13e", uptr[k]);
    }
  }

  // Check vtSq.
  // 1-indexed for interfacing with G2 Lua layer
  for (unsigned int i = 1; i < cells[0] + 1; ++i) {
    int cidx[] = {i};
    long linc = gkyl_range_idx(&confLocal, cidx);
    double *vthptr = gkyl_array_fetch(vth, linc);
    for (unsigned int k = 0; k < confBasis.num_basis; ++k) {
      TEST_CHECK(gkyl_compare(vth_check[k], vthptr[k], 1e-12));
      TEST_MSG("Expected: %.13e in cell (%d)", vth_check[k], i);
      TEST_MSG("Produced: %.13e", vthptr[k]);
    }
  }

  struct gkyl_array *u_out = mkarr(vdim * confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *vtsq_out = mkarr(confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *prim_moms_out = mkarr((vdim + 1) * confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *greene = mkarr(confBasis.num_basis, confLocal_ext.volume);
  gkyl_array_clear(greene, 1.0);
  struct gkyl_array *cross_prim_moms = prim_moms;
  double self_m = 1.;
  double cross_m = self_m;

  // MF 2022/09/13: the second moms here should be cross_moms, but we pass moms
  // for simplicity in this (infrastructure) test.
  gkyl_prim_lbo_cross_calc_advance(
    crossprimcalc, &confLocal, greene, self_m, moms, prim_moms, cross_m, moms, cross_prim_moms,
    boundary_corrections, nu, prim_moms_out
  );

  gkyl_array_set_offset(u_out, 1., prim_moms_out, 0);
  gkyl_array_set_offset(vtsq_out, 1., prim_moms_out, vdim * confBasis.num_basis);

  // Check cross u
  // 1-indexed for interfacing with G2 Lua layer
  for (unsigned int i = 1; i < cells[0] + 1; ++i) {
    int cidx[] = {i};
    long linc = gkyl_range_idx(&confLocal, cidx);
    double *uptr = gkyl_array_fetch(u_out, linc);
    for (unsigned int k = 0; k < confBasis.num_basis; ++k) {
      TEST_CHECK(gkyl_compare(ucross_check[k], uptr[k], 1e-12));
      TEST_MSG("Expected: %.13e in cell (%d)", ucross_check[k], i);
      TEST_MSG("Produced: %.13e", uptr[k]);
    }
  }

  // Check cross vtsq
  // 1-indexed for interfacing with G2 Lua layer
  for (unsigned int i = 1; i < cells[0] + 1; ++i) {
    int cidx[] = {i};
    long linc = gkyl_range_idx(&confLocal, cidx);
    double *vthptr = gkyl_array_fetch(vtsq_out, linc);
    for (unsigned int k = 0; k < confBasis.num_basis; ++k) {
      TEST_CHECK(gkyl_compare(vthcross_check[k], vthptr[k], 1e-12));
      TEST_MSG("Expected: %.13e in cell (%d)", vthcross_check[k], i);
      TEST_MSG("Produced: %.13e", vthptr[k]);
    }
  }

  gkyl_array_release(moms);
  gkyl_mom_calc_release(moms_calc);
  gkyl_mom_type_release(vm_moms_t);

  gkyl_array_release(boundary_corrections);
  gkyl_mom_calc_bcorr_release(bcorr_calc);

  gkyl_proj_on_basis_release(projDistf);
  gkyl_array_release(distf);

  gkyl_proj_on_basis_release(projNu);
  gkyl_array_release(nu);

  gkyl_array_release(u);
  gkyl_array_release(vth);
  gkyl_array_release(prim_moms);
  gkyl_prim_lbo_calc_release(primcalc);

  gkyl_array_release(u_out);
  gkyl_array_release(vtsq_out);
  gkyl_array_release(prim_moms_out);
  gkyl_array_release(greene);
  gkyl_prim_lbo_cross_calc_release(crossprimcalc);
  gkyl_vlasov_velocity_map_release(vel_map);
}

#ifdef GKYL_HAVE_CUDA
void
test_func_cu(
  int cdim, int vdim, int poly_order, evalf_t evalDistFunc, double f_check[], double vf_check[],
  double u_check[], double vth_check[], double ucross_check[], double vthcross_check[]
)
{
  int pdim = cdim + vdim;
  double lower[GKYL_MAX_DIM], upper[GKYL_MAX_DIM], confLower[GKYL_MAX_DIM], confUpper[GKYL_MAX_DIM];
  double velLower[GKYL_MAX_DIM], velUpper[GKYL_MAX_DIM];
  int cells[GKYL_MAX_DIM], confCells[GKYL_MAX_DIM], velCells[GKYL_MAX_DIM];

  double v_bounds[2 * vdim];

  for (int i = 0; i < pdim; ++i) {
    if (i < cdim) {
      cells[i] = 4;
      lower[i] = 0.0;
      upper[i] = 1.0;
      confLower[i] = lower[i];
      confUpper[i] = upper[i];
      confCells[i] = cells[i];
    } else {
      cells[i] = 24;
      lower[i] = -2.0;
      upper[i] = 2.0;
      v_bounds[i - cdim] = lower[i];
      v_bounds[i - cdim + vdim] = upper[i];
      velLower[i - cdim] = lower[i];
      velUpper[i - cdim] = upper[i];
      velCells[i - cdim] = cells[i];
    }
  }

  // grids
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, pdim, lower, upper, cells);
  struct gkyl_rect_grid confGrid;
  gkyl_rect_grid_init(&confGrid, cdim, confLower, confUpper, confCells);
  struct gkyl_rect_grid vel_grid;
  gkyl_rect_grid_init(&vel_grid, vdim, velLower, velUpper, velCells);

  // basis functions
  struct gkyl_basis basis, confBasis, velBasis;
  gkyl_cart_modal_serendip(&basis, pdim, poly_order);
  gkyl_cart_modal_serendip(&velBasis, vdim, poly_order);
  gkyl_cart_modal_serendip(&confBasis, cdim, poly_order);

  int confGhost[] = {0};
  struct gkyl_range confLocal, confLocal_ext; // local, local-ext conf-space ranges
  gkyl_create_grid_ranges(&confGrid, confGhost, &confLocal_ext, &confLocal);
  struct skin_ghost_ranges confSkin_ghost; // conf-space skin/ghost
  skin_ghost_ranges_init(&confSkin_ghost, &confLocal_ext, confGhost);

  int velGhost[] = {0, 0, 0};
  struct gkyl_range velLocal, velLocal_ext;
  gkyl_create_grid_ranges(&vel_grid, velGhost, &velLocal_ext, &velLocal);

  int ghost[GKYL_MAX_DIM];
  for (int i = 0; i < pdim; ++i) {
    if (i < cdim) {
      ghost[i] = confGhost[i];
    } else {
      ghost[i] = 0;
    }
  }
  struct gkyl_range local, local_ext; // local, local-ext phase-space ranges
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);
  struct skin_ghost_ranges skin_ghost; // phase-space skin/ghost
  skin_ghost_ranges_init(&skin_ghost, &local_ext, ghost);

  // projection updater for dist-function
  gkyl_proj_on_basis *projDistf =
    gkyl_proj_on_basis_new(&grid, &basis, poly_order + 1, 1, evalDistFunc, NULL);

  // create distribution function array
  struct gkyl_array *distf, *distf_cu;
  distf = mkarr(basis.num_basis, local_ext.volume);
  distf_cu = mkarr_cu(basis.num_basis, local_ext.volume);

  // project distribution function on basis
  gkyl_proj_on_basis_advance(projDistf, 0.0, &local, distf);
  gkyl_array_copy(distf_cu, distf);

  // projection updater for collision frequency
  gkyl_proj_on_basis *projNu;
  if (cdim == 1 && vdim == 1) {
    projNu = gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, 1, nu_prof_1x1v, NULL);
  } else if (cdim == 1 && vdim == 2) {
    projNu = gkyl_proj_on_basis_new(&confGrid, &confBasis, poly_order + 1, 1, nu_prof_1x2v, NULL);
  }

  // create collision frequency array
  struct gkyl_array *nu, *nu_cu;
  nu = mkarr(confBasis.num_basis, confLocal_ext.volume);
  nu_cu = mkarr_cu(confBasis.num_basis, confLocal_ext.volume);

  // project collision frequency on basis
  gkyl_proj_on_basis_advance(projNu, 0.0, &confLocal_ext, nu);
  gkyl_array_copy(nu_cu, nu);

  // build hamil and gamma_inv (device-resident: the device Hamiltonian
  // calculation dereferences the gkyl_array structs on the GPU)
  struct gkyl_array *hamil = mkarr_cu(velBasis.num_basis, velLocal.volume);
  struct gkyl_array *gamma_inv = mkarr_cu(velBasis.num_basis, velLocal.volume);
  // Identity velocity map: used to build the Hamiltonian and by the moment/LTE updaters.
  struct gkyl_vlasov_velocity_map_inp inp_vmap[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map *vel_map =
    gkyl_vlasov_velocity_map_new(&vel_grid, &velLocal, &velBasis, inp_vmap, false, true);
  gkyl_dg_vlasov_calc_hamil(
    &vel_grid, &velBasis, &velLocal, GKYL_MODEL_DEFAULT, vel_map, hamil, gamma_inv, true
  );

  struct gkyl_mom_vlasov_inp inp_mom = {
    .conf_basis = &confBasis,
    .phase_basis = &basis,
    .vel_range = &velLocal,
    .hamil_range = &velLocal,
    .hamil = hamil,
    .model_id = GKYL_MODEL_DEFAULT,
    .hamil_id = gkyl_hamil_id_from_model_id(GKYL_MODEL_DEFAULT),
    .mom_type = GKYL_F_MOMENT_M0M1M2,
    .use_gpu = true,
    .vel_map = vel_map,
  };

  struct gkyl_mom_type *vm_moms_t = gkyl_mom_vlasov_inew(&inp_mom);
  gkyl_mom_calc *moms_calc = gkyl_mom_calc_new(&grid, vm_moms_t, true);

  // create moment arrays
  struct gkyl_array *moms_cu;
  moms_cu = mkarr_cu(confBasis.num_basis * (vdim + 2), confLocal_ext.volume);

  // compute the moments
  gkyl_mom_calc_advance_cu(moms_calc, &local, &confLocal, distf_cu, moms_cu);

  gkyl_mom_calc_bcorr *bcorr_calc =
    gkyl_mom_calc_bcorr_lbo_vlasov_new(&grid, &confBasis, &basis, v_bounds, true);

  // create moment arrays
  struct gkyl_array *boundary_corrections_cu;
  boundary_corrections_cu = mkarr_cu((vdim + 1) * confBasis.num_basis, confLocal_ext.volume);

  // compute the moment corrections
  gkyl_mom_calc_bcorr_advance(bcorr_calc, &local, &confLocal, distf_cu, boundary_corrections_cu);

  gkyl_prim_lbo_calc *primcalc =
    gkyl_prim_lbo_vlasov_calc_new(&grid, &confBasis, &basis, &confLocal, true);
  gkyl_prim_lbo_cross_calc *crossprimcalc =
    gkyl_prim_lbo_vlasov_cross_calc_new(&grid, &confBasis, &basis, &confLocal, true);

  // create moment arrays
  struct gkyl_array *u, *vth, *u_cu, *vth_cu, *prim_moms_cu;
  u = mkarr(vdim * confBasis.num_basis, confLocal_ext.volume);
  vth = mkarr(confBasis.num_basis, confLocal_ext.volume);
  u_cu = mkarr_cu(vdim * confBasis.num_basis, confLocal_ext.volume);
  vth_cu = mkarr_cu(confBasis.num_basis, confLocal_ext.volume);
  prim_moms_cu = mkarr_cu((vdim + 1) * confBasis.num_basis, confLocal_ext.volume);

  // compute the moment corrections
  gkyl_prim_lbo_calc_advance(
    primcalc, &confLocal, moms_cu, boundary_corrections_cu, nu_cu, prim_moms_cu
  );

  gkyl_array_set_offset(u_cu, 1., prim_moms_cu, 0);
  gkyl_array_set_offset(vth_cu, 1., prim_moms_cu, vdim * confBasis.num_basis);

  gkyl_array_copy(u, u_cu);
  gkyl_array_copy(vth, vth_cu);

  // Check u
  // 1-indexed for interfacing with G2 Lua layer
  for (unsigned int i = 1; i < cells[0] + 1; ++i) {
    int cidx[] = {i};
    long linc = gkyl_range_idx(&confLocal, cidx);
    double *uptr = gkyl_array_fetch(u, linc);
    for (unsigned int k = 0; k < confBasis.num_basis; ++k) {
      TEST_CHECK(gkyl_compare(u_check[k], uptr[k], 1e-12));
    }
  }

  // Check vtSq.
  // 1-indexed for interfacing with G2 Lua layer
  for (unsigned int i = 1; i < cells[0] + 1; ++i) {
    int cidx[] = {i};
    long linc = gkyl_range_idx(&confLocal, cidx);
    double *vthptr = gkyl_array_fetch(vth, linc);
    for (unsigned int k = 0; k < confBasis.num_basis; ++k) {
      TEST_CHECK(gkyl_compare(vth_check[k], vthptr[k], 1e-12));
    }
  }

  struct gkyl_array *u_out = mkarr(vdim * confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *vtsq_out = mkarr(confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *u_out_cu = mkarr_cu(vdim * confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *vtsq_out_cu = mkarr_cu(confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *prim_moms_out_cu =
    mkarr_cu((vdim + 1) * confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *greene_cu = mkarr_cu(confBasis.num_basis, confLocal_ext.volume);
  struct gkyl_array *cross_prim_moms = prim_moms_cu;
  double self_m = 1.;
  double cross_m = self_m;
  gkyl_array_clear(greene_cu, 1.0);

  // MF 2022/09/13: the second moms here should be cross_moms, but we pass moms
  // for simplicity in this (infrastructure) test.
  gkyl_prim_lbo_cross_calc_advance(
    crossprimcalc, &confLocal, greene_cu, self_m, moms_cu, prim_moms_cu, cross_m, moms_cu,
    cross_prim_moms, boundary_corrections_cu, nu_cu, prim_moms_out_cu
  );

  gkyl_array_set_offset(u_out_cu, 1., prim_moms_out_cu, 0);
  gkyl_array_set_offset(vtsq_out_cu, 1., prim_moms_out_cu, vdim * confBasis.num_basis);

  gkyl_array_copy(u_out, u_out_cu);
  gkyl_array_copy(vtsq_out, vtsq_out_cu);

  // Check cross u
  // 1-indexed for interfacing with G2 Lua layer
  for (unsigned int i = 1; i < cells[0] + 1; ++i) {
    int cidx[] = {i};
    long linc = gkyl_range_idx(&confLocal, cidx);
    double *uptr = gkyl_array_fetch(u_out, linc);
    for (unsigned int k = 0; k < confBasis.num_basis; ++k) {
      TEST_CHECK(gkyl_compare(ucross_check[k], uptr[k], 1e-12));
    }
  }

  // Check cross vtsq
  // 1-indexed for interfacing with G2 Lua layer
  for (unsigned int i = 1; i < cells[0] + 1; ++i) {
    int cidx[] = {i};
    long linc = gkyl_range_idx(&confLocal, cidx);
    double *vthptr = gkyl_array_fetch(vtsq_out, linc);
    for (unsigned int k = 0; k < confBasis.num_basis; ++k) {
      TEST_CHECK(gkyl_compare(vthcross_check[k], vthptr[k], 1e-12));
    }
  }

  // release memory for objects
  gkyl_array_release(hamil);
  gkyl_vlasov_velocity_map_release(vel_map);
  gkyl_array_release(gamma_inv);
  gkyl_array_release(moms_cu);
  gkyl_mom_calc_release(moms_calc);
  gkyl_mom_type_release(vm_moms_t);

  gkyl_array_release(boundary_corrections_cu);
  gkyl_mom_calc_bcorr_release(bcorr_calc);

  gkyl_proj_on_basis_release(projNu);
  gkyl_array_release(nu);
  gkyl_array_release(nu_cu);

  gkyl_proj_on_basis_release(projDistf);
  gkyl_array_release(distf);
  gkyl_array_release(distf_cu);

  gkyl_array_release(u);
  gkyl_array_release(vth);
  gkyl_array_release(u_cu);
  gkyl_array_release(vth_cu);
  gkyl_array_release(prim_moms_cu);
  gkyl_prim_lbo_calc_release(primcalc);

  gkyl_array_release(u_out);
  gkyl_array_release(vtsq_out);
  gkyl_array_release(u_out_cu);
  gkyl_array_release(vtsq_out_cu);
  gkyl_array_release(prim_moms_out_cu);
  gkyl_array_release(greene_cu);
  gkyl_prim_lbo_cross_calc_release(crossprimcalc);
}
#endif

void
test_prim_vlasov_1x1v_p2_ho()
{
  int poly_order = 2;
  int vdim = 1, cdim = 1;

  double f_check[] = {0.0, 0.0, 0.0};
  double vf_check[] = {0.30543841971927, 0.0, 0.0};
  double u_check[] = {0.0, 0.0, 0.0};
  double vth_check[] = {1.4142398195471544, 0.0, 0.0};
  double ucross_check[] = {0.0, 0.0, 0.0};
  double vthcross_check[] = {1.4142398195471544, 0.0, 0.0};

  test_func(
    cdim, vdim, poly_order, evalDistFunc1x1v, f_check, vf_check, u_check, vth_check, ucross_check,
    vthcross_check
  );
}

void
test_prim_vlasov_1x2v_p2_ho()
{
  int poly_order = 2;
  int vdim = 2, cdim = 1;

  double f_check[] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  double vf_check[] = {0.583081782023233, 0.0, 0.0, 0.0, 0.0, 0.0};
  double u_check[] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  double vth_check[] = {1.4142398195471586, 0.0, 0.0};
  double ucross_check[] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  double vthcross_check[] = {1.4142398195471586, 0.0, 0.0};

  test_func(
    cdim, vdim, poly_order, evalDistFunc1x2v, f_check, vf_check, u_check, vth_check, ucross_check,
    vthcross_check
  );
}

#ifdef GKYL_HAVE_CUDA
void
test_prim_vlasov_1x1v_p2_dev()
{
  int poly_order = 2;
  int vdim = 1, cdim = 1;

  double f_check[] = {0.0, 0.0, 0.0};
  double vf_check[] = {0.30543841971927, 0.0, 0.0};
  double u_check[] = {0.0, 0.0, 0.0};
  double vth_check[] = {1.4142398195471544, 0.0, 0.0};
  double ucross_check[] = {0.0, 0.0, 0.0};
  double vthcross_check[] = {1.4142398195471544, 0.0, 0.0};

  test_func_cu(
    cdim, vdim, poly_order, evalDistFunc1x1v, f_check, vf_check, u_check, vth_check, ucross_check,
    vthcross_check
  );
}

void
test_prim_vlasov_1x2v_p2_dev()
{
  int poly_order = 2;
  int vdim = 2, cdim = 1;

  double f_check[] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  double vf_check[] = {0.583081782023233, 0.0, 0.0, 0.0, 0.0, 0.0};
  double u_check[] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  double vth_check[] = {1.4142398195471586, 0.0, 0.0};
  double ucross_check[] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  double vthcross_check[] = {1.4142398195471586, 0.0, 0.0};

  test_func_cu(
    cdim, vdim, poly_order, evalDistFunc1x2v, f_check, vf_check, u_check, vth_check, ucross_check,
    vthcross_check
  );
}
#endif

#ifdef GKYL_HAVE_CUDA
static double
prim_fast_rel_l2(
  const struct gkyl_range *rng, const struct gkyl_range *ext, const struct gkyl_array *h,
  const struct gkyl_array *g, double sentinel, bool *ghosts_ok
)
{
  double num = 0.0, den = 0.0;
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, ext);
  while (gkyl_range_iter_next(&it)) {
    long loc = gkyl_range_idx(ext, it.idx);
    const double *ph = gkyl_array_cfetch(h, loc), *pg = gkyl_array_cfetch(g, loc);
    bool inside = gkyl_range_contains_idx(rng, it.idx);
    for (size_t k = 0; k < h->ncomp; ++k) {
      if (!inside) {
        if (ph[k] != sentinel || pg[k] != sentinel) {
          *ghosts_ok = false;
        }
        continue;
      }
      double d = pg[k] - ph[k];
      num += d * d;
      den += ph[k] * ph[k];
    }
  }
  return den > 0.0 ? sqrt(num / den) : sqrt(num);
}

static void
check_prim_lbo_vlasov_case(int cdim, int vdim, int poly_order, bool expect_fast, bool check_regrow)
{
  const int pdim = cdim + vdim;
  double lo[6] = {0.0, 0.0, 0.0, -3.0, -3.0, -3.0}, hi[6] = {1.0, 1.0, 1.0, 3.0, 3.0, 3.0};
  int cells[6] = {check_regrow ? 12 : 3, check_regrow ? 12 : 3, 3, 2, 2, 2}, ghost[3] = {1, 1, 1};
  for (int d = 0; d < vdim; ++d) {
    lo[cdim + d] = -3.0;
    hi[cdim + d] = 3.0;
    cells[cdim + d] = 2;
  }
  struct gkyl_rect_grid cgrid, pgrid;
  gkyl_rect_grid_init(&cgrid, cdim, lo, hi, cells);
  gkyl_rect_grid_init(&pgrid, pdim, lo, hi, cells);
  struct gkyl_range crng, crng_ext;
  gkyl_create_grid_ranges(&cgrid, ghost, &crng_ext, &crng);

  struct gkyl_basis cb, pb;
  if (poly_order == 1) {
    gkyl_cart_modal_tensor(&cb, cdim, 1);
    gkyl_cart_modal_tensor(&pb, pdim, 1);
  } else {
    gkyl_cart_modal_serendip(&cb, cdim, poly_order);
    gkyl_cart_modal_serendip(&pb, pdim, poly_order);
  }
  const int nc = cb.num_basis, n_moms = nc * (vdim + 2), n_prim = nc * (vdim + 1);
  struct gkyl_array *m1h = mkarr(n_moms, crng_ext.volume), *m2h = mkarr(n_moms, crng_ext.volume);
  struct gkyl_array *p1h = mkarr(n_prim, crng_ext.volume), *p2h = mkarr(n_prim, crng_ext.volume);
  struct gkyl_array *bch = mkarr(n_prim, crng_ext.volume), *nuh = mkarr(nc, crng_ext.volume);
  struct gkyl_array *grh = mkarr(nc, crng_ext.volume);
  double sc = pow(2.0, 0.5 * cdim);
  for (long c = 0; c < crng_ext.volume; ++c) {
    double *m1 = gkyl_array_fetch(m1h, c), *m2 = gkyl_array_fetch(m2h, c);
    double *p1 = gkyl_array_fetch(p1h, c), *p2 = gkyl_array_fetch(p2h, c);
    double *bc = gkyl_array_fetch(bch, c), *nu = gkyl_array_fetch(nuh, c);
    double *gr = gkyl_array_fetch(grh, c);
    m1[0] = (1.5 + 0.03 * (c % 5)) * sc;
    m2[0] = (1.2 + 0.04 * (c % 7)) * sc;
    m1[(vdim + 1) * nc] = (3.5 + 0.07 * (c % 5)) * sc;
    m2[(vdim + 1) * nc] = (2.8 + 0.05 * (c % 7)) * sc;
    nu[0] = 0.8 * sc;
    gr[0] = 0.4 * sc;
    for (int d = 0; d < vdim; ++d) {
      m1[(d + 1) * nc] = (0.15 * (d + 1) - 0.02 * (c % 3)) * sc;
      m2[(d + 1) * nc] = (-0.1 * (d + 1) + 0.01 * (c % 4)) * sc;
      p1[d * nc] = 0.1 * (d + 1) * sc;
      p2[d * nc] = -0.05 * (d + 1) * sc;
      bc[d * nc] = 0.01 * (d + 1) * sc;
    }
    p1[vdim * nc] = 1.0 * sc;
    p2[vdim * nc] = 0.9 * sc;
    bc[vdim * nc] = 0.02 * sc;
    for (int k = 1; k < nc; ++k) {
      m1[k] = 0.02 * k * ((c % 2) ? 1.0 : -1.0);
      m2[k] = 0.015 * k * ((c % 3) ? -1.0 : 1.0);
      nu[k] = 0.01 * k;
      gr[k] = 0.005 * k;
    }
  }
  struct gkyl_array *m1d = gkyl_array_copy(mkarr_cu(n_moms, crng_ext.volume), m1h);
  struct gkyl_array *m2d = gkyl_array_copy(mkarr_cu(n_moms, crng_ext.volume), m2h);
  struct gkyl_array *p1d = gkyl_array_copy(mkarr_cu(n_prim, crng_ext.volume), p1h);
  struct gkyl_array *p2d = gkyl_array_copy(mkarr_cu(n_prim, crng_ext.volume), p2h);
  struct gkyl_array *bcd = gkyl_array_copy(mkarr_cu(n_prim, crng_ext.volume), bch);
  struct gkyl_array *nud = gkyl_array_copy(mkarr_cu(nc, crng_ext.volume), nuh);
  struct gkyl_array *grd = gkyl_array_copy(mkarr_cu(nc, crng_ext.volume), grh);

  gkyl_prim_lbo_calc *sd = gkyl_prim_lbo_vlasov_calc_new(&pgrid, &cb, &pb, &crng, true);
  gkyl_prim_lbo_cross_calc *cd = gkyl_prim_lbo_vlasov_cross_calc_new(&pgrid, &cb, &pb, &crng, true);
  TEST_CHECK((sd->advance_cu != prim_lbo_calc_advance_generic_cu) == expect_fast);
  TEST_CHECK((cd->advance_cu != prim_lbo_cross_calc_advance_generic_cu) == expect_fast);

  struct gkyl_range rngs[3];
  int n_adv = 1;
  rngs[0] = crng;
  if (check_regrow) {
    n_adv = 3;
    gkyl_sub_range_init(&rngs[0], &crng, (int[]){2, 2}, (int[]){9, 9});
    rngs[1] = crng;
    gkyl_sub_range_init(&rngs[2], &crng, (int[]){3, 1}, (int[]){10, 8});
  }
  const double sentinel = -7.5;
  struct gkyl_array *osh = mkarr(n_prim, crng_ext.volume), *och = mkarr(n_prim, crng_ext.volume);
  struct gkyl_array *osd = mkarr_cu(n_prim, crng_ext.volume),
                    *ocd = mkarr_cu(n_prim, crng_ext.volume);
  struct gkyl_array *osg = mkarr(n_prim, crng_ext.volume), *ocg = mkarr(n_prim, crng_ext.volume);
  if (expect_fast) {
    for (int a = 0; a < n_adv; ++a) {
      gkyl_prim_lbo_calc *sh = gkyl_prim_lbo_vlasov_calc_new(&pgrid, &cb, &pb, &rngs[a], false);
      gkyl_prim_lbo_cross_calc *ch =
        gkyl_prim_lbo_vlasov_cross_calc_new(&pgrid, &cb, &pb, &rngs[a], false);
      gkyl_array_clear(osh, sentinel);
      gkyl_array_clear(och, sentinel);
      gkyl_array_clear(osd, sentinel);
      gkyl_array_clear(ocd, sentinel);
      gkyl_prim_lbo_calc_advance(sh, &rngs[a], m1h, bch, nuh, osh);
      gkyl_prim_lbo_calc_advance(sd, &rngs[a], m1d, bcd, nud, osd);
      gkyl_prim_lbo_cross_calc_advance(
        ch, &rngs[a], grh, 1.0, m1h, p1h, 2.0, m2h, p2h, bch, nuh, och
      );
      gkyl_prim_lbo_cross_calc_advance(
        cd, &rngs[a], grd, 1.0, m1d, p1d, 2.0, m2d, p2d, bcd, nud, ocd
      );
      gkyl_array_copy(osg, osd);
      gkyl_array_copy(ocg, ocd);
      bool g_ok = true;
      TEST_CHECK(prim_fast_rel_l2(&rngs[a], &crng_ext, osh, osg, sentinel, &g_ok) < 1e-12);
      TEST_CHECK(prim_fast_rel_l2(&rngs[a], &crng_ext, och, ocg, sentinel, &g_ok) < 1e-12);
      TEST_CHECK(g_ok);
      gkyl_prim_lbo_calc_release(sh);
      gkyl_prim_lbo_cross_calc_release(ch);
    }
  }

  gkyl_prim_lbo_calc_release(sd);
  gkyl_prim_lbo_cross_calc_release(cd);
  struct gkyl_array *all[] = {m1h, m2h, p1h, p2h, bch, nuh, grh, m1d, m2d, p1d,
                              p2d, bcd, nud, grd, osh, och, osd, ocd, osg, ocg};
  for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); ++i) {
    gkyl_array_release(all[i]);
  }
}

void
test_prim_vlasov_fast_dev(void)
{
  check_prim_lbo_vlasov_case(1, 3, 1, true, false);
  check_prim_lbo_vlasov_case(2, 3, 1, true, true);
  check_prim_lbo_vlasov_case(3, 3, 1, true, false);
  check_prim_lbo_vlasov_case(1, 2, 2, true, false);
  check_prim_lbo_vlasov_case(1, 3, 2, true, false);
  check_prim_lbo_vlasov_case(2, 2, 2, false, false);
}
#endif

TEST_LIST = {
  {"test_prim_vlasov_1x1v_p2_ho", test_prim_vlasov_1x1v_p2_ho},
  {"test_prim_vlasov_1x2v_p2_ho", test_prim_vlasov_1x2v_p2_ho},
#ifdef GKYL_HAVE_CUDA
  {"test_prim_vlasov_1x1v_p2_dev", test_prim_vlasov_1x1v_p2_dev},
  {"test_prim_vlasov_1x2v_p2_dev", test_prim_vlasov_1x2v_p2_dev},
  {"test_prim_vlasov_fast_dev", test_prim_vlasov_fast_dev},
#endif
  {NULL, NULL}
};
