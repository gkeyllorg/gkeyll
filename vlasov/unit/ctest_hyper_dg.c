#include <acutest.h>
#include <math.h>
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_reduce.h>
#include <gkyl_basis.h>
#include <gkyl_dg_array_mask.h>
#include <gkyl_dg_vlasov_calc_hamil.h>
#include <gkyl_dg_vlasov_vel_flux_surf.h>
#include <gkyl_dg_vlasov.h>
#include <gkyl_vlasov_velocity_map.h>
#include <gkyl_vlasov_position_map.h>
#include <gkyl_hyper_dg.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_rect_decomp.h>

static struct gkyl_array *
mkarr1(bool use_gpu, long nc, long size)
{
  struct gkyl_array *a;
  if (use_gpu) {
    a = gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, size);
  } else {
    a = gkyl_array_new(GKYL_DOUBLE, nc, size);
  }
  return a;
}

//#define mkarr1(use_gpu, nc, size) (fprintf(stderr, "mkarr1: %d\n", __LINE__), mkarr1_(use_gpu, nc, size))

int hyper_dg_kernel_test(const gkyl_hyper_dg *slvr);

void
test_vlasov_1x2v_p2_(bool use_gpu)
{
  // initialize grid and ranges
  int cdim = 1, vdim = 2;
  int pdim = cdim + vdim;

  int cells[] = {24, 12, 12};
  int ghost[] = {1, 0, 0};
  double lower[] = {0., -1., -1.};
  double upper[] = {1., 1., 1.};

  int velcells[] = {12, 12};
  int velghost[] = {0, 0};
  double vellower[] = {-1., -1.};
  double velupper[] = {1., 1.};

  struct gkyl_rect_grid confGrid;
  struct gkyl_range confRange, confRange_ext;
  gkyl_rect_grid_init(&confGrid, cdim, lower, upper, cells);
  gkyl_create_grid_ranges(&confGrid, ghost, &confRange_ext, &confRange);

  struct gkyl_rect_grid velGrid;
  struct gkyl_range velRange, velRange_ext;
  gkyl_rect_grid_init(&velGrid, vdim, vellower, velupper, velcells);
  gkyl_create_grid_ranges(&velGrid, velghost, &velRange_ext, &velRange);

  struct gkyl_rect_grid phaseGrid;
  struct gkyl_range phaseRange, phaseRange_ext;
  gkyl_rect_grid_init(&phaseGrid, pdim, lower, upper, cells);
  gkyl_create_grid_ranges(&phaseGrid, ghost, &phaseRange_ext, &phaseRange);

  // initialize basis
  int poly_order = 2;
  struct gkyl_basis basis, confBasis, velBasis; // phase-space, conf-space basis

  gkyl_cart_modal_serendip(&basis, pdim, poly_order);
  gkyl_cart_modal_serendip(&velBasis, vdim, poly_order);
  gkyl_cart_modal_serendip(&confBasis, cdim, poly_order);

  enum gkyl_field_id field_id = GKYL_FIELD_E_B;
  enum gkyl_model_id model_id = GKYL_MODEL_DEFAULT;

  // initialize arrays
  struct gkyl_array *fin, *rhs, *cflrate, *qmem;
  struct gkyl_array *fin_h, *qmem_h, *rhs_h;
  fin = mkarr1(use_gpu, basis.num_basis, phaseRange_ext.volume);
  rhs = mkarr1(use_gpu, basis.num_basis, phaseRange_ext.volume);
  cflrate = mkarr1(use_gpu, 1, phaseRange_ext.volume);
  struct gkyl_array *vel_rate_surf = mkarr1(use_gpu, vdim, phaseRange_ext.volume);
  gkyl_array_clear(vel_rate_surf, 0.0);
  qmem = mkarr1(use_gpu, 8 * confBasis.num_basis, confRange_ext.volume);

  int nem = confRange_ext.volume * confBasis.num_basis;
  double *qmem_d;
  if (use_gpu) {
    qmem_h = mkarr1(false, 8 * confBasis.num_basis, confRange_ext.volume);
    qmem_d = qmem_h->data;
  } else {
    qmem_d = qmem->data;
  }
  for (int i = 0; i < nem; i++) {
    qmem_d[i] = (double)(-i + 27 % nem) / nem * ((i % 2 == 0) ? 1 : -1);
  }
  if (use_gpu) {
    gkyl_array_copy(qmem, qmem_h);
  }

  // build hamil and gamma_inv
  struct gkyl_array *hamil = mkarr1(use_gpu, velBasis.num_basis, velRange.volume);
  struct gkyl_array *gamma_inv = mkarr1(use_gpu, velBasis.num_basis, velRange.volume);
  struct gkyl_vlasov_velocity_map_inp inp_vmap[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map *vel_map =
    gkyl_vlasov_velocity_map_new(&velGrid, &velRange, &velBasis, inp_vmap, false, use_gpu);
  struct gkyl_vlasov_position_map_inp inp_pmap[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_position_map *pos_map = gkyl_vlasov_position_map_new(
    &confGrid, &confRange, &confRange_ext, &confBasis, inp_pmap, use_gpu
  );

  gkyl_dg_vlasov_calc_hamil(
    &velGrid, &velBasis, &velRange, GKYL_MODEL_DEFAULT, vel_map, hamil, gamma_inv, use_gpu
  );

  // Sturcture pointers for input objects (but not used)
  int num_pt_indices[3] = {1, 6, 18};
  struct gkyl_array *poisson_tensor_conf =
    mkarr1(use_gpu, confBasis.num_basis * num_pt_indices[vdim - 1], confRange.volume);
  struct gkyl_array *pot_tot = mkarr1(use_gpu, confBasis.num_basis * 4, confRange_ext.volume);
  struct gkyl_array *vel_flux_surf = mkarr1(use_gpu, basis.num_basis * vdim, phaseRange_ext.volume);
  struct gkyl_array *f_no_J = mkarr1(use_gpu, fin->ncomp, fin->size);
  ;
  struct gkyl_array *rad = mkarr1(use_gpu, vdim * velBasis.num_basis, velRange.volume);

  struct gkyl_dg_vlasov_vel_flux_surf_inp inp_vel_flux = {
    .phase_grid = &phaseGrid,
    .conf_basis = &confBasis,
    .phase_basis = &basis,
    .vel_map = vel_map,
    .pos_map = pos_map,
    .hamil_range = &velRange,
    .skip_cell_thresh = 0.0,
    .model_id = model_id,
    .hamil_id = gkyl_hamil_id_from_model_id(model_id),
    .has_E = true,
    .has_phi = false,
    .has_B = true,
    .has_rad = false,
    .use_lo = false,
    .use_gpu = use_gpu,
  };
  struct gkyl_dg_vlasov_vel_flux_surf *calc_vel_flux =
    gkyl_dg_vlasov_vel_flux_surf_inew(&inp_vel_flux);

  struct gkyl_dg_vlasov_inp inp_eqn = {
    .conf_basis = &confBasis,
    .phase_basis = &basis,
    .conf_range = &confRange,
    .hamil_range = &velRange,
    .phase_range = &phaseRange,
    .vel_map = vel_map,
    .pos_map = pos_map,
    .skip_cell_thresh = 0.0,
    .model_id = model_id,
    .hamil_id = gkyl_hamil_id_from_model_id(model_id),
    .has_E = true,
    .has_phi = false,
    .has_B = true,
    .has_rad = false,
    .poisson_tensor_conf = poisson_tensor_conf,
    .hamil = hamil,
    .qmem = qmem,
    .pot_tot = pot_tot,
    .vel_flux_surf = vel_flux_surf,
    .f_no_J = f_no_J,
    .rad = rad,
    .use_lo = false,
    .use_gpu = use_gpu,
  };
  // Construct Vlasov equation and Hyper DG object for updating equation.
  struct gkyl_dg_eqn *eqn = gkyl_dg_vlasov_inew(&inp_eqn);

  // initialize hyper_dg slvr
  int up_dirs[GKYL_MAX_DIM] = {0, 1, 2};
  int zero_flux_flags[2 * GKYL_MAX_DIM] = {0, 1, 1, 0, 1, 1};

  gkyl_hyper_dg *slvr;
  slvr = gkyl_hyper_dg_new(&phaseGrid, &basis, eqn, pdim, up_dirs, zero_flux_flags, 1, use_gpu);

  double *cfl_ptr;
  if (use_gpu) {
    cfl_ptr = gkyl_cu_malloc(sizeof(double));
  } else {
    cfl_ptr = gkyl_malloc(sizeof(double));
  }

  // set initial condition
  int nf = phaseRange_ext.volume * basis.num_basis;
  double *fin_d;
  if (use_gpu) {
    fin_h = mkarr1(false, basis.num_basis, phaseRange_ext.volume);
    fin_d = fin_h->data;
  } else {
    fin_d = fin->data;
  }
  for (int i = 0; i < nf; i++) {
    fin_d[i] = (double)(2 * i + 11 % nf) / nf * ((i % 2 == 0) ? 1 : -1);
  }
  if (use_gpu) {
    gkyl_array_copy(fin, fin_h);
  }
  gkyl_array_set(f_no_J, 1.0, fin);

  // run hyper_dg_advance
  int nrep = 10;
  for (int n = 0; n < nrep; n++) {
    gkyl_array_clear(rhs, 0.0);
    gkyl_array_clear(cflrate, 0.0);

    gkyl_dg_vlasov_vel_flux_surf_advance(
      calc_vel_flux, &confRange, &phaseRange, poisson_tensor_conf, hamil, qmem, pot_tot, rad,
      f_no_J, vel_rate_surf, cflrate, vel_flux_surf
    );
    gkyl_hyper_dg_advance(slvr, &phaseRange, fin, cflrate, rhs);

    gkyl_array_reduce(cfl_ptr, cflrate, GKYL_MAX);
  }

  double cfl_ptr_h[1];
  if (use_gpu) {
    gkyl_cu_memcpy(cfl_ptr_h, cfl_ptr, sizeof(double), GKYL_CU_MEMCPY_D2H);
  } else {
    cfl_ptr_h[0] = cfl_ptr[0];
  }
  TEST_CHECK(gkyl_compare_double(cfl_ptr_h[0], 2.3654850622265346e+02, 1e-12));

  // get linear index of first non-ghost cell
  // 1-indexed for interfacing with G2 Lua layer
  int idx[] = {1, 1, 1, 1, 1};
  int linl = gkyl_range_idx(&phaseRange, idx);

  rhs_h = mkarr1(false, basis.num_basis, phaseRange_ext.volume);
  gkyl_array_copy(rhs_h, rhs);

  // check that ghost cells are empty
  double val = 0;
  double *rhs_d;
  int i = 0;
  while (val == 0) {
    rhs_d = gkyl_array_fetch(rhs_h, i);
    val = rhs_d[0];
    if (val == 0) {
      i++;
    }
  }
  TEST_CHECK(i == linl);

  // check data in first non-ghost cell
  rhs_d = gkyl_array_fetch(rhs_h, linl);

  //printf("first cell rhs\n");
  //for(int i=0; i<rhs->ncomp; i++) printf("%.16e\n", rhs_d[i]);
  const double exp0[] = {1.2236372998891958e+00,  2.0105903561583763e-01,  -5.1419282362326753e+00,
                         -2.0352048757787333e+00, -3.1394800811609201e+01, -5.8085102299277480e+00,
                         -5.1728224653103201e+00, 1.6650094262740243e+01,  -5.0331198175173064e-01,
                         6.1804101443921522e-01,  -3.0931309818069451e+01, -2.4166487365871351e+01,
                         -1.1949509605874356e+01, 9.2106442019431967e+00,  -6.6446814763038498e-01,
                         1.2077341612159545e+01,  3.4825387939850700e+00,  -2.3867523859361569e+01,
                         -1.1804252614108304e+01, 1.8849579738214938e+01};
  for (int j = 0; j < rhs->ncomp; ++j) {
    TEST_CHECK(gkyl_compare_double(rhs_d[j], exp0[j], 1e-12));
    TEST_MSG("rhs_d[%d]=%.16e, expected=%.16e", j, rhs_d[j], exp0[j]);
  }

  // get linear index of some other cell
  // 1-indexed for interfacing with G2 Lua layer
  int idx2[] = {6, 3, 5};
  int linl2 = gkyl_range_idx(&phaseRange, idx2);
  rhs_d = gkyl_array_fetch(rhs_h, linl2);

  //printf("second cell rhs\n");
  //for(int i=0; i<rhs->ncomp; i++) printf("%.16e\n", rhs_d[i]);
  const double exp1[] = {7.9777292154304547e-01,  -2.7182122357080729e+00, -3.1823319852967562e+00,
                         -1.3560732323031073e+00, -9.3361523823747120e+01, -6.4546439524194774e+00,
                         -3.0046857486230238e+00, 5.7739758711920011e+01,  -5.5255780047650804e-01,
                         5.4569313596808011e-01,  -9.3082985569032914e+01, -5.9264062443889756e+01,
                         -3.4252162191461366e+01, 5.2936631523369066e+01,  -5.5255780047650571e-01,
                         3.7711009940704315e+01,  2.8771855264879638e+00,  -5.8883885687489283e+01,
                         -3.4263348605987986e+01, 4.1758987770172105e+01};
  for (int j = 0; j < rhs->ncomp; ++j) {
    TEST_CHECK(gkyl_compare_double(rhs_d[j], exp1[j], 1e-12));
    TEST_MSG("rhs_d[%d]=%.16e, expected=%.16e", j, rhs_d[j], exp1[j]);
  }

  // clean up
  gkyl_dg_vlasov_vel_flux_surf_release(calc_vel_flux);

  gkyl_array_release(hamil);
  gkyl_array_release(gamma_inv);
  gkyl_array_release(poisson_tensor_conf);
  gkyl_array_release(pot_tot);
  gkyl_array_release(vel_flux_surf);
  gkyl_array_release(f_no_J);
  gkyl_array_release(rad);

  gkyl_array_release(fin);
  gkyl_array_release(rhs);
  gkyl_array_release(rhs_h);
  gkyl_array_release(cflrate);
  gkyl_array_release(vel_rate_surf);
  gkyl_array_release(qmem);

  gkyl_hyper_dg_release(slvr);
  gkyl_dg_eqn_release(eqn);
  gkyl_vlasov_velocity_map_release(vel_map);
  gkyl_vlasov_position_map_release(pos_map);

  if (use_gpu) {
    gkyl_cu_free(cfl_ptr);

    gkyl_array_release(fin_h);
    gkyl_array_release(qmem_h);
  } else {
    gkyl_free(cfl_ptr);
  }
}

void
test_vlasov_2x3v_p1_(bool use_gpu)
{
  // initialize grid and ranges
  int cdim = 2, vdim = 3;
  int pdim = cdim + vdim;

  int cells[] = {8, 8, 8, 8, 8};
  int ghost[] = {1, 1, 0, 0, 0};
  double lower[] = {0., 0., -1., -1., -1.};
  double upper[] = {1., 1., 1., 1., 1.};

  int velcells[] = {8, 8, 8};
  int velghost[] = {0, 0, 0};
  double vellower[] = {-1., -1., -1.};
  double velupper[] = {1., 1., 1.};

  struct gkyl_rect_grid confGrid;
  struct gkyl_range confRange, confRange_ext;
  gkyl_rect_grid_init(&confGrid, cdim, lower, upper, cells);
  gkyl_create_grid_ranges(&confGrid, ghost, &confRange_ext, &confRange);

  struct gkyl_rect_grid velGrid;
  struct gkyl_range velRange, velRange_ext;
  gkyl_rect_grid_init(&velGrid, vdim, vellower, velupper, velcells);
  gkyl_create_grid_ranges(&velGrid, velghost, &velRange_ext, &velRange);

  struct gkyl_rect_grid phaseGrid;
  struct gkyl_range phaseRange, phaseRange_ext;
  gkyl_rect_grid_init(&phaseGrid, pdim, lower, upper, cells);
  gkyl_create_grid_ranges(&phaseGrid, ghost, &phaseRange_ext, &phaseRange);

  // initialize basis
  int poly_order = 1;
  struct gkyl_basis basis, confBasis, velBasis; // phase-space, conf-space basis
  // Serendipity p=1 is the hybrid: p=1 conf x p=2 Serendipity velocity basis.
  gkyl_cart_modal_ser_hybrid(&basis, cdim, vdim);
  gkyl_cart_modal_serendip(&velBasis, vdim, 2);
  gkyl_cart_modal_serendip(&confBasis, cdim, poly_order);

  // initialize eqn
  enum gkyl_field_id field_id = GKYL_FIELD_E_B;
  enum gkyl_model_id model_id = GKYL_MODEL_DEFAULT;

  // initialize arrays
  struct gkyl_array *fin, *rhs, *cflrate, *qmem;
  struct gkyl_array *fin_h, *qmem_h, *rhs_h;

  fin = mkarr1(use_gpu, basis.num_basis, phaseRange_ext.volume);
  rhs = mkarr1(use_gpu, basis.num_basis, phaseRange_ext.volume);
  cflrate = mkarr1(use_gpu, 1, phaseRange_ext.volume);
  struct gkyl_array *vel_rate_surf = mkarr1(use_gpu, vdim, phaseRange_ext.volume);
  gkyl_array_clear(vel_rate_surf, 0.0);
  qmem = mkarr1(use_gpu, 8 * confBasis.num_basis, confRange_ext.volume);

  int nem = confRange_ext.volume * confBasis.num_basis;
  double *qmem_d;
  if (use_gpu) {
    qmem_h = mkarr1(false, 8 * confBasis.num_basis, confRange_ext.volume);
    qmem_d = qmem_h->data;
  } else {
    qmem_d = qmem->data;
  }
  for (int i = 0; i < nem; i++) {
    qmem_d[i] = (double)(-i + 27 % nem) / nem * ((i % 2 == 0) ? 1 : -1);
  }
  if (use_gpu) {
    gkyl_array_copy(qmem, qmem_h);
  }

  // build hamil and gamma_inv
  struct gkyl_array *hamil = mkarr1(use_gpu, velBasis.num_basis, velRange.volume);
  struct gkyl_array *gamma_inv = mkarr1(use_gpu, velBasis.num_basis, velRange.volume);
  struct gkyl_vlasov_velocity_map_inp inp_vmap[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map *vel_map =
    gkyl_vlasov_velocity_map_new(&velGrid, &velRange, &velBasis, inp_vmap, false, use_gpu);
  struct gkyl_vlasov_position_map_inp inp_pmap[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_position_map *pos_map = gkyl_vlasov_position_map_new(
    &confGrid, &confRange, &confRange_ext, &confBasis, inp_pmap, use_gpu
  );

  gkyl_dg_vlasov_calc_hamil(
    &velGrid, &velBasis, &velRange, GKYL_MODEL_DEFAULT, vel_map, hamil, gamma_inv, use_gpu
  );

  // Sturcture pointers for input objects (but not used)
  int num_pt_indices[3] = {1, 6, 18};
  struct gkyl_array *poisson_tensor_conf =
    mkarr1(use_gpu, confBasis.num_basis * num_pt_indices[vdim - 1], confRange.volume);
  struct gkyl_array *pot_tot = mkarr1(use_gpu, confBasis.num_basis * 4, confRange_ext.volume);
  struct gkyl_array *vel_flux_surf = mkarr1(use_gpu, basis.num_basis * vdim, phaseRange_ext.volume);
  struct gkyl_array *f_no_J = mkarr1(use_gpu, fin->ncomp, fin->size);
  ;
  struct gkyl_array *rad = mkarr1(use_gpu, vdim * velBasis.num_basis, velRange.volume);

  struct gkyl_dg_vlasov_vel_flux_surf_inp inp_vel_flux = {
    .phase_grid = &phaseGrid,
    .conf_basis = &confBasis,
    .phase_basis = &basis,
    .vel_map = vel_map,
    .pos_map = pos_map,
    .hamil_range = &velRange,
    .skip_cell_thresh = 0.0,
    .model_id = model_id,
    .hamil_id = gkyl_hamil_id_from_model_id(model_id),
    .has_E = true,
    .has_phi = false,
    .has_B = true,
    .has_rad = false,
    .use_lo = false,
    .use_gpu = use_gpu,
  };
  struct gkyl_dg_vlasov_vel_flux_surf *calc_vel_flux =
    gkyl_dg_vlasov_vel_flux_surf_inew(&inp_vel_flux);

  struct gkyl_dg_vlasov_inp inp_eqn = {
    .conf_basis = &confBasis,
    .phase_basis = &basis,
    .conf_range = &confRange,
    .hamil_range = &velRange,
    .phase_range = &phaseRange,
    .vel_map = vel_map,
    .pos_map = pos_map,
    .skip_cell_thresh = 0.0,
    .model_id = model_id,
    .hamil_id = gkyl_hamil_id_from_model_id(model_id),
    .has_E = true,
    .has_phi = false,
    .has_B = true,
    .has_rad = false,
    .poisson_tensor_conf = poisson_tensor_conf,
    .hamil = hamil,
    .qmem = qmem,
    .pot_tot = pot_tot,
    .vel_flux_surf = vel_flux_surf,
    .f_no_J = f_no_J,
    .rad = rad,
    .use_lo = false,
    .use_gpu = use_gpu,
  };
  // Construct Vlasov equation and Hyper DG object for updating equation.
  struct gkyl_dg_eqn *eqn = gkyl_dg_vlasov_inew(&inp_eqn);

  //eqn = gkyl_dg_vlasov_new(&confBasis, &basis, &confRange, &phaseRange, model_id, field_id, use_gpu);

  // initialize hyper_dg slvr
  int up_dirs[GKYL_MAX_DIM] = {0, 1, 2, 3, 4};
  int zero_flux_flags[2 * GKYL_MAX_DIM] = {0, 0, 1, 1, 1, 0, 0, 1, 1, 1};

  gkyl_hyper_dg *slvr;
  slvr = gkyl_hyper_dg_new(&phaseGrid, &basis, eqn, pdim, up_dirs, zero_flux_flags, 1, use_gpu);

  // set initial condition
  int nf = phaseRange_ext.volume * basis.num_basis;
  double *fin_d;
  if (use_gpu) {
    fin_h = mkarr1(false, basis.num_basis, phaseRange_ext.volume);
    fin_d = fin_h->data;
  } else {
    fin_d = fin->data;
  }
  for (int i = 0; i < nf; i++) {
    fin_d[i] = (double)(2 * i + 11 % nf) / nf * ((i % 2 == 0) ? 1 : -1);
  }
  if (use_gpu) {
    gkyl_array_copy(fin, fin_h);
  }
  gkyl_array_set(f_no_J, 1.0, fin);

  // run hyper_dg_advance
  int nrep = 10;
  for (int n = 0; n < nrep; n++) {
    gkyl_array_clear(rhs, 0.0);
    gkyl_array_clear(cflrate, 0.0);
    gkyl_dg_vlasov_vel_flux_surf_advance(
      calc_vel_flux, &confRange, &phaseRange, poisson_tensor_conf, hamil, qmem, pot_tot, rad,
      f_no_J, vel_rate_surf, cflrate, vel_flux_surf
    );
    gkyl_hyper_dg_advance(slvr, &phaseRange, fin, cflrate, rhs);
  }

  // get linear index of first non-ghost cell
  // 1-indexed for interfacing with G2 Lua layer
  int idx[] = {1, 1, 1, 1, 1};
  int linl = gkyl_range_idx(&phaseRange, idx);

  rhs_h = mkarr1(false, basis.num_basis, phaseRange_ext.volume);
  gkyl_array_copy(rhs_h, rhs);

  // check that ghost cells are empty
  double val = 0;
  double *rhs_d;
  int i = 0;
  while (val == 0) {
    rhs_d = gkyl_array_fetch(rhs_h, i);
    val = rhs_d[0];
    if (val == 0) {
      i++;
    }
  }
  TEST_CHECK(i == linl);

  // check data in first non-ghost cell
  rhs_d = gkyl_array_fetch(rhs_h, linl);

  //  printf("first cell rhs\n");
  //for(int i=0; i<rhs->ncomp; i++) printf("%.16e\n", rhs_d[i]);
  const double exp0[] = {6.6211074632351128e+00,  1.1623731128818056e+01,  -6.9924396928340338e+00,
                         1.1932384135963252e+00,  3.1087285788304571e+00,  9.9582411416768291e-01,
                         -2.4405652851741202e+01, 7.5204917494335319e+00,  -3.9979442247999031e+00,
                         1.5116780441259568e+01,  -1.1224848460098254e+01, -2.0971545897301405e+00,
                         -1.9241856044999267e+01, 1.4611561110307564e+01,  5.0805380510700857e+00,
                         6.0528069225308512e+00,  1.8068444664165169e+00,  -1.4470570959404711e+01,
                         1.6497467934935454e+01,  2.5131711891747926e+01,  -2.1583148225853570e+01,
                         1.1363090722901797e+01,  -8.5719355325160027e+00, 1.6786429023489795e+01,
                         -1.3797762890731233e+01, 1.0278429307353164e+01,  -2.4274414978744936e+01,
                         2.0378327396254246e+01,  9.1778433535842883e+00,  1.6510485572520750e+01,
                         -1.1733891035845117e+01, -4.9623939041404084e+00, -3.6940367340001523e+00,
                         5.8909814531617355e-01,  -6.9583082550631623e+00, 1.1305774070642727e+00,
                         1.2174864060746796e+01,  1.7292453643752008e+00,  2.9208215995816893e+00,
                         1.0689963508935582e+01,  1.4578267576908836e+01,  2.7337963877279140e+01,
                         -3.1416051672348019e+01, 1.2435230084710515e+01,  -1.8409981279545413e+01,
                         1.5298463568181337e+01,  -2.1064565720178109e+01, 1.5883724869001057e+01,
                         -1.1138696960146564e+01, 3.3835366124647933e+01,  -3.1846520751313414e+00,
                         1.1824119462889136e-01,  -1.9470056723991551e+01, 1.4635155751176301e+01,
                         6.8808328746344856e+00,  5.9761723293927203e+00,  -2.4572875737052389e+00,
                         5.0805671601773659e+00,  -3.4340472900489296e+01, -4.9221214341279923e-01,
                         5.0791761968608355e+00,  3.6513732669094838e+00,  9.9616362597147678e-01,
                         7.4818597919189473e+00,  -3.4982005755358990e+01, 3.0494787387261965e+01,
                         -2.0308693518050386e+01, 1.6589184435377462e+01,  -1.7300718704276029e+01,
                         1.7873536446826904e+01,  -2.9365290472468324e+01, 4.5614097107634262e+00,
                         -6.8133880794537127e+00, 1.5198002157547849e+01,  -3.2414578751047429e+01,
                         2.7149872607645835e+00,  1.8731009848075169e+00,  1.3843648591042221e+01,
                         -2.4069055417393916e+01, 1.8402813644187898e+01};

  for (int i = 0; i < rhs->ncomp; ++i) {
    TEST_CHECK(gkyl_compare_double(rhs_d[i], exp0[i], 1e-12));
  }

  // get linear index of some other cell
  // 1-indexed for interfacing with G2 Lua layer
  int idx2[] = {6, 3, 5, 8, 2};
  int linl2 = gkyl_range_idx(&phaseRange, idx2);
  rhs_d = gkyl_array_fetch(rhs_h, linl2);

  //  printf("second cell rhs\n");
  //for(int i=0; i<rhs->ncomp; i++) printf("%.16e\n", rhs_d[i]);
  const double exp1[] = {4.7846096908261949e-02,  1.1129581543468632e+01,  -5.7585569827277666e+01,
                         5.9560588230111733e-01,  7.6062596318149378e-02,  -4.7846096908267577e-02,
                         -6.0074992319614054e+01, 1.5172691672287849e+01,  -5.8100032068813675e+01,
                         1.1137189249580880e+01,  -5.3692684691349683e+01, 8.0972558232895941e-01,
                         -1.1129642524780866e+01, 5.7585824167964915e+01,  -5.9560588230111788e-01,
                         -7.6062596318153791e-02, 3.7635047936768952e-02,  -1.0760960170194545e-01,
                         4.7846096908271407e-02,  5.7189996974554013e+01,  -5.6146422591635876e+01,
                         1.4786786075664077e+01,  -5.3813684635071361e+01, 6.0075390757114057e+01,
                         -1.5172794879324631e+01, 5.8100419605111107e+01,  -1.1137277957753316e+01,
                         5.3693017133841963e+01,  -8.0972558232896119e-01, 1.0762075139543754e+01,
                         -5.7635132385211563e+01, 6.9454103716918636e-01,  -1.1145758679229720e+01,
                         4.9340697407626955e+01,  -5.3601358284631906e-01, -3.7635047936768341e-02,
                         1.0760960170194266e-01,  1.1129774967923705e+01,  -5.7586396064232744e+01,
                         5.1999999999999780e-01,  4.7846096908261637e-02,  6.0561573014319556e+01,
                         -5.7190514415222729e+01, 5.6146919734834157e+01,  -1.4822691071432827e+01,
                         5.4171924175342049e+01,  -5.1780624993834778e+01, 1.0514302957388166e+01,
                         -5.7387624982722720e+01, 5.1754603340810235e+01,  -1.1302157782850857e+01,
                         4.9497425209094281e+01,  -1.0722168241386290e+01, 5.7635639585472283e+01,
                         -6.9454103716918714e-01, 1.1145861582615426e+01,  -4.9741143368284426e+01,
                         5.3601358284631839e-01,  -6.0076211069614061e+01, 1.1361956112111372e+01,
                         -5.7819024819581642e+01, 1.1129872343717576e+01,  -5.7586847656791960e+01,
                         5.1999999999999780e-01,  -6.1119824704441584e+01, 5.9570849159348093e+01,
                         -5.2398621947041711e+01, 6.0526303325399581e+01,  -1.0029425051041128e+01,
                         5.8080914873297715e+01,  -5.9876746764562071e+01, 1.0817283983654010e+01,
                         -5.0190641399849568e+01, 6.0644442558139637e+01,  -6.0076548857584989e+01,
                         1.1362043582052166e+01,  -5.7819325881287774e+01, 6.0526487502390282e+01,
                         -6.7698831182366192e+01, 6.0644545971110574e+01};

  for (int i = 0; i < rhs->ncomp; ++i) {
    TEST_CHECK(gkyl_compare_double(rhs_d[i], exp1[i], 1e-12));
  }

  // clean up
  gkyl_dg_vlasov_vel_flux_surf_release(calc_vel_flux);

  gkyl_array_release(hamil);
  gkyl_array_release(gamma_inv);
  gkyl_array_release(poisson_tensor_conf);
  gkyl_array_release(pot_tot);
  gkyl_array_release(vel_flux_surf);
  gkyl_array_release(f_no_J);
  gkyl_array_release(rad);

  gkyl_array_release(fin);
  gkyl_array_release(rhs);
  gkyl_array_release(rhs_h);
  gkyl_array_release(cflrate);
  gkyl_array_release(vel_rate_surf);
  gkyl_array_release(qmem);

  gkyl_hyper_dg_release(slvr);
  gkyl_dg_eqn_release(eqn);
  gkyl_vlasov_velocity_map_release(vel_map);
  gkyl_vlasov_position_map_release(pos_map);

  if (use_gpu) {
    gkyl_array_release(fin_h);
    gkyl_array_release(qmem_h);
  }
}

void
test_hyper_dg_vlasov_1x2v_p2_ho()
{
  test_vlasov_1x2v_p2_(false);
}

void
test_hyper_dg_vlasov_1x2v_p2_dev()
{
  test_vlasov_1x2v_p2_(true);
}

void
test_hyper_dg_vlasov_2x3v_p1_ho()
{
  test_vlasov_2x3v_p1_(false);
}

void
test_hyper_dg_vlasov_2x3v_p1_dev()
{
  test_vlasov_2x3v_p1_(true);
}

#ifndef GKYL_HAVE_CUDA
int
hyper_dg_kernel_test(const gkyl_hyper_dg *slvr)
{
  return 0;
}
#endif

// Mock equation of the mask test: the volume term adds 1 and the surface term of each direction
// adds 10^(dir + 1) to the first component of the right-hand side of the cell; their rates are
// 0.5 and 0.25.
static double
mock_vol(
  const struct gkyl_dg_eqn *eqn, const double *xc, const double *dx, const int *idx,
  const double *qIn, double *GKYL_RESTRICT qRhsOut
)
{
  qRhsOut[0] += 1.0;
  return 0.5;
}

static double
mock_surf(
  const struct gkyl_dg_eqn *eqn, int dir, const double *xcL, const double *xcC, const double *xcR,
  const double *dxL, const double *dxC, const double *dxR, const int *idxL, const int *idxC,
  const int *idxR, const double *qInL, const double *qInC, const double *qInR,
  double *GKYL_RESTRICT qRhsOut
)
{
  qRhsOut[0] += dir == 0 ? 10.0 : 100.0;
  return 0.25;
}

static void
mock_free(const struct gkyl_ref_count *ref)
{
}

// With a mask the cells where it is false are left as they are (right-hand side and CFL rate),
// and the other cells get what they get without a mask. The mask is over the first direction
// alone: the index of a cell is read by its first entries, as a configuration-space mask is by
// the index of a phase-space cell.
void
test_hyper_dg_mask()
{
  int cells[] = {5, 4}, nghost[] = {1, 1};
  double lower[] = {0.0, 0.0}, upper[] = {1.0, 1.0};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 2, lower, upper, cells);
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, nghost, &local_ext, &local);
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, 2, 1);

  struct gkyl_dg_eqn eqn = {.num_equations = 1, .vol_term = mock_vol, .surf_term = mock_surf};
  eqn.ref_count = gkyl_ref_count_init(mock_free);
  eqn.on_dev = &eqn;
  int up_dirs[GKYL_MAX_DIM] = {0, 1}, zero_flux_flags[2 * GKYL_MAX_DIM] = {0};

  // Mask over the first direction: the cells with first index 2 and 4 are masked.
  struct gkyl_range conf_local, conf_local_ext;
  struct gkyl_rect_grid conf_grid;
  gkyl_rect_grid_init(&conf_grid, 1, lower, upper, cells);
  gkyl_create_grid_ranges(&conf_grid, nghost, &conf_local_ext, &conf_local);
  struct gkyl_array *indicator = gkyl_array_new(GKYL_DOUBLE, 1, conf_local_ext.volume);
  gkyl_array_clear(indicator, sqrt(2.0));
  for (int i = 2; i <= 4; i += 2) {
    double *ind = gkyl_array_fetch(indicator, gkyl_range_idx(&conf_local_ext, (int[]){i}));
    ind[0] = 0.0;
  }
  struct gkyl_dg_array_mask *mask = gkyl_dg_array_mask_new((struct gkyl_dg_array_mask_inp){
    .type = GKYL_DG_ARRAY_MASK_C0_GREATER,
    .threshold = 0.5,
    .conf_rng = &conf_local_ext,
    .conf_rng_ext = &conf_local_ext,
  });
  gkyl_dg_array_mask_advance(mask, indicator);

  struct gkyl_array *q = gkyl_array_new(GKYL_DOUBLE, basis.num_basis, local_ext.volume);
  gkyl_array_clear(q, 1.0);
  struct gkyl_array *rhs[2], *cflrate[2];
  for (int with_mask = 0; with_mask < 2; ++with_mask) {
    gkyl_hyper_dg *slvr =
      gkyl_hyper_dg_new(&grid, &basis, &eqn, 2, up_dirs, zero_flux_flags, 1, false);
    if (with_mask) {
      gkyl_hyper_dg_set_mask(slvr, mask);
    }
    rhs[with_mask] = gkyl_array_new(GKYL_DOUBLE, basis.num_basis, local_ext.volume);
    cflrate[with_mask] = gkyl_array_new(GKYL_DOUBLE, 1, local_ext.volume);
    gkyl_array_clear(rhs[with_mask], -7.0);
    gkyl_array_clear(cflrate[with_mask], 0.125);
    gkyl_hyper_dg_advance(slvr, &local, q, cflrate[with_mask], rhs[with_mask]);
    gkyl_hyper_dg_release(slvr);
  }

  int num_masked = 0, num_live = 0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local_ext, iter.idx);
    const double *rhs_plain = gkyl_array_cfetch(rhs[0], loc),
                 *rhs_mask = gkyl_array_cfetch(rhs[1], loc);
    const double *cfl_plain = gkyl_array_cfetch(cflrate[0], loc);
    const double *cfl_mask = gkyl_array_cfetch(cflrate[1], loc);
    // without a mask: the volume term and the surface term of both directions
    TEST_CHECK(rhs_plain[0] == -7.0 + 111.0 && cfl_plain[0] == 0.125 + 1.0);
    if (iter.idx[0] == 2 || iter.idx[0] == 4) {
      TEST_CHECK(rhs_mask[0] == -7.0 && cfl_mask[0] == 0.125);
      num_masked += 1;
    } else {
      TEST_CHECK(rhs_mask[0] == rhs_plain[0] && cfl_mask[0] == cfl_plain[0]);
      num_live += 1;
    }
  }
  TEST_CHECK(num_masked == 8 && num_live == 12);

  for (int i = 0; i < 2; ++i) {
    gkyl_array_release(rhs[i]);
    gkyl_array_release(cflrate[i]);
  }
  gkyl_array_release(q);
  gkyl_array_release(indicator);
  gkyl_dg_array_mask_release(mask);
}

TEST_LIST = {
  {"test_hyper_dg_vlasov_1x2v_p2_ho", test_hyper_dg_vlasov_1x2v_p2_ho},
  {"test_hyper_dg_vlasov_2x3v_p1_ho", test_hyper_dg_vlasov_2x3v_p1_ho},
  {"test_hyper_dg_mask", test_hyper_dg_mask},
#ifdef GKYL_HAVE_CUDA
  {"test_hyper_dg_vlasov_1x2v_p2_dev", test_hyper_dg_vlasov_1x2v_p2_dev},
  {"test_hyper_dg_vlasov_2x3v_p1_dev", test_hyper_dg_vlasov_2x3v_p1_dev},
#endif
  {NULL, NULL}
};
