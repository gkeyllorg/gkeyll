#include <acutest.h>
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_reduce.h>
#include <gkyl_basis.h>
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
test_vlasov_3x3v_p1_(bool use_gpu)
{
  // initialize grid and ranges
  int cdim = 3, vdim = 3;
  int pdim = cdim + vdim;

  int cells[] = {8, 8, 8, 8, 8, 8};
  int ghost[] = {1, 1, 1, 0, 0, 0};
  double lower[] = {0., 0., 0., -1., -1., -1.};
  double upper[] = {1., 1., 1., 1., 1., 1.};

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
  enum gkyl_field_id field_id = GKYL_FIELD_NULL;
  enum gkyl_model_id model_id = GKYL_MODEL_DEFAULT;

  // initialize arrays
  struct gkyl_array *fin, *rhs, *cflrate;
  struct gkyl_array *fin_h, *rhs_h;

  fin = mkarr1(use_gpu, basis.num_basis, phaseRange_ext.volume);
  rhs = mkarr1(use_gpu, basis.num_basis, phaseRange_ext.volume);
  cflrate = mkarr1(use_gpu, 1, phaseRange_ext.volume);
  struct gkyl_array *vel_rate_surf = mkarr1(use_gpu, vdim, phaseRange_ext.volume);
  gkyl_array_clear(vel_rate_surf, 0.0);
  struct gkyl_array *qmem = mkarr1(use_gpu, 8 * confBasis.num_basis, confRange_ext.volume);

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

  bool use_lo = false;
  // Sturcture pointers for input objects (but not used)
  int num_pt_indices[3] = {1, 6, 18};
  struct gkyl_array *poisson_tensor_conf =
    mkarr1(use_gpu, confBasis.num_basis * num_pt_indices[vdim - 1], confRange.volume);
  struct gkyl_array *pot_tot = mkarr1(use_gpu, confBasis.num_basis * 4, confRange_ext.volume);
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
    .has_E = false,
    .has_phi = false,
    .has_B = false,
    .has_rad = false,
    .use_lo = false,
    .use_gpu = use_gpu,
  };
  struct gkyl_dg_vlasov_vel_flux_surf *calc_vel_flux =
    gkyl_dg_vlasov_vel_flux_surf_inew(&inp_vel_flux);
  // Modal surface fluxes: one surface basis expansion per velocity direction.
  struct gkyl_array *vel_flux_surf = mkarr1(
    use_gpu, vdim * gkyl_dg_vlasov_vel_flux_surf_num_surf_basis(calc_vel_flux),
    phaseRange_ext.volume
  );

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
    .has_E = false,
    .has_phi = false,
    .has_B = false,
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
  // FIELD_NULL so only configuration space update, no velocity space update
  int up_dirs[GKYL_MAX_DIM] = {0, 1, 2};
  int zero_flux_flags[2 * GKYL_MAX_DIM] = {0, 0, 0, 0, 0, 0};
  int num_up_dirs = cdim;

  gkyl_hyper_dg *slvr;
  slvr =
    gkyl_hyper_dg_new(&phaseGrid, &basis, eqn, num_up_dirs, up_dirs, zero_flux_flags, 1, use_gpu);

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
  int idx[] = {1, 1, 1, 1, 1, 1};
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

  static const double expected_cell1[] = {
    3.8735549798502347e+00,  1.6923259934263974e+01,  -4.5024121582866883e+00,
    4.5694536289262144e+00,  -1.2809694827016858e+00, 7.7298686956929474e-01,
    3.8707333299092475e+00,  2.5991581955790753e+01,  -2.5529152718516894e+01,
    1.8443019495194608e+01,  -1.3650095908647003e+01, 4.7052290119396787e+00,
    -4.2427986647024056e+00, 1.2065971250129966e+01,  -4.2906812528374738e+00,
    4.5174058930246295e+00,  -7.2047499803576098e-01, 1.6926100358493180e+01,
    -4.5052478464394632e+00, 3.8767375772326380e+00,  -1.0736543120809490e+00,
    7.5157489956651069e-01,  3.8038463062984542e+00,  7.6222447387632908e-01,
    3.8738880304476258e+00,  2.9748729532631383e+01,  -2.7168188560390828e+01,
    2.6665759567906765e+01,  -1.8518658929680697e+01, 2.5290688269740361e+01,
    -2.5557414504259867e+01, 1.7342119737760271e+01,  -1.1247187737594531e+01,
    4.5328623206558447e+00,  -4.7995877477887605e+00, 2.5990883318842744e+01,
    -2.4836479130109545e+01, 1.7750339065319579e+01,  -1.3295179923346877e+01,
    4.7080759899064342e+00,  -3.5536703886329928e+00, 1.2068824993920186e+01,
    -4.3293041711346136e+00, 3.8282773900226044e+00,  -7.1971893921274988e-01,
    1.6843565253999479e+01,  -6.1831142802076728e+00, 4.6237038749896691e+00,
    -5.6772855246380394e-01, 1.2074465556593925e+01,  -5.0743930990992885e+00,
    4.5218915730636731e+00,  -7.6453387495308700e-01, 6.9353690522169731e-01,
    3.8725338749530849e+00,  1.6922989697166148e+01,  -4.5021270363772343e+00,
    4.6512747956006670e+00,  -9.9889372924145114e-01, 7.4485961079802065e-01,
    -3.2174992774256076e+01, 2.6781220074418908e+01,  -2.4069676641200019e+01,
    2.4830098317257875e+01,  -1.2816831717278324e+01, 2.9059694262402608e+01,
    -2.7167516338852600e+01, 2.5973111118383855e+01,  -1.7468229941381850e+01,
    2.5290012436132567e+01,  -2.4828986934129556e+01, 1.6649459592893983e+01,
    -1.1285826530493665e+01, 4.1779484134385934e+00,  -3.7884759767521614e+00,
    2.7424202360262395e+01,  -2.5327315994689243e+01, 2.0001584123123671e+01,
    -1.0352262677988259e+01, 7.1884495415130898e+00,  -5.1395673184182904e+00,
    2.6078476042666779e+01,  -2.5525973970355487e+01, 1.8125898376825006e+01,
    -1.2070498485218033e+01, 5.0704275505312504e+00,  -4.5259243325421963e+00,
    1.1953868177250644e+01,  -6.6681352939361123e+00, 4.5312530708413146e+00,
    -5.4463454169621872e-01, 1.6924254605395930e+01,  -4.9894598213484853e+00,
    4.9744356141391650e+00,  -9.9547398262893483e-01, 2.5991851665179365e+01,
    -2.5611108099349678e+01, 1.8524956955523791e+01,  -1.2473287891140052e+01,
    4.9871422251000403e+00,  -4.6063975850212886e+00, 1.2073297986853779e+01,
    -5.0271523208137605e+00, 4.6064004342605473e+00,  -7.6795362156560465e-01,
    3.4092554196712541e+01,  -2.9490600166174449e+01, 2.7529867821577927e+01,
    -2.7505646215604774e+01, 2.6147961322577022e+01,  -1.3713069623860004e+01,
    3.2844717024666494e+01,  -2.5068826323756145e+01, 2.4519265084179864e+01,
    -2.1753228900795055e+01, 2.9150073029617722e+01,  -2.6023735540015281e+01,
    2.7520253518873865e+01,  -1.5221239158605798e+01, 2.5764432382861195e+01,
    -2.5875481212922253e+01, 1.3544569664285033e+01,  -9.9198279659001631e+00,
    1.2130737894562689e+01,  -9.5043841918822647e+00, 2.3795161046421963e+01,
    -2.3780137200667447e+01, 1.3907187153117668e+01,  -1.2038070350955492e+01,
    9.9727093257552966e+00,  -8.8907412060061723e+00, 2.9830399521909868e+01,
    -2.5991922808009186e+01, 2.5571178504092188e+01,  -1.8525028882576581e+01,
    2.5991938939942550e+01,  -2.5611189419298128e+01, 1.8125039797782524e+01,
    -1.2073332797113553e+01, 4.9871866236367737e+00,  -4.6064360287432864e+00,
    3.3164210794897834e+01,  -3.3198585144073562e+01, 3.3999201593176799e+01,
    -3.5616478941123042e+01, 2.1489911065584572e+01,  -2.2001330035277430e+01,
    2.0062079775846090e+01,  -3.5032877987546058e+01, 2.0430023410351584e+01,
    -2.0010299934817962e+01, 1.7294609279318355e+01,  -3.1437829710514279e+01,
    2.7599557208647774e+01,  -2.5947053454861944e+01, 2.6096198053254057e+01,
    -1.3675330422116030e+01, 3.0805481472035034e+01,  -3.5001137447293964e+01,
    3.4056629363959409e+01
  };

  const double expected_cell2[] = {
    7.0283701215299155e-01,  4.7810177739417178e+01,  -3.2844580569657495e+01,
    4.8194435172957135e+01,  -3.4324806386044844e+00, 3.2822689018720497e+00,
    7.0001536221200955e-01,  8.1249946033444388e+01,  -9.6208895289134347e+01,
    8.6439449432117854e+01,  -3.8750924796344250e+01, 3.3266601598386181e+01,
    -4.8225551085133311e+01, 4.2952885334080236e+01,  -2.9241653845249136e+01,
    4.8142387437055575e+01,  -3.5875279067384795e+00, 4.7813013427569963e+01,
    -3.2847411570310271e+01, 4.4249090882534965e+01,  -3.2251654679837416e+00,
    3.2608569318692751e+00,  6.7535746220124615e-01,  3.2715065061790893e+00,
    7.0317006275038241e-01,  1.2612278209762573e+02,  -7.7440455306985797e+01,
    9.2359410222583350e+01,  -8.6157312423797748e+01, 7.7296411574111744e+01,
    -9.6237150985636177e+01, 8.2885914990642362e+01,  -4.6404658714794842e+01,
    2.9126058470261288e+01,  -4.8066798415419733e+01, 8.1249232427547923e+01,
    -9.2263586696174897e+01, 8.2494132560389232e+01,  -3.9111541503401384e+01,
    3.3269440373227944e+01,  -4.4283794570335289e+01, 4.2955732312047004e+01,
    -2.9280268560421266e+01, 4.4200630695324932e+01,  -3.5867718479154682e+00,
    4.8234552329824837e+01,  -4.1756138524686087e+01, 4.8206456295420558e+01,
    -3.8347814611665179e+00, 4.2961370844973693e+01,  -3.3661904068302270e+01,
    4.8146873117094621e+01,  -3.2738159072558473e+00, 3.2450480611244821e+00,
    7.0181590725585186e-01,  4.7809892617507728e+01,  -3.2844279627435533e+01,
    4.8660177024569279e+01,  -3.5081757615442100e+00, 3.2541416431007741e+00,
    -1.3155158018077086e+02, 1.3025188370500774e+02,  -8.1061496435496849e+01,
    1.0035737704321129e+02,  -7.7918388178591641e+01, 1.2218109908922136e+02,
    -7.7439759973930990e+01, 8.8414122141565286e+01,  -8.2569785230820202e+01,
    7.7295716241056951e+01,  -9.2256087396080261e+01, 7.8940614888297461e+01,
    -4.6443299428307711e+01, 2.9486674597093966e+01,  -4.4518600158454454e+01,
    9.0544172166960678e+01,  -9.6595586386750853e+01, 9.5313321109104592e+01,
    -5.0284339865902425e+01, 4.1907358300617318e+01,  -4.8006777986049272e+01,
    8.1720723902467796e+01,  -9.6205701317870137e+01, 8.7306227318998424e+01,
    -4.2957409693693343e+01, 3.3657928265827977e+01,  -4.8150905876573141e+01,
    4.3344851017000444e+01,  -4.2102583169121516e+01, 4.8114005491272216e+01,
    -3.8116874503989320e+00, 4.7811152451369907e+01,  -3.2915522550469476e+01,
    4.7799417158170087e+01,  -3.5047560149316905e+00, 8.1250172032150829e+01,
    -9.6674753425472616e+01, 8.6905281796134702e+01,  -4.2560198084741842e+01,
    3.3190718153896576e+01,  -4.8615299813989914e+01, 4.2960194141371865e+01,
    -3.3230727370704038e+01, 4.8615302663229158e+01,  -3.2772356538683591e+00,
    1.3990429604426646e+02,  -1.3487120318089515e+02, 1.3425315230357404e+02,
    -8.1746037853075578e+01, 8.9165940349504211e+01,  -8.1351699094539555e+01,
    1.4426901025254443e+02,  -9.8160965867566304e+01, 1.1303281420310653e+02,
    -1.0433805289426479e+02, 1.4353037403842524e+02,  -8.1665979066005576e+01,
    1.0533452056921111e+02,  -9.0874655694205558e+01, 8.1611285400065356e+01,
    -9.7005181488841885e+01, 8.1583195912308327e+01,  -4.9990475269956306e+01,
    4.6849633763041915e+01,  -5.2510158924118755e+01, 8.9786662781354778e+01,
    -1.0467056758762453e+02, 8.2287503204666095e+01,  -4.2263538519921674e+01,
    3.8560197150427015e+01,  -5.2654286814642624e+01, 1.2658832615576043e+02,
    -8.1250238593523605e+01, 9.6634830088601831e+01,  -8.6905342883343749e+01,
    8.1250243866961085e+01,  -9.6674831024218150e+01, 8.7305352919643425e+01,
    -4.2960235210018354e+01, 3.3190750833683317e+01,  -4.8615338257711912e+01,
    1.5076970710821314e+02,  -1.4390732072914179e+02, 1.4771805372738842e+02,
    -1.5572043543748967e+02, 7.7198186046882398e+01,  -1.0054268586902181e+02,
    9.5950773942208855e+01,  -1.5605699240763141e+02, 9.3588206467392055e+01,
    -1.0897382410961353e+02, 9.9314708559801133e+01,  -1.3546885159141107e+02,
    1.3470675194363960e+02,  -8.1205356029240377e+01, 9.7021278807334710e+01,
    -8.2055637977570711e+01, 1.5148641714309676e+02,  -1.5602524724623598e+02,
    1.4777548323820341e+02
  };

  //printf("\nfirst cell rhs\n");
  //for(int i=0; i<rhs->ncomp; i++) printf("%.16e\n", rhs_d[i]);
  //for(int i=0; i<rhs->ncomp; i++) printf("  TEST_CHECK( gkyl_compare_double(rhs_d[%d], %.16e, 1e-12) );\n", i, rhs_d[i]);
  for (int i = 0; i < rhs->ncomp; ++i) {
    TEST_CHECK(gkyl_compare_double(rhs_d[i], expected_cell1[i], 1e-12));
  }

  /*   // get linear index of some other cell */
  /*   // 1-indexed for interfacing with G2 Lua layer */
  int idx2[] = {6, 3, 5, 8, 2, 1};
  int linl2 = gkyl_range_idx(&phaseRange, idx2);
  rhs_d = gkyl_array_fetch(rhs_h, linl2);

  //printf("second cell rhs\n");
  //for(int i=0; i<rhs->ncomp; i++) printf("%.16e\n", rhs_d[i]);
  //for(int i=0; i<rhs->ncomp; i++) printf("  TEST_CHECK( gkyl_compare_double(rhs_d[%d], %.16e, 1e-12) );\n", i, rhs_d[i]);
  for (int i = 0; i < rhs->ncomp; ++i) {
    TEST_CHECK(gkyl_compare_double(rhs_d[i], expected_cell2[i], 1e-12));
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
  gkyl_array_release(qmem);

  gkyl_array_release(fin);
  gkyl_array_release(rhs);
  gkyl_array_release(rhs_h);
  gkyl_array_release(cflrate);
  gkyl_array_release(vel_rate_surf);

  gkyl_hyper_dg_release(slvr);
  gkyl_dg_eqn_release(eqn);
  gkyl_vlasov_velocity_map_release(vel_map);
  gkyl_vlasov_position_map_release(pos_map);

  if (use_gpu) {
    gkyl_array_release(fin_h);
  }
}

void
test_hyper3x_dg_vlasov_3x3v_p1_ho()
{
  test_vlasov_3x3v_p1_(false);
}

TEST_LIST = {{"test_hyper3x_dg_vlasov_3x3v_p1_ho", test_hyper3x_dg_vlasov_3x3v_p1_ho}, {NULL, NULL}};
