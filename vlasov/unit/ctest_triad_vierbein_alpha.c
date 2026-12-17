#include <acutest.h>

#include <math.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_rio.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_eval_on_nodes.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_vlasov_triad_geom.h>
#include <gkyl_vlasov_triad_geom_priv.h>
#include <gkyl_util.h>

#include <gkyl_vlasov_kernels.h>
#include <gkyl_flux_vlasov_kernels.h>
#include <gkyl_nc_hamil_gen_vol_comps_kernels.h>

#include "ctest_triad_preset_ref.h"

// allocate array (filled with zeros)
static struct gkyl_array *
mkarr(long nc, long size)
{
  struct gkyl_array *a = gkyl_array_new(GKYL_DOUBLE, nc, size);
  return a;
}

void
test_triad_2x2v_rphi_ks_pnt_alpha_p2()
{
  // poylnomial order for this test is fixed to 2
  int poly_order = 2;

  // Black hole parameters
  struct triad_preset_ctx geom;
  geom.mass_bh = 0.7;
  geom.spin_bh = 0.2;

  double lower[] = {1.2, 1.0, 1.0, 1.0}, upper[] = {1.201, 1.001, 1.001, 1.001};
  int cells[] = {2, 2, 2, 2};
  int vdim = 2, cdim = 2;
  int ndim = cdim + vdim;

  double confLower[] = {lower[0], lower[1]}, confUpper[] = {upper[0], upper[1]};
  int confCells[] = {cells[0], cells[1]};
  double velLower[] = {lower[2], lower[3]}, velUpper[] = {upper[2], upper[3]};
  int velCells[] = {cells[2], cells[3]};

  // grids
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);
  struct gkyl_rect_grid confGrid;
  gkyl_rect_grid_init(&confGrid, cdim, confLower, confUpper, confCells);

  struct gkyl_rect_grid vel_grid;
  gkyl_rect_grid_init(&vel_grid, vdim, velLower, velUpper, velCells);

  // velocity range
  int velGhost[] = {0, 0};
  struct gkyl_range velLocal, velLocal_ext;
  gkyl_create_grid_ranges(&vel_grid, velGhost, &velLocal_ext, &velLocal);

  // basis functions
  struct gkyl_basis basis, confBasis, velBasis;
  gkyl_cart_modal_serendip(&basis, ndim, poly_order);
  gkyl_cart_modal_serendip(&confBasis, cdim, poly_order);
  gkyl_cart_modal_serendip(&velBasis, vdim, poly_order);

  int confGhost[] = {0, 0};
  struct gkyl_range confLocal, confLocal_ext; // local, local-ext conf-space ranges
  gkyl_create_grid_ranges(&confGrid, confGhost, &confLocal_ext, &confLocal);

  int ghost[] = {confGhost[0], confGhost[1], 0, 0};
  struct gkyl_range local, local_ext; // local, local-ext phase-space ranges
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  // Construct the input map
  struct gkyl_vlasov_triad_geom_inp inp_triad_geom = {0};
  inp_triad_geom.use_vierbein = true;
  inp_triad_geom.eval_vierbein = eval_ks_rphi_vierbein_2v;
  inp_triad_geom.eval_vierbein_gradient = eval_ks_rphi_vierbein_gradient_2v;
  inp_triad_geom.eval_vierbein_ctx = &geom;
  inp_triad_geom.eval_vierbein_gradient_ctx = &geom;

  // Make the memory for arrays (modal)
  struct gkyl_array *conf_poisson_tensor; // Configuration space Poisson tensor representation

  // Size of the PT
  int num_pt_indices[3] = {1, 6, 18};

  // Allocate arrays for covariant tangent basis
  conf_poisson_tensor = mkarr(confBasis.num_basis * num_pt_indices[vdim - 1], confLocal_ext.volume);

  // Construct the Geometry for this configuration
  gkyl_vlasov_triad_geom_new(
    &confGrid, &confLocal, confBasis, &grid, &local, basis, inp_triad_geom, conf_poisson_tensor
  );

  // Iterate over the grid, conf space, checking output
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &confLocal);
  while (gkyl_range_iter_next(&iter)) {
    const double *conf_poisson_tensor_d =
      gkyl_array_cfetch(conf_poisson_tensor, gkyl_range_idx(&confLocal, iter.idx));

    int NC = confBasis.num_basis;

    // index size of the symmetric vierbein
    int n_sym = vdim * (vdim + 1) / 2;

    // Double precision values of the expected output
    // pt at the first and second points of conflocal
    double conf_pt_pnt1_vals[48] = {
      1.3990803240680054e+00,  3.3176833567124934e-05,  0.0000000000000000e+00,
      1.8503717077085947e-17,  -9.3276956036030042e-10, 1.7512491364119772e-16,
      0.0000000000000000e+00,  -3.2911609164484709e-21,

      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00,  0.0000000000000000e+00,

      3.9692086609389443e-01,  -1.0487674644351296e-04, 0.0000000000000000e+00,
      4.6259292692714869e-18,  1.7891344467835711e-08,  4.1426489096133288e-17,
      0.0000000000000000e+00,  1.0329954708191158e-20,

      1.6183555341350859e+00,  -1.8060200441641860e-04, 0.0000000000000000e+00,
      1.8503717077085947e-17,  1.6847606635877361e-08,  1.9280765146235519e-16,
      0.0000000000000000e+00,  1.7188969111505077e-20,

      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00,  0.0000000000000000e+00,

      1.0817126055051436e+00,  -7.9272363467724853e-05, 0.0000000000000000e+00,
      -1.8503717077085947e-17, 3.6829368760625746e-09,  1.4224624031300377e-16,
      0.0000000000000000e+00,  6.0156007343536001e-21
    };

    double conf_pt_pnt2_vals[48] = {
      1.3990803240680054e+00,  3.3176833567124934e-05,  0.0000000000000000e+00,
      1.8503717077085947e-17,  -9.3276956036030042e-10, 1.7512491364119772e-16,
      0.0000000000000000e+00,  -3.2911609164484709e-21,

      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00,  0.0000000000000000e+00,

      3.9692086609389443e-01,  -1.0487674644351296e-04, 0.0000000000000000e+00,
      4.6259292692714869e-18,  1.7891344467835711e-08,  4.1426489096133288e-17,
      0.0000000000000000e+00,  1.0329954708191158e-20,

      1.6183555341350859e+00,  -1.8060200441641860e-04, 0.0000000000000000e+00,
      1.8503717077085947e-17,  1.6847606635877361e-08,  1.9280765146235519e-16,
      0.0000000000000000e+00,  1.7188969111505077e-20,

      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00,  0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00,  0.0000000000000000e+00,

      1.0817126055051436e+00,  -7.9272363467724853e-05, 0.0000000000000000e+00,
      -1.8503717077085947e-17, 3.6829368760625746e-09,  1.4224624031300377e-16,
      0.0000000000000000e+00,  6.0156007343536001e-21
    };

    double conf_pt_pnt3_vals[48] = {
      1.3991952394713603e+00, 3.3169604060131078e-05,  0.0000000000000000e+00,
      0.0000000000000000e+00, -9.3388015985165382e-10, 1.3263907734892507e-16,
      0.0000000000000000e+00, -3.7285956152066073e-21,

      0.0000000000000000e+00, 0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00, 0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00, 0.0000000000000000e+00,

      3.9655780228847720e-01, -1.0473827866276369e-04, 0.0000000000000000e+00,
      0.0000000000000000e+00, 1.7860890751039317e-08,  4.8318316691180880e-17,
      0.0000000000000000e+00, 1.2110991263297047e-20,

      1.6177301364009118e+00, -1.8047156692642147e-04, 0.0000000000000000e+00,
      1.8503717077085947e-17, 1.6831210840960943e-08,  1.9600134683438957e-16,
      0.0000000000000000e+00, 1.4555961633709632e-20,

      0.0000000000000000e+00, 0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00, 0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00, 0.0000000000000000e+00,

      1.0814380474014844e+00, -7.9243829604363383e-05, 0.0000000000000000e+00,
      1.8503717077085947e-17, 3.6844733812107211e-09,  1.0469504353206486e-16,
      0.0000000000000000e+00, 8.0143673105991150e-21
    };

    double conf_pt_pnt4_vals[48] = {
      1.3991952394713603e+00, 3.3169604060131078e-05,  0.0000000000000000e+00,
      0.0000000000000000e+00, -9.3388015985165382e-10, 1.3263907734892507e-16,
      0.0000000000000000e+00, -3.7285956152066073e-21,

      0.0000000000000000e+00, 0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00, 0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00, 0.0000000000000000e+00,

      3.9655780228847720e-01, -1.0473827866276369e-04, 0.0000000000000000e+00,
      0.0000000000000000e+00, 1.7860890751039317e-08,  4.8318316691180880e-17,
      0.0000000000000000e+00, 1.2110991263297047e-20,

      1.6177301364009118e+00, -1.8047156692642147e-04, 0.0000000000000000e+00,
      1.8503717077085947e-17, 1.6831210840960943e-08,  1.9600134683438957e-16,
      0.0000000000000000e+00, 1.4555961633709632e-20,

      0.0000000000000000e+00, 0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00, 0.0000000000000000e+00,  0.0000000000000000e+00,
      0.0000000000000000e+00, 0.0000000000000000e+00,

      1.0814380474014844e+00, -7.9243829604363383e-05, 0.0000000000000000e+00,
      1.8503717077085947e-17, 3.6844733812107211e-09,  1.0469504353206486e-16,
      0.0000000000000000e+00, 8.0143673105991150e-21
    };

    for (int k = 0; k < num_pt_indices[vdim - 1]; ++k) {
      for (int m = 0; m < NC; ++m) {
        int test_idx = k * NC + m;
        double expected = 0;
        if (iter.idx[0] == 1 && iter.idx[1] == 1) {
          expected = conf_pt_pnt1_vals[test_idx];
        }
        if (iter.idx[0] == 1 && iter.idx[1] == 2) {
          expected = conf_pt_pnt2_vals[test_idx];
        }
        if (iter.idx[0] == 2 && iter.idx[1] == 1) {
          expected = conf_pt_pnt3_vals[test_idx];
        }
        if (iter.idx[0] == 2 && iter.idx[1] == 2) {
          expected = conf_pt_pnt4_vals[test_idx];
        }
        //printf("conf_poisson_tensor_d[%d]: %1.16e\n",test_idx,conf_poisson_tensor_d[test_idx]);
        TEST_CHECK(gkyl_compare_double(conf_poisson_tensor_d[test_idx], expected, 1e-6));
      }
    }
  }

  double hamil_d_vals[48] = {
    2.3836805051691261e+00,  2.2125885210869066e-04,  2.0297939467382067e-16,
    -2.1787783026158773e-04, 3.3547270399904945e-04,  -6.1679056923619812e-18,
    4.2535850742887576e-08,  1.8503717077085941e-17,  -1.7936395850052613e-08,
    0.0000000000000000e+00,  -1.0895951166014742e-08, 1.2097411198690160e-09,
    -2.8864298907599050e-16, 9.7431992517756191e-09,  9.7431992714041419e-09,
    -7.1220840236428317e-18, 0.0000000000000000e+00,  -3.5271408918688759e-13,
    -3.5610420118214158e-18, 9.5552784109983500e-18,  -6.2899961480214613e-21,
    -2.7377592510366328e-12, 8.7257924798946858e-21,  3.1541972374994392e-13,
    0.0000000000000000e+00,  3.3822818892907041e-12,  3.8211263262325285e-17,
    1.5287460419430548e-16,  3.1541973405705940e-13,  0.0000000000000000e+00,
    1.3378262354645680e-16,  -6.1679056923619812e-18, -5.5167425627717169e-18,
    -6.7041265144117166e-25, 5.5167425627717169e-18,  5.5167425627717169e-18,
    -5.5167428909057567e-18, 3.3100455376996530e-17,  2.2066970251453096e-17,
    -1.6550228056652994e-17, -5.5167425627717169e-18, 5.5167425627717169e-18,
    -1.6550227925035594e-17, 0.0000000000000000e+00,  6.3701856073322325e-18,
    -6.3701856073294107e-18, 0.0000000000000000e+00,  6.3701856073322325e-18
  };

  const double alpha_r_vals[48] = {
    -2.6408740533821340e-01, -2.6409932116103646e-01, -2.6411486798161937e-01,
    -2.6412678380353216e-01, -2.6406357965170174e-01, -2.6407549547410586e-01,
    -2.6409104229414221e-01, -2.6410295811563611e-01, -2.6403249378435439e-01,
    -2.6404440960621195e-01, -2.6405995642553520e-01, -2.6407187224648254e-01,
    -2.6400866809784274e-01, -2.6402058391928140e-01, -2.6403613073805804e-01,
    -2.6404804655858649e-01, -2.6408740533811409e-01, -2.6409932116094853e-01,
    -2.6411486798157940e-01, -2.6412678380355425e-01, -2.6406357965160537e-01,
    -2.6407549547403186e-01, -2.6409104229413050e-01, -2.6410295811569751e-01,
    -2.6403249378426186e-01, -2.6404440960615611e-01, -2.6405995642556035e-01,
    -2.6407187224659512e-01, -2.6400866809775309e-01, -2.6402058391923944e-01,
    -2.6403613073811150e-01, -2.6404804655873831e-01, -2.6408740533814840e-01,
    -2.6409932116089857e-01, -2.6411486798146261e-01, -2.6412678380341925e-01,
    -2.6406357965164345e-01, -2.6407549547400011e-01, -2.6409104229405056e-01,
    -2.6410295811561380e-01, -2.6403249378430493e-01, -2.6404440960614800e-01,
    -2.6405995642552860e-01, -2.6407187224657824e-01, -2.6400866809780005e-01,
    -2.6402058391924954e-01, -2.6403613073811660e-01, -2.6404804655877262e-01
  };

  const double alpha_phi_vals[48] = {
    3.9531939129396354e-01, 3.9534357503810791e-01, 3.9537512807083985e-01, 3.9539931181523680e-01,
    3.9531236733106656e-01, 3.9533655107577498e-01, 3.9536810410924267e-01, 3.9539228785420366e-01,
    3.9530320302171318e-01, 3.9532738676715734e-01, 3.9535893980158515e-01, 3.9538312354728194e-01,
    3.9529617905991754e-01, 3.9532036280592592e-01, 3.9535191584108947e-01, 3.9537609958735032e-01,
    3.9528039143163562e-01, 3.9530457391225848e-01, 3.9533612529642431e-01, 3.9536030777726378e-01,
    3.9527336703952820e-01, 3.9529754952064217e-01, 3.9532910090544843e-01, 3.9535328338677894e-01,
    3.9526420217011771e-01, 3.9528838465187210e-01, 3.9531993603751425e-01, 3.9534411851948525e-01,
    3.9525717777902358e-01, 3.9528136026126920e-01, 3.9531291164755178e-01, 3.9533709413001383e-01,
    3.9522951947662571e-01, 3.9525370030892004e-01, 3.9528524954244681e-01, 3.9530943037491079e-01,
    3.9522249452501701e-01, 3.9524667535770713e-01, 3.9527822459175010e-01, 3.9530240542460993e-01,
    3.9521332892553851e-01, 3.9523750975874483e-01, 3.9526905899346154e-01, 3.9529323982683756e-01,
    3.9520630397482820e-01, 3.9523048480843054e-01, 3.9526203404366339e-01, 3.9528621487743526e-01
  };

  const double alpha_vr_vals[48] = {
    4.6310587028971728e-02, 4.6389594628827413e-02, 4.6492683654169309e-02, 4.6571700713760537e-02,
    4.6310587029215686e-02, 4.6389594629061830e-02, 4.6492683654407910e-02, 4.6571700714014910e-02,
    4.6310587029540148e-02, 4.6389594629357427e-02, 4.6492683654687270e-02, 4.6571700714298447e-02,
    4.6310587029793585e-02, 4.6389594629575995e-02, 4.6492683654876965e-02, 4.6571700714478602e-02,
    4.6265923395822098e-02, 4.6344918582929939e-02, 4.6447991412818079e-02, 4.6526996059225750e-02,
    4.6265923396033026e-02, 4.6344918583130758e-02, 4.6447991413022256e-02, 4.6526996059445193e-02,
    4.6265923396327180e-02, 4.6344918583395130e-02, 4.6447991413269406e-02, 4.6526996059695631e-02,
    4.6265923396567168e-02, 4.6344918583599626e-02, 4.6447991413444245e-02, 4.6526996059860243e-02,
    4.6207664755610528e-02, 4.6286643749007837e-02, 4.6389695450254995e-02, 4.6468683902383630e-02,
    4.6207664755765480e-02, 4.6286643749151861e-02, 4.6389695450401343e-02, 4.6468683902544411e-02,
    4.6207664756003387e-02, 4.6286643749358945e-02, 4.6389695450589775e-02, 4.6468683902735036e-02,
    4.6207664756213060e-02, 4.6286643749532320e-02, 4.6389695450732446e-02, 4.6468683902866716e-02
  };

  const double alpha_vphi_vals[48] = {
    2.0420041921796164e-01, 2.0418199524199496e-01, 2.0415795709842455e-01, 2.0413953312245009e-01,
    2.0420041921869206e-01, 2.0418199524286273e-01, 2.0415795709947154e-01, 2.0413953312363448e-01,
    2.0420041921978541e-01, 2.0418199524413536e-01, 2.0415795710097798e-01, 2.0413953312532007e-01,
    2.0420041922073104e-01, 2.0418199524521832e-01, 2.0415795710224019e-01, 2.0413953312671965e-01,
    2.0415093581463845e-01, 2.0413251251901363e-01, 2.0410847526308018e-01, 2.0409005196741825e-01,
    2.0415093581537710e-01, 2.0413251251985567e-01, 2.0410847526405718e-01, 2.0409005196849866e-01,
    2.0415093581645566e-01, 2.0413251252106915e-01, 2.0410847526544670e-01, 2.0409005197002311e-01,
    2.0415093581737023e-01, 2.0413251252208714e-01, 2.0410847526659964e-01, 2.0409005197127947e-01,
    2.0408638987744465e-01, 2.0406796746946859e-01, 2.0404393137164392e-01, 2.0402550896359251e-01,
    2.0408638987823235e-01, 2.0406796747031541e-01, 2.0404393137256790e-01, 2.0402550896457564e-01,
    2.0408638987934158e-01, 2.0406796747150180e-01, 2.0404393137385496e-01, 2.0402550896593977e-01,
    2.0408638988025418e-01, 2.0406796747247352e-01, 2.0404393137490381e-01, 2.0402550896704780e-01
  };

  // Volume-term characteristic expansions (modal), extracted from the printed alpha_vol_* output

  const double alpha_r_vol_vals[48] = {
    -1.0559571900306031e+00, 1.8111215323749351e-04,  8.9678492832548271e-14,
    1.0558928731605351e-04,  -5.2807842010631572e-05, -3.4529988154970672e-14,
    5.9221480758078714e-09,  1.4177292230298710e-18,  -2.9616977593756765e-09,
    -1.7259499874978218e-14, 1.6567329309838787e-12,  -8.1922376594061027e-09,
    -8.9885648921680920e-17, 0.0000000000000000e+00,  6.4838312965411616e-13,
    5.9786207103866461e-14,  -2.9892857994211051e-14, -1.7931933438184578e-13,
    -5.9786205743033235e-14, -2.6737933753591017e-14, 2.6042046268119025e-20,
    2.1044850901631791e-15,  1.3216764241553770e-20,  0.0000000000000000e+00,
    0.0000000000000000e+00,  1.5937319002817541e-13,  1.0694807740610990e-13,
    0.0000000000000000e+00,  -8.0196237835350274e-14, 7.3211219935002572e-19,
    0.0000000000000000e+00,  -1.4177291777991104e-18, 1.2680555665531004e-18,
    1.7948501115956317e-25,  0.0000000000000000e+00,  3.0872829860665985e-14,
    -3.0870927760706500e-14, -3.8052712129035932e-18, 2.0737661849083202e-28,
    0.0000000000000000e+00,  0.0000000000000000e+00,  3.0873463871682705e-14,
    0.0000000000000000e+00,  0.0000000000000000e+00,  3.9859576979800970e-23,
    -2.3161708731792266e-29, 0.0000000000000000e+00,  0.0000000000000000e+00
  };

  const double alpha_phi_vol_vals[48] = {
    1.5811332326806318e+00,  -1.7279224110467473e-04, 2.5444720823025249e-14,
    -3.1128500100422985e-05, 1.0715644434273017e-04,  -9.7826871546197976e-15,
    -2.1059330894122190e-09, -1.9964351108803407e-14, -6.2025403501607056e-09,
    -4.9018172968496384e-15, 2.1471176308926849e-12,  1.7487299382630338e-08,
    2.1442624432661434e-13,  8.5704801377582374e-13,  1.8395367032554520e-13,
    -1.7618106439160575e-14, 6.0674898568301578e-14,  -2.5866477393447052e-13,
    -1.6970334043397408e-14, 2.3344611655413179e-14,  -3.0951581181188226e-14,
    8.6811077689219490e-13,  1.2371468276326527e-13,  -9.2878671083517017e-14,
    -3.0927675393284789e-14, 3.6165228300864726e-13,  3.0343842361504411e-14,
    0.0000000000000000e+00,  -2.2804741261940462e-14, -2.3143120438003004e-18,
    0.0000000000000000e+00,  7.9859396879620345e-14,  3.5711646355947540e-14,
    -3.5726009379429147e-14, 3.4514048675766453e-18,  8.7539424189822093e-15,
    -8.7668583080146652e-15, 3.2772592911612320e-17,  2.4967066423498513e-28,
    0.0000000000000000e+00,  0.0000000000000000e+00,  8.7588412972573712e-15,
    0.0000000000000000e+00,  0.0000000000000000e+00,  -7.9714426594426409e-18,
    -3.0174997937381973e-29, 0.0000000000000000e+00,  0.0000000000000000e+00
  };

  const double alpha_vr_vol_vals[48] = {
    1.8504147328000428e-01,  -1.9791281338663253e-04, 9.1733384846622205e-13,
    -2.4699150488089811e-04, 3.5003007762454664e-04,  -1.0379755822992676e-13,
    2.6452029140065613e-08,  2.1146727015957857e-14,  -6.0931728710798165e-08,
    -1.1749118490921935e-13, -4.1825689901536043e-09, 2.1801610679684112e-08,
    1.4328272495894806e-13,  -1.5281264883508002e-09, 9.0106419127937796e-09,
    3.6676226219658192e-14,  3.4421013532970171e-15,  -2.0738249254581132e-13,
    -3.7965237659823122e-14, 2.0675137801200282e-14,  -2.0687795505080536e-14,
    8.4598702721405151e-13,  8.2710914794526853e-14,  -1.0590980003080979e-13,
    -4.7414502276767753e-14, 2.3447333356794778e-12,  2.6757918122257742e-14,
    8.7879676494600170e-14,  -4.7500884448669577e-13, -2.6737204468961419e-14,
    8.0358643216494781e-14,  3.9540547014156870e-15,  2.3878870266323206e-14,
    -2.3882148755670709e-14, 8.8128995792950265e-19,  -5.3287281616908463e-18,
    -2.3512561776170470e-18, -8.7501551842081085e-15, 3.0885399201944665e-14,
    -9.0595242399943836e-18, -2.9837649857384583e-18, 5.3335020260879113e-18,
    -8.7748524094307617e-15, -3.0873464395065870e-14, -6.1498293081127692e-18,
    -2.7141174971369919e-18, 2.1866261194479243e-22,  6.1585978924929988e-18
  };

  const double alpha_vphi_vol_vals[48] = {
    8.1662773330817684e-01,  -2.1927443727842293e-04, 3.5489962154052842e-12,
    -8.1657797077955012e-05, 1.5867970488614254e-04,  2.6362427657973624e-14,
    3.3407261520969346e-09,  -9.9323907748736882e-17, -3.3312479181232100e-08,
    -4.6567828635230044e-13, -1.1784603223660688e-08, 2.3491850524208000e-08,
    6.2746875917578456e-17,  3.4514048675668465e-18,  5.2704866670648343e-09,
    -4.6235823089117372e-14, 9.2329121889288954e-14,  6.5544696314640465e-13,
    -2.3039860479927324e-13, 2.0672134979186021e-14,  3.4347156409227793e-18,
    -7.3822310445600662e-14, -1.0738078310979031e-20, -3.0927675681260956e-14,
    -3.5361633661984067e-31, 3.2873173437835025e-12,  -8.2710926572978055e-14,
    3.0927675393284789e-14,  -1.8451102838816044e-13, 3.4721970562048903e-18,
    -1.6138235933553952e-16, 7.9875725282558089e-14,  3.0306335680172521e-18,
    -8.0173638180913720e-25, 0.0000000000000000e+00,  -2.3881526822076718e-14,
    2.3882148758285010e-14,  -3.5739866134764093e-14, -1.5496860073142223e-24,
    -3.4514048675668465e-18, 0.0000000000000000e+00,  -2.3873103647939547e-14,
    -3.5694289050872335e-14, 5.9675299714765099e-18,  -7.9729631334800725e-18,
    -9.6876284807290241e-29, 3.5361633661984067e-31,  -4.3732522159107860e-22
  };

  // Build the hamiltonian
  // Hamiltonian (GR) is a full phase-space array.
  struct gkyl_range hamil_range = local;
  struct gkyl_array *hamil = mkarr(basis.num_basis, local_ext.volume);

  // Evaluate specified hamiltonian function at nodes to ensure continuity of hamiltonian
  struct gkyl_eval_on_nodes *hamil_proj = gkyl_eval_on_nodes_new(
    &grid, &basis, 1, choose_hamil_kern(TRIAD_PRESET_GR_KERR_SCHILD_RPHI, cdim, vdim), &geom
  );
  gkyl_eval_on_nodes_advance(hamil_proj, 0.0, &local_ext, hamil);
  gkyl_eval_on_nodes_release(hamil_proj);

  // Now build the charateristics components in Velocity and Configuration Space
  gkyl_range_iter_init(&iter, &local);
  int pdim = cdim + vdim;
  int idx[GKYL_MAX_DIM], conf_idx[GKYL_MAX_DIM];

  while (gkyl_range_iter_next(&iter)) {
    gkyl_copy_int_arr(pdim, iter.idx, idx);
    gkyl_copy_int_arr(cdim, iter.idx, conf_idx);

    // printf("idx[0]: %d, idx[1]: %d, idx[2]: %d, idx[3]: %d\n",idx[0], idx[1], idx[2], idx[3]);
    // Only select the first cell which doesn't require ghost cells to compute
    if (idx[0] == 1 && idx[1] == 1 && idx[2] == 1 && idx[3] == 1) {
      // Make room for charateristics:
      double alpha_quad_r[64] = {0.0};
      double alpha_quad_phi[64] = {0.0};
      double alpha_quad_vr[64] = {0.0};
      double alpha_quad_vphi[64] = {0.0};

      // Grab the cell center location for NC bracket calculation
      double xcC[GKYL_MAX_DIM], xcR[GKYL_MAX_DIM];
      long cidx = gkyl_range_idx(&confLocal, conf_idx);

      // Assuming the hamil is dependant on the phase space
      long hidx = gkyl_range_idx(&hamil_range, idx);
      const double *hamil_d = gkyl_array_cfetch(hamil, hidx);
      const double *conf_poisson_tensor_d = gkyl_array_cfetch(conf_poisson_tensor, cidx);

      gkyl_rect_grid_cell_center(&grid, idx, xcC);
      // Identity mesh maps for the direct kernel calls (2x2v p=2): the maps
      // are required arguments; identity => Jacobians of 1.0 and the linear
      // vmap encoding v = w + (dv/2)*xi in slots [0],[1] of each 4-slot block.
      double vmap_id[8] = {0.0};
      for (int d = 0; d < 2; ++d) {
        vmap_id[4 * d + 0] = sqrt(2.0) * xcC[2 + d];
        vmap_id[4 * d + 1] = (grid.dx[2 + d] / 2.0) / sqrt(1.5);
      }
      double jacob_pos_id[6], jacob_vel_id[6], jacob_vel_surf_id[8];
      for (int k = 0; k < 6; ++k) {
        jacob_pos_id[k] = 1.0;
        jacob_vel_id[k] = 1.0;
      }
      for (int k = 0; k < 8; ++k) {
        jacob_vel_surf_id[k] = 1.0;
      }

      hamil_phase_ho_alpha_quad_x_2x2v_ser_p2(
        xcC, grid.dx, -1, vmap_id, jacob_pos_id, jacob_vel_surf_id, conf_poisson_tensor_d, hamil_d,
        alpha_quad_r
      );
      hamil_phase_ho_alpha_quad_y_2x2v_ser_p2(
        xcC, grid.dx, -1, vmap_id, jacob_pos_id, jacob_vel_surf_id, conf_poisson_tensor_d, hamil_d,
        alpha_quad_phi
      );
      nc_hamil_phase_ho_alpha_quad_vx_2x2v_ser_p2(
        xcC, grid.dx, vmap_id, jacob_pos_id, jacob_vel_surf_id, conf_poisson_tensor_d, hamil_d,
        alpha_quad_vr
      );
      nc_hamil_phase_ho_alpha_quad_vy_2x2v_ser_p2(
        xcC, grid.dx, vmap_id, jacob_pos_id, jacob_vel_surf_id, conf_poisson_tensor_d, hamil_d,
        alpha_quad_vphi
      );

      //printf("\n");
      for (int m = 0; m < 48; ++m) {
        //printf("hamil_d[%d]: %1.16e\n",m,hamil_d[m]);
        double expected = hamil_d_vals[m];
        TEST_CHECK(gkyl_compare_double(hamil_d[m], expected, 1e-6));
      }

      for (int m = 0; m < 48; ++m) {
        //printf("alpha(r): %1.16e, alpha(phi): %1.16e, alpha(vr): %1.16e, alpha(vphi): %1.16e\n", alpha_quad_r[m], alpha_quad_phi[m], alpha_quad_vr[m], alpha_quad_vphi[m]);
        TEST_CHECK(gkyl_compare_double(alpha_quad_r[m], alpha_r_vals[m], 1e-6));
        TEST_CHECK(gkyl_compare_double(alpha_quad_phi[m], alpha_phi_vals[m], 1e-6));
        TEST_CHECK(gkyl_compare_double(alpha_quad_vr[m], alpha_vr_vals[m], 1e-6));
        TEST_CHECK(gkyl_compare_double(alpha_quad_vphi[m], alpha_vphi_vals[m], 1e-6));
      }

      // Test the volume terms too
      double alpha_vol_r[48] = {0.0};
      double alpha_vol_phi[48] = {0.0};
      double alpha_vol_vr[48] = {0.0};
      double alpha_vol_vphi[48] = {0.0};
      vlasov_nc_hamil_phase_vol_alpha_2x2v_ser_p2(
        xcC, grid.dx, 0, vmap_id, jacob_pos_id, jacob_vel_id, conf_poisson_tensor_d, hamil_d,
        alpha_vol_r
      );
      vlasov_nc_hamil_phase_vol_alpha_2x2v_ser_p2(
        xcC, grid.dx, 1, vmap_id, jacob_pos_id, jacob_vel_id, conf_poisson_tensor_d, hamil_d,
        alpha_vol_phi
      );
      vlasov_nc_hamil_phase_vol_alpha_2x2v_ser_p2(
        xcC, grid.dx, 2, vmap_id, jacob_pos_id, jacob_vel_id, conf_poisson_tensor_d, hamil_d,
        alpha_vol_vr
      );
      vlasov_nc_hamil_phase_vol_alpha_2x2v_ser_p2(
        xcC, grid.dx, 3, vmap_id, jacob_pos_id, jacob_vel_id, conf_poisson_tensor_d, hamil_d,
        alpha_vol_vphi
      );

      for (int m = 0; m < 48; ++m) {
        //printf("alpha(r): %1.16e, alpha(phi): %1.16e, alpha(vr): %1.16e, alpha(vphi): %1.16e\n", alpha_vol_r[m], alpha_vol_phi[m], alpha_vol_vr[m], alpha_vol_vphi[m]);
        TEST_CHECK(gkyl_compare_double(alpha_vol_r[m], alpha_r_vol_vals[m], 1e-6));
        TEST_CHECK(gkyl_compare_double(alpha_vol_phi[m], alpha_phi_vol_vals[m], 1e-6));
        TEST_CHECK(gkyl_compare_double(alpha_vol_vr[m], alpha_vr_vol_vals[m], 1e-6));
        TEST_CHECK(gkyl_compare_double(alpha_vol_vphi[m], alpha_vphi_vol_vals[m], 1e-6));
      }
    }
  }

  // Release the memory
  gkyl_array_release(conf_poisson_tensor);
  gkyl_array_release(hamil);
}

void
test_triad_2x2v_rphi_ks_alpha()
{
  test_triad_2x2v_rphi_ks_pnt_alpha_p2();
}

TEST_LIST = {{"test_triad_2x2v_rphi_ks_alpha", test_triad_2x2v_rphi_ks_alpha}, {NULL, NULL}};
