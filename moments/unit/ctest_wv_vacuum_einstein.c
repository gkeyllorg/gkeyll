#include <acutest.h>

#include <float.h>
#include <math.h>

#include <gkyl_util.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_vacuum_einstein.h>
#include <gkyl_wv_vacuum_einstein_priv.h>
#include <gkyl_gr_minkowski.h>
#include <gkyl_gr_blackhole.h>
#include "ctest_wv_char_speeds.h"
#include "ctest_wv_face.h"

void
test_vacuum_einstein_basic_minkowski_ho()
{
  double excision_threshold = 0.3;
  enum gkyl_spacetime_slicing spacetime_slicing = GKYL_HARMONIC_SLICING;
  enum gkyl_spacetime_evolution spacetime_evolution = GKYL_EINSTEIN_EVOLUTION;
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_minkowski_new(false);
  struct gkyl_wv_eqn *vacuum_einstein =
    gkyl_wv_vacuum_einstein_new(excision_threshold, spacetime_slicing, spacetime_evolution, false);

  TEST_CHECK(vacuum_einstein->num_equations == 64);
  TEST_CHECK(vacuum_einstein->num_waves == 2);
  // Harmonic slicing with a held shift has a characteristic decomposition.
  TEST_CHECK(vacuum_einstein->flux_jac_vec_func != 0 && vacuum_einstein->char_parts_func == 0);

  for (int x_ind = -10; x_ind < 11; x_ind++) {
    for (int y_ind = -10; y_ind < 11; y_ind++) {
      double x = 0.1 * x_ind;
      double y = 0.1 * y_ind;

      double spatial_det, lapse;
      double *shift = gkyl_malloc(sizeof(double[3]));
      bool in_excision_region;

      double **spatial_metric = gkyl_malloc(sizeof(double *[3]));
      double **inv_spatial_metric = gkyl_malloc(sizeof(double *[3]));
      for (int i = 0; i < 3; i++) {
        spatial_metric[i] = gkyl_malloc(sizeof(double[3]));
        inv_spatial_metric[i] = gkyl_malloc(sizeof(double[3]));
      }

      double **extrinsic_curvature = gkyl_malloc(sizeof(double *[3]));
      for (int i = 0; i < 3; i++) {
        extrinsic_curvature[i] = gkyl_malloc(sizeof(double[3]));
      }

      double *lapse_der = gkyl_malloc(sizeof(double[3]));
      double **shift_der = gkyl_malloc(sizeof(double *[3]));
      for (int i = 0; i < 3; i++) {
        shift_der[i] = gkyl_malloc(sizeof(double[3]));
      }

      double ***spatial_metric_der = gkyl_malloc(sizeof(double **[3]));
      for (int i = 0; i < 3; i++) {
        spatial_metric_der[i] = gkyl_malloc(sizeof(double *[3]));

        for (int j = 0; j < 3; j++) {
          spatial_metric_der[i][j] = gkyl_malloc(sizeof(double[3]));
        }
      }

      spacetime->spatial_metric_det_func(spacetime, 0.0, x, y, 0.0, &spatial_det);
      spacetime->lapse_function_func(spacetime, 0.0, x, y, 0.0, &lapse);
      spacetime->shift_vector_func(spacetime, 0.0, x, y, 0.0, &shift);
      spacetime->excision_region_func(spacetime, 0.0, x, y, 0.0, &in_excision_region);

      spacetime->spatial_metric_tensor_func(spacetime, 0.0, x, y, 0.0, &spatial_metric);
      spacetime->spatial_inv_metric_tensor_func(spacetime, 0.0, x, y, 0.0, &inv_spatial_metric);
      spacetime->extrinsic_curvature_tensor_func(
        spacetime, 0.0, x, y, 0.0, pow(10.0, -8.0), pow(10.0, -8.0), pow(10.0, -8.0),
        &extrinsic_curvature
      );

      spacetime->lapse_function_der_func(
        spacetime, 0.0, x, y, 0.0, pow(10.0, -8.0), pow(10.0, -8.0), pow(10.0, -8.0), &lapse_der
      );
      spacetime->shift_vector_der_func(
        spacetime, 0.0, x, y, 0.0, pow(10.0, -8.0), pow(10.0, -8.0), pow(10.0, -8.0), &shift_der
      );
      spacetime->spatial_metric_tensor_der_func(
        spacetime, 0.0, x, y, 0.0, pow(10.0, -8.0), pow(10.0, -8.0), pow(10.0, -8.0),
        &spatial_metric_der
      );

      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          for (int k = 0; k < 3; k++) {
            spatial_metric_der[i][j][k] = 0.5 * spatial_metric_der[i][j][k];
          }

          shift_der[i][j] = 0.5 * shift_der[i][j];
        }
      }

      for (int i = 0; i < 3; i++) {
        lapse_der[i] = lapse_der[i] / lapse;
      }

      double extrinsic_curvature_trace = 0.0;
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          extrinsic_curvature_trace += inv_spatial_metric[i][j] * extrinsic_curvature[i][j];
        }
      }

      double spatial_metric_der_raised1[3][3][3];
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          for (int k = 0; k < 3; k++) {
            spatial_metric_der_raised1[k][i][j] = 0.0;

            for (int l = 0; l < 3; l++) {
              spatial_metric_der_raised1[k][i][j] +=
                inv_spatial_metric[k][l] * spatial_metric_der[l][i][j];
            }
          }
        }
      }

      double spatial_metric_der_raised3[3][3][3];
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          for (int k = 0; k < 3; k++) {
            spatial_metric_der_raised3[i][j][k] = 0.0;

            for (int l = 0; l < 3; l++) {
              spatial_metric_der_raised3[i][j][k] +=
                inv_spatial_metric[l][k] * spatial_metric_der[i][j][l];
            }
          }
        }
      }

      double aux_vect[3];
      for (int i = 0; i < 3; i++) {
        aux_vect[i] = 0.0;

        for (int s = 0; s < 3; s++) {
          aux_vect[i] += spatial_metric_der_raised3[i][s][s];
          aux_vect[i] -= spatial_metric_der_raised1[s][s][i];
        }
      }

      double aux_vect_raised[3];
      for (int k = 0; k < 3; k++) {
        aux_vect_raised[k] = 0.0;

        for (int l = 0; l < 3; l++) {
          aux_vect_raised[k] += inv_spatial_metric[k][l] * aux_vect[l];
        }
      }

      double shift_der_lowered[3][3];
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          shift_der_lowered[i][j] = 0.0;

          for (int k = 0; k < 3; k++) {
            shift_der_lowered[i][j] += spatial_metric[k][j] * shift_der[i][k];
          }
        }
      }

      double shift_der_switched[3][3];
      for (int i = 0; i < 3; i++) {
        for (int k = 0; k < 3; k++) {
          shift_der_switched[i][k] = 0.0;

          for (int l = 0; l < 3; l++) {
            for (int m = 0; m < 3; m++) {
              shift_der_switched[i][k] +=
                inv_spatial_metric[i][l] * spatial_metric[m][k] * shift_der[l][m];
            }
          }
        }
      }

      double symmetrized_shift[3][3];
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          symmetrized_shift[i][j] =
            (1.0 / lapse) * (shift_der_lowered[i][j] + shift_der_lowered[j][i]);
        }
      }

      double q[64];
      q[0] = spatial_metric[0][0];
      q[1] = spatial_metric[0][1];
      q[2] = spatial_metric[0][2];
      q[3] = spatial_metric[1][0];
      q[4] = spatial_metric[1][1];
      q[5] = spatial_metric[1][2];
      q[6] = spatial_metric[2][0];
      q[7] = spatial_metric[2][1];
      q[8] = spatial_metric[2][2];

      q[9] = lapse;

      q[10] = extrinsic_curvature[0][0];
      q[11] = extrinsic_curvature[0][1];
      q[12] = extrinsic_curvature[0][2];
      q[13] = extrinsic_curvature[1][0];
      q[14] = extrinsic_curvature[1][1];
      q[15] = extrinsic_curvature[1][2];
      q[16] = extrinsic_curvature[2][0];
      q[17] = extrinsic_curvature[2][1];
      q[18] = extrinsic_curvature[2][2];

      q[19] = spatial_metric_der[0][0][0];
      q[20] = spatial_metric_der[0][0][1];
      q[21] = spatial_metric_der[0][0][2];
      q[22] = spatial_metric_der[0][1][0];
      q[23] = spatial_metric_der[0][1][1];
      q[24] = spatial_metric_der[0][1][2];
      q[25] = spatial_metric_der[0][2][0];
      q[26] = spatial_metric_der[0][2][1];
      q[27] = spatial_metric_der[0][2][2];

      q[28] = spatial_metric_der[1][0][0];
      q[29] = spatial_metric_der[1][0][1];
      q[30] = spatial_metric_der[1][0][2];
      q[31] = spatial_metric_der[1][1][0];
      q[32] = spatial_metric_der[1][1][1];
      q[33] = spatial_metric_der[1][1][2];
      q[34] = spatial_metric_der[1][2][0];
      q[35] = spatial_metric_der[1][2][1];
      q[36] = spatial_metric_der[1][2][2];

      q[37] = spatial_metric_der[2][0][0];
      q[38] = spatial_metric_der[2][0][1];
      q[39] = spatial_metric_der[2][0][2];
      q[40] = spatial_metric_der[2][1][0];
      q[41] = spatial_metric_der[2][1][1];
      q[42] = spatial_metric_der[2][1][2];
      q[43] = spatial_metric_der[2][2][0];
      q[44] = spatial_metric_der[2][2][1];
      q[45] = spatial_metric_der[2][2][2];

      q[46] = lapse_der[0];
      q[47] = lapse_der[1];
      q[48] = lapse_der[2];

      q[49] = aux_vect[0];
      q[50] = aux_vect[1];
      q[51] = aux_vect[2];

      q[52] = shift[0];
      q[53] = shift[1];
      q[54] = shift[2];

      q[55] = shift_der[0][0];
      q[56] = shift_der[0][1];
      q[57] = shift_der[0][2];
      q[58] = shift_der[1][0];
      q[59] = shift_der[1][1];
      q[60] = shift_der[1][2];
      q[61] = shift_der[2][0];
      q[62] = shift_der[2][1];
      q[63] = shift_der[2][2];

      double evolution_func = 1.0;
      double slicing_func = extrinsic_curvature_trace;

      double extrinsic_curvature_flux[3][3][3];
      for (int d = 0; d < 3; d++) {
        for (int i = 0; i < 3; i++) {
          for (int j = 0; j < 3; j++) {
            extrinsic_curvature_flux[d][i][j] = -shift[d] * extrinsic_curvature[i][j];
            extrinsic_curvature_flux[d][i][j] += lapse * spatial_metric_der_raised1[d][i][j];
            extrinsic_curvature_flux[d][i][j] -=
              lapse * (0.5 * evolution_func) * aux_vect_raised[d] * spatial_metric[i][j];

            if (i == d) {
              extrinsic_curvature_flux[d][i][j] += 0.5 * lapse * lapse_der[j];
              extrinsic_curvature_flux[d][i][j] += lapse * aux_vect[j];
              for (int r = 0; r < 3; r++) {
                extrinsic_curvature_flux[d][i][j] -=
                  0.5 * lapse * spatial_metric_der_raised3[j][r][r];
              }
            }

            if (j == d) {
              extrinsic_curvature_flux[d][i][j] += 0.5 * lapse * lapse_der[i];
              extrinsic_curvature_flux[d][i][j] += lapse * aux_vect[i];
              for (int r = 0; r < 3; r++) {
                extrinsic_curvature_flux[d][i][j] -=
                  0.5 * lapse * spatial_metric_der_raised3[i][r][r];
              }
            }
          }
        }
      }

      double spatial_metric_der_flux[3][3][3][3];
      for (int d = 0; d < 3; d++) {
        for (int i = 0; i < 3; i++) {
          for (int j = 0; j < 3; j++) {
            for (int k = 0; k < 3; k++) {
              spatial_metric_der_flux[d][k][i][j] = -shift[d] * spatial_metric_der[k][i][j];
            }

            spatial_metric_der_flux[d][d][i][j] +=
              lapse * (extrinsic_curvature[i][j] - symmetrized_shift[i][j]);
          }
        }
      }

      double lapse_der_flux[3][3];
      for (int d = 0; d < 3; d++) {
        for (int i = 0; i < 3; i++) {
          lapse_der_flux[d][i] = -shift[d] * lapse_der[i];
        }
        lapse_der_flux[d][d] += lapse * slicing_func;
      }

      double aux_vect_flux[3][3];
      for (int d = 0; d < 3; d++) {
        for (int i = 0; i < 3; i++) {
          aux_vect_flux[d][i] = -shift[d] * aux_vect[i];
          aux_vect_flux[d][i] += shift_der_switched[d][i];
          aux_vect_flux[d][i] -= shift_der[i][d];
        }
      }

      double fluxes[3][42] = {
        {extrinsic_curvature_flux[0][0][0],
         extrinsic_curvature_flux[0][0][1],
         extrinsic_curvature_flux[0][0][2],
         extrinsic_curvature_flux[0][1][0],
         extrinsic_curvature_flux[0][1][1],
         extrinsic_curvature_flux[0][1][2],
         extrinsic_curvature_flux[0][2][0],
         extrinsic_curvature_flux[0][2][1],
         extrinsic_curvature_flux[0][2][2],
         spatial_metric_der_flux[0][0][0][0],
         spatial_metric_der_flux[0][0][0][1],
         spatial_metric_der_flux[0][0][0][2],
         spatial_metric_der_flux[0][0][1][0],
         spatial_metric_der_flux[0][0][1][1],
         spatial_metric_der_flux[0][0][1][2],
         spatial_metric_der_flux[0][0][2][0],
         spatial_metric_der_flux[0][0][2][1],
         spatial_metric_der_flux[0][0][2][2],
         spatial_metric_der_flux[0][1][0][0],
         spatial_metric_der_flux[0][1][0][1],
         spatial_metric_der_flux[0][1][0][2],
         spatial_metric_der_flux[0][1][1][0],
         spatial_metric_der_flux[0][1][1][1],
         spatial_metric_der_flux[0][1][1][2],
         spatial_metric_der_flux[0][1][2][0],
         spatial_metric_der_flux[0][1][2][1],
         spatial_metric_der_flux[0][1][2][2],
         spatial_metric_der_flux[0][2][0][0],
         spatial_metric_der_flux[0][2][0][1],
         spatial_metric_der_flux[0][2][0][2],
         spatial_metric_der_flux[0][2][1][0],
         spatial_metric_der_flux[0][2][1][1],
         spatial_metric_der_flux[0][2][1][2],
         spatial_metric_der_flux[0][2][2][0],
         spatial_metric_der_flux[0][2][2][1],
         spatial_metric_der_flux[0][2][2][2],
         lapse_der_flux[0][0],
         lapse_der_flux[0][1],
         lapse_der_flux[0][2],
         aux_vect_flux[0][0],
         aux_vect_flux[0][1],
         aux_vect_flux[0][2]},
        {extrinsic_curvature_flux[1][0][0],
         extrinsic_curvature_flux[1][0][1],
         extrinsic_curvature_flux[1][0][2],
         extrinsic_curvature_flux[1][1][0],
         extrinsic_curvature_flux[1][1][1],
         extrinsic_curvature_flux[1][1][2],
         extrinsic_curvature_flux[1][2][0],
         extrinsic_curvature_flux[1][2][1],
         extrinsic_curvature_flux[1][2][2],
         spatial_metric_der_flux[1][0][0][0],
         spatial_metric_der_flux[1][0][0][1],
         spatial_metric_der_flux[1][0][0][2],
         spatial_metric_der_flux[1][0][1][0],
         spatial_metric_der_flux[1][0][1][1],
         spatial_metric_der_flux[1][0][1][2],
         spatial_metric_der_flux[1][0][2][0],
         spatial_metric_der_flux[1][0][2][1],
         spatial_metric_der_flux[1][0][2][2],
         spatial_metric_der_flux[1][1][0][0],
         spatial_metric_der_flux[1][1][0][1],
         spatial_metric_der_flux[1][1][0][2],
         spatial_metric_der_flux[1][1][1][0],
         spatial_metric_der_flux[1][1][1][1],
         spatial_metric_der_flux[1][1][1][2],
         spatial_metric_der_flux[1][1][2][0],
         spatial_metric_der_flux[1][1][2][1],
         spatial_metric_der_flux[1][1][2][2],
         spatial_metric_der_flux[1][2][0][0],
         spatial_metric_der_flux[1][2][0][1],
         spatial_metric_der_flux[1][2][0][2],
         spatial_metric_der_flux[1][2][1][0],
         spatial_metric_der_flux[1][2][1][1],
         spatial_metric_der_flux[1][2][1][2],
         spatial_metric_der_flux[1][2][2][0],
         spatial_metric_der_flux[1][2][2][1],
         spatial_metric_der_flux[1][2][2][2],
         lapse_der_flux[1][0],
         lapse_der_flux[1][1],
         lapse_der_flux[1][2],
         aux_vect_flux[1][0],
         aux_vect_flux[1][1],
         aux_vect_flux[1][2]},
        {extrinsic_curvature_flux[2][0][0],
         extrinsic_curvature_flux[2][0][1],
         extrinsic_curvature_flux[2][0][2],
         extrinsic_curvature_flux[2][1][0],
         extrinsic_curvature_flux[2][1][1],
         extrinsic_curvature_flux[2][1][2],
         extrinsic_curvature_flux[2][2][0],
         extrinsic_curvature_flux[2][2][1],
         extrinsic_curvature_flux[2][2][2],
         spatial_metric_der_flux[2][0][0][0],
         spatial_metric_der_flux[2][0][0][1],
         spatial_metric_der_flux[2][0][0][2],
         spatial_metric_der_flux[2][0][1][0],
         spatial_metric_der_flux[2][0][1][1],
         spatial_metric_der_flux[2][0][1][2],
         spatial_metric_der_flux[2][0][2][0],
         spatial_metric_der_flux[2][0][2][1],
         spatial_metric_der_flux[2][0][2][2],
         spatial_metric_der_flux[2][1][0][0],
         spatial_metric_der_flux[2][1][0][1],
         spatial_metric_der_flux[2][1][0][2],
         spatial_metric_der_flux[2][1][1][0],
         spatial_metric_der_flux[2][1][1][1],
         spatial_metric_der_flux[2][1][1][2],
         spatial_metric_der_flux[2][1][2][0],
         spatial_metric_der_flux[2][1][2][1],
         spatial_metric_der_flux[2][1][2][2],
         spatial_metric_der_flux[2][2][0][0],
         spatial_metric_der_flux[2][2][0][1],
         spatial_metric_der_flux[2][2][0][2],
         spatial_metric_der_flux[2][2][1][0],
         spatial_metric_der_flux[2][2][1][1],
         spatial_metric_der_flux[2][2][1][2],
         spatial_metric_der_flux[2][2][2][0],
         spatial_metric_der_flux[2][2][2][1],
         spatial_metric_der_flux[2][2][2][2],
         lapse_der_flux[2][0],
         lapse_der_flux[2][1],
         lapse_der_flux[2][2],
         aux_vect_flux[2][0],
         aux_vect_flux[2][1],
         aux_vect_flux[2][2]}
      };

      double norm[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};

      double tau1[3][3] = {{0.0, 1.0, 0.0}, {1.0, 0.0, 0.0}, {1.0, 0.0, 0.0}};

      double tau2[3][3] = {{0.0, 0.0, 1.0}, {0.0, 0.0, -1.0}, {0.0, 1.0, 0.0}};

      double q_local[64], flux_local[64], flux[64];
      for (int d = 0; d < 3; d++) {
        vacuum_einstein->rotate_to_local_func(
          vacuum_einstein, tau1[d], tau2[d], norm[d], q, q_local
        );
        gkyl_vacuum_einstein_frame_flux(
          &(struct gkyl_vacuum_einstein_frame_par){
            .excision_threshold = excision_threshold,
            .spacetime_slicing = spacetime_slicing,
            .spacetime_evolution = spacetime_evolution,
            .shift_condition = GKYL_HELD_SHIFT,
            .shift_driver_c = 0.0,
            .shift_driver_eta = 0.0,
          },
          q_local, flux_local
        );
        vacuum_einstein->rotate_to_global_func(
          vacuum_einstein, tau1[d], tau2[d], norm[d], flux_local, flux
        );

        for (int i = 0; i < 42; i++) {
          TEST_CHECK(gkyl_compare(flux[i + 10], fluxes[d][i], 1e-6));
        }
      }

      double q_l[64], q_g[64];
      for (int d = 0; d < 3; d++) {
        gkyl_wv_eqn_rotate_to_local(vacuum_einstein, tau1[d], tau2[d], norm[d], q, q_l);
        gkyl_wv_eqn_rotate_to_global(vacuum_einstein, tau1[d], tau2[d], norm[d], q_l, q_g);

        for (int i = 0; i < 64; i++) {
          TEST_CHECK(gkyl_compare(q[i], q_g[i], 1e-14));
        }

        // The characteristic amplitudes of a vector at a state recompose to it.
        double amp[64], q1[64];
        struct gkyl_vacuum_einstein_frame_eig eig;
        gkyl_vacuum_einstein_frame_eig_state(
          &container_of(vacuum_einstein, struct wv_vacuum_einstein, eqn)->par, q_local, &eig
        );
        gkyl_vacuum_einstein_frame_char_amp(&eig, q_local, amp);
        gkyl_vacuum_einstein_frame_char_recomp(&eig, amp, q1);

        for (int i = 0; i < 64; i++) {
          TEST_CHECK(gkyl_compare(q_local[i], q1[i], 1e-14));
        }
      }

      for (int i = 0; i < 3; i++) {
        gkyl_free(spatial_metric[i]);
        gkyl_free(inv_spatial_metric[i]);
        gkyl_free(extrinsic_curvature[i]);
        gkyl_free(shift_der[i]);

        for (int j = 0; j < 3; j++) {
          gkyl_free(spatial_metric_der[i][j]);
        }
        gkyl_free(spatial_metric_der[i]);
      }
      gkyl_free(spatial_metric);
      gkyl_free(inv_spatial_metric);
      gkyl_free(extrinsic_curvature);
      gkyl_free(shift);
      gkyl_free(lapse_der);
      gkyl_free(shift_der);
      gkyl_free(spatial_metric_der);
    }
  }

  gkyl_wv_eqn_release(vacuum_einstein);
  gkyl_gr_spacetime_release(spacetime);
}

void
test_vacuum_einstein_basic_schwarzschild_ho()
{
  double excision_threshold = 0.3;
  enum gkyl_spacetime_slicing spacetime_slicing = GKYL_1PLUSLOG_SLICING;
  enum gkyl_spacetime_evolution spacetime_evolution = GKYL_EINSTEIN_EVOLUTION;
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 0.1, 0.0, 0.0, 0.0, 0.0);
  struct gkyl_wv_eqn *vacuum_einstein =
    gkyl_wv_vacuum_einstein_new(excision_threshold, spacetime_slicing, spacetime_evolution, false);

  TEST_CHECK(vacuum_einstein->num_equations == 64);
  TEST_CHECK(vacuum_einstein->num_waves == 2);
  // Harmonic slicing with a held shift has a characteristic decomposition.
  TEST_CHECK(vacuum_einstein->flux_jac_vec_func != 0 && vacuum_einstein->char_parts_func == 0);

  for (int x_ind = -10; x_ind < 11; x_ind++) {
    for (int y_ind = -10; y_ind < 11; y_ind++) {
      double x = 0.1 * x_ind;
      double y = 0.1 * y_ind;

      double spatial_det, lapse;
      double *shift = gkyl_malloc(sizeof(double[3]));
      bool in_excision_region;

      double **spatial_metric = gkyl_malloc(sizeof(double *[3]));
      double **inv_spatial_metric = gkyl_malloc(sizeof(double *[3]));
      for (int i = 0; i < 3; i++) {
        spatial_metric[i] = gkyl_malloc(sizeof(double[3]));
        inv_spatial_metric[i] = gkyl_malloc(sizeof(double[3]));
      }

      double **extrinsic_curvature = gkyl_malloc(sizeof(double *[3]));
      for (int i = 0; i < 3; i++) {
        extrinsic_curvature[i] = gkyl_malloc(sizeof(double[3]));
      }

      double *lapse_der = gkyl_malloc(sizeof(double[3]));
      double **shift_der = gkyl_malloc(sizeof(double *[3]));
      for (int i = 0; i < 3; i++) {
        shift_der[i] = gkyl_malloc(sizeof(double[3]));
      }

      double ***spatial_metric_der = gkyl_malloc(sizeof(double **[3]));
      for (int i = 0; i < 3; i++) {
        spatial_metric_der[i] = gkyl_malloc(sizeof(double *[3]));

        for (int j = 0; j < 3; j++) {
          spatial_metric_der[i][j] = gkyl_malloc(sizeof(double[3]));
        }
      }

      spacetime->spatial_metric_det_func(spacetime, 0.0, x, y, 0.0, &spatial_det);
      spacetime->lapse_function_func(spacetime, 0.0, x, y, 0.0, &lapse);
      spacetime->shift_vector_func(spacetime, 0.0, x, y, 0.0, &shift);
      spacetime->excision_region_func(spacetime, 0.0, x, y, 0.0, &in_excision_region);

      spacetime->spatial_metric_tensor_func(spacetime, 0.0, x, y, 0.0, &spatial_metric);
      spacetime->spatial_inv_metric_tensor_func(spacetime, 0.0, x, y, 0.0, &inv_spatial_metric);
      spacetime->extrinsic_curvature_tensor_func(
        spacetime, 0.0, x, y, 0.0, pow(10.0, -8.0), pow(10.0, -8.0), pow(10.0, -8.0),
        &extrinsic_curvature
      );

      spacetime->lapse_function_der_func(
        spacetime, 0.0, x, y, 0.0, pow(10.0, -8.0), pow(10.0, -8.0), pow(10.0, -8.0), &lapse_der
      );
      spacetime->shift_vector_der_func(
        spacetime, 0.0, x, y, 0.0, pow(10.0, -8.0), pow(10.0, -8.0), pow(10.0, -8.0), &shift_der
      );
      spacetime->spatial_metric_tensor_der_func(
        spacetime, 0.0, x, y, 0.0, pow(10.0, -8.0), pow(10.0, -8.0), pow(10.0, -8.0),
        &spatial_metric_der
      );

      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          for (int k = 0; k < 3; k++) {
            spatial_metric_der[i][j][k] = 0.5 * spatial_metric_der[i][j][k];
          }

          shift_der[i][j] = 0.5 * shift_der[i][j];
        }
      }

      for (int i = 0; i < 3; i++) {
        lapse_der[i] = lapse_der[i] / lapse;
      }

      double extrinsic_curvature_trace = 0.0;
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          extrinsic_curvature_trace += inv_spatial_metric[i][j] * extrinsic_curvature[i][j];
        }
      }

      double spatial_metric_der_raised1[3][3][3];
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          for (int k = 0; k < 3; k++) {
            spatial_metric_der_raised1[k][i][j] = 0.0;

            for (int l = 0; l < 3; l++) {
              spatial_metric_der_raised1[k][i][j] +=
                inv_spatial_metric[k][l] * spatial_metric_der[l][i][j];
            }
          }
        }
      }

      double spatial_metric_der_raised3[3][3][3];
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          for (int k = 0; k < 3; k++) {
            spatial_metric_der_raised3[i][j][k] = 0.0;

            for (int l = 0; l < 3; l++) {
              spatial_metric_der_raised3[i][j][k] +=
                inv_spatial_metric[l][k] * spatial_metric_der[i][j][l];
            }
          }
        }
      }

      double aux_vect[3];
      for (int i = 0; i < 3; i++) {
        aux_vect[i] = 0.0;

        for (int s = 0; s < 3; s++) {
          aux_vect[i] += spatial_metric_der_raised3[i][s][s];
          aux_vect[i] -= spatial_metric_der_raised1[s][s][i];
        }
      }

      double aux_vect_raised[3];
      for (int k = 0; k < 3; k++) {
        aux_vect_raised[k] = 0.0;

        for (int l = 0; l < 3; l++) {
          aux_vect_raised[k] += inv_spatial_metric[k][l] * aux_vect[l];
        }
      }

      double shift_der_lowered[3][3];
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          shift_der_lowered[i][j] = 0.0;

          for (int k = 0; k < 3; k++) {
            shift_der_lowered[i][j] += spatial_metric[k][j] * shift_der[i][k];
          }
        }
      }

      double shift_der_switched[3][3];
      for (int i = 0; i < 3; i++) {
        for (int k = 0; k < 3; k++) {
          shift_der_switched[i][k] = 0.0;

          for (int l = 0; l < 3; l++) {
            for (int m = 0; m < 3; m++) {
              shift_der_switched[i][k] +=
                inv_spatial_metric[i][l] * spatial_metric[m][k] * shift_der[l][m];
            }
          }
        }
      }

      double symmetrized_shift[3][3];
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          symmetrized_shift[i][j] =
            (1.0 / lapse) * (shift_der_lowered[i][j] + shift_der_lowered[j][i]);
        }
      }

      if (!in_excision_region) {
        double q[64];
        q[0] = spatial_metric[0][0];
        q[1] = spatial_metric[0][1];
        q[2] = spatial_metric[0][2];
        q[3] = spatial_metric[1][0];
        q[4] = spatial_metric[1][1];
        q[5] = spatial_metric[1][2];
        q[6] = spatial_metric[2][0];
        q[7] = spatial_metric[2][1];
        q[8] = spatial_metric[2][2];

        q[9] = lapse;

        q[10] = extrinsic_curvature[0][0];
        q[11] = extrinsic_curvature[0][1];
        q[12] = extrinsic_curvature[0][2];
        q[13] = extrinsic_curvature[1][0];
        q[14] = extrinsic_curvature[1][1];
        q[15] = extrinsic_curvature[1][2];
        q[16] = extrinsic_curvature[2][0];
        q[17] = extrinsic_curvature[2][1];
        q[18] = extrinsic_curvature[2][2];

        q[19] = spatial_metric_der[0][0][0];
        q[20] = spatial_metric_der[0][0][1];
        q[21] = spatial_metric_der[0][0][2];
        q[22] = spatial_metric_der[0][1][0];
        q[23] = spatial_metric_der[0][1][1];
        q[24] = spatial_metric_der[0][1][2];
        q[25] = spatial_metric_der[0][2][0];
        q[26] = spatial_metric_der[0][2][1];
        q[27] = spatial_metric_der[0][2][2];

        q[28] = spatial_metric_der[1][0][0];
        q[29] = spatial_metric_der[1][0][1];
        q[30] = spatial_metric_der[1][0][2];
        q[31] = spatial_metric_der[1][1][0];
        q[32] = spatial_metric_der[1][1][1];
        q[33] = spatial_metric_der[1][1][2];
        q[34] = spatial_metric_der[1][2][0];
        q[35] = spatial_metric_der[1][2][1];
        q[36] = spatial_metric_der[1][2][2];

        q[37] = spatial_metric_der[2][0][0];
        q[38] = spatial_metric_der[2][0][1];
        q[39] = spatial_metric_der[2][0][2];
        q[40] = spatial_metric_der[2][1][0];
        q[41] = spatial_metric_der[2][1][1];
        q[42] = spatial_metric_der[2][1][2];
        q[43] = spatial_metric_der[2][2][0];
        q[44] = spatial_metric_der[2][2][1];
        q[45] = spatial_metric_der[2][2][2];

        q[46] = lapse_der[0];
        q[47] = lapse_der[1];
        q[48] = lapse_der[2];

        q[49] = aux_vect[0];
        q[50] = aux_vect[1];
        q[51] = aux_vect[2];

        q[52] = shift[0];
        q[53] = shift[1];
        q[54] = shift[2];

        q[55] = shift_der[0][0];
        q[56] = shift_der[0][1];
        q[57] = shift_der[0][2];
        q[58] = shift_der[1][0];
        q[59] = shift_der[1][1];
        q[60] = shift_der[1][2];
        q[61] = shift_der[2][0];
        q[62] = shift_der[2][1];
        q[63] = shift_der[2][2];

        double evolution_func = 1.0;
        double slicing_func = 2.0 * extrinsic_curvature_trace / lapse;

        double extrinsic_curvature_flux[3][3][3];
        for (int d = 0; d < 3; d++) {
          for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
              extrinsic_curvature_flux[d][i][j] = -shift[d] * extrinsic_curvature[i][j];
              extrinsic_curvature_flux[d][i][j] += lapse * spatial_metric_der_raised1[d][i][j];
              extrinsic_curvature_flux[d][i][j] -=
                lapse * (0.5 * evolution_func) * aux_vect_raised[d] * spatial_metric[i][j];

              if (i == d) {
                extrinsic_curvature_flux[d][i][j] += 0.5 * lapse * lapse_der[j];
                extrinsic_curvature_flux[d][i][j] += lapse * aux_vect[j];
                for (int r = 0; r < 3; r++) {
                  extrinsic_curvature_flux[d][i][j] -=
                    0.5 * lapse * spatial_metric_der_raised3[j][r][r];
                }
              }

              if (j == d) {
                extrinsic_curvature_flux[d][i][j] += 0.5 * lapse * lapse_der[i];
                extrinsic_curvature_flux[d][i][j] += lapse * aux_vect[i];
                for (int r = 0; r < 3; r++) {
                  extrinsic_curvature_flux[d][i][j] -=
                    0.5 * lapse * spatial_metric_der_raised3[i][r][r];
                }
              }
            }
          }
        }

        double spatial_metric_der_flux[3][3][3][3];
        for (int d = 0; d < 3; d++) {
          for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
              for (int k = 0; k < 3; k++) {
                spatial_metric_der_flux[d][k][i][j] = -shift[d] * spatial_metric_der[k][i][j];
              }

              spatial_metric_der_flux[d][d][i][j] +=
                lapse * (extrinsic_curvature[i][j] - symmetrized_shift[i][j]);
            }
          }
        }

        double lapse_der_flux[3][3];
        for (int d = 0; d < 3; d++) {
          for (int i = 0; i < 3; i++) {
            lapse_der_flux[d][i] = -shift[d] * lapse_der[i];
          }
          lapse_der_flux[d][d] += lapse * slicing_func;
        }

        double aux_vect_flux[3][3];
        for (int d = 0; d < 3; d++) {
          for (int i = 0; i < 3; i++) {
            aux_vect_flux[d][i] = -shift[d] * aux_vect[i];
            aux_vect_flux[d][i] += shift_der_switched[d][i];
            aux_vect_flux[d][i] -= shift_der[i][d];
          }
        }

        double fluxes[3][42] = {
          {extrinsic_curvature_flux[0][0][0],
           extrinsic_curvature_flux[0][0][1],
           extrinsic_curvature_flux[0][0][2],
           extrinsic_curvature_flux[0][1][0],
           extrinsic_curvature_flux[0][1][1],
           extrinsic_curvature_flux[0][1][2],
           extrinsic_curvature_flux[0][2][0],
           extrinsic_curvature_flux[0][2][1],
           extrinsic_curvature_flux[0][2][2],
           spatial_metric_der_flux[0][0][0][0],
           spatial_metric_der_flux[0][0][0][1],
           spatial_metric_der_flux[0][0][0][2],
           spatial_metric_der_flux[0][0][1][0],
           spatial_metric_der_flux[0][0][1][1],
           spatial_metric_der_flux[0][0][1][2],
           spatial_metric_der_flux[0][0][2][0],
           spatial_metric_der_flux[0][0][2][1],
           spatial_metric_der_flux[0][0][2][2],
           spatial_metric_der_flux[0][1][0][0],
           spatial_metric_der_flux[0][1][0][1],
           spatial_metric_der_flux[0][1][0][2],
           spatial_metric_der_flux[0][1][1][0],
           spatial_metric_der_flux[0][1][1][1],
           spatial_metric_der_flux[0][1][1][2],
           spatial_metric_der_flux[0][1][2][0],
           spatial_metric_der_flux[0][1][2][1],
           spatial_metric_der_flux[0][1][2][2],
           spatial_metric_der_flux[0][2][0][0],
           spatial_metric_der_flux[0][2][0][1],
           spatial_metric_der_flux[0][2][0][2],
           spatial_metric_der_flux[0][2][1][0],
           spatial_metric_der_flux[0][2][1][1],
           spatial_metric_der_flux[0][2][1][2],
           spatial_metric_der_flux[0][2][2][0],
           spatial_metric_der_flux[0][2][2][1],
           spatial_metric_der_flux[0][2][2][2],
           lapse_der_flux[0][0],
           lapse_der_flux[0][1],
           lapse_der_flux[0][2],
           aux_vect_flux[0][0],
           aux_vect_flux[0][1],
           aux_vect_flux[0][2]},
          {extrinsic_curvature_flux[1][0][0],
           extrinsic_curvature_flux[1][0][1],
           extrinsic_curvature_flux[1][0][2],
           extrinsic_curvature_flux[1][1][0],
           extrinsic_curvature_flux[1][1][1],
           extrinsic_curvature_flux[1][1][2],
           extrinsic_curvature_flux[1][2][0],
           extrinsic_curvature_flux[1][2][1],
           extrinsic_curvature_flux[1][2][2],
           spatial_metric_der_flux[1][0][0][0],
           spatial_metric_der_flux[1][0][0][1],
           spatial_metric_der_flux[1][0][0][2],
           spatial_metric_der_flux[1][0][1][0],
           spatial_metric_der_flux[1][0][1][1],
           spatial_metric_der_flux[1][0][1][2],
           spatial_metric_der_flux[1][0][2][0],
           spatial_metric_der_flux[1][0][2][1],
           spatial_metric_der_flux[1][0][2][2],
           spatial_metric_der_flux[1][1][0][0],
           spatial_metric_der_flux[1][1][0][1],
           spatial_metric_der_flux[1][1][0][2],
           spatial_metric_der_flux[1][1][1][0],
           spatial_metric_der_flux[1][1][1][1],
           spatial_metric_der_flux[1][1][1][2],
           spatial_metric_der_flux[1][1][2][0],
           spatial_metric_der_flux[1][1][2][1],
           spatial_metric_der_flux[1][1][2][2],
           spatial_metric_der_flux[1][2][0][0],
           spatial_metric_der_flux[1][2][0][1],
           spatial_metric_der_flux[1][2][0][2],
           spatial_metric_der_flux[1][2][1][0],
           spatial_metric_der_flux[1][2][1][1],
           spatial_metric_der_flux[1][2][1][2],
           spatial_metric_der_flux[1][2][2][0],
           spatial_metric_der_flux[1][2][2][1],
           spatial_metric_der_flux[1][2][2][2],
           lapse_der_flux[1][0],
           lapse_der_flux[1][1],
           lapse_der_flux[1][2],
           aux_vect_flux[1][0],
           aux_vect_flux[1][1],
           aux_vect_flux[1][2]},
          {extrinsic_curvature_flux[2][0][0],
           extrinsic_curvature_flux[2][0][1],
           extrinsic_curvature_flux[2][0][2],
           extrinsic_curvature_flux[2][1][0],
           extrinsic_curvature_flux[2][1][1],
           extrinsic_curvature_flux[2][1][2],
           extrinsic_curvature_flux[2][2][0],
           extrinsic_curvature_flux[2][2][1],
           extrinsic_curvature_flux[2][2][2],
           spatial_metric_der_flux[2][0][0][0],
           spatial_metric_der_flux[2][0][0][1],
           spatial_metric_der_flux[2][0][0][2],
           spatial_metric_der_flux[2][0][1][0],
           spatial_metric_der_flux[2][0][1][1],
           spatial_metric_der_flux[2][0][1][2],
           spatial_metric_der_flux[2][0][2][0],
           spatial_metric_der_flux[2][0][2][1],
           spatial_metric_der_flux[2][0][2][2],
           spatial_metric_der_flux[2][1][0][0],
           spatial_metric_der_flux[2][1][0][1],
           spatial_metric_der_flux[2][1][0][2],
           spatial_metric_der_flux[2][1][1][0],
           spatial_metric_der_flux[2][1][1][1],
           spatial_metric_der_flux[2][1][1][2],
           spatial_metric_der_flux[2][1][2][0],
           spatial_metric_der_flux[2][1][2][1],
           spatial_metric_der_flux[2][1][2][2],
           spatial_metric_der_flux[2][2][0][0],
           spatial_metric_der_flux[2][2][0][1],
           spatial_metric_der_flux[2][2][0][2],
           spatial_metric_der_flux[2][2][1][0],
           spatial_metric_der_flux[2][2][1][1],
           spatial_metric_der_flux[2][2][1][2],
           spatial_metric_der_flux[2][2][2][0],
           spatial_metric_der_flux[2][2][2][1],
           spatial_metric_der_flux[2][2][2][2],
           lapse_der_flux[2][0],
           lapse_der_flux[2][1],
           lapse_der_flux[2][2],
           aux_vect_flux[2][0],
           aux_vect_flux[2][1],
           aux_vect_flux[2][2]}
        };

        double norm[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};

        double tau1[3][3] = {{0.0, 1.0, 0.0}, {1.0, 0.0, 0.0}, {1.0, 0.0, 0.0}};

        double tau2[3][3] = {{0.0, 0.0, 1.0}, {0.0, 0.0, -1.0}, {0.0, 1.0, 0.0}};

        double q_local[64], flux_local[64], flux[64];
        for (int d = 0; d < 3; d++) {
          vacuum_einstein->rotate_to_local_func(
            vacuum_einstein, tau1[d], tau2[d], norm[d], q, q_local
          );
          gkyl_vacuum_einstein_frame_flux(
            &(struct gkyl_vacuum_einstein_frame_par){
              .excision_threshold = excision_threshold,
              .spacetime_slicing = spacetime_slicing,
              .spacetime_evolution = spacetime_evolution,
              .shift_condition = GKYL_HELD_SHIFT,
              .shift_driver_c = 0.0,
              .shift_driver_eta = 0.0,
            },
            q_local, flux_local
          );
          vacuum_einstein->rotate_to_global_func(
            vacuum_einstein, tau1[d], tau2[d], norm[d], flux_local, flux
          );

          for (int i = 0; i < 42; i++) {
            TEST_CHECK(gkyl_compare(flux[i + 10], fluxes[d][i], 1e-5));
          }
        }

        double q_l[64], q_g[64];
        for (int d = 0; d < 3; d++) {
          gkyl_wv_eqn_rotate_to_local(vacuum_einstein, tau1[d], tau2[d], norm[d], q, q_l);
          gkyl_wv_eqn_rotate_to_global(vacuum_einstein, tau1[d], tau2[d], norm[d], q_l, q_g);

          for (int i = 0; i < 64; i++) {
            TEST_CHECK(gkyl_compare(q[i], q_g[i], 1e-14));
          }

          // The characteristic amplitudes of a vector at a state recompose to it.
          double amp[64], q1[64];
          struct gkyl_vacuum_einstein_frame_eig eig;
          gkyl_vacuum_einstein_frame_eig_state(
            &container_of(vacuum_einstein, struct wv_vacuum_einstein, eqn)->par, q_local, &eig
          );
          gkyl_vacuum_einstein_frame_char_amp(&eig, q_local, amp);
          gkyl_vacuum_einstein_frame_char_recomp(&eig, amp, q1);

          for (int i = 0; i < 64; i++) {
            TEST_CHECK(gkyl_compare(q_local[i], q1[i], 1e-14));
          }
        }
      }

      for (int i = 0; i < 3; i++) {
        gkyl_free(spatial_metric[i]);
        gkyl_free(inv_spatial_metric[i]);
        gkyl_free(extrinsic_curvature[i]);
        gkyl_free(shift_der[i]);

        for (int j = 0; j < 3; j++) {
          gkyl_free(spatial_metric_der[i][j]);
        }
        gkyl_free(spatial_metric_der[i]);
      }
      gkyl_free(spatial_metric);
      gkyl_free(inv_spatial_metric);
      gkyl_free(extrinsic_curvature);
      gkyl_free(shift);
      gkyl_free(lapse_der);
      gkyl_free(shift_der);
      gkyl_free(spatial_metric_der);
    }
  }

  gkyl_wv_eqn_release(vacuum_einstein);
  gkyl_gr_spacetime_release(spacetime);
}

void
test_vacuum_einstein_waves_schwarzschild_ho()
{
  double excision_threshold = 0.3;
  enum gkyl_spacetime_slicing spacetime_slicing = GKYL_1PLUSLOG_SLICING;
  enum gkyl_spacetime_evolution spacetime_evolution = GKYL_EINSTEIN_EVOLUTION;
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 0.1, 0.0, 0.0, 0.0, 0.0);
  struct gkyl_wv_eqn *vacuum_einstein =
    gkyl_wv_vacuum_einstein_new(excision_threshold, spacetime_slicing, spacetime_evolution, false);

  for (int x_ind = -10; x_ind < 11; x_ind++) {
    for (int y_ind = -10; y_ind < 11; y_ind++) {
      double x = 0.1 * x_ind;
      double y = 0.1 * y_ind;

      double spatial_det_l, spatial_det_r;
      double lapse_l, lapse_r;
      double *shift_l = gkyl_malloc(sizeof(double[3]));
      double *shift_r = gkyl_malloc(sizeof(double[3]));
      bool in_excision_region_l, in_excision_region_r;

      double **spatial_metric_l = gkyl_malloc(sizeof(double *[3]));
      double **spatial_metric_r = gkyl_malloc(sizeof(double *[3]));
      double **inv_spatial_metric_l = gkyl_malloc(sizeof(double *[3]));
      double **inv_spatial_metric_r = gkyl_malloc(sizeof(double *[3]));
      for (int i = 0; i < 3; i++) {
        spatial_metric_l[i] = gkyl_malloc(sizeof(double[3]));
        spatial_metric_r[i] = gkyl_malloc(sizeof(double[3]));
        inv_spatial_metric_l[i] = gkyl_malloc(sizeof(double[3]));
        inv_spatial_metric_r[i] = gkyl_malloc(sizeof(double[3]));
      }

      double **extrinsic_curvature_l = gkyl_malloc(sizeof(double *[3]));
      double **extrinsic_curvature_r = gkyl_malloc(sizeof(double *[3]));
      for (int i = 0; i < 3; i++) {
        extrinsic_curvature_l[i] = gkyl_malloc(sizeof(double[3]));
        extrinsic_curvature_r[i] = gkyl_malloc(sizeof(double[3]));
      }

      double *lapse_der_l = gkyl_malloc(sizeof(double[3]));
      double *lapse_der_r = gkyl_malloc(sizeof(double[3]));
      double **shift_der_l = gkyl_malloc(sizeof(double *[3]));
      double **shift_der_r = gkyl_malloc(sizeof(double *[3]));
      for (int i = 0; i < 3; i++) {
        shift_der_l[i] = gkyl_malloc(sizeof(double[3]));
        shift_der_r[i] = gkyl_malloc(sizeof(double[3]));
      }

      double ***spatial_metric_der_l = gkyl_malloc(sizeof(double **[3]));
      double ***spatial_metric_der_r = gkyl_malloc(sizeof(double **[3]));
      for (int i = 0; i < 3; i++) {
        spatial_metric_der_l[i] = gkyl_malloc(sizeof(double *[3]));
        spatial_metric_der_r[i] = gkyl_malloc(sizeof(double *[3]));

        for (int j = 0; j < 3; j++) {
          spatial_metric_der_l[i][j] = gkyl_malloc(sizeof(double[3]));
          spatial_metric_der_r[i][j] = gkyl_malloc(sizeof(double[3]));
        }
      }

      spacetime->spatial_metric_det_func(spacetime, 0.0, x - 0.1, y, 0.0, &spatial_det_l);
      spacetime->spatial_metric_det_func(spacetime, 0.0, x + 0.1, y, 0.0, &spatial_det_r);
      spacetime->lapse_function_func(spacetime, 0.0, x - 0.1, y, 0.0, &lapse_l);
      spacetime->lapse_function_func(spacetime, 0.0, x + 0.1, y, 0.0, &lapse_r);
      spacetime->shift_vector_func(spacetime, 0.0, x - 0.1, y, 0.0, &shift_l);
      spacetime->shift_vector_func(spacetime, 0.0, x + 0.1, y, 0.0, &shift_r);
      spacetime->excision_region_func(spacetime, 0.0, x - 0.1, y, 0.0, &in_excision_region_l);
      spacetime->excision_region_func(spacetime, 0.0, x + 0.1, y, 0.0, &in_excision_region_r);

      spacetime->spatial_metric_tensor_func(spacetime, 0.0, x - 0.1, y, 0.0, &spatial_metric_l);
      spacetime->spatial_metric_tensor_func(spacetime, 0.0, x + 0.1, y, 0.0, &spatial_metric_r);
      spacetime->spatial_inv_metric_tensor_func(
        spacetime, 0.0, x - 0.1, y, 0.0, &inv_spatial_metric_l
      );
      spacetime->spatial_inv_metric_tensor_func(
        spacetime, 0.0, x + 0.1, y, 0.0, &inv_spatial_metric_r
      );
      spacetime->extrinsic_curvature_tensor_func(
        spacetime, 0.0, x - 0.1, y, 0.0, 0.1, 0.1, 0.1, &extrinsic_curvature_l
      );
      spacetime->extrinsic_curvature_tensor_func(
        spacetime, 0.0, x + 0.1, y, 0.0, 0.1, 0.1, 0.1, &extrinsic_curvature_r
      );

      spacetime->lapse_function_der_func(
        spacetime, 0.0, x - 0.1, y, 0.0, 0.1, 0.1, 0.1, &lapse_der_l
      );
      spacetime->lapse_function_der_func(
        spacetime, 0.0, x + 0.1, y, 0.0, 0.1, 0.1, 0.1, &lapse_der_r
      );
      spacetime->shift_vector_der_func(spacetime, 0.0, x - 0.1, y, 0.0, 0.1, 0.1, 0.1, &shift_der_l);
      spacetime->shift_vector_der_func(spacetime, 0.0, x + 0.1, y, 0.0, 0.1, 0.1, 0.1, &shift_der_r);
      spacetime->spatial_metric_tensor_der_func(
        spacetime, 0.0, x - 0.1, y, 0.0, 0.1, 0.1, 0.1, &spatial_metric_der_l
      );
      spacetime->spatial_metric_tensor_der_func(
        spacetime, 0.0, x + 0.1, y, 0.0, 0.1, 0.1, 0.1, &spatial_metric_der_r
      );

      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          for (int k = 0; k < 3; k++) {
            spatial_metric_der_l[i][j][k] = 0.5 * spatial_metric_der_l[i][j][k];
            spatial_metric_der_r[i][j][k] = 0.5 * spatial_metric_der_r[i][j][k];
          }

          shift_der_l[i][j] = 0.5 * shift_der_l[i][j];
          shift_der_r[i][j] = 0.5 * shift_der_r[i][j];
        }
      }

      for (int i = 0; i < 3; i++) {
        lapse_der_l[i] = lapse_der_l[i] / lapse_l;
        lapse_der_r[i] = lapse_der_r[i] / lapse_r;
      }

      double extrinsic_curvature_trace_l = 0.0;
      double extrinsic_curvature_trace_r = 0.0;
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          extrinsic_curvature_trace_l += inv_spatial_metric_l[i][j] * extrinsic_curvature_l[i][j];
          extrinsic_curvature_trace_r += inv_spatial_metric_r[i][j] * extrinsic_curvature_r[i][j];
        }
      }

      double spatial_metric_der_raised1_l[3][3][3];
      double spatial_metric_der_raised1_r[3][3][3];
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          for (int k = 0; k < 3; k++) {
            spatial_metric_der_raised1_l[k][i][j] = 0.0;
            spatial_metric_der_raised1_r[k][i][j] = 0.0;

            for (int l = 0; l < 3; l++) {
              spatial_metric_der_raised1_l[k][i][j] +=
                inv_spatial_metric_l[k][l] * spatial_metric_der_l[l][i][j];
              spatial_metric_der_raised1_r[k][i][j] +=
                inv_spatial_metric_r[k][l] * spatial_metric_der_r[l][i][j];
            }
          }
        }
      }

      double spatial_metric_der_raised3_l[3][3][3];
      double spatial_metric_der_raised3_r[3][3][3];
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          for (int k = 0; k < 3; k++) {
            spatial_metric_der_raised3_l[i][j][k] = 0.0;
            spatial_metric_der_raised3_r[i][j][k] = 0.0;

            for (int l = 0; l < 3; l++) {
              spatial_metric_der_raised3_l[i][j][k] +=
                inv_spatial_metric_l[l][k] * spatial_metric_der_l[i][j][l];
              spatial_metric_der_raised3_r[i][j][k] +=
                inv_spatial_metric_r[l][k] * spatial_metric_der_r[i][j][l];
            }
          }
        }
      }

      double aux_vect_l[3];
      double aux_vect_r[3];
      for (int i = 0; i < 3; i++) {
        aux_vect_l[i] = 0.0;
        aux_vect_r[i] = 0.0;

        for (int s = 0; s < 3; s++) {
          aux_vect_l[i] += spatial_metric_der_raised3_l[i][s][s];
          aux_vect_l[i] -= spatial_metric_der_raised1_l[s][s][i];

          aux_vect_r[i] += spatial_metric_der_raised3_r[i][s][s];
          aux_vect_r[i] -= spatial_metric_der_raised1_r[s][s][i];
        }
      }

      double aux_vect_raised_l[3];
      double aux_vect_raised_r[3];
      for (int k = 0; k < 3; k++) {
        aux_vect_raised_l[k] = 0.0;
        aux_vect_raised_r[k] = 0.0;

        for (int l = 0; l < 3; l++) {
          aux_vect_raised_l[k] += inv_spatial_metric_l[k][l] * aux_vect_l[l];
          aux_vect_raised_r[k] += inv_spatial_metric_r[k][l] * aux_vect_r[l];
        }
      }

      double shift_der_lowered_l[3][3];
      double shift_der_lowered_r[3][3];
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          shift_der_lowered_l[i][j] = 0.0;
          shift_der_lowered_r[i][j] = 0.0;

          for (int k = 0; k < 3; k++) {
            shift_der_lowered_l[i][j] += spatial_metric_l[k][j] * shift_der_l[i][k];
            shift_der_lowered_r[i][j] += spatial_metric_r[k][j] * shift_der_r[i][k];
          }
        }
      }

      double shift_der_switched_l[3][3];
      double shift_der_switched_r[3][3];
      for (int i = 0; i < 3; i++) {
        for (int k = 0; k < 3; k++) {
          shift_der_switched_l[i][k] = 0.0;
          shift_der_switched_r[i][k] = 0.0;

          for (int l = 0; l < 3; l++) {
            for (int m = 0; m < 3; m++) {
              shift_der_switched_l[i][k] +=
                inv_spatial_metric_l[i][l] * spatial_metric_l[m][k] * shift_der_l[l][m];
              shift_der_switched_r[i][k] +=
                inv_spatial_metric_r[i][l] * spatial_metric_r[m][k] * shift_der_r[l][m];
            }
          }
        }
      }

      double symmetrized_shift_l[3][3];
      double symmetrized_shift_r[3][3];
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          symmetrized_shift_l[i][j] =
            (1.0 / lapse_l) * (shift_der_lowered_l[i][j] + shift_der_lowered_l[j][i]);
          symmetrized_shift_r[i][j] =
            (1.0 / lapse_r) * (shift_der_lowered_r[i][j] + shift_der_lowered_r[j][i]);
        }
      }

      if (!in_excision_region_l && !in_excision_region_r) {
        double ql[64], qr[64];
        ql[0] = spatial_metric_l[0][0];
        ql[1] = spatial_metric_l[0][1];
        ql[2] = spatial_metric_l[0][2];
        ql[3] = spatial_metric_l[1][0];
        ql[4] = spatial_metric_l[1][1];
        ql[5] = spatial_metric_l[1][2];
        ql[6] = spatial_metric_l[2][0];
        ql[7] = spatial_metric_l[2][1];
        ql[8] = spatial_metric_l[2][2];

        ql[9] = lapse_l;

        ql[10] = extrinsic_curvature_l[0][0];
        ql[11] = extrinsic_curvature_l[0][1];
        ql[12] = extrinsic_curvature_l[0][2];
        ql[13] = extrinsic_curvature_l[1][0];
        ql[14] = extrinsic_curvature_l[1][1];
        ql[15] = extrinsic_curvature_l[1][2];
        ql[16] = extrinsic_curvature_l[2][0];
        ql[17] = extrinsic_curvature_l[2][1];
        ql[18] = extrinsic_curvature_l[2][2];

        ql[19] = spatial_metric_der_l[0][0][0];
        ql[20] = spatial_metric_der_l[0][0][1];
        ql[21] = spatial_metric_der_l[0][0][2];
        ql[22] = spatial_metric_der_l[0][1][0];
        ql[23] = spatial_metric_der_l[0][1][1];
        ql[24] = spatial_metric_der_l[0][1][2];
        ql[25] = spatial_metric_der_l[0][2][0];
        ql[26] = spatial_metric_der_l[0][2][1];
        ql[27] = spatial_metric_der_l[0][2][2];

        ql[28] = spatial_metric_der_l[1][0][0];
        ql[29] = spatial_metric_der_l[1][0][1];
        ql[30] = spatial_metric_der_l[1][0][2];
        ql[31] = spatial_metric_der_l[1][1][0];
        ql[32] = spatial_metric_der_l[1][1][1];
        ql[33] = spatial_metric_der_l[1][1][2];
        ql[34] = spatial_metric_der_l[1][2][0];
        ql[35] = spatial_metric_der_l[1][2][1];
        ql[36] = spatial_metric_der_l[1][2][2];

        ql[37] = spatial_metric_der_l[2][0][0];
        ql[38] = spatial_metric_der_l[2][0][1];
        ql[39] = spatial_metric_der_l[2][0][2];
        ql[40] = spatial_metric_der_l[2][1][0];
        ql[41] = spatial_metric_der_l[2][1][1];
        ql[42] = spatial_metric_der_l[2][1][2];
        ql[43] = spatial_metric_der_l[2][2][0];
        ql[44] = spatial_metric_der_l[2][2][1];
        ql[45] = spatial_metric_der_l[2][2][2];

        ql[46] = lapse_der_l[0];
        ql[47] = lapse_der_l[1];
        ql[48] = lapse_der_l[2];

        ql[49] = aux_vect_l[0];
        ql[50] = aux_vect_l[1];
        ql[51] = aux_vect_l[2];

        ql[52] = shift_l[0];
        ql[53] = shift_l[1];
        ql[54] = shift_l[2];

        ql[55] = shift_der_l[0][0];
        ql[56] = shift_der_l[0][1];
        ql[57] = shift_der_l[0][2];
        ql[58] = shift_der_l[1][0];
        ql[59] = shift_der_l[1][1];
        ql[60] = shift_der_l[1][2];
        ql[61] = shift_der_l[2][0];
        ql[62] = shift_der_l[2][1];
        ql[63] = shift_der_l[2][2];

        qr[0] = spatial_metric_r[0][0];
        qr[1] = spatial_metric_r[0][1];
        qr[2] = spatial_metric_r[0][2];
        qr[3] = spatial_metric_r[1][0];
        qr[4] = spatial_metric_r[1][1];
        qr[5] = spatial_metric_r[1][2];
        qr[6] = spatial_metric_r[2][0];
        qr[7] = spatial_metric_r[2][1];
        qr[8] = spatial_metric_r[2][2];

        qr[9] = lapse_r;

        qr[10] = extrinsic_curvature_r[0][0];
        qr[11] = extrinsic_curvature_r[0][1];
        qr[12] = extrinsic_curvature_r[0][2];
        qr[13] = extrinsic_curvature_r[1][0];
        qr[14] = extrinsic_curvature_r[1][1];
        qr[15] = extrinsic_curvature_r[1][2];
        qr[16] = extrinsic_curvature_r[2][0];
        qr[17] = extrinsic_curvature_r[2][1];
        qr[18] = extrinsic_curvature_r[2][2];

        qr[19] = spatial_metric_der_r[0][0][0];
        qr[20] = spatial_metric_der_r[0][0][1];
        qr[21] = spatial_metric_der_r[0][0][2];
        qr[22] = spatial_metric_der_r[0][1][0];
        qr[23] = spatial_metric_der_r[0][1][1];
        qr[24] = spatial_metric_der_r[0][1][2];
        qr[25] = spatial_metric_der_r[0][2][0];
        qr[26] = spatial_metric_der_r[0][2][1];
        qr[27] = spatial_metric_der_r[0][2][2];

        qr[28] = spatial_metric_der_r[1][0][0];
        qr[29] = spatial_metric_der_r[1][0][1];
        qr[30] = spatial_metric_der_r[1][0][2];
        qr[31] = spatial_metric_der_r[1][1][0];
        qr[32] = spatial_metric_der_r[1][1][1];
        qr[33] = spatial_metric_der_r[1][1][2];
        qr[34] = spatial_metric_der_r[1][2][0];
        qr[35] = spatial_metric_der_r[1][2][1];
        qr[36] = spatial_metric_der_r[1][2][2];

        qr[37] = spatial_metric_der_r[2][0][0];
        qr[38] = spatial_metric_der_r[2][0][1];
        qr[39] = spatial_metric_der_r[2][0][2];
        qr[40] = spatial_metric_der_r[2][1][0];
        qr[41] = spatial_metric_der_r[2][1][1];
        qr[42] = spatial_metric_der_r[2][1][2];
        qr[43] = spatial_metric_der_r[2][2][0];
        qr[44] = spatial_metric_der_r[2][2][1];
        qr[45] = spatial_metric_der_r[2][2][2];

        qr[46] = lapse_der_r[0];
        qr[47] = lapse_der_r[1];
        qr[48] = lapse_der_r[2];

        qr[49] = aux_vect_r[0];
        qr[50] = aux_vect_r[1];
        qr[51] = aux_vect_r[2];

        qr[52] = shift_r[0];
        qr[53] = shift_r[1];
        qr[54] = shift_r[2];

        qr[55] = shift_der_r[0][0];
        qr[56] = shift_der_r[0][1];
        qr[57] = shift_der_r[0][2];
        qr[58] = shift_der_r[1][0];
        qr[59] = shift_der_r[1][1];
        qr[60] = shift_der_r[1][2];
        qr[61] = shift_der_r[2][0];
        qr[62] = shift_der_r[2][1];
        qr[63] = shift_der_r[2][2];

        double norm[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};

        double tau1[3][3] = {{0.0, 1.0, 0.0}, {1.0, 0.0, 0.0}, {1.0, 0.0, 0.0}};

        double tau2[3][3] = {{0.0, 0.0, 1.0}, {0.0, 0.0, -1.0}, {0.0, 1.0, 0.0}};

        for (int d = 0; d < 3; d++) {
          double speeds[2], waves[2 * 64], waves_local[2 * 64];

          double ql_local[64], qr_local[64];
          gkyl_wv_eqn_rotate_to_local(vacuum_einstein, tau1[d], tau2[d], norm[d], ql, ql_local);
          gkyl_wv_eqn_rotate_to_local(vacuum_einstein, tau1[d], tau2[d], norm[d], qr, qr_local);

          double delta[64];
          for (int i = 0; i < 64; i++) {
            delta[i] = qr_local[i] - ql_local[i];
          }

          gkyl_wv_eqn_waves(
            vacuum_einstein, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, delta, ql_local,
            qr_local, 1.0, 1.0, waves_local, speeds
          );

          double apdq_local[64], amdq_local[64];
          gkyl_wv_eqn_qfluct(
            vacuum_einstein, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, ql_local,
            qr_local, 1.0, 1.0, waves_local, speeds, amdq_local, apdq_local
          );

          for (int i = 0; i < 2; i++) {
            gkyl_wv_eqn_rotate_to_global(
              vacuum_einstein, tau1[d], tau2[d], norm[d], &waves_local[i * 64], &waves[i * 64]
            );
          }

          double apdq[64], amdq[64];
          gkyl_wv_eqn_rotate_to_global(vacuum_einstein, tau1[d], tau2[d], norm[d], apdq_local, apdq);
          gkyl_wv_eqn_rotate_to_global(vacuum_einstein, tau1[d], tau2[d], norm[d], amdq_local, amdq);

          double fl_local[64], fr_local[64];
          gkyl_vacuum_einstein_frame_face_fluxes(
            &(struct gkyl_vacuum_einstein_frame_par){
              .excision_threshold = excision_threshold,
              .spacetime_slicing = spacetime_slicing,
              .spacetime_evolution = spacetime_evolution,
              .shift_condition = GKYL_HELD_SHIFT,
              .shift_driver_c = 0.0,
              .shift_driver_eta = 0.0,
            },
            ql_local, qr_local, fl_local, fr_local
          );

          double fl[64], fr[64];
          gkyl_wv_eqn_rotate_to_global(vacuum_einstein, tau1[d], tau2[d], norm[d], fl_local, fl);
          gkyl_wv_eqn_rotate_to_global(vacuum_einstein, tau1[d], tau2[d], norm[d], fr_local, fr);

          for (int i = 0; i < 64; i++) {
            // The jump of an advected row is a small difference of the two states: to round-off of
            // the states.
            double jump = fr[i] - fl[i], fluct = amdq[i] + apdq[i];
            TEST_CHECK(fabs(jump - fluct) <= 1.0e-10 * fabs(jump) + 1.0e-14);
            TEST_MSG("component %d: %.17g against %.17g", i, jump, fluct);
          }
        }
      }

      for (int i = 0; i < 3; i++) {
        gkyl_free(spatial_metric_l[i]);
        gkyl_free(spatial_metric_r[i]);
        gkyl_free(inv_spatial_metric_l[i]);
        gkyl_free(inv_spatial_metric_r[i]);
        gkyl_free(extrinsic_curvature_l[i]);
        gkyl_free(extrinsic_curvature_r[i]);
        gkyl_free(shift_der_l[i]);
        gkyl_free(shift_der_r[i]);

        for (int j = 0; j < 3; j++) {
          gkyl_free(spatial_metric_der_l[i][j]);
          gkyl_free(spatial_metric_der_r[i][j]);
        }
        gkyl_free(spatial_metric_der_l[i]);
        gkyl_free(spatial_metric_der_r[i]);
      }
      gkyl_free(spatial_metric_l);
      gkyl_free(spatial_metric_r);
      gkyl_free(inv_spatial_metric_l);
      gkyl_free(inv_spatial_metric_r);
      gkyl_free(extrinsic_curvature_l);
      gkyl_free(extrinsic_curvature_r);
      gkyl_free(shift_l);
      gkyl_free(shift_r);
      gkyl_free(lapse_der_l);
      gkyl_free(lapse_der_r);
      gkyl_free(shift_der_l);
      gkyl_free(shift_der_r);
      gkyl_free(spatial_metric_der_l);
      gkyl_free(spatial_metric_der_r);
    }
  }

  gkyl_wv_eqn_release(vacuum_einstein);
  gkyl_gr_spacetime_release(spacetime);
}

void
test_vacuum_einstein_waves_kerr_ho()
{
  double excision_threshold = 0.3;
  enum gkyl_spacetime_slicing spacetime_slicing = GKYL_1PLUSLOG_SLICING;
  enum gkyl_spacetime_evolution spacetime_evolution = GKYL_EINSTEIN_EVOLUTION;
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 0.1, 0.9, 0.0, 0.0, 0.0);
  struct gkyl_wv_eqn *vacuum_einstein =
    gkyl_wv_vacuum_einstein_new(excision_threshold, spacetime_slicing, spacetime_evolution, false);

  for (int x_ind = -10; x_ind < 11; x_ind++) {
    for (int y_ind = -10; y_ind < 11; y_ind++) {
      double x = 0.1 * x_ind;
      double y = 0.1 * y_ind;

      double spatial_det_l, spatial_det_r;
      double lapse_l, lapse_r;
      double *shift_l = gkyl_malloc(sizeof(double[3]));
      double *shift_r = gkyl_malloc(sizeof(double[3]));
      bool in_excision_region_l, in_excision_region_r;

      double **spatial_metric_l = gkyl_malloc(sizeof(double *[3]));
      double **spatial_metric_r = gkyl_malloc(sizeof(double *[3]));
      double **inv_spatial_metric_l = gkyl_malloc(sizeof(double *[3]));
      double **inv_spatial_metric_r = gkyl_malloc(sizeof(double *[3]));
      for (int i = 0; i < 3; i++) {
        spatial_metric_l[i] = gkyl_malloc(sizeof(double[3]));
        spatial_metric_r[i] = gkyl_malloc(sizeof(double[3]));
        inv_spatial_metric_l[i] = gkyl_malloc(sizeof(double[3]));
        inv_spatial_metric_r[i] = gkyl_malloc(sizeof(double[3]));
      }

      double **extrinsic_curvature_l = gkyl_malloc(sizeof(double *[3]));
      double **extrinsic_curvature_r = gkyl_malloc(sizeof(double *[3]));
      for (int i = 0; i < 3; i++) {
        extrinsic_curvature_l[i] = gkyl_malloc(sizeof(double[3]));
        extrinsic_curvature_r[i] = gkyl_malloc(sizeof(double[3]));
      }

      double *lapse_der_l = gkyl_malloc(sizeof(double[3]));
      double *lapse_der_r = gkyl_malloc(sizeof(double[3]));
      double **shift_der_l = gkyl_malloc(sizeof(double *[3]));
      double **shift_der_r = gkyl_malloc(sizeof(double *[3]));
      for (int i = 0; i < 3; i++) {
        shift_der_l[i] = gkyl_malloc(sizeof(double[3]));
        shift_der_r[i] = gkyl_malloc(sizeof(double[3]));
      }

      double ***spatial_metric_der_l = gkyl_malloc(sizeof(double **[3]));
      double ***spatial_metric_der_r = gkyl_malloc(sizeof(double **[3]));
      for (int i = 0; i < 3; i++) {
        spatial_metric_der_l[i] = gkyl_malloc(sizeof(double *[3]));
        spatial_metric_der_r[i] = gkyl_malloc(sizeof(double *[3]));

        for (int j = 0; j < 3; j++) {
          spatial_metric_der_l[i][j] = gkyl_malloc(sizeof(double[3]));
          spatial_metric_der_r[i][j] = gkyl_malloc(sizeof(double[3]));
        }
      }

      spacetime->spatial_metric_det_func(spacetime, 0.0, x - 0.1, y, 0.0, &spatial_det_l);
      spacetime->spatial_metric_det_func(spacetime, 0.0, x + 0.1, y, 0.0, &spatial_det_r);
      spacetime->lapse_function_func(spacetime, 0.0, x - 0.1, y, 0.0, &lapse_l);
      spacetime->lapse_function_func(spacetime, 0.0, x + 0.1, y, 0.0, &lapse_r);
      spacetime->shift_vector_func(spacetime, 0.0, x - 0.1, y, 0.0, &shift_l);
      spacetime->shift_vector_func(spacetime, 0.0, x + 0.1, y, 0.0, &shift_r);
      spacetime->excision_region_func(spacetime, 0.0, x - 0.1, y, 0.0, &in_excision_region_l);
      spacetime->excision_region_func(spacetime, 0.0, x + 0.1, y, 0.0, &in_excision_region_r);

      spacetime->spatial_metric_tensor_func(spacetime, 0.0, x - 0.1, y, 0.0, &spatial_metric_l);
      spacetime->spatial_metric_tensor_func(spacetime, 0.0, x + 0.1, y, 0.0, &spatial_metric_r);
      spacetime->spatial_inv_metric_tensor_func(
        spacetime, 0.0, x - 0.1, y, 0.0, &inv_spatial_metric_l
      );
      spacetime->spatial_inv_metric_tensor_func(
        spacetime, 0.0, x + 0.1, y, 0.0, &inv_spatial_metric_r
      );
      spacetime->extrinsic_curvature_tensor_func(
        spacetime, 0.0, x - 0.1, y, 0.0, 0.1, 0.1, 0.1, &extrinsic_curvature_l
      );
      spacetime->extrinsic_curvature_tensor_func(
        spacetime, 0.0, x + 0.1, y, 0.0, 0.1, 0.1, 0.1, &extrinsic_curvature_r
      );

      spacetime->lapse_function_der_func(
        spacetime, 0.0, x - 0.1, y, 0.0, 0.1, 0.1, 0.1, &lapse_der_l
      );
      spacetime->lapse_function_der_func(
        spacetime, 0.0, x + 0.1, y, 0.0, 0.1, 0.1, 0.1, &lapse_der_r
      );
      spacetime->shift_vector_der_func(spacetime, 0.0, x - 0.1, y, 0.0, 0.1, 0.1, 0.1, &shift_der_l);
      spacetime->shift_vector_der_func(spacetime, 0.0, x + 0.1, y, 0.0, 0.1, 0.1, 0.1, &shift_der_r);
      spacetime->spatial_metric_tensor_der_func(
        spacetime, 0.0, x - 0.1, y, 0.0, 0.1, 0.1, 0.1, &spatial_metric_der_l
      );
      spacetime->spatial_metric_tensor_der_func(
        spacetime, 0.0, x + 0.1, y, 0.0, 0.1, 0.1, 0.1, &spatial_metric_der_r
      );

      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          for (int k = 0; k < 3; k++) {
            spatial_metric_der_l[i][j][k] = 0.5 * spatial_metric_der_l[i][j][k];
            spatial_metric_der_r[i][j][k] = 0.5 * spatial_metric_der_r[i][j][k];
          }

          shift_der_l[i][j] = 0.5 * shift_der_l[i][j];
          shift_der_r[i][j] = 0.5 * shift_der_r[i][j];
        }
      }

      for (int i = 0; i < 3; i++) {
        lapse_der_l[i] = lapse_der_l[i] / lapse_l;
        lapse_der_r[i] = lapse_der_r[i] / lapse_r;
      }

      double extrinsic_curvature_trace_l = 0.0;
      double extrinsic_curvature_trace_r = 0.0;
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          extrinsic_curvature_trace_l += inv_spatial_metric_l[i][j] * extrinsic_curvature_l[i][j];
          extrinsic_curvature_trace_r += inv_spatial_metric_r[i][j] * extrinsic_curvature_r[i][j];
        }
      }

      double spatial_metric_der_raised1_l[3][3][3];
      double spatial_metric_der_raised1_r[3][3][3];
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          for (int k = 0; k < 3; k++) {
            spatial_metric_der_raised1_l[k][i][j] = 0.0;
            spatial_metric_der_raised1_r[k][i][j] = 0.0;

            for (int l = 0; l < 3; l++) {
              spatial_metric_der_raised1_l[k][i][j] +=
                inv_spatial_metric_l[k][l] * spatial_metric_der_l[l][i][j];
              spatial_metric_der_raised1_r[k][i][j] +=
                inv_spatial_metric_r[k][l] * spatial_metric_der_r[l][i][j];
            }
          }
        }
      }

      double spatial_metric_der_raised3_l[3][3][3];
      double spatial_metric_der_raised3_r[3][3][3];
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          for (int k = 0; k < 3; k++) {
            spatial_metric_der_raised3_l[i][j][k] = 0.0;
            spatial_metric_der_raised3_r[i][j][k] = 0.0;

            for (int l = 0; l < 3; l++) {
              spatial_metric_der_raised3_l[i][j][k] +=
                inv_spatial_metric_l[l][k] * spatial_metric_der_l[i][j][l];
              spatial_metric_der_raised3_r[i][j][k] +=
                inv_spatial_metric_r[l][k] * spatial_metric_der_r[i][j][l];
            }
          }
        }
      }

      double aux_vect_l[3];
      double aux_vect_r[3];
      for (int i = 0; i < 3; i++) {
        aux_vect_l[i] = 0.0;
        aux_vect_r[i] = 0.0;

        for (int s = 0; s < 3; s++) {
          aux_vect_l[i] += spatial_metric_der_raised3_l[i][s][s];
          aux_vect_l[i] -= spatial_metric_der_raised1_l[s][s][i];

          aux_vect_r[i] += spatial_metric_der_raised3_r[i][s][s];
          aux_vect_r[i] -= spatial_metric_der_raised1_r[s][s][i];
        }
      }

      double aux_vect_raised_l[3];
      double aux_vect_raised_r[3];
      for (int k = 0; k < 3; k++) {
        aux_vect_raised_l[k] = 0.0;
        aux_vect_raised_r[k] = 0.0;

        for (int l = 0; l < 3; l++) {
          aux_vect_raised_l[k] += inv_spatial_metric_l[k][l] * aux_vect_l[l];
          aux_vect_raised_r[k] += inv_spatial_metric_r[k][l] * aux_vect_r[l];
        }
      }

      double shift_der_lowered_l[3][3];
      double shift_der_lowered_r[3][3];
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          shift_der_lowered_l[i][j] = 0.0;
          shift_der_lowered_r[i][j] = 0.0;

          for (int k = 0; k < 3; k++) {
            shift_der_lowered_l[i][j] += spatial_metric_l[k][j] * shift_der_l[i][k];
            shift_der_lowered_r[i][j] += spatial_metric_r[k][j] * shift_der_r[i][k];
          }
        }
      }

      double shift_der_switched_l[3][3];
      double shift_der_switched_r[3][3];
      for (int i = 0; i < 3; i++) {
        for (int k = 0; k < 3; k++) {
          shift_der_switched_l[i][k] = 0.0;
          shift_der_switched_r[i][k] = 0.0;

          for (int l = 0; l < 3; l++) {
            for (int m = 0; m < 3; m++) {
              shift_der_switched_l[i][k] +=
                inv_spatial_metric_l[i][l] * spatial_metric_l[m][k] * shift_der_l[l][m];
              shift_der_switched_r[i][k] +=
                inv_spatial_metric_r[i][l] * spatial_metric_r[m][k] * shift_der_r[l][m];
            }
          }
        }
      }

      double symmetrized_shift_l[3][3];
      double symmetrized_shift_r[3][3];
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          symmetrized_shift_l[i][j] =
            (1.0 / lapse_l) * (shift_der_lowered_l[i][j] + shift_der_lowered_l[j][i]);
          symmetrized_shift_r[i][j] =
            (1.0 / lapse_r) * (shift_der_lowered_r[i][j] + shift_der_lowered_r[j][i]);
        }
      }

      if (!in_excision_region_l && !in_excision_region_r) {
        double ql[64], qr[64];
        ql[0] = spatial_metric_l[0][0];
        ql[1] = spatial_metric_l[0][1];
        ql[2] = spatial_metric_l[0][2];
        ql[3] = spatial_metric_l[1][0];
        ql[4] = spatial_metric_l[1][1];
        ql[5] = spatial_metric_l[1][2];
        ql[6] = spatial_metric_l[2][0];
        ql[7] = spatial_metric_l[2][1];
        ql[8] = spatial_metric_l[2][2];

        ql[9] = lapse_l;

        ql[10] = extrinsic_curvature_l[0][0];
        ql[11] = extrinsic_curvature_l[0][1];
        ql[12] = extrinsic_curvature_l[0][2];
        ql[13] = extrinsic_curvature_l[1][0];
        ql[14] = extrinsic_curvature_l[1][1];
        ql[15] = extrinsic_curvature_l[1][2];
        ql[16] = extrinsic_curvature_l[2][0];
        ql[17] = extrinsic_curvature_l[2][1];
        ql[18] = extrinsic_curvature_l[2][2];

        ql[19] = spatial_metric_der_l[0][0][0];
        ql[20] = spatial_metric_der_l[0][0][1];
        ql[21] = spatial_metric_der_l[0][0][2];
        ql[22] = spatial_metric_der_l[0][1][0];
        ql[23] = spatial_metric_der_l[0][1][1];
        ql[24] = spatial_metric_der_l[0][1][2];
        ql[25] = spatial_metric_der_l[0][2][0];
        ql[26] = spatial_metric_der_l[0][2][1];
        ql[27] = spatial_metric_der_l[0][2][2];

        ql[28] = spatial_metric_der_l[1][0][0];
        ql[29] = spatial_metric_der_l[1][0][1];
        ql[30] = spatial_metric_der_l[1][0][2];
        ql[31] = spatial_metric_der_l[1][1][0];
        ql[32] = spatial_metric_der_l[1][1][1];
        ql[33] = spatial_metric_der_l[1][1][2];
        ql[34] = spatial_metric_der_l[1][2][0];
        ql[35] = spatial_metric_der_l[1][2][1];
        ql[36] = spatial_metric_der_l[1][2][2];

        ql[37] = spatial_metric_der_l[2][0][0];
        ql[38] = spatial_metric_der_l[2][0][1];
        ql[39] = spatial_metric_der_l[2][0][2];
        ql[40] = spatial_metric_der_l[2][1][0];
        ql[41] = spatial_metric_der_l[2][1][1];
        ql[42] = spatial_metric_der_l[2][1][2];
        ql[43] = spatial_metric_der_l[2][2][0];
        ql[44] = spatial_metric_der_l[2][2][1];
        ql[45] = spatial_metric_der_l[2][2][2];

        ql[46] = lapse_der_l[0];
        ql[47] = lapse_der_l[1];
        ql[48] = lapse_der_l[2];

        ql[49] = aux_vect_l[0];
        ql[50] = aux_vect_l[1];
        ql[51] = aux_vect_l[2];

        ql[52] = shift_l[0];
        ql[53] = shift_l[1];
        ql[54] = shift_l[2];

        ql[55] = shift_der_l[0][0];
        ql[56] = shift_der_l[0][1];
        ql[57] = shift_der_l[0][2];
        ql[58] = shift_der_l[1][0];
        ql[59] = shift_der_l[1][1];
        ql[60] = shift_der_l[1][2];
        ql[61] = shift_der_l[2][0];
        ql[62] = shift_der_l[2][1];
        ql[63] = shift_der_l[2][2];

        qr[0] = spatial_metric_r[0][0];
        qr[1] = spatial_metric_r[0][1];
        qr[2] = spatial_metric_r[0][2];
        qr[3] = spatial_metric_r[1][0];
        qr[4] = spatial_metric_r[1][1];
        qr[5] = spatial_metric_r[1][2];
        qr[6] = spatial_metric_r[2][0];
        qr[7] = spatial_metric_r[2][1];
        qr[8] = spatial_metric_r[2][2];

        qr[9] = lapse_r;

        qr[10] = extrinsic_curvature_r[0][0];
        qr[11] = extrinsic_curvature_r[0][1];
        qr[12] = extrinsic_curvature_r[0][2];
        qr[13] = extrinsic_curvature_r[1][0];
        qr[14] = extrinsic_curvature_r[1][1];
        qr[15] = extrinsic_curvature_r[1][2];
        qr[16] = extrinsic_curvature_r[2][0];
        qr[17] = extrinsic_curvature_r[2][1];
        qr[18] = extrinsic_curvature_r[2][2];

        qr[19] = spatial_metric_der_r[0][0][0];
        qr[20] = spatial_metric_der_r[0][0][1];
        qr[21] = spatial_metric_der_r[0][0][2];
        qr[22] = spatial_metric_der_r[0][1][0];
        qr[23] = spatial_metric_der_r[0][1][1];
        qr[24] = spatial_metric_der_r[0][1][2];
        qr[25] = spatial_metric_der_r[0][2][0];
        qr[26] = spatial_metric_der_r[0][2][1];
        qr[27] = spatial_metric_der_r[0][2][2];

        qr[28] = spatial_metric_der_r[1][0][0];
        qr[29] = spatial_metric_der_r[1][0][1];
        qr[30] = spatial_metric_der_r[1][0][2];
        qr[31] = spatial_metric_der_r[1][1][0];
        qr[32] = spatial_metric_der_r[1][1][1];
        qr[33] = spatial_metric_der_r[1][1][2];
        qr[34] = spatial_metric_der_r[1][2][0];
        qr[35] = spatial_metric_der_r[1][2][1];
        qr[36] = spatial_metric_der_r[1][2][2];

        qr[37] = spatial_metric_der_r[2][0][0];
        qr[38] = spatial_metric_der_r[2][0][1];
        qr[39] = spatial_metric_der_r[2][0][2];
        qr[40] = spatial_metric_der_r[2][1][0];
        qr[41] = spatial_metric_der_r[2][1][1];
        qr[42] = spatial_metric_der_r[2][1][2];
        qr[43] = spatial_metric_der_r[2][2][0];
        qr[44] = spatial_metric_der_r[2][2][1];
        qr[45] = spatial_metric_der_r[2][2][2];

        qr[46] = lapse_der_r[0];
        qr[47] = lapse_der_r[1];
        qr[48] = lapse_der_r[2];

        qr[49] = aux_vect_r[0];
        qr[50] = aux_vect_r[1];
        qr[51] = aux_vect_r[2];

        qr[52] = shift_r[0];
        qr[53] = shift_r[1];
        qr[54] = shift_r[2];

        qr[55] = shift_der_r[0][0];
        qr[56] = shift_der_r[0][1];
        qr[57] = shift_der_r[0][2];
        qr[58] = shift_der_r[1][0];
        qr[59] = shift_der_r[1][1];
        qr[60] = shift_der_r[1][2];
        qr[61] = shift_der_r[2][0];
        qr[62] = shift_der_r[2][1];
        qr[63] = shift_der_r[2][2];

        double norm[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};

        double tau1[3][3] = {{0.0, 1.0, 0.0}, {1.0, 0.0, 0.0}, {1.0, 0.0, 0.0}};

        double tau2[3][3] = {{0.0, 0.0, 1.0}, {0.0, 0.0, -1.0}, {0.0, 1.0, 0.0}};

        for (int d = 0; d < 3; d++) {
          double speeds[2], waves[2 * 64], waves_local[2 * 64];

          double ql_local[64], qr_local[64];
          gkyl_wv_eqn_rotate_to_local(vacuum_einstein, tau1[d], tau2[d], norm[d], ql, ql_local);
          gkyl_wv_eqn_rotate_to_local(vacuum_einstein, tau1[d], tau2[d], norm[d], qr, qr_local);

          double delta[64];
          for (int i = 0; i < 64; i++) {
            delta[i] = qr_local[i] - ql_local[i];
          }

          gkyl_wv_eqn_waves(
            vacuum_einstein, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, delta, ql_local,
            qr_local, 1.0, 1.0, waves_local, speeds
          );

          double apdq_local[64], amdq_local[64];
          gkyl_wv_eqn_qfluct(
            vacuum_einstein, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, ql_local,
            qr_local, 1.0, 1.0, waves_local, speeds, amdq_local, apdq_local
          );

          for (int i = 0; i < 2; i++) {
            gkyl_wv_eqn_rotate_to_global(
              vacuum_einstein, tau1[d], tau2[d], norm[d], &waves_local[i * 64], &waves[i * 64]
            );
          }

          double apdq[64], amdq[64];
          gkyl_wv_eqn_rotate_to_global(vacuum_einstein, tau1[d], tau2[d], norm[d], apdq_local, apdq);
          gkyl_wv_eqn_rotate_to_global(vacuum_einstein, tau1[d], tau2[d], norm[d], amdq_local, amdq);

          double fl_local[64], fr_local[64];
          gkyl_vacuum_einstein_frame_face_fluxes(
            &(struct gkyl_vacuum_einstein_frame_par){
              .excision_threshold = excision_threshold,
              .spacetime_slicing = spacetime_slicing,
              .spacetime_evolution = spacetime_evolution,
              .shift_condition = GKYL_HELD_SHIFT,
              .shift_driver_c = 0.0,
              .shift_driver_eta = 0.0,
            },
            ql_local, qr_local, fl_local, fr_local
          );

          double fl[64], fr[64];
          gkyl_wv_eqn_rotate_to_global(vacuum_einstein, tau1[d], tau2[d], norm[d], fl_local, fl);
          gkyl_wv_eqn_rotate_to_global(vacuum_einstein, tau1[d], tau2[d], norm[d], fr_local, fr);

          for (int i = 0; i < 64; i++) {
            // The jump of an advected row is a small difference of the two states: to round-off of
            // the states.
            double jump = fr[i] - fl[i], fluct = amdq[i] + apdq[i];
            TEST_CHECK(fabs(jump - fluct) <= 1.0e-10 * fabs(jump) + 1.0e-14);
            TEST_MSG("component %d: %.17g against %.17g", i, jump, fluct);
          }
        }
      }

      for (int i = 0; i < 3; i++) {
        gkyl_free(spatial_metric_l[i]);
        gkyl_free(spatial_metric_r[i]);
        gkyl_free(inv_spatial_metric_l[i]);
        gkyl_free(inv_spatial_metric_r[i]);
        gkyl_free(extrinsic_curvature_l[i]);
        gkyl_free(extrinsic_curvature_r[i]);
        gkyl_free(shift_der_l[i]);
        gkyl_free(shift_der_r[i]);

        for (int j = 0; j < 3; j++) {
          gkyl_free(spatial_metric_der_l[i][j]);
          gkyl_free(spatial_metric_der_r[i][j]);
        }
        gkyl_free(spatial_metric_der_l[i]);
        gkyl_free(spatial_metric_der_r[i]);
      }
      gkyl_free(spatial_metric_l);
      gkyl_free(spatial_metric_r);
      gkyl_free(inv_spatial_metric_l);
      gkyl_free(inv_spatial_metric_r);
      gkyl_free(extrinsic_curvature_l);
      gkyl_free(extrinsic_curvature_r);
      gkyl_free(shift_l);
      gkyl_free(shift_r);
      gkyl_free(lapse_der_l);
      gkyl_free(lapse_der_r);
      gkyl_free(shift_der_l);
      gkyl_free(shift_der_r);
      gkyl_free(spatial_metric_der_l);
      gkyl_free(spatial_metric_der_r);
    }
  }

  gkyl_wv_eqn_release(vacuum_einstein);
  gkyl_gr_spacetime_release(spacetime);
}

// The 64-component state of a spacetime at (x, y, z): metric, lapse and shift from the spacetime
// object, their derivatives by central differences of step fd, and York's extrinsic curvature
// (minus the one the spacetime object returns).
static void
vacuum_einstein_state(
  const struct gkyl_gr_spacetime *spacetime, double x, double y, double z, double fd, double q[64]
)
{
  double lapse;
  double *shift = gkyl_malloc(sizeof(double[3]));
  double *lapse_der = gkyl_malloc(sizeof(double[3]));
  double **spatial_metric = gkyl_malloc(sizeof(double *[3]));
  double **inv_spatial_metric = gkyl_malloc(sizeof(double *[3]));
  double **extrinsic_curvature = gkyl_malloc(sizeof(double *[3]));
  double **shift_der = gkyl_malloc(sizeof(double *[3]));
  double ***spatial_metric_der = gkyl_malloc(sizeof(double **[3]));
  for (int i = 0; i < 3; i++) {
    spatial_metric[i] = gkyl_malloc(sizeof(double[3]));
    inv_spatial_metric[i] = gkyl_malloc(sizeof(double[3]));
    extrinsic_curvature[i] = gkyl_malloc(sizeof(double[3]));
    shift_der[i] = gkyl_malloc(sizeof(double[3]));
    spatial_metric_der[i] = gkyl_malloc(sizeof(double *[3]));
    for (int j = 0; j < 3; j++) {
      spatial_metric_der[i][j] = gkyl_malloc(sizeof(double[3]));
    }
  }

  spacetime->lapse_function_func(spacetime, 0.0, x, y, z, &lapse);
  spacetime->shift_vector_func(spacetime, 0.0, x, y, z, &shift);
  spacetime->spatial_metric_tensor_func(spacetime, 0.0, x, y, z, &spatial_metric);
  spacetime->spatial_inv_metric_tensor_func(spacetime, 0.0, x, y, z, &inv_spatial_metric);
  spacetime->extrinsic_curvature_tensor_func(
    spacetime, 0.0, x, y, z, fd, fd, fd, &extrinsic_curvature
  );
  spacetime->lapse_function_der_func(spacetime, 0.0, x, y, z, fd, fd, fd, &lapse_der);
  spacetime->shift_vector_der_func(spacetime, 0.0, x, y, z, fd, fd, fd, &shift_der);
  spacetime->spatial_metric_tensor_der_func(
    spacetime, 0.0, x, y, z, fd, fd, fd, &spatial_metric_der
  );

  // D_kij = (1/2) d_k gamma_ij and V_i = D_ik^k - D^k_ki.
  double aux_vect[3] = {0.0, 0.0, 0.0};
  for (int i = 0; i < 3; i++) {
    for (int s = 0; s < 3; s++) {
      for (int l = 0; l < 3; l++) {
        aux_vect[i] += 0.5 * inv_spatial_metric[l][s] * spatial_metric_der[i][s][l];
        aux_vect[i] -= 0.5 * inv_spatial_metric[s][l] * spatial_metric_der[l][s][i];
      }
    }
  }

  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      q[(3 * i) + j] = spatial_metric[i][j];
      q[10 + (3 * i) + j] = -extrinsic_curvature[i][j];
      q[55 + (3 * i) + j] = 0.5 * shift_der[i][j];
      for (int k = 0; k < 3; k++) {
        q[19 + (9 * i) + (3 * j) + k] = 0.5 * spatial_metric_der[i][j][k];
      }
    }
    q[46 + i] = lapse_der[i] / lapse;
    q[49 + i] = aux_vect[i];
    q[52 + i] = shift[i];
  }
  q[9] = lapse;

  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      gkyl_free(spatial_metric_der[i][j]);
    }
    gkyl_free(spatial_metric[i]);
    gkyl_free(inv_spatial_metric[i]);
    gkyl_free(extrinsic_curvature[i]);
    gkyl_free(shift_der[i]);
    gkyl_free(spatial_metric_der[i]);
  }
  gkyl_free(spatial_metric);
  gkyl_free(inv_spatial_metric);
  gkyl_free(extrinsic_curvature);
  gkyl_free(shift_der);
  gkyl_free(spatial_metric_der);
  gkyl_free(shift);
  gkyl_free(lapse_der);
}

// Right-hand side the equation object gives the state of a spacetime at x: its source, minus the
// central difference (spacing h) of each direction, taken in the frame of that direction and
// rotated back: the jump of the fluxes of the face between the states at x - h and x + h
// (gkyl_vacuum_einstein_frame_face_fluxes: the flux of the fields with flux, and the advection
// along the shift of the metric, the lapse and, under the Gamma-driver, the shift) over 2 h.
static void
vacuum_einstein_rhs(
  const struct gkyl_wv_eqn *eqn, enum gkyl_spacetime_slicing spacetime_slicing,
  enum gkyl_spacetime_evolution spacetime_evolution,
  enum gkyl_spacetime_shift_condition shift_condition, double shift_driver_c,
  double shift_driver_eta, const struct gkyl_gr_spacetime *spacetime, double fd, const double x[3],
  double h, double rhs[64]
)
{
  // Right-handed frames (normal, tangent 1, tangent 2) of the three directions.
  double frames[3][3][3] = {
    {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}},
    {{0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}, {1.0, 0.0, 0.0}},
    {{0.0, 0.0, 1.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}}
  };
  struct gkyl_vacuum_einstein_frame_par par = {
    .excision_threshold = 0.0,
    .spacetime_slicing = spacetime_slicing,
    .spacetime_evolution = spacetime_evolution,
    .shift_condition = shift_condition,
    .shift_driver_c = shift_driver_c,
    .shift_driver_eta = shift_driver_eta,
  };

  double q[64];
  vacuum_einstein_state(spacetime, x[0], x[1], x[2], fd, q);
  eqn->source_func(eqn, q, rhs);

  for (int d = 0; d < 3; d++) {
    double q_side[2][64], q_local[2][64];
    for (int side = 0; side < 2; side++) {
      double xs[3] = {x[0], x[1], x[2]};
      xs[d] += (side == 0) ? -h : h;
      vacuum_einstein_state(spacetime, xs[0], xs[1], xs[2], fd, q_side[side]);
      gkyl_wv_eqn_rotate_to_local(
        eqn, frames[d][1], frames[d][2], frames[d][0], q_side[side], q_local[side]
      );
    }
    double fl[64], fr[64], jump_local[64], jump[64];
    gkyl_vacuum_einstein_frame_face_fluxes(&par, q_local[0], q_local[1], fl, fr);
    for (int i = 0; i < 64; i++) {
      jump_local[i] = fr[i] - fl[i];
    }
    gkyl_wv_eqn_rotate_to_global(eqn, frames[d][1], frames[d][2], frames[d][0], jump_local, jump);
    for (int i = 0; i < 64; i++) {
      rhs[i] -= jump[i] / (2.0 * h);
    }
  }
}

static double
vacuum_einstein_block_max(const double *v, int lower, int upper)
{
  double block_max = 0.0;
  for (int i = lower; i < upper; i++) {
    block_max = fmax(block_max, fabs(v[i]));
  }
  return block_max;
}

void
test_vacuum_einstein_stationary_kerr()
{
  // Kerr hole in Kerr-Schild coordinates (mass 0.5, spin 0.6) at r = 3.46 M: a stationary solution,
  // so the metric, extrinsic curvature, D_kij and V_i blocks of the right-hand side vanish as h^2
  // (the metric block through its advection along the shift). The lapse and A_k blocks do not
  // vanish: 1+log slicing is not the slicing of Kerr-Schild coordinates.
  enum gkyl_spacetime_slicing spacetime_slicing = GKYL_1PLUSLOG_SLICING;
  enum gkyl_spacetime_evolution spacetime_evolution = GKYL_EINSTEIN_EVOLUTION;
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 0.5, 0.6, 0.0, 0.0, 0.0);
  struct gkyl_wv_eqn *vacuum_einstein =
    gkyl_wv_vacuum_einstein_new(0.0, spacetime_slicing, spacetime_evolution, false);

  double x[3] = {1.3, 0.9, 0.7};
  double fd = 1.0e-4;
  double h[3] = {0.08, 0.02, 0.005};

  double res_metric[3], res_curv[3], res_der[3], res_aux[3];
  for (int n = 0; n < 3; n++) {
    double rhs[64];
    vacuum_einstein_rhs(
      vacuum_einstein, spacetime_slicing, spacetime_evolution, GKYL_HELD_SHIFT, 0.0, 0.0, spacetime,
      fd, x, h[n], rhs
    );
    res_metric[n] = vacuum_einstein_block_max(rhs, 0, 9);
    res_curv[n] = vacuum_einstein_block_max(rhs, 10, 19);
    res_der[n] = vacuum_einstein_block_max(rhs, 19, 46);
    res_aux[n] = vacuum_einstein_block_max(rhs, 49, 52);
  }

  // h falls by 4 between levels: second order divides the residual by 16.
  for (int n = 0; n < 2; n++) {
    TEST_CHECK(
      (res_metric[n] / res_metric[n + 1] > 14.0) && (res_metric[n] / res_metric[n + 1] < 18.0)
    );
    TEST_MSG(
      "metric block %g at h = %g, %g at h = %g", res_metric[n], h[n], res_metric[n + 1], h[n + 1]
    );
    TEST_CHECK((res_curv[n] / res_curv[n + 1] > 14.0) && (res_curv[n] / res_curv[n + 1] < 18.0));
    TEST_MSG("K block %g at h = %g, %g at h = %g", res_curv[n], h[n], res_curv[n + 1], h[n + 1]);
    TEST_CHECK((res_der[n] / res_der[n + 1] > 14.0) && (res_der[n] / res_der[n + 1] < 18.0));
    TEST_MSG("D block %g at h = %g, %g at h = %g", res_der[n], h[n], res_der[n + 1], h[n + 1]);
    TEST_CHECK((res_aux[n] / res_aux[n + 1] > 14.0) && (res_aux[n] / res_aux[n + 1] < 18.0));
    TEST_MSG("V block %g at h = %g, %g at h = %g", res_aux[n], h[n], res_aux[n + 1], h[n + 1]);
  }
  TEST_CHECK(res_metric[2] < 1.0e-5);
  TEST_CHECK(res_curv[2] < 1.0e-5);
  TEST_CHECK(res_der[2] < 1.0e-5);
  TEST_CHECK(res_aux[2] < 1.0e-5);

  gkyl_wv_eqn_release(vacuum_einstein);
  gkyl_gr_spacetime_release(spacetime);
}

void
test_vacuum_einstein_face_speed()
{
  // gamma = diag(4, 1, 1), unit lapse, zero shift, harmonic slicing: the largest characteristic
  // speed is 0.5 along x and 1 along y and z.
  struct gkyl_wv_eqn *eqn =
    gkyl_wv_vacuum_einstein_new(0.0, GKYL_HARMONIC_SLICING, GKYL_EINSTEIN_EVOLUTION, false);

  double q[64] = {0.0};
  q[0] = 4.0;
  q[4] = 1.0;
  q[8] = 1.0;
  q[9] = 1.0;

  // Right-handed frames (normal, tangent 1, tangent 2) of the three directions.
  double frames[3][3][3] = {
    {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}},
    {{0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}, {1.0, 0.0, 0.0}},
    {{0.0, 0.0, 1.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}}
  };
  double face_speed[3] = {0.5, 1.0, 1.0};

  for (int d = 0; d < 3; d++) {
    double q_local[64], delta[64] = {0.0}, waves[2 * 64], speeds[2];
    gkyl_wv_eqn_rotate_to_local(eqn, frames[d][1], frames[d][2], frames[d][0], q, q_local);

    // Lax and HLL waves of a face carry the speeds along its normal.
    double lax_speed = gkyl_wv_eqn_waves(
      eqn, ctest_wv_geom, ctest_wv_dir, GKYL_WV_LOW_ORDER_FLUX, delta, q_local, q_local, 1.0, 1.0,
      waves, speeds
    );
    TEST_CHECK(gkyl_compare(lax_speed, face_speed[d], 1.0e-15));
    TEST_CHECK(gkyl_compare(speeds[1], face_speed[d], 1.0e-15));
    TEST_MSG("Lax speed %g along direction %d, expected %g", speeds[1], d, face_speed[d]);

    double hll_speed = gkyl_wv_eqn_waves(
      eqn, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, delta, q_local, q_local, 1.0, 1.0,
      waves, speeds
    );
    TEST_CHECK(gkyl_compare(hll_speed, face_speed[d], 1.0e-15));
  }

  // The cell speed is the largest over the directions.
  TEST_CHECK(gkyl_compare(gkyl_wv_eqn_max_speed(eqn, ctest_wv_geom, ctest_wv_dir, q), 1.0, 1.0e-15)
  );

  gkyl_wv_eqn_release(eqn);
}

void
test_vacuum_einstein_gamma_driver_reduction()
{
  // Kerr hole in Kerr-Schild coordinates (mass 0.5, spin 0.6) at r = 3.46 M under 1+log slicing
  // and the Gamma-driver (c = 0.375, so mu = 0.75 alpha, and eta = 1.3): on data that satisfy the
  // ordering constraints, the right-hand side of B_k^i is half the derivative along k of that of
  // beta^i, the derivative of mu included, to h^2 (both by central differences of spacing h). The
  // right-hand sides of the other components are those of the held shift.
  enum gkyl_spacetime_slicing spacetime_slicing = GKYL_1PLUSLOG_SLICING;
  enum gkyl_spacetime_evolution spacetime_evolution = GKYL_EINSTEIN_EVOLUTION;
  double c = 0.375, eta = 1.3;
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 0.5, 0.6, 0.0, 0.0, 0.0);
  struct gkyl_wv_eqn *held =
    gkyl_wv_vacuum_einstein_new(0.0, spacetime_slicing, spacetime_evolution, false);
  struct gkyl_wv_eqn *driver = gkyl_wv_vacuum_einstein_inew(&(struct gkyl_wv_vacuum_einstein_inp){
    .excision_threshold = 0.0,
    .spacetime_slicing = spacetime_slicing,
    .spacetime_evolution = spacetime_evolution,
    .shift_condition = GKYL_GAMMA_DRIVER_SHIFT,
    .shift_driver_c = c,
    .shift_driver_eta = eta,
    .rp_type = WV_VACUUM_EINSTEIN_RP_HLL,
    .use_gpu = false,
  });

  double x[3] = {1.3, 0.9, 0.7};
  double fd = 1.0e-4;
  double h[3] = {0.08, 0.02, 0.005};

  double res_shift_der[3], rhs_shift_der_max = 0.0;
  for (int n = 0; n < 3; n++) {
    double rhs[64], rhs_held[64];
    vacuum_einstein_rhs(
      driver, spacetime_slicing, spacetime_evolution, GKYL_GAMMA_DRIVER_SHIFT, c, eta, spacetime,
      fd, x, h[n], rhs
    );
    vacuum_einstein_rhs(
      held, spacetime_slicing, spacetime_evolution, GKYL_HELD_SHIFT, 0.0, 0.0, spacetime, fd, x,
      h[n], rhs_held
    );
    for (int i = 0; i < 52; i++) {
      TEST_CHECK(rhs[i] == rhs_held[i]);
      TEST_MSG("component %d: %.17g under the Gamma-driver, %.17g held", i, rhs[i], rhs_held[i]);
    }

    // The right-hand side of beta^i is its source and its advection along the shift.
    res_shift_der[n] = 0.0;
    for (int k = 0; k < 3; k++) {
      double xp[3] = {x[0], x[1], x[2]}, xm[3] = {x[0], x[1], x[2]};
      xp[k] += h[n];
      xm[k] -= h[n];

      double sp[64], sm[64];
      vacuum_einstein_rhs(
        driver, spacetime_slicing, spacetime_evolution, GKYL_GAMMA_DRIVER_SHIFT, c, eta, spacetime,
        fd, xp, h[n], sp
      );
      vacuum_einstein_rhs(
        driver, spacetime_slicing, spacetime_evolution, GKYL_GAMMA_DRIVER_SHIFT, c, eta, spacetime,
        fd, xm, h[n], sm
      );

      for (int i = 0; i < 3; i++) {
        double half_der = 0.5 * (sp[52 + i] - sm[52 + i]) / (2.0 * h[n]);
        res_shift_der[n] = fmax(res_shift_der[n], fabs(rhs[55 + (3 * k) + i] - half_der));
        rhs_shift_der_max = fmax(rhs_shift_der_max, fabs(rhs[55 + (3 * k) + i]));
      }
    }
  }

  // h falls by 4 between levels: second order divides the residual by 16.
  for (int n = 0; n < 2; n++) {
    double ratio = res_shift_der[n] / res_shift_der[n + 1];
    TEST_CHECK((ratio > 14.0) && (ratio < 18.0));
    TEST_MSG(
      "B block %g at h = %g, %g at h = %g", res_shift_der[n], h[n], res_shift_der[n + 1], h[n + 1]
    );
  }
  TEST_CHECK(res_shift_der[2] < 1.0e-5);
  TEST_MSG(
    "B block %g at h = %g; largest right-hand side of B %g", res_shift_der[2], h[2],
    rhs_shift_der_max
  );

  gkyl_wv_eqn_release(driver);
  gkyl_wv_eqn_release(held);
  gkyl_gr_spacetime_release(spacetime);
}

void
test_vacuum_einstein_gamma_driver_face_speed()
{
  // gamma = diag(4, 1, 1), lapse 0.2, zero shift, harmonic slicing, Gamma-driver with c = 4, so
  // mu = c alpha^2 = 0.16: the shift speeds sqrt(mu gamma^ii), 0.2 along x and 0.4 along y and z,
  // exceed the light and gauge speeds alpha sqrt(gamma^ii), 0.1 and 0.2.
  struct gkyl_wv_eqn *eqn = gkyl_wv_vacuum_einstein_inew(&(struct gkyl_wv_vacuum_einstein_inp){
    .excision_threshold = 0.0,
    .spacetime_slicing = GKYL_HARMONIC_SLICING,
    .spacetime_evolution = GKYL_EINSTEIN_EVOLUTION,
    .shift_condition = GKYL_GAMMA_DRIVER_SHIFT,
    .shift_driver_c = 4.0,
    .shift_driver_eta = 1.0,
    .rp_type = WV_VACUUM_EINSTEIN_RP_HLL,
    .use_gpu = false,
  });

  double q[64] = {0.0};
  q[0] = 4.0;
  q[4] = 1.0;
  q[8] = 1.0;
  q[9] = 0.2;

  // Right-handed frames (normal, tangent 1, tangent 2) of the three directions.
  double frames[3][3][3] = {
    {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}},
    {{0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}, {1.0, 0.0, 0.0}},
    {{0.0, 0.0, 1.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}}
  };
  double face_speed[3] = {0.2, 0.4, 0.4};

  for (int d = 0; d < 3; d++) {
    double q_local[64], delta[64] = {0.0}, waves[2 * 64], speeds[2];
    gkyl_wv_eqn_rotate_to_local(eqn, frames[d][1], frames[d][2], frames[d][0], q, q_local);

    double lax_speed = gkyl_wv_eqn_waves(
      eqn, ctest_wv_geom, ctest_wv_dir, GKYL_WV_LOW_ORDER_FLUX, delta, q_local, q_local, 1.0, 1.0,
      waves, speeds
    );
    TEST_CHECK(gkyl_compare(lax_speed, face_speed[d], 1.0e-15));
    TEST_CHECK(gkyl_compare(speeds[1], face_speed[d], 1.0e-15));
    TEST_MSG("Lax speed %g along direction %d, expected %g", speeds[1], d, face_speed[d]);

    double hll_speed = gkyl_wv_eqn_waves(
      eqn, ctest_wv_geom, ctest_wv_dir, GKYL_WV_HIGH_ORDER_FLUX, delta, q_local, q_local, 1.0, 1.0,
      waves, speeds
    );
    TEST_CHECK(gkyl_compare(hll_speed, face_speed[d], 1.0e-15));
    TEST_CHECK(gkyl_compare(speeds[0], -face_speed[d], 1.0e-15));
    TEST_MSG(
      "HLL speeds %g, %g along direction %d, expected -+%g", speeds[0], speeds[1], d, face_speed[d]
    );
  }

  // The cell speed is the largest over the directions.
  TEST_CHECK(gkyl_compare(gkyl_wv_eqn_max_speed(eqn, ctest_wv_geom, ctest_wv_dir, q), 0.4, 1.0e-15)
  );

  gkyl_wv_eqn_release(eqn);
}

void
test_vacuum_einstein_state_from_spacetime()
{
  // Kerr hole (mass 0.5, spin 0.6): the state the equation object builds equals the one assembled
  // in vacuum_einstein_state from the same differences of the spacetime object (steps 1e-8) outside
  // the outer horizon (r+ = 0.9), and is zero inside it.
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 0.5, 0.6, 0.0, 0.0, 0.0);

  double xp[3] = {1.3, 0.9, 0.7};
  double q[64], q_ref[64];
  gkyl_wv_vacuum_einstein_state_from_spacetime(spacetime, 0.0, xp, q);
  vacuum_einstein_state(spacetime, xp[0], xp[1], xp[2], 1.0e-8, q_ref);
  for (int i = 0; i < 64; i++) {
    TEST_CHECK(fabs(q[i] - q_ref[i]) <= 1.0e-12 * fmax(1.0, fabs(q_ref[i])));
    TEST_MSG("component %d: %.17g, expected %.17g", i, q[i], q_ref[i]);
  }

  double xp_in[3] = {0.3, 0.3, 0.3};
  gkyl_wv_vacuum_einstein_state_from_spacetime(spacetime, 0.0, xp_in, q);
  for (int i = 0; i < 64; i++) {
    TEST_CHECK(q[i] == 0.0);
  }

  gkyl_gr_spacetime_release(spacetime);
}

// Strong-stability preserving Runge-Kutta step of third order of the source from q0 to q, with the
// source of the equation object at every stage (for states whose stages stay above the threshold).
static void
vacuum_einstein_source_ssp_rk3(
  const struct gkyl_wv_eqn *eqn, double dt, const double q0[64], double q[64]
)
{
  double q1[64], q2[64], qn[64], src[64];
  eqn->source_func(eqn, q0, src);
  for (int i = 0; i < 64; i++) {
    q1[i] = q0[i] + (dt * src[i]);
  }
  eqn->source_func(eqn, q1, src);
  for (int i = 0; i < 64; i++) {
    qn[i] = q1[i] + (dt * src[i]);
    q2[i] = (0.75 * q0[i]) + (0.25 * qn[i]);
  }
  eqn->source_func(eqn, q2, src);
  for (int i = 0; i < 64; i++) {
    qn[i] = q2[i] + (dt * src[i]);
    q[i] = ((1.0 / 3.0) * q0[i]) + ((2.0 / 3.0) * qn[i]);
  }
}

// State of the Kerr-Schild black hole (mass 0.5, spin 0.6) at a point, with every component
// present.
static void
vacuum_einstein_kerr_state(double q[64])
{
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 0.5, 0.6, 0.0, 0.0, 0.0);
  double xp[3] = {1.3, 0.7, -0.9};
  gkyl_wv_vacuum_einstein_state_from_spacetime(spacetime, 0.0, xp, q);
  gkyl_gr_spacetime_release(spacetime);
}

void
test_vacuum_einstein_face_flux()
{
  // The flux of a state through a face is the flux of the frame times the area factor of the
  // face. The metric and the lapse have none, nor has the shift (advected under the Gamma-driver,
  // held otherwise).
  double q[64], q_local[64], flux[64], flux_frame[64];
  vacuum_einstein_kerr_state(q);
  double norm[3] = {2.0 / 3.0, 2.0 / 3.0, 1.0 / 3.0};
  double tau1[3] = {1.0 / sqrt(2.0), -1.0 / sqrt(2.0), 0.0};
  double tau2[3] = {1.0 / sqrt(18.0), 1.0 / sqrt(18.0), -4.0 / sqrt(18.0)};
  struct gkyl_wave_cell_geom geom = {.kappa = 1.3};
  geom.lenr[1] = 1.7;

  enum gkyl_spacetime_shift_condition shifts[2] = {GKYL_HELD_SHIFT, GKYL_GAMMA_DRIVER_SHIFT};
  for (int n = 0; n < 2; n++) {
    struct gkyl_wv_vacuum_einstein_inp inp = {
      .spacetime_slicing = GKYL_1PLUSLOG_SLICING,
      .spacetime_evolution = GKYL_EINSTEIN_EVOLUTION,
      .shift_condition = shifts[n],
      .shift_driver_c = 0.375,
      .shift_driver_eta = 0.5,
      .rp_type = WV_VACUUM_EINSTEIN_RP_ROE,
    };
    struct gkyl_wv_eqn *eqn = gkyl_wv_vacuum_einstein_inew(&inp);
    struct gkyl_vacuum_einstein_frame_par par = {
      .spacetime_slicing = inp.spacetime_slicing,
      .spacetime_evolution = inp.spacetime_evolution,
      .shift_condition = inp.shift_condition,
      .shift_driver_c = inp.shift_driver_c,
      .shift_driver_eta = inp.shift_driver_eta,
    };
    gkyl_wv_eqn_rotate_to_local(eqn, tau1, tau2, norm, q, q_local);
    TEST_CHECK(eqn->flux_func != 0);
    eqn->flux_func(eqn, &geom, 1, q_local, flux);
    gkyl_vacuum_einstein_frame_flux(&par, q_local, flux_frame);
    double flux_max = 0.0;
    for (int m = 0; m < 64; m++) {
      TEST_CHECK(gkyl_compare(flux[m], 1.7 * flux_frame[m], 1.0e-14));
      flux_max = fmax(flux_max, fabs(flux[m]));
    }
    TEST_CHECK(flux_max > 0.01);
    for (int m = 0; m < 10; m++) {
      TEST_CHECK(flux[m] == 0.0);
    }
    for (int m = 52; m < 55; m++) {
      TEST_CHECK(flux[m] == 0.0);
    }
    gkyl_wv_eqn_release(eqn);
  }
}

void
test_vacuum_einstein_flux_jac_vec()
{
  // The product of the Jacobian of the flux with a vector (flux_jac_vec_func) is the change of the
  // flux of the frame with K, D, A, V and, under the Gamma-driver, B: for a vector with components
  // in one of these, it equals the centred difference of the flux, at a Kerr-Schild state in the
  // frame of a face oblique to the axes. Geodesic slicing has no characteristic fields and no
  // product.
  double q[64], q_local[64];
  vacuum_einstein_kerr_state(q);
  double norm[3] = {2.0 / 3.0, 2.0 / 3.0, 1.0 / 3.0};
  double tau1[3] = {1.0 / sqrt(2.0), -1.0 / sqrt(2.0), 0.0};
  double tau2[3] = {1.0 / sqrt(18.0), 1.0 / sqrt(18.0), -4.0 / sqrt(18.0)};
  // First components of K, D, A, V, the shift and B, and the number of components.
  int group_start[7] = {10, 19, 46, 49, 52, 55, 64};
  enum gkyl_spacetime_shift_condition shifts[2] = {GKYL_HELD_SHIFT, GKYL_GAMMA_DRIVER_SHIFT};
  // Groups whose change the product holds: K, D, A, V, and B under the Gamma-driver.
  int num_groups[2] = {4, 6};
  for (int n = 0; n < 2; n++) {
    struct gkyl_wv_vacuum_einstein_inp inp = {
      .spacetime_slicing = GKYL_1PLUSLOG_SLICING,
      .spacetime_evolution = GKYL_EINSTEIN_EVOLUTION,
      .shift_condition = shifts[n],
      .shift_driver_c = 0.375,
      .shift_driver_eta = 0.25,
      .rp_type = WV_VACUUM_EINSTEIN_RP_ROE,
    };
    struct gkyl_wv_eqn *eqn = gkyl_wv_vacuum_einstein_inew(&inp);
    TEST_CHECK(eqn->flux_jac_vec_func != 0 && eqn->char_parts_func == 0);
    const struct gkyl_vacuum_einstein_frame_par *par =
      &container_of(eqn, struct wv_vacuum_einstein, eqn)->par;
    gkyl_wv_eqn_rotate_to_local(eqn, tau1, tau2, norm, q, q_local);
    for (int g = 0; g < num_groups[n]; g++) {
      if (g == 4) {
        continue; // the shift is advected: its change of the flux is not in the product
      }
      double vec[64] = {0.0}, jac[64], q_up[64], q_lo[64], flux_up[64], flux_lo[64];
      for (int m = group_start[g]; m < group_start[g + 1]; m++) {
        vec[m] = sin(1.0 + (0.7 * m));
      }
      eqn->flux_jac_vec_func(eqn, ctest_wv_geom, ctest_wv_dir, q_local, vec, jac);
      double eps = 1.0e-6;
      for (int m = 0; m < 64; m++) {
        q_up[m] = q_local[m] + (eps * vec[m]);
        q_lo[m] = q_local[m] - (eps * vec[m]);
      }
      gkyl_vacuum_einstein_frame_flux(par, q_up, flux_up);
      gkyl_vacuum_einstein_frame_flux(par, q_lo, flux_lo);
      double diff = 0.0, size = 0.0;
      for (int m = 10; m < 64; m++) {
        double flux_der = (flux_up[m] - flux_lo[m]) / (2.0 * eps);
        diff = fmax(diff, fabs(flux_der - jac[m]));
        size = fmax(size, fabs(flux_der));
      }
      TEST_CHECK(size > 0.01 && diff < 1.0e-9);
      TEST_MSG("shift condition %d, group %d: product off the flux by %g of %g", n, g, diff, size);
    }
    gkyl_wv_eqn_release(eqn);
  }

  struct gkyl_wv_eqn *eqn = gkyl_wv_vacuum_einstein_inew(&(struct gkyl_wv_vacuum_einstein_inp){
    .spacetime_slicing = GKYL_GEODESIC_SLICING,
    .rp_type = WV_VACUUM_EINSTEIN_RP_HLL,
  });
  TEST_CHECK(eqn->flux_jac_vec_func == 0 && eqn->char_parts_func == 0);
  gkyl_wv_eqn_release(eqn);
}

void
test_vacuum_einstein_wall()
{
  // The ghost state of a wall is the mirror image of the state across the face: with R = I - 2 n
  // n^T the reflection across a face of normal n, every tensor of the state takes one factor of R
  // per index, and the lapse is unchanged. Checked in the global frame, for a face oblique to the
  // axes.
  struct gkyl_wv_eqn *eqn =
    gkyl_wv_vacuum_einstein_new(0.0, GKYL_1PLUSLOG_SLICING, GKYL_EINSTEIN_EVOLUTION, false);
  double q[64], q_local[64], ghost_local[64], ghost[64], image[64];
  vacuum_einstein_kerr_state(q);
  double norm[3] = {2.0 / 3.0, 2.0 / 3.0, 1.0 / 3.0};
  double tau1[3] = {1.0 / sqrt(2.0), -1.0 / sqrt(2.0), 0.0};
  double tau2[3] = {1.0 / sqrt(18.0), 1.0 / sqrt(18.0), -4.0 / sqrt(18.0)};
  gkyl_wv_eqn_rotate_to_local(eqn, tau1, tau2, norm, q, q_local);
  eqn->wall_bc_func(eqn, ctest_wv_geom, ctest_wv_dir, 0.0, 64, q_local, ghost_local, 0);
  gkyl_wv_eqn_rotate_to_global(eqn, tau1, tau2, norm, ghost_local, ghost);

  double refl[3][3];
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      refl[i][j] = (i == j ? 1.0 : 0.0) - (2.0 * norm[i] * norm[j]);
    }
  }
  for (int m = 0; m < 64; m++) {
    image[m] = 0.0;
  }
  image[9] = q[9];
  // Tensors of two indices: the metric (0), the extrinsic curvature (10) and B_k^i (55).
  int rank2[3] = {0, 10, 55};
  for (int n = 0; n < 3; n++) {
    for (int i = 0; i < 3; i++) {
      for (int j = 0; j < 3; j++) {
        for (int a = 0; a < 3; a++) {
          for (int b = 0; b < 3; b++) {
            image[rank2[n] + (3 * i) + j] += refl[i][a] * refl[j][b] * q[rank2[n] + (3 * a) + b];
          }
        }
      }
    }
  }
  // Vectors: A_k (46), V_k (49) and the shift (52).
  int rank1[3] = {46, 49, 52};
  for (int n = 0; n < 3; n++) {
    for (int i = 0; i < 3; i++) {
      for (int a = 0; a < 3; a++) {
        image[rank1[n] + i] += refl[i][a] * q[rank1[n] + a];
      }
    }
  }
  // D_kij (19).
  for (int k = 0; k < 3; k++) {
    for (int i = 0; i < 3; i++) {
      for (int j = 0; j < 3; j++) {
        for (int c = 0; c < 3; c++) {
          for (int a = 0; a < 3; a++) {
            for (int b = 0; b < 3; b++) {
              image[19 + (9 * k) + (3 * i) + j] +=
                refl[k][c] * refl[i][a] * refl[j][b] * q[19 + (9 * c) + (3 * a) + b];
            }
          }
        }
      }
    }
  }
  double diff = 0.0, change = 0.0;
  for (int m = 0; m < 64; m++) {
    diff = fmax(diff, fabs(ghost[m] - image[m]));
    change = fmax(change, fabs(ghost[m] - q[m]));
  }
  TEST_CHECK(diff < 1.0e-14);
  TEST_MSG("ghost state off the mirror image by %g", diff);
  TEST_CHECK(change > 0.01);
  gkyl_wv_eqn_release(eqn);
}

void
test_vacuum_einstein_sweep_corr()
{
  // Correction of a cell after a sweep (sweep_corr_func) of the variables advected along the
  // shift. On a cell of unit faces along the axis d, extent h and time step dt: under the held
  // shift gamma_ij loses 2 dt^2 beta^d B_d^d D_dij and alpha loses dt^2 beta^d B_d^d alpha A_d,
  // and the shift does not change; under the Gamma-driver nothing changes. On a cell whose two
  // faces differ (areas 1.2 and 0.8, the second normal tilted), with sigma = beta . (lenr norm) at
  // each face from the shift of the cell, every advected variable b loses, under the Gamma-driver,
  // (dtdx / kappa)^2 (sigma_lo + sigma_up) (sigma_up - sigma_lo) / 4 times b_k e^k.
  double q[64];
  vacuum_einstein_kerr_state(q);
  enum gkyl_spacetime_shift_condition shifts[2] = {GKYL_HELD_SHIFT, GKYL_GAMMA_DRIVER_SHIFT};
  double h = 0.1, dt = 0.03;
  for (int n = 0; n < 2; n++) {
    struct gkyl_wv_eqn *eqn = gkyl_wv_vacuum_einstein_inew(&(struct gkyl_wv_vacuum_einstein_inp){
      .spacetime_slicing = GKYL_1PLUSLOG_SLICING,
      .spacetime_evolution = GKYL_EINSTEIN_EVOLUTION,
      .shift_condition = shifts[n],
      .shift_driver_c = 0.375,
      .rp_type = WV_VACUUM_EINSTEIN_RP_ROE,
    });
    TEST_CHECK(eqn->sweep_corr_func != 0);
    double held = shifts[n] == GKYL_HELD_SHIFT ? 1.0 : 0.0;
    for (int d = 0; d < 3; d++) {
      struct gkyl_wave_cell_geom geom = {.kappa = 1.0};
      geom.lenr[d] = 1.0;
      geom.norm[d][d] = 1.0;
      double extent[3] = {0.0, 0.0, 0.0};
      extent[d] = h;
      double qout[64];
      for (int m = 0; m < 64; m++) {
        qout[m] = q[m];
      }
      eqn->sweep_corr_func(eqn, &geom, &geom, d, extent, dt / h, q, qout);
      double shift_grad = q[52 + d] * q[55 + (4 * d)];
      for (int m = 0; m < 64; m++) {
        double loss = 0.0;
        if (m < 9) {
          loss = held * 2.0 * dt * dt * shift_grad * q[19 + (9 * d) + m];
        } else if (m == 9) {
          loss = held * dt * dt * shift_grad * q[9] * q[46 + d];
        }
        TEST_CHECK(fabs(q[m] - qout[m] - loss) < 1.0e-15);
        TEST_MSG("direction %d component %d: loss %g, expected %g", d, m, q[m] - qout[m], loss);
      }
    }

    // A cell whose two faces differ.
    struct gkyl_wave_cell_geom geom_lo = {.kappa = 0.9}, geom_up = {.kappa = 1.1};
    geom_lo.lenr[1] = 1.2;
    geom_lo.norm[1][1] = 1.0;
    geom_up.lenr[1] = 0.8;
    geom_up.norm[1][0] = 0.6;
    geom_up.norm[1][1] = 0.8;
    double extent[3] = {0.02, 0.09, -0.01}, qout[64];
    for (int m = 0; m < 64; m++) {
      qout[m] = q[m];
    }
    eqn->sweep_corr_func(eqn, &geom_lo, &geom_up, 1, extent, dt / h, q, qout);
    double shift_lo[3], shift_up[3];
    for (int i = 0; i < 3; i++) {
      double half = 0.0;
      for (int k = 0; k < 3; k++) {
        half += extent[k] * q[55 + (3 * k) + i];
      }
      shift_lo[i] = q[52 + i] - (held * half);
      shift_up[i] = q[52 + i] + (held * half);
    }
    double sigma_lo = 1.2 * shift_lo[1];
    double sigma_up = 0.8 * ((0.6 * shift_up[0]) + (0.8 * shift_up[1]));
    double fact =
      (dt / h / 0.9) * (dt / h / 0.9) * (sigma_lo + sigma_up) * (sigma_up - sigma_lo) / 4.0;
    TEST_CHECK(fabs(fact) > 1.0e-5);
    for (int m = 0; m < 64; m++) {
      double slope = 0.0;
      for (int k = 0; k < 3; k++) {
        if (m < 9) {
          slope += 2.0 * extent[k] * q[19 + (9 * k) + m];
        } else if (m == 9) {
          slope += extent[k] * q[9] * q[46 + k];
        } else if (m >= 52 && m < 55) {
          slope += (1.0 - held) * 2.0 * extent[k] * q[55 + (3 * k) + (m - 52)];
        }
      }
      TEST_CHECK(fabs(q[m] - qout[m] - (fact * slope)) < 1.0e-15);
      TEST_MSG("component %d: loss %g, expected %g", m, q[m] - qout[m], fact * slope);
    }
    gkyl_wv_eqn_release(eqn);
  }
}

void
test_vacuum_einstein_z4_damping()
{
  // The source of the Z4 evolution at a Kerr-Schild state (mass 0.5, spin 0.6) perturbed by 1%, so
  // that Z_i is not zero, with Theta = 0.03. The damping, the source less that without damping, is
  // -kappa_1 (1 + kappa_2) alpha Theta gamma_ij in K_ij, kappa_1 alpha Z_i in V_i and -kappa_1 (2 +
  // kappa_2) alpha Theta in Theta; with z4_kappa1_over_lapse the factor alpha is absent.
  double kappa1 = 0.7, kappa2 = -0.2, theta = 0.03;
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 0.5, 0.6, 0.0, 0.0, 0.0);
  double q[65], xp[3] = {1.3, 0.9, 0.7};
  gkyl_wv_vacuum_einstein_state_from_spacetime(spacetime, 0.0, xp, q);
  for (int i = 0; i < 64; i++) {
    q[i] *= 1.0 + (1.0e-2 * sin(i + 1.0));
  }
  q[64] = theta;

  double inv_metric[3][3], z4_vect[3];
  gkyl_vacuum_einstein_frame_inv_spatial_metric(q, inv_metric);
  for (int i = 0; i < 3; i++) {
    z4_vect[i] = -q[49 + i];
    for (int r = 0; r < 3; r++) {
      for (int s = 0; s < 3; s++) {
        z4_vect[i] +=
          inv_metric[r][s] * (q[19 + (9 * i) + (3 * r) + s] - q[19 + (9 * s) + (3 * r) + i]);
      }
    }
  }

  struct gkyl_wv_vacuum_einstein_inp inp = {
    .spacetime_slicing = GKYL_1PLUSLOG_SLICING,
    .spacetime_evolution = GKYL_Z4_EVOLUTION,
  };
  double sout0[65];
  struct gkyl_wv_eqn *eqn0 = gkyl_wv_vacuum_einstein_inew(&inp);
  eqn0->source_func(eqn0, q, sout0);
  gkyl_wv_eqn_release(eqn0);

  for (int n = 0; n < 2; n++) {
    inp.z4_kappa1 = kappa1;
    inp.z4_kappa2 = kappa2;
    inp.z4_kappa1_over_lapse = n == 1;
    double sout[65], rate = kappa1 * (n == 1 ? 1.0 : q[9]);
    struct gkyl_wv_eqn *eqn = gkyl_wv_vacuum_einstein_inew(&inp);
    eqn->source_func(eqn, q, sout);
    gkyl_wv_eqn_release(eqn);
    for (int i = 0; i < 65; i++) {
      double expected = 0.0;
      if (i >= 10 && i < 19) {
        expected = -rate * (1.0 + kappa2) * theta * q[i - 10];
      } else if (i >= 49 && i < 52) {
        expected = rate * z4_vect[i - 49];
      } else if (i == 64) {
        expected = -rate * (2.0 + kappa2) * theta;
      }
      TEST_CHECK(fabs(sout[i] - sout0[i] - expected) < 1.0e-14 * fmax(1.0, fabs(sout0[i])));
      TEST_MSG(
        "over the lapse %d, component %d: %.17g, expected %.17g", n, i, sout[i] - sout0[i], expected
      );
    }
  }
  gkyl_gr_spacetime_release(spacetime);
}

void
test_vacuum_einstein_source_step()
{
  // The checked source step of the equation object (1+log slicing, threshold 0.3) on four states:
  // a Kerr-Schild state (mass 0.5, spin 0.6) perturbed by 1%, whose stages stay above the
  // threshold (vacuum_einstein_source_ssp_rk3); the same state with lapse 0.25, excised and left as it
  // is; metric = identity, lapse 0.5, K_ij = 2 delta_ij, whose first stage takes the lapse to
  // 0.5 - 2 (0.5) (6) (0.1) < 0 (d_t alpha = -2 alpha tr K): rejected and left as it is; and metric
  // = identity, lapse 0.34, K_ij = 0.3 delta_ij, whose first stage takes the lapse below the
  // threshold (0.34 (1 - 0.18) = 0.279) without excising it, and whose completed lapse is below it:
  // the zero state, with no stage averaged with the zero state.
  double threshold = 0.3;
  struct gkyl_wv_eqn *eqn =
    gkyl_wv_vacuum_einstein_new(threshold, GKYL_1PLUSLOG_SLICING, GKYL_EINSTEIN_EVOLUTION, false);
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 0.5, 0.6, 0.0, 0.0, 0.0);

  double q0[4][64] = {{0.0}};
  double xp[3] = {1.3, 0.9, 0.7};
  gkyl_wv_vacuum_einstein_state_from_spacetime(spacetime, 0.0, xp, q0[0]);
  for (int i = 0; i < 64; i++) {
    q0[0][i] *= 1.0 + (1.0e-2 * sin(i + 1.0));
    q0[1][i] = q0[0][i];
  }
  q0[1][9] = 0.25;
  for (int i = 0; i < 3; i++) {
    q0[2][(3 * i) + i] = 1.0;
    q0[2][10 + (3 * i) + i] = 2.0;
    q0[3][(3 * i) + i] = 1.0;
    q0[3][10 + (3 * i) + i] = 0.3;
  }
  q0[2][9] = 0.5;
  q0[3][9] = 0.34;

  double dt = 0.1;
  bool success_expected[4] = {true, true, false, true};
  for (int n = 0; n < 4; n++) {
    double q[64];
    for (int i = 0; i < 64; i++) {
      q[i] = q0[n][i];
    }
    bool success = gkyl_wv_vacuum_einstein_source_step_checked(eqn, dt, q);
    TEST_CHECK(success == success_expected[n]);
    TEST_MSG("state %d: success %d, expected %d", n, success, success_expected[n]);
    if (n == 0) {
      double q_ref[64];
      vacuum_einstein_source_ssp_rk3(eqn, dt, q0[n], q_ref);
      for (int i = 0; i < 64; i++) {
        TEST_CHECK(fabs(q[i] - q_ref[i]) <= 1.0e-13 * fmax(1.0, fabs(q_ref[i])));
        TEST_MSG("state %d, component %d: %.17g, expected %.17g", n, i, q[i], q_ref[i]);
      }
    } else if (n == 3) {
      for (int i = 0; i < 64; i++) {
        TEST_CHECK(q[i] == 0.0);
      }
    } else {
      for (int i = 0; i < 64; i++) {
        TEST_CHECK(q[i] == q0[n][i]);
      }
    }
  }
  // The source step of the base object leaves a rejected state as it is.
  double q[64];
  for (int i = 0; i < 64; i++) {
    q[i] = q0[2][i];
  }
  gkyl_wv_eqn_source_step(eqn, dt, q);
  for (int i = 0; i < 64; i++) {
    TEST_CHECK(q[i] == q0[2][i]);
  }

  gkyl_wv_eqn_release(eqn);
  gkyl_gr_spacetime_release(spacetime);
}

void
test_vacuum_einstein_excised_states()
{
  // Two excised states: the zero state, which the initial data and the source step leave in the
  // cells they excise, under excision threshold 0 (so that only its zero lapse marks it), and a
  // state whose lapse (0.2) is below the threshold (0.3) and whose metric is singular. Each has zero
  // flux and zero source, zero waves and fluctuations across a face with itself or with a live
  // (Minkowski) state, the speed 0.1 of an excised cell, and a source step that leaves it as it is.
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_minkowski_new(false);
  double xp[3] = {0.3, 0.2, 0.1};
  double q_live[64];
  gkyl_wv_vacuum_einstein_state_from_spacetime(spacetime, 0.0, xp, q_live);

  double thresholds[2] = {0.0, 0.3};
  double q_exc[2][64] = {{0.0}};
  q_exc[1][9] = 0.2;
  q_exc[1][10] = 1.0;

  for (int n = 0; n < 2; n++) {
    struct gkyl_wv_eqn *eqn = gkyl_wv_vacuum_einstein_new(
      thresholds[n], GKYL_1PLUSLOG_SLICING, GKYL_EINSTEIN_EVOLUTION, false
    );
    TEST_CHECK(gkyl_vacuum_einstein_frame_is_excised(thresholds[n], q_exc[n]));
    TEST_CHECK(!gkyl_vacuum_einstein_frame_is_excised(thresholds[n], q_live));

    double flux[64], sout[64];
    gkyl_vacuum_einstein_frame_flux(
      &(struct gkyl_vacuum_einstein_frame_par){
        .excision_threshold = thresholds[n],
        .spacetime_slicing = GKYL_1PLUSLOG_SLICING,
        .spacetime_evolution = GKYL_EINSTEIN_EVOLUTION,
        .shift_condition = GKYL_HELD_SHIFT,
      },
      q_exc[n], flux
    );
    gkyl_wv_eqn_source(eqn, q_exc[n], sout);
    for (int i = 0; i < 64; i++) {
      TEST_CHECK(flux[i] == 0.0);
      TEST_CHECK(sout[i] == 0.0);
      TEST_MSG("state %d, component %d: flux %g, source %g", n, i, flux[i], sout[i]);
    }
    TEST_CHECK(gkyl_wv_eqn_max_speed(eqn, ctest_wv_geom, ctest_wv_dir, q_exc[n]) == 0.1);

    // Faces: excised | excised, excised | live, live | excised.
    const double *face_l[3] = {q_exc[n], q_exc[n], q_live};
    const double *face_r[3] = {q_exc[n], q_live, q_exc[n]};
    enum gkyl_wv_flux_type types[2] = {GKYL_WV_LOW_ORDER_FLUX, GKYL_WV_HIGH_ORDER_FLUX};
    for (int f = 0; f < 3; f++) {
      for (int t = 0; t < 2; t++) {
        double delta[64], waves[2 * 64], speeds[2], amdq[64], apdq[64];
        for (int i = 0; i < 64; i++) {
          delta[i] = face_r[f][i] - face_l[f][i];
        }
        double speed = gkyl_wv_eqn_waves(
          eqn, ctest_wv_geom, ctest_wv_dir, types[t], delta, face_l[f], face_r[f], 1.0, 1.0, waves,
          speeds
        );
        gkyl_wv_eqn_qfluct(
          eqn, ctest_wv_geom, ctest_wv_dir, types[t], face_l[f], face_r[f], 1.0, 1.0, waves, speeds,
          amdq, apdq
        );
        TEST_CHECK(isfinite(speed) && isfinite(speeds[0]) && isfinite(speeds[1]));
        TEST_MSG("state %d, face %d, flux type %d: speed %g", n, f, t, speed);
        for (int i = 0; i < 2 * 64; i++) {
          TEST_CHECK(waves[i] == 0.0);
        }
        for (int i = 0; i < 64; i++) {
          TEST_CHECK((amdq[i] == 0.0) && (apdq[i] == 0.0));
        }
      }
      double flux_jump[64];
      double speed =
        gkyl_wv_eqn_flux_jump(eqn, ctest_wv_geom, ctest_wv_dir, face_l[f], face_r[f], flux_jump);
      TEST_CHECK(isfinite(speed));
      for (int i = 0; i < 64; i++) {
        TEST_CHECK(flux_jump[i] == 0.0);
      }
    }

    double q[64];
    for (int i = 0; i < 64; i++) {
      q[i] = q_exc[n][i];
    }
    gkyl_wv_eqn_source_step(eqn, 0.1, q);
    for (int i = 0; i < 64; i++) {
      TEST_CHECK(q[i] == q_exc[n][i]);
      TEST_MSG(
        "state %d, component %d: %g after the source step, %g before", n, i, q[i], q_exc[n][i]
      );
    }

    gkyl_wv_eqn_release(eqn);
  }

  gkyl_gr_spacetime_release(spacetime);
}

TEST_LIST = {
  {"vacuum_einstein_basic_minkowski_ho", test_vacuum_einstein_basic_minkowski_ho},
  {"vacuum_einstein_basic_schwarzschild_ho", test_vacuum_einstein_basic_schwarzschild_ho},
  {"vacuum_einstein_waves_schwarzschild_ho", test_vacuum_einstein_waves_schwarzschild_ho},
  {"vacuum_einstein_waves_kerr_ho", test_vacuum_einstein_waves_kerr_ho},
  {"vacuum_einstein_stationary_kerr", test_vacuum_einstein_stationary_kerr},
  {"vacuum_einstein_face_speed", test_vacuum_einstein_face_speed},
  {"vacuum_einstein_gamma_driver_reduction", test_vacuum_einstein_gamma_driver_reduction},
  {"vacuum_einstein_gamma_driver_face_speed", test_vacuum_einstein_gamma_driver_face_speed},
  {"vacuum_einstein_state_from_spacetime", test_vacuum_einstein_state_from_spacetime},
  {"vacuum_einstein_face_flux", test_vacuum_einstein_face_flux},
  {"vacuum_einstein_flux_jac_vec", test_vacuum_einstein_flux_jac_vec},
  {"vacuum_einstein_wall", test_vacuum_einstein_wall},
  {"vacuum_einstein_sweep_corr", test_vacuum_einstein_sweep_corr},
  {"vacuum_einstein_z4_damping", test_vacuum_einstein_z4_damping},
  {"vacuum_einstein_source_step", test_vacuum_einstein_source_step},
  {"vacuum_einstein_excised_states", test_vacuum_einstein_excised_states},
  {NULL, NULL}
};
