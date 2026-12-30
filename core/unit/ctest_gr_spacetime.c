#include <acutest.h>

#include <gkyl_util.h>
#include <gkyl_gr_minkowski.h>
#include <gkyl_gr_blackhole.h>
#include <gkyl_gr_neutronstar.h>
#include <gkyl_gr_blackhole_isotropic.h>
#include <gkyl_gr_blackhole_trumpet.h>
#include <gkyl_gr_boyer_lindquist.h>
#include <gkyl_gr_brill_lindquist.h>

void
test_gr_spacetime_minkowski_ho()
{
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_minkowski_new(false);

  for (int x_ind = -10; x_ind < 11; x_ind++) {
    for (int y_ind = -10; y_ind < 11; y_ind++) {
      double x = 0.1 * x_ind;
      double y = 0.1 * y_ind;

      double **spatial_metric = gkyl_malloc(sizeof(double *[3]));
      double **inv_spatial_metric = gkyl_malloc(sizeof(double *[3]));

      for (int i = 0; i < 3; i++) {
        spatial_metric[i] = gkyl_malloc(sizeof(double[3]));
        inv_spatial_metric[i] = gkyl_malloc(sizeof(double[3]));
      }

      double **spacetime_metric = gkyl_malloc(sizeof(double *[4]));
      double **inv_spacetime_metric = gkyl_malloc(sizeof(double *[4]));

      for (int i = 0; i < 4; i++) {
        spacetime_metric[i] = gkyl_malloc(sizeof(double[4]));
        inv_spacetime_metric[i] = gkyl_malloc(sizeof(double[4]));
      }

      spacetime->spatial_metric_tensor_func(spacetime, 0.0, x, y, 0.0, &spatial_metric);
      spacetime->spacetime_metric_tensor_func(spacetime, 0.0, x, y, 0.0, &spacetime_metric);

      spacetime->spatial_inv_metric_tensor_func(spacetime, 0.0, x, y, 0.0, &inv_spatial_metric);
      spacetime->spacetime_inv_metric_tensor_func(spacetime, 0.0, x, y, 0.0, &inv_spacetime_metric);

      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          if (i == j) {
            TEST_CHECK(gkyl_compare(spatial_metric[i][j], 1.0, 1e-10));
            TEST_CHECK(gkyl_compare(inv_spatial_metric[i][j], 1.0, 1e-10));
          } else {
            TEST_CHECK(gkyl_compare(spatial_metric[i][j], 0.0, 1e-10));
            TEST_CHECK(gkyl_compare(inv_spatial_metric[i][j], 0.0, 1e-10));
          }
        }
      }

      for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
          if (i == j) {
            if (i == 0) {
              TEST_CHECK(gkyl_compare(spacetime_metric[i][j], -1.0, 1e-10));
              TEST_CHECK(gkyl_compare(inv_spacetime_metric[i][j], -1.0, 1e-10));
            } else {
              TEST_CHECK(gkyl_compare(spacetime_metric[i][j], 1.0, 1e-10));
              TEST_CHECK(gkyl_compare(inv_spacetime_metric[i][j], 1.0, 1e-10));
            }
          } else {
            TEST_CHECK(gkyl_compare(spacetime_metric[i][j], 0.0, 1e-10));
            TEST_CHECK(gkyl_compare(inv_spacetime_metric[i][j], 0.0, 1e-10));
          }
        }
      }

      double spatial_metric_det;
      double spacetime_metric_det;

      spacetime->spatial_metric_det_func(spacetime, 0.0, x, y, 0.0, &spatial_metric_det);
      spacetime->spacetime_metric_det_func(spacetime, 0.0, x, y, 0.0, &spacetime_metric_det);

      TEST_CHECK(gkyl_compare(spatial_metric_det, 1.0, 1e-10));
      TEST_CHECK(gkyl_compare(spacetime_metric_det, -1.0, 1e-10));

      double ***spatial_metric_der = gkyl_malloc(sizeof(double **[3]));
      double ***spatial_christoffel = gkyl_malloc(sizeof(double **[3]));

      for (int i = 0; i < 3; i++) {
        spatial_metric_der[i] = gkyl_malloc(sizeof(double *[3]));
        spatial_christoffel[i] = gkyl_malloc(sizeof(double *[3]));

        for (int j = 0; j < 3; j++) {
          spatial_metric_der[i][j] = gkyl_malloc(sizeof(double[3]));
          spatial_christoffel[i][j] = gkyl_malloc(sizeof(double[3]));
        }
      }

      double ***spacetime_metric_der = gkyl_malloc(sizeof(double **[4]));
      double ***spacetime_christoffel = gkyl_malloc(sizeof(double **[4]));

      for (int i = 0; i < 4; i++) {
        spacetime_metric_der[i] = gkyl_malloc(sizeof(double *[4]));
        spacetime_christoffel[i] = gkyl_malloc(sizeof(double *[4]));

        for (int j = 0; j < 4; j++) {
          spacetime_metric_der[i][j] = gkyl_malloc(sizeof(double[4]));
          spacetime_christoffel[i][j] = gkyl_malloc(sizeof(double[4]));
        }
      }

      spacetime->spatial_metric_tensor_der_func(
        spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
        &spatial_metric_der
      );
      spacetime->spatial_christoffel_func(
        spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
        &spatial_christoffel
      );

      spacetime->spacetime_metric_tensor_der_func(
        spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
        pow(10.0, -6.0), &spacetime_metric_der
      );
      spacetime->spacetime_christoffel_func(
        spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
        pow(10.0, -6.0), &spacetime_christoffel
      );

      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          for (int k = 0; k < 3; k++) {
            TEST_CHECK(gkyl_compare(spatial_metric_der[i][j][k], 0.0, 1e-10));
            TEST_CHECK(gkyl_compare(spatial_christoffel[i][j][k], 0.0, 1e-10));
          }
        }
      }

      for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
          for (int k = 0; k < 4; k++) {
            TEST_CHECK(gkyl_compare(spacetime_metric_der[i][j][k], 0.0, 1e-10));
            TEST_CHECK(gkyl_compare(spacetime_christoffel[i][j][k], 0.0, 1e-10));
          }
        }
      }

      double lapse_function;
      double *shift_vector = gkyl_malloc(sizeof(double[3]));

      spacetime->lapse_function_func(spacetime, 0.0, x, y, 0.0, &lapse_function);
      spacetime->shift_vector_func(spacetime, 0.0, x, y, 0.0, &shift_vector);

      TEST_CHECK(gkyl_compare(lapse_function, 1.0, 1e-10));
      for (int i = 0; i < 3; i++) {
        TEST_CHECK(gkyl_compare(shift_vector[i], 0.0, 1e-10));
      }

      double *lapse_function_der = gkyl_malloc(sizeof(double[3]));
      double **shift_vector_der = gkyl_malloc(sizeof(double *[3]));
      double **extrinsic_curvature = gkyl_malloc(sizeof(double *[3]));

      for (int i = 0; i < 3; i++) {
        shift_vector_der[i] = gkyl_malloc(sizeof(double[3]));
        extrinsic_curvature[i] = gkyl_malloc(sizeof(double[3]));
      }

      spacetime->lapse_function_der_func(
        spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
        &lapse_function_der
      );
      spacetime->shift_vector_der_func(
        spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
        &shift_vector_der
      );
      spacetime->extrinsic_curvature_tensor_func(
        spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
        &extrinsic_curvature
      );

      for (int i = 0; i < 3; i++) {
        TEST_CHECK(gkyl_compare(lapse_function_der[i], 0.0, 1e-10));
      }

      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          TEST_CHECK(gkyl_compare(shift_vector_der[i][j], 0.0, 1e-10));
          TEST_CHECK(gkyl_compare(extrinsic_curvature[i][j], 0.0, 1e-10));
        }
      }

      double ****spatial_riemann_tensor = gkyl_malloc(sizeof(double ***[3]));
      double ****spatial_weyl_tensor = gkyl_malloc(sizeof(double ***[3]));
      double **spatial_ricci_tensor = gkyl_malloc(sizeof(double *[3]));
      double spatial_ricci_scalar;

      for (int i = 0; i < 3; i++) {
        spatial_riemann_tensor[i] = gkyl_malloc(sizeof(double **[3]));
        spatial_weyl_tensor[i] = gkyl_malloc(sizeof(double **[3]));
        spatial_ricci_tensor[i] = gkyl_malloc(sizeof(double[3]));

        for (int j = 0; j < 3; j++) {
          spatial_riemann_tensor[i][j] = gkyl_malloc(sizeof(double *[3]));
          spatial_weyl_tensor[i][j] = gkyl_malloc(sizeof(double *[3]));

          for (int k = 0; k < 3; k++) {
            spatial_riemann_tensor[i][j][k] = gkyl_malloc(sizeof(double[3]));
            spatial_weyl_tensor[i][j][k] = gkyl_malloc(sizeof(double[3]));
          }
        }
      }

      spacetime->spatial_riemann_tensor_func(
        spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
        &spatial_riemann_tensor
      );
      spacetime->spatial_weyl_tensor_func(
        spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
        &spatial_weyl_tensor
      );
      spacetime->spatial_ricci_tensor_func(
        spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
        &spatial_ricci_tensor
      );
      spacetime->spatial_ricci_scalar_func(
        spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
        &spatial_ricci_scalar
      );

      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          TEST_CHECK(gkyl_compare(spatial_ricci_tensor[i][j], 0.0, 1e-10));

          for (int k = 0; k < 3; k++) {
            for (int l = 0; l < 3; l++) {
              TEST_CHECK(gkyl_compare(spatial_riemann_tensor[i][j][k][l], 0.0, 1e-10));
              TEST_CHECK(gkyl_compare(spatial_weyl_tensor[i][j][k][l], 0.0, 1e-10));
            }
          }
        }
      }

      TEST_CHECK(gkyl_compare(spatial_ricci_scalar, 0.0, 1e-10));

      double ****spacetime_riemann_tensor = gkyl_malloc(sizeof(double ***[4]));
      double ****spacetime_weyl_tensor = gkyl_malloc(sizeof(double ***[4]));
      double **spacetime_ricci_tensor = gkyl_malloc(sizeof(double *[4]));
      double spacetime_ricci_scalar;

      for (int i = 0; i < 4; i++) {
        spacetime_riemann_tensor[i] = gkyl_malloc(sizeof(double **[4]));
        spacetime_weyl_tensor[i] = gkyl_malloc(sizeof(double **[4]));
        spacetime_ricci_tensor[i] = gkyl_malloc(sizeof(double[4]));

        for (int j = 0; j < 4; j++) {
          spacetime_riemann_tensor[i][j] = gkyl_malloc(sizeof(double *[4]));
          spacetime_weyl_tensor[i][j] = gkyl_malloc(sizeof(double *[4]));

          for (int k = 0; k < 4; k++) {
            spacetime_riemann_tensor[i][j][k] = gkyl_malloc(sizeof(double[4]));
            spacetime_weyl_tensor[i][j][k] = gkyl_malloc(sizeof(double[4]));
          }
        }
      }

      spacetime->spacetime_riemann_tensor_func(
        spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
        pow(10.0, -6.0), &spacetime_riemann_tensor
      );
      spacetime->spacetime_weyl_tensor_func(
        spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
        pow(10.0, -6.0), &spacetime_weyl_tensor
      );
      spacetime->spacetime_ricci_tensor_func(
        spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
        pow(10.0, -6.0), &spacetime_ricci_tensor
      );
      spacetime->spacetime_ricci_scalar_func(
        spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
        pow(10.0, -6.0), &spacetime_ricci_scalar
      );

      for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
          TEST_CHECK(gkyl_compare(spacetime_ricci_tensor[i][j], 0.0, 1e-10));

          for (int k = 0; k < 4; k++) {
            for (int l = 0; l < 4; l++) {
              TEST_CHECK(gkyl_compare(spacetime_riemann_tensor[i][j][k][l], 0.0, 1e-10));
              TEST_CHECK(gkyl_compare(spacetime_weyl_tensor[i][j][k][l], 0.0, 1e-10));
            }
          }
        }
      }

      TEST_CHECK(gkyl_compare(spacetime_ricci_scalar, 0.0, 1e-10));

      bool in_excision_region;
      spacetime->excision_region_func(spacetime, 0.0, x, y, 0.0, &in_excision_region);

      TEST_CHECK((in_excision_region == false));

      for (int i = 0; i < 3; i++) {
        gkyl_free(spatial_metric[i]);
        gkyl_free(inv_spatial_metric[i]);
        gkyl_free(extrinsic_curvature[i]);
        gkyl_free(shift_vector_der[i]);
        gkyl_free(spatial_ricci_tensor[i]);

        for (int j = 0; j < 3; j++) {
          gkyl_free(spatial_metric_der[i][j]);
          gkyl_free(spatial_christoffel[i][j]);

          for (int k = 0; k < 3; k++) {
            gkyl_free(spatial_riemann_tensor[i][j][k]);
            gkyl_free(spatial_weyl_tensor[i][j][k]);
          }
          gkyl_free(spatial_riemann_tensor[i][j]);
          gkyl_free(spatial_weyl_tensor[i][j]);
        }
        gkyl_free(spatial_metric_der[i]);
        gkyl_free(spatial_christoffel[i]);
        gkyl_free(spatial_riemann_tensor[i]);
        gkyl_free(spatial_weyl_tensor[i]);
      }
      gkyl_free(spatial_metric);
      gkyl_free(inv_spatial_metric);
      gkyl_free(spatial_metric_der);
      gkyl_free(spatial_christoffel);
      gkyl_free(extrinsic_curvature);
      gkyl_free(shift_vector);
      gkyl_free(shift_vector_der);
      gkyl_free(lapse_function_der);
      gkyl_free(spatial_riemann_tensor);
      gkyl_free(spatial_weyl_tensor);
      gkyl_free(spatial_ricci_tensor);

      for (int i = 0; i < 4; i++) {
        gkyl_free(spacetime_metric[i]);
        gkyl_free(inv_spacetime_metric[i]);
        gkyl_free(spacetime_ricci_tensor[i]);

        for (int j = 0; j < 4; j++) {
          gkyl_free(spacetime_metric_der[i][j]);
          gkyl_free(spacetime_christoffel[i][j]);

          for (int k = 0; k < 4; k++) {
            gkyl_free(spacetime_riemann_tensor[i][j][k]);
            gkyl_free(spacetime_weyl_tensor[i][j][k]);
          }
          gkyl_free(spacetime_riemann_tensor[i][j]);
          gkyl_free(spacetime_weyl_tensor[i][j]);
        }
        gkyl_free(spacetime_metric_der[i]);
        gkyl_free(spacetime_christoffel[i]);
        gkyl_free(spacetime_riemann_tensor[i]);
        gkyl_free(spacetime_weyl_tensor[i]);
      }
      gkyl_free(spacetime_metric);
      gkyl_free(inv_spacetime_metric);
      gkyl_free(spacetime_metric_der);
      gkyl_free(spacetime_christoffel);
      gkyl_free(spacetime_riemann_tensor);
      gkyl_free(spacetime_weyl_tensor);
      gkyl_free(spacetime_ricci_tensor);
    }
  }

  gkyl_gr_spacetime_release(spacetime);
}

void
test_gr_spacetime_schwarzschild_ho()
{
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 0.1, 0.0, 0.0, 0.0, 0.0);

  for (int x_ind = -10; x_ind < 11; x_ind++) {
    for (int y_ind = -10; y_ind < 11; y_ind++) {
      double x = 0.1 * x_ind;
      double y = 0.1 * y_ind;

      if (sqrt((x * x) + (y * y)) > 0.2) {
        double **spatial_metric = gkyl_malloc(sizeof(double *[3]));
        double **inv_spatial_metric = gkyl_malloc(sizeof(double *[3]));
        double **spatial_metric_prod = gkyl_malloc(sizeof(double *[3]));

        for (int i = 0; i < 3; i++) {
          spatial_metric[i] = gkyl_malloc(sizeof(double[3]));
          inv_spatial_metric[i] = gkyl_malloc(sizeof(double[3]));
          spatial_metric_prod[i] = gkyl_malloc(sizeof(double[3]));

          for (int j = 0; j < 3; j++) {
            spatial_metric_prod[i][j] = 0.0;
          }
        }

        double **spacetime_metric = gkyl_malloc(sizeof(double *[4]));
        double **inv_spacetime_metric = gkyl_malloc(sizeof(double *[4]));
        double **spacetime_metric_prod = gkyl_malloc(sizeof(double *[4]));

        for (int i = 0; i < 4; i++) {
          spacetime_metric[i] = gkyl_malloc(sizeof(double[4]));
          inv_spacetime_metric[i] = gkyl_malloc(sizeof(double[4]));
          spacetime_metric_prod[i] = gkyl_malloc(sizeof(double[4]));

          for (int j = 0; j < 4; j++) {
            spacetime_metric_prod[i][j] = 0.0;
          }
        }

        spacetime->spatial_metric_tensor_func(spacetime, 0.0, x, y, 0.0, &spatial_metric);
        spacetime->spacetime_metric_tensor_func(spacetime, 0.0, x, y, 0.0, &spacetime_metric);

        spacetime->spatial_inv_metric_tensor_func(spacetime, 0.0, x, y, 0.0, &inv_spatial_metric);
        spacetime->spacetime_inv_metric_tensor_func(
          spacetime, 0.0, x, y, 0.0, &inv_spacetime_metric
        );

        for (int i = 0; i < 3; i++) {
          for (int j = 0; j < 3; j++) {
            for (int k = 0; k < 3; k++) {
              spatial_metric_prod[i][j] += spatial_metric[i][k] * inv_spatial_metric[k][j];
            }

            if (i == j) {
              TEST_CHECK(gkyl_compare(spatial_metric_prod[i][j], 1.0, 1e-10));
            } else {
              TEST_CHECK(gkyl_compare(spatial_metric_prod[i][j], 0.0, 1e-10));
            }
          }
        }

        for (int i = 0; i < 4; i++) {
          for (int j = 0; j < 4; j++) {
            for (int k = 0; k < 4; k++) {
              spacetime_metric_prod[i][j] += spacetime_metric[i][k] * inv_spacetime_metric[k][j];
            }

            if (i == j) {
              TEST_CHECK(gkyl_compare(spacetime_metric_prod[i][j], 1.0, 1e-10));
            } else {
              TEST_CHECK(gkyl_compare(spacetime_metric_prod[i][j], 0.0, 1e-10));
            }
          }
        }

        double spatial_metric_det;
        double spacetime_metric_det;
        double lapse_function;

        spacetime->spatial_metric_det_func(spacetime, 0.0, x, y, 0.0, &spatial_metric_det);
        spacetime->spacetime_metric_det_func(spacetime, 0.0, x, y, 0.0, &spacetime_metric_det);
        spacetime->lapse_function_func(spacetime, 0.0, x, y, 0.0, &lapse_function);

        TEST_CHECK(gkyl_compare(
          sqrt(-spacetime_metric_det), lapse_function * sqrt(spatial_metric_det), 1e-10
        ));

        double ***spatial_metric_der = gkyl_malloc(sizeof(double **[3]));
        double ***spatial_christoffel = gkyl_malloc(sizeof(double **[3]));
        double ***spatial_metric_cov_der = gkyl_malloc(sizeof(double **[3]));

        for (int i = 0; i < 3; i++) {
          spatial_metric_der[i] = gkyl_malloc(sizeof(double *[3]));
          spatial_christoffel[i] = gkyl_malloc(sizeof(double *[3]));
          spatial_metric_cov_der[i] = gkyl_malloc(sizeof(double *[3]));

          for (int j = 0; j < 3; j++) {
            spatial_metric_der[i][j] = gkyl_malloc(sizeof(double[3]));
            spatial_christoffel[i][j] = gkyl_malloc(sizeof(double[3]));
            spatial_metric_cov_der[i][j] = gkyl_malloc(sizeof(double[3]));
          }
        }

        spacetime->spatial_metric_tensor_der_func(
          spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
          &spatial_metric_der
        );
        spacetime->spatial_christoffel_func(
          spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
          &spatial_christoffel
        );

        for (int i = 0; i < 3; i++) {
          for (int j = 0; j < 3; j++) {
            for (int k = 0; k < 3; k++) {
              spatial_metric_cov_der[i][j][k] = spatial_metric_der[i][j][k];

              for (int l = 0; l < 3; l++) {
                spatial_metric_cov_der[i][j][k] -=
                  spatial_christoffel[l][i][j] * spatial_metric[l][k];
                spatial_metric_cov_der[i][j][k] -=
                  spatial_christoffel[l][i][k] * spatial_metric[j][l];
              }

              TEST_CHECK(gkyl_compare(spatial_metric_cov_der[i][j][k], 0.0, 2e-10));
            }
          }
        }

        double ***spacetime_metric_der = gkyl_malloc(sizeof(double **[4]));
        double ***spacetime_christoffel = gkyl_malloc(sizeof(double **[4]));
        double ***spacetime_metric_cov_der = gkyl_malloc(sizeof(double **[4]));

        for (int i = 0; i < 4; i++) {
          spacetime_metric_der[i] = gkyl_malloc(sizeof(double *[4]));
          spacetime_christoffel[i] = gkyl_malloc(sizeof(double *[4]));
          spacetime_metric_cov_der[i] = gkyl_malloc(sizeof(double *[4]));

          for (int j = 0; j < 4; j++) {
            spacetime_metric_der[i][j] = gkyl_malloc(sizeof(double[4]));
            spacetime_christoffel[i][j] = gkyl_malloc(sizeof(double[4]));
            spacetime_metric_cov_der[i][j] = gkyl_malloc(sizeof(double[4]));
          }
        }

        spacetime->spacetime_metric_tensor_der_func(
          spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
          pow(10.0, -6.0), &spacetime_metric_der
        );
        spacetime->spacetime_christoffel_func(
          spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
          pow(10.0, -6.0), &spacetime_christoffel
        );

        for (int i = 0; i < 4; i++) {
          for (int j = 0; j < 4; j++) {
            for (int k = 0; k < 4; k++) {
              spacetime_metric_cov_der[i][j][k] = spacetime_metric_der[i][j][k];

              for (int l = 0; l < 4; l++) {
                spacetime_metric_cov_der[i][j][k] -=
                  spacetime_christoffel[l][i][j] * spacetime_metric[l][k];
                spacetime_metric_cov_der[i][j][k] -=
                  spacetime_christoffel[l][i][k] * spacetime_metric[j][l];
              }

              TEST_CHECK(gkyl_compare(spacetime_metric_cov_der[i][j][k], 0.0, 2e-10));
            }
          }
        }

        double **shift_vector_der = gkyl_malloc(sizeof(double *[3]));
        double **extrinsic_curvature = gkyl_malloc(sizeof(double *[3]));
        double **shift_vector_cov_der = gkyl_malloc(sizeof(double *[3]));
        double **shift_covector_cov_der = gkyl_malloc(sizeof(double *[3]));

        for (int i = 0; i < 3; i++) {
          shift_vector_der[i] = gkyl_malloc(sizeof(double[3]));
          extrinsic_curvature[i] = gkyl_malloc(sizeof(double[3]));
          shift_vector_cov_der[i] = gkyl_malloc(sizeof(double[3]));
          shift_covector_cov_der[i] = gkyl_malloc(sizeof(double[3]));

          for (int j = 0; j < 3; j++) {
            shift_covector_cov_der[i][j] = 0.0;
          }
        }

        spacetime->shift_vector_der_func(
          spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
          &shift_vector_der
        );
        spacetime->extrinsic_curvature_tensor_func(
          spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
          &extrinsic_curvature
        );

        double *shift_vector = gkyl_malloc(sizeof(double[3]));
        spacetime->shift_vector_func(spacetime, 0.0, x, y, 0.0, &shift_vector);

        for (int i = 0; i < 3; i++) {
          for (int j = 0; j < 3; j++) {
            shift_vector_cov_der[i][j] = shift_vector_der[i][j];

            for (int k = 0; k < 3; k++) {
              shift_vector_cov_der[i][j] += spatial_christoffel[j][i][k] * shift_vector[k];
            }
          }
        }

        for (int i = 0; i < 3; i++) {
          for (int j = 0; j < 3; j++) {
            for (int k = 0; k < 3; k++) {
              shift_covector_cov_der[i][j] += spatial_metric[j][k] * shift_vector_cov_der[i][k];
            }
          }
        }

        for (int i = 0; i < 3; i++) {
          for (int j = 0; j < 3; j++) {
            TEST_CHECK(gkyl_compare(
              2.0 * lapse_function * extrinsic_curvature[i][j],
              -(shift_covector_cov_der[j][i] + shift_covector_cov_der[i][j]), 1e-6
            ));
          }
        }

        double **spacetime_ricci_tensor = gkyl_malloc(sizeof(double *[4]));
        double spacetime_ricci_scalar;
        for (int i = 0; i < 4; i++) {
          spacetime_ricci_tensor[i] = gkyl_malloc(sizeof(double[4]));
        }

        spacetime->spacetime_ricci_tensor_func(
          spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
          pow(10.0, -6.0), &spacetime_ricci_tensor
        );
        spacetime->spacetime_ricci_scalar_func(
          spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
          pow(10.0, -6.0), &spacetime_ricci_scalar
        );

        for (int i = 0; i < 4; i++) {
          for (int j = 0; j < 4; j++) {
            TEST_CHECK(gkyl_compare(spacetime_ricci_tensor[i][j], 0.0, 1e-3));
          }
        }

        TEST_CHECK(gkyl_compare(spacetime_ricci_scalar, 0.0, 1e-2));

        double ****spacetime_riemann_tensor = gkyl_malloc(sizeof(double ***[4]));
        double ****covariant_spacetime_riemann_tensor = gkyl_malloc(sizeof(double ***[4]));
        double ****spacetime_weyl_tensor = gkyl_malloc(sizeof(double ***[4]));

        for (int i = 0; i < 4; i++) {
          spacetime_riemann_tensor[i] = gkyl_malloc(sizeof(double **[4]));
          covariant_spacetime_riemann_tensor[i] = gkyl_malloc(sizeof(double **[4]));
          spacetime_weyl_tensor[i] = gkyl_malloc(sizeof(double **[4]));

          for (int j = 0; j < 4; j++) {
            spacetime_riemann_tensor[i][j] = gkyl_malloc(sizeof(double *[4]));
            covariant_spacetime_riemann_tensor[i][j] = gkyl_malloc(sizeof(double *[4]));
            spacetime_weyl_tensor[i][j] = gkyl_malloc(sizeof(double *[4]));

            for (int k = 0; k < 4; k++) {
              spacetime_riemann_tensor[i][j][k] = gkyl_malloc(sizeof(double[4]));
              covariant_spacetime_riemann_tensor[i][j][k] = gkyl_malloc(sizeof(double[4]));
              spacetime_weyl_tensor[i][j][k] = gkyl_malloc(sizeof(double[4]));

              for (int l = 0; l < 4; l++) {
                covariant_spacetime_riemann_tensor[i][j][k][l] = 0.0;
              }
            }
          }
        }

        spacetime->spacetime_riemann_tensor_func(
          spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
          pow(10.0, -6.0), &spacetime_riemann_tensor
        );
        spacetime->spacetime_weyl_tensor_func(
          spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
          pow(10.0, -6.0), &spacetime_weyl_tensor
        );

        for (int i = 0; i < 4; i++) {
          for (int j = 0; j < 4; j++) {
            for (int k = 0; k < 4; k++) {
              for (int l = 0; l < 4; l++) {
                for (int m = 0; m < 4; m++) {
                  covariant_spacetime_riemann_tensor[i][j][k][l] +=
                    spacetime_metric[i][m] * spacetime_riemann_tensor[m][j][k][l];
                }
              }
            }
          }
        }

        for (int i = 0; i < 4; i++) {
          for (int j = 0; j < 4; j++) {
            for (int k = 0; k < 4; k++) {
              for (int l = 0; l < 4; l++) {
                TEST_CHECK(gkyl_compare(
                  covariant_spacetime_riemann_tensor[i][j][k][l], spacetime_weyl_tensor[i][j][k][l],
                  1e-2
                ));
              }
            }
          }
        }

        bool in_excision_region;
        spacetime->excision_region_func(spacetime, 0.0, x, y, 0.0, &in_excision_region);

        TEST_CHECK((in_excision_region == false));

        for (int i = 0; i < 3; i++) {
          gkyl_free(spatial_metric[i]);
          gkyl_free(inv_spatial_metric[i]);
          gkyl_free(spatial_metric_prod[i]);
          gkyl_free(shift_vector_der[i]);
          gkyl_free(extrinsic_curvature[i]);
          gkyl_free(shift_vector_cov_der[i]);
          gkyl_free(shift_covector_cov_der[i]);

          for (int j = 0; j < 3; j++) {
            gkyl_free(spatial_metric_der[i][j]);
            gkyl_free(spatial_christoffel[i][j]);
            gkyl_free(spatial_metric_cov_der[i][j]);
          }
          gkyl_free(spatial_metric_der[i]);
          gkyl_free(spatial_christoffel[i]);
          gkyl_free(spatial_metric_cov_der[i]);
        }
        gkyl_free(spatial_metric);
        gkyl_free(inv_spatial_metric);
        gkyl_free(spatial_metric_prod);
        gkyl_free(spatial_metric_der);
        gkyl_free(spatial_christoffel);
        gkyl_free(spatial_metric_cov_der);
        gkyl_free(shift_vector_der);
        gkyl_free(extrinsic_curvature);
        gkyl_free(shift_vector_cov_der);
        gkyl_free(shift_covector_cov_der);
        gkyl_free(shift_vector);

        for (int i = 0; i < 4; i++) {
          gkyl_free(spacetime_metric[i]);
          gkyl_free(inv_spacetime_metric[i]);
          gkyl_free(spacetime_metric_prod[i]);

          for (int j = 0; j < 4; j++) {
            gkyl_free(spacetime_metric_der[i][j]);
            gkyl_free(spacetime_christoffel[i][j]);
            gkyl_free(spacetime_metric_cov_der[i][j]);

            for (int k = 0; k < 4; k++) {
              gkyl_free(spacetime_riemann_tensor[i][j][k]);
              gkyl_free(covariant_spacetime_riemann_tensor[i][j][k]);
              gkyl_free(spacetime_weyl_tensor[i][j][k]);
            }
            gkyl_free(spacetime_riemann_tensor[i][j]);
            gkyl_free(covariant_spacetime_riemann_tensor[i][j]);
            gkyl_free(spacetime_weyl_tensor[i][j]);
          }
          gkyl_free(spacetime_metric_der[i]);
          gkyl_free(spacetime_christoffel[i]);
          gkyl_free(spacetime_metric_cov_der[i]);
          gkyl_free(spacetime_ricci_tensor[i]);
          gkyl_free(spacetime_riemann_tensor[i]);
          gkyl_free(covariant_spacetime_riemann_tensor[i]);
          gkyl_free(spacetime_weyl_tensor[i]);
        }
        gkyl_free(spacetime_metric);
        gkyl_free(inv_spacetime_metric);
        gkyl_free(spacetime_metric_prod);
        gkyl_free(spacetime_metric_der);
        gkyl_free(spacetime_christoffel);
        gkyl_free(spacetime_metric_cov_der);
        gkyl_free(spacetime_ricci_tensor);
        gkyl_free(spacetime_riemann_tensor);
        gkyl_free(covariant_spacetime_riemann_tensor);
        gkyl_free(spacetime_weyl_tensor);
      } else {
        bool in_excision_region;
        spacetime->excision_region_func(spacetime, 0.0, x, y, 0.0, &in_excision_region);

        TEST_CHECK((in_excision_region == true));
      }
    }
  }

  gkyl_gr_spacetime_release(spacetime);
}

void
test_gr_spacetime_kerr_ho()
{
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 0.1, 0.9, 0.0, 0.0, 0.0);

  for (int x_ind = -10; x_ind < 11; x_ind++) {
    for (int y_ind = -10; y_ind < 11; y_ind++) {
      double x = 0.1 * x_ind;
      double y = 0.1 * y_ind;

      if (sqrt((x * x) + (y * y)) > 0.1 * (1.0 + sqrt(0.19))) {
        double **spatial_metric = gkyl_malloc(sizeof(double *[3]));
        double **inv_spatial_metric = gkyl_malloc(sizeof(double *[3]));
        double **spatial_metric_prod = gkyl_malloc(sizeof(double *[3]));

        for (int i = 0; i < 3; i++) {
          spatial_metric[i] = gkyl_malloc(sizeof(double[3]));
          inv_spatial_metric[i] = gkyl_malloc(sizeof(double[3]));
          spatial_metric_prod[i] = gkyl_malloc(sizeof(double[3]));

          for (int j = 0; j < 3; j++) {
            spatial_metric_prod[i][j] = 0.0;
          }
        }

        double **spacetime_metric = gkyl_malloc(sizeof(double *[4]));
        double **inv_spacetime_metric = gkyl_malloc(sizeof(double *[4]));
        double **spacetime_metric_prod = gkyl_malloc(sizeof(double *[4]));

        for (int i = 0; i < 4; i++) {
          spacetime_metric[i] = gkyl_malloc(sizeof(double[4]));
          inv_spacetime_metric[i] = gkyl_malloc(sizeof(double[4]));
          spacetime_metric_prod[i] = gkyl_malloc(sizeof(double[4]));

          for (int j = 0; j < 4; j++) {
            spacetime_metric_prod[i][j] = 0.0;
          }
        }

        spacetime->spatial_metric_tensor_func(spacetime, 0.0, x, y, 0.0, &spatial_metric);
        spacetime->spacetime_metric_tensor_func(spacetime, 0.0, x, y, 0.0, &spacetime_metric);

        spacetime->spatial_inv_metric_tensor_func(spacetime, 0.0, x, y, 0.0, &inv_spatial_metric);
        spacetime->spacetime_inv_metric_tensor_func(
          spacetime, 0.0, x, y, 0.0, &inv_spacetime_metric
        );

        for (int i = 0; i < 3; i++) {
          for (int j = 0; j < 3; j++) {
            for (int k = 0; k < 3; k++) {
              spatial_metric_prod[i][j] += spatial_metric[i][k] * inv_spatial_metric[k][j];
            }

            if (i == j) {
              TEST_CHECK(gkyl_compare(spatial_metric_prod[i][j], 1.0, 1e-10));
            } else {
              TEST_CHECK(gkyl_compare(spatial_metric_prod[i][j], 0.0, 1e-10));
            }
          }
        }

        for (int i = 0; i < 4; i++) {
          for (int j = 0; j < 4; j++) {
            for (int k = 0; k < 4; k++) {
              spacetime_metric_prod[i][j] += spacetime_metric[i][k] * inv_spacetime_metric[k][j];
            }

            if (i == j) {
              TEST_CHECK(gkyl_compare(spacetime_metric_prod[i][j], 1.0, 1e-10));
            } else {
              TEST_CHECK(gkyl_compare(spacetime_metric_prod[i][j], 0.0, 1e-10));
            }
          }
        }

        double spatial_metric_det;
        double spacetime_metric_det;
        double lapse_function;

        spacetime->spatial_metric_det_func(spacetime, 0.0, x, y, 0.0, &spatial_metric_det);
        spacetime->spacetime_metric_det_func(spacetime, 0.0, x, y, 0.0, &spacetime_metric_det);
        spacetime->lapse_function_func(spacetime, 0.0, x, y, 0.0, &lapse_function);

        TEST_CHECK(gkyl_compare(
          sqrt(-spacetime_metric_det), lapse_function * sqrt(spatial_metric_det), 1e-10
        ));

        double ***spatial_metric_der = gkyl_malloc(sizeof(double **[3]));
        double ***spatial_christoffel = gkyl_malloc(sizeof(double **[3]));
        double ***spatial_metric_cov_der = gkyl_malloc(sizeof(double **[3]));

        for (int i = 0; i < 3; i++) {
          spatial_metric_der[i] = gkyl_malloc(sizeof(double *[3]));
          spatial_christoffel[i] = gkyl_malloc(sizeof(double *[3]));
          spatial_metric_cov_der[i] = gkyl_malloc(sizeof(double *[3]));

          for (int j = 0; j < 3; j++) {
            spatial_metric_der[i][j] = gkyl_malloc(sizeof(double[3]));
            spatial_christoffel[i][j] = gkyl_malloc(sizeof(double[3]));
            spatial_metric_cov_der[i][j] = gkyl_malloc(sizeof(double[3]));
          }
        }

        spacetime->spatial_metric_tensor_der_func(
          spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
          &spatial_metric_der
        );
        spacetime->spatial_christoffel_func(
          spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
          &spatial_christoffel
        );

        for (int i = 0; i < 3; i++) {
          for (int j = 0; j < 3; j++) {
            for (int k = 0; k < 3; k++) {
              spatial_metric_cov_der[i][j][k] = spatial_metric_der[i][j][k];

              for (int l = 0; l < 3; l++) {
                spatial_metric_cov_der[i][j][k] -=
                  spatial_christoffel[l][i][j] * spatial_metric[l][k];
                spatial_metric_cov_der[i][j][k] -=
                  spatial_christoffel[l][i][k] * spatial_metric[j][l];
              }

              TEST_CHECK(gkyl_compare(spatial_metric_cov_der[i][j][k], 0.0, 1e-9));
            }
          }
        }

        double ***spacetime_metric_der = gkyl_malloc(sizeof(double **[4]));
        double ***spacetime_christoffel = gkyl_malloc(sizeof(double **[4]));
        double ***spacetime_metric_cov_der = gkyl_malloc(sizeof(double **[4]));

        for (int i = 0; i < 4; i++) {
          spacetime_metric_der[i] = gkyl_malloc(sizeof(double *[4]));
          spacetime_christoffel[i] = gkyl_malloc(sizeof(double *[4]));
          spacetime_metric_cov_der[i] = gkyl_malloc(sizeof(double *[4]));

          for (int j = 0; j < 4; j++) {
            spacetime_metric_der[i][j] = gkyl_malloc(sizeof(double[4]));
            spacetime_christoffel[i][j] = gkyl_malloc(sizeof(double[4]));
            spacetime_metric_cov_der[i][j] = gkyl_malloc(sizeof(double[4]));
          }
        }

        spacetime->spacetime_metric_tensor_der_func(
          spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
          pow(10.0, -6.0), &spacetime_metric_der
        );
        spacetime->spacetime_christoffel_func(
          spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
          pow(10.0, -6.0), &spacetime_christoffel
        );

        for (int i = 0; i < 4; i++) {
          for (int j = 0; j < 4; j++) {
            for (int k = 0; k < 4; k++) {
              spacetime_metric_cov_der[i][j][k] = spacetime_metric_der[i][j][k];

              for (int l = 0; l < 4; l++) {
                spacetime_metric_cov_der[i][j][k] -=
                  spacetime_christoffel[l][i][j] * spacetime_metric[l][k];
                spacetime_metric_cov_der[i][j][k] -=
                  spacetime_christoffel[l][i][k] * spacetime_metric[j][l];
              }

              TEST_CHECK(gkyl_compare(spacetime_metric_cov_der[i][j][k], 0.0, 1e-9));
            }
          }
        }

        double **shift_vector_der = gkyl_malloc(sizeof(double *[3]));
        double **extrinsic_curvature = gkyl_malloc(sizeof(double *[3]));
        double **shift_vector_cov_der = gkyl_malloc(sizeof(double *[3]));
        double **shift_covector_cov_der = gkyl_malloc(sizeof(double *[3]));

        for (int i = 0; i < 3; i++) {
          shift_vector_der[i] = gkyl_malloc(sizeof(double[3]));
          extrinsic_curvature[i] = gkyl_malloc(sizeof(double[3]));
          shift_vector_cov_der[i] = gkyl_malloc(sizeof(double[3]));
          shift_covector_cov_der[i] = gkyl_malloc(sizeof(double[3]));

          for (int j = 0; j < 3; j++) {
            shift_covector_cov_der[i][j] = 0.0;
          }
        }

        spacetime->shift_vector_der_func(
          spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
          &shift_vector_der
        );
        spacetime->extrinsic_curvature_tensor_func(
          spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
          &extrinsic_curvature
        );

        double *shift_vector = gkyl_malloc(sizeof(double[3]));
        spacetime->shift_vector_func(spacetime, 0.0, x, y, 0.0, &shift_vector);

        for (int i = 0; i < 3; i++) {
          for (int j = 0; j < 3; j++) {
            shift_vector_cov_der[i][j] = shift_vector_der[i][j];

            for (int k = 0; k < 3; k++) {
              shift_vector_cov_der[i][j] += spatial_christoffel[j][i][k] * shift_vector[k];
            }
          }
        }

        for (int i = 0; i < 3; i++) {
          for (int j = 0; j < 3; j++) {
            for (int k = 0; k < 3; k++) {
              shift_covector_cov_der[i][j] += spatial_metric[j][k] * shift_vector_cov_der[i][k];
            }
          }
        }

        for (int i = 0; i < 3; i++) {
          for (int j = 0; j < 3; j++) {
            TEST_CHECK(gkyl_compare(
              2.0 * lapse_function * extrinsic_curvature[i][j],
              -(shift_covector_cov_der[j][i] + shift_covector_cov_der[i][j]), 1e-6
            ));
          }
        }

        double **spacetime_ricci_tensor = gkyl_malloc(sizeof(double *[4]));
        double spacetime_ricci_scalar;
        for (int i = 0; i < 4; i++) {
          spacetime_ricci_tensor[i] = gkyl_malloc(sizeof(double[4]));
        }

        spacetime->spacetime_ricci_tensor_func(
          spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
          pow(10.0, -6.0), &spacetime_ricci_tensor
        );
        spacetime->spacetime_ricci_scalar_func(
          spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
          pow(10.0, -6.0), &spacetime_ricci_scalar
        );

        for (int i = 0; i < 4; i++) {
          for (int j = 0; j < 4; j++) {
            TEST_CHECK(gkyl_compare(spacetime_ricci_tensor[i][j], 0.0, 1e-3));
          }
        }

        TEST_CHECK(gkyl_compare(spacetime_ricci_scalar, 0.0, 1e-2));

        double ****spacetime_riemann_tensor = gkyl_malloc(sizeof(double ***[4]));
        double ****covariant_spacetime_riemann_tensor = gkyl_malloc(sizeof(double ***[4]));
        double ****spacetime_weyl_tensor = gkyl_malloc(sizeof(double ***[4]));

        for (int i = 0; i < 4; i++) {
          spacetime_riemann_tensor[i] = gkyl_malloc(sizeof(double **[4]));
          covariant_spacetime_riemann_tensor[i] = gkyl_malloc(sizeof(double **[4]));
          spacetime_weyl_tensor[i] = gkyl_malloc(sizeof(double **[4]));

          for (int j = 0; j < 4; j++) {
            spacetime_riemann_tensor[i][j] = gkyl_malloc(sizeof(double *[4]));
            covariant_spacetime_riemann_tensor[i][j] = gkyl_malloc(sizeof(double *[4]));
            spacetime_weyl_tensor[i][j] = gkyl_malloc(sizeof(double *[4]));

            for (int k = 0; k < 4; k++) {
              spacetime_riemann_tensor[i][j][k] = gkyl_malloc(sizeof(double[4]));
              covariant_spacetime_riemann_tensor[i][j][k] = gkyl_malloc(sizeof(double[4]));
              spacetime_weyl_tensor[i][j][k] = gkyl_malloc(sizeof(double[4]));

              for (int l = 0; l < 4; l++) {
                covariant_spacetime_riemann_tensor[i][j][k][l] = 0.0;
              }
            }
          }
        }

        spacetime->spacetime_riemann_tensor_func(
          spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
          pow(10.0, -6.0), &spacetime_riemann_tensor
        );
        spacetime->spacetime_weyl_tensor_func(
          spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
          pow(10.0, -6.0), &spacetime_weyl_tensor
        );

        for (int i = 0; i < 4; i++) {
          for (int j = 0; j < 4; j++) {
            for (int k = 0; k < 4; k++) {
              for (int l = 0; l < 4; l++) {
                for (int m = 0; m < 4; m++) {
                  covariant_spacetime_riemann_tensor[i][j][k][l] +=
                    spacetime_metric[i][m] * spacetime_riemann_tensor[m][j][k][l];
                }
              }
            }
          }
        }

        for (int i = 0; i < 4; i++) {
          for (int j = 0; j < 4; j++) {
            for (int k = 0; k < 4; k++) {
              for (int l = 0; l < 4; l++) {
                TEST_CHECK(gkyl_compare(
                  covariant_spacetime_riemann_tensor[i][j][k][l], spacetime_weyl_tensor[i][j][k][l],
                  1e-2
                ));
              }
            }
          }
        }

        bool in_excision_region;
        spacetime->excision_region_func(spacetime, 0.0, x, y, 0.0, &in_excision_region);

        TEST_CHECK((in_excision_region == false));

        for (int i = 0; i < 3; i++) {
          gkyl_free(spatial_metric[i]);
          gkyl_free(inv_spatial_metric[i]);
          gkyl_free(spatial_metric_prod[i]);
          gkyl_free(shift_vector_der[i]);
          gkyl_free(extrinsic_curvature[i]);
          gkyl_free(shift_vector_cov_der[i]);
          gkyl_free(shift_covector_cov_der[i]);

          for (int j = 0; j < 3; j++) {
            gkyl_free(spatial_metric_der[i][j]);
            gkyl_free(spatial_christoffel[i][j]);
            gkyl_free(spatial_metric_cov_der[i][j]);
          }
          gkyl_free(spatial_metric_der[i]);
          gkyl_free(spatial_christoffel[i]);
          gkyl_free(spatial_metric_cov_der[i]);
        }
        gkyl_free(spatial_metric);
        gkyl_free(inv_spatial_metric);
        gkyl_free(spatial_metric_prod);
        gkyl_free(spatial_metric_der);
        gkyl_free(spatial_christoffel);
        gkyl_free(spatial_metric_cov_der);
        gkyl_free(shift_vector_der);
        gkyl_free(extrinsic_curvature);
        gkyl_free(shift_vector_cov_der);
        gkyl_free(shift_covector_cov_der);
        gkyl_free(shift_vector);

        for (int i = 0; i < 4; i++) {
          gkyl_free(spacetime_metric[i]);
          gkyl_free(inv_spacetime_metric[i]);
          gkyl_free(spacetime_metric_prod[i]);

          for (int j = 0; j < 4; j++) {
            gkyl_free(spacetime_metric_der[i][j]);
            gkyl_free(spacetime_christoffel[i][j]);
            gkyl_free(spacetime_metric_cov_der[i][j]);

            for (int k = 0; k < 4; k++) {
              gkyl_free(spacetime_riemann_tensor[i][j][k]);
              gkyl_free(covariant_spacetime_riemann_tensor[i][j][k]);
              gkyl_free(spacetime_weyl_tensor[i][j][k]);
            }
            gkyl_free(spacetime_riemann_tensor[i][j]);
            gkyl_free(covariant_spacetime_riemann_tensor[i][j]);
            gkyl_free(spacetime_weyl_tensor[i][j]);
          }
          gkyl_free(spacetime_metric_der[i]);
          gkyl_free(spacetime_christoffel[i]);
          gkyl_free(spacetime_metric_cov_der[i]);
          gkyl_free(spacetime_ricci_tensor[i]);
          gkyl_free(spacetime_riemann_tensor[i]);
          gkyl_free(covariant_spacetime_riemann_tensor[i]);
          gkyl_free(spacetime_weyl_tensor[i]);
        }
        gkyl_free(spacetime_metric);
        gkyl_free(inv_spacetime_metric);
        gkyl_free(spacetime_metric_prod);
        gkyl_free(spacetime_metric_der);
        gkyl_free(spacetime_christoffel);
        gkyl_free(spacetime_metric_cov_der);
        gkyl_free(spacetime_ricci_tensor);
        gkyl_free(spacetime_riemann_tensor);
        gkyl_free(covariant_spacetime_riemann_tensor);
        gkyl_free(spacetime_weyl_tensor);
      } else {
        bool in_excision_region;
        spacetime->excision_region_func(spacetime, 0.0, x, y, 0.0, &in_excision_region);

        TEST_CHECK((in_excision_region == true));
      }
    }
  }

  gkyl_gr_spacetime_release(spacetime);
}

void
test_gr_spacetime_neutronstar_static_ho()
{
  double mass = 0.1;
  double spin = 0.0;
  double ang_mom = spin * mass;

  double spin_dimensionless = ang_mom / (mass * mass);

  double alpha = 5.0;
  double beta = pow(-0.36 + (1.48 * pow(sqrt(alpha), 0.65)), 3.0);
  double gamma =
    pow(-4.749 + (0.27613 * pow(sqrt(alpha), 1.5146)) + (5.5168 * pow(sqrt(alpha), 0.22229)), 4.0);

  double mass_quadrupole =
    -alpha * (spin_dimensionless * spin_dimensionless) * (mass * mass * mass);
  double spin_octupole = -beta * (spin_dimensionless * spin_dimensionless * spin_dimensionless) *
                         (mass * mass * mass * mass);
  double mass_hexadecapole =
    gamma * (spin_dimensionless * spin_dimensionless * spin_dimensionless * spin_dimensionless) *
    (mass * mass * mass * mass * mass);

  struct gkyl_gr_spacetime *spacetime = gkyl_gr_neutronstar_new(
    false, mass, spin, mass_quadrupole, spin_octupole, mass_hexadecapole, 0.0, 0.0, 0.0
  );

  for (int x_ind = -10; x_ind < 11; x_ind++) {
    for (int y_ind = -10; y_ind < 11; y_ind++) {
      double x = 0.1 * x_ind;
      double y = 0.1 * y_ind;

      if (sqrt((x * x) + (y * y)) > 0.2) {
        double **spatial_metric = gkyl_malloc(sizeof(double *[3]));
        double **inv_spatial_metric = gkyl_malloc(sizeof(double *[3]));
        double **spatial_metric_prod = gkyl_malloc(sizeof(double *[3]));

        for (int i = 0; i < 3; i++) {
          spatial_metric[i] = gkyl_malloc(sizeof(double[3]));
          inv_spatial_metric[i] = gkyl_malloc(sizeof(double[3]));
          spatial_metric_prod[i] = gkyl_malloc(sizeof(double[3]));

          for (int j = 0; j < 3; j++) {
            spatial_metric_prod[i][j] = 0.0;
          }
        }

        double **spacetime_metric = gkyl_malloc(sizeof(double *[4]));
        double **inv_spacetime_metric = gkyl_malloc(sizeof(double *[4]));
        double **spacetime_metric_prod = gkyl_malloc(sizeof(double *[4]));

        for (int i = 0; i < 4; i++) {
          spacetime_metric[i] = gkyl_malloc(sizeof(double[4]));
          inv_spacetime_metric[i] = gkyl_malloc(sizeof(double[4]));
          spacetime_metric_prod[i] = gkyl_malloc(sizeof(double[4]));

          for (int j = 0; j < 4; j++) {
            spacetime_metric_prod[i][j] = 0.0;
          }
        }

        spacetime->spatial_metric_tensor_func(spacetime, 0.0, x, y, 0.0, &spatial_metric);
        spacetime->spacetime_metric_tensor_func(spacetime, 0.0, x, y, 0.0, &spacetime_metric);

        spacetime->spatial_inv_metric_tensor_func(spacetime, 0.0, x, y, 0.0, &inv_spatial_metric);
        spacetime->spacetime_inv_metric_tensor_func(
          spacetime, 0.0, x, y, 0.0, &inv_spacetime_metric
        );

        for (int i = 0; i < 3; i++) {
          for (int j = 0; j < 3; j++) {
            for (int k = 0; k < 3; k++) {
              spatial_metric_prod[i][j] += spatial_metric[i][k] * inv_spatial_metric[k][j];
            }

            if (i == j) {
              TEST_CHECK(gkyl_compare(spatial_metric_prod[i][j], 1.0, 1e-10));
            } else {
              TEST_CHECK(gkyl_compare(spatial_metric_prod[i][j], 0.0, 1e-10));
            }
          }
        }

        for (int i = 0; i < 4; i++) {
          for (int j = 0; j < 4; j++) {
            for (int k = 0; k < 4; k++) {
              spacetime_metric_prod[i][j] += spacetime_metric[i][k] * inv_spacetime_metric[k][j];
            }

            if (i == j) {
              TEST_CHECK(gkyl_compare(spacetime_metric_prod[i][j], 1.0, 1e-10));
            } else {
              TEST_CHECK(gkyl_compare(spacetime_metric_prod[i][j], 0.0, 1e-10));
            }
          }
        }

        double spatial_metric_det;
        double spacetime_metric_det;
        double lapse_function;

        spacetime->spatial_metric_det_func(spacetime, 0.0, x, y, 0.0, &spatial_metric_det);
        spacetime->spacetime_metric_det_func(spacetime, 0.0, x, y, 0.0, &spacetime_metric_det);
        spacetime->lapse_function_func(spacetime, 0.0, x, y, 0.0, &lapse_function);

        TEST_CHECK(gkyl_compare(
          sqrt(-spacetime_metric_det), lapse_function * sqrt(spatial_metric_det), 1e-10
        ));

        double ***spatial_metric_der = gkyl_malloc(sizeof(double **[3]));
        double ***spatial_christoffel = gkyl_malloc(sizeof(double **[3]));
        double ***spatial_metric_cov_der = gkyl_malloc(sizeof(double **[3]));

        for (int i = 0; i < 3; i++) {
          spatial_metric_der[i] = gkyl_malloc(sizeof(double *[3]));
          spatial_christoffel[i] = gkyl_malloc(sizeof(double *[3]));
          spatial_metric_cov_der[i] = gkyl_malloc(sizeof(double *[3]));

          for (int j = 0; j < 3; j++) {
            spatial_metric_der[i][j] = gkyl_malloc(sizeof(double[3]));
            spatial_christoffel[i][j] = gkyl_malloc(sizeof(double[3]));
            spatial_metric_cov_der[i][j] = gkyl_malloc(sizeof(double[3]));
          }
        }

        spacetime->spatial_metric_tensor_der_func(
          spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
          &spatial_metric_der
        );
        spacetime->spatial_christoffel_func(
          spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
          &spatial_christoffel
        );

        for (int i = 0; i < 3; i++) {
          for (int j = 0; j < 3; j++) {
            for (int k = 0; k < 3; k++) {
              spatial_metric_cov_der[i][j][k] = spatial_metric_der[i][j][k];

              for (int l = 0; l < 3; l++) {
                spatial_metric_cov_der[i][j][k] -=
                  spatial_christoffel[l][i][j] * spatial_metric[l][k];
                spatial_metric_cov_der[i][j][k] -=
                  spatial_christoffel[l][i][k] * spatial_metric[j][l];
              }

              TEST_CHECK(gkyl_compare(spatial_metric_cov_der[i][j][k], 0.0, 1e-6));
            }
          }
        }

        double ***spacetime_metric_der = gkyl_malloc(sizeof(double **[4]));
        double ***spacetime_christoffel = gkyl_malloc(sizeof(double **[4]));
        double ***spacetime_metric_cov_der = gkyl_malloc(sizeof(double **[4]));

        for (int i = 0; i < 4; i++) {
          spacetime_metric_der[i] = gkyl_malloc(sizeof(double *[4]));
          spacetime_christoffel[i] = gkyl_malloc(sizeof(double *[4]));
          spacetime_metric_cov_der[i] = gkyl_malloc(sizeof(double *[4]));

          for (int j = 0; j < 4; j++) {
            spacetime_metric_der[i][j] = gkyl_malloc(sizeof(double[4]));
            spacetime_christoffel[i][j] = gkyl_malloc(sizeof(double[4]));
            spacetime_metric_cov_der[i][j] = gkyl_malloc(sizeof(double[4]));
          }
        }

        spacetime->spacetime_metric_tensor_der_func(
          spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
          pow(10.0, -6.0), &spacetime_metric_der
        );
        spacetime->spacetime_christoffel_func(
          spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
          pow(10.0, -6.0), &spacetime_christoffel
        );

        for (int i = 0; i < 4; i++) {
          for (int j = 0; j < 4; j++) {
            for (int k = 0; k < 4; k++) {
              spacetime_metric_cov_der[i][j][k] = spacetime_metric_der[i][j][k];

              for (int l = 0; l < 4; l++) {
                spacetime_metric_cov_der[i][j][k] -=
                  spacetime_christoffel[l][i][j] * spacetime_metric[l][k];
                spacetime_metric_cov_der[i][j][k] -=
                  spacetime_christoffel[l][i][k] * spacetime_metric[j][l];
              }

              TEST_CHECK(gkyl_compare(spacetime_metric_cov_der[i][j][k], 0.0, 1e-6));
            }
          }
        }

        double **shift_vector_der = gkyl_malloc(sizeof(double *[3]));
        double **extrinsic_curvature = gkyl_malloc(sizeof(double *[3]));
        double **shift_vector_cov_der = gkyl_malloc(sizeof(double *[3]));
        double **shift_covector_cov_der = gkyl_malloc(sizeof(double *[3]));

        for (int i = 0; i < 3; i++) {
          shift_vector_der[i] = gkyl_malloc(sizeof(double[3]));
          extrinsic_curvature[i] = gkyl_malloc(sizeof(double[3]));
          shift_vector_cov_der[i] = gkyl_malloc(sizeof(double[3]));
          shift_covector_cov_der[i] = gkyl_malloc(sizeof(double[3]));

          for (int j = 0; j < 3; j++) {
            shift_covector_cov_der[i][j] = 0.0;
          }
        }

        spacetime->shift_vector_der_func(
          spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
          &shift_vector_der
        );
        spacetime->extrinsic_curvature_tensor_func(
          spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
          &extrinsic_curvature
        );

        double *shift_vector = gkyl_malloc(sizeof(double[3]));
        spacetime->shift_vector_func(spacetime, 0.0, x, y, 0.0, &shift_vector);

        for (int i = 0; i < 3; i++) {
          for (int j = 0; j < 3; j++) {
            shift_vector_cov_der[i][j] = shift_vector_der[i][j];

            for (int k = 0; k < 3; k++) {
              shift_vector_cov_der[i][j] += spatial_christoffel[j][i][k] * shift_vector[k];
            }
          }
        }

        for (int i = 0; i < 3; i++) {
          for (int j = 0; j < 3; j++) {
            for (int k = 0; k < 3; k++) {
              shift_covector_cov_der[i][j] += spatial_metric[j][k] * shift_vector_cov_der[i][k];
            }
          }
        }

        for (int i = 0; i < 3; i++) {
          for (int j = 0; j < 3; j++) {
            TEST_CHECK(gkyl_compare(
              2.0 * lapse_function * extrinsic_curvature[i][j],
              -(shift_covector_cov_der[j][i] + shift_covector_cov_der[i][j]), 1e-6
            ));
          }
        }

        bool in_excision_region;
        spacetime->excision_region_func(spacetime, 0.0, x, y, 0.0, &in_excision_region);

        TEST_CHECK((in_excision_region == false));

        for (int i = 0; i < 3; i++) {
          gkyl_free(spatial_metric[i]);
          gkyl_free(inv_spatial_metric[i]);
          gkyl_free(spatial_metric_prod[i]);
          gkyl_free(shift_vector_der[i]);
          gkyl_free(extrinsic_curvature[i]);
          gkyl_free(shift_vector_cov_der[i]);
          gkyl_free(shift_covector_cov_der[i]);

          for (int j = 0; j < 3; j++) {
            gkyl_free(spatial_metric_der[i][j]);
            gkyl_free(spatial_christoffel[i][j]);
            gkyl_free(spatial_metric_cov_der[i][j]);
          }
          gkyl_free(spatial_metric_der[i]);
          gkyl_free(spatial_christoffel[i]);
          gkyl_free(spatial_metric_cov_der[i]);
        }
        gkyl_free(spatial_metric);
        gkyl_free(inv_spatial_metric);
        gkyl_free(spatial_metric_prod);
        gkyl_free(spatial_metric_der);
        gkyl_free(spatial_christoffel);
        gkyl_free(spatial_metric_cov_der);
        gkyl_free(shift_vector_der);
        gkyl_free(extrinsic_curvature);
        gkyl_free(shift_vector_cov_der);
        gkyl_free(shift_covector_cov_der);
        gkyl_free(shift_vector);

        for (int i = 0; i < 4; i++) {
          gkyl_free(spacetime_metric[i]);
          gkyl_free(inv_spacetime_metric[i]);
          gkyl_free(spacetime_metric_prod[i]);

          for (int j = 0; j < 4; j++) {
            gkyl_free(spacetime_metric_der[i][j]);
            gkyl_free(spacetime_christoffel[i][j]);
            gkyl_free(spacetime_metric_cov_der[i][j]);
          }
          gkyl_free(spacetime_metric_der[i]);
          gkyl_free(spacetime_christoffel[i]);
          gkyl_free(spacetime_metric_cov_der[i]);
        }
        gkyl_free(spacetime_metric);
        gkyl_free(inv_spacetime_metric);
        gkyl_free(spacetime_metric_prod);
        gkyl_free(spacetime_metric_der);
        gkyl_free(spacetime_christoffel);
        gkyl_free(spacetime_metric_cov_der);
      } else {
        bool in_excision_region;
        spacetime->excision_region_func(spacetime, 0.0, x, y, 0.0, &in_excision_region);

        TEST_CHECK((in_excision_region == true));
      }
    }
  }

  gkyl_gr_spacetime_release(spacetime);
}

void
test_gr_spacetime_neutronstar_spinning_ho()
{
  double mass = 0.1;
  double spin = -0.12;
  double ang_mom = spin * mass;

  double spin_dimensionless = ang_mom / (mass * mass);

  double alpha = 5.0;
  double beta = pow(-0.36 + (1.48 * pow(sqrt(alpha), 0.65)), 3.0);
  double gamma =
    pow(-4.749 + (0.27613 * pow(sqrt(alpha), 1.5146)) + (5.5168 * pow(sqrt(alpha), 0.22229)), 4.0);

  double mass_quadrupole =
    -alpha * (spin_dimensionless * spin_dimensionless) * (mass * mass * mass);
  double spin_octupole = -beta * (spin_dimensionless * spin_dimensionless * spin_dimensionless) *
                         (mass * mass * mass * mass);
  double mass_hexadecapole =
    gamma * (spin_dimensionless * spin_dimensionless * spin_dimensionless * spin_dimensionless) *
    (mass * mass * mass * mass * mass);

  struct gkyl_gr_spacetime *spacetime = gkyl_gr_neutronstar_new(
    false, mass, spin, mass_quadrupole, spin_octupole, mass_hexadecapole, 0.0, 0.0, 0.0
  );

  for (int x_ind = -10; x_ind < 11; x_ind++) {
    for (int y_ind = -10; y_ind < 11; y_ind++) {
      double x = 0.1 * x_ind;
      double y = 0.1 * y_ind;

      if (sqrt((x * x) + (y * y)) > 0.2) {
        double **spatial_metric = gkyl_malloc(sizeof(double *[3]));
        double **inv_spatial_metric = gkyl_malloc(sizeof(double *[3]));
        double **spatial_metric_prod = gkyl_malloc(sizeof(double *[3]));

        for (int i = 0; i < 3; i++) {
          spatial_metric[i] = gkyl_malloc(sizeof(double[3]));
          inv_spatial_metric[i] = gkyl_malloc(sizeof(double[3]));
          spatial_metric_prod[i] = gkyl_malloc(sizeof(double[3]));

          for (int j = 0; j < 3; j++) {
            spatial_metric_prod[i][j] = 0.0;
          }
        }

        double **spacetime_metric = gkyl_malloc(sizeof(double *[4]));
        double **inv_spacetime_metric = gkyl_malloc(sizeof(double *[4]));
        double **spacetime_metric_prod = gkyl_malloc(sizeof(double *[4]));

        for (int i = 0; i < 4; i++) {
          spacetime_metric[i] = gkyl_malloc(sizeof(double[4]));
          inv_spacetime_metric[i] = gkyl_malloc(sizeof(double[4]));
          spacetime_metric_prod[i] = gkyl_malloc(sizeof(double[4]));

          for (int j = 0; j < 4; j++) {
            spacetime_metric_prod[i][j] = 0.0;
          }
        }

        spacetime->spatial_metric_tensor_func(spacetime, 0.0, x, y, 0.0, &spatial_metric);
        spacetime->spacetime_metric_tensor_func(spacetime, 0.0, x, y, 0.0, &spacetime_metric);

        spacetime->spatial_inv_metric_tensor_func(spacetime, 0.0, x, y, 0.0, &inv_spatial_metric);
        spacetime->spacetime_inv_metric_tensor_func(
          spacetime, 0.0, x, y, 0.0, &inv_spacetime_metric
        );

        for (int i = 0; i < 3; i++) {
          for (int j = 0; j < 3; j++) {
            for (int k = 0; k < 3; k++) {
              spatial_metric_prod[i][j] += spatial_metric[i][k] * inv_spatial_metric[k][j];
            }

            if (i == j) {
              TEST_CHECK(gkyl_compare(spatial_metric_prod[i][j], 1.0, 1e-10));
            } else {
              TEST_CHECK(gkyl_compare(spatial_metric_prod[i][j], 0.0, 1e-10));
            }
          }
        }

        for (int i = 0; i < 4; i++) {
          for (int j = 0; j < 4; j++) {
            for (int k = 0; k < 4; k++) {
              spacetime_metric_prod[i][j] += spacetime_metric[i][k] * inv_spacetime_metric[k][j];
            }

            if (i == j) {
              TEST_CHECK(gkyl_compare(spacetime_metric_prod[i][j], 1.0, 1e-10));
            } else {
              TEST_CHECK(gkyl_compare(spacetime_metric_prod[i][j], 0.0, 1e-10));
            }
          }
        }

        double spatial_metric_det;
        double spacetime_metric_det;
        double lapse_function;

        spacetime->spatial_metric_det_func(spacetime, 0.0, x, y, 0.0, &spatial_metric_det);
        spacetime->spacetime_metric_det_func(spacetime, 0.0, x, y, 0.0, &spacetime_metric_det);
        spacetime->lapse_function_func(spacetime, 0.0, x, y, 0.0, &lapse_function);

        TEST_CHECK(gkyl_compare(
          sqrt(-spacetime_metric_det), lapse_function * sqrt(spatial_metric_det), 1e-10
        ));

        double ***spatial_metric_der = gkyl_malloc(sizeof(double **[3]));
        double ***spatial_christoffel = gkyl_malloc(sizeof(double **[3]));
        double ***spatial_metric_cov_der = gkyl_malloc(sizeof(double **[3]));

        for (int i = 0; i < 3; i++) {
          spatial_metric_der[i] = gkyl_malloc(sizeof(double *[3]));
          spatial_christoffel[i] = gkyl_malloc(sizeof(double *[3]));
          spatial_metric_cov_der[i] = gkyl_malloc(sizeof(double *[3]));

          for (int j = 0; j < 3; j++) {
            spatial_metric_der[i][j] = gkyl_malloc(sizeof(double[3]));
            spatial_christoffel[i][j] = gkyl_malloc(sizeof(double[3]));
            spatial_metric_cov_der[i][j] = gkyl_malloc(sizeof(double[3]));
          }
        }

        spacetime->spatial_metric_tensor_der_func(
          spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
          &spatial_metric_der
        );
        spacetime->spatial_christoffel_func(
          spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
          &spatial_christoffel
        );

        for (int i = 0; i < 3; i++) {
          for (int j = 0; j < 3; j++) {
            for (int k = 0; k < 3; k++) {
              spatial_metric_cov_der[i][j][k] = spatial_metric_der[i][j][k];

              for (int l = 0; l < 3; l++) {
                spatial_metric_cov_der[i][j][k] -=
                  spatial_christoffel[l][i][j] * spatial_metric[l][k];
                spatial_metric_cov_der[i][j][k] -=
                  spatial_christoffel[l][i][k] * spatial_metric[j][l];
              }

              TEST_CHECK(gkyl_compare(spatial_metric_cov_der[i][j][k], 0.0, 1e-6));
            }
          }
        }

        double ***spacetime_metric_der = gkyl_malloc(sizeof(double **[4]));
        double ***spacetime_christoffel = gkyl_malloc(sizeof(double **[4]));
        double ***spacetime_metric_cov_der = gkyl_malloc(sizeof(double **[4]));

        for (int i = 0; i < 4; i++) {
          spacetime_metric_der[i] = gkyl_malloc(sizeof(double *[4]));
          spacetime_christoffel[i] = gkyl_malloc(sizeof(double *[4]));
          spacetime_metric_cov_der[i] = gkyl_malloc(sizeof(double *[4]));

          for (int j = 0; j < 4; j++) {
            spacetime_metric_der[i][j] = gkyl_malloc(sizeof(double[4]));
            spacetime_christoffel[i][j] = gkyl_malloc(sizeof(double[4]));
            spacetime_metric_cov_der[i][j] = gkyl_malloc(sizeof(double[4]));
          }
        }

        spacetime->spacetime_metric_tensor_der_func(
          spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
          pow(10.0, -6.0), &spacetime_metric_der
        );
        spacetime->spacetime_christoffel_func(
          spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
          pow(10.0, -6.0), &spacetime_christoffel
        );

        for (int i = 0; i < 4; i++) {
          for (int j = 0; j < 4; j++) {
            for (int k = 0; k < 4; k++) {
              spacetime_metric_cov_der[i][j][k] = spacetime_metric_der[i][j][k];

              for (int l = 0; l < 4; l++) {
                spacetime_metric_cov_der[i][j][k] -=
                  spacetime_christoffel[l][i][j] * spacetime_metric[l][k];
                spacetime_metric_cov_der[i][j][k] -=
                  spacetime_christoffel[l][i][k] * spacetime_metric[j][l];
              }

              TEST_CHECK(gkyl_compare(spacetime_metric_cov_der[i][j][k], 0.0, 1e-6));
            }
          }
        }

        double **shift_vector_der = gkyl_malloc(sizeof(double *[3]));
        double **extrinsic_curvature = gkyl_malloc(sizeof(double *[3]));
        double **shift_vector_cov_der = gkyl_malloc(sizeof(double *[3]));
        double **shift_covector_cov_der = gkyl_malloc(sizeof(double *[3]));

        for (int i = 0; i < 3; i++) {
          shift_vector_der[i] = gkyl_malloc(sizeof(double[3]));
          extrinsic_curvature[i] = gkyl_malloc(sizeof(double[3]));
          shift_vector_cov_der[i] = gkyl_malloc(sizeof(double[3]));
          shift_covector_cov_der[i] = gkyl_malloc(sizeof(double[3]));

          for (int j = 0; j < 3; j++) {
            shift_covector_cov_der[i][j] = 0.0;
          }
        }

        spacetime->shift_vector_der_func(
          spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
          &shift_vector_der
        );
        spacetime->extrinsic_curvature_tensor_func(
          spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
          &extrinsic_curvature
        );

        double *shift_vector = gkyl_malloc(sizeof(double[3]));
        spacetime->shift_vector_func(spacetime, 0.0, x, y, 0.0, &shift_vector);

        for (int i = 0; i < 3; i++) {
          for (int j = 0; j < 3; j++) {
            shift_vector_cov_der[i][j] = shift_vector_der[i][j];

            for (int k = 0; k < 3; k++) {
              shift_vector_cov_der[i][j] += spatial_christoffel[j][i][k] * shift_vector[k];
            }
          }
        }

        for (int i = 0; i < 3; i++) {
          for (int j = 0; j < 3; j++) {
            for (int k = 0; k < 3; k++) {
              shift_covector_cov_der[i][j] += spatial_metric[j][k] * shift_vector_cov_der[i][k];
            }
          }
        }

        for (int i = 0; i < 3; i++) {
          for (int j = 0; j < 3; j++) {
            TEST_CHECK(gkyl_compare(
              2.0 * lapse_function * extrinsic_curvature[i][j],
              -(shift_covector_cov_der[j][i] + shift_covector_cov_der[i][j]), 1e-6
            ));
          }
        }

        bool in_excision_region;
        spacetime->excision_region_func(spacetime, 0.0, x, y, 0.0, &in_excision_region);

        TEST_CHECK((in_excision_region == false));

        for (int i = 0; i < 3; i++) {
          gkyl_free(spatial_metric[i]);
          gkyl_free(inv_spatial_metric[i]);
          gkyl_free(spatial_metric_prod[i]);
          gkyl_free(shift_vector_der[i]);
          gkyl_free(extrinsic_curvature[i]);
          gkyl_free(shift_vector_cov_der[i]);
          gkyl_free(shift_covector_cov_der[i]);

          for (int j = 0; j < 3; j++) {
            gkyl_free(spatial_metric_der[i][j]);
            gkyl_free(spatial_christoffel[i][j]);
            gkyl_free(spatial_metric_cov_der[i][j]);
          }
          gkyl_free(spatial_metric_der[i]);
          gkyl_free(spatial_christoffel[i]);
          gkyl_free(spatial_metric_cov_der[i]);
        }
        gkyl_free(spatial_metric);
        gkyl_free(inv_spatial_metric);
        gkyl_free(spatial_metric_prod);
        gkyl_free(spatial_metric_der);
        gkyl_free(spatial_christoffel);
        gkyl_free(spatial_metric_cov_der);
        gkyl_free(shift_vector_der);
        gkyl_free(extrinsic_curvature);
        gkyl_free(shift_vector_cov_der);
        gkyl_free(shift_covector_cov_der);
        gkyl_free(shift_vector);

        for (int i = 0; i < 4; i++) {
          gkyl_free(spacetime_metric[i]);
          gkyl_free(inv_spacetime_metric[i]);
          gkyl_free(spacetime_metric_prod[i]);

          for (int j = 0; j < 4; j++) {
            gkyl_free(spacetime_metric_der[i][j]);
            gkyl_free(spacetime_christoffel[i][j]);
            gkyl_free(spacetime_metric_cov_der[i][j]);
          }
          gkyl_free(spacetime_metric_der[i]);
          gkyl_free(spacetime_christoffel[i]);
          gkyl_free(spacetime_metric_cov_der[i]);
        }
        gkyl_free(spacetime_metric);
        gkyl_free(inv_spacetime_metric);
        gkyl_free(spacetime_metric_prod);
        gkyl_free(spacetime_metric_der);
        gkyl_free(spacetime_christoffel);
        gkyl_free(spacetime_metric_cov_der);
      } else {
        bool in_excision_region;
        spacetime->excision_region_func(spacetime, 0.0, x, y, 0.0, &in_excision_region);

        TEST_CHECK((in_excision_region == true));
      }
    }
  }

  gkyl_gr_spacetime_release(spacetime);
}

void
test_gr_spacetime_brill_lindquist_ho()
{
  double mass1 = 0.5;
  double mass2 = 0.5;

  double pos_x1 = -3.0;
  double pos_y1 = 0.0;
  double pos_z1 = 0.0;

  double pos_x2 = 3.0;
  double pos_y2 = 0.0;
  double pos_z2 = 0.0;

  struct gkyl_gr_spacetime *spacetime = gkyl_gr_brill_lindquist_new(
    false, mass1, mass2, pos_x1, pos_y1, pos_z1, pos_x2, pos_y2, pos_z2
  );

  for (int x_ind = -10; x_ind < 11; x_ind++) {
    for (int y_ind = -10; y_ind < 11; y_ind++) {
      double x = 1.0 * x_ind;
      double y = 1.0 * y_ind;

      if (sqrt(((x - 3.0) * (x - 3.0)) + (y * y)) > 1.0 &&
          sqrt(((x + 3.0) * (x + 3.0)) + (y * y)) > 1.0) {
        double **spatial_metric = gkyl_malloc(sizeof(double *[3]));
        double **inv_spatial_metric = gkyl_malloc(sizeof(double *[3]));
        double **spatial_metric_prod = gkyl_malloc(sizeof(double *[3]));

        for (int i = 0; i < 3; i++) {
          spatial_metric[i] = gkyl_malloc(sizeof(double[3]));
          inv_spatial_metric[i] = gkyl_malloc(sizeof(double[3]));
          spatial_metric_prod[i] = gkyl_malloc(sizeof(double[3]));

          for (int j = 0; j < 3; j++) {
            spatial_metric_prod[i][j] = 0.0;
          }
        }

        double **spacetime_metric = gkyl_malloc(sizeof(double *[4]));
        double **inv_spacetime_metric = gkyl_malloc(sizeof(double *[4]));
        double **spacetime_metric_prod = gkyl_malloc(sizeof(double *[4]));

        for (int i = 0; i < 4; i++) {
          spacetime_metric[i] = gkyl_malloc(sizeof(double[4]));
          inv_spacetime_metric[i] = gkyl_malloc(sizeof(double[4]));
          spacetime_metric_prod[i] = gkyl_malloc(sizeof(double[4]));

          for (int j = 0; j < 4; j++) {
            spacetime_metric_prod[i][j] = 0.0;
          }
        }

        spacetime->spatial_metric_tensor_func(spacetime, 0.0, x, y, 0.0, &spatial_metric);
        spacetime->spacetime_metric_tensor_func(spacetime, 0.0, x, y, 0.0, &spacetime_metric);

        spacetime->spatial_inv_metric_tensor_func(spacetime, 0.0, x, y, 0.0, &inv_spatial_metric);
        spacetime->spacetime_inv_metric_tensor_func(
          spacetime, 0.0, x, y, 0.0, &inv_spacetime_metric
        );

        for (int i = 0; i < 3; i++) {
          for (int j = 0; j < 3; j++) {
            for (int k = 0; k < 3; k++) {
              spatial_metric_prod[i][j] += spatial_metric[i][k] * inv_spatial_metric[k][j];
            }

            if (i == j) {
              TEST_CHECK(gkyl_compare(spatial_metric_prod[i][j], 1.0, 1e-10));
            } else {
              TEST_CHECK(gkyl_compare(spatial_metric_prod[i][j], 0.0, 1e-10));
            }
          }
        }

        for (int i = 0; i < 4; i++) {
          for (int j = 0; j < 4; j++) {
            for (int k = 0; k < 4; k++) {
              spacetime_metric_prod[i][j] += spacetime_metric[i][k] * inv_spacetime_metric[k][j];
            }

            if (i == j) {
              TEST_CHECK(gkyl_compare(spacetime_metric_prod[i][j], 1.0, 1e-10));
            } else {
              TEST_CHECK(gkyl_compare(spacetime_metric_prod[i][j], 0.0, 1e-10));
            }
          }
        }

        double spatial_metric_det;
        double spacetime_metric_det;
        double lapse_function;

        spacetime->spatial_metric_det_func(spacetime, 0.0, x, y, 0.0, &spatial_metric_det);
        spacetime->spacetime_metric_det_func(spacetime, 0.0, x, y, 0.0, &spacetime_metric_det);
        spacetime->lapse_function_func(spacetime, 0.0, x, y, 0.0, &lapse_function);

        TEST_CHECK(gkyl_compare(
          sqrt(-spacetime_metric_det), lapse_function * sqrt(spatial_metric_det), 1e-10
        ));

        double ***spatial_metric_der = gkyl_malloc(sizeof(double **[3]));
        double ***spatial_christoffel = gkyl_malloc(sizeof(double **[3]));
        double ***spatial_metric_cov_der = gkyl_malloc(sizeof(double **[3]));

        for (int i = 0; i < 3; i++) {
          spatial_metric_der[i] = gkyl_malloc(sizeof(double *[3]));
          spatial_christoffel[i] = gkyl_malloc(sizeof(double *[3]));
          spatial_metric_cov_der[i] = gkyl_malloc(sizeof(double *[3]));

          for (int j = 0; j < 3; j++) {
            spatial_metric_der[i][j] = gkyl_malloc(sizeof(double[3]));
            spatial_christoffel[i][j] = gkyl_malloc(sizeof(double[3]));
            spatial_metric_cov_der[i][j] = gkyl_malloc(sizeof(double[3]));
          }
        }

        spacetime->spatial_metric_tensor_der_func(
          spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
          &spatial_metric_der
        );
        spacetime->spatial_christoffel_func(
          spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
          &spatial_christoffel
        );

        for (int i = 0; i < 3; i++) {
          for (int j = 0; j < 3; j++) {
            for (int k = 0; k < 3; k++) {
              spatial_metric_cov_der[i][j][k] = spatial_metric_der[i][j][k];

              for (int l = 0; l < 3; l++) {
                spatial_metric_cov_der[i][j][k] -=
                  spatial_christoffel[l][i][j] * spatial_metric[l][k];
                spatial_metric_cov_der[i][j][k] -=
                  spatial_christoffel[l][i][k] * spatial_metric[j][l];
              }

              TEST_CHECK(gkyl_compare(spatial_metric_cov_der[i][j][k], 0.0, 1e-6));
            }
          }
        }

        double ***spacetime_metric_der = gkyl_malloc(sizeof(double **[4]));
        double ***spacetime_christoffel = gkyl_malloc(sizeof(double **[4]));
        double ***spacetime_metric_cov_der = gkyl_malloc(sizeof(double **[4]));

        for (int i = 0; i < 4; i++) {
          spacetime_metric_der[i] = gkyl_malloc(sizeof(double *[4]));
          spacetime_christoffel[i] = gkyl_malloc(sizeof(double *[4]));
          spacetime_metric_cov_der[i] = gkyl_malloc(sizeof(double *[4]));

          for (int j = 0; j < 4; j++) {
            spacetime_metric_der[i][j] = gkyl_malloc(sizeof(double[4]));
            spacetime_christoffel[i][j] = gkyl_malloc(sizeof(double[4]));
            spacetime_metric_cov_der[i][j] = gkyl_malloc(sizeof(double[4]));
          }
        }

        spacetime->spacetime_metric_tensor_der_func(
          spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
          pow(10.0, -6.0), &spacetime_metric_der
        );
        spacetime->spacetime_christoffel_func(
          spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
          pow(10.0, -6.0), &spacetime_christoffel
        );

        for (int i = 0; i < 4; i++) {
          for (int j = 0; j < 4; j++) {
            for (int k = 0; k < 4; k++) {
              spacetime_metric_cov_der[i][j][k] = spacetime_metric_der[i][j][k];

              for (int l = 0; l < 4; l++) {
                spacetime_metric_cov_der[i][j][k] -=
                  spacetime_christoffel[l][i][j] * spacetime_metric[l][k];
                spacetime_metric_cov_der[i][j][k] -=
                  spacetime_christoffel[l][i][k] * spacetime_metric[j][l];
              }

              TEST_CHECK(gkyl_compare(spacetime_metric_cov_der[i][j][k], 0.0, 1e-6));
            }
          }
        }

        double **shift_vector_der = gkyl_malloc(sizeof(double *[3]));
        double **extrinsic_curvature = gkyl_malloc(sizeof(double *[3]));
        double **shift_vector_cov_der = gkyl_malloc(sizeof(double *[3]));
        double **shift_covector_cov_der = gkyl_malloc(sizeof(double *[3]));

        for (int i = 0; i < 3; i++) {
          shift_vector_der[i] = gkyl_malloc(sizeof(double[3]));
          extrinsic_curvature[i] = gkyl_malloc(sizeof(double[3]));
          shift_vector_cov_der[i] = gkyl_malloc(sizeof(double[3]));
          shift_covector_cov_der[i] = gkyl_malloc(sizeof(double[3]));

          for (int j = 0; j < 3; j++) {
            shift_covector_cov_der[i][j] = 0.0;
          }
        }

        spacetime->shift_vector_der_func(
          spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
          &shift_vector_der
        );
        spacetime->extrinsic_curvature_tensor_func(
          spacetime, 0.0, x, y, 0.0, pow(10.0, -6.0), pow(10.0, -6.0), pow(10.0, -6.0),
          &extrinsic_curvature
        );

        double *shift_vector = gkyl_malloc(sizeof(double[3]));
        spacetime->shift_vector_func(spacetime, 0.0, x, y, 0.0, &shift_vector);

        for (int i = 0; i < 3; i++) {
          for (int j = 0; j < 3; j++) {
            shift_vector_cov_der[i][j] = shift_vector_der[i][j];

            for (int k = 0; k < 3; k++) {
              shift_vector_cov_der[i][j] += spatial_christoffel[j][i][k] * shift_vector[k];
            }
          }
        }

        for (int i = 0; i < 3; i++) {
          for (int j = 0; j < 3; j++) {
            for (int k = 0; k < 3; k++) {
              shift_covector_cov_der[i][j] += spatial_metric[j][k] * shift_vector_cov_der[i][k];
            }
          }
        }

        for (int i = 0; i < 3; i++) {
          for (int j = 0; j < 3; j++) {
            TEST_CHECK(gkyl_compare(
              2.0 * lapse_function * extrinsic_curvature[i][j],
              -(shift_covector_cov_der[j][i] + shift_covector_cov_der[i][j]), 1e-6
            ));
          }
        }

        bool in_excision_region;
        spacetime->excision_region_func(spacetime, 0.0, x, y, 0.0, &in_excision_region);

        TEST_CHECK((in_excision_region == false));

        for (int i = 0; i < 3; i++) {
          gkyl_free(spatial_metric[i]);
          gkyl_free(inv_spatial_metric[i]);
          gkyl_free(spatial_metric_prod[i]);
          gkyl_free(shift_vector_der[i]);
          gkyl_free(extrinsic_curvature[i]);
          gkyl_free(shift_vector_cov_der[i]);
          gkyl_free(shift_covector_cov_der[i]);

          for (int j = 0; j < 3; j++) {
            gkyl_free(spatial_metric_der[i][j]);
            gkyl_free(spatial_christoffel[i][j]);
            gkyl_free(spatial_metric_cov_der[i][j]);
          }
          gkyl_free(spatial_metric_der[i]);
          gkyl_free(spatial_christoffel[i]);
          gkyl_free(spatial_metric_cov_der[i]);
        }
        gkyl_free(spatial_metric);
        gkyl_free(inv_spatial_metric);
        gkyl_free(spatial_metric_prod);
        gkyl_free(spatial_metric_der);
        gkyl_free(spatial_christoffel);
        gkyl_free(spatial_metric_cov_der);
        gkyl_free(shift_vector_der);
        gkyl_free(extrinsic_curvature);
        gkyl_free(shift_vector_cov_der);
        gkyl_free(shift_covector_cov_der);
        gkyl_free(shift_vector);

        for (int i = 0; i < 4; i++) {
          gkyl_free(spacetime_metric[i]);
          gkyl_free(inv_spacetime_metric[i]);
          gkyl_free(spacetime_metric_prod[i]);

          for (int j = 0; j < 4; j++) {
            gkyl_free(spacetime_metric_der[i][j]);
            gkyl_free(spacetime_christoffel[i][j]);
            gkyl_free(spacetime_metric_cov_der[i][j]);
          }
          gkyl_free(spacetime_metric_der[i]);
          gkyl_free(spacetime_christoffel[i]);
          gkyl_free(spacetime_metric_cov_der[i]);
        }
        gkyl_free(spacetime_metric);
        gkyl_free(inv_spacetime_metric);
        gkyl_free(spacetime_metric_prod);
        gkyl_free(spacetime_metric_der);
        gkyl_free(spacetime_christoffel);
        gkyl_free(spacetime_metric_cov_der);
      } else {
        // The hole centres lie inside the horizons (coordinate radius about 0.23), the points
        // at distance 1 outside.
        bool in_excision_region;
        spacetime->excision_region_func(spacetime, 0.0, x, y, 0.0, &in_excision_region);

        double r_min =
          fmin(sqrt(((x - 3.0) * (x - 3.0)) + (y * y)), sqrt(((x + 3.0) * (x + 3.0)) + (y * y)));
        TEST_CHECK((in_excision_region == (r_min < 0.5)));
      }
    }
  }

  gkyl_gr_spacetime_release(spacetime);
}

// Brill-Lindquist data with one massless hole: the isotropic Schwarzschild slice of the other,
// against the isotropic black hole object without spin (lapse, spatial and spacetime metric,
// excision region by default the interior of the horizon r = M / 2), inside and outside it.
void
test_gr_spacetime_brill_lindquist_one_hole_ho()
{
  double mass = 0.5;
  double pos_x = 0.1, pos_y = -0.2, pos_z = 0.05;

  struct gkyl_gr_spacetime *brill_lindquist =
    gkyl_gr_brill_lindquist_new(false, mass, 0.0, pos_x, pos_y, pos_z, 6.0, 0.0, 0.0);
  struct gkyl_gr_spacetime *isotropic =
    gkyl_gr_blackhole_isotropic_new(false, mass, 0.0, pos_x, pos_y, pos_z);

  for (int x_ind = -6; x_ind < 7; x_ind++) {
    for (int y_ind = -6; y_ind < 7; y_ind++) {
      for (int z_ind = -6; z_ind < 7; z_ind++) {
        double x = 0.3 * x_ind, y = 0.3 * y_ind, z = 0.3 * z_ind;

        double lapse_bl, lapse_iso;
        brill_lindquist->lapse_function_func(brill_lindquist, 0.0, x, y, z, &lapse_bl);
        isotropic->lapse_function_func(isotropic, 0.0, x, y, z, &lapse_iso);
        TEST_CHECK(gkyl_compare(lapse_bl, lapse_iso, 1e-12));

        bool excised_bl, excised_iso;
        brill_lindquist->excision_region_func(brill_lindquist, 0.0, x, y, z, &excised_bl);
        isotropic->excision_region_func(isotropic, 0.0, x, y, z, &excised_iso);
        TEST_CHECK(excised_bl == excised_iso);

        double gam_bl[3][3], gam_iso[3][3];
        double *gam_bl_rows[3] = {gam_bl[0], gam_bl[1], gam_bl[2]};
        double *gam_iso_rows[3] = {gam_iso[0], gam_iso[1], gam_iso[2]};
        double **gam_bl_ptr = gam_bl_rows, **gam_iso_ptr = gam_iso_rows;
        brill_lindquist->spatial_metric_tensor_func(brill_lindquist, 0.0, x, y, z, &gam_bl_ptr);
        isotropic->spatial_metric_tensor_func(isotropic, 0.0, x, y, z, &gam_iso_ptr);

        double g_bl[4][4], g_iso[4][4];
        double *g_bl_rows[4] = {g_bl[0], g_bl[1], g_bl[2], g_bl[3]};
        double *g_iso_rows[4] = {g_iso[0], g_iso[1], g_iso[2], g_iso[3]};
        double **g_bl_ptr = g_bl_rows, **g_iso_ptr = g_iso_rows;
        brill_lindquist->spacetime_metric_tensor_func(brill_lindquist, 0.0, x, y, z, &g_bl_ptr);
        isotropic->spacetime_metric_tensor_func(isotropic, 0.0, x, y, z, &g_iso_ptr);

        for (int i = 0; i < 3; i++) {
          for (int j = 0; j < 3; j++) {
            TEST_CHECK(gkyl_compare(gam_bl[i][j], gam_iso[i][j], 1e-12));
          }
        }
        for (int i = 0; i < 4; i++) {
          for (int j = 0; j < 4; j++) {
            TEST_CHECK(gkyl_compare(g_bl[i][j], g_iso[i][j], 1e-12));
          }
        }
      }
    }
  }

  gkyl_gr_spacetime_release(brill_lindquist);
  gkyl_gr_spacetime_release(isotropic);
}

// Excision region of a Kerr black hole: the interior of the outer horizon in the Kerr-Schild
// radius r, with X^2 + Y^2 = r^2 + a^2 in the equatorial plane and r = |Z| on the axis.
void
test_gr_spacetime_kerr_excision_ho()
{
  double mass = 1.3, spin = 0.999;
  double mspin = mass * spin;
  double rad_horizon = mass * (1.0 + sqrt(1.0 - spin * spin));
  double rho_horizon = sqrt(rad_horizon * rad_horizon + mspin * mspin);
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, mass, spin, 0.2, -0.1, 0.3);

  bool exc;
  // Equatorial plane, on either side of the horizon, in two directions.
  spacetime->excision_region_func(spacetime, 0.0, 0.2 + 0.999 * rho_horizon, -0.1, 0.3, &exc);
  TEST_CHECK(exc);
  spacetime->excision_region_func(spacetime, 0.0, 0.2 + 1.001 * rho_horizon, -0.1, 0.3, &exc);
  TEST_CHECK(!exc);
  double dir = sqrt(0.5);
  spacetime->excision_region_func(
    spacetime, 0.0, 0.2 - 0.999 * rho_horizon * dir, -0.1 + 0.999 * rho_horizon * dir, 0.3, &exc
  );
  TEST_CHECK(exc);
  spacetime->excision_region_func(
    spacetime, 0.0, 0.2 - 1.001 * rho_horizon * dir, -0.1 + 1.001 * rho_horizon * dir, 0.3, &exc
  );
  TEST_CHECK(!exc);
  // A point of the equatorial plane outside the coordinate ball of radius r+ and inside the
  // horizon.
  TEST_CHECK(1.05 * rad_horizon < rho_horizon);
  spacetime->excision_region_func(spacetime, 0.0, 0.2 + 1.05 * rad_horizon, -0.1, 0.3, &exc);
  TEST_CHECK(exc);
  // Axis.
  spacetime->excision_region_func(spacetime, 0.0, 0.2, -0.1, 0.3 + 0.999 * rad_horizon, &exc);
  TEST_CHECK(exc);
  spacetime->excision_region_func(spacetime, 0.0, 0.2, -0.1, 0.3 - 1.001 * rad_horizon, &exc);
  TEST_CHECK(!exc);

  gkyl_gr_spacetime_release(spacetime);

  // Without spin the region is the ball of radius 2 M.
  spacetime = gkyl_gr_blackhole_new(false, mass, 0.0, 0.0, 0.0, 0.0);
  spacetime->excision_region_func(spacetime, 0.0, 1.2 * mass, -1.2 * mass, 1.0 * mass, &exc);
  TEST_CHECK(exc);
  spacetime->excision_region_func(spacetime, 0.0, 1.2 * mass, -1.2 * mass, 1.1 * mass, &exc);
  TEST_CHECK(!exc);
  gkyl_gr_spacetime_release(spacetime);
}

// The functions the spacetime objects share: inverse metrics, determinants, conformal factors
// and the extrinsic curvature from the shift, checked through the function pointers of each object.
static void
check_gr_spacetime_generic(struct gkyl_gr_spacetime *spacetime, bool static_no_shift)
{
  double points[3][3] = {{3.1, 0.4, 0.7}, {-2.3, 4.1, 1.9}, {0.9, 3.3, -4.2}};
  double spacing = 1.0e-5;

  double metric[3][3], inv[3][3], metric4[4][4], inv4[4][4], extrinsic[3][3], shift[3];
  double *metric_rows[3], *inv_rows[3], *metric4_rows[4], *inv4_rows[4], *extrinsic_rows[3];
  for (int i = 0; i < 3; i++) {
    metric_rows[i] = metric[i];
    inv_rows[i] = inv[i];
    extrinsic_rows[i] = extrinsic[i];
  }
  for (int i = 0; i < 4; i++) {
    metric4_rows[i] = metric4[i];
    inv4_rows[i] = inv4[i];
  }
  double **metric_ptr = metric_rows, **inv_ptr = inv_rows, **extrinsic_ptr = extrinsic_rows;
  double **metric4_ptr = metric4_rows, **inv4_ptr = inv4_rows, *shift_ptr = shift;

  for (int p = 0; p < 3; p++) {
    double x = points[p][0], y = points[p][1], z = points[p][2];
    double lapse, det, det4, conformal, bssn_conformal;

    spacetime->spatial_metric_tensor_func(spacetime, 0.0, x, y, z, &metric_ptr);
    spacetime->spatial_inv_metric_tensor_func(spacetime, 0.0, x, y, z, &inv_ptr);
    spacetime->spacetime_metric_tensor_func(spacetime, 0.0, x, y, z, &metric4_ptr);
    spacetime->spacetime_inv_metric_tensor_func(spacetime, 0.0, x, y, z, &inv4_ptr);
    spacetime->lapse_function_func(spacetime, 0.0, x, y, z, &lapse);
    spacetime->shift_vector_func(spacetime, 0.0, x, y, z, &shift_ptr);
    spacetime->spatial_metric_det_func(spacetime, 0.0, x, y, z, &det);
    spacetime->spacetime_metric_det_func(spacetime, 0.0, x, y, z, &det4);
    spacetime->conformal_factor_func(spacetime, 0.0, x, y, z, &conformal);
    spacetime->bssn_conformal_factor_func(spacetime, 0.0, x, y, z, &bssn_conformal);
    spacetime->extrinsic_curvature_tensor_func(
      spacetime, 0.0, x, y, z, spacing, spacing, spacing, &extrinsic_ptr
    );

    for (int i = 0; i < 3; i++) {
      for (int j = 0; j < 3; j++) {
        double prod = 0.0;
        for (int k = 0; k < 3; k++) {
          prod += inv[i][k] * metric[k][j];
        }
        TEST_CHECK(gkyl_compare(prod, i == j ? 1.0 : 0.0, 1.0e-13));
      }
    }
    for (int i = 0; i < 4; i++) {
      for (int j = 0; j < 4; j++) {
        double prod = 0.0;
        for (int k = 0; k < 4; k++) {
          prod += inv4[i][k] * metric4[k][j];
        }
        TEST_CHECK(gkyl_compare(prod, i == j ? 1.0 : 0.0, 1.0e-13));
      }
    }

    // det(gamma) against the product of the pivots of the elimination without pivoting.
    double pivot1 = metric[1][1] - metric[1][0] * metric[0][1] / metric[0][0];
    double pivot2 = metric[2][2] - metric[2][0] * metric[0][2] / metric[0][0] -
                    (metric[2][1] - metric[2][0] * metric[0][1] / metric[0][0]) *
                      (metric[1][2] - metric[1][0] * metric[0][2] / metric[0][0]) / pivot1;
    TEST_CHECK(gkyl_compare(det, metric[0][0] * pivot1 * pivot2, 1.0e-13));
    TEST_CHECK(gkyl_compare(det4, -lapse * lapse * det, 1.0e-14));
    TEST_CHECK(gkyl_compare(pow(conformal, 12.0), det, 1.0e-13));
    TEST_CHECK(gkyl_compare(bssn_conformal * conformal * conformal, 1.0, 1.0e-14));

    // The extrinsic curvature of the function pointers has the sign opposite to
    // gkyl_gr_metric_point_extrinsic_curvature.
    struct gkyl_gr_metric_point metric_point;
    double extrinsic_york[3][3];
    spacetime->metric_point_func(spacetime, 0.0, x, y, z, &metric_point);
    gkyl_gr_metric_point_extrinsic_curvature(&metric_point, extrinsic_york);
    for (int i = 0; i < 3; i++) {
      for (int j = 0; j < 3; j++) {
        TEST_CHECK(fabs(extrinsic[i][j] + extrinsic_york[i][j]) < 1.0e-8);
        if (static_no_shift) {
          TEST_CHECK(extrinsic[i][j] == 0.0);
        }
      }
      if (static_no_shift) {
        TEST_CHECK(shift[i] == 0.0);
      }
    }
  }

  gkyl_gr_spacetime_release(spacetime);
}

void
test_gr_spacetime_generic_ho()
{
  check_gr_spacetime_generic(gkyl_gr_blackhole_new(false, 1.0, 0.9, 0.1, -0.2, 0.05), false);
  check_gr_spacetime_generic(gkyl_gr_boyer_lindquist_new(false, 1.0, 0.0, 0.1, -0.2, 0.05), true);
  check_gr_spacetime_generic(gkyl_gr_boyer_lindquist_new(false, 1.0, 0.9, 0.1, -0.2, 0.05), false);
  check_gr_spacetime_generic(
    gkyl_gr_blackhole_isotropic_new(false, 1.0, 0.0, 0.1, -0.2, 0.05), true
  );
  check_gr_spacetime_generic(
    gkyl_gr_blackhole_isotropic_new(false, 1.0, 0.9, 0.1, -0.2, 0.05), false
  );
  check_gr_spacetime_generic(gkyl_gr_blackhole_trumpet_new(false, 1.0, 0.1, -0.2, 0.05), false);
  check_gr_spacetime_generic(
    gkyl_gr_brill_lindquist_new(false, 0.5, 0.7, -1.0, 0.0, 0.0, 1.0, 0.2, 0.0), true
  );
  check_gr_spacetime_generic(
    gkyl_gr_neutronstar_new(false, 1.0, 0.3, -0.2, -0.05, 0.02, 0.1, -0.2, 0.05), false
  );
}

// The spacetime metric of a hole in the coordinates of its object against the Kerr metric in
// ingoing Kerr coordinates at the (r, theta) of the hole point, taken to those coordinates with
// the derivatives of the hole point: g_nu lambda = jac[mu][nu] jac[kappa][lambda] g_mu kappa. The
// generator of the rotations against that of the phi of the Jacobian, jac[3][i + 1] rot[i] = 1.
static void
check_gr_spacetime_hole_point(struct gkyl_gr_spacetime *spacetime, double mass, double mspin)
{
  double pos[3] = {0.1, -0.2, 0.05};
  double points[4][3] = {{3.1, 0.4, 0.7}, {-2.3, 4.1, 1.9}, {0.9, 3.3, -4.2}, {-6.0, -7.5, 0.3}};

  double metric4[4][4];
  double *metric4_rows[4] = {metric4[0], metric4[1], metric4[2], metric4[3]};
  double **metric4_ptr = metric4_rows;

  for (int p = 0; p < 4; p++) {
    double x = pos[0] + points[p][0], y = pos[1] + points[p][1], z = pos[2] + points[p][2];
    struct gkyl_gr_hole_point hole_point;
    gkyl_gr_spacetime_hole_point(spacetime, 0.0, x, y, z, &hole_point);
    spacetime->spacetime_metric_tensor_func(spacetime, 0.0, x, y, z, &metric4_ptr);
    TEST_CHECK(hole_point.mass == mass);
    TEST_CHECK(hole_point.mspin == mspin);

    double rad = hole_point.rad, sin_sq = sin(hole_point.theta) * sin(hole_point.theta);
    double sum = rad * rad + mspin * mspin, sigma = sum - mspin * mspin * sin_sq;
    double delta = sum - 2.0 * mass * rad, area = sum * sum - mspin * mspin * delta * sin_sq;
    double kerr[4][4] = {{0.0}};
    kerr[0][0] = -(1.0 - 2.0 * mass * rad / sigma);
    kerr[0][1] = kerr[1][0] = 2.0 * mass * rad / sigma;
    kerr[0][3] = kerr[3][0] = -2.0 * mass * mspin * rad * sin_sq / sigma;
    kerr[1][1] = 1.0 + 2.0 * mass * rad / sigma;
    kerr[1][3] = kerr[3][1] = -mspin * sin_sq * (1.0 + 2.0 * mass * rad / sigma);
    kerr[2][2] = sigma;
    kerr[3][3] = area * sin_sq / sigma;

    for (int i = 0; i < 4; i++) {
      for (int j = 0; j < 4; j++) {
        double sum_kerr = 0.0;
        for (int k = 0; k < 4; k++) {
          for (int l = 0; l < 4; l++) {
            sum_kerr += hole_point.jac[k][i] * hole_point.jac[l][j] * kerr[k][l];
          }
        }
        TEST_CHECK(fabs(metric4[i][j] - sum_kerr) < 1.0e-13);
        TEST_MSG("g[%d][%d] = %.16e, from ingoing Kerr %.16e", i, j, metric4[i][j], sum_kerr);
      }
    }

    double turn = 0.0, climb = 0.0, tilt = 0.0;
    for (int i = 0; i < 3; i++) {
      climb += hole_point.jac[1][i + 1] * hole_point.rot[i];
      tilt += hole_point.jac[2][i + 1] * hole_point.rot[i];
      turn += hole_point.jac[3][i + 1] * hole_point.rot[i];
    }
    TEST_CHECK(fabs(turn - 1.0) < 1.0e-14 && fabs(climb) < 1.0e-14 && fabs(tilt) < 1.0e-14);
  }

  gkyl_gr_spacetime_release(spacetime);
}

void
test_gr_spacetime_hole_point_ho()
{
  double mass = 1.0, spins[3] = {0.0, 0.6, -0.9};
  for (int s = 0; s < 3; s++) {
    double mspin = mass * spins[s];
    check_gr_spacetime_hole_point(
      gkyl_gr_blackhole_new(false, mass, spins[s], 0.1, -0.2, 0.05), mass, mspin
    );
    check_gr_spacetime_hole_point(
      gkyl_gr_boyer_lindquist_new(false, mass, spins[s], 0.1, -0.2, 0.05), mass, mspin
    );
    check_gr_spacetime_hole_point(
      gkyl_gr_blackhole_isotropic_new(false, mass, spins[s], 0.1, -0.2, 0.05), mass, mspin
    );
  }
  check_gr_spacetime_hole_point(
    gkyl_gr_blackhole_trumpet_new(false, mass, 0.1, -0.2, 0.05), mass, 0.0
  );

  // Spacetimes other than one stationary hole have no hole point.
  struct gkyl_gr_spacetime *others[3] = {
    gkyl_gr_minkowski_new(false),
    gkyl_gr_brill_lindquist_new(false, 0.5, 0.7, -1.0, 0.0, 0.0, 1.0, 0.2, 0.0),
    gkyl_gr_neutronstar_new(false, 1.0, 0.3, -0.2, -0.05, 0.02, 0.1, -0.2, 0.05)
  };
  for (int n = 0; n < 3; n++) {
    TEST_CHECK(others[n]->hole_point_func == 0);
    gkyl_gr_spacetime_release(others[n]);
  }
}

TEST_LIST = {
  {"gr_spacetime_minkowski_ho", test_gr_spacetime_minkowski_ho},
  {"gr_spacetime_schwarzschild_ho", test_gr_spacetime_schwarzschild_ho},
  {"gr_spacetime_kerr_ho", test_gr_spacetime_kerr_ho},
  {"gr_spacetime_kerr_excision_ho", test_gr_spacetime_kerr_excision_ho},
  {"gr_spacetime_neutronstar_static_ho", test_gr_spacetime_neutronstar_static_ho},
  {"gr_spacetime_neutronstar_spinning_ho", test_gr_spacetime_neutronstar_spinning_ho},
  {"gr_spacetime_brill_lindquist_ho", test_gr_spacetime_brill_lindquist_ho},
  {"gr_spacetime_brill_lindquist_one_hole_ho", test_gr_spacetime_brill_lindquist_one_hole_ho},
  {"gr_spacetime_generic_ho", test_gr_spacetime_generic_ho},
  {"gr_spacetime_hole_point_ho", test_gr_spacetime_hole_point_ho},
  {NULL, NULL}
};