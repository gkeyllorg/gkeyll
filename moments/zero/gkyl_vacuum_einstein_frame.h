#pragma once

#include <math.h>
#include <stdbool.h>

#include <gkyl_gr_spacetime.h>
#include <gkyl_util.h>

// The vacuum Einstein equations in the first-order Bona-Masso form at one face, in the local
// coordinate frame of the face (normal first, gkyl_vacuum_einstein_frame_rot_to_local). The state
// has 64 components, [gamma_ij (0-8), alpha (9), K_ij (10-18), D_kij (19 + 9 k + 3 i + j), A_k
// (46-48), V_i (49-51), beta^i (52-54), B_k^i (55 + 3 k + i)]: the spatial metric, the lapse, the
// extrinsic curvature in York's sign, half the derivatives of the metric, the derivatives of the
// logarithm of the lapse, the auxiliary vector, the shift and half the derivatives of the shift.
// The metric, the lapse and the shift have no flux, nor has B_k^i under the held shift: the metric,
// the lapse and, under the Gamma-driver, the shift are advected along the shift, beta^k d_k, by
// the waves (gkyl_vacuum_einstein_frame_face_fluxes), and the held shift and B_k^i under it do not
// change. The flux through the face is the flux along the first coordinate. The Riemann solvers
// split the jump of two states into waves that move with their speeds; the fluctuations are the
// waves times the negative (amdq) or positive (apdq) parts of their speeds. A state whose lapse is
// below the excision threshold, or zero, is excised: it has no flux, and a face with an excised
// state carries no waves.
//
// Under the Z4 evolution (GKYL_Z4_EVOLUTION, Bona et al. (2003), Phys. Rev. D 67, 104005) the state
// has a 65th component, Theta (64), the normal component of the Z4 vector, and V_i stands for
// D_ir^r - D^r_ri - Z_i: the flux of K is that of the Ricci evolution, the slicing condition takes
// tr K - 2 Theta, the flux of V_x gains alpha Theta, and Theta has the flux
// alpha gamma^xk V_k - beta^x Theta.

// Parameters of the system that enter the flux, the speeds and the Riemann solvers.
struct gkyl_vacuum_einstein_frame_par {
  double excision_threshold; // Excision threshold (lapse).
  enum gkyl_spacetime_slicing spacetime_slicing; // Spacetime slicing condition.
  enum gkyl_spacetime_evolution spacetime_evolution; // Spacetime evolution system.
  enum gkyl_spacetime_shift_condition shift_condition; // Shift condition.
  double shift_driver_c; // Square of the ratio of the shift speed to the gauge speed.
  double shift_driver_eta; // Damping rate of the shift in the Gamma-driver.
  double z4_kappa1; // Damping rate kappa_1 of the Z4 constraints (source only).
  double z4_kappa2; // Damping parameter kappa_2 of Theta (source only).
  bool z4_kappa1_over_lapse; // Whether kappa_1 / alpha takes the place of kappa_1 (source only).
};

// Largest number of components of a state (65 under the Z4 evolution).
#define GKYL_VACUUM_EINSTEIN_FRAME_MAX_EQN 65

/**
 * Number of components of a state: 65 under the Z4 evolution (Theta at 64), 64 otherwise.
 *
 * @param par Parameters of the system.
 * @return Number of components.
 */
GKYL_CU_DH static inline int
gkyl_vacuum_einstein_frame_num_equations(const struct gkyl_vacuum_einstein_frame_par *par)
{
  return par->spacetime_evolution == GKYL_Z4_EVOLUTION ? 65 : 64;
}

/**
 * Coefficient mu = c f(alpha) alpha^2 of the contracted Christoffel symbol in the Gamma-driver, f
 * the slicing function (0 geodesic, 1 harmonic, 2 / alpha 1+log), so that the shift speed
 * sqrt(mu gamma^nn) is sqrt(c) times the gauge speed alpha sqrt(f gamma^nn).
 *
 * @param shift_driver_c Square of the ratio of the shift speed to the gauge speed.
 * @param spacetime_slicing Spacetime slicing condition.
 * @param lapse Lapse function.
 * @return Coefficient mu of the Gamma-driver.
 */
GKYL_CU_DH static inline double
gkyl_vacuum_einstein_frame_gamma_driver_mu(
  double shift_driver_c, enum gkyl_spacetime_slicing spacetime_slicing, double lapse
)
{
  double slicing_func_lapse_sq = 0.0;
  if (spacetime_slicing == GKYL_GEODESIC_SLICING) {
    slicing_func_lapse_sq = 0.0;
  } else if (spacetime_slicing == GKYL_HARMONIC_SLICING) {
    slicing_func_lapse_sq = lapse * lapse;
  } else if (spacetime_slicing == GKYL_1PLUSLOG_SLICING) {
    slicing_func_lapse_sq = 2.0 * lapse;
  }

  return shift_driver_c * slicing_func_lapse_sq;
}

/**
 * Is the state excised? A cell is excised where its lapse is below the excision threshold, and,
 * whatever the threshold, where it holds the zero state (lapse zero) that the initial data and the
 * source step leave in the cells they excise.
 *
 * @param excision_threshold Excision threshold (lapse).
 * @param q Conserved variable vector.
 * @return Whether the state is excised.
 */
GKYL_CU_DH static inline bool
gkyl_vacuum_einstein_frame_is_excised(double excision_threshold, const double q[64])
{
  return (q[9] < excision_threshold) || (q[9] == 0.0);
}

/**
 * Compute inverse spatial metric tensor (in contravariant component form) given the conserved variables.
 *
 * @param q Conserved variable vector.
 * @param inv_spatial_metric Inverse spatial metric tensor (output).
 */
GKYL_CU_DH static inline void
gkyl_vacuum_einstein_frame_inv_spatial_metric(const double q[64], double inv_spatial_metric[3][3])
{
  double spatial_metric[3][3];
  spatial_metric[0][0] = q[0];
  spatial_metric[0][1] = q[1];
  spatial_metric[0][2] = q[2];
  spatial_metric[1][0] = q[3];
  spatial_metric[1][1] = q[4];
  spatial_metric[1][2] = q[5];
  spatial_metric[2][0] = q[6];
  spatial_metric[2][1] = q[7];
  spatial_metric[2][2] = q[8];

  double spatial_det = (spatial_metric[0][0] * ((spatial_metric[1][1] * spatial_metric[2][2]) -
                                                (spatial_metric[2][1] * spatial_metric[1][2]))) -
                       (spatial_metric[0][1] * ((spatial_metric[1][0] * spatial_metric[2][2]) -
                                                (spatial_metric[1][2] * spatial_metric[2][0]))) +
                       (spatial_metric[0][2] * ((spatial_metric[1][0] * spatial_metric[2][1]) -
                                                (spatial_metric[1][1] * spatial_metric[2][0])));

  double trace = 0.0;
  for (int i = 0; i < 3; i++) {
    trace += spatial_metric[i][i];
  }

  double spatial_metric_sq[3][3];
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      spatial_metric_sq[i][j] = 0.0;
    }
  }

  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      for (int k = 0; k < 3; k++) {
        spatial_metric_sq[i][j] += spatial_metric[i][k] * spatial_metric[k][j];
      }
    }
  }

  double sq_trace = 0.0;
  for (int i = 0; i < 3; i++) {
    sq_trace += spatial_metric_sq[i][i];
  }

  double euclidean_metric[3][3];
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      if (i == j) {
        euclidean_metric[i][j] = 1.0;
      } else {
        euclidean_metric[i][j] = 0.0;
      }
    }
  }

  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      inv_spatial_metric[i][j] =
        (1.0 / spatial_det) * ((0.5 * ((trace * trace) - sq_trace) * euclidean_metric[i][j]) -
                               (trace * spatial_metric[i][j]) + spatial_metric_sq[i][j]);
    }
  }
}

/**
 * Compute the rate of the shift under the integrated Gamma-driver without its advection:
 * mu G^i - eta beta^i, with G^i = gamma^il (gamma^jk D_ljk - 2 V_l) the contracted Christoffel
 * symbol of the spatial metric written with the auxiliary vector and mu = c f(alpha) alpha^2
 * (gkyl_vacuum_einstein_gamma_driver_mu).
 *
 * @param shift_driver_c Square of the ratio of the shift speed to the gauge speed.
 * @param shift_driver_eta Damping rate of the shift.
 * @param spacetime_slicing Spacetime slicing condition.
 * @param q Conserved variable vector.
 * @param inv_spatial_metric Inverse spatial metric tensor of q.
 * @param rate Rate of the shift without its advection (output).
 */
GKYL_CU_DH static inline void
gkyl_vacuum_einstein_frame_gamma_driver_rate(
  double shift_driver_c, double shift_driver_eta, enum gkyl_spacetime_slicing spacetime_slicing,
  const double q[64], const double inv_spatial_metric[3][3], double rate[3]
)
{
  double shift_driver_mu =
    gkyl_vacuum_einstein_frame_gamma_driver_mu(shift_driver_c, spacetime_slicing, q[9]);

  // Contracted Christoffel symbol with a lowered index, G_l = gamma^jk D_ljk - 2 V_l.
  double christoffel_contr_lowered[3];
  for (int l = 0; l < 3; l++) {
    christoffel_contr_lowered[l] = -2.0 * q[49 + l];

    for (int j = 0; j < 3; j++) {
      for (int k = 0; k < 3; k++) {
        christoffel_contr_lowered[l] += inv_spatial_metric[j][k] * q[19 + (9 * l) + (3 * j) + k];
      }
    }
  }

  for (int i = 0; i < 3; i++) {
    double christoffel_contr = 0.0;
    for (int l = 0; l < 3; l++) {
      christoffel_contr += inv_spatial_metric[i][l] * christoffel_contr_lowered[l];
    }

    rate[i] = (shift_driver_mu * christoffel_contr) - (shift_driver_eta * q[52 + i]);
  }
}

/**
 * Compute flux vector. Assumes rotation to local coordinate system.
 *
 * @param par Parameters of the system.
 * @param q Conserved variable vector.
 * @param flux Flux vector along the first coordinate (output).
 */
GKYL_CU_DH static inline void
gkyl_vacuum_einstein_frame_flux(
  const struct gkyl_vacuum_einstein_frame_par *par, const double *q, double *flux
)
{
  double excision_threshold = par->excision_threshold;
  enum gkyl_spacetime_slicing spacetime_slicing = par->spacetime_slicing;
  enum gkyl_spacetime_evolution spacetime_evolution = par->spacetime_evolution;
  enum gkyl_spacetime_shift_condition shift_condition = par->shift_condition;
  double shift_driver_c = par->shift_driver_c;
  double shift_driver_eta = par->shift_driver_eta;
  bool is_z4 = spacetime_evolution == GKYL_Z4_EVOLUTION;
  int meqn = gkyl_vacuum_einstein_frame_num_equations(par);

  double spatial_metric[3][3];
  spatial_metric[0][0] = q[0];
  spatial_metric[0][1] = q[1];
  spatial_metric[0][2] = q[2];
  spatial_metric[1][0] = q[3];
  spatial_metric[1][1] = q[4];
  spatial_metric[1][2] = q[5];
  spatial_metric[2][0] = q[6];
  spatial_metric[2][1] = q[7];
  spatial_metric[2][2] = q[8];

  double lapse = q[9];

  double extrinsic_curvature[3][3];
  extrinsic_curvature[0][0] = q[10];
  extrinsic_curvature[0][1] = q[11];
  extrinsic_curvature[0][2] = q[12];
  extrinsic_curvature[1][0] = q[13];
  extrinsic_curvature[1][1] = q[14];
  extrinsic_curvature[1][2] = q[15];
  extrinsic_curvature[2][0] = q[16];
  extrinsic_curvature[2][1] = q[17];
  extrinsic_curvature[2][2] = q[18];

  double spatial_metric_der[3][3][3];
  spatial_metric_der[0][0][0] = q[19];
  spatial_metric_der[0][0][1] = q[20];
  spatial_metric_der[0][0][2] = q[21];
  spatial_metric_der[0][1][0] = q[22];
  spatial_metric_der[0][1][1] = q[23];
  spatial_metric_der[0][1][2] = q[24];
  spatial_metric_der[0][2][0] = q[25];
  spatial_metric_der[0][2][1] = q[26];
  spatial_metric_der[0][2][2] = q[27];

  spatial_metric_der[1][0][0] = q[28];
  spatial_metric_der[1][0][1] = q[29];
  spatial_metric_der[1][0][2] = q[30];
  spatial_metric_der[1][1][0] = q[31];
  spatial_metric_der[1][1][1] = q[32];
  spatial_metric_der[1][1][2] = q[33];
  spatial_metric_der[1][2][0] = q[34];
  spatial_metric_der[1][2][1] = q[35];
  spatial_metric_der[1][2][2] = q[36];

  spatial_metric_der[2][0][0] = q[37];
  spatial_metric_der[2][0][1] = q[38];
  spatial_metric_der[2][0][2] = q[39];
  spatial_metric_der[2][1][0] = q[40];
  spatial_metric_der[2][1][1] = q[41];
  spatial_metric_der[2][1][2] = q[42];
  spatial_metric_der[2][2][0] = q[43];
  spatial_metric_der[2][2][1] = q[44];
  spatial_metric_der[2][2][2] = q[45];

  double lapse_der[3];
  lapse_der[0] = q[46];
  lapse_der[1] = q[47];
  lapse_der[2] = q[48];

  double aux_vect[3];
  aux_vect[0] = q[49];
  aux_vect[1] = q[50];
  aux_vect[2] = q[51];

  double shift_vect[3];
  shift_vect[0] = q[52];
  shift_vect[1] = q[53];
  shift_vect[2] = q[54];

  double shift_vect_der[3][3];
  shift_vect_der[0][0] = q[55];
  shift_vect_der[0][1] = q[56];
  shift_vect_der[0][2] = q[57];
  shift_vect_der[1][0] = q[58];
  shift_vect_der[1][1] = q[59];
  shift_vect_der[1][2] = q[60];
  shift_vect_der[2][0] = q[61];
  shift_vect_der[2][1] = q[62];
  shift_vect_der[2][2] = q[63];

  if (!gkyl_vacuum_einstein_frame_is_excised(excision_threshold, q)) {
    double inv_spatial_metric[3][3];

    gkyl_vacuum_einstein_frame_inv_spatial_metric(q, inv_spatial_metric);

    double evolution_func = 0.0;
    if (spacetime_evolution == GKYL_RICCI_EVOLUTION) {
      evolution_func = 0.0;
    } else if (spacetime_evolution == GKYL_EINSTEIN_EVOLUTION) {
      evolution_func = 1.0;
    }

    double extrinsic_curvature_trace = 0.0;
    for (int i = 0; i < 3; i++) {
      for (int j = 0; j < 3; j++) {
        extrinsic_curvature_trace += inv_spatial_metric[i][j] * extrinsic_curvature[i][j];
      }
    }

    // The trace in the slicing condition: tr K, or tr K - 2 Theta under the Z4 evolution.
    double slicing_trace = extrinsic_curvature_trace;
    if (is_z4) {
      slicing_trace = extrinsic_curvature_trace - 2.0 * q[64];
    }

    double slicing_func = 0.0;
    if (spacetime_slicing == GKYL_GEODESIC_SLICING) {
      slicing_func = 0.0;
    } else if (spacetime_slicing == GKYL_HARMONIC_SLICING) {
      slicing_func = slicing_trace;
    } else if (spacetime_slicing == GKYL_1PLUSLOG_SLICING) {
      slicing_func = 2.0 * slicing_trace / lapse;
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

    double aux_vect_raised[3];
    for (int k = 0; k < 3; k++) {
      aux_vect_raised[k] = 0.0;

      for (int l = 0; l < 3; l++) {
        aux_vect_raised[k] += inv_spatial_metric[k][l] * aux_vect[l];
      }
    }

    double shift_vect_der_lowered[3][3];
    for (int i = 0; i < 3; i++) {
      for (int j = 0; j < 3; j++) {
        shift_vect_der_lowered[i][j] = 0.0;

        for (int k = 0; k < 3; k++) {
          shift_vect_der_lowered[i][j] += spatial_metric[k][j] * shift_vect_der[i][k];
        }
      }
    }

    double shift_vect_der_switched[3][3];
    for (int i = 0; i < 3; i++) {
      for (int k = 0; k < 3; k++) {
        shift_vect_der_switched[i][k] = 0.0;

        for (int l = 0; l < 3; l++) {
          for (int m = 0; m < 3; m++) {
            shift_vect_der_switched[i][k] +=
              inv_spatial_metric[i][l] * spatial_metric[m][k] * shift_vect_der[l][m];
          }
        }
      }
    }

    double symmetrized_shift[3][3];
    for (int i = 0; i < 3; i++) {
      for (int j = 0; j < 3; j++) {
        symmetrized_shift[i][j] =
          (1.0 / lapse) * (shift_vect_der_lowered[i][j] + shift_vect_der_lowered[j][i]);
      }
    }

    double extrinsic_curvature_flux[3][3];
    for (int i = 0; i < 3; i++) {
      for (int j = 0; j < 3; j++) {
        extrinsic_curvature_flux[i][j] = -shift_vect[0] * extrinsic_curvature[i][j];
        extrinsic_curvature_flux[i][j] += lapse * spatial_metric_der_raised1[0][i][j];
        extrinsic_curvature_flux[i][j] -=
          lapse * (0.5 * evolution_func) * aux_vect_raised[0] * spatial_metric[i][j];

        if (i == 0) {
          extrinsic_curvature_flux[i][j] += 0.5 * lapse * lapse_der[j];
          extrinsic_curvature_flux[i][j] += lapse * aux_vect[j];
          for (int r = 0; r < 3; r++) {
            extrinsic_curvature_flux[i][j] -= 0.5 * lapse * spatial_metric_der_raised3[j][r][r];
          }
        }

        if (j == 0) {
          extrinsic_curvature_flux[i][j] += 0.5 * lapse * lapse_der[i];
          extrinsic_curvature_flux[i][j] += lapse * aux_vect[i];
          for (int r = 0; r < 3; r++) {
            extrinsic_curvature_flux[i][j] -= 0.5 * lapse * spatial_metric_der_raised3[i][r][r];
          }
        }
      }
    }

    // Fluxes of D_kij and A_k: the shift advection in the transport form, -beta^x X_k for every k,
    // plus, for k = x, minus half the right-hand side of the metric without its advection (for A_x,
    // minus that of the logarithm of the lapse).
    double spatial_metric_der_flux[3][3][3];
    for (int k = 0; k < 3; k++) {
      for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
          spatial_metric_der_flux[k][i][j] = -shift_vect[0] * spatial_metric_der[k][i][j];
        }
      }
    }
    for (int i = 0; i < 3; i++) {
      for (int j = 0; j < 3; j++) {
        spatial_metric_der_flux[0][i][j] +=
          lapse * (extrinsic_curvature[i][j] - symmetrized_shift[i][j]);
      }
    }

    double lapse_der_flux[3];
    for (int i = 0; i < 3; i++) {
      lapse_der_flux[i] = -shift_vect[0] * lapse_der[i];
    }
    lapse_der_flux[0] += lapse * slicing_func;

    double aux_vect_flux[3];
    for (int i = 0; i < 3; i++) {
      aux_vect_flux[i] = -shift_vect[0] * aux_vect[i];
      aux_vect_flux[i] += shift_vect_der_switched[0][i];
      aux_vect_flux[i] -= shift_vect_der[i][0];
    }
    if (is_z4) {
      aux_vect_flux[0] += lapse * q[64];
    }

    for (int i = 0; i < 10; i++) {
      flux[i] = 0.0;
    }

    flux[10] = extrinsic_curvature_flux[0][0];
    flux[11] = extrinsic_curvature_flux[0][1];
    flux[12] = extrinsic_curvature_flux[0][2];
    flux[13] = extrinsic_curvature_flux[1][0];
    flux[14] = extrinsic_curvature_flux[1][1];
    flux[15] = extrinsic_curvature_flux[1][2];
    flux[16] = extrinsic_curvature_flux[2][0];
    flux[17] = extrinsic_curvature_flux[2][1];
    flux[18] = extrinsic_curvature_flux[2][2];

    flux[19] = spatial_metric_der_flux[0][0][0];
    flux[20] = spatial_metric_der_flux[0][0][1];
    flux[21] = spatial_metric_der_flux[0][0][2];
    flux[22] = spatial_metric_der_flux[0][1][0];
    flux[23] = spatial_metric_der_flux[0][1][1];
    flux[24] = spatial_metric_der_flux[0][1][2];
    flux[25] = spatial_metric_der_flux[0][2][0];
    flux[26] = spatial_metric_der_flux[0][2][1];
    flux[27] = spatial_metric_der_flux[0][2][2];

    flux[28] = spatial_metric_der_flux[1][0][0];
    flux[29] = spatial_metric_der_flux[1][0][1];
    flux[30] = spatial_metric_der_flux[1][0][2];
    flux[31] = spatial_metric_der_flux[1][1][0];
    flux[32] = spatial_metric_der_flux[1][1][1];
    flux[33] = spatial_metric_der_flux[1][1][2];
    flux[34] = spatial_metric_der_flux[1][2][0];
    flux[35] = spatial_metric_der_flux[1][2][1];
    flux[36] = spatial_metric_der_flux[1][2][2];

    flux[37] = spatial_metric_der_flux[2][0][0];
    flux[38] = spatial_metric_der_flux[2][0][1];
    flux[39] = spatial_metric_der_flux[2][0][2];
    flux[40] = spatial_metric_der_flux[2][1][0];
    flux[41] = spatial_metric_der_flux[2][1][1];
    flux[42] = spatial_metric_der_flux[2][1][2];
    flux[43] = spatial_metric_der_flux[2][2][0];
    flux[44] = spatial_metric_der_flux[2][2][1];
    flux[45] = spatial_metric_der_flux[2][2][2];

    flux[46] = lapse_der_flux[0];
    flux[47] = lapse_der_flux[1];
    flux[48] = lapse_der_flux[2];

    flux[49] = aux_vect_flux[0];
    flux[50] = aux_vect_flux[1];
    flux[51] = aux_vect_flux[2];

    for (int i = 52; i < 64; i++) {
      flux[i] = 0.0;
    }

    if (shift_condition == GKYL_GAMMA_DRIVER_SHIFT) {
      // Fluxes of B_k^i under the Gamma-driver: the shift advection in the transport form,
      // -beta^x B_k^i for every k, plus, for k = x, minus half the rate of the shift without its
      // advection.
      double rate[3];
      gkyl_vacuum_einstein_frame_gamma_driver_rate(
        shift_driver_c, shift_driver_eta, spacetime_slicing, q, inv_spatial_metric, rate
      );

      for (int k = 0; k < 3; k++) {
        for (int i = 0; i < 3; i++) {
          flux[55 + (3 * k) + i] = -shift_vect[0] * shift_vect_der[k][i];
        }
      }
      for (int i = 0; i < 3; i++) {
        flux[55 + i] -= 0.5 * rate[i];
      }
    }

    if (is_z4) {
      // Flux of Theta: alpha gamma^xk V_k - beta^x Theta.
      flux[64] = -shift_vect[0] * q[64];
      for (int k = 0; k < 3; k++) {
        flux[64] += lapse * inv_spatial_metric[0][k] * aux_vect[k];
      }
    }
  } else {
    for (int i = 0; i < meqn; i++) {
      flux[i] = 0.0;
    }
  }
}

/**
 * Compute the maximum absolute wave speed along the first num_dirs coordinate directions: 3 for
 * the cell, 1 for a face whose state is in the face frame (normal first).
 *
 * @param par Parameters of the system.
 * @param q Conserved variable vector.
 * @param num_dirs Number of coordinate directions, from the first.
 * @return Maximum absolute wave speed for a given q.
 */
GKYL_CU_DH static inline double
gkyl_vacuum_einstein_frame_max_abs_speed(
  const struct gkyl_vacuum_einstein_frame_par *par, const double q[64], int num_dirs
)
{
  double excision_threshold = par->excision_threshold;
  enum gkyl_spacetime_slicing spacetime_slicing = par->spacetime_slicing;
  enum gkyl_spacetime_shift_condition shift_condition = par->shift_condition;
  double shift_driver_c = par->shift_driver_c;

  if (gkyl_vacuum_einstein_frame_is_excised(excision_threshold, q)) {
    return pow(10.0, -1.0);
  }

  double lapse = q[9];

  double shift_vect[3];
  shift_vect[0] = q[52];
  shift_vect[1] = q[53];
  shift_vect[2] = q[54];

  double inv_spatial_metric[3][3];

  gkyl_vacuum_einstein_frame_inv_spatial_metric(q, inv_spatial_metric);

  double slicing_func = 0.0;
  if (spacetime_slicing == GKYL_GEODESIC_SLICING) {
    slicing_func = 0.0;
  } else if (spacetime_slicing == GKYL_HARMONIC_SLICING) {
    slicing_func = 1.0;
  } else if (spacetime_slicing == GKYL_1PLUSLOG_SLICING) {
    slicing_func = 2.0 / lapse;
  }

  double shift_mode_mu = 0.0;
  if (shift_condition == GKYL_GAMMA_DRIVER_SHIFT) {
    shift_mode_mu =
      gkyl_vacuum_einstein_frame_gamma_driver_mu(shift_driver_c, spacetime_slicing, lapse);
  }

  double max_eig = 0.0;

  // Characteristic speeds along direction i: 0, -beta^i, -beta^i +- alpha sqrt(gamma^ii) (light
  // cone), -beta^i +- alpha sqrt(f gamma^ii) (gauge), f the slicing function, and, under the
  // Gamma-driver, -beta^i +- sqrt(mu gamma^ii) (shift), mu = c f alpha^2.
  for (int i = 0; i < num_dirs; i++) {
    double c = fmax(
      lapse * sqrt(fmax(1.0, slicing_func) * inv_spatial_metric[i][i]),
      sqrt(shift_mode_mu * inv_spatial_metric[i][i])
    );
    max_eig = fmax(max_eig, fabs(shift_vect[i]) + c);
  }

  return max_eig;
}

/**
 * Rotate a state from the global to the local coordinate frame (normal first): the tensor
 * components contracted with the orthonormal triple (norm, tau1, tau2) on every index.
 *
 * @param meqn Number of components (gkyl_vacuum_einstein_frame_num_equations).
 * @param tau1 First tangent vector of the coordinate frame.
 * @param tau2 Second tangent vector of the coordinate frame.
 * @param norm Normal vector of the coordinate frame.
 * @param qglobal State vector in global coordinate frame (input).
 * @param qlocal State vector in local coordinate frame (output).
 */
GKYL_CU_DH static inline void
gkyl_vacuum_einstein_frame_rot_to_local(
  int meqn, const double *tau1, const double *tau2, const double *norm,
  const double *GKYL_RESTRICT qglobal, double *GKYL_RESTRICT qlocal
)
{
  // Temporary arrays to store rotated column vectors.
  double r1[3], r2[3], r3[3];
  r1[0] = (qglobal[0] * norm[0]) + (qglobal[1] * norm[1]) + (qglobal[2] * norm[2]);
  r1[1] = (qglobal[0] * tau1[0]) + (qglobal[1] * tau1[1]) + (qglobal[2] * tau1[2]);
  r1[2] = (qglobal[0] * tau2[0]) + (qglobal[1] * tau2[1]) + (qglobal[2] * tau2[2]);

  r2[0] = (qglobal[3] * norm[0]) + (qglobal[4] * norm[1]) + (qglobal[5] * norm[2]);
  r2[1] = (qglobal[3] * tau1[0]) + (qglobal[4] * tau1[1]) + (qglobal[5] * tau1[2]);
  r2[2] = (qglobal[3] * tau2[0]) + (qglobal[4] * tau2[1]) + (qglobal[5] * tau2[2]);

  r3[0] = (qglobal[6] * norm[0]) + (qglobal[7] * norm[1]) + (qglobal[8] * norm[2]);
  r3[1] = (qglobal[6] * tau1[0]) + (qglobal[7] * tau1[1]) + (qglobal[8] * tau1[2]);
  r3[2] = (qglobal[6] * tau2[0]) + (qglobal[7] * tau2[1]) + (qglobal[8] * tau2[2]);

  // Temporary arrays to store rotated row vectors.
  double v1[3], v2[3], v3[3];
  v1[0] = (r1[0] * norm[0]) + (r2[0] * norm[1]) + (r3[0] * norm[2]);
  v1[1] = (r1[0] * tau1[0]) + (r2[0] * tau1[1]) + (r3[0] * tau1[2]);
  v1[2] = (r1[0] * tau2[0]) + (r2[0] * tau2[1]) + (r3[0] * tau2[2]);

  v2[0] = (r1[1] * norm[0]) + (r2[1] * norm[1]) + (r3[1] * norm[2]);
  v2[1] = (r1[1] * tau1[0]) + (r2[1] * tau1[1]) + (r3[1] * tau1[2]);
  v2[2] = (r1[1] * tau2[0]) + (r2[1] * tau2[1]) + (r3[1] * tau2[2]);

  v3[0] = (r1[2] * norm[0]) + (r2[2] * norm[1]) + (r3[2] * norm[2]);
  v3[1] = (r1[2] * tau1[0]) + (r2[2] * tau1[1]) + (r3[2] * tau1[2]);
  v3[2] = (r1[2] * tau2[0]) + (r2[2] * tau2[1]) + (r3[2] * tau2[2]);

  // Rotate spatial metric tensor to local coordinate frame.
  qlocal[0] = v1[0];
  qlocal[1] = v1[1];
  qlocal[2] = v1[2];
  qlocal[3] = v2[0];
  qlocal[4] = v2[1];
  qlocal[5] = v2[2];
  qlocal[6] = v3[0];
  qlocal[7] = v3[1];
  qlocal[8] = v3[2];

  qlocal[9] = qglobal[9];

  // Temporary arrays to store rotated extrinsic column vectors.
  double extr_r1[3], extr_r2[3], extr_r3[3];
  extr_r1[0] = (qglobal[10] * norm[0]) + (qglobal[11] * norm[1]) + (qglobal[12] * norm[2]);
  extr_r1[1] = (qglobal[10] * tau1[0]) + (qglobal[11] * tau1[1]) + (qglobal[12] * tau1[2]);
  extr_r1[2] = (qglobal[10] * tau2[0]) + (qglobal[11] * tau2[1]) + (qglobal[12] * tau2[2]);

  extr_r2[0] = (qglobal[13] * norm[0]) + (qglobal[14] * norm[1]) + (qglobal[15] * norm[2]);
  extr_r2[1] = (qglobal[13] * tau1[0]) + (qglobal[14] * tau1[1]) + (qglobal[15] * tau1[2]);
  extr_r2[2] = (qglobal[13] * tau2[0]) + (qglobal[14] * tau2[1]) + (qglobal[15] * tau2[2]);

  extr_r3[0] = (qglobal[16] * norm[0]) + (qglobal[17] * norm[1]) + (qglobal[18] * norm[2]);
  extr_r3[1] = (qglobal[16] * tau1[0]) + (qglobal[17] * tau1[1]) + (qglobal[18] * tau1[2]);
  extr_r3[2] = (qglobal[16] * tau2[0]) + (qglobal[17] * tau2[1]) + (qglobal[18] * tau2[2]);

  // Temporary arrays to store rotated extrinsic row vectors.
  double inv_v1[3], inv_v2[3], inv_v3[3];
  inv_v1[0] = (extr_r1[0] * norm[0]) + (extr_r2[0] * norm[1]) + (extr_r3[0] * norm[2]);
  inv_v1[1] = (extr_r1[0] * tau1[0]) + (extr_r2[0] * tau1[1]) + (extr_r3[0] * tau1[2]);
  inv_v1[2] = (extr_r1[0] * tau2[0]) + (extr_r2[0] * tau2[1]) + (extr_r3[0] * tau2[2]);

  inv_v2[0] = (extr_r1[1] * norm[0]) + (extr_r2[1] * norm[1]) + (extr_r3[1] * norm[2]);
  inv_v2[1] = (extr_r1[1] * tau1[0]) + (extr_r2[1] * tau1[1]) + (extr_r3[1] * tau1[2]);
  inv_v2[2] = (extr_r1[1] * tau2[0]) + (extr_r2[1] * tau2[1]) + (extr_r3[1] * tau2[2]);

  inv_v3[0] = (extr_r1[2] * norm[0]) + (extr_r2[2] * norm[1]) + (extr_r3[2] * norm[2]);
  inv_v3[1] = (extr_r1[2] * tau1[0]) + (extr_r2[2] * tau1[1]) + (extr_r3[2] * tau1[2]);
  inv_v3[2] = (extr_r1[2] * tau2[0]) + (extr_r2[2] * tau2[1]) + (extr_r3[2] * tau2[2]);

  // Rotate extrinsic curvature tensor to local coordinate frame.
  qlocal[10] = inv_v1[0];
  qlocal[11] = inv_v1[1];
  qlocal[12] = inv_v1[2];
  qlocal[13] = inv_v2[0];
  qlocal[14] = inv_v2[1];
  qlocal[15] = inv_v2[2];
  qlocal[16] = inv_v3[0];
  qlocal[17] = inv_v3[1];
  qlocal[18] = inv_v3[2];

  // Temporary arrays to store rotated column vectors.
  double r11[3], r12[3], r13[3];
  double r21[3], r22[3], r23[3];
  double r31[3], r32[3], r33[3];

  r11[0] = (qglobal[19] * norm[0]) + (qglobal[20] * norm[1]) + (qglobal[21] * norm[2]);
  r11[1] = (qglobal[19] * tau1[0]) + (qglobal[20] * tau1[1]) + (qglobal[21] * tau1[2]);
  r11[2] = (qglobal[19] * tau2[0]) + (qglobal[20] * tau2[1]) + (qglobal[21] * tau2[2]);

  r12[0] = (qglobal[22] * norm[0]) + (qglobal[23] * norm[1]) + (qglobal[24] * norm[2]);
  r12[1] = (qglobal[22] * tau1[0]) + (qglobal[23] * tau1[1]) + (qglobal[24] * tau1[2]);
  r12[2] = (qglobal[22] * tau2[0]) + (qglobal[23] * tau2[1]) + (qglobal[24] * tau2[2]);

  r13[0] = (qglobal[25] * norm[0]) + (qglobal[26] * norm[1]) + (qglobal[27] * norm[2]);
  r13[1] = (qglobal[25] * tau1[0]) + (qglobal[26] * tau1[1]) + (qglobal[27] * tau1[2]);
  r13[2] = (qglobal[25] * tau2[0]) + (qglobal[26] * tau2[1]) + (qglobal[27] * tau2[2]);

  r21[0] = (qglobal[28] * norm[0]) + (qglobal[29] * norm[1]) + (qglobal[30] * norm[2]);
  r21[1] = (qglobal[28] * tau1[0]) + (qglobal[29] * tau1[1]) + (qglobal[30] * tau1[2]);
  r21[2] = (qglobal[28] * tau2[0]) + (qglobal[29] * tau2[1]) + (qglobal[30] * tau2[2]);

  r22[0] = (qglobal[31] * norm[0]) + (qglobal[32] * norm[1]) + (qglobal[33] * norm[2]);
  r22[1] = (qglobal[31] * tau1[0]) + (qglobal[32] * tau1[1]) + (qglobal[33] * tau1[2]);
  r22[2] = (qglobal[31] * tau2[0]) + (qglobal[32] * tau2[1]) + (qglobal[33] * tau2[2]);

  r23[0] = (qglobal[34] * norm[0]) + (qglobal[35] * norm[1]) + (qglobal[36] * norm[2]);
  r23[1] = (qglobal[34] * tau1[0]) + (qglobal[35] * tau1[1]) + (qglobal[36] * tau1[2]);
  r23[2] = (qglobal[34] * tau2[0]) + (qglobal[35] * tau2[1]) + (qglobal[36] * tau2[2]);

  r31[0] = (qglobal[37] * norm[0]) + (qglobal[38] * norm[1]) + (qglobal[39] * norm[2]);
  r31[1] = (qglobal[37] * tau1[0]) + (qglobal[38] * tau1[1]) + (qglobal[39] * tau1[2]);
  r31[2] = (qglobal[37] * tau2[0]) + (qglobal[38] * tau2[1]) + (qglobal[39] * tau2[2]);

  r32[0] = (qglobal[40] * norm[0]) + (qglobal[41] * norm[1]) + (qglobal[42] * norm[2]);
  r32[1] = (qglobal[40] * tau1[0]) + (qglobal[41] * tau1[1]) + (qglobal[42] * tau1[2]);
  r32[2] = (qglobal[40] * tau2[0]) + (qglobal[41] * tau2[1]) + (qglobal[42] * tau2[2]);

  r33[0] = (qglobal[43] * norm[0]) + (qglobal[44] * norm[1]) + (qglobal[45] * norm[2]);
  r33[1] = (qglobal[43] * tau1[0]) + (qglobal[44] * tau1[1]) + (qglobal[45] * tau1[2]);
  r33[2] = (qglobal[43] * tau2[0]) + (qglobal[44] * tau2[1]) + (qglobal[45] * tau2[2]);

  // Temporary arrays to store rotated row vectors.
  double s11[3], s12[3], s13[3];
  double s21[3], s22[3], s23[3];
  double s31[3], s32[3], s33[3];

  s11[0] = (r11[0] * norm[0]) + (r12[0] * norm[1]) + (r13[0] * norm[2]);
  s11[1] = (r11[1] * norm[0]) + (r12[1] * norm[1]) + (r13[1] * norm[2]);
  s11[2] = (r11[2] * norm[0]) + (r12[2] * norm[1]) + (r13[2] * norm[2]);

  s12[0] = (r11[0] * tau1[0]) + (r12[0] * tau1[1]) + (r13[0] * tau1[2]);
  s12[1] = (r11[1] * tau1[0]) + (r12[1] * tau1[1]) + (r13[1] * tau1[2]);
  s12[2] = (r11[2] * tau1[0]) + (r12[2] * tau1[1]) + (r13[2] * tau1[2]);

  s13[0] = (r11[0] * tau2[0]) + (r12[0] * tau2[1]) + (r13[0] * tau2[2]);
  s13[1] = (r11[1] * tau2[0]) + (r12[1] * tau2[1]) + (r13[1] * tau2[2]);
  s13[2] = (r11[2] * tau2[0]) + (r12[2] * tau2[1]) + (r13[2] * tau2[2]);

  s21[0] = (r21[0] * norm[0]) + (r22[0] * norm[1]) + (r23[0] * norm[2]);
  s21[1] = (r21[1] * norm[0]) + (r22[1] * norm[1]) + (r23[1] * norm[2]);
  s21[2] = (r21[2] * norm[0]) + (r22[2] * norm[1]) + (r23[2] * norm[2]);

  s22[0] = (r21[0] * tau1[0]) + (r22[0] * tau1[1]) + (r23[0] * tau1[2]);
  s22[1] = (r21[1] * tau1[0]) + (r22[1] * tau1[1]) + (r23[1] * tau1[2]);
  s22[2] = (r21[2] * tau1[0]) + (r22[2] * tau1[1]) + (r23[2] * tau1[2]);

  s23[0] = (r21[0] * tau2[0]) + (r22[0] * tau2[1]) + (r23[0] * tau2[2]);
  s23[1] = (r21[1] * tau2[0]) + (r22[1] * tau2[1]) + (r23[1] * tau2[2]);
  s23[2] = (r21[2] * tau2[0]) + (r22[2] * tau2[1]) + (r23[2] * tau2[2]);

  s31[0] = (r31[0] * norm[0]) + (r32[0] * norm[1]) + (r33[0] * norm[2]);
  s31[1] = (r31[1] * norm[0]) + (r32[1] * norm[1]) + (r33[1] * norm[2]);
  s31[2] = (r31[2] * norm[0]) + (r32[2] * norm[1]) + (r33[2] * norm[2]);

  s32[0] = (r31[0] * tau1[0]) + (r32[0] * tau1[1]) + (r33[0] * tau1[2]);
  s32[1] = (r31[1] * tau1[0]) + (r32[1] * tau1[1]) + (r33[1] * tau1[2]);
  s32[2] = (r31[2] * tau1[0]) + (r32[2] * tau1[1]) + (r33[2] * tau1[2]);

  s33[0] = (r31[0] * tau2[0]) + (r32[0] * tau2[1]) + (r33[0] * tau2[2]);
  s33[1] = (r31[1] * tau2[0]) + (r32[1] * tau2[1]) + (r33[1] * tau2[2]);
  s33[2] = (r31[2] * tau2[0]) + (r32[2] * tau2[1]) + (r33[2] * tau2[2]);

  // Rotate spatial metric tensor derivative to local coordinate frame.
  qlocal[19] = (s11[0] * norm[0]) + (s21[0] * norm[1]) + (s31[0] * norm[2]);
  qlocal[20] = (s11[1] * norm[0]) + (s21[1] * norm[1]) + (s31[1] * norm[2]);
  qlocal[21] = (s11[2] * norm[0]) + (s21[2] * norm[1]) + (s31[2] * norm[2]);

  qlocal[22] = (s12[0] * norm[0]) + (s22[0] * norm[1]) + (s32[0] * norm[2]);
  qlocal[23] = (s12[1] * norm[0]) + (s22[1] * norm[1]) + (s32[1] * norm[2]);
  qlocal[24] = (s12[2] * norm[0]) + (s22[2] * norm[1]) + (s32[2] * norm[2]);

  qlocal[25] = (s13[0] * norm[0]) + (s23[0] * norm[1]) + (s33[0] * norm[2]);
  qlocal[26] = (s13[1] * norm[0]) + (s23[1] * norm[1]) + (s33[1] * norm[2]);
  qlocal[27] = (s13[2] * norm[0]) + (s23[2] * norm[1]) + (s33[2] * norm[2]);

  qlocal[28] = (s11[0] * tau1[0]) + (s21[0] * tau1[1]) + (s31[0] * tau1[2]);
  qlocal[29] = (s11[1] * tau1[0]) + (s21[1] * tau1[1]) + (s31[1] * tau1[2]);
  qlocal[30] = (s11[2] * tau1[0]) + (s21[2] * tau1[1]) + (s31[2] * tau1[2]);

  qlocal[31] = (s12[0] * tau1[0]) + (s22[0] * tau1[1]) + (s32[0] * tau1[2]);
  qlocal[32] = (s12[1] * tau1[0]) + (s22[1] * tau1[1]) + (s32[1] * tau1[2]);
  qlocal[33] = (s12[2] * tau1[0]) + (s22[2] * tau1[1]) + (s32[2] * tau1[2]);

  qlocal[34] = (s13[0] * tau1[0]) + (s23[0] * tau1[1]) + (s33[0] * tau1[2]);
  qlocal[35] = (s13[1] * tau1[0]) + (s23[1] * tau1[1]) + (s33[1] * tau1[2]);
  qlocal[36] = (s13[2] * tau1[0]) + (s23[2] * tau1[1]) + (s33[2] * tau1[2]);

  qlocal[37] = (s11[0] * tau2[0]) + (s21[0] * tau2[1]) + (s31[0] * tau2[2]);
  qlocal[38] = (s11[1] * tau2[0]) + (s21[1] * tau2[1]) + (s31[1] * tau2[2]);
  qlocal[39] = (s11[2] * tau2[0]) + (s21[2] * tau2[1]) + (s31[2] * tau2[2]);

  qlocal[40] = (s12[0] * tau2[0]) + (s22[0] * tau2[1]) + (s32[0] * tau2[2]);
  qlocal[41] = (s12[1] * tau2[0]) + (s22[1] * tau2[1]) + (s32[1] * tau2[2]);
  qlocal[42] = (s12[2] * tau2[0]) + (s22[2] * tau2[1]) + (s32[2] * tau2[2]);

  qlocal[43] = (s13[0] * tau2[0]) + (s23[0] * tau2[1]) + (s33[0] * tau2[2]);
  qlocal[44] = (s13[1] * tau2[0]) + (s23[1] * tau2[1]) + (s33[1] * tau2[2]);
  qlocal[45] = (s13[2] * tau2[0]) + (s23[2] * tau2[1]) + (s33[2] * tau2[2]);

  qlocal[46] = (qglobal[46] * norm[0]) + (qglobal[47] * norm[1]) + (qglobal[48] * norm[2]);
  qlocal[47] = (qglobal[46] * tau1[0]) + (qglobal[47] * tau1[1]) + (qglobal[48] * tau1[2]);
  qlocal[48] = (qglobal[46] * tau2[0]) + (qglobal[47] * tau2[1]) + (qglobal[48] * tau2[2]);

  qlocal[49] = (qglobal[49] * norm[0]) + (qglobal[50] * norm[1]) + (qglobal[51] * norm[2]);
  qlocal[50] = (qglobal[49] * tau1[0]) + (qglobal[50] * tau1[1]) + (qglobal[51] * tau1[2]);
  qlocal[51] = (qglobal[49] * tau2[0]) + (qglobal[50] * tau2[1]) + (qglobal[51] * tau2[2]);

  qlocal[52] = (qglobal[52] * norm[0]) + (qglobal[53] * norm[1]) + (qglobal[54] * norm[2]);
  qlocal[53] = (qglobal[52] * tau1[0]) + (qglobal[53] * tau1[1]) + (qglobal[54] * tau1[2]);
  qlocal[54] = (qglobal[52] * tau2[0]) + (qglobal[53] * tau2[1]) + (qglobal[54] * tau2[2]);

  // Temporary arrays to store rotated shift derivative column vectors.
  double shiftder_r1[3], shiftder_r2[3], shiftder_r3[3];
  shiftder_r1[0] = (qglobal[55] * norm[0]) + (qglobal[56] * norm[1]) + (qglobal[57] * norm[2]);
  shiftder_r1[1] = (qglobal[55] * tau1[0]) + (qglobal[56] * tau1[1]) + (qglobal[57] * tau1[2]);
  shiftder_r1[2] = (qglobal[55] * tau2[0]) + (qglobal[56] * tau2[1]) + (qglobal[57] * tau2[2]);

  shiftder_r2[0] = (qglobal[58] * norm[0]) + (qglobal[59] * norm[1]) + (qglobal[60] * norm[2]);
  shiftder_r2[1] = (qglobal[58] * tau1[0]) + (qglobal[59] * tau1[1]) + (qglobal[60] * tau1[2]);
  shiftder_r2[2] = (qglobal[58] * tau2[0]) + (qglobal[59] * tau2[1]) + (qglobal[60] * tau2[2]);

  shiftder_r3[0] = (qglobal[61] * norm[0]) + (qglobal[62] * norm[1]) + (qglobal[63] * norm[2]);
  shiftder_r3[1] = (qglobal[61] * tau1[0]) + (qglobal[62] * tau1[1]) + (qglobal[63] * tau1[2]);
  shiftder_r3[2] = (qglobal[61] * tau2[0]) + (qglobal[62] * tau2[1]) + (qglobal[63] * tau2[2]);

  // Temporary arrays to store rotated shift derivative row vectors.
  double shiftder_v1[3], shiftder_v2[3], shiftder_v3[3];
  shiftder_v1[0] =
    (shiftder_r1[0] * norm[0]) + (shiftder_r2[0] * norm[1]) + (shiftder_r3[0] * norm[2]);
  shiftder_v1[1] =
    (shiftder_r1[0] * tau1[0]) + (shiftder_r2[0] * tau1[1]) + (shiftder_r3[0] * tau1[2]);
  shiftder_v1[2] =
    (shiftder_r1[0] * tau2[0]) + (shiftder_r2[0] * tau2[1]) + (shiftder_r3[0] * tau2[2]);

  shiftder_v2[0] =
    (shiftder_r1[1] * norm[0]) + (shiftder_r2[1] * norm[1]) + (shiftder_r3[1] * norm[2]);
  shiftder_v2[1] =
    (shiftder_r1[1] * tau1[0]) + (shiftder_r2[1] * tau1[1]) + (shiftder_r3[1] * tau1[2]);
  shiftder_v2[2] =
    (shiftder_r1[1] * tau2[0]) + (shiftder_r2[1] * tau2[1]) + (shiftder_r3[1] * tau2[2]);

  shiftder_v3[0] =
    (shiftder_r1[2] * norm[0]) + (shiftder_r2[2] * norm[1]) + (shiftder_r3[2] * norm[2]);
  shiftder_v3[1] =
    (shiftder_r1[2] * tau1[0]) + (shiftder_r2[2] * tau1[1]) + (shiftder_r3[2] * tau1[2]);
  shiftder_v3[2] =
    (shiftder_r1[2] * tau2[0]) + (shiftder_r2[2] * tau2[1]) + (shiftder_r3[2] * tau2[2]);

  // Rotate shift vector derivative to local coordinate frame.
  qlocal[55] = shiftder_v1[0];
  qlocal[56] = shiftder_v2[0];
  qlocal[57] = shiftder_v3[0];
  qlocal[58] = shiftder_v1[1];
  qlocal[59] = shiftder_v2[1];
  qlocal[60] = shiftder_v3[1];
  qlocal[61] = shiftder_v1[2];
  qlocal[62] = shiftder_v2[2];
  qlocal[63] = shiftder_v3[2];

  for (int m = 64; m < meqn; m++) {
    qlocal[m] = qglobal[m];
  }
}

/**
 * Rotate a state from the local coordinate frame (normal first) back to the global frame, the
 * inverse of gkyl_vacuum_einstein_frame_rot_to_local.
 *
 * @param meqn Number of components (gkyl_vacuum_einstein_frame_num_equations).
 * @param tau1 First tangent vector of the coordinate frame.
 * @param tau2 Second tangent vector of the coordinate frame.
 * @param norm Normal vector of the coordinate frame.
 * @param qlocal State vector in local coordinate frame (input).
 * @param qglobal State vector in global coordinate frame (output).
 */
GKYL_CU_DH static inline void
gkyl_vacuum_einstein_frame_rot_to_global(
  int meqn, const double *tau1, const double *tau2, const double *norm,
  const double *GKYL_RESTRICT qlocal, double *GKYL_RESTRICT qglobal
)
{
  // Temporary arrays to store rotated column vectors.
  double r1[3], r2[3], r3[3];
  r1[0] = (qlocal[0] * norm[0]) + (qlocal[1] * tau1[0]) + (qlocal[2] * tau2[0]);
  r1[1] = (qlocal[0] * norm[1]) + (qlocal[1] * tau1[1]) + (qlocal[2] * tau2[1]);
  r1[2] = (qlocal[0] * norm[2]) + (qlocal[1] * tau1[2]) + (qlocal[2] * tau2[2]);

  r2[0] = (qlocal[3] * norm[0]) + (qlocal[4] * tau1[0]) + (qlocal[5] * tau2[0]);
  r2[1] = (qlocal[3] * norm[1]) + (qlocal[4] * tau1[1]) + (qlocal[5] * tau2[1]);
  r2[2] = (qlocal[3] * norm[2]) + (qlocal[4] * tau1[2]) + (qlocal[5] * tau2[2]);

  r3[0] = (qlocal[6] * norm[0]) + (qlocal[7] * tau1[0]) + (qlocal[8] * tau2[0]);
  r3[1] = (qlocal[6] * norm[1]) + (qlocal[7] * tau1[1]) + (qlocal[8] * tau2[1]);
  r3[2] = (qlocal[6] * norm[2]) + (qlocal[7] * tau1[2]) + (qlocal[8] * tau2[2]);

  // Temporary arrays to store rotated row vectors.
  double v1[3], v2[3], v3[3];
  v1[0] = (r1[0] * norm[0]) + (r2[0] * tau1[0]) + (r3[0] * tau2[0]);
  v1[1] = (r1[0] * norm[1]) + (r2[0] * tau1[1]) + (r3[0] * tau2[1]);
  v1[2] = (r1[0] * norm[2]) + (r2[0] * tau1[2]) + (r3[0] * tau2[2]);

  v2[0] = (r1[1] * norm[0]) + (r2[1] * tau1[0]) + (r3[1] * tau2[0]);
  v2[1] = (r1[1] * norm[1]) + (r2[1] * tau1[1]) + (r3[1] * tau2[1]);
  v2[2] = (r1[1] * norm[2]) + (r2[1] * tau1[2]) + (r3[1] * tau2[2]);

  v3[0] = (r1[2] * norm[0]) + (r2[2] * tau1[0]) + (r3[2] * tau2[0]);
  v3[1] = (r1[2] * norm[1]) + (r2[2] * tau1[1]) + (r3[2] * tau2[1]);
  v3[2] = (r1[2] * norm[2]) + (r2[2] * tau1[2]) + (r3[2] * tau2[2]);

  // Rotate spatial metric tensor back to global coordinate frame.
  qglobal[0] = v1[0];
  qglobal[1] = v1[1];
  qglobal[2] = v1[2];
  qglobal[3] = v2[0];
  qglobal[4] = v2[1];
  qglobal[5] = v2[2];
  qglobal[6] = v3[0];
  qglobal[7] = v3[1];
  qglobal[8] = v3[2];

  qglobal[9] = qlocal[9];

  // Temporary arrays to store rotated extrinsic column vectors.
  double extr_r1[3], extr_r2[3], extr_r3[3];
  extr_r1[0] = (qlocal[10] * norm[0]) + (qlocal[11] * tau1[0]) + (qlocal[12] * tau2[0]);
  extr_r1[1] = (qlocal[10] * norm[1]) + (qlocal[11] * tau1[1]) + (qlocal[12] * tau2[1]);
  extr_r1[2] = (qlocal[10] * norm[2]) + (qlocal[11] * tau1[2]) + (qlocal[12] * tau2[2]);

  extr_r2[0] = (qlocal[13] * norm[0]) + (qlocal[14] * tau1[0]) + (qlocal[15] * tau2[0]);
  extr_r2[1] = (qlocal[13] * norm[1]) + (qlocal[14] * tau1[1]) + (qlocal[15] * tau2[1]);
  extr_r2[2] = (qlocal[13] * norm[2]) + (qlocal[14] * tau1[2]) + (qlocal[15] * tau2[2]);

  extr_r3[0] = (qlocal[16] * norm[0]) + (qlocal[17] * tau1[0]) + (qlocal[18] * tau2[0]);
  extr_r3[1] = (qlocal[16] * norm[1]) + (qlocal[17] * tau1[1]) + (qlocal[18] * tau2[1]);
  extr_r3[2] = (qlocal[16] * norm[2]) + (qlocal[17] * tau1[2]) + (qlocal[18] * tau2[2]);

  // Temporary arrays to store rotated extrinsic row vectors.
  double inv_v1[3], inv_v2[3], inv_v3[3];
  inv_v1[0] = (extr_r1[0] * norm[0]) + (extr_r2[0] * tau1[0]) + (extr_r3[0] * tau2[0]);
  inv_v1[1] = (extr_r1[0] * norm[1]) + (extr_r2[0] * tau1[1]) + (extr_r3[0] * tau2[1]);
  inv_v1[2] = (extr_r1[0] * norm[2]) + (extr_r2[0] * tau1[2]) + (extr_r3[0] * tau2[2]);

  inv_v2[0] = (extr_r1[1] * norm[0]) + (extr_r2[1] * tau1[0]) + (extr_r3[1] * tau2[0]);
  inv_v2[1] = (extr_r1[1] * norm[1]) + (extr_r2[1] * tau1[1]) + (extr_r3[1] * tau2[1]);
  inv_v2[2] = (extr_r1[1] * norm[2]) + (extr_r2[1] * tau1[2]) + (extr_r3[1] * tau2[2]);

  inv_v3[0] = (extr_r1[2] * norm[0]) + (extr_r2[2] * tau1[0]) + (extr_r3[2] * tau2[0]);
  inv_v3[1] = (extr_r1[2] * norm[1]) + (extr_r2[2] * tau1[1]) + (extr_r3[2] * tau2[1]);
  inv_v3[2] = (extr_r1[2] * norm[2]) + (extr_r2[2] * tau1[2]) + (extr_r3[2] * tau2[2]);

  // Rotate extrinsic curvature tensor back to global coordinate frame.
  qglobal[10] = inv_v1[0];
  qglobal[11] = inv_v1[1];
  qglobal[12] = inv_v1[2];
  qglobal[13] = inv_v2[0];
  qglobal[14] = inv_v2[1];
  qglobal[15] = inv_v2[2];
  qglobal[16] = inv_v3[0];
  qglobal[17] = inv_v3[1];
  qglobal[18] = inv_v3[2];

  // Temporary arrays to store rotated column vectors.
  double r11[3], r12[3], r13[3];
  double r21[3], r22[3], r23[3];
  double r31[3], r32[3], r33[3];

  r11[0] = (qlocal[19] * norm[0]) + (qlocal[20] * tau1[0]) + (qlocal[21] * tau2[0]);
  r11[1] = (qlocal[19] * norm[1]) + (qlocal[20] * tau1[1]) + (qlocal[21] * tau2[1]);
  r11[2] = (qlocal[19] * norm[2]) + (qlocal[20] * tau1[2]) + (qlocal[21] * tau2[2]);

  r12[0] = (qlocal[22] * norm[0]) + (qlocal[23] * tau1[0]) + (qlocal[24] * tau2[0]);
  r12[1] = (qlocal[22] * norm[1]) + (qlocal[23] * tau1[1]) + (qlocal[24] * tau2[1]);
  r12[2] = (qlocal[22] * norm[2]) + (qlocal[23] * tau1[2]) + (qlocal[24] * tau2[2]);

  r13[0] = (qlocal[25] * norm[0]) + (qlocal[26] * tau1[0]) + (qlocal[27] * tau2[0]);
  r13[1] = (qlocal[25] * norm[1]) + (qlocal[26] * tau1[1]) + (qlocal[27] * tau2[1]);
  r13[2] = (qlocal[25] * norm[2]) + (qlocal[26] * tau1[2]) + (qlocal[27] * tau2[2]);

  r21[0] = (qlocal[28] * norm[0]) + (qlocal[29] * tau1[0]) + (qlocal[30] * tau2[0]);
  r21[1] = (qlocal[28] * norm[1]) + (qlocal[29] * tau1[1]) + (qlocal[30] * tau2[1]);
  r21[2] = (qlocal[28] * norm[2]) + (qlocal[29] * tau1[2]) + (qlocal[30] * tau2[2]);

  r22[0] = (qlocal[31] * norm[0]) + (qlocal[32] * tau1[0]) + (qlocal[33] * tau2[0]);
  r22[1] = (qlocal[31] * norm[1]) + (qlocal[32] * tau1[1]) + (qlocal[33] * tau2[1]);
  r22[2] = (qlocal[31] * norm[2]) + (qlocal[32] * tau1[2]) + (qlocal[33] * tau2[2]);

  r23[0] = (qlocal[34] * norm[0]) + (qlocal[35] * tau1[0]) + (qlocal[36] * tau2[0]);
  r23[1] = (qlocal[34] * norm[1]) + (qlocal[35] * tau1[1]) + (qlocal[36] * tau2[1]);
  r23[2] = (qlocal[34] * norm[2]) + (qlocal[35] * tau1[2]) + (qlocal[36] * tau2[2]);

  r31[0] = (qlocal[37] * norm[0]) + (qlocal[38] * tau1[0]) + (qlocal[39] * tau2[0]);
  r31[1] = (qlocal[37] * norm[1]) + (qlocal[38] * tau1[1]) + (qlocal[39] * tau2[1]);
  r31[2] = (qlocal[37] * norm[2]) + (qlocal[38] * tau1[2]) + (qlocal[39] * tau2[2]);

  r32[0] = (qlocal[40] * norm[0]) + (qlocal[41] * tau1[0]) + (qlocal[42] * tau2[0]);
  r32[1] = (qlocal[40] * norm[1]) + (qlocal[41] * tau1[1]) + (qlocal[42] * tau2[1]);
  r32[2] = (qlocal[40] * norm[2]) + (qlocal[41] * tau1[2]) + (qlocal[42] * tau2[2]);

  r33[0] = (qlocal[43] * norm[0]) + (qlocal[44] * tau1[0]) + (qlocal[45] * tau2[0]);
  r33[1] = (qlocal[43] * norm[1]) + (qlocal[44] * tau1[1]) + (qlocal[45] * tau2[1]);
  r33[2] = (qlocal[43] * norm[2]) + (qlocal[44] * tau1[2]) + (qlocal[45] * tau2[2]);

  // Temporary arrays to store rotated row vectors.
  double s11[3], s12[3], s13[3];
  double s21[3], s22[3], s23[3];
  double s31[3], s32[3], s33[3];

  s11[0] = (r11[0] * norm[0]) + (r12[0] * tau1[0]) + (r13[0] * tau2[0]);
  s11[1] = (r11[1] * norm[0]) + (r12[1] * tau1[0]) + (r13[1] * tau2[0]);
  s11[2] = (r11[2] * norm[0]) + (r12[2] * tau1[0]) + (r13[2] * tau2[0]);

  s12[0] = (r11[0] * norm[1]) + (r12[0] * tau1[1]) + (r13[0] * tau2[1]);
  s12[1] = (r11[1] * norm[1]) + (r12[1] * tau1[1]) + (r13[1] * tau2[1]);
  s12[2] = (r11[2] * norm[1]) + (r12[2] * tau1[1]) + (r13[2] * tau2[1]);

  s13[0] = (r11[0] * norm[2]) + (r12[0] * tau1[2]) + (r13[0] * tau2[2]);
  s13[1] = (r11[1] * norm[2]) + (r12[1] * tau1[2]) + (r13[1] * tau2[2]);
  s13[2] = (r11[2] * norm[2]) + (r12[2] * tau1[2]) + (r13[2] * tau2[2]);

  s21[0] = (r21[0] * norm[0]) + (r22[0] * tau1[0]) + (r23[0] * tau2[0]);
  s21[1] = (r21[1] * norm[0]) + (r22[1] * tau1[0]) + (r23[1] * tau2[0]);
  s21[2] = (r21[2] * norm[0]) + (r22[2] * tau1[0]) + (r23[2] * tau2[0]);

  s22[0] = (r21[0] * norm[1]) + (r22[0] * tau1[1]) + (r23[0] * tau2[1]);
  s22[1] = (r21[1] * norm[1]) + (r22[1] * tau1[1]) + (r23[1] * tau2[1]);
  s22[2] = (r21[2] * norm[1]) + (r22[2] * tau1[1]) + (r23[2] * tau2[1]);

  s23[0] = (r21[0] * norm[2]) + (r22[0] * tau1[2]) + (r23[0] * tau2[2]);
  s23[1] = (r21[1] * norm[2]) + (r22[1] * tau1[2]) + (r23[1] * tau2[2]);
  s23[2] = (r21[2] * norm[2]) + (r22[2] * tau1[2]) + (r23[2] * tau2[2]);

  s31[0] = (r31[0] * norm[0]) + (r32[0] * tau1[0]) + (r33[0] * tau2[0]);
  s31[1] = (r31[1] * norm[0]) + (r32[1] * tau1[0]) + (r33[1] * tau2[0]);
  s31[2] = (r31[2] * norm[0]) + (r32[2] * tau1[0]) + (r33[2] * tau2[0]);

  s32[0] = (r31[0] * norm[1]) + (r32[0] * tau1[1]) + (r33[0] * tau2[1]);
  s32[1] = (r31[1] * norm[1]) + (r32[1] * tau1[1]) + (r33[1] * tau2[1]);
  s32[2] = (r31[2] * norm[1]) + (r32[2] * tau1[1]) + (r33[2] * tau2[1]);

  s33[0] = (r31[0] * norm[2]) + (r32[0] * tau1[2]) + (r33[0] * tau2[2]);
  s33[1] = (r31[1] * norm[2]) + (r32[1] * tau1[2]) + (r33[1] * tau2[2]);
  s33[2] = (r31[2] * norm[2]) + (r32[2] * tau1[2]) + (r33[2] * tau2[2]);

  // Rotate spatial metric tensor derivative back to global coordinate frame.
  qglobal[19] = (s11[0] * norm[0]) + (s21[0] * tau1[0]) + (s31[0] * tau2[0]);
  qglobal[20] = (s11[1] * norm[0]) + (s21[1] * tau1[0]) + (s31[1] * tau2[0]);
  qglobal[21] = (s11[2] * norm[0]) + (s21[2] * tau1[0]) + (s31[2] * tau2[0]);

  qglobal[22] = (s12[0] * norm[0]) + (s22[0] * tau1[0]) + (s32[0] * tau2[0]);
  qglobal[23] = (s12[1] * norm[0]) + (s22[1] * tau1[0]) + (s32[1] * tau2[0]);
  qglobal[24] = (s12[2] * norm[0]) + (s22[2] * tau1[0]) + (s32[2] * tau2[0]);

  qglobal[25] = (s13[0] * norm[0]) + (s23[0] * tau1[0]) + (s33[0] * tau2[0]);
  qglobal[26] = (s13[1] * norm[0]) + (s23[1] * tau1[0]) + (s33[1] * tau2[0]);
  qglobal[27] = (s13[2] * norm[0]) + (s23[2] * tau1[0]) + (s33[2] * tau2[0]);

  qglobal[28] = (s11[0] * norm[1]) + (s21[0] * tau1[1]) + (s31[0] * tau2[1]);
  qglobal[29] = (s11[1] * norm[1]) + (s21[1] * tau1[1]) + (s31[1] * tau2[1]);
  qglobal[30] = (s11[2] * norm[1]) + (s21[2] * tau1[1]) + (s31[2] * tau2[1]);

  qglobal[31] = (s12[0] * norm[1]) + (s22[0] * tau1[1]) + (s32[0] * tau2[1]);
  qglobal[32] = (s12[1] * norm[1]) + (s22[1] * tau1[1]) + (s32[1] * tau2[1]);
  qglobal[33] = (s12[2] * norm[1]) + (s22[2] * tau1[1]) + (s32[2] * tau2[1]);

  qglobal[34] = (s13[0] * norm[1]) + (s23[0] * tau1[1]) + (s33[0] * tau2[1]);
  qglobal[35] = (s13[1] * norm[1]) + (s23[1] * tau1[1]) + (s33[1] * tau2[1]);
  qglobal[36] = (s13[2] * norm[1]) + (s23[2] * tau1[1]) + (s33[2] * tau2[1]);

  qglobal[37] = (s11[0] * norm[2]) + (s21[0] * tau1[2]) + (s31[0] * tau2[2]);
  qglobal[38] = (s11[1] * norm[2]) + (s21[1] * tau1[2]) + (s31[1] * tau2[2]);
  qglobal[39] = (s11[2] * norm[2]) + (s21[2] * tau1[2]) + (s31[2] * tau2[2]);

  qglobal[40] = (s12[0] * norm[2]) + (s22[0] * tau1[2]) + (s32[0] * tau2[2]);
  qglobal[41] = (s12[1] * norm[2]) + (s22[1] * tau1[2]) + (s32[1] * tau2[2]);
  qglobal[42] = (s12[2] * norm[2]) + (s22[2] * tau1[2]) + (s32[2] * tau2[2]);

  qglobal[43] = (s13[0] * norm[2]) + (s23[0] * tau1[2]) + (s33[0] * tau2[2]);
  qglobal[44] = (s13[1] * norm[2]) + (s23[1] * tau1[2]) + (s33[1] * tau2[2]);
  qglobal[45] = (s13[2] * norm[2]) + (s23[2] * tau1[2]) + (s33[2] * tau2[2]);

  qglobal[46] = (qlocal[46] * norm[0]) + (qlocal[47] * tau1[0]) + (qlocal[48] * tau2[0]);
  qglobal[47] = (qlocal[46] * norm[1]) + (qlocal[47] * tau1[1]) + (qlocal[48] * tau2[1]);
  qglobal[48] = (qlocal[46] * norm[2]) + (qlocal[47] * tau1[2]) + (qlocal[48] * tau2[2]);

  qglobal[49] = (qlocal[49] * norm[0]) + (qlocal[50] * tau1[0]) + (qlocal[51] * tau2[0]);
  qglobal[50] = (qlocal[49] * norm[1]) + (qlocal[50] * tau1[1]) + (qlocal[51] * tau2[1]);
  qglobal[51] = (qlocal[49] * norm[2]) + (qlocal[50] * tau1[2]) + (qlocal[51] * tau2[2]);

  qglobal[52] = (qlocal[52] * norm[0]) + (qlocal[53] * tau1[0]) + (qlocal[54] * tau2[0]);
  qglobal[53] = (qlocal[52] * norm[1]) + (qlocal[53] * tau1[1]) + (qlocal[54] * tau2[1]);
  qglobal[54] = (qlocal[52] * norm[2]) + (qlocal[53] * tau1[2]) + (qlocal[54] * tau2[2]);

  // Temporary arrays to store rotated shift derivative column vectors.
  double shiftder_r1[3], shiftder_r2[3], shiftder_r3[3];
  shiftder_r1[0] = (qlocal[55] * norm[0]) + (qlocal[56] * tau1[0]) + (qlocal[57] * tau2[0]);
  shiftder_r1[1] = (qlocal[55] * norm[1]) + (qlocal[56] * tau1[1]) + (qlocal[57] * tau2[1]);
  shiftder_r1[2] = (qlocal[55] * norm[2]) + (qlocal[56] * tau1[2]) + (qlocal[57] * tau2[2]);

  shiftder_r2[0] = (qlocal[58] * norm[0]) + (qlocal[59] * tau1[0]) + (qlocal[60] * tau2[0]);
  shiftder_r2[1] = (qlocal[58] * norm[1]) + (qlocal[59] * tau1[1]) + (qlocal[60] * tau2[1]);
  shiftder_r2[2] = (qlocal[58] * norm[2]) + (qlocal[59] * tau1[2]) + (qlocal[60] * tau2[2]);

  shiftder_r3[0] = (qlocal[61] * norm[0]) + (qlocal[62] * tau1[0]) + (qlocal[63] * tau2[0]);
  shiftder_r3[1] = (qlocal[61] * norm[1]) + (qlocal[62] * tau1[1]) + (qlocal[63] * tau2[1]);
  shiftder_r3[2] = (qlocal[61] * norm[2]) + (qlocal[62] * tau1[2]) + (qlocal[63] * tau2[2]);

  // Temporary arrays to store rotated shift derivative row vectors.
  double shiftder_v1[3], shiftder_v2[3], shiftder_v3[3];
  shiftder_v1[0] =
    (shiftder_r1[0] * norm[0]) + (shiftder_r2[0] * tau1[0]) + (shiftder_r3[0] * tau2[0]);
  shiftder_v1[1] =
    (shiftder_r1[0] * norm[1]) + (shiftder_r2[0] * tau1[1]) + (shiftder_r3[0] * tau2[1]);
  shiftder_v1[2] =
    (shiftder_r1[0] * norm[2]) + (shiftder_r2[0] * tau1[2]) + (shiftder_r3[0] * tau2[2]);

  shiftder_v2[0] =
    (shiftder_r1[1] * norm[0]) + (shiftder_r2[1] * tau1[0]) + (shiftder_r3[1] * tau2[0]);
  shiftder_v2[1] =
    (shiftder_r1[1] * norm[1]) + (shiftder_r2[1] * tau1[1]) + (shiftder_r3[1] * tau2[1]);
  shiftder_v2[2] =
    (shiftder_r1[1] * norm[2]) + (shiftder_r2[1] * tau1[2]) + (shiftder_r3[1] * tau2[2]);

  shiftder_v3[0] =
    (shiftder_r1[2] * norm[0]) + (shiftder_r2[2] * tau1[0]) + (shiftder_r3[2] * tau2[0]);
  shiftder_v3[1] =
    (shiftder_r1[2] * norm[1]) + (shiftder_r2[2] * tau1[1]) + (shiftder_r3[2] * tau2[1]);
  shiftder_v3[2] =
    (shiftder_r1[2] * norm[2]) + (shiftder_r2[2] * tau1[2]) + (shiftder_r3[2] * tau2[2]);

  // Rotate shift vector derivative back to global coordinate frame.
  qglobal[55] = shiftder_v1[0];
  qglobal[56] = shiftder_v2[0];
  qglobal[57] = shiftder_v3[0];
  qglobal[58] = shiftder_v1[1];
  qglobal[59] = shiftder_v2[1];
  qglobal[60] = shiftder_v3[1];
  qglobal[61] = shiftder_v1[2];
  qglobal[62] = shiftder_v2[2];
  qglobal[63] = shiftder_v3[2];

  for (int m = 64; m < meqn; m++) {
    qglobal[m] = qlocal[m];
  }
}

/**
 * Fluxes of the two states of a face, for the jump across it. The metric, the lapse and, under
 * the Gamma-driver, the shift are advected along the shift without a flux, by beta^n d_n q: in
 * their rows the jump is the advection speed at the average normal shift of the two states times
 * the jump of the state, -beta^n (q_r - q_l), which the flux of the right state takes.
 *
 * @param par Parameters of the system.
 * @param ql Left state in the frame.
 * @param qr Right state in the frame.
 * @param fl On output, the flux of the left state.
 * @param fr On output, the flux of the right state with the jump of the advected rows.
 */
GKYL_CU_DH static inline void
gkyl_vacuum_einstein_frame_face_fluxes(
  const struct gkyl_vacuum_einstein_frame_par *par, const double *ql, const double *qr, double *fl,
  double *fr
)
{
  gkyl_vacuum_einstein_frame_flux(par, ql, fl);
  gkyl_vacuum_einstein_frame_flux(par, qr, fr);
  double shift_n = 0.5 * (ql[52] + qr[52]);
  for (int m = 0; m < 10; m++) {
    fr[m] = fl[m] - shift_n * (qr[m] - ql[m]);
  }
  int num_shift = par->shift_condition == GKYL_GAMMA_DRIVER_SHIFT ? 3 : 0;
  for (int m = 52; m < 52 + num_shift; m++) {
    fr[m] = fl[m] - shift_n * (qr[m] - ql[m]);
  }
}

/**
 * Waves and speeds of the Lax flux: two waves that move with -+ the largest speed of the two
 * states along the normal, from the jump of the fluxes of
 * gkyl_vacuum_einstein_frame_face_fluxes; zero waves if a state is excised.
 *
 * @param par Parameters of the system.
 * @param ql Left state in the frame.
 * @param qr Right state in the frame.
 * @param waves On output, the two waves (64 components each).
 * @param s On output, their speeds.
 * @return Largest absolute speed.
 */
GKYL_CU_DH static inline double
gkyl_vacuum_einstein_frame_lax_waves(
  const struct gkyl_vacuum_einstein_frame_par *par, const double *ql, const double *qr,
  double *waves, double *s
)
{
  double excision_threshold = par->excision_threshold;
  int meqn = gkyl_vacuum_einstein_frame_num_equations(par);

  double sl = gkyl_vacuum_einstein_frame_max_abs_speed(par, ql, 1);
  double sr = gkyl_vacuum_einstein_frame_max_abs_speed(par, qr, 1);
  double amax = fmax(sl, sr);

  bool in_excision_region_l = gkyl_vacuum_einstein_frame_is_excised(excision_threshold, ql);
  bool in_excision_region_r = gkyl_vacuum_einstein_frame_is_excised(excision_threshold, qr);

  double *w0 = &waves[0], *w1 = &waves[meqn];
  if (!in_excision_region_l && !in_excision_region_r) {
    double fl[GKYL_VACUUM_EINSTEIN_FRAME_MAX_EQN], fr[GKYL_VACUUM_EINSTEIN_FRAME_MAX_EQN];
    gkyl_vacuum_einstein_frame_face_fluxes(par, ql, qr, fl, fr);

    for (int i = 0; i < meqn; i++) {
      w0[i] = 0.5 * ((qr[i] - ql[i]) - (fr[i] - fl[i]) / amax);
      w1[i] = 0.5 * ((qr[i] - ql[i]) + (fr[i] - fl[i]) / amax);
    }
  } else {
    for (int i = 0; i < meqn; i++) {
      w0[i] = 0.0;
      w1[i] = 0.0;
    }
  }

  s[0] = -amax;
  s[1] = amax;

  return s[1];
}

/**
 * Waves and speeds of the HLL flux: two waves that move with the smallest and the largest
 * characteristic speed of the two states along the normal, bounded by zero, and the middle state
 * from the jump of the fluxes of gkyl_vacuum_einstein_frame_face_fluxes; zero waves and speeds if
 * a state is excised.
 *
 * @param par Parameters of the system.
 * @param ql Left state in the frame.
 * @param qr Right state in the frame.
 * @param waves On output, the two waves (64 components each).
 * @param s On output, their speeds.
 * @return Largest absolute speed.
 */
GKYL_CU_DH static inline double
gkyl_vacuum_einstein_frame_hll_waves(
  const struct gkyl_vacuum_einstein_frame_par *par, const double *ql, const double *qr,
  double *waves, double *s
)
{
  double excision_threshold = par->excision_threshold;
  int meqn = gkyl_vacuum_einstein_frame_num_equations(par);
  enum gkyl_spacetime_slicing spacetime_slicing = par->spacetime_slicing;
  enum gkyl_spacetime_shift_condition shift_condition = par->shift_condition;
  double shift_driver_c = par->shift_driver_c;

  bool in_excision_region_l = gkyl_vacuum_einstein_frame_is_excised(excision_threshold, ql);
  bool in_excision_region_r = gkyl_vacuum_einstein_frame_is_excised(excision_threshold, qr);

  double *w0 = &waves[0], *w1 = &waves[meqn];
  if (!in_excision_region_l && !in_excision_region_r) {
    double lapse_l = ql[9];
    double shiftx_l = ql[52];

    double slicing_func_l = 0.0;
    if (spacetime_slicing == GKYL_GEODESIC_SLICING) {
      slicing_func_l = 0.0;
    } else if (spacetime_slicing == GKYL_HARMONIC_SLICING) {
      slicing_func_l = 1.0;
    } else if (spacetime_slicing == GKYL_1PLUSLOG_SLICING) {
      slicing_func_l = 2.0 / lapse_l;
    }

    double inv_spatial_metric_l[3][3];

    gkyl_vacuum_einstein_frame_inv_spatial_metric(ql, inv_spatial_metric_l);

    double lapse_r = qr[9];
    double shiftx_r = qr[52];

    double slicing_func_r = 0.0;
    if (spacetime_slicing == GKYL_GEODESIC_SLICING) {
      slicing_func_r = 0.0;
    } else if (spacetime_slicing == GKYL_HARMONIC_SLICING) {
      slicing_func_r = 1.0;
    } else if (spacetime_slicing == GKYL_1PLUSLOG_SLICING) {
      slicing_func_r = 2.0 / lapse_r;
    }

    double inv_spatial_metric_r[3][3];

    gkyl_vacuum_einstein_frame_inv_spatial_metric(qr, inv_spatial_metric_r);

    double fl[GKYL_VACUUM_EINSTEIN_FRAME_MAX_EQN], fr[GKYL_VACUUM_EINSTEIN_FRAME_MAX_EQN];
    gkyl_vacuum_einstein_frame_face_fluxes(par, ql, qr, fl, fr);

    double shift_mode_mu_l = 0.0, shift_mode_mu_r = 0.0;
    if (shift_condition == GKYL_GAMMA_DRIVER_SHIFT) {
      shift_mode_mu_l =
        gkyl_vacuum_einstein_frame_gamma_driver_mu(shift_driver_c, spacetime_slicing, lapse_l);
      shift_mode_mu_r =
        gkyl_vacuum_einstein_frame_gamma_driver_mu(shift_driver_c, spacetime_slicing, lapse_r);
    }

    // Bounds on the characteristic speeds of both states along the normal: 0, -beta^x,
    // -beta^x +- alpha sqrt(gamma^xx) (light cone), -beta^x +- alpha sqrt(f gamma^xx) (gauge) and,
    // under the Gamma-driver, -beta^x +- sqrt(mu gamma^xx) (shift), mu = c f alpha^2.
    double c_l = fmax(
      lapse_l * sqrt(fmax(1.0, slicing_func_l) * inv_spatial_metric_l[0][0]),
      sqrt(shift_mode_mu_l * inv_spatial_metric_l[0][0])
    );
    double c_r = fmax(
      lapse_r * sqrt(fmax(1.0, slicing_func_r) * inv_spatial_metric_r[0][0]),
      sqrt(shift_mode_mu_r * inv_spatial_metric_r[0][0])
    );
    double sl = fmin(0.0, fmin(-shiftx_l - c_l, -shiftx_r - c_r));
    double sr = fmax(0.0, fmax(-shiftx_l + c_l, -shiftx_r + c_r));

    for (int i = 0; i < meqn; i++) {
      double qm = ((sr * qr[i]) - (sl * ql[i]) + (fl[i] - fr[i])) / (sr - sl);
      w0[i] = qm - ql[i];
      w1[i] = qr[i] - qm;
    }

    s[0] = sl;
    s[1] = sr;
  } else {
    for (int i = 0; i < meqn; i++) {
      w0[i] = 0.0;
      w1[i] = 0.0;
    }

    s[0] = 0.0;
    s[1] = 0.0;
  }

  return fmax(fabs(s[0]), fabs(s[1]));
}

/**
 * Fluctuations of two waves.
 *
 * @param meqn Number of components (gkyl_vacuum_einstein_frame_num_equations).
 * @param waves Waves (64 components each).
 * @param s Their speeds.
 * @param amdq On output, the left-going fluctuation.
 * @param apdq On output, the right-going fluctuation.
 */
GKYL_CU_DH static inline void
gkyl_vacuum_einstein_frame_qfluct(
  int meqn, const double *waves, const double *s, double *amdq, double *apdq
)
{
  const double *w0 = &waves[0], *w1 = &waves[meqn];
  double s0m = fmin(0.0, s[0]), s1m = fmin(0.0, s[1]);
  double s0p = fmax(0.0, s[0]), s1p = fmax(0.0, s[1]);

  for (int i = 0; i < meqn; i++) {
    amdq[i] = (s0m * w0[i]) + (s1m * w1[i]);
    apdq[i] = (s0p * w0[i]) + (s1p * w1[i]);
  }
}

/**
 * Jump of the flux between two states in the frame (that of the fluxes of
 * gkyl_vacuum_einstein_frame_face_fluxes), zero if a state is excised.
 *
 * @param par Parameters of the system.
 * @param ql Left state in the frame.
 * @param qr Right state in the frame.
 * @param flux_jump On output, the jump of the flux.
 * @return Largest absolute speed of the two states along the normal.
 */
GKYL_CU_DH static inline double
gkyl_vacuum_einstein_frame_flux_jump(
  const struct gkyl_vacuum_einstein_frame_par *par, const double *ql, const double *qr,
  double *flux_jump
)
{
  double excision_threshold = par->excision_threshold;
  int meqn = gkyl_vacuum_einstein_frame_num_equations(par);

  bool in_excision_region_l = gkyl_vacuum_einstein_frame_is_excised(excision_threshold, ql);
  bool in_excision_region_r = gkyl_vacuum_einstein_frame_is_excised(excision_threshold, qr);

  if (!in_excision_region_l && !in_excision_region_r) {
    double fr[GKYL_VACUUM_EINSTEIN_FRAME_MAX_EQN], fl[GKYL_VACUUM_EINSTEIN_FRAME_MAX_EQN];
    gkyl_vacuum_einstein_frame_face_fluxes(par, ql, qr, fl, fr);

    for (int m = 0; m < meqn; m++) {
      flux_jump[m] = fr[m] - fl[m];
    }
  } else {
    for (int m = 0; m < meqn; m++) {
      flux_jump[m] = 0.0;
    }
  }

  double amaxl = gkyl_vacuum_einstein_frame_max_abs_speed(par, ql, 1);
  double amaxr = gkyl_vacuum_einstein_frame_max_abs_speed(par, qr, 1);

  return fmax(amaxl, amaxr);
}

// Characteristic decomposition at frozen coefficients. The flux depends on the metric, the lapse
// and the shift only through coefficients; with these frozen (at a state, or at the average of
// two) it is linear in the other fields, K, D, A, V and, under the Gamma-driver, B, which all
// advect with -beta^x. In the orthonormal frame of the face, the unit normal vector
// e_(0)^i = gamma^ix / sqrt(gamma^xx) and the tangents e_(1), e_(2) from the y and z axes by
// Gram-Schmidt (covariant indices contract with e_(a)^i, the index of the shift in B with
// theta^(a)_i = gamma_ij e_(a)^j), the characteristic fields and their speeds are, with tr K the
// trace, T = K_11 + K_22, S = D_011 + D_022, G_c = D_c00 + D_c11 + D_c22 - 2 V_c,
// l = A_0 + kappa V_0, kappa = 2 - 3 zeta / 2 (zeta = 1 for the Einstein evolution, 0 for Ricci),
// K and D the symmetric parts and the B terms under the Gamma-driver only:
//
//   light, -beta^x -+ alpha sqrt(gamma^xx) (8 each):
//     K_12 -+ D_012 - (B_1^2 + B_2^1) / alpha,
//     K_11 - K_22 -+ (D_011 - D_022) - 2 (B_1^1 - B_2^2) / alpha,
//     T -+ S +- zeta V_0 - 2 (B_1^1 + B_2^2) / alpha,
//     K_0a -+ (D_00a + A_a / 2 - G_a / 2) - 2 B_a^0 / alpha (a = 1, 2),
//     K_[ab] -+ D_0[ab] (ab = 01, 02, 12; the antisymmetric parts of the stored K and D);
//   gauge, -beta^x -+ alpha sqrt(f gamma^xx): sqrt(f) tr K -+ l;
//   shift (Gamma-driver), -beta^x -+ sqrt(mu gamma^xx):
//     B_0^a - B_a^0 +- sqrt(mu) G_a / 2 (a = 1, 2),
//     B_0^0 + B_1^1 + B_2^2 +- sqrt(mu) G_0 / 2 + p (tr K -+ l / sqrt(c f)),
//     p = alpha c / (2 (1 - c));
//   advected, -beta^x: D_a.. and D_a[..] (a = 1, 2), A_1, A_2, V_0, and B_a^i (Gamma-driver) or
//     V_1, V_2 and A_0 - f (D_000 + D_011 + D_022) (held shift);
//
// f the slicing function (1 harmonic, 2 / alpha 1+log) and mu = c f alpha^2. The metric, the lapse
// and the shift (and B under the held shift) are amplitudes of their own: the metric and the lapse
// move at -beta^x, as does the shift under the Gamma-driver; the held shift and B under it do not
// move. The amplitudes of a vector are, in order:
//
//   0-12: the metric (9 components), the lapse and the shift;
//   13-20: light at the lower speed (the five symmetric fields, then ab = 01, 02, 12);
//   21: gauge at the lower speed;
//   Gamma-driver: 22-24 shift at the lower speed (a = 1, 2, then the trace field), 25-51 advected
//     (D_1.. and D_2.. in the order 00, 01, 02, 11, 12, 22, A_1, A_2, V_0, B_1^i, B_2^i, then
//     D_1[..] and D_2[..]), 52-54 shift and 55 gauge at the higher speed, 56-63 light at the
//     higher speed;
//   held shift: 22-45 advected (D_1.., D_2.., A_1, A_2, V_0, V_1, V_2, A_0 - f tr D_0, D_1[..],
//     D_2[..]), 46 gauge and 47-54 light at the higher speed, 55-63 B.
//
// The decomposition needs a positive lapse, f > 0 (not geodesic slicing) and, under the
// Gamma-driver, 0 < c < 1.

// Frozen coefficients of the characteristic decomposition.
struct gkyl_vacuum_einstein_frame_eig {
  double e[3][3]; // Frame vectors e_(a)^i, e[0] the unit normal vector.
  double theta[3][3]; // Dual covectors theta^(a)_i = gamma_ij e_(a)^j.
  double norm_len; // sqrt(gamma^xx).
  double shift_n; // Shift along the normal coordinate, beta^x.
  double lapse; // Lapse.
  double slicing_func; // Slicing function f.
  double sqrt_slicing_func; // sqrt(f).
  double zeta; // 1 for the Einstein evolution, 0 for Ricci.
  double kappa; // 2 - 3 zeta / 2.
  bool gamma_driver; // Whether the shift is the Gamma-driver.
  bool z4; // Whether the evolution is Z4 (65 amplitudes).
  double sqrt_cf; // sqrt(c f) (Gamma-driver).
  double sqrt_mu; // sqrt(mu) = alpha sqrt(c f) (Gamma-driver).
  double driver_p; // alpha c / (2 (1 - c)) (Gamma-driver).
};

/**
 * Frozen coefficients of the characteristic decomposition at a state: its metric, lapse and shift.
 *
 * @param par Parameters of the system.
 * @param q State in the frame.
 * @param eig On output, the coefficients.
 */
GKYL_CU_DH static inline void
gkyl_vacuum_einstein_frame_eig_state(
  const struct gkyl_vacuum_einstein_frame_par *par, const double *q,
  struct gkyl_vacuum_einstein_frame_eig *eig
)
{
  double inv_spatial_metric[3][3];
  gkyl_vacuum_einstein_frame_inv_spatial_metric(q, inv_spatial_metric);
  double norm_len = sqrt(inv_spatial_metric[0][0]);

  // e_(0): gamma^ix / sqrt(gamma^xx); e_(1): the y axis; e_(2): the z axis less its projection on
  // e_(1), (0, -gamma_yz / gamma_yy, 1), each of unit length.
  double len1 = sqrt(q[4]);
  double tan2_y = -q[5] / q[4];
  double len2 = sqrt(q[8] - q[5] * q[5] / q[4]);
  for (int i = 0; i < 3; i++) {
    eig->e[0][i] = inv_spatial_metric[i][0] / norm_len;
  }
  eig->e[1][0] = 0.0;
  eig->e[1][1] = 1.0 / len1;
  eig->e[1][2] = 0.0;
  eig->e[2][0] = 0.0;
  eig->e[2][1] = tan2_y / len2;
  eig->e[2][2] = 1.0 / len2;
  for (int a = 0; a < 3; a++) {
    for (int i = 0; i < 3; i++) {
      eig->theta[a][i] = 0.0;
      for (int j = 0; j < 3; j++) {
        eig->theta[a][i] += q[3 * i + j] * eig->e[a][j];
      }
    }
  }

  eig->norm_len = norm_len;
  eig->shift_n = q[52];
  eig->lapse = q[9];
  eig->slicing_func = par->spacetime_slicing == GKYL_HARMONIC_SLICING ? 1.0 :
                      par->spacetime_slicing == GKYL_1PLUSLOG_SLICING ? 2.0 / q[9] :
                                                                        0.0;
  eig->sqrt_slicing_func = sqrt(eig->slicing_func);
  eig->zeta = par->spacetime_evolution == GKYL_EINSTEIN_EVOLUTION ? 1.0 : 0.0;
  eig->kappa = 2.0 - 1.5 * eig->zeta;
  eig->gamma_driver = par->shift_condition == GKYL_GAMMA_DRIVER_SHIFT;
  eig->z4 = par->spacetime_evolution == GKYL_Z4_EVOLUTION;
  double c = eig->gamma_driver ? par->shift_driver_c : 0.0;
  eig->sqrt_cf = sqrt(c * eig->slicing_func);
  eig->sqrt_mu = q[9] * eig->sqrt_cf;
  eig->driver_p = q[9] * c / (2.0 * (1.0 - c));
}

/**
 * Frozen coefficients of the characteristic decomposition at the average of the metric, the lapse
 * and the shift of two states.
 *
 * @param par Parameters of the system.
 * @param ql Left state in the frame.
 * @param qr Right state in the frame.
 * @param eig On output, the coefficients.
 */
GKYL_CU_DH static inline void
gkyl_vacuum_einstein_frame_eig_avg(
  const struct gkyl_vacuum_einstein_frame_par *par, const double *ql, const double *qr,
  struct gkyl_vacuum_einstein_frame_eig *eig
)
{
  double avg[GKYL_VACUUM_EINSTEIN_FRAME_MAX_EQN] = {0.0};
  for (int m = 0; m < 10; m++) {
    avg[m] = 0.5 * (ql[m] + qr[m]);
  }
  for (int m = 52; m < 55; m++) {
    avg[m] = 0.5 * (ql[m] + qr[m]);
  }
  gkyl_vacuum_einstein_frame_eig_state(par, avg, eig);
}

/**
 * Index of the amplitude of V_(0) among the advected fields (36 under the held shift, 39 under the
 * Gamma-driver), which holds Theta - V_(0) under the Z4 evolution.
 *
 * @param gamma_driver Whether the shift is the Gamma-driver.
 * @return Index of the amplitude.
 */
GKYL_CU_DH static inline int
gkyl_vacuum_einstein_frame_z4_slot(bool gamma_driver)
{
  return (gamma_driver ? 25 : 22) + 14;
}

/**
 * Speeds of the characteristic amplitudes (in the order of gkyl_vacuum_einstein_frame_char_amp).
 *
 * @param eig Frozen coefficients.
 * @param s On output, the speeds (64, or 65 under the Z4 evolution).
 */
GKYL_CU_DH static inline void
gkyl_vacuum_einstein_frame_char_speeds(const struct gkyl_vacuum_einstein_frame_eig *eig, double *s)
{
  double adv = -eig->shift_n, len = eig->norm_len;
  double light = len * eig->lapse, gauge = len * eig->lapse * eig->sqrt_slicing_func;
  double shift = len * eig->sqrt_mu;
  // The metric and the lapse are advected along the shift, and so is the shift under the
  // Gamma-driver; the held shift does not move.
  for (int m = 0; m < 10; m++) {
    s[m] = adv;
  }
  for (int m = 10; m < 13; m++) {
    s[m] = eig->gamma_driver ? adv : 0.0;
  }
  for (int m = 13; m < 21; m++) {
    s[m] = adv - light;
  }
  s[21] = adv - gauge;
  if (eig->gamma_driver) {
    for (int m = 22; m < 25; m++) {
      s[m] = adv - shift;
    }
    for (int m = 25; m < 52; m++) {
      s[m] = adv;
    }
    for (int m = 52; m < 55; m++) {
      s[m] = adv + shift;
    }
    s[55] = adv + gauge;
    for (int m = 56; m < 64; m++) {
      s[m] = adv + light;
    }
  } else {
    for (int m = 22; m < 46; m++) {
      s[m] = adv;
    }
    s[46] = adv + gauge;
    for (int m = 47; m < 55; m++) {
      s[m] = adv + light;
    }
    for (int m = 55; m < 64; m++) {
      s[m] = 0.0;
    }
  }
  if (eig->z4) {
    // The energy pair Theta -+ V_(0), in the slot of V_(0) and at 64.
    s[gkyl_vacuum_einstein_frame_z4_slot(eig->gamma_driver)] = adv - light;
    s[64] = adv + light;
  }
}

/**
 * Family of a characteristic amplitude (in the order of gkyl_vacuum_einstein_frame_char_amp): 0
 * the shift and B under the held shift (speed 0), 1 the advected derivative fields, 2 and 3 light
 * at the lower and the higher speed, 4 and 5 gauge, 6 and 7 shift (Gamma-driver), 8 the metric and
 * the lapse and 9 the shift under the Gamma-driver (8 and 9 advected at the speed of family 1).
 *
 * @param gamma_driver Whether the shift is the Gamma-driver.
 * @param z4 Whether the evolution is Z4 (the energy pair Theta -+ V_(0) in the light families).
 * @param m Index of the amplitude.
 * @return Family of the amplitude.
 */
GKYL_CU_DH static inline int
gkyl_vacuum_einstein_frame_char_family(bool gamma_driver, bool z4, int m)
{
  if (z4 && m == gkyl_vacuum_einstein_frame_z4_slot(gamma_driver)) {
    return 2;
  } else if (z4 && m == 64) {
    return 3;
  }
  if (m < 10) {
    return 8;
  } else if (m < 13) {
    return gamma_driver ? 9 : 0;
  } else if (m < 21) {
    return 2;
  } else if (m == 21) {
    return 4;
  }
  if (gamma_driver) {
    return m < 25 ? 6 : m < 52 ? 1 : m < 55 ? 7 : m == 55 ? 5 : 3;
  } else {
    return m < 46 ? 1 : m == 46 ? 5 : m < 55 ? 3 : 0;
  }
}

/**
 * Components of a rank-2 tensor in the frame: out[a][b] = m1[a][i] m2[b][j] in[3 i + j].
 *
 * @param m1 Frame of the first index.
 * @param m2 Frame of the second index.
 * @param in Tensor (9 components).
 * @param out On output, its frame components.
 */
GKYL_CU_DH static inline void
gkyl_vacuum_einstein_frame_tensor2(
  const double m1[3][3], const double m2[3][3], const double *in, double out[3][3]
)
{
  double half[3][3];
  for (int i = 0; i < 3; i++) {
    for (int b = 0; b < 3; b++) {
      half[i][b] = 0.0;
      for (int j = 0; j < 3; j++) {
        half[i][b] += m2[b][j] * in[3 * i + j];
      }
    }
  }
  for (int a = 0; a < 3; a++) {
    for (int b = 0; b < 3; b++) {
      out[a][b] = 0.0;
      for (int i = 0; i < 3; i++) {
        out[a][b] += m1[a][i] * half[i][b];
      }
    }
  }
}

/**
 * Components of a rank-3 tensor in the frame: out[c][a][b] = m[c][k] m[a][i] m[b][j]
 * in[9 k + 3 i + j].
 *
 * @param m Frame of the three indices.
 * @param in Tensor (27 components).
 * @param out On output, its frame components.
 */
GKYL_CU_DH static inline void
gkyl_vacuum_einstein_frame_tensor3(const double m[3][3], const double *in, double out[3][3][3])
{
  double first[3][3][3];
  for (int c = 0; c < 3; c++) {
    for (int i = 0; i < 3; i++) {
      for (int j = 0; j < 3; j++) {
        first[c][i][j] = 0.0;
        for (int k = 0; k < 3; k++) {
          first[c][i][j] += m[c][k] * in[9 * k + 3 * i + j];
        }
      }
    }
  }
  for (int c = 0; c < 3; c++) {
    gkyl_vacuum_einstein_frame_tensor2(m, m, &first[c][0][0], out[c]);
  }
}

/**
 * Characteristic amplitudes of a vector (a jump of states, or a flux) at frozen coefficients.
 *
 * @param eig Frozen coefficients.
 * @param dq Vector in the frame (64 components, or 65 under the Z4 evolution).
 * @param amp On output, its amplitudes (as many).
 */
GKYL_CU_DH static inline void
gkyl_vacuum_einstein_frame_char_amp(
  const struct gkyl_vacuum_einstein_frame_eig *eig, const double *dq, double *amp
)
{
  bool driver = eig->gamma_driver;
  double k_fr[3][3], d_fr[3][3][3], a_fr[3], v_fr[3], b_fr[3][3] = {{0.0}};
  gkyl_vacuum_einstein_frame_tensor2(eig->e, eig->e, &dq[10], k_fr);
  gkyl_vacuum_einstein_frame_tensor3(eig->e, &dq[19], d_fr);
  for (int a = 0; a < 3; a++) {
    a_fr[a] = 0.0;
    v_fr[a] = 0.0;
    for (int i = 0; i < 3; i++) {
      a_fr[a] += eig->e[a][i] * dq[46 + i];
      v_fr[a] += eig->e[a][i] * dq[49 + i];
    }
  }
  if (driver) {
    gkyl_vacuum_einstein_frame_tensor2(eig->e, eig->theta, &dq[55], b_fr);
  }
  // Z4: the energy pair Theta -+ V_(0) apart, the other fields are those of the Ricci evolution in
  // K_00 - 2 Theta, D_000 - 2 V_(0) and V_(0) = 0.
  double z4_theta = 0.0, z4_v0 = 0.0;
  if (eig->z4) {
    z4_theta = dq[64];
    z4_v0 = v_fr[0];
    k_fr[0][0] -= 2.0 * z4_theta;
    d_fr[0][0][0] -= 2.0 * z4_v0;
    v_fr[0] = 0.0;
  }

  // Symmetric and antisymmetric parts of K and of D in its last two indices.
  double k_sym[3][3], k_anti[3][3], d_sym[3][3][3], d_anti[3][3][3];
  for (int a = 0; a < 3; a++) {
    for (int b = 0; b < 3; b++) {
      k_sym[a][b] = 0.5 * (k_fr[a][b] + k_fr[b][a]);
      k_anti[a][b] = 0.5 * (k_fr[a][b] - k_fr[b][a]);
      for (int c = 0; c < 3; c++) {
        d_sym[c][a][b] = 0.5 * (d_fr[c][a][b] + d_fr[c][b][a]);
        d_anti[c][a][b] = 0.5 * (d_fr[c][a][b] - d_fr[c][b][a]);
      }
    }
  }

  double alpha = eig->lapse, inv_alpha = 1.0 / alpha;
  double trace_k = k_sym[0][0] + k_sym[1][1] + k_sym[2][2];
  double trace_t = k_sym[1][1] + k_sym[2][2], trace_s = d_sym[0][1][1] + d_sym[0][2][2];
  double trace_d[3], christoffel[3];
  for (int c = 0; c < 3; c++) {
    trace_d[c] = d_sym[c][0][0] + d_sym[c][1][1] + d_sym[c][2][2];
    christoffel[c] = trace_d[c] - 2.0 * v_fr[c];
  }
  double gauge_l = a_fr[0] + eig->kappa * v_fr[0];

  for (int m = 0; m < 10; m++) {
    amp[m] = dq[m];
  }
  for (int m = 0; m < 3; m++) {
    amp[10 + m] = dq[52 + m];
  }

  int pair[3][2] = {{0, 1}, {0, 2}, {1, 2}};
  for (int side = 0; side < 2; side++) {
    double sign = side == 0 ? -1.0 : 1.0;
    double *light = side == 0 ? &amp[13] : driver ? &amp[56] : &amp[47];
    light[0] = k_sym[1][2] + sign * d_sym[0][1][2] - (b_fr[1][2] + b_fr[2][1]) * inv_alpha;
    light[1] = (k_sym[1][1] - k_sym[2][2]) + sign * (d_sym[0][1][1] - d_sym[0][2][2]) -
               2.0 * (b_fr[1][1] - b_fr[2][2]) * inv_alpha;
    light[2] = trace_t + sign * trace_s - sign * eig->zeta * v_fr[0] -
               2.0 * (b_fr[1][1] + b_fr[2][2]) * inv_alpha;
    for (int a = 1; a < 3; a++) {
      light[2 + a] = k_sym[0][a] + sign * (d_sym[0][0][a] + 0.5 * a_fr[a] - 0.5 * christoffel[a]) -
                     2.0 * b_fr[a][0] * inv_alpha;
    }
    for (int n = 0; n < 3; n++) {
      int a = pair[n][0], b = pair[n][1];
      light[5 + n] = k_anti[a][b] + sign * d_anti[0][a][b];
    }

    double *gauge = side == 0 ? &amp[21] : driver ? &amp[55] : &amp[46];
    gauge[0] = eig->sqrt_slicing_func * trace_k + sign * gauge_l;

    if (driver) {
      double *shift = side == 0 ? &amp[22] : &amp[52];
      for (int a = 1; a < 3; a++) {
        shift[a - 1] = b_fr[0][a] - b_fr[a][0] - sign * 0.5 * eig->sqrt_mu * christoffel[a];
      }
      shift[2] = b_fr[0][0] + b_fr[1][1] + b_fr[2][2] - sign * 0.5 * eig->sqrt_mu * christoffel[0] +
                 eig->driver_p * (trace_k + sign * gauge_l / eig->sqrt_cf);
    }
  }

  double *adv = &amp[driver ? 25 : 22];
  int pos = 0;
  for (int c = 1; c < 3; c++) {
    for (int a = 0; a < 3; a++) {
      for (int b = a; b < 3; b++) {
        adv[pos++] = d_sym[c][a][b];
      }
    }
  }
  adv[pos++] = a_fr[1];
  adv[pos++] = a_fr[2];
  adv[pos++] = eig->z4 ? z4_theta - z4_v0 : v_fr[0];
  if (driver) {
    for (int a = 1; a < 3; a++) {
      for (int i = 0; i < 3; i++) {
        adv[pos++] = b_fr[a][i];
      }
    }
  } else {
    adv[pos++] = v_fr[1];
    adv[pos++] = v_fr[2];
    adv[pos++] = a_fr[0] - eig->slicing_func * trace_d[0];
  }
  for (int c = 1; c < 3; c++) {
    for (int n = 0; n < 3; n++) {
      adv[pos++] = d_anti[c][pair[n][0]][pair[n][1]];
    }
  }

  if (!driver) {
    for (int m = 55; m < 64; m++) {
      amp[m] = dq[m];
    }
  }
  if (eig->z4) {
    amp[64] = z4_theta + z4_v0;
  }
}

/**
 * Vector from its characteristic amplitudes at frozen coefficients (the inverse of
 * gkyl_vacuum_einstein_frame_char_amp).
 *
 * @param eig Frozen coefficients.
 * @param amp Amplitudes (64, or 65 under the Z4 evolution).
 * @param dq On output, the vector in the frame (as many components).
 */
GKYL_CU_DH static inline void
gkyl_vacuum_einstein_frame_char_recomp(
  const struct gkyl_vacuum_einstein_frame_eig *eig, const double *amp, double *dq
)
{
  bool driver = eig->gamma_driver;
  double alpha = eig->lapse;
  const double *lo_light = &amp[13], *hi_light = driver ? &amp[56] : &amp[47];
  double lo_gauge = amp[21], hi_gauge = driver ? amp[55] : amp[46];
  double light_sum[8], light_dif[8];
  for (int n = 0; n < 8; n++) {
    light_sum[n] = 0.5 * (hi_light[n] + lo_light[n]);
    light_dif[n] = 0.5 * (hi_light[n] - lo_light[n]);
  }
  double gauge_sum = 0.5 * (hi_gauge + lo_gauge), gauge_dif = 0.5 * (hi_gauge - lo_gauge);

  double k_sym[3][3] = {{0.0}}, k_anti[3][3] = {{0.0}};
  double d_sym[3][3][3] = {{{0.0}}}, d_anti[3][3][3] = {{{0.0}}};
  double a_fr[3], v_fr[3], b_fr[3][3] = {{0.0}};
  double trace_d[3], christoffel[3];

  // Advected fields.
  const double *adv = &amp[driver ? 25 : 22];
  int pos = 0;
  for (int c = 1; c < 3; c++) {
    for (int a = 0; a < 3; a++) {
      for (int b = a; b < 3; b++) {
        d_sym[c][a][b] = adv[pos];
        d_sym[c][b][a] = adv[pos];
        pos++;
      }
    }
  }
  a_fr[1] = adv[pos++];
  a_fr[2] = adv[pos++];
  v_fr[0] = adv[pos++];
  // Z4: the energy pair gives Theta and V_(0); the other fields recompose as in the Ricci evolution
  // with V_(0) = 0, into K_00 - 2 Theta and D_000 - 2 V_(0).
  double z4_theta = 0.0, z4_v0 = 0.0;
  if (eig->z4) {
    z4_theta = 0.5 * (amp[64] + v_fr[0]);
    z4_v0 = 0.5 * (amp[64] - v_fr[0]);
    v_fr[0] = 0.0;
  }
  double lapse_combination = 0.0;
  if (driver) {
    for (int a = 1; a < 3; a++) {
      for (int i = 0; i < 3; i++) {
        b_fr[a][i] = adv[pos++];
      }
    }
  } else {
    v_fr[1] = adv[pos++];
    v_fr[2] = adv[pos++];
    lapse_combination = adv[pos++];
  }
  int pair[3][2] = {{0, 1}, {0, 2}, {1, 2}};
  for (int c = 1; c < 3; c++) {
    for (int n = 0; n < 3; n++) {
      int a = pair[n][0], b = pair[n][1];
      d_anti[c][a][b] = adv[pos];
      d_anti[c][b][a] = -adv[pos];
      pos++;
    }
  }
  for (int c = 1; c < 3; c++) {
    trace_d[c] = d_sym[c][0][0] + d_sym[c][1][1] + d_sym[c][2][2];
  }

  // Tangential shift fields (Gamma-driver) or the tangential auxiliary vector (held shift).
  if (driver) {
    const double *lo_shift = &amp[22], *hi_shift = &amp[52];
    for (int a = 1; a < 3; a++) {
      christoffel[a] = -(hi_shift[a - 1] - lo_shift[a - 1]) / eig->sqrt_mu;
      v_fr[a] = 0.5 * (trace_d[a] - christoffel[a]);
      b_fr[0][a] = 0.5 * (hi_shift[a - 1] + lo_shift[a - 1]) + b_fr[a][0];
    }
  } else {
    for (int a = 1; a < 3; a++) {
      christoffel[a] = trace_d[a] - 2.0 * v_fr[a];
    }
  }

  // Gauge.
  double trace_k = gauge_sum / eig->sqrt_slicing_func, gauge_l = gauge_dif;
  a_fr[0] = gauge_l - eig->kappa * v_fr[0];

  // Light.
  k_sym[1][2] = light_sum[0] + (b_fr[1][2] + b_fr[2][1]) / alpha;
  d_sym[0][1][2] = light_dif[0];
  double k_dif = light_sum[1] + 2.0 * (b_fr[1][1] - b_fr[2][2]) / alpha;
  double d_dif = light_dif[1];
  double trace_t = light_sum[2] + 2.0 * (b_fr[1][1] + b_fr[2][2]) / alpha;
  double trace_s = light_dif[2] + eig->zeta * v_fr[0];
  k_sym[1][1] = 0.5 * (trace_t + k_dif);
  k_sym[2][2] = 0.5 * (trace_t - k_dif);
  d_sym[0][1][1] = 0.5 * (trace_s + d_dif);
  d_sym[0][2][2] = 0.5 * (trace_s - d_dif);
  k_sym[0][0] = trace_k - trace_t;
  for (int a = 1; a < 3; a++) {
    k_sym[0][a] = light_sum[2 + a] + 2.0 * b_fr[a][0] / alpha;
    d_sym[0][0][a] = light_dif[2 + a] - 0.5 * a_fr[a] + 0.5 * christoffel[a];
  }
  for (int n = 0; n < 3; n++) {
    int a = pair[n][0], b = pair[n][1];
    k_anti[a][b] = light_sum[5 + n];
    k_anti[b][a] = -light_sum[5 + n];
    d_anti[0][a][b] = light_dif[5 + n];
    d_anti[0][b][a] = -light_dif[5 + n];
  }

  // Normal trace of D: from the normal shift field (Gamma-driver) or from A_0 - f tr D_0 (held).
  double trace_d0 = 0.0;
  if (driver) {
    double lo_s0 = amp[24], hi_s0 = amp[54];
    double christoffel0 =
      (2.0 * eig->driver_p * gauge_l / eig->sqrt_cf - (hi_s0 - lo_s0)) / eig->sqrt_mu;
    trace_d0 = christoffel0 + 2.0 * v_fr[0];
    b_fr[0][0] = 0.5 * (hi_s0 + lo_s0) - b_fr[1][1] - b_fr[2][2] - eig->driver_p * trace_k;
  } else {
    trace_d0 = (a_fr[0] - lapse_combination) / eig->slicing_func;
  }
  d_sym[0][0][0] = trace_d0 - d_sym[0][1][1] - d_sym[0][2][2];

  for (int a = 0; a < 3; a++) {
    for (int b = a + 1; b < 3; b++) {
      k_sym[b][a] = k_sym[a][b];
      d_sym[0][b][a] = d_sym[0][a][b];
    }
  }

  if (eig->z4) {
    k_sym[0][0] += 2.0 * z4_theta;
    d_sym[0][0][0] += 2.0 * z4_v0;
    v_fr[0] = z4_v0;
  }

  // Back to the coordinate components: covariant indices contract with theta, the index of the
  // shift in B with e.
  double k_fr[9], d_fr[27], b_frame[9];
  for (int a = 0; a < 3; a++) {
    for (int b = 0; b < 3; b++) {
      k_fr[3 * a + b] = k_sym[a][b] + k_anti[a][b];
      b_frame[3 * a + b] = b_fr[a][b];
      for (int c = 0; c < 3; c++) {
        d_fr[9 * c + 3 * a + b] = d_sym[c][a][b] + d_anti[c][a][b];
      }
    }
  }
  double theta_t[3][3], e_t[3][3];
  for (int a = 0; a < 3; a++) {
    for (int i = 0; i < 3; i++) {
      theta_t[i][a] = eig->theta[a][i];
      e_t[i][a] = eig->e[a][i];
    }
  }
  double k_co[3][3], d_co[3][3][3];
  gkyl_vacuum_einstein_frame_tensor2(theta_t, theta_t, k_fr, k_co);
  gkyl_vacuum_einstein_frame_tensor3(theta_t, d_fr, d_co);
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      dq[10 + 3 * i + j] = k_co[i][j];
      for (int k = 0; k < 3; k++) {
        dq[19 + 9 * i + 3 * j + k] = d_co[i][j][k];
      }
    }
    dq[46 + i] = 0.0;
    dq[49 + i] = 0.0;
    for (int a = 0; a < 3; a++) {
      dq[46 + i] += theta_t[i][a] * a_fr[a];
      dq[49 + i] += theta_t[i][a] * v_fr[a];
    }
  }

  for (int m = 0; m < 10; m++) {
    dq[m] = amp[m];
  }
  for (int m = 0; m < 3; m++) {
    dq[52 + m] = amp[10 + m];
  }
  if (driver) {
    double b_co[3][3];
    gkyl_vacuum_einstein_frame_tensor2(theta_t, e_t, b_frame, b_co);
    for (int k = 0; k < 3; k++) {
      for (int i = 0; i < 3; i++) {
        dq[55 + 3 * k + i] = b_co[k][i];
      }
    }
  } else {
    for (int m = 55; m < 64; m++) {
      dq[m] = amp[m];
    }
  }
  if (eig->z4) {
    dq[64] = z4_theta;
  }
}

/**
 * Waves and speeds of the Roe flux: the characteristic decomposition of the jump at the average
 * of the metric, the lapse and the shift of the two states (gkyl_vacuum_einstein_frame_eig_avg),
 * in ten waves, one per family (gkyl_vacuum_einstein_frame_char_family), and two correction waves
 * at -+ S, S the largest speed of the two states and of the average. The waves are, in order: the
 * families 0 to 7 (speed 0, advected derivative fields, light, gauge and shift, the last two zero
 * under the held shift), the two correction waves (8 and 9), the jump of the metric and of the
 * lapse (10) and the jump of the shift under the Gamma-driver (11, zero under the held shift),
 * both at the advection speed. With the coefficients frozen the waves of the families times their
 * speeds give the jump of the flux (gkyl_vacuum_einstein_frame_face_fluxes) less a residual r,
 * which comes from the change of the metric, the lapse and the shift across the face at fixed K,
 * D, A, V (and B). The correction waves are (t / S^2 -+ r / S) / 2 and t / S^2 is taken from the
 * first wave, with t = A r + a F_b (delta b): A the frozen Jacobian, b the advected variables, a
 * their advection speed and F_b (delta b) the change of the flux of the other variables with b
 * across the face. The twelve waves sum to the jump, their speeds times them to the jump of the
 * flux, and their squared speeds times them to the rate of change of the jump of the flux. Zero
 * waves and speeds if a state is excised.
 *
 * @param par Parameters of the system.
 * @param ql Left state in the frame.
 * @param qr Right state in the frame.
 * @param waves On output, the twelve waves (gkyl_vacuum_einstein_frame_num_equations components
 *   each).
 * @param s On output, their speeds.
 * @return Largest absolute speed.
 */
GKYL_CU_DH static inline double
gkyl_vacuum_einstein_frame_roe_waves(
  const struct gkyl_vacuum_einstein_frame_par *par, const double *ql, const double *qr,
  double *waves, double *s
)
{
  int meqn = gkyl_vacuum_einstein_frame_num_equations(par);
  for (int p = 0; p < 12; p++) {
    s[p] = 0.0;
    for (int m = 0; m < meqn; m++) {
      waves[meqn * p + m] = 0.0;
    }
  }
  if (gkyl_vacuum_einstein_frame_is_excised(par->excision_threshold, ql) ||
      gkyl_vacuum_einstein_frame_is_excised(par->excision_threshold, qr)) {
    return 0.0;
  }

  struct gkyl_vacuum_einstein_frame_eig eig;
  gkyl_vacuum_einstein_frame_eig_avg(par, ql, qr, &eig);

  double delta[GKYL_VACUUM_EINSTEIN_FRAME_MAX_EQN], amp[GKYL_VACUUM_EINSTEIN_FRAME_MAX_EQN],
    speeds[GKYL_VACUUM_EINSTEIN_FRAME_MAX_EQN];
  for (int m = 0; m < meqn; m++) {
    delta[m] = qr[m] - ql[m];
  }
  gkyl_vacuum_einstein_frame_char_amp(&eig, delta, amp);
  gkyl_vacuum_einstein_frame_char_speeds(&eig, speeds);

  // One wave per family, and its speed.
  const int family_wave[10] = {0, 1, 2, 3, 4, 5, 6, 7, 10, 11};
  for (int f = 0; f < 10; f++) {
    int p = family_wave[f];
    double amp_p[GKYL_VACUUM_EINSTEIN_FRAME_MAX_EQN];
    for (int m = 0; m < meqn; m++) {
      bool in_family = gkyl_vacuum_einstein_frame_char_family(eig.gamma_driver, eig.z4, m) == f;
      amp_p[m] = in_family ? amp[m] : 0.0;
      if (in_family) {
        s[p] = speeds[m];
      }
    }
    gkyl_vacuum_einstein_frame_char_recomp(&eig, amp_p, &waves[meqn * p]);
  }

  // Residual of the jump of the flux, and the frozen Jacobian times it.
  double fl[GKYL_VACUUM_EINSTEIN_FRAME_MAX_EQN], fr[GKYL_VACUUM_EINSTEIN_FRAME_MAX_EQN],
    resid[GKYL_VACUUM_EINSTEIN_FRAME_MAX_EQN], amp_resid[GKYL_VACUUM_EINSTEIN_FRAME_MAX_EQN],
    jac_resid[GKYL_VACUUM_EINSTEIN_FRAME_MAX_EQN];
  gkyl_vacuum_einstein_frame_face_fluxes(par, ql, qr, fl, fr);
  for (int m = 0; m < meqn; m++) {
    resid[m] = fr[m] - fl[m];
    for (int p = 0; p < 12; p++) {
      resid[m] -= s[p] * waves[meqn * p + m];
    }
  }
  gkyl_vacuum_einstein_frame_char_amp(&eig, resid, amp_resid);
  for (int m = 0; m < meqn; m++) {
    amp_resid[m] *= speeds[m];
  }
  gkyl_vacuum_einstein_frame_char_recomp(&eig, amp_resid, jac_resid);

  // The change of the flux of the other variables with the advected ones across the face, times
  // their advection speed: the flux at the average of the two states with the advected variables
  // of either side (the rows of the advected variables have no flux).
  double qbl[GKYL_VACUUM_EINSTEIN_FRAME_MAX_EQN], qbr[GKYL_VACUUM_EINSTEIN_FRAME_MAX_EQN],
    fbl[GKYL_VACUUM_EINSTEIN_FRAME_MAX_EQN], fbr[GKYL_VACUUM_EINSTEIN_FRAME_MAX_EQN];
  for (int m = 0; m < meqn; m++) {
    qbl[m] = 0.5 * (ql[m] + qr[m]);
    qbr[m] = qbl[m];
  }
  for (int m = 0; m < 10; m++) {
    qbl[m] = ql[m];
    qbr[m] = qr[m];
  }
  int num_shift = eig.gamma_driver ? 3 : 0;
  for (int m = 52; m < 52 + num_shift; m++) {
    qbl[m] = ql[m];
    qbr[m] = qr[m];
  }
  gkyl_vacuum_einstein_frame_flux(par, qbl, fbl);
  gkyl_vacuum_einstein_frame_flux(par, qbr, fbr);
  for (int m = 10; m < meqn; m++) {
    jac_resid[m] -= eig.shift_n * (fbr[m] - fbl[m]);
  }

  // Largest speed of the two states and of the average.
  double avg[GKYL_VACUUM_EINSTEIN_FRAME_MAX_EQN] = {0.0};
  for (int m = 0; m < 10; m++) {
    avg[m] = 0.5 * (ql[m] + qr[m]);
  }
  for (int m = 52; m < 55; m++) {
    avg[m] = 0.5 * (ql[m] + qr[m]);
  }
  double smax = fmax(
    gkyl_vacuum_einstein_frame_max_abs_speed(par, avg, 1),
    fmax(
      gkyl_vacuum_einstein_frame_max_abs_speed(par, ql, 1),
      gkyl_vacuum_einstein_frame_max_abs_speed(par, qr, 1)
    )
  );

  double *w0 = &waves[0], *wm = &waves[meqn * 8], *wp = &waves[meqn * 9];
  for (int m = 0; m < meqn; m++) {
    double second = jac_resid[m] / (smax * smax), first = resid[m] / smax;
    w0[m] -= second;
    wm[m] = 0.5 * (second - first);
    wp[m] = 0.5 * (second + first);
  }
  s[8] = -smax;
  s[9] = smax;

  return smax;
}

/**
 * Fluctuations of the twelve waves of the Roe flux.
 *
 * @param meqn Number of components (gkyl_vacuum_einstein_frame_num_equations).
 * @param waves Waves (meqn components each).
 * @param s Their speeds.
 * @param amdq On output, the left-going fluctuation.
 * @param apdq On output, the right-going fluctuation.
 */
GKYL_CU_DH static inline void
gkyl_vacuum_einstein_frame_roe_qfluct(
  int meqn, const double *waves, const double *s, double *amdq, double *apdq
)
{
  for (int m = 0; m < meqn; m++) {
    amdq[m] = 0.0;
    apdq[m] = 0.0;
  }
  for (int p = 0; p < 12; p++) {
    double sm = fmin(0.0, s[p]), sp = fmax(0.0, s[p]);
    for (int m = 0; m < meqn; m++) {
      amdq[m] += sm * waves[meqn * p + m];
      apdq[m] += sp * waves[meqn * p + m];
    }
  }
}

/**
 * Whether the system has a complete set of characteristic fields in closed form: a gauge speed
 * (harmonic or 1+log slicing, not geodesic) and, under the Gamma-driver, a shift speed between zero
 * and the gauge speed (0 < c < 1).
 *
 * @param par Parameters of the system.
 * @return True if gkyl_vacuum_einstein_frame_char_amp and gkyl_vacuum_einstein_frame_char_recomp
 *   apply.
 */
GKYL_CU_DH static inline bool
gkyl_vacuum_einstein_frame_has_char_decomp(const struct gkyl_vacuum_einstein_frame_par *par)
{
  bool has_gauge_speed = par->spacetime_slicing != GKYL_GEODESIC_SLICING;
  bool has_shift_speed = (par->shift_condition == GKYL_HELD_SHIFT) ||
                         ((par->shift_driver_c > 0.0) && (par->shift_driver_c < 1.0));

  return has_gauge_speed && has_shift_speed;
}

/**
 * Ghost state of a characteristic edge, in the frame of the face (normal along x): the skin state
 * plus, in the characteristic decomposition at the skin state, the amplitudes of qout - qskin for
 * the fields that leave the domain through the face and those of qin - qskin for the fields that
 * enter it; the fields of speed 0 keep their skin values. The skin state if it is excised.
 *
 * @param par Parameters of the system (with a complete set of characteristic fields).
 * @param outward Sign of the speeds that leave the domain: 1 at an upper edge, -1 at a lower edge.
 * @param qskin Skin state in the frame.
 * @param qout State whose departure from the skin state the outgoing fields take, in the frame.
 * @param qin State whose departure from the skin state the incoming fields take, in the frame.
 * @param qghost On output, the ghost state in the frame.
 */
GKYL_CU_DH static inline void
gkyl_vacuum_einstein_frame_characteristic_ghost(
  const struct gkyl_vacuum_einstein_frame_par *par, double outward, const double *qskin,
  const double *qout, const double *qin, double *qghost
)
{
  int meqn = gkyl_vacuum_einstein_frame_num_equations(par);
  for (int m = 0; m < meqn; m++) {
    qghost[m] = qskin[m];
  }
  if (gkyl_vacuum_einstein_frame_is_excised(par->excision_threshold, qskin)) {
    return;
  }

  struct gkyl_vacuum_einstein_frame_eig eig;
  gkyl_vacuum_einstein_frame_eig_state(par, qskin, &eig);

  double dq_out[GKYL_VACUUM_EINSTEIN_FRAME_MAX_EQN], dq_in[GKYL_VACUUM_EINSTEIN_FRAME_MAX_EQN],
    amp_out[GKYL_VACUUM_EINSTEIN_FRAME_MAX_EQN], amp_in[GKYL_VACUUM_EINSTEIN_FRAME_MAX_EQN],
    speeds[GKYL_VACUUM_EINSTEIN_FRAME_MAX_EQN];
  for (int m = 0; m < meqn; m++) {
    dq_out[m] = qout[m] - qskin[m];
    dq_in[m] = qin[m] - qskin[m];
  }
  gkyl_vacuum_einstein_frame_char_amp(&eig, dq_out, amp_out);
  gkyl_vacuum_einstein_frame_char_amp(&eig, dq_in, amp_in);
  gkyl_vacuum_einstein_frame_char_speeds(&eig, speeds);

  double amp[GKYL_VACUUM_EINSTEIN_FRAME_MAX_EQN], dq[GKYL_VACUUM_EINSTEIN_FRAME_MAX_EQN];
  for (int m = 0; m < meqn; m++) {
    double out_speed = outward * speeds[m];
    amp[m] = out_speed > 0.0 ? amp_out[m] : (out_speed < 0.0 ? amp_in[m] : 0.0);
  }
  gkyl_vacuum_einstein_frame_char_recomp(&eig, amp, dq);

  for (int m = 0; m < meqn; m++) {
    qghost[m] += dq[m];
  }
}
