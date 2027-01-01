#pragma once

// Locally implicit source solve of the fluid momenta with the electric field at one point (Wang
// et al., JCP 2020, appendix D). The step is time centered and stable for any omega_p dt and
// Omega_c dt. Without a resistive layer it conserves the energy of the fluids and the field.

#include <math.h>
#include <stdbool.h>

#include <gkyl_util.h>

/**
 * Compute the coefficients of the resistive layer of the field solve. In the layer the field obeys
 * epsilon0 dE/dt = -sigma E - J, with a current J that is constant over the step. With
 * x = sigma dt/epsilon0 the new field is E^{n+1} = g2 E^n - dt phi J/epsilon0, and the time average
 * of the field over the step is phi E^n - dt phi2 J/epsilon0. The coefficients are g2 = exp(-x),
 * phi = (1 - g2)/x and phi2 = (1 - phi)/x, with the values 1, 1 and 1/2 at x = 0. For x < 1 the
 * closed form of phi2 loses digits to cancellation, so we sum its Taylor series.
 *
 * @param x Conductivity times the time step over the permittivity, sigma dt/epsilon0 >= 0.
 * @param g2 On output, the decay factor of the electric field.
 * @param phi On output, the weight of the old field in the time average.
 * @param phi2 On output, the weight of the current in the time average.
 */
GKYL_CU_DH static inline void
fluid_em_coupling_layer_coeffs(double x, double *g2, double *phi, double *phi2)
{
  *g2 = exp(-x);
  if (x < 1.0) {
    *phi2 =
      1.0 / 2.0 +
      x *
        (-1.0 / 6.0 +
         x *
           (1.0 / 24.0 +
            x *
              (-1.0 / 120.0 +
               x *
                 (1.0 / 720.0 +
                  x *
                    (-1.0 / 5040.0 +
                     x * (1.0 / 40320.0 +
                          x * (-1.0 / 362880.0 +
                               x * (1.0 / 3628800.0 +
                                    x * (-1.0 / 39916800.0 +
                                         x * (1.0 / 479001600.0 +
                                              x * (-1.0 / 6227020800.0 +
                                                   x * (1.0 / 87178291200.0 +
                                                        x * (-1.0 / 1307674368000.0 +
                                                             x * (1.0 / 20922789888000.0 +
                                                                  x * (-1.0 / 355687428096000.0 +
                                                                       x * (1.0 / 6402373705728000.0
                                                                           ))))))))))))))));
    *phi = 1.0 - x * (*phi2);
  } else {
    *phi = -expm1(-x) / x;
    *phi2 = (1.0 - *phi) / x;
  }
}

/**
 * Apply the gyration operator T of a species to a vector across B. T v solves A = v + A x (h B),
 * which gives T v = w (v - h B x v). Along B the operator is the identity.
 *
 * @param h Half the time step times the charge-to-mass ratio, dt qbym/2.
 * @param w Factor 1/(1 + h^2 |B|^2).
 * @param B Magnetic field.
 * @param v Vector across B.
 * @param out On output, T v.
 */
GKYL_CU_DH static inline void
fluid_em_coupling_gyro_perp(double h, double w, const double *B, const double *v, double *out)
{
  out[0] = w * (v[0] - h * (B[1] * v[2] - B[2] * v[1]));
  out[1] = w * (v[1] - h * (B[2] * v[0] - B[0] * v[2]));
  out[2] = w * (v[2] - h * (B[0] * v[1] - B[1] * v[0]));
}

/**
 * Apply the inverse of the Ampere operator N = p I + q B B^T - r [B x] to a vector across B,
 * N^-1 v = pd v + rd B x v. Along B the inverse is 1/(p + q |B|^2).
 *
 * @param pd Coefficient p/(p^2 + r^2 |B|^2).
 * @param rd Coefficient r/(p^2 + r^2 |B|^2).
 * @param B Magnetic field.
 * @param v Vector across B.
 * @param out On output, N^-1 v.
 */
GKYL_CU_DH static inline void
fluid_em_coupling_ampere_inv_perp(
  double pd, double rd, const double *B, const double *v, double *out
)
{
  out[0] = pd * v[0] + rd * (B[1] * v[2] - B[2] * v[1]);
  out[1] = pd * v[1] + rd * (B[2] * v[0] - B[0] * v[2]);
  out[2] = pd * v[2] + rd * (B[0] * v[1] - B[1] * v[0]);
}

/**
 * Solve the implicit, time-centered coupling of the fluid momenta with the electric field at one
 * point (Wang et al., JCP 2020, appendix D), with a resistive layer and an optional static field.
 *
 * The unknowns are the time averages Mbar_s of the momenta and F = epsilon0 Ebar of the field,
 *   Mbar_s - h_s (rho_s F/epsilon0 + Mbar_s x B) = R_s,   h_s = dt qbym_s/2,
 *   F + kap sum_s qbym_s Mbar_s = G,                       kap = dt phi2,
 * with R_s = M_s^n + dt/2 rho_s (qbym_s E_ext + a_s) and G = epsilon0 phi E^n - dt phi2 J_app. A
 * static field drops the sum over the species. Each momentum equation gives
 * Mbar_s = T_s (R_s + u_s F), u_s = h_s rho_s/epsilon0, with the gyration operator T_s. Ampere's
 * law becomes
 *   N F = G - kap sum_s qbym_s T_s R_s,   N = I + kap sum_s qbym_s u_s T_s = p I + q B B^T - r [B x],
 *   (p - 1, q, r) = kap sum_s qbym_s u_s (1, h_s^2, h_s)/(1 + h_s^2 |B|^2).
 *
 * We evaluate the momenta as
 *   Mbar_s = T_s N^-1 [R0_s + u_s (G + F_ext) + kap sum_{t != s} qbym_t T_t (u_t R0_s - u_s R0_t)],
 *   R0_s = M_s^n + dt/2 rho_s a_s,   F_ext = epsilon0 E_ext.
 * This form avoids the cancellation in T_s (R_s + u_s F) for omega_p dt >> 1, where u_s F nearly
 * cancels R_s and the sum loses (omega_p dt)^2/4 in relative accuracy. It also keeps the external
 * field next to G. The plasma shields that field for omega_p dt >> 1, and its impulse in R_s would
 * leave round-off in the momenta.
 *
 * We split R0_s, G and F_ext into their parts along and across B and solve the two parts
 * separately. Along B, T_s is the identity and N is N_par = p + q |B|^2 = 1 + kap sum_s qbym_s u_s.
 * Across B, T_s v = w_s (v - h_s B x v) and N^-1 v = (p v + r B x v)/(p^2 + r^2 |B|^2). N^-1
 * responds less along B than across it, by up to
 * 1 + min(sum_s (omega_ps dt)^2/4, max_s (Omega_s dt)^2/4). On Cartesian vectors the operators
 * would amplify the round-off of the larger part in the smaller part by that ratio. At B = 0
 * every vector is across B. Every denominator is at least 1 for rho_s >= 0.
 *
 * The new values are M^{n+1} = 2 Mbar - M^n and E^{n+1} = (phi/phi2) Ebar - (phi^2/phi2 - g2) E^n.
 *
 * @param num_species Number of species in the solve.
 * @param qbym Charge-to-mass ratio of each species.
 * @param epsilon0 Permittivity of free space.
 * @param is_field_static True if the currents of the species do not act on the field.
 * @param dt Time step.
 * @param g2 Decay factor of the resistive layer (1 without a layer).
 * @param phi Weight of the old field in the layer (1 without a layer).
 * @param phi2 Weight of the current in the layer (1/2 without a layer).
 * @param rho Mass density of each species.
 * @param accel Applied acceleration of each species, accel[3 s + c].
 * @param ext_E External electric field.
 * @param B Total magnetic field.
 * @param app_current Applied current density.
 * @param M Momentum density of each species, M[3 s + c]. Old time on input, new time on output.
 * @param E Electric field. Old time on input, new time on output.
 */
GKYL_CU_DH static inline void
fluid_em_coupling_node_solve(
  int num_species, const double *qbym, double epsilon0, bool is_field_static, double dt, double g2,
  double phi, double phi2, const double *rho, const double *accel, const double *ext_E,
  const double *B, const double *app_current, double *M, double *E
)
{
  const double kap = dt * phi2;
  const double cpl = is_field_static ? 0.0 : kap;
  const double B2 = B[0] * B[0] + B[1] * B[1] + B[2] * B[2];
  const double Binv = B2 > 0.0 ? 1.0 / sqrt(B2) : 0.0;
  const double b[3] = {Binv * B[0], Binv * B[1], Binv * B[2]};
  double p = 1.0, r = 0.0, N_par = 1.0;
  double G[3], G_perp[3], V_perp[3], F_perp[3], F_ext_perp[3];
  double R0_par[GKYL_MAX_SPECIES], R0_perp[GKYL_MAX_SPECIES][3];
  double h[GKYL_MAX_SPECIES], w[GKYL_MAX_SPECIES], u[GKYL_MAX_SPECIES];
  for (int c = 0; c < 3; ++c) {
    G[c] = epsilon0 * phi * E[c] - kap * app_current[c];
  }
  const double G_par = b[0] * G[0] + b[1] * G[1] + b[2] * G[2];
  const double F_ext_par = epsilon0 * (b[0] * ext_E[0] + b[1] * ext_E[1] + b[2] * ext_E[2]);
  double V_par = G_par;
  for (int c = 0; c < 3; ++c) {
    G_perp[c] = G[c] - G_par * b[c];
    V_perp[c] = G_perp[c];
    F_ext_perp[c] = epsilon0 * ext_E[c] - F_ext_par * b[c];
  }
  for (int s = 0; s < num_species; ++s) {
    double R0[3], R_perp[3], TR[3];
    h[s] = 0.5 * dt * qbym[s];
    w[s] = 1.0 / (1.0 + h[s] * h[s] * B2);
    u[s] = h[s] * rho[s] / epsilon0;
    for (int c = 0; c < 3; ++c) {
      R0[c] = M[3 * s + c] + 0.5 * dt * rho[s] * accel[3 * s + c];
    }
    R0_par[s] = b[0] * R0[0] + b[1] * R0[1] + b[2] * R0[2];
    for (int c = 0; c < 3; ++c) {
      R0_perp[s][c] = R0[c] - R0_par[s] * b[c];
      R_perp[c] = R0_perp[s][c] + u[s] * F_ext_perp[c];
    }
    fluid_em_coupling_gyro_perp(h[s], w[s], B, R_perp, TR);
    const double a = cpl * qbym[s] * u[s];
    N_par += a;
    p += a * w[s];
    r += a * w[s] * h[s];
    V_par -= cpl * qbym[s] * (R0_par[s] + u[s] * F_ext_par);
    for (int c = 0; c < 3; ++c) {
      V_perp[c] -= cpl * qbym[s] * TR[c];
    }
  }
  const double d1 = 1.0 / (p * p + r * r * B2), pd = p * d1, rd = r * d1;
  const double F_par = V_par / N_par;
  fluid_em_coupling_ampere_inv_perp(pd, rd, B, V_perp, F_perp);
  const double cEbar = phi / phi2, cE = phi * phi / phi2 - g2;
  for (int c = 0; c < 3; ++c) {
    // A static field takes no current of the species, so F = G.
    const double F = is_field_static ? G[c] : F_par * b[c] + F_perp[c];
    E[c] = cEbar * F / epsilon0 - cE * E[c];
  }
  for (int s = 0; s < num_species; ++s) {
    double X_perp[3], D[3], TD[3], Y[3], Mbar_perp[3];
    double X_par = R0_par[s] + u[s] * (G_par + F_ext_par);
    for (int c = 0; c < 3; ++c) {
      X_perp[c] = R0_perp[s][c] + u[s] * (G_perp[c] + F_ext_perp[c]);
    }
    for (int t = 0; t < num_species; ++t) {
      // We skip t = s. That term is zero, but its two products do not cancel if the compiler
      // contracts one of them into a fused multiply-add.
      if (t == s) {
        continue;
      }
      X_par += cpl * qbym[t] * (u[t] * R0_par[s] - u[s] * R0_par[t]);
      for (int c = 0; c < 3; ++c) {
        D[c] = u[t] * R0_perp[s][c] - u[s] * R0_perp[t][c];
      }
      fluid_em_coupling_gyro_perp(h[t], w[t], B, D, TD);
      for (int c = 0; c < 3; ++c) {
        X_perp[c] += cpl * qbym[t] * TD[c];
      }
    }
    fluid_em_coupling_ampere_inv_perp(pd, rd, B, X_perp, Y);
    fluid_em_coupling_gyro_perp(h[s], w[s], B, Y, Mbar_perp);
    const double Mbar_par = X_par / N_par;
    for (int c = 0; c < 3; ++c) {
      M[3 * s + c] = 2.0 * (Mbar_par * b[c] + Mbar_perp[c]) - M[3 * s + c];
    }
  }
}
