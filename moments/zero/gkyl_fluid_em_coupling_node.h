#pragma once

// Locally implicit fluid-Maxwell source solve at one point: the momenta of any number of species
// and the electric field over a time step, for the finite-volume sources (one point per cell) and
// for the DG ones (the nodes of a cell, vlasov/ker/euler/gkyl_fluid_em_coupling_kernels.h). The
// step is time centred, so it keeps the energy exactly and is stable for any omega_p dt and
// Omega_c dt. A solve with relativistic species: gkyl_fluid_em_coupling_sr_node.h.

#include <math.h>
#include <stdbool.h>

#include <gkyl_util.h>

// Resistive layer at x = sigma dt >= 0: g2 = exp(-x), phi = (1 - g2)/x, phi2 = (1 - phi)/x
// (1, 1 and 1/2 at x = 0); for x < 1 phi2 from its Taylor series, where the closed form cancels.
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

// Gyration operator of a species at a node on a vector across B: the solution A = T v of
// A = v + A x (h B) is T v = w (v - h B x v), w = 1/(1 + h^2 |B|^2). Along B, T is the identity.
GKYL_CU_DH static inline void
fluid_em_coupling_gyro_perp(double h, double w, const double *B, const double *v, double *out)
{
  out[0] = w * (v[0] - h * (B[1] * v[2] - B[2] * v[1]));
  out[1] = w * (v[1] - h * (B[2] * v[0] - B[0] * v[2]));
  out[2] = w * (v[2] - h * (B[0] * v[1] - B[1] * v[0]));
}

// Inverse of the Ampere operator N = p I + q B B^T - r [B x] of a node on a vector across B:
// N^-1 v = pd v + rd B x v, pd = p/(p^2 + r^2 |B|^2), rd = r/(p^2 + r^2 |B|^2). Along B, N^-1 is
// 1/(p + q |B|^2).
GKYL_CU_DH static inline void
fluid_em_coupling_ampere_inv_perp(
  double pd, double rd, const double *B, const double *v, double *out
)
{
  out[0] = pd * v[0] + rd * (B[1] * v[2] - B[2] * v[1]);
  out[1] = pd * v[1] + rd * (B[2] * v[0] - B[0] * v[2]);
  out[2] = pd * v[2] + rd * (B[0] * v[1] - B[1] * v[0]);
}

// Locally implicit fluid-Maxwell source solve at one node, solved directly (Wang et al. JCP 2020,
// appendix D, with the resistive layer and a static field). The system in the unknowns
// [Mbar_s, F = epsilon0 Ebar] is
//   Mbar_s - h_s (rho_s F/epsilon0 + Mbar_s x B) = R_s,   h_s = dt qbym_s/2,
//   F + kap sum_s qbym_s Mbar_s = G,                       kap = dt phi2 (0 in the sum if the field is static),
// with R_s = M_s^n + dt/2 rho_s (qbym_s E_ext + a_s) and G = epsilon0 phi E^n - dt phi2 J_app. Each
// momentum equation gives Mbar_s = T_s (R_s + u_s F), u_s = h_s rho_s/epsilon0, and Ampere's law becomes
//   N F = G - kap sum_s qbym_s T_s R_s,   N = I + kap sum_s qbym_s u_s T_s = p I + q B B^T - r [B x],
//   (p - 1, q, r) = kap sum_s qbym_s u_s (1, h_s^2, h_s)/(1 + h_s^2 |B|^2).
// The momenta are evaluated as
//   Mbar_s = T_s N^-1 [R0_s + u_s (G + F_ext) + kap sum_{t != s} qbym_t T_t (u_t R0_s - u_s R0_t)],
//   R0_s = M_s^n + dt/2 rho_s a_s,   F_ext = epsilon0 E_ext   (R_s = R0_s + u_s F_ext),
// which is T_s (R_s + u_s F) without its cancellation for omega_p dt >> 1 (there u_s F nearly
// cancels R_s, and the sum of the two loses (omega_p dt)^2/4 in relative accuracy), and with the
// external field next to G: its terms cancel identically in u_t R_s - u_s R_t, and for
// omega_p dt >> 1 the field of the plasma shields it, so that its impulse u_s F_ext left in R_s
// would put its round-off into the momenta. Ampere's law keeps R_s whole.
// R0_s, G and F_ext are split into their parts along B, a scalar times b = B/|B|, and across B, and the
// two parts are solved separately: along B, T_s is the identity and N is
// N_par = p + q |B|^2 = 1 + kap sum_s qbym_s u_s (the solve without B); across B,
// T_s v = w_s (v - h_s B x v) and N^-1 v = (p v + r B x v)/(p^2 + r^2 |B|^2). The operators respond
// differently to the two parts (N^-1 less along B than across it, by up to
// 1 + min(sum_s (omega_ps dt)^2/4, max_s (Omega_s dt)^2/4)), and on Cartesian vectors they would
// amplify by that ratio the round-off the larger part of a vector leaves in the smaller one. At
// B = 0, b = 0 and every vector is across B, where the operators are those without B. Every
// denominator is at least 1 for rho_s >= 0.
//   rho, accel, M:  density, applied acceleration and momentum at the node, species after species
//                   (rho[s], accel[3 s + c], M[3 s + c]).
//   ext_E, B:       external electric field and total magnetic field at the node.
//   g2, phi, phi2:  coefficients of the resistive layer at the node (1, 1, 1/2 without one).
//   M, E:           old time in, new time out: M^{n+1} = 2 Mbar - M^n and
//                   E^{n+1} = (phi/phi2) Ebar - (phi^2/phi2 - g2) E^n.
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
    // a static field takes no fluid current: F = G as it is given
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
      // the sum is over t != s: the term t = s is zero, but its two products do not cancel where
      // the compiler contracts one of them into a fused multiply-add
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

// Number of values per node of the collisions of a species with static species,
// [nu, V (3), lam, C, W_0, u_c (3), sum_n W_n |u_n - u_c|^2], and of the time averages the solve
// returns, [ubar (3), psi |u^n - ubar|^2, ebar] (see fluid_em_coupling_fric_node_solve).
#define FLUID_EM_COUPLING_NUM_FRIC 11
#define FLUID_EM_COUPLING_NUM_FRIC_AVG 5

// Variance of a flow that relaxes at the rate nu over a step, x = nu dt >= 0, about its time
// average: the time average of |u - ubar|^2 is psi |u^n - ubar|^2 with
// psi = (phi(2 x) - phi(x)^2)/(x phi2(x))^2 (1/3 at x = 0, 1/(2 x) for large x), for the layer
// coefficients g, phi, phi2 at x; for x < 1 from its Taylor series, where the closed form cancels.
GKYL_CU_DH static inline double
fluid_em_coupling_fric_psi(double x, double g, double phi, double phi2)
{
  if (x < 1.0) {
    return 1.0 / 3.0 +
           x *
             (-1.0 / 9.0 +
              x *
                (1.0 / 45.0 +
                 x *
                   (-1.0 / 405.0 +
                    x *
                      (1.0 / 34020.0 +
                       x *
                         (1.0 / 28350.0 +
                          x *
                            (-13.0 / 3061800.0 +
                             x *
                               (-1.0 / 4592700.0 +
                                x *
                                  (409.0 / 4041576000.0 +
                                   x *
                                     (-691.0 / 127309644000.0 +
                                      x *
                                        (-28403.0 / 19860304464000.0 +
                                         x *
                                           (11467.0 / 49650761160000.0 +
                                            x *
                                              (25033.0 / 3574854803520000.0 +
                                               x *
                                                 (-5323.0 / 1072456441056000.0 +
                                                  x *
                                                    (16139.0 / 56721029549184000.0 +
                                                     x *
                                                       (570007.0 / 8204291774078400000.0 +
                                                        x *
                                                          (-1148142731.0 /
                                                             104752397371433011200000.0 +
                                                           x *
                                                             (-1175758751.0 /
                                                                2880690927714407808000000.0 +
                                                              x *
                                                                (24370757659.0 /
                                                                   103704873397718681088000000.0 +
                                                                 x * (-921319151.0 /
                                                                        83761628513542011648000000.0 +
                                                                      x * (-24159788699.0 /
                                                                           7005518021132604610560000000.0
                                                                          ))))))))))))))))))));
  }
  const double d = x * phi2;
  return phi * (0.5 * (1.0 + g) - phi) / (d * d);
}

// Locally implicit fluid-Maxwell source solve at one node with collisions with static species:
// fluid_em_coupling_node_solve for the time averages of the momenta, each species with the step
// coefficient of its friction. With x_s = nu_s dt and (g_s, phi_s, phi2_s) the layer coefficients
// at x_s (1, 1, 1/2 without friction), the friction -nu_s M_s + V_s of a species is integrated
// exactly with the other forces held at their time-centred values, and the system in the
// unknowns [Mbar_s, F = epsilon0 Ebar] is
//   Mbar_s - h_s (rho_s F/epsilon0 + Mbar_s x B) = R_s,   h_s = dt phi2_s qbym_s,
//   F + kap sum_s qbym_s Mbar_s = G,
// with R_s = R0_s + h_s rho_s E_ext, R0_s = phi_s M_s^n + dt phi2_s (rho_s a_s + V_s), solved as
// in fluid_em_coupling_node_solve. Mbar_s is the time average of the momentum over the step;
// the caller forms M_s^{n+1} = (phi_s/phi2_s) Mbar_s - (phi_s^2/phi2_s - g_s) M_s^n.
//   fphi2:          phi2_s of each species.
//   rho, rhs:       density and R0_s at the node, species after species (rho[s], rhs[3 s + c]).
//   ext_E, B:       external electric field and total magnetic field at the node.
//   g2, phi, phi2:  coefficients of the resistive layer at the node (1, 1, 1/2 without one).
//   Mbar:           output, the time averages of the momenta (Mbar[3 s + c]).
//   E:              old time in, new time out: E^{n+1} = (phi/phi2) Ebar - (phi^2/phi2 - g2) E^n.
GKYL_CU_DH static inline void
fluid_em_coupling_fric_node_solve(
  int num_species, const double *qbym, double epsilon0, bool is_field_static, double dt, double g2,
  double phi, double phi2, const double *fphi2, const double *rho, const double *rhs,
  const double *ext_E, const double *B, const double *app_current, double *Mbar, double *E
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
    h[s] = dt * fphi2[s] * qbym[s];
    w[s] = 1.0 / (1.0 + h[s] * h[s] * B2);
    u[s] = h[s] * rho[s] / epsilon0;
    for (int c = 0; c < 3; ++c) {
      R0[c] = rhs[3 * s + c];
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
    // a static field takes no fluid current: F = G as it is given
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
      // the sum is over t != s: the term t = s is zero, but its two products do not cancel where
      // the compiler contracts one of them into a fused multiply-add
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
      Mbar[3 * s + c] = Mbar_par * b[c] + Mbar_perp[c];
    }
  }
}

// One step of the solve with collisions with static species at a node (the kernels of a cell,
// fluid_em_coupling_fric_<c>x_ser_p1, and the start of a run): fluid_em_coupling_fric_node_solve,
// the new momenta M_s^{n+1} = (phi_s/phi2_s) Mbar_s - (phi_s^2/phi2_s - g_s) M_s^n, and the change
// of the internal energy of each species by its relaxation to the static species (integrated
// exactly at the rate lam_s) and its share of the frictional heating at the time averages of the
// flows, with the variance psi |u^n - ubar|^2 of the flow about its average.
//   rho, accel, M:  density, applied acceleration and momentum at the node, species after species
//                   (M: old time in, new time out).
//   fric:           collisions of each species with static species, FLUID_EM_COUPLING_NUM_FRIC
//                   values [nu, V (3), lam, C, W_0, u_c (3), sum_n W_n |u_n - u_c|^2] (NULL or
//                   zeros for a species without static partners).
//   eint:           internal energy of each species at the old time.
//   deint:          output, the change of the internal energy of each species.
//   avg:            output, [ubar (3), psi |u^n - ubar|^2, ebar] of each species.
// The other arguments are those of fluid_em_coupling_node_solve.
GKYL_CU_DH static inline void
fluid_em_coupling_fric_node_step(
  int num_species, const double *qbym, double epsilon0, bool is_field_static, double dt, double g2,
  double phi, double phi2, const double *rho, const double *accel, const double *const *fric,
  const double *ext_E, const double *B, const double *app_current, double *M, double *E,
  const double *eint, double *deint, double avg[][FLUID_EM_COUPLING_NUM_FRIC_AVG]
)
{
  const double none[FLUID_EM_COUPLING_NUM_FRIC] = {0.0};
  double gf[GKYL_MAX_SPECIES], pf[GKYL_MAX_SPECIES], p2f[GKYL_MAX_SPECIES];
  double R0[3 * GKYL_MAX_SPECIES], Mbar[3 * GKYL_MAX_SPECIES];
  for (int s = 0; s < num_species; ++s) {
    const double *fr = fric[s] ? fric[s] : none;
    fluid_em_coupling_layer_coeffs(fr[0] * dt, &gf[s], &pf[s], &p2f[s]);
    const double kh = dt * p2f[s];
    for (int c = 0; c < 3; ++c) {
      R0[3 * s + c] = pf[s] * M[3 * s + c] + kh * (rho[s] * accel[3 * s + c] + fr[1 + c]);
    }
  }
  fluid_em_coupling_fric_node_solve(
    num_species, qbym, epsilon0, is_field_static, dt, g2, phi, phi2, p2f, rho, R0, ext_E, B,
    app_current, Mbar, E
  );
  for (int s = 0; s < num_species; ++s) {
    const double *fr = fric[s] ? fric[s] : none;
    const double cbar = pf[s] / p2f[s], cold = pf[s] * pf[s] / p2f[s] - gf[s], rinv = 1.0 / rho[s];
    // |u^n - ubar|^2 and |ubar - u_c|^2
    double dev2 = 0.0, rel2 = 0.0;
    for (int c = 0; c < 3; ++c) {
      const double Mold = M[3 * s + c], Mb = Mbar[3 * s + c];
      const double ubar = Mb * rinv, dev = (Mold - Mb) * rinv, rel = ubar - fr[7 + c];
      dev2 += dev * dev;
      rel2 += rel * rel;
      avg[s][c] = ubar;
      M[3 * s + c] = cbar * Mb - cold * Mold;
    }
    // the relaxation to the static species and the share of the frictional heating (rho > 0 at
    // the nodes: the vertex positivity limiter acts on every state that enters the solve)
    const double var = fluid_em_coupling_fric_psi(fr[0] * dt, gf[s], pf[s], p2f[s]) * dev2;
    double gl, pl, p2l;
    fluid_em_coupling_layer_coeffs(fr[4] * dt, &gl, &pl, &p2l);
    const double src = dt * (fr[5] + fr[6] * (rel2 + var) + fr[10]);
    avg[s][3] = var;
    avg[s][4] = pl * eint[s] + p2l * src;
    deint[s] = pl * (src - fr[4] * dt * eint[s]);
  }
}
