#pragma once 
#include <math.h> 
#include <stdbool.h> 
#include <gkyl_util.h> 
EXTERN_C_BEG 

// Resistive layer at x = sigma dt >= 0: g2 = exp(-x), phi = (1 - g2)/x, phi2 = (1 - phi)/x 
// (1, 1 and 1/2 at x = 0); for x < 1 phi2 from its Taylor series, where the closed form cancels. 
GKYL_CU_DH static inline void fluid_em_coupling_layer_coeffs(double x, double *g2, double *phi, double *phi2) 
{ 
  *g2 = exp(-x); 
  if (x < 1.0) { 
    *phi2 = 1.0/2.0 + x*(-1.0/6.0 + x*(1.0/24.0 + x*(-1.0/120.0 + x*(1.0/720.0 + x*(-1.0/5040.0 + x*(1.0/40320.0 + x*(-1.0/362880.0 + x*(1.0/3628800.0 + x*(-1.0/39916800.0 + x*(1.0/479001600.0 + x*(-1.0/6227020800.0 + x*(1.0/87178291200.0 + x*(-1.0/1307674368000.0 + x*(1.0/20922789888000.0 + x*(-1.0/355687428096000.0 + x*(1.0/6402373705728000.0)))))))))))))))); 
    *phi = 1.0 - x*(*phi2); 
  } 
  else { 
    *phi = -expm1(-x)/x; 
    *phi2 = (1.0 - *phi)/x; 
  } 
} 

// Gyration operator of a species at a node: the solution A = T v of A = v + A x (h B), 
// T v = (v + h^2 B (B.v) - h B x v)/(1 + h^2 |B|^2), with w = 1/(1 + h^2 |B|^2). 
GKYL_CU_DH static inline void fluid_em_coupling_gyro(double h, double w, const double *B, const double *v, double *out) 
{ 
  const double hBv = h*h*(B[0]*v[0] + B[1]*v[1] + B[2]*v[2]); 
  out[0] = w*(v[0] + hBv*B[0] - h*(B[1]*v[2] - B[2]*v[1])); 
  out[1] = w*(v[1] + hBv*B[1] - h*(B[2]*v[0] - B[0]*v[2])); 
  out[2] = w*(v[2] + hBv*B[2] - h*(B[0]*v[1] - B[1]*v[0])); 
} 
 
// Inverse of the Ampere operator N = p I + q B B^T - r [B x] of a node: 
// N^-1 v = d1 (p v + r B x v) + d2 B (B.v), d1 = 1/(p^2 + r^2 |B|^2), d2 = (r^2 - p q) d1/(p + q |B|^2). 
GKYL_CU_DH static inline void fluid_em_coupling_ampere_inv(double p, double r, double d1, double d2, const double *B, const double *v, double *out) 
{ 
  const double dBv = d2*(B[0]*v[0] + B[1]*v[1] + B[2]*v[2]); 
  out[0] = d1*(p*v[0] + r*(B[1]*v[2] - B[2]*v[1])) + dBv*B[0]; 
  out[1] = d1*(p*v[1] + r*(B[2]*v[0] - B[0]*v[2])) + dBv*B[1]; 
  out[2] = d1*(p*v[2] + r*(B[0]*v[1] - B[1]*v[0])) + dBv*B[2]; 
} 
 
// Locally implicit fluid-Maxwell source solve at one node, solved directly (Wang et al. JCP 2020, 
// appendix D, with the resistive layer, a static field and B not normalized). The system in the 
// unknowns [Mbar_s, F = epsilon0 Ebar] is 
//   Mbar_s - h_s (rho_s F/epsilon0 + Mbar_s x B) = R_s,   h_s = dt qbym_s/2, 
//   F + kap sum_s qbym_s Mbar_s = G,                       kap = dt phi2 (0 in the sum if the field is static), 
// with R_s = M_s^n + dt/2 rho_s (qbym_s E_ext + a_s) and G = epsilon0 phi E^n - dt phi2 J_app. Each 
// momentum equation gives Mbar_s = T_s (R_s + u_s F), u_s = h_s rho_s/epsilon0, and Ampere's law becomes 
//   N F = G - kap sum_s qbym_s T_s R_s,   N = I + kap sum_s qbym_s u_s T_s = p I + q B B^T - r [B x], 
//   (p - 1, q, r) = kap sum_s qbym_s u_s (1, h_s^2, h_s)/(1 + h_s^2 |B|^2). 
// The momenta are evaluated as 
//   Mbar_s = T_s N^-1 [R_s + u_s G + kap sum_{t != s} qbym_t T_t (u_t R_s - u_s R_t)], 
// which is T_s (R_s + u_s F) without its cancellation for omega_p dt >> 1 (there u_s F nearly 
// cancels R_s, and the sum of the two loses (omega_p dt)^2/4 in relative accuracy). Every 
// denominator is at least 1 for rho_s >= 0, also at B = 0. 
//   rho, accel, M:  density, applied acceleration and momentum at the node, species after species 
//                   (rho[s], accel[3 s + c], M[3 s + c]). 
//   ext_E, B:       external electric field and total magnetic field at the node. 
//   g2, phi, phi2:  coefficients of the resistive layer at the node (1, 1, 1/2 without one). 
//   M, E:           old time in, new time out: M^{n+1} = 2 Mbar - M^n and 
//                   E^{n+1} = (phi/phi2) Ebar - (phi^2/phi2 - g2) E^n. 
GKYL_CU_DH static inline void fluid_em_coupling_node_solve(int num_species, const double *qbym, 
  double epsilon0, bool is_field_static, double dt, double g2, double phi, double phi2, 
  const double *rho, const double *accel, const double *ext_E, const double *B, 
  const double *app_current, double *M, double *E) 
{ 
  const double kap = dt*phi2; 
  const double cpl = is_field_static ? 0.0 : kap; 
  const double B2 = B[0]*B[0] + B[1]*B[1] + B[2]*B[2]; 
  double p = 1.0, q = 0.0, r = 0.0; 
  double G[3], V[3], F[3], R[GKYL_MAX_SPECIES][3], h[GKYL_MAX_SPECIES], w[GKYL_MAX_SPECIES], u[GKYL_MAX_SPECIES]; 
  for (int c = 0; c < 3; ++c) { 
    G[c] = epsilon0*phi*E[c] - kap*app_current[c]; 
    V[c] = G[c]; 
  } 
  for (int s = 0; s < num_species; ++s) { 
    double TR[3]; 
    h[s] = 0.5*dt*qbym[s]; 
    w[s] = 1.0/(1.0 + h[s]*h[s]*B2); 
    u[s] = h[s]*rho[s]/epsilon0; 
    for (int c = 0; c < 3; ++c) R[s][c] = M[3*s + c] + 0.5*dt*rho[s]*(qbym[s]*ext_E[c] + accel[3*s + c]); 
    fluid_em_coupling_gyro(h[s], w[s], B, R[s], TR); 
    const double cs = cpl*qbym[s]*u[s]*w[s]; 
    p += cs; 
    q += cs*h[s]*h[s]; 
    r += cs*h[s]; 
    for (int c = 0; c < 3; ++c) V[c] -= cpl*qbym[s]*TR[c]; 
  } 
  const double d1 = 1.0/(p*p + r*r*B2); 
  const double d2 = (r*r - p*q)*d1/(p + q*B2); 
  fluid_em_coupling_ampere_inv(p, r, d1, d2, B, V, F); 
  const double cEbar = phi/phi2, cE = phi*phi/phi2 - g2; 
  for (int c = 0; c < 3; ++c) E[c] = cEbar*F[c]/epsilon0 - cE*E[c]; 
  for (int s = 0; s < num_species; ++s) { 
    double X[3], D[3], TD[3], Y[3], Mbar[3]; 
    for (int c = 0; c < 3; ++c) X[c] = R[s][c] + u[s]*G[c]; 
    for (int t = 0; t < num_species; ++t) { 
      // the term t = s vanishes 
      for (int c = 0; c < 3; ++c) D[c] = u[t]*R[s][c] - u[s]*R[t][c]; 
      fluid_em_coupling_gyro(h[t], w[t], B, D, TD); 
      for (int c = 0; c < 3; ++c) X[c] += cpl*qbym[t]*TD[c]; 
    } 
    fluid_em_coupling_ampere_inv(p, r, d1, d2, B, X, Y); 
    fluid_em_coupling_gyro(h[s], w[s], B, Y, Mbar); 
    for (int c = 0; c < 3; ++c) M[3*s + c] = 2.0*Mbar[c] - M[3*s + c]; 
  } 
} 

// p=1 serendipity in 1x: values at the 2 Gauss-Legendre nodes, and back. 
GKYL_CU_DH static inline void fluid_em_coupling_1x_ser_p1_nodal(const double *f, double *fq) 
{ 
  fq[0] = 0.7071067811865475*f[0]-0.7071067811865475*f[1]; 
  fq[1] = 0.7071067811865475*f[1]+0.7071067811865475*f[0]; 
} 
GKYL_CU_DH static inline void fluid_em_coupling_1x_ser_p1_modal(const double *fq, double *f) 
{ 
  f[0] = 0.7071067811865475*fq[1]+0.7071067811865475*fq[0]; 
  f[1] = 0.7071067811865475*fq[1]-0.7071067811865475*fq[0]; 
} 
GKYL_CU_DH void fluid_em_coupling_1x_ser_p1(int num_species, const double qbym[GKYL_MAX_SPECIES],
  const bool has_energy[GKYL_MAX_SPECIES], double epsilon0, bool is_field_static, double dt,
  const double *app_accel[GKYL_MAX_SPECIES], const double *ext_em, const double *app_current,
  const double *curl_current, const double *sigma, double* GKYL_RESTRICT fluid[GKYL_MAX_SPECIES],
  double* GKYL_RESTRICT em); 

// p=1 serendipity in 2x: values at the 4 Gauss-Legendre nodes, and back. 
GKYL_CU_DH static inline void fluid_em_coupling_2x_ser_p1_nodal(const double *f, double *fq) 
{ 
  fq[0] = 0.5*f[3]-0.5*f[2]-0.5*f[1]+0.5*f[0]; 
  fq[1] = -(0.5*f[3])+0.5*f[2]-0.5*f[1]+0.5*f[0]; 
  fq[2] = -(0.5*f[3])-0.5*f[2]+0.5*f[1]+0.5*f[0]; 
  fq[3] = 0.5*f[3]+0.5*f[2]+0.5*f[1]+0.5*f[0]; 
} 
GKYL_CU_DH static inline void fluid_em_coupling_2x_ser_p1_modal(const double *fq, double *f) 
{ 
  f[0] = 0.5*fq[3]+0.5*fq[2]+0.5*fq[1]+0.5*fq[0]; 
  f[1] = 0.5*fq[3]+0.5*fq[2]-0.5*fq[1]-0.5*fq[0]; 
  f[2] = 0.5*fq[3]-0.5*fq[2]+0.5*fq[1]-0.5*fq[0]; 
  f[3] = 0.5*fq[3]-0.5*fq[2]-0.5*fq[1]+0.5*fq[0]; 
} 
GKYL_CU_DH void fluid_em_coupling_2x_ser_p1(int num_species, const double qbym[GKYL_MAX_SPECIES],
  const bool has_energy[GKYL_MAX_SPECIES], double epsilon0, bool is_field_static, double dt,
  const double *app_accel[GKYL_MAX_SPECIES], const double *ext_em, const double *app_current,
  const double *curl_current, const double *sigma, double* GKYL_RESTRICT fluid[GKYL_MAX_SPECIES],
  double* GKYL_RESTRICT em); 

// p=1 serendipity in 3x: values at the 8 Gauss-Legendre nodes, and back. 
GKYL_CU_DH static inline void fluid_em_coupling_3x_ser_p1_nodal(const double *f, double *fq) 
{ 
  fq[0] = -(0.3535533905932737*f[7])+0.3535533905932737*f[6]+0.3535533905932737*f[5]+0.3535533905932737*f[4]-0.3535533905932737*f[3]-0.3535533905932737*f[2]-0.3535533905932737*f[1]+0.3535533905932737*f[0]; 
  fq[1] = 0.3535533905932737*f[7]-0.3535533905932737*f[6]-0.3535533905932737*f[5]+0.3535533905932737*f[4]+0.3535533905932737*f[3]-0.3535533905932737*f[2]-0.3535533905932737*f[1]+0.3535533905932737*f[0]; 
  fq[2] = 0.3535533905932737*f[7]-0.3535533905932737*f[6]+0.3535533905932737*f[5]-0.3535533905932737*f[4]-0.3535533905932737*f[3]+0.3535533905932737*f[2]-0.3535533905932737*f[1]+0.3535533905932737*f[0]; 
  fq[3] = -(0.3535533905932737*f[7])+0.3535533905932737*f[6]-0.3535533905932737*f[5]-0.3535533905932737*f[4]+0.3535533905932737*f[3]+0.3535533905932737*f[2]-0.3535533905932737*f[1]+0.3535533905932737*f[0]; 
  fq[4] = 0.3535533905932737*f[7]+0.3535533905932737*f[6]-0.3535533905932737*f[5]-0.3535533905932737*f[4]-0.3535533905932737*f[3]-0.3535533905932737*f[2]+0.3535533905932737*f[1]+0.3535533905932737*f[0]; 
  fq[5] = -(0.3535533905932737*f[7])-0.3535533905932737*f[6]+0.3535533905932737*f[5]-0.3535533905932737*f[4]+0.3535533905932737*f[3]-0.3535533905932737*f[2]+0.3535533905932737*f[1]+0.3535533905932737*f[0]; 
  fq[6] = -(0.3535533905932737*f[7])-0.3535533905932737*f[6]-0.3535533905932737*f[5]+0.3535533905932737*f[4]-0.3535533905932737*f[3]+0.3535533905932737*f[2]+0.3535533905932737*f[1]+0.3535533905932737*f[0]; 
  fq[7] = 0.3535533905932737*f[7]+0.3535533905932737*f[6]+0.3535533905932737*f[5]+0.3535533905932737*f[4]+0.3535533905932737*f[3]+0.3535533905932737*f[2]+0.3535533905932737*f[1]+0.3535533905932737*f[0]; 
} 
GKYL_CU_DH static inline void fluid_em_coupling_3x_ser_p1_modal(const double *fq, double *f) 
{ 
  f[0] = 0.3535533905932737*fq[7]+0.3535533905932737*fq[6]+0.3535533905932737*fq[5]+0.3535533905932737*fq[4]+0.3535533905932737*fq[3]+0.3535533905932737*fq[2]+0.3535533905932737*fq[1]+0.3535533905932737*fq[0]; 
  f[1] = 0.3535533905932737*fq[7]+0.3535533905932737*fq[6]+0.3535533905932737*fq[5]+0.3535533905932737*fq[4]-0.3535533905932737*fq[3]-0.3535533905932737*fq[2]-0.3535533905932737*fq[1]-0.3535533905932737*fq[0]; 
  f[2] = 0.3535533905932737*fq[7]+0.3535533905932737*fq[6]-0.3535533905932737*fq[5]-0.3535533905932737*fq[4]+0.3535533905932737*fq[3]+0.3535533905932737*fq[2]-0.3535533905932737*fq[1]-0.3535533905932737*fq[0]; 
  f[3] = 0.3535533905932737*fq[7]-0.3535533905932737*fq[6]+0.3535533905932737*fq[5]-0.3535533905932737*fq[4]+0.3535533905932737*fq[3]-0.3535533905932737*fq[2]+0.3535533905932737*fq[1]-0.3535533905932737*fq[0]; 
  f[4] = 0.3535533905932737*fq[7]+0.3535533905932737*fq[6]-0.3535533905932737*fq[5]-0.3535533905932737*fq[4]-0.3535533905932737*fq[3]-0.3535533905932737*fq[2]+0.3535533905932737*fq[1]+0.3535533905932737*fq[0]; 
  f[5] = 0.3535533905932737*fq[7]-0.3535533905932737*fq[6]+0.3535533905932737*fq[5]-0.3535533905932737*fq[4]-0.3535533905932737*fq[3]+0.3535533905932737*fq[2]-0.3535533905932737*fq[1]+0.3535533905932737*fq[0]; 
  f[6] = 0.3535533905932737*fq[7]-0.3535533905932737*fq[6]-0.3535533905932737*fq[5]+0.3535533905932737*fq[4]+0.3535533905932737*fq[3]-0.3535533905932737*fq[2]-0.3535533905932737*fq[1]+0.3535533905932737*fq[0]; 
  f[7] = 0.3535533905932737*fq[7]-0.3535533905932737*fq[6]-0.3535533905932737*fq[5]+0.3535533905932737*fq[4]-0.3535533905932737*fq[3]+0.3535533905932737*fq[2]+0.3535533905932737*fq[1]-0.3535533905932737*fq[0]; 
} 
GKYL_CU_DH void fluid_em_coupling_3x_ser_p1(int num_species, const double qbym[GKYL_MAX_SPECIES],
  const bool has_energy[GKYL_MAX_SPECIES], double epsilon0, bool is_field_static, double dt,
  const double *app_accel[GKYL_MAX_SPECIES], const double *ext_em, const double *app_current,
  const double *curl_current, const double *sigma, double* GKYL_RESTRICT fluid[GKYL_MAX_SPECIES],
  double* GKYL_RESTRICT em); 

EXTERN_C_END 
