#pragma once

#include <float.h>
#include <math.h>

#include <gkyl_eqn_type.h>
#include <gkyl_util.h>
#include <gkyl_wv_mhd.h>

// Ideal MHD at one face, in the frame of the face (unit normal, first tangent, second tangent).
// The magnetic field is in units with mu_0 = 1 (magnetic pressure |B|^2/2): a state of SI units
// with another permeability enters with its field and psi over sqrt(mu_0), and the fields and
// potentials of the waves, fluctuations and fluxes leave times sqrt(mu_0)
// (gkyl_mhd_frame_scale_field). The state has 9 components, [rho, rho u, E, B, psi], with the two
// vectors in the frame:
//
//   [rho, rho u_n, rho u_1, rho u_2, E, B_n, B_1, B_2, psi],
//
// E = p/(gas_gamma - 1) + rho |u|^2/2 + |B|^2/2 + psi^2/2, and the flux through the face is the
// flux along the normal. psi is the correction potential of the divergence cleaning, in the units
// of B. The energy holds that of psi and its flux the GLM term c_h psi B_n (Derigs et al., JCP 364,
// 420 (2018)): the (B_n, psi) waves exchange magnetic energy with psi^2/2, not with the gas, and
// the damping of psi removes psi^2/2 from E (gkyl_mhd_frame_glm_damp) leaving the pressure
// unchanged. Without them the gas absorbs the change of |B_n|^2/2 of the cleaning, which drives
// the pressure negative where beta is low. The normal field is treated by the divergence scheme
// (enum gkyl_wv_mhd_div_constraint):
//
//   GKYL_MHD_DIVB_NONE: B_n has no flux; the Riemann problem is solved with B_n set to the average
//     of the two sides.
//   GKYL_MHD_DIVB_GLM: mixed hyperbolic-parabolic correction of Dedner et al. (2002): the flux of
//     B_n is c_h psi and that of psi is c_h B_n (the damping of psi is a source). The linear
//     (B_n, psi) problem is solved first; its middle state (B_n*, psi*) is used on both sides of
//     the MHD Riemann problem (Mignone & Tzeferacos 2010).
//   GKYL_MHD_DIVB_EIGHT_WAVES: Powell (1994): B_n is advected with the normal velocity by an eighth
//     wave, and the fluctuations hold the non-conservative Powell source; psi is not used.
//
// The MHD Riemann problem is solved between the decoupled states, the two states with B_n and psi
// set to their middle values at fixed pressure (gkyl_mhd_frame_div_states). Its waves are those of
// one of the solvers (Roe, HLLD, HLL, Lax) and the waves of the divergence scheme are added before
// (the left one) and after (the right one). For GLM and no correction the fluctuations add the
// flux differences between each state and its decoupled state, so that they sum to the jump in the
// flux; the numerical flux is F(q_l) + amdq.
//
// The characteristic decomposition of a jump at a state (gkyl_mhd_frame_char_amp) has the 7 waves
// of MHD with B_n fixed, in the normalization of Roe & Balsara (1996), and two waves of the normal
// field (gkyl_mhd_frame_char_speeds). The 7 waves are evaluated through the primitive jumps
// (rho, u, Pi, B_1, B_2), Pi = p + X rho, at which the linearization of Cargo & Gallice (1997) is
// the Jacobian of MHD in primitive variables with the sound speed of gkyl_mhd_frame_eig_init. At a
// single state X = 0.

// Number of components of the state.
#define GKYL_MHD_FRAME_NUM_EQN 9
// Number of waves of MHD with the normal field fixed.
#define GKYL_MHD_FRAME_NUM_MHD_WAVES 7

// Eigensystem of MHD with B_n fixed at a state (or at the Roe average of two states).
struct gkyl_mhd_frame_eig {
  double gas_gamma; // Adiabatic index.
  double rho, sqrt_rho; // Density and its square root.
  double u[3]; // Velocity in the frame.
  double bn, bt[2]; // Normal field and the two tangential components.
  double x; // X of Cargo & Gallice (zero at a single state).
  double a2, a; // Sound speed squared and sound speed of the linearization.
  double ca, cs, cf; // Normal Alfven, slow and fast speeds.
  double alpha_f, alpha_s; // Normalization of the magnetosonic waves (Roe & Balsara 1996).
  double beta1, beta2; // Direction of the tangential field.
  double sgn_bn; // Sign of B_n (+1 for B_n = 0).
  double psi; // GLM potential (d E/d psi; 0 unless set after gkyl_mhd_frame_eig_init).
};

/**
 * A state, wave, fluctuation or flux with its field and correction potential (components 5 to 8)
 * times a factor: 1/sqrt(mu_0) takes a state of SI units to the units of this header, sqrt(mu_0)
 * takes the field components of a result back.
 *
 * @param fac Factor of the field and of psi.
 * @param q State (9 components).
 * @param qout On output, the scaled state (may be q).
 */
GKYL_CU_DH static inline void
gkyl_mhd_frame_scale_field(double fac, const double *q, double *qout)
{
  for (int i = 0; i < 5; ++i) {
    qout[i] = q[i];
  }
  for (int i = 5; i < 9; ++i) {
    qout[i] = fac * q[i];
  }
}

/**
 * Pressure of a state.
 *
 * @param gas_gamma Adiabatic index.
 * @param q State.
 * @return Pressure.
 */
GKYL_CU_DH static inline double
gkyl_mhd_frame_pressure(double gas_gamma, const double *q)
{
  return (gas_gamma - 1.0) * (q[4] - 0.5 * (q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) / q[0] -
                              0.5 * (q[5] * q[5] + q[6] * q[6] + q[7] * q[7]) - 0.5 * q[8] * q[8]);
}

/**
 * Flux of a state along the normal of the frame. With GLM the flux of B_n is ch psi, that of psi
 * is ch B_n and the energy flux holds ch psi B_n; ch = 0 gives the flux without correction (and of
 * the eight-wave scheme).
 *
 * @param gas_gamma Adiabatic index.
 * @param ch Speed of the divergence correction (0 without GLM).
 * @param q State in the frame.
 * @param flux On output, the flux.
 */
GKYL_CU_DH static inline void
gkyl_mhd_frame_flux(double gas_gamma, double ch, const double *q, double *flux)
{
  double rho = q[0], u = q[1] / rho, v = q[2] / rho, w = q[3] / rho;
  double bn = q[5], b1 = q[6], b2 = q[7];
  double pt = gkyl_mhd_frame_pressure(gas_gamma, q) + 0.5 * (bn * bn + b1 * b1 + b2 * b2);
  double ub = u * bn + v * b1 + w * b2;

  flux[0] = q[1];
  flux[1] = q[1] * u + pt - bn * bn;
  flux[2] = q[2] * u - bn * b1;
  flux[3] = q[3] * u - bn * b2;
  flux[4] = (q[4] - 0.5 * q[8] * q[8] + pt) * u - bn * ub + ch * q[8] * bn;
  flux[5] = ch * q[8];
  flux[6] = b1 * u - bn * v;
  flux[7] = b2 * u - bn * w;
  flux[8] = ch * bn;
}

/**
 * Product of the Jacobian of the flux along the normal of the frame (gkyl_mhd_frame_flux) with a
 * vector: the change of the flux with the change dq of the state, to first order, from the changes
 * of the velocity and of the pressure. A component of the product whose terms all hold a factor
 * that is zero is exactly zero.
 *
 * @param gas_gamma Adiabatic index.
 * @param ch Speed of the divergence correction (0 without GLM).
 * @param q State in the frame.
 * @param dq Vector (change of the state) in the frame.
 * @param out On output, the product.
 */
GKYL_CU_DH static inline void
gkyl_mhd_frame_flux_jac_vec(
  double gas_gamma, double ch, const double *q, const double *dq, double *out
)
{
  double rho = q[0], rrho = 1.0 / rho;
  double u = q[1] * rrho, v = q[2] * rrho, w = q[3] * rrho;
  double bn = q[5], b1 = q[6], b2 = q[7], psi = q[8];
  double drho = dq[0], dbn = dq[5], db1 = dq[6], db2 = dq[7], dpsi = dq[8];
  double du = (dq[1] - u * drho) * rrho;
  double dv = (dq[2] - v * drho) * rrho;
  double dw = (dq[3] - w * drho) * rrho;
  double bdb = bn * dbn + b1 * db1 + b2 * db2;
  double dpr = (gas_gamma - 1.0) * (dq[4] - (u * dq[1] + v * dq[2] + w * dq[3]) +
                                    0.5 * (u * u + v * v + w * w) * drho - bdb - psi * dpsi);
  double pt = gkyl_mhd_frame_pressure(gas_gamma, q) + 0.5 * (bn * bn + b1 * b1 + b2 * b2);
  double dpt = dpr + bdb;
  double ub = u * bn + v * b1 + w * b2;
  double dub = du * bn + dv * b1 + dw * b2 + u * dbn + v * db1 + w * db2;

  out[0] = dq[1];
  out[1] = dq[1] * u + q[1] * du + dpt - 2.0 * bn * dbn;
  out[2] = dq[2] * u + q[2] * du - dbn * b1 - bn * db1;
  out[3] = dq[3] * u + q[3] * du - dbn * b2 - bn * db2;
  out[4] = (dq[4] - psi * dpsi + dpt) * u + (q[4] - 0.5 * psi * psi + pt) * du - dbn * ub -
           bn * dub + ch * (dpsi * bn + psi * dbn);
  out[5] = ch * dpsi;
  out[6] = db1 * u + b1 * du - dbn * v - bn * dv;
  out[7] = db2 * u + b2 * du - dbn * w - bn * dw;
  out[8] = ch * dbn;
}

/**
 * Flux of a state along a direction n of space (not necessarily a unit vector), n_j F^j with F^j
 * the flux along the axis j (that of gkyl_mhd_frame_flux in a frame whose normal is the axis). The
 * induction flux is n_j (u^j B_k - B^j u_k), whose term j = k vanishes, plus c_h psi n_k with GLM.
 *
 * @param gas_gamma Adiabatic index.
 * @param ch Speed of the divergence correction (0 without GLM).
 * @param n Direction.
 * @param q State.
 * @param flux On output, the flux.
 */
GKYL_CU_DH static inline void
gkyl_mhd_frame_dir_flux(double gas_gamma, double ch, const double *n, const double *q, double *flux)
{
  double rho = q[0], u[3] = {q[1] / rho, q[2] / rho, q[3] / rho};
  const double *B = &q[5];
  double pt =
    gkyl_mhd_frame_pressure(gas_gamma, q) + 0.5 * (B[0] * B[0] + B[1] * B[1] + B[2] * B[2]);
  double ub = u[0] * B[0] + u[1] * B[1] + u[2] * B[2];
  double un = n[0] * u[0] + n[1] * u[1] + n[2] * u[2];
  double bn = n[0] * B[0] + n[1] * B[1] + n[2] * B[2];
  // u^j B_k - B^j u_k for j < k.
  double e01 = u[0] * B[1] - B[0] * u[1];
  double e02 = u[0] * B[2] - B[0] * u[2];
  double e12 = u[1] * B[2] - B[1] * u[2];
  double cpsi = ch * q[8];

  flux[0] = n[0] * q[1] + n[1] * q[2] + n[2] * q[3];
  for (int i = 0; i < 3; ++i) {
    flux[1 + i] = q[1 + i] * un + pt * n[i] - B[i] * bn;
  }
  flux[4] = (q[4] - 0.5 * q[8] * q[8] + pt) * un - bn * ub + cpsi * bn;
  flux[5] = (n[1] * (-e01) + n[2] * (-e02)) + cpsi * n[0];
  flux[6] = (n[0] * e01 + n[2] * (-e12)) + cpsi * n[1];
  flux[7] = (n[0] * e02 + n[1] * e12) + cpsi * n[2];
  flux[8] = ch * bn;
}

/**
 * Damping of the correction potential of GLM at a point (the mixed correction of Dedner et al.
 * 2002): the rates of change of psi, -rate psi, and of the energy, which holds psi^2/2,
 * -rate psi^2, so that the pressure is unchanged.
 *
 * @param rate Damping rate of psi.
 * @param psi Correction potential.
 * @param psi_rate On output, the rate of change of psi.
 * @param energy_rate On output, the rate of change of the energy.
 */
GKYL_CU_DH static inline void
gkyl_mhd_frame_glm_source(double rate, double psi, double *psi_rate, double *energy_rate)
{
  *psi_rate = -rate * psi;
  *energy_rate = -rate * psi * psi;
}

/**
 * The damping of gkyl_mhd_frame_glm_source over a time step, exactly: psi times
 * decay = exp(-rate dt), and the energy less what psi^2/2 loses.
 *
 * @param decay Factor of psi over the step.
 * @param psi Correction potential, updated in place.
 * @param energy Energy, updated in place.
 */
GKYL_CU_DH static inline void
gkyl_mhd_frame_glm_damp(double decay, double *psi, double *energy)
{
  *energy -= 0.5 * psi[0] * psi[0] * (1.0 - decay * decay);
  *psi *= decay;
}

/**
 * Fast magnetosonic speed along the normal of the frame.
 *
 * @param gas_gamma Adiabatic index.
 * @param q State in the frame.
 * @return Fast speed.
 */
GKYL_CU_DH static inline double
gkyl_mhd_frame_fast_speed(double gas_gamma, const double *q)
{
  double rho = q[0];
  double a2 = gas_gamma * gkyl_mhd_frame_pressure(gas_gamma, q) / rho;
  double ca2 = q[5] * q[5] / rho, b2 = (q[5] * q[5] + q[6] * q[6] + q[7] * q[7]) / rho;
  double t = a2 + b2;
  // cf^2 = (t + sqrt(t^2 - 4 a2 ca2))/2, with the discriminant written without cancellation.
  double bt2 = b2 - ca2;
  double disc = sqrt((a2 - ca2) * (a2 - ca2) + bt2 * (2.0 * (a2 + ca2) + bt2));
  return sqrt(0.5 * (t + disc));
}

/**
 * Largest absolute characteristic speed of MHD along the normal of the frame, |u_n| + c_f.
 *
 * @param gas_gamma Adiabatic index.
 * @param q State in the frame.
 * @return Largest absolute speed.
 */
GKYL_CU_DH static inline double
gkyl_mhd_frame_max_abs_speed(double gas_gamma, const double *q)
{
  return fabs(q[1] / q[0]) + gkyl_mhd_frame_fast_speed(gas_gamma, q);
}

/**
 * Components of a state in the frame of a face: the momentum and the magnetic field are contracted
 * with the vectors of the frame.
 *
 * @param tau1 First tangent of the frame.
 * @param tau2 Second tangent of the frame.
 * @param norm Unit normal of the frame.
 * @param qglobal State.
 * @param qlocal On output, the state in the frame.
 */
GKYL_CU_DH static inline void
gkyl_mhd_frame_rot_to_local(
  const double *tau1, const double *tau2, const double *norm, const double *GKYL_RESTRICT qglobal,
  double *GKYL_RESTRICT qlocal
)
{
  qlocal[0] = qglobal[0];
  qlocal[4] = qglobal[4];
  qlocal[8] = qglobal[8];
  for (int v = 1; v < 9; v += 4) {
    qlocal[v] = qglobal[v] * norm[0] + qglobal[v + 1] * norm[1] + qglobal[v + 2] * norm[2];
    qlocal[v + 1] = qglobal[v] * tau1[0] + qglobal[v + 1] * tau1[1] + qglobal[v + 2] * tau1[2];
    qlocal[v + 2] = qglobal[v] * tau2[0] + qglobal[v + 1] * tau2[1] + qglobal[v + 2] * tau2[2];
  }
}

/**
 * State (or flux) from its components in an orthonormal frame of a face.
 *
 * @param tau1 First tangent of the frame.
 * @param tau2 Second tangent of the frame.
 * @param norm Unit normal of the frame.
 * @param qlocal State in the frame.
 * @param qglobal On output, the state.
 */
GKYL_CU_DH static inline void
gkyl_mhd_frame_rot_to_global(
  const double *tau1, const double *tau2, const double *norm, const double *GKYL_RESTRICT qlocal,
  double *GKYL_RESTRICT qglobal
)
{
  qglobal[0] = qlocal[0];
  qglobal[4] = qlocal[4];
  qglobal[8] = qlocal[8];
  for (int v = 1; v < 9; v += 4) {
    for (int d = 0; d < 3; ++d) {
      qglobal[v + d] = qlocal[v] * norm[d] + qlocal[v + 1] * tau1[d] + qlocal[v + 2] * tau2[d];
    }
  }
}

/**
 * Eigensystem of MHD with B_n fixed from the averages of the linearization. The sound speed is
 * a^2 = (gas_gamma - 1)(H - |u|^2/2 - |B|^2/rho) - (gas_gamma - 2) X, floored at a small multiple
 * of the magnetic and kinetic scales.
 *
 * @param gas_gamma Adiabatic index.
 * @param rho Density.
 * @param u Velocity in the frame (3 components).
 * @param enth Total specific enthalpy H = (E + p + |B|^2/2)/rho.
 * @param bn Normal field.
 * @param b1 First tangential field.
 * @param b2 Second tangential field.
 * @param x X of Cargo & Gallice (0 at a single state).
 * @param eig On output, the eigensystem.
 */
GKYL_CU_DH static inline void
gkyl_mhd_frame_eig_init(
  double gas_gamma, double rho, const double *u, double enth, double bn, double b1, double b2,
  double x, struct gkyl_mhd_frame_eig *eig
)
{
  eig->gas_gamma = gas_gamma;
  eig->rho = rho;
  eig->sqrt_rho = sqrt(rho);
  for (int d = 0; d < 3; ++d) {
    eig->u[d] = u[d];
  }
  eig->bn = bn;
  eig->bt[0] = b1;
  eig->bt[1] = b2;
  eig->x = x;

  double q2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
  double ca2 = bn * bn / rho, bt2 = (b1 * b1 + b2 * b2) / rho;
  double a2 = (gas_gamma - 1.0) * (enth - 0.5 * q2 - ca2 - bt2) - (gas_gamma - 2.0) * x;
  a2 = fmax(a2, DBL_EPSILON * (enth + ca2 + bt2 + q2) + DBL_MIN);
  double disc = sqrt((a2 - ca2) * (a2 - ca2) + bt2 * (2.0 * (a2 + ca2) + bt2));
  double cf2 = 0.5 * (a2 + ca2 + bt2 + disc);
  double cs2 = a2 * ca2 / cf2;

  eig->a2 = a2;
  eig->a = sqrt(a2);
  eig->ca = sqrt(ca2);
  eig->cf = sqrt(cf2);
  eig->cs = sqrt(cs2);

  // alpha_f^2 = (a^2 - cs^2)/(cf^2 - cs^2) and alpha_s^2 = (cf^2 - a^2)/(cf^2 - cs^2), written
  // without cancellation; (1, 0) where the fast and slow speeds coincide.
  if (disc > 0.0) {
    double r = (a2 - ca2 - bt2) / disc;
    eig->alpha_f = sqrt(fmin(fmax(0.5 * (1.0 + r), 0.0), 1.0));
    eig->alpha_s = sqrt(fmin(fmax(0.5 * (1.0 - r), 0.0), 1.0));
  } else {
    eig->alpha_f = 1.0;
    eig->alpha_s = 0.0;
  }

  double bt = sqrt(b1 * b1 + b2 * b2);
  if (bt > 0.0) {
    eig->beta1 = b1 / bt;
    eig->beta2 = b2 / bt;
  } else {
    eig->beta1 = eig->beta2 = 0.7071067811865476;
  }
  eig->sgn_bn = bn >= 0.0 ? 1.0 : -1.0;
  eig->psi = 0.0;
}

/**
 * Eigensystem of MHD with B_n fixed at a state (X = 0).
 *
 * @param gas_gamma Adiabatic index.
 * @param q State in the frame.
 * @param eig On output, the eigensystem.
 */
GKYL_CU_DH static inline void
gkyl_mhd_frame_eig_state(double gas_gamma, const double *q, struct gkyl_mhd_frame_eig *eig)
{
  double rho = q[0];
  double u[3] = {q[1] / rho, q[2] / rho, q[3] / rho};
  double pr = gkyl_mhd_frame_pressure(gas_gamma, q);
  double enth =
    (q[4] - 0.5 * q[8] * q[8] + pr + 0.5 * (q[5] * q[5] + q[6] * q[6] + q[7] * q[7])) / rho;
  gkyl_mhd_frame_eig_init(gas_gamma, rho, u, enth, q[5], q[6], q[7], 0.0, eig);
  eig->psi = q[8];
}

/**
 * Eigensystem of the Roe linearization of two states with the same normal field (Cargo & Gallice
 * 1997): density sqrt(rho_l rho_r), velocity and enthalpy weighted by sqrt(rho), tangential field
 * weighted by sqrt(rho) of the other side, and X = |B_t,r - B_t,l|^2/(2 (sqrt(rho_l) +
 * sqrt(rho_r))^2). For any jump with the normal field fixed, sum_k lambda_k amp_k r_k is the jump
 * in the flux.
 *
 * @param gas_gamma Adiabatic index.
 * @param ql Left state in the frame.
 * @param qr Right state in the frame (q[5] equal to that of ql).
 * @param eig On output, the eigensystem.
 */
GKYL_CU_DH static inline void
gkyl_mhd_frame_eig_roe(
  double gas_gamma, const double *ql, const double *qr, struct gkyl_mhd_frame_eig *eig
)
{
  double srl = sqrt(ql[0]), srr = sqrt(qr[0]);
  double wl = srl / (srl + srr), wr = srr / (srl + srr);
  double u[3];
  for (int d = 0; d < 3; ++d) {
    u[d] = wl * ql[1 + d] / ql[0] + wr * qr[1 + d] / qr[0];
  }
  double pl = gkyl_mhd_frame_pressure(gas_gamma, ql);
  double pr = gkyl_mhd_frame_pressure(gas_gamma, qr);
  double hl =
    (ql[4] - 0.5 * ql[8] * ql[8] + pl + 0.5 * (ql[5] * ql[5] + ql[6] * ql[6] + ql[7] * ql[7])) /
    ql[0];
  double hr =
    (qr[4] - 0.5 * qr[8] * qr[8] + pr + 0.5 * (qr[5] * qr[5] + qr[6] * qr[6] + qr[7] * qr[7])) /
    qr[0];
  double db1 = qr[6] - ql[6], db2 = qr[7] - ql[7];
  double x = (db1 * db1 + db2 * db2) / (2.0 * (srl + srr) * (srl + srr));
  double b1 = wr * ql[6] + wl * qr[6], b2 = wr * ql[7] + wl * qr[7];
  gkyl_mhd_frame_eig_init(
    gas_gamma, srl * srr, u, wl * hl + wr * hr, 0.5 * (ql[5] + qr[5]), b1, b2, x, eig
  );
  // Where the averaged tangential field vanishes (a reversal of the field) its direction is that
  // of the jump: each wave of states with the tangential field along one line then has its
  // tangential field and velocity along that line.
  double dbt = sqrt(db1 * db1 + db2 * db2);
  if (!(b1 * b1 + b2 * b2 > 0.0) && dbt > 0.0) {
    eig->beta1 = db1 / dbt;
    eig->beta2 = db2 / dbt;
  }
}

/**
 * Speeds of the 7 waves of MHD with B_n fixed, in the order u_n - c_f, u_n - c_a, u_n - c_s, u_n,
 * u_n + c_s, u_n + c_a, u_n + c_f.
 *
 * @param eig Eigensystem.
 * @param s On output, the 7 speeds.
 */
GKYL_CU_DH static inline void
gkyl_mhd_frame_mhd_speeds(const struct gkyl_mhd_frame_eig *eig, double *s)
{
  double un = eig->u[0];
  s[0] = un - eig->cf;
  s[1] = un - eig->ca;
  s[2] = un - eig->cs;
  s[3] = un;
  s[4] = un + eig->cs;
  s[5] = un + eig->ca;
  s[6] = un + eig->cf;
}

/**
 * Amplitudes of the 7 waves of MHD with B_n fixed in a jump of the state: the projections of the
 * primitive jumps (rho, u, Pi, B_1, B_2) of the linearization on the left eigenvectors. The jump
 * of B_n and psi is not read: the jump must hold the change of the energy with B_n at fixed
 * pressure only through dq[4] (see gkyl_mhd_frame_char_amp).
 *
 * @param eig Eigensystem.
 * @param dq Jump of the state (9 components).
 * @param amp On output, the 7 amplitudes.
 */
GKYL_CU_DH static inline void
gkyl_mhd_frame_mhd_amp(const struct gkyl_mhd_frame_eig *eig, const double *dq, double *amp)
{
  double g1 = eig->gas_gamma - 1.0, rho = eig->rho, srho = eig->sqrt_rho;
  const double *u = eig->u;
  double q2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];

  double drho = dq[0];
  double du = (dq[1] - u[0] * drho) / rho;
  double dv = (dq[2] - u[1] * drho) / rho;
  double dw = (dq[3] - u[2] * drho) / rho;
  double dpi = g1 * (dq[4] - (u[0] * dq[1] + u[1] * dq[2] + u[2] * dq[3]) + 0.5 * q2 * drho -
                     eig->bt[0] * dq[6] - eig->bt[1] * dq[7]) -
               (g1 - 1.0) * eig->x * drho;
  double db1 = dq[6], db2 = dq[7];

  double a = eig->a, a2 = eig->a2, af = eig->alpha_f, as = eig->alpha_s;
  double cf = eig->cf, cs = eig->cs, sgn = eig->sgn_bn;
  double be1 = eig->beta1, be2 = eig->beta2;
  double r2a2 = 0.5 / a2;

  double vbet = be1 * dv + be2 * dw; // velocity along the tangential field
  double bbet = (be1 * db1 + be2 * db2) / srho; // field along the tangential field
  double vperp = -be2 * dv + be1 * dw; // velocity across the tangential field
  double bperp = (be2 * db1 - be1 * db2) / srho; // field across the tangential field

  double fast_sym = af * dpi / rho + as * a * bbet; // part common to both fast waves
  double fast_asym = af * cf * du - as * cs * sgn * vbet; // part of opposite signs
  double slow_sym = as * dpi / rho - af * a * bbet;
  double slow_asym = as * cs * du + af * cf * sgn * vbet;

  amp[0] = r2a2 * (fast_sym - fast_asym);
  amp[1] = 0.5 * (vperp - sgn * bperp);
  amp[2] = r2a2 * (slow_sym - slow_asym);
  amp[3] = drho - dpi / a2;
  amp[4] = r2a2 * (slow_sym + slow_asym);
  amp[5] = 0.5 * (vperp + sgn * bperp);
  amp[6] = r2a2 * (fast_sym + fast_asym);
}

/**
 * Right eigenvector of one of the 7 waves of MHD with B_n fixed, in the state (9 components, the
 * B_n and psi components zero).
 *
 * @param eig Eigensystem.
 * @param k Wave (0 to 6, in the order of gkyl_mhd_frame_mhd_speeds).
 * @param r On output, the eigenvector.
 */
GKYL_CU_DH static inline void
gkyl_mhd_frame_mhd_eigvec(const struct gkyl_mhd_frame_eig *eig, int k, double *r)
{
  double rho = eig->rho, srho = eig->sqrt_rho, a = eig->a, a2 = eig->a2;
  double af = eig->alpha_f, as = eig->alpha_s, cf = eig->cf, cs = eig->cs, sgn = eig->sgn_bn;
  double be1 = eig->beta1, be2 = eig->beta2;

  // Primitive eigenvector (rho, u, v, w, Pi, B_1, B_2).
  double pv[7] = {0.0};
  double sg = k < 3 ? -1.0 : 1.0;
  switch (k) {
    case 0:
    case 6:
      pv[0] = rho * af;
      pv[1] = sg * af * cf;
      pv[2] = -sg * as * cs * be1 * sgn;
      pv[3] = -sg * as * cs * be2 * sgn;
      pv[4] = rho * af * a2;
      pv[5] = as * srho * a * be1;
      pv[6] = as * srho * a * be2;
      break;
    case 1:
    case 5:
      pv[2] = -be2;
      pv[3] = be1;
      pv[5] = sg * sgn * srho * be2;
      pv[6] = -sg * sgn * srho * be1;
      break;
    case 2:
    case 4:
      pv[0] = rho * as;
      pv[1] = sg * as * cs;
      pv[2] = sg * af * cf * be1 * sgn;
      pv[3] = sg * af * cf * be2 * sgn;
      pv[4] = rho * as * a2;
      pv[5] = -af * srho * a * be1;
      pv[6] = -af * srho * a * be2;
      break;
    default:
      pv[0] = 1.0;
      break;
  }

  // Conserved eigenvector.
  double g1 = eig->gas_gamma - 1.0;
  const double *u = eig->u;
  double q2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
  r[0] = pv[0];
  r[1] = rho * pv[1] + u[0] * pv[0];
  r[2] = rho * pv[2] + u[1] * pv[0];
  r[3] = rho * pv[3] + u[2] * pv[0];
  r[4] = pv[4] / g1 + rho * (u[0] * pv[1] + u[1] * pv[2] + u[2] * pv[3]) +
         (0.5 * q2 + eig->x * (g1 - 1.0) / g1) * pv[0] + eig->bt[0] * pv[5] + eig->bt[1] * pv[6];
  r[5] = 0.0;
  r[6] = pv[5];
  r[7] = pv[6];
  r[8] = 0.0;
}

/**
 * Speeds of the 9 characteristic waves at a state: the 7 of MHD with B_n fixed
 * (gkyl_mhd_frame_mhd_speeds) between the two waves of the normal field: -ch and ch with GLM, 0 and
 * u_n with the eight-wave scheme (psi does not move), 0 and 0 without correction.
 *
 * @param divb Divergence scheme.
 * @param ch Speed of the divergence correction (GLM).
 * @param eig Eigensystem at the state.
 * @param s On output, the 9 speeds.
 */
GKYL_CU_DH static inline void
gkyl_mhd_frame_char_speeds(
  enum gkyl_wv_mhd_div_constraint divb, double ch, const struct gkyl_mhd_frame_eig *eig, double *s
)
{
  gkyl_mhd_frame_mhd_speeds(eig, &s[1]);
  s[0] = divb == GKYL_MHD_DIVB_GLM ? -ch : 0.0;
  s[8] = divb == GKYL_MHD_DIVB_GLM ? ch : (divb == GKYL_MHD_DIVB_EIGHT_WAVES ? eig->u[0] : 0.0);
}

/**
 * Amplitudes of the 9 characteristic waves of a jump at a state (in the order of
 * gkyl_mhd_frame_char_speeds). The waves of the normal field carry the jumps of B_n and psi, with
 * the energy of the change of B_n at fixed pressure, B_n dB_n; with GLM they are the waves
 * (dB_n, dpsi) = (1, -1) and (1, 1) of the linear (B_n, psi) problem, otherwise dB_n and dpsi.
 * gkyl_mhd_frame_char_recomp is the inverse.
 *
 * @param divb Divergence scheme.
 * @param eig Eigensystem at the state.
 * @param dq Jump of the state (9 components).
 * @param amp On output, the 9 amplitudes.
 */
GKYL_CU_DH static inline void
gkyl_mhd_frame_char_amp(
  enum gkyl_wv_mhd_div_constraint divb, const struct gkyl_mhd_frame_eig *eig, const double *dq,
  double *amp
)
{
  double dqm[9];
  for (int i = 0; i < 9; ++i) {
    dqm[i] = dq[i];
  }
  dqm[4] -= eig->bn * dq[5] + eig->psi * dq[8];
  gkyl_mhd_frame_mhd_amp(eig, dqm, &amp[1]);
  if (divb == GKYL_MHD_DIVB_GLM) {
    amp[0] = 0.5 * (dq[5] - dq[8]);
    amp[8] = 0.5 * (dq[5] + dq[8]);
  } else {
    amp[0] = dq[8];
    amp[8] = dq[5];
  }
}

/**
 * Jump of the state from the amplitudes of its 9 characteristic waves (inverse of
 * gkyl_mhd_frame_char_amp).
 *
 * @param divb Divergence scheme.
 * @param eig Eigensystem at the state.
 * @param amp Amplitudes (9).
 * @param dq On output, the jump of the state.
 */
GKYL_CU_DH static inline void
gkyl_mhd_frame_char_recomp(
  enum gkyl_wv_mhd_div_constraint divb, const struct gkyl_mhd_frame_eig *eig, const double *amp,
  double *dq
)
{
  for (int i = 0; i < 9; ++i) {
    dq[i] = 0.0;
  }
  for (int k = 0; k < 7; ++k) {
    double r[9];
    gkyl_mhd_frame_mhd_eigvec(eig, k, r);
    for (int i = 0; i < 9; ++i) {
      dq[i] += amp[1 + k] * r[i];
    }
  }
  double dbn, dpsi;
  if (divb == GKYL_MHD_DIVB_GLM) {
    dbn = amp[0] + amp[8];
    dpsi = amp[8] - amp[0];
  } else {
    dbn = amp[8];
    dpsi = amp[0];
  }
  dq[4] += eig->bn * dbn + eig->psi * dpsi;
  dq[5] = dbn;
  dq[8] = dpsi;
}

/**
 * Decoupled states of the MHD Riemann problem: the two states with B_n and psi set to their middle
 * values, at fixed pressure (the energy changes by the change of |B_n|^2/2 + psi^2/2). With GLM the
 * middle values are those of the linear (B_n, psi) problem,
 * B_n* = (B_n,l + B_n,r)/2 - (psi_r - psi_l)/2 and psi* = (psi_l + psi_r)/2 - (B_n,r - B_n,l)/2;
 * otherwise B_n* is the average of B_n and psi* is psi_r (psi has no flux: its jump stays with the
 * left wave of the divergence scheme).
 *
 * @param divb Divergence scheme.
 * @param ql Left state in the frame.
 * @param qr Right state in the frame.
 * @param qls On output, the decoupled left state.
 * @param qrs On output, the decoupled right state.
 */
GKYL_CU_DH static inline void
gkyl_mhd_frame_div_states(
  enum gkyl_wv_mhd_div_constraint divb, const double *ql, const double *qr, double *qls, double *qrs
)
{
  double bn = 0.5 * (ql[5] + qr[5]);
  double psi = qr[8];
  if (divb == GKYL_MHD_DIVB_GLM) {
    bn -= 0.5 * (qr[8] - ql[8]);
    psi = 0.5 * (ql[8] + qr[8]) - 0.5 * (qr[5] - ql[5]);
  }
  for (int i = 0; i < 9; ++i) {
    qls[i] = ql[i];
    qrs[i] = qr[i];
  }
  qls[4] += 0.5 * (bn * bn - ql[5] * ql[5]) + 0.5 * (psi * psi - ql[8] * ql[8]);
  qrs[4] += 0.5 * (bn * bn - qr[5] * qr[5]) + 0.5 * (psi * psi - qr[8] * qr[8]);
  qls[5] = qrs[5] = bn;
  qls[8] = qrs[8] = psi;
}

/**
 * Waves and speeds of the Roe flux between two decoupled states (same B_n): the jump projected on
 * the 7 eigenvectors of the linearization of Cargo & Gallice. Their speeds times the waves sum to
 * the jump in the flux.
 *
 * @param gas_gamma Adiabatic index.
 * @param qls Left decoupled state.
 * @param qrs Right decoupled state.
 * @param waves On output, 7 waves (9 components each).
 * @param s On output, their speeds.
 * @return Largest absolute speed.
 */
GKYL_CU_DH static inline double
gkyl_mhd_frame_roe_waves(
  double gas_gamma, const double *qls, const double *qrs, double *waves, double *s
)
{
  struct gkyl_mhd_frame_eig eig;
  gkyl_mhd_frame_eig_roe(gas_gamma, qls, qrs, &eig);
  double dq[9], amp[7];
  for (int i = 0; i < 9; ++i) {
    dq[i] = qrs[i] - qls[i];
  }
  gkyl_mhd_frame_mhd_amp(&eig, dq, amp);
  gkyl_mhd_frame_mhd_speeds(&eig, s);
  for (int k = 0; k < 7; ++k) {
    double r[9];
    gkyl_mhd_frame_mhd_eigvec(&eig, k, r);
    for (int i = 0; i < 9; ++i) {
      waves[9 * k + i] = amp[k] * r[i];
    }
  }
  return fabs(eig.u[0]) + eig.cf;
}

/**
 * Slowest and fastest speeds of the HLL and HLLD fluxes between two decoupled states: the more
 * extreme of the fast speeds of each side and of the Roe average (Einfeldt 1988).
 *
 * @param gas_gamma Adiabatic index.
 * @param qls Left decoupled state.
 * @param qrs Right decoupled state.
 * @param sl On output, the slowest speed.
 * @param sr On output, the fastest speed.
 */
GKYL_CU_DH static inline void
gkyl_mhd_frame_hll_speeds(
  double gas_gamma, const double *qls, const double *qrs, double *sl, double *sr
)
{
  struct gkyl_mhd_frame_eig eig;
  gkyl_mhd_frame_eig_roe(gas_gamma, qls, qrs, &eig);
  double ul = qls[1] / qls[0], ur = qrs[1] / qrs[0];
  *sl = fmin(ul - gkyl_mhd_frame_fast_speed(gas_gamma, qls), eig.u[0] - eig.cf);
  *sr = fmax(ur + gkyl_mhd_frame_fast_speed(gas_gamma, qrs), eig.u[0] + eig.cf);
}

/**
 * Waves and speeds of the HLL flux between two decoupled states: from the left state to the HLL
 * middle state and from it to the right state, with the speeds of gkyl_mhd_frame_hll_speeds.
 *
 * @param gas_gamma Adiabatic index.
 * @param ch Speed of the divergence correction (flux of B_n and psi; equal on both sides).
 * @param qls Left decoupled state.
 * @param qrs Right decoupled state.
 * @param waves On output, 2 waves (9 components each).
 * @param s On output, their speeds.
 * @return Largest absolute speed.
 */
GKYL_CU_DH static inline double
gkyl_mhd_frame_hll_waves(
  double gas_gamma, double ch, const double *qls, const double *qrs, double *waves, double *s
)
{
  double sl, sr;
  gkyl_mhd_frame_hll_speeds(gas_gamma, qls, qrs, &sl, &sr);
  double fl[9], fr[9];
  gkyl_mhd_frame_flux(gas_gamma, ch, qls, fl);
  gkyl_mhd_frame_flux(gas_gamma, ch, qrs, fr);
  double rds = 1.0 / (sr - sl);
  for (int i = 0; i < 9; ++i) {
    double qm = (sr * qrs[i] - sl * qls[i] - (fr[i] - fl[i])) * rds;
    waves[i] = qm - qls[i];
    waves[9 + i] = qrs[i] - qm;
  }
  s[0] = sl;
  s[1] = sr;
  return fmax(fabs(sl), fabs(sr));
}

/**
 * Waves and speeds of the Lax flux between two decoupled states: two waves that move with -+ the
 * largest speed |u_n| + c_f of the two states.
 *
 * @param gas_gamma Adiabatic index.
 * @param ch Speed of the divergence correction (flux of B_n and psi; equal on both sides).
 * @param qls Left decoupled state.
 * @param qrs Right decoupled state.
 * @param waves On output, 2 waves (9 components each).
 * @param s On output, their speeds.
 * @return Largest absolute speed.
 */
GKYL_CU_DH static inline double
gkyl_mhd_frame_lax_waves(
  double gas_gamma, double ch, const double *qls, const double *qrs, double *waves, double *s
)
{
  double amax = fmax(
    gkyl_mhd_frame_max_abs_speed(gas_gamma, qls), gkyl_mhd_frame_max_abs_speed(gas_gamma, qrs)
  );
  double fl[9], fr[9];
  gkyl_mhd_frame_flux(gas_gamma, ch, qls, fl);
  gkyl_mhd_frame_flux(gas_gamma, ch, qrs, fr);
  for (int i = 0; i < 9; ++i) {
    waves[i] = 0.5 * ((qrs[i] - qls[i]) - (fr[i] - fl[i]) / amax);
    waves[9 + i] = 0.5 * ((qrs[i] - qls[i]) + (fr[i] - fl[i]) / amax);
  }
  s[0] = -amax;
  s[1] = amax;
  return amax;
}

/**
 * Waves and speeds of the local Lax flux of the full system between two states, the low-order flux
 * of gkyl_wave_prop (two waves; the positivity fallback and force_low_order_flux): the jump of the
 * state is split as W_-+ = (dq -+ dF/alpha)/2, with dF the jump of the flux and alpha the largest
 * of |u_n| + c_f of the two states and of ch. The waves obey the jump conditions with their
 * speeds, -+alpha: their fluctuations (gkyl_mhd_frame_qfluct_waves) sum to dF. B_n and psi take the
 * same dissipation as the other components; with ch = 0 (no correction, or the eight-wave scheme)
 * the flux is that of MHD without the Powell source.
 *
 * @param gas_gamma Adiabatic index.
 * @param ch Speed of the divergence correction in the flux (GLM; 0 otherwise).
 * @param ql Left state in the frame.
 * @param qr Right state in the frame.
 * @param waves On output, 2 waves (9 components each).
 * @param s On output, their speeds.
 * @return Largest absolute speed of the MHD waves (without ch).
 */
GKYL_CU_DH static inline double
gkyl_mhd_frame_lax_full(
  double gas_gamma, double ch, const double *ql, const double *qr, double *waves, double *s
)
{
  double smax =
    fmax(gkyl_mhd_frame_max_abs_speed(gas_gamma, ql), gkyl_mhd_frame_max_abs_speed(gas_gamma, qr));
  double amax = fmax(smax, ch);
  double fl[9], fr[9];
  gkyl_mhd_frame_flux(gas_gamma, ch, ql, fl);
  gkyl_mhd_frame_flux(gas_gamma, ch, qr, fr);
  double ramax = amax > 0.0 ? 1.0 / amax : 0.0;
  for (int i = 0; i < 9; ++i) {
    double dq = qr[i] - ql[i], df = fr[i] - fl[i];
    waves[i] = 0.5 * (dq - df * ramax);
    waves[9 + i] = 0.5 * (dq + df * ramax);
  }
  s[0] = -amax;
  s[1] = amax;
  return smax;
}

/**
 * Waves and speeds of the HLLD flux between two decoupled states (Miyoshi & Kusano 2005): four
 * intermediate states separated by the outer (fast) waves, the rotational waves and the contact.
 * The outer speeds are those of Miyoshi & Kusano (67), min(u_l, u_r) - max(c_f,l, c_f,r) and
 * max(u_l, u_r) + max(c_f,l, c_f,r): the rotational speeds s_M -+ |B_n|/sqrt(rho*) lie inside them
 * where the contact lies between u_l and u_r, which the speeds of gkyl_mhd_frame_hll_speeds do not
 * ensure (along the field, where the fast and Alfven speeds agree, any compression puts a
 * rotational wave outside the fast one; rho (s - u)(s - s_M) - B_n^2 is then negative). Where a
 * rotational wave degenerates (B_n = 0 or rho (s - u)(s - s_M) = B_n^2) its states are those of the
 * adjacent outer state, as Miyoshi & Kusano prescribe. The solution is rejected (false: the caller
 * takes HLL, as for the HLLD solver of SR MHD) unless the fan is ordered and its states admissible,
 * the two conditions under which a Godunov-type scheme preserves positivity: s_l < s_M < s_r (which
 * makes the densities of the intermediate states positive), the rotational speeds inside the outer
 * ones (to 1e-12 of s_r - s_l, then clamped to them) and positive density and pressure in the four
 * intermediate states (the pressure turns negative in strong rarefactions of a magnetized gas).
 *
 * @param gas_gamma Adiabatic index.
 * @param qls Left decoupled state.
 * @param qrs Right decoupled state.
 * @param waves On output, 5 waves (9 components each); not set where the solution is rejected.
 * @param s On output, their speeds; not set where the solution is rejected.
 * @return True where the solution is accepted.
 */
GKYL_CU_DH static inline bool
gkyl_mhd_frame_hlld_waves(
  double gas_gamma, const double *qls, const double *qrs, double *waves, double *s
)
{
  const double *qside[2] = {qls, qrs};
  double bn = qls[5];
  double bn2 = bn * bn;

  double rho[2], un[2], pt[2];
  for (int k = 0; k < 2; ++k) {
    const double *q = qside[k];
    rho[k] = q[0];
    un[k] = q[1] / q[0];
    pt[k] = gkyl_mhd_frame_pressure(gas_gamma, q) + 0.5 * (q[5] * q[5] + q[6] * q[6] + q[7] * q[7]);
  }

  // Outer speeds, Miyoshi & Kusano (67).
  double cf =
    fmax(gkyl_mhd_frame_fast_speed(gas_gamma, qls), gkyl_mhd_frame_fast_speed(gas_gamma, qrs));
  double sl = fmin(un[0], un[1]) - cf, sr = fmax(un[0], un[1]) + cf;
  double sout[2] = {sl, sr};

  // Contact speed and total pressure of the middle states, Miyoshi & Kusano (38) and (41).
  double dl = rho[0] * (sl - un[0]), dr = rho[1] * (sr - un[1]);
  double sm = (dr * un[1] - dl * un[0] - pt[1] + pt[0]) / (dr - dl);
  double pts = (dr * pt[0] - dl * pt[1] + dl * dr * (un[1] - un[0])) / (dr - dl);
  if (!(sl < sm && sm < sr)) {
    return false;
  }

  // Outer middle states (rho*, u*, B*), Miyoshi & Kusano (43)-(48).
  double qs[2][9];
  double sqrt_rhos[2];
  for (int k = 0; k < 2; ++k) {
    const double *q = qside[k];
    double sk = sout[k];
    double rhos = rho[k] * (sk - un[k]) / (sk - sm);
    double vt[2] = {q[2] / q[0], q[3] / q[0]};
    double den = rho[k] * (sk - un[k]) * (sk - sm) - bn2;
    double vts[2], bts[2];
    if (fabs(den) > 1.0e-12 * (rho[k] * fabs((sk - un[k]) * (sk - sm)) + bn2)) {
      double fv = bn * (sm - un[k]) / den;
      double fb = (rho[k] * (sk - un[k]) * (sk - un[k]) - bn2) / den;
      for (int d = 0; d < 2; ++d) {
        vts[d] = vt[d] - q[6 + d] * fv;
        bts[d] = q[6 + d] * fb;
      }
    } else {
      for (int d = 0; d < 2; ++d) {
        vts[d] = vt[d];
        bts[d] = q[6 + d];
      }
    }
    double vb = un[k] * bn + vt[0] * q[6] + vt[1] * q[7];
    double vbs = sm * bn + vts[0] * bts[0] + vts[1] * bts[1];
    qs[k][0] = rhos;
    qs[k][1] = rhos * sm;
    qs[k][2] = rhos * vts[0];
    qs[k][3] = rhos * vts[1];
    double epsi = 0.5 * q[8] * q[8]; // Not moved by the MHD waves.
    qs[k][4] =
      ((sk - un[k]) * (q[4] - epsi) - pt[k] * un[k] + pts * sm + bn * (vb - vbs)) / (sk - sm) +
      epsi;
    qs[k][5] = bn;
    qs[k][6] = bts[0];
    qs[k][7] = bts[1];
    qs[k][8] = q[8];
    sqrt_rhos[k] = sqrt(rhos);
  }

  // Inner middle states, Miyoshi & Kusano (49)-(63); they equal the outer ones where B_n = 0.
  double qss[2][9];
  for (int k = 0; k < 2; ++k) {
    for (int i = 0; i < 9; ++i) {
      qss[k][i] = qs[k][i];
    }
  }
  double ssl = sm - fabs(bn) / sqrt_rhos[0], ssr = sm + fabs(bn) / sqrt_rhos[1];
  double otol = 1.0e-12 * (sr - sl);
  if (!(sl - otol <= ssl && ssr <= sr + otol)) {
    return false;
  }
  ssl = fmax(ssl, sl);
  ssr = fmin(ssr, sr);
  if (0.5 * bn2 > 1.0e-12 * pts) {
    double sgn = bn > 0.0 ? 1.0 : -1.0;
    double srl = sqrt_rhos[0], srr = sqrt_rhos[1], rsum = 1.0 / (srl + srr);
    double vss[2], bss[2];
    for (int d = 0; d < 2; ++d) {
      double vl = qs[0][2 + d] / qs[0][0], vr = qs[1][2 + d] / qs[1][0];
      vss[d] = (srl * vl + srr * vr + (qs[1][6 + d] - qs[0][6 + d]) * sgn) * rsum;
      bss[d] = (srl * qs[1][6 + d] + srr * qs[0][6 + d] + srl * srr * (vr - vl) * sgn) * rsum;
    }
    double vbss = sm * bn + vss[0] * bss[0] + vss[1] * bss[1];
    for (int k = 0; k < 2; ++k) {
      double vbs = (qs[k][1] * bn + qs[k][2] * qs[k][6] + qs[k][3] * qs[k][7]) / qs[k][0];
      double side = k == 0 ? -1.0 : 1.0;
      qss[k][2] = qs[k][0] * vss[0];
      qss[k][3] = qs[k][0] * vss[1];
      qss[k][6] = bss[0];
      qss[k][7] = bss[1];
      qss[k][4] = qs[k][4] + side * sqrt_rhos[k] * (vbs - vbss) * sgn;
    }
  }

  const double *states[6] = {qls, qs[0], qss[0], qss[1], qs[1], qrs};
  for (int k = 1; k < 5; ++k) {
    if (!(states[k][0] > 0.0 && gkyl_mhd_frame_pressure(gas_gamma, states[k]) > 0.0)) {
      return false;
    }
  }
  for (int w = 0; w < 5; ++w) {
    for (int i = 0; i < 9; ++i) {
      waves[9 * w + i] = states[w + 1][i] - states[w][i];
    }
  }
  s[0] = sl;
  s[1] = ssl;
  s[2] = sm;
  s[3] = ssr;
  s[4] = sr;
  return true;
}

/**
 * Number of MHD waves of a Riemann solver (without the two waves of the divergence scheme).
 *
 * @param rp_type Riemann solver.
 * @return Number of waves.
 */
GKYL_CU_DH static inline int
gkyl_mhd_frame_num_base_waves(enum gkyl_wv_mhd_rp rp_type)
{
  switch (rp_type) {
    case WV_MHD_RP_ROE:
      return 7;
    case WV_MHD_RP_HLLD:
      return 5;
    default:
      return 2;
  }
}

/**
 * Number of waves of a Riemann solver: its MHD waves between the two waves of the divergence
 * scheme.
 *
 * @param rp_type Riemann solver.
 * @return Number of waves.
 */
GKYL_CU_DH static inline int
gkyl_mhd_frame_num_waves(enum gkyl_wv_mhd_rp rp_type)
{
  return gkyl_mhd_frame_num_base_waves(rp_type) + 2;
}

/**
 * Waves and speeds of the divergence scheme around the MHD waves of a Riemann solver, which are in
 * between (see gkyl_mhd_frame_waves_t): the first wave, between the left state and its decoupled
 * state, and the last, between the right decoupled state and the right state, in the form in which
 * every wave obeys the jump conditions with its speed.
 * - GLM: the jumps of the flux over the speeds, (F(q_l*) - F(q_l))/(-ch) and
 *   (F(q_r) - F(q_r*))/ch, which are the jumps of the state for B_n and psi (the momentum and the
 *   energy of the jump of the state do not obey the jump conditions: B_n changes at fixed
 *   pressure and velocity).
 * - Eight waves: one wave of speed u_n (Roe average) holds the jump of B_n; the left wave keeps
 *   the jump of psi (which has no flux) and does not move.
 * - No correction: the jumps of the state, which do not move; the two outer MHD waves take the
 *   jumps of their flux, R = (F(q_l*) - F(q_l)) + (F(q_r) - F(q_r*)), as -+R/(s_last - s_first)
 *   (zero where B_n is continuous).
 *
 * @param divb Divergence scheme.
 * @param gas_gamma Adiabatic index.
 * @param ch Speed of the divergence correction (GLM).
 * @param nb Number of MHD waves of the solver.
 * @param ql Left state in the frame.
 * @param qr Right state in the frame.
 * @param qls Left decoupled state.
 * @param qrs Right decoupled state.
 * @param smax Largest absolute speed of the MHD waves.
 * @param waves The nb MHD waves in places 1 to nb; on output, also the first and the last of the
 *   nb + 2 waves (9 components each).
 * @param s The speeds of the MHD waves in places 1 to nb; on output, also those of the first and
 *   the last wave.
 * @return Largest absolute speed.
 */
GKYL_CU_DH static inline double
gkyl_mhd_frame_div_waves(
  enum gkyl_wv_mhd_div_constraint divb, double gas_gamma, double ch, int nb, const double *ql,
  const double *qr, const double *qls, const double *qrs, double smax, double *waves, double *s
)
{
  double *wl = &waves[0], *wr = &waves[9 * (nb + 1)];
  if (divb == GKYL_MHD_DIVB_EIGHT_WAVES) {
    // One wave of speed u_n (Roe average) holds the jump of B_n; the left wave keeps the jump of
    // psi (which has no flux).
    double srl = sqrt(ql[0]), srr = sqrt(qr[0]);
    double un = (srl * ql[1] / ql[0] + srr * qr[1] / qr[0]) / (srl + srr);
    double dpe = 0.5 * (qls[8] * qls[8] - ql[8] * ql[8]); // Energy of the jump of psi.
    for (int i = 0; i < 9; ++i) {
      wl[i] = qls[i] - ql[i];
      wr[i] = qr[i] - qrs[i];
    }
    for (int i = 0; i < 8; ++i) {
      wr[i] += wl[i];
      wl[i] = 0.0;
    }
    wl[4] = dpe;
    wr[4] -= dpe;
    s[0] = 0.0;
    s[nb + 1] = un;
    return smax;
  }

  double chf = divb == GKYL_MHD_DIVB_GLM ? ch : 0.0;
  double fl[9], fls[9], frs[9], fr[9];
  gkyl_mhd_frame_flux(gas_gamma, chf, ql, fl);
  gkyl_mhd_frame_flux(gas_gamma, chf, qls, fls);
  gkyl_mhd_frame_flux(gas_gamma, chf, qrs, frs);
  gkyl_mhd_frame_flux(gas_gamma, chf, qr, fr);
  if (chf > 0.0) {
    double rch = 1.0 / chf;
    for (int i = 0; i < 9; ++i) {
      wl[i] = -rch * (fls[i] - fl[i]);
      wr[i] = rch * (fr[i] - frs[i]);
    }
  } else {
    double ds = s[nb] - s[1];
    double rds = ds > 0.0 ? 1.0 / ds : 0.0;
    double *wfirst = &waves[9], *wlast = &waves[9 * nb];
    for (int i = 0; i < 9; ++i) {
      wl[i] = qls[i] - ql[i];
      wr[i] = qr[i] - qrs[i];
      double res = rds * ((fls[i] - fl[i]) + (fr[i] - frs[i]));
      wfirst[i] -= res;
      wlast[i] += res;
    }
  }
  s[0] = -chf;
  s[nb + 1] = chf;
  return fmax(smax, chf);
}

// Waves and speeds of a Riemann solver between two states in the frame, the type of the functions
// gkyl_mhd_frame_waves_<solver>: the divergence scheme, the adiabatic index, the speed ch of the
// divergence correction (GLM), the two states, and on output the waves (gkyl_mhd_frame_num_waves
// of them, 9 components each) and their speeds. Returns the largest absolute speed. Every wave
// obeys the jump conditions with its speed: the fluctuations are those of
// gkyl_mhd_frame_qfluct_waves, and a solver on a mapped grid scales the speeds by the area of the
// face. The first wave and the last are the waves of the divergence scheme
// (gkyl_mhd_frame_div_waves), between each state and its decoupled state: with speeds -+ch (GLM),
// 0 and the Roe average of u_n (eight waves), or 0. The waves of the solver between the decoupled
// states are in between: the 7 waves of Roe, the 5 of HLLD or the 2 of HLL or Lax; they sum to the
// jump of the decoupled states.
typedef double (*gkyl_mhd_frame_waves_t)(
  enum gkyl_wv_mhd_div_constraint divb, double gas_gamma, double ch, const double *ql,
  const double *qr, double *waves, double *s
);

GKYL_CU_DH static inline double
gkyl_mhd_frame_waves_roe(
  enum gkyl_wv_mhd_div_constraint divb, double gas_gamma, double ch, const double *ql,
  const double *qr, double *waves, double *s
)
{
  double qls[9], qrs[9];
  gkyl_mhd_frame_div_states(divb, ql, qr, qls, qrs);
  double smax = gkyl_mhd_frame_roe_waves(gas_gamma, qls, qrs, &waves[9], &s[1]);
  return gkyl_mhd_frame_div_waves(divb, gas_gamma, ch, 7, ql, qr, qls, qrs, smax, waves, s);
}

GKYL_CU_DH static inline double
gkyl_mhd_frame_waves_hlld(
  enum gkyl_wv_mhd_div_constraint divb, double gas_gamma, double ch, const double *ql,
  const double *qr, double *waves, double *s
)
{
  const int nb = 5;
  double qls[9], qrs[9];
  gkyl_mhd_frame_div_states(divb, ql, qr, qls, qrs);
  if (!gkyl_mhd_frame_hlld_waves(gas_gamma, qls, qrs, &waves[9], &s[1])) {
    // HLL where the HLLD solution is rejected: its two waves in the first and the last places,
    // the others empty (at the mean of the outer speeds).
    double chf = divb == GKYL_MHD_DIVB_GLM ? ch : 0.0;
    double wh[18], sh[2];
    gkyl_mhd_frame_hll_waves(gas_gamma, chf, qls, qrs, wh, sh);
    for (int i = 0; i < 9 * nb; ++i) {
      waves[9 + i] = 0.0;
    }
    for (int i = 0; i < 9; ++i) {
      waves[9 + i] = wh[i];
      waves[9 * nb + i] = wh[9 + i];
    }
    s[1] = sh[0];
    s[nb] = sh[1];
    for (int k = 2; k < nb; ++k) {
      s[k] = 0.5 * (sh[0] + sh[1]);
    }
  }
  double smax = fmax(fabs(s[1]), fabs(s[nb]));
  return gkyl_mhd_frame_div_waves(divb, gas_gamma, ch, nb, ql, qr, qls, qrs, smax, waves, s);
}

GKYL_CU_DH static inline double
gkyl_mhd_frame_waves_hll(
  enum gkyl_wv_mhd_div_constraint divb, double gas_gamma, double ch, const double *ql,
  const double *qr, double *waves, double *s
)
{
  double qls[9], qrs[9];
  gkyl_mhd_frame_div_states(divb, ql, qr, qls, qrs);
  double chf = divb == GKYL_MHD_DIVB_GLM ? ch : 0.0;
  double smax = gkyl_mhd_frame_hll_waves(gas_gamma, chf, qls, qrs, &waves[9], &s[1]);
  return gkyl_mhd_frame_div_waves(divb, gas_gamma, ch, 2, ql, qr, qls, qrs, smax, waves, s);
}

GKYL_CU_DH static inline double
gkyl_mhd_frame_waves_lax(
  enum gkyl_wv_mhd_div_constraint divb, double gas_gamma, double ch, const double *ql,
  const double *qr, double *waves, double *s
)
{
  double qls[9], qrs[9];
  gkyl_mhd_frame_div_states(divb, ql, qr, qls, qrs);
  double chf = divb == GKYL_MHD_DIVB_GLM ? ch : 0.0;
  double smax = gkyl_mhd_frame_lax_waves(gas_gamma, chf, qls, qrs, &waves[9], &s[1]);
  return gkyl_mhd_frame_div_waves(divb, gas_gamma, ch, 2, ql, qr, qls, qrs, smax, waves, s);
}

/**
 * Waves function of a Riemann solver (gkyl_mhd_frame_waves_<solver>).
 *
 * @param rp_type Riemann solver.
 * @return Its waves function.
 */
GKYL_CU_DH static inline gkyl_mhd_frame_waves_t
gkyl_mhd_frame_waves_func(enum gkyl_wv_mhd_rp rp_type)
{
  switch (rp_type) {
    case WV_MHD_RP_ROE:
      return gkyl_mhd_frame_waves_roe;
    case WV_MHD_RP_HLLD:
      return gkyl_mhd_frame_waves_hlld;
    case WV_MHD_RP_HLL:
      return gkyl_mhd_frame_waves_hll;
    default:
      return gkyl_mhd_frame_waves_lax;
  }
}

/**
 * Fluctuations of the waves of a Riemann solver (gkyl_mhd_frame_waves_t), or of gkyl_mhd_frame_lax_full: the speeds
 * times the waves, amdq = sum min(s, 0) W and apdq = sum max(s, 0) W. With GLM and without
 * correction they sum to F(q_r) - F(q_l); with the eight-wave scheme the last wave gives the
 * Powell source of the face, and they sum to the jump in the flux of the decoupled states plus
 * that wave.
 *
 * @param num_waves Number of waves.
 * @param waves Waves (9 components each).
 * @param s Their speeds.
 * @param amdq On output, the left-going fluctuation.
 * @param apdq On output, the right-going fluctuation.
 */
GKYL_CU_DH static inline void
gkyl_mhd_frame_qfluct_waves(
  int num_waves, const double *waves, const double *s, double *amdq, double *apdq
)
{
  for (int i = 0; i < 9; ++i) {
    amdq[i] = apdq[i] = 0.0;
  }
  for (int w = 0; w < num_waves; ++w) {
    double sm = fmin(0.0, s[w]), sp = fmax(0.0, s[w]);
    for (int i = 0; i < 9; ++i) {
      amdq[i] += sm * waves[9 * w + i];
      apdq[i] += sp * waves[9 * w + i];
    }
  }
}

/**
 * Numerical flux through a face of two states in its frame, lenr F(q_l) + amdq, with the wave
 * speeds and the flux differences scaled by lenr (the ratio of the face length to the cell
 * spacing, or the area of the face of a mapped grid). Not for the eight-wave scheme, whose
 * fluctuations are not the jump in a flux.
 *
 * @param waves_func Waves function of the Riemann solver.
 * @param num_waves Number of waves of the Riemann solver.
 * @param divb Divergence scheme (GLM or none).
 * @param gas_gamma Adiabatic index.
 * @param ch Speed of the divergence correction (GLM).
 * @param lenr Scale of the flux and of the wave speeds.
 * @param ql Left state in the frame.
 * @param qr Right state in the frame.
 * @param flux On output, the flux in the frame.
 * @return Largest absolute speed times lenr.
 */
GKYL_CU_DH static inline double
gkyl_mhd_frame_numerical_flux(
  gkyl_mhd_frame_waves_t waves_func, int num_waves, enum gkyl_wv_mhd_div_constraint divb,
  double gas_gamma, double ch, double lenr, const double *ql, const double *qr, double *flux
)
{
  double waves[9 * 9], s[9], amdq[9], apdq[9];
  double smax = waves_func(divb, gas_gamma, ch, ql, qr, waves, s);
  gkyl_mhd_frame_qfluct_waves(num_waves, waves, s, amdq, apdq);
  double chf = divb == GKYL_MHD_DIVB_GLM ? ch : 0.0;
  gkyl_mhd_frame_flux(gas_gamma, chf, ql, flux);
  for (int i = 0; i < 9; ++i) {
    flux[i] = lenr * (flux[i] + amdq[i]);
  }
  return lenr * smax;
}

/**
 * Numerical flux through a face on an edge of a domain, from the state next to the edge: through a
 * copy edge the flux of the Riemann solver between the state and an exterior state, at a perfectly
 * conducting reflecting wall that between the state and its mirror image (the normal momentum and
 * the normal field reversed, as the reflecting wall of the finite-volume solver).
 *
 * @param waves_func Waves function of the Riemann solver.
 * @param num_waves Number of waves of the Riemann solver.
 * @param divb Divergence scheme (GLM or none).
 * @param gas_gamma Adiabatic index.
 * @param ch Speed of the GLM correction.
 * @param lenr Scale of the flux and of the speeds.
 * @param edge_sign -1: the state is right of the face (the exterior left of it); +1: the state is
 *   left of the face.
 * @param is_wall 1: reflecting wall (q_ext is not used); 0: copy edge.
 * @param q State in the frame.
 * @param q_ext Exterior state of a copy edge in the frame.
 * @param flux On output, the flux in the frame.
 * @return Largest absolute speed times lenr.
 */
GKYL_CU_DH static inline double
gkyl_mhd_frame_edge_numerical_flux(
  gkyl_mhd_frame_waves_t waves_func, int num_waves, enum gkyl_wv_mhd_div_constraint divb,
  double gas_gamma, double ch, double lenr, int edge_sign, int is_wall, const double *q,
  const double *q_ext, double *flux
)
{
  const double q_mirror[9] = {q[0], -q[1], q[2], q[3], q[4], -q[5], q[6], q[7], q[8]};
  const double *q_out = is_wall ? q_mirror : q_ext;
  const double *ql = edge_sign < 0 ? q_out : q;
  const double *qr = edge_sign < 0 ? q : q_out;
  return gkyl_mhd_frame_numerical_flux(
    waves_func, num_waves, divb, gas_gamma, ch, lenr, ql, qr, flux
  );
}
