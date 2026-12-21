#pragma once

#include <math.h>

#include <gkyl_util.h>
#include <gkyl_wv_euler.h>

// Euler's equations at one face, in the frame of the face (unit normal, first tangent, second
// tangent). The state is [rho, rho u, E] with the momentum in the frame,
// [rho, rho u_n, rho u_1, rho u_2, E], and the flux through the face is the flux along the
// normal. The Riemann solvers (rp_type) split the jump of two states into waves that move with
// their speeds; the fluctuations are the waves times the negative (amdq) or positive (apdq)
// parts of their speeds, and the numerical flux is F(q_l) + amdq.

/**
 * Pressure of a state.
 *
 * @param gas_gamma Adiabatic index.
 * @param q State.
 * @return Pressure.
 */
GKYL_CU_DH static inline double
gkyl_euler_frame_pressure(double gas_gamma, const double *q)
{
  return (gas_gamma - 1) * (q[4] - 0.5 * (q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) / q[0]);
}

/**
 * Flux of a state along the normal of the frame.
 *
 * @param gas_gamma Adiabatic index.
 * @param q State in the frame.
 * @param flux On output, the flux.
 */
GKYL_CU_DH static inline void
gkyl_euler_frame_flux(double gas_gamma, const double *q, double *flux)
{
  double pr = gkyl_euler_frame_pressure(gas_gamma, q), u = q[1] / q[0];

  flux[0] = q[1]; // rho*u
  flux[1] = q[1] * u + pr; // rho*u*u + pr
  flux[2] = q[2] * u; // rho*v*u
  flux[3] = q[3] * u; // rho*w*u
  flux[4] = (q[4] + pr) * u; // (E+p)*u
}

/**
 * Largest absolute characteristic speed along the normal of the frame, |u_n| + c, with c the
 * sound speed sqrt(gas_gamma p / rho).
 *
 * @param gas_gamma Adiabatic index.
 * @param q State in the frame.
 * @return Largest absolute speed.
 */
GKYL_CU_DH static inline double
gkyl_euler_frame_max_abs_speed(double gas_gamma, const double *q)
{
  return fabs(q[1] / q[0]) + sqrt(gas_gamma * gkyl_euler_frame_pressure(gas_gamma, q) / q[0]);
}

/**
 * Components of a state in the frame of a face: the momentum is contracted with the vectors of
 * the frame.
 *
 * @param tau1 First tangent of the frame.
 * @param tau2 Second tangent of the frame.
 * @param norm Unit normal of the frame.
 * @param qglobal State.
 * @param qlocal On output, the state in the frame.
 */
GKYL_CU_DH static inline void
gkyl_euler_frame_rot_to_local(
  const double *tau1, const double *tau2, const double *norm, const double *GKYL_RESTRICT qglobal,
  double *GKYL_RESTRICT qlocal
)
{
  qlocal[0] = qglobal[0];
  qlocal[1] = qglobal[1] * norm[0] + qglobal[2] * norm[1] + qglobal[3] * norm[2];
  qlocal[2] = qglobal[1] * tau1[0] + qglobal[2] * tau1[1] + qglobal[3] * tau1[2];
  qlocal[3] = qglobal[1] * tau2[0] + qglobal[2] * tau2[1] + qglobal[3] * tau2[2];
  qlocal[4] = qglobal[4];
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
gkyl_euler_frame_rot_to_global(
  const double *tau1, const double *tau2, const double *norm, const double *GKYL_RESTRICT qlocal,
  double *GKYL_RESTRICT qglobal
)
{
  qglobal[0] = qlocal[0];
  qglobal[1] = qlocal[1] * norm[0] + qlocal[2] * tau1[0] + qlocal[3] * tau2[0];
  qglobal[2] = qlocal[1] * norm[1] + qlocal[2] * tau1[1] + qlocal[3] * tau2[1];
  qglobal[3] = qlocal[1] * norm[2] + qlocal[2] * tau1[2] + qlocal[3] * tau2[2];
  qglobal[4] = qlocal[4];
}

/**
 * Waves and speeds of the Lax flux: two waves that move with -+ the largest speed |u_n| + c of
 * the two states.
 *
 * @param gas_gamma Adiabatic index.
 * @param ql Left state in the frame.
 * @param qr Right state in the frame.
 * @param waves On output, the two waves (5 components each).
 * @param s On output, their speeds.
 * @return Largest absolute speed.
 */
GKYL_CU_DH static inline double
gkyl_euler_frame_lax_waves(
  double gas_gamma, const double *ql, const double *qr, double *waves, double *s
)
{
  double rhol = ql[0], rhor = qr[0];
  double ul = ql[1] / ql[0], ur = qr[1] / qr[0];
  double pl = gkyl_euler_frame_pressure(gas_gamma, ql);
  double pr = gkyl_euler_frame_pressure(gas_gamma, qr);
  double sl = fabs(ul) + sqrt(gas_gamma * pl / rhol), sr = fabs(ur) + sqrt(gas_gamma * pr / rhor);
  double amax = fmax(sl, sr);

  double fl[5], fr[5];
  gkyl_euler_frame_flux(gas_gamma, ql, fl);
  gkyl_euler_frame_flux(gas_gamma, qr, fr);

  double *w0 = &waves[0], *w1 = &waves[5];
  for (int i = 0; i < 5; ++i) {
    w0[i] = 0.5 * ((qr[i] - ql[i]) - (fr[i] - fl[i]) / amax);
    w1[i] = 0.5 * ((qr[i] - ql[i]) + (fr[i] - fl[i]) / amax);
  }

  s[0] = -amax;
  s[1] = amax;

  return s[1];
}

/**
 * Roe averages of two states (Roe 1981): {u_n, u_1, u_2, enthalpy}.
 *
 * @param gas_gamma Adiabatic index.
 * @param ql Left state in the frame.
 * @param qr Right state in the frame.
 * @param avg On output, the averages.
 */
GKYL_CU_DH static inline void
gkyl_euler_frame_roe_avg(double gas_gamma, const double *ql, const double *qr, double *avg)
{
  double rhol = ql[0], rhor = qr[0];
  double pl = gkyl_euler_frame_pressure(gas_gamma, ql);
  double pr = gkyl_euler_frame_pressure(gas_gamma, qr);

  double srrhol = sqrt(rhol), srrhor = sqrt(rhor);
  double ravgl1 = 1 / srrhol, ravgr1 = 1 / srrhor;
  double ravg2 = 1 / (srrhol + srrhor);
  double u = (ql[1] * ravgl1 + qr[1] * ravgr1) * ravg2;
  double v = (ql[2] * ravgl1 + qr[2] * ravgr1) * ravg2;
  double w = (ql[3] * ravgl1 + qr[3] * ravgr1) * ravg2;
  double enth = ((ql[4] + pl) * ravgl1 + (qr[4] + pr) * ravgr1) * ravg2;

  avg[0] = u;
  avg[1] = v;
  avg[2] = w;
  avg[3] = enth;
}

// Eigensystem of the flux Jacobian of the Euler equations at a state, or at the Roe averages of two
// states (http://ammar-hakim.org/sj/euler-eigensystem.html): the sound waves of speeds u_n -+ a,
// eigenvectors [1, u_n -+ a, u_1, u_2, h -+ u_n a], and three waves of speed u_n: the entropy wave,
// the density change at fixed pressure and velocity, [1, u_n, u_1, u_2, |u|^2/2], and the two shear
// waves, rho times the changes of the tangential velocities, [0, 0, 1, 0, u_1] and
// [0, 0, 0, 1, u_2].
struct gkyl_euler_frame_eig {
  double u, v, w; // Velocity in the frame (normal, first tangent, second tangent).
  double enth; // Specific enthalpy h.
  double q2; // Square of the velocity.
  double a, ra; // Sound speed and its reciprocal.
  double g1a2; // (gas_gamma - 1)/a^2.
  double euv; // h - |u|^2.
};

/**
 * Eigensystem of the flux Jacobian at a velocity and a specific enthalpy.
 *
 * @param gas_gamma Adiabatic index.
 * @param avg {u_n, u_1, u_2, enthalpy}.
 * @param eig On output, the eigensystem.
 */
GKYL_CU_DH static inline void
gkyl_euler_frame_eig_init(double gas_gamma, const double *avg, struct gkyl_euler_frame_eig *eig)
{
  const double g1 = gas_gamma - 1.0;
  const double u = avg[0], v = avg[1], w = avg[2], enth = avg[3];
  const double q2 = u * u + v * v + w * w;
  const double aa2 = g1 * (enth - 0.5 * q2);
  const double a = sqrt(aa2);
  eig->u = u;
  eig->v = v;
  eig->w = w;
  eig->enth = enth;
  eig->q2 = q2;
  eig->a = a;
  eig->ra = 1.0 / a;
  eig->g1a2 = g1 / aa2;
  eig->euv = enth - q2;
}

/**
 * Eigensystem of the flux Jacobian at a state. It does not change with a positive factor of the
 * state.
 *
 * @param gas_gamma Adiabatic index.
 * @param q State in the frame.
 * @param eig On output, the eigensystem.
 */
GKYL_CU_DH static inline void
gkyl_euler_frame_eig_state(double gas_gamma, const double *q, struct gkyl_euler_frame_eig *eig)
{
  const double g1 = gas_gamma - 1.0;
  const double rrho = 1.0 / q[0];
  const double u = q[1] * rrho;
  const double v = q[2] * rrho;
  const double w = q[3] * rrho;
  const double q2 = u * u + v * v + w * w;
  const double enth = (q[4] + g1 * (q[4] - 0.5 * q[0] * q2)) * rrho;
  const double avg[4] = {u, v, w, enth};
  gkyl_euler_frame_eig_init(gas_gamma, avg, eig);
}

/**
 * Eigensystem of the Roe linearization of two states (Roe 1981): for any jump,
 * sum_k lambda_k amp_k r_k is the jump in the flux.
 *
 * @param gas_gamma Adiabatic index.
 * @param ql Left state in the frame.
 * @param qr Right state in the frame.
 * @param eig On output, the eigensystem.
 */
GKYL_CU_DH static inline void
gkyl_euler_frame_eig_roe(
  double gas_gamma, const double *ql, const double *qr, struct gkyl_euler_frame_eig *eig
)
{
  double avg[4];
  gkyl_euler_frame_roe_avg(gas_gamma, ql, qr, avg);
  gkyl_euler_frame_eig_init(gas_gamma, avg, eig);
}

/**
 * Speeds of the 5 characteristic waves, in the order of their amplitudes
 * (gkyl_euler_frame_char_amp).
 *
 * @param eig Eigensystem.
 * @param s On output, the 5 speeds.
 */
GKYL_CU_DH static inline void
gkyl_euler_frame_char_speeds(const struct gkyl_euler_frame_eig *eig, double *s)
{
  s[0] = eig->u - eig->a;
  s[1] = eig->u + eig->a;
  s[2] = eig->u;
  s[3] = eig->u;
  s[4] = eig->u;
}

/**
 * Amplitudes of the 5 characteristic waves of a jump: [sound wave u_n - a, sound wave u_n + a,
 * entropy wave, shear wave of u_1, shear wave of u_2]. The two sound amplitudes have mirror-image
 * formulas: a jump and its mirror image along the normal give amplitudes that are mirror images to
 * the last bit. gkyl_euler_frame_char_recomp is the inverse.
 *
 * @param eig Eigensystem.
 * @param dq Jump of the state in the frame (5 components).
 * @param amp On output, the 5 amplitudes.
 */
GKYL_CU_DH static inline void
gkyl_euler_frame_char_amp(const struct gkyl_euler_frame_eig *eig, const double *dq, double *amp)
{
  const double u = eig->u, v = eig->v, w = eig->w, a = eig->a;
  const double a4 = eig->g1a2 * (eig->euv * dq[0] + u * dq[1] + v * dq[2] + w * dq[3] - dq[4]);
  amp[0] = 0.5 * ((a + u) * dq[0] - dq[1] - a * a4) * eig->ra;
  amp[1] = 0.5 * ((a - u) * dq[0] + dq[1] - a * a4) * eig->ra;
  amp[2] = a4;
  amp[3] = dq[2] - v * dq[0];
  amp[4] = dq[3] - w * dq[0];
}

/**
 * Jump of the state from the amplitudes of its 5 characteristic waves (inverse of
 * gkyl_euler_frame_char_amp).
 *
 * @param eig Eigensystem.
 * @param amp Amplitudes (5).
 * @param dq On output, the jump of the state in the frame.
 */
GKYL_CU_DH static inline void
gkyl_euler_frame_char_recomp(const struct gkyl_euler_frame_eig *eig, const double *amp, double *dq)
{
  const double u = eig->u, v = eig->v, w = eig->w, a = eig->a, enth = eig->enth;
  const double evec_m[5] = {1.0, u - a, v, w, enth - u * a};
  const double evec_p[5] = {1.0, u + a, v, w, enth + u * a};
  dq[0] = amp[0] * evec_m[0] + amp[2] + amp[1] * evec_p[0];
  dq[1] = amp[0] * evec_m[1] + amp[2] * u + amp[1] * evec_p[1];
  dq[2] = amp[0] * evec_m[2] + (amp[2] * v + amp[3]) + amp[1] * evec_p[2];
  dq[3] = amp[0] * evec_m[3] + (amp[2] * w + amp[4]) + amp[1] * evec_p[3];
  dq[4] =
    amp[0] * evec_m[4] + (0.5 * amp[2] * eig->q2 + amp[3] * v + amp[4] * w) + amp[1] * evec_p[4];
}

/**
 * Waves and speeds of the Roe flux: the jump projected onto the eigenvectors at the Roe
 * averages of the two states, three waves with speeds u_n - a, u_n (the entropy wave and the two
 * shear waves lumped into one) and u_n + a.
 *
 * @param gas_gamma Adiabatic index.
 * @param delta Jump qr - ql.
 * @param ql Left state in the frame.
 * @param qr Right state in the frame.
 * @param waves On output, the three waves (5 components each).
 * @param s On output, their speeds.
 * @return Largest absolute speed.
 */
GKYL_CU_DH static inline double
gkyl_euler_frame_roe_waves(
  double gas_gamma, const double *delta, const double *ql, const double *qr, double *waves,
  double *s
)
{
  struct gkyl_euler_frame_eig eig;
  double amp[5];
  gkyl_euler_frame_eig_roe(gas_gamma, ql, qr, &eig);
  gkyl_euler_frame_char_amp(&eig, delta, amp);
  const double u = eig.u, v = eig.v, w = eig.w, a = eig.a, enth = eig.enth;

  double *wv;
  // Wave 1: speed u - a.
  wv = &waves[0];
  wv[0] = amp[0];
  wv[1] = amp[0] * (u - a);
  wv[2] = amp[0] * v;
  wv[3] = amp[0] * w;
  wv[4] = amp[0] * (enth - u * a);
  s[0] = u - a;

  // Wave 2: speed u; the three waves of this speed are lumped into one.
  wv = &waves[5];
  wv[0] = amp[2];
  wv[1] = amp[2] * u;
  wv[2] = amp[2] * v + amp[3];
  wv[3] = amp[2] * w + amp[4];
  wv[4] = amp[2] * 0.5 * eig.q2 + amp[3] * v + amp[4] * w;
  s[1] = u;

  // Wave 3: speed u + a.
  wv = &waves[10];
  wv[0] = amp[1];
  wv[1] = amp[1] * (u + a);
  wv[2] = amp[1] * v;
  wv[3] = amp[1] * w;
  wv[4] = amp[1] * (enth + u * a);
  s[2] = u + a;

  return fabs(u) + a;
}

/**
 * Densities, normal velocities and pressures of two states, and the slowest and fastest wave
 * speeds of the HLL and HLLC fluxes: the Einfeldt estimates, the more extreme of the
 * characteristic speed of each side and that of the Roe average (Einfeldt 1988; Einfeldt, Munz,
 * Roe and Sjogreen 1991; Batten, Clarke, Lambert and Causon 1997 for HLLC). They are exact for an
 * isolated shock, and sl < sr always, so the HLL and HLLC middle states are defined for any pair
 * of admissible states.
 *
 * @param gas_gamma Adiabatic index.
 * @param ql Left state in the frame.
 * @param qr Right state in the frame.
 * @param state On output, [rho_l, u_l, p_l, rho_r, u_r, p_r, sl, sr].
 */
GKYL_CU_DH static inline void
gkyl_euler_frame_hll_speeds(double gas_gamma, const double *ql, const double *qr, double state[8])
{
  double g = gas_gamma;

  // r->rho, u->u_x, p->pressure, c->sound speed; l->left, r->right, m->middle
  double rl = ql[0];
  double ul = ql[1] / rl;
  double pl = gkyl_euler_frame_pressure(g, ql);

  double rr = qr[0];
  double ur = qr[1] / rr;
  double pr = gkyl_euler_frame_pressure(g, qr);

  double cl = sqrt(g * pl / rl);
  double cr = sqrt(g * pr / rr);
  double srl = sqrt(rl), srr = sqrt(rr), ravg = 1 / (srl + srr);
  double ua = (srl * ul + srr * ur) * ravg;
  double va = (ql[2] / srl + qr[2] / srr) * ravg, wa = (ql[3] / srl + qr[3] / srr) * ravg;
  double ha = ((ql[4] + pl) / srl + (qr[4] + pr) / srr) * ravg;
  double ca = sqrt((g - 1) * (ha - 0.5 * (ua * ua + va * va + wa * wa)));
  double sl = fmin(ul - cl, ua - ca);
  double sr = fmax(ur + cr, ua + ca);

  state[0] = rl;
  state[1] = ul;
  state[2] = pl;
  state[3] = rr;
  state[4] = ur;
  state[5] = pr;
  state[6] = sl;
  state[7] = sr;
}

/**
 * Speeds and middle state of the HLL flux, with the slowest and fastest speeds of
 * gkyl_euler_frame_hll_speeds.
 *
 * @param gas_gamma Adiabatic index.
 * @param ql Left state in the frame.
 * @param qr Right state in the frame.
 * @param speeds On output, the speeds sl and sr.
 * @param qm On output, the middle state.
 */
GKYL_CU_DH static inline void
gkyl_euler_frame_hll_states(
  double gas_gamma, const double *ql, const double *qr, double *speeds, double *qm
)
{
  double state[8];
  gkyl_euler_frame_hll_speeds(gas_gamma, ql, qr, state);
  double ul = state[1], pl = state[2];
  double ur = state[4], pr = state[5];
  double sl = state[6], sr = state[7];

  double fl[5];
  fl[0] = ql[0] * ul;
  fl[1] = ql[1] * ul + pl;
  fl[2] = ql[2] * ul;
  fl[3] = ql[3] * ul;
  fl[4] = ql[4] * ul + pl * ul;

  double fr[5];
  fr[0] = qr[0] * ur;
  fr[1] = qr[1] * ur + pr;
  fr[2] = qr[2] * ur;
  fr[3] = qr[3] * ur;
  fr[4] = qr[4] * ur + pr * ur;

  qm[0] = (sr * qr[0] - sl * ql[0] + fl[0] - fr[0]) / (sr - sl);
  qm[1] = (sr * qr[1] - sl * ql[1] + fl[1] - fr[1]) / (sr - sl);
  qm[2] = (sr * qr[2] - sl * ql[2] + fl[2] - fr[2]) / (sr - sl);
  qm[3] = (sr * qr[3] - sl * ql[3] + fl[3] - fr[3]) / (sr - sl);
  qm[4] = (sr * qr[4] - sl * ql[4] + fl[4] - fr[4]) / (sr - sl);

  speeds[0] = sl;
  speeds[1] = sr;
}

/**
 * Waves and speeds of the HLL flux: two waves, from the left state to the HLL middle state and
 * from it to the right state, with the speeds of gkyl_euler_frame_hll_speeds.
 *
 * @param gas_gamma Adiabatic index.
 * @param ql Left state in the frame.
 * @param qr Right state in the frame.
 * @param waves On output, the two waves (5 components each).
 * @param s On output, their speeds.
 * @return Largest absolute speed.
 */
GKYL_CU_DH static inline double
gkyl_euler_frame_hll_waves(
  double gas_gamma, const double *ql, const double *qr, double *waves, double *s
)
{
  double qm[5];
  gkyl_euler_frame_hll_states(gas_gamma, ql, qr, s, qm);

  double *wv = waves;
  for (int i = 0; i < 5; ++i) {
    wv[i] = qm[i] - ql[i];
  }
  wv += 5;
  for (int i = 0; i < 5; ++i) {
    wv[i] = qr[i] - qm[i];
  }

  return fmax(fabs(s[0]), fabs(s[1]));
}

/**
 * Speeds and middle states of the HLLC flux (Toro 10.37 and 10.39), with the slowest and
 * fastest speeds of gkyl_euler_frame_hll_speeds.
 *
 * @param gas_gamma Adiabatic index.
 * @param ql Left state in the frame.
 * @param qr Right state in the frame.
 * @param speeds On output, the speeds sl, sm (contact) and sr.
 * @param qml On output, the middle state left of the contact.
 * @param qmr On output, the middle state right of the contact.
 */
GKYL_CU_DH static inline void
gkyl_euler_frame_hllc_states(
  double gas_gamma, const double *ql, const double *qr, double *speeds, double *qml, double *qmr
)
{
  double state[8];
  gkyl_euler_frame_hll_speeds(gas_gamma, ql, qr, state);
  double rl = state[0], ul = state[1], pl = state[2];
  double rr = state[3], ur = state[4], pr = state[5];
  double sl = state[6], sr = state[7];

  // Speed of the contact, Toro (10.37).
  double sm =
    (pr - pl + rl * ul * (sl - ul) - rr * ur * (sr - ur)) / (rl * (sl - ul) - rr * (sr - ur));

  // Middle states, Toro (10.39).
  qml[0] = rl * (sl - ul) / (sl - sm);
  qml[1] = qml[0] * sm;
  qml[2] = qml[0] * ql[2] / ql[0];
  qml[3] = qml[0] * ql[3] / ql[0];
  qml[4] = qml[0] * (ql[4] / rl + (sm - ul) * (sm + pl / rl / (sl - ul)));

  qmr[0] = rr * (sr - ur) / (sr - sm);
  qmr[1] = qmr[0] * sm;
  qmr[2] = qmr[0] * qr[2] / qr[0];
  qmr[3] = qmr[0] * qr[3] / qr[0];
  qmr[4] = qmr[0] * (qr[4] / rr + (sm - ur) * (sm + pr / rr / (sr - ur)));

  speeds[0] = sl;
  speeds[1] = sm;
  speeds[2] = sr;
}

/**
 * Waves and speeds of the HLLC flux: three waves, between the left state, the two middle states
 * of gkyl_euler_frame_hllc_states and the right state.
 *
 * @param gas_gamma Adiabatic index.
 * @param ql Left state in the frame.
 * @param qr Right state in the frame.
 * @param waves On output, the three waves (5 components each).
 * @param s On output, their speeds.
 * @return Largest absolute speed.
 */
GKYL_CU_DH static inline double
gkyl_euler_frame_hllc_waves(
  double gas_gamma, const double *ql, const double *qr, double *waves, double *s
)
{
  double qml[5], qmr[5];
  gkyl_euler_frame_hllc_states(gas_gamma, ql, qr, s, qml, qmr);

  double *wv = waves;
  for (int i = 0; i < 5; ++i) {
    wv[i] = qml[i] - ql[i];
  }
  wv += 5;
  for (int i = 0; i < 5; ++i) {
    wv[i] = qmr[i] - qml[i];
  }
  wv += 5;
  for (int i = 0; i < 5; ++i) {
    wv[i] = qr[i] - qmr[i];
  }

  return fmax(fabs(s[0]), fabs(s[2]));
}

/**
 * Number of waves of a Riemann solver.
 *
 * @param rp_type Riemann solver.
 * @return Number of waves.
 */
GKYL_CU_DH static inline int
gkyl_euler_frame_num_waves(enum gkyl_wv_euler_rp rp_type)
{
  return (rp_type == WV_EULER_RP_LAX || rp_type == WV_EULER_RP_HLL) ? 2 : 3;
}

// Waves and speeds of a Riemann solver between two states in the frame, the type of the functions
// gkyl_euler_frame_waves_<solver>: the jump delta = qr - ql, the two states, and on output the
// waves (gkyl_euler_frame_num_waves of them, 5 components each) and their speeds. Returns the
// largest absolute speed.
typedef double (*gkyl_euler_frame_waves_t)(
  double gas_gamma, const double *delta, const double *ql, const double *qr, double *waves,
  double *s
);

GKYL_CU_DH static inline double
gkyl_euler_frame_waves_roe(
  double gas_gamma, const double *delta, const double *ql, const double *qr, double *waves,
  double *s
)
{
  return gkyl_euler_frame_roe_waves(gas_gamma, delta, ql, qr, waves, s);
}

GKYL_CU_DH static inline double
gkyl_euler_frame_waves_hllc(
  double gas_gamma, const double *delta, const double *ql, const double *qr, double *waves,
  double *s
)
{
  return gkyl_euler_frame_hllc_waves(gas_gamma, ql, qr, waves, s);
}

GKYL_CU_DH static inline double
gkyl_euler_frame_waves_hll(
  double gas_gamma, const double *delta, const double *ql, const double *qr, double *waves,
  double *s
)
{
  return gkyl_euler_frame_hll_waves(gas_gamma, ql, qr, waves, s);
}

GKYL_CU_DH static inline double
gkyl_euler_frame_waves_lax(
  double gas_gamma, const double *delta, const double *ql, const double *qr, double *waves,
  double *s
)
{
  return gkyl_euler_frame_lax_waves(gas_gamma, ql, qr, waves, s);
}

/**
 * Waves function of a Riemann solver (gkyl_euler_frame_waves_<solver>).
 *
 * @param rp_type Riemann solver.
 * @return Its waves function.
 */
GKYL_CU_DH static inline gkyl_euler_frame_waves_t
gkyl_euler_frame_waves_func(enum gkyl_wv_euler_rp rp_type)
{
  switch (rp_type) {
    case WV_EULER_RP_HLLC:
      return gkyl_euler_frame_waves_hllc;
    case WV_EULER_RP_LAX:
      return gkyl_euler_frame_waves_lax;
    case WV_EULER_RP_HLL:
      return gkyl_euler_frame_waves_hll;
    default:
      return gkyl_euler_frame_waves_roe;
  }
}

/**
 * Fluctuations of two or three waves.
 *
 * @param num_waves Number of waves (2 or 3).
 * @param waves Waves (5 components each).
 * @param s Their speeds.
 * @param amdq On output, the left-going fluctuation.
 * @param apdq On output, the right-going fluctuation.
 */
GKYL_CU_DH static inline void
gkyl_euler_frame_qfluct(
  int num_waves, const double *waves, const double *s, double *amdq, double *apdq
)
{
  const double *w0 = &waves[0], *w1 = &waves[5];
  double s0m = fmin(0.0, s[0]), s1m = fmin(0.0, s[1]);
  double s0p = fmax(0.0, s[0]), s1p = fmax(0.0, s[1]);
  if (num_waves == 2) {
    for (int i = 0; i < 5; ++i) {
      amdq[i] = s0m * w0[i] + s1m * w1[i];
      apdq[i] = s0p * w0[i] + s1p * w1[i];
    }
  } else {
    const double *w2 = &waves[10];
    double s2m = fmin(0.0, s[2]), s2p = fmax(0.0, s[2]);
    for (int i = 0; i < 5; ++i) {
      amdq[i] = s0m * w0[i] + s1m * w1[i] + s2m * w2[i];
      apdq[i] = s0p * w0[i] + s1p * w1[i] + s2p * w2[i];
    }
  }
}

/**
 * Numerical flux through a face of two states in its frame, lenr F(q_l) + amdq, with the wave
 * speeds scaled by lenr (the ratio of the face length to the cell spacing, or the area of the
 * face of a mapped grid).
 *
 * @param waves_func Waves function of the Riemann solver.
 * @param num_waves Number of waves of the Riemann solver.
 * @param gas_gamma Adiabatic index.
 * @param lenr Scale of the flux and of the wave speeds.
 * @param ql Left state in the frame.
 * @param qr Right state in the frame.
 * @param flux On output, the flux in the frame.
 * @return Largest absolute speed times lenr.
 */
GKYL_CU_DH static inline double
gkyl_euler_frame_numerical_flux(
  gkyl_euler_frame_waves_t waves_func, int num_waves, double gas_gamma, double lenr,
  const double *ql, const double *qr, double *flux
)
{
  double delta[5], waves[15], s[3], amdq[5], apdq[5];
  for (int i = 0; i < 5; ++i) {
    delta[i] = qr[i] - ql[i];
  }
  double smax = waves_func(gas_gamma, delta, ql, qr, waves, s);
  for (int i = 0; i < num_waves; ++i) {
    s[i] *= lenr;
  }
  gkyl_euler_frame_qfluct(num_waves, waves, s, amdq, apdq);
  gkyl_euler_frame_flux(gas_gamma, ql, flux);
  for (int i = 0; i < 5; ++i) {
    flux[i] = lenr * flux[i] + amdq[i];
  }
  return lenr * smax;
}

/**
 * Flux along the normal of the particles of the local Maxwellian whose normal velocity has the
 * sign sgn (kinetic flux splitting). The Maxwellian has the density, flow and temperature
 * T/m = p/rho of q. The normal translational degree of freedom is kinetic (half-range moments of
 * the Maxwellian); the rest of the internal energy, T (1/(gas_gamma - 1) - 1/2) per particle, is
 * carried at its mean. The two halves add up to the flux F(q), and for a flow along sgn times the
 * normal much faster than the thermal speed the half is F(q). The flux through an absorbing wall
 * is the half that moves toward the wall: no particle comes back.
 *
 * @param gas_gamma Adiabatic index.
 * @param sgn +1 for the particles that move along the normal, -1 for those that move against it.
 * @param q State in the frame.
 * @param flux On output, the flux in the frame.
 */
GKYL_CU_DH static inline void
gkyl_euler_frame_split_flux(double gas_gamma, double sgn, const double *q, double *flux)
{
  const double rho = q[0];
  const double un = sgn * q[1] / rho, ut1 = q[2] / rho, ut2 = q[3] / rho; // un: along sgn n
  const double vtsq = gkyl_euler_frame_pressure(gas_gamma, q) / rho;
  const double vt = sqrt(vtsq);
  const double s = 0.7071067811865476 * un / vt; // un / (sqrt(2) vt)
  const double hf = 0.5 * erfc(-s); // fraction of the particles that move along sgn n
  const double ex = 0.3989422804014327 * vt * exp(-s * s); // vt exp(-s^2) / sqrt(2 pi)
  // half-range moments of the normal velocity per unit mass density
  const double m1 = un * hf + ex;
  const double m2 = (un * un + vtsq) * hf + un * ex;
  const double m3 = un * (un * un + 3.0 * vtsq) * hf + (un * un + 2.0 * vtsq) * ex;
  flux[0] = sgn * rho * m1;
  flux[1] = rho * m2;
  flux[2] = ut1 * flux[0];
  flux[3] = ut2 * flux[0];
  flux[4] = sgn * 0.5 * rho * m3 +
            flux[0] * (0.5 * (ut1 * ut1 + ut2 * ut2) + vtsq * (1.0 / (gas_gamma - 1.0) - 0.5));
}

/**
 * Numerical flux through a face on an edge of a domain, from the state next to the edge. Through
 * an open edge it is the flux of the Riemann solver between the state and an exterior state, at a
 * reflecting wall that between the state and its mirror image (the state with its normal momentum
 * reversed), and at an absorbing wall the flux of the particles that move toward the wall
 * (gkyl_euler_frame_split_flux), with the largest characteristic speed of the state.
 *
 * @param waves_func Waves function of the Riemann solver.
 * @param num_waves Number of waves of the Riemann solver.
 * @param gas_gamma Adiabatic index.
 * @param lenr Scale of the flux and of the speeds.
 * @param edge_sign -1: the state is right of the face (the exterior left of it); +1: the state is
 *   left of the face.
 * @param edge_type Open edge, reflecting wall or absorbing wall.
 * @param q State in the frame.
 * @param q_ext Exterior state of an open edge in the frame (not used at a wall).
 * @param flux On output, the flux in the frame.
 * @return Largest absolute speed times lenr.
 */
GKYL_CU_DH static inline double
gkyl_euler_frame_edge_numerical_flux(
  gkyl_euler_frame_waves_t waves_func, int num_waves, double gas_gamma, double lenr, int edge_sign,
  enum gkyl_fluid_edge_type edge_type, const double *q, const double *q_ext, double *flux
)
{
  if (edge_type == GKYL_FLUID_EDGE_ABSORB) {
    gkyl_euler_frame_split_flux(gas_gamma, edge_sign, q, flux);
    for (int i = 0; i < 5; ++i) {
      flux[i] *= lenr;
    }
    return lenr * gkyl_euler_frame_max_abs_speed(gas_gamma, q);
  }
  const double q_mirror[5] = {q[0], -q[1], q[2], q[3], q[4]};
  const double *q_out = edge_type == GKYL_FLUID_EDGE_REFLECT ? q_mirror : q_ext;
  const double *ql = edge_sign < 0 ? q_out : q;
  const double *qr = edge_sign < 0 ? q : q_out;
  return gkyl_euler_frame_numerical_flux(waves_func, num_waves, gas_gamma, lenr, ql, qr, flux);
}
