#pragma once

// Private header of wv_sr_ultra_rel_euler: the primitive recovery, the fluxes and the Riemann
// solvers of the special relativistic Euler equations of an ultra-relativistic gas,
// p = (gas_gamma - 1) e, in the state [E, S_x, S_y, S_z] (gkyl_wv_sr_ultra_rel_euler.h). The
// primitive variables are the rest-frame energy density e and the velocity v. The functions are
// static so that other solvers can include them.

#include <float.h>
#include <math.h>

#include <gkyl_wave_geom.h>
#include <gkyl_wv_eqn.h>
#include <gkyl_wv_sr_ultra_rel_euler.h>

struct wv_sr_ultra_rel_euler {
  struct gkyl_wv_eqn eqn; // Base object.
  double gas_gamma; // Adiabatic index.
  enum gkyl_wv_sr_ultra_rel_euler_rp rp_type; // Riemann solver.
};

/**
 * Free the ultra-relativistic SR Euler equation object.
 *
 * @param ref Reference counter of the equation object.
 */
void gkyl_wv_sr_ultra_rel_euler_free(const struct gkyl_ref_count *ref);

// Primitive variables of a state.
struct sr_ultra_rel_euler_prim {
  double e; // Rest-frame energy density.
  double p; // Pressure.
  double v[3]; // Velocity.
  double w2inv; // 1/W^2 = 1 - |v|^2.
};

/**
 * The admissibility function E - |S|: a state is admissible (p > 0 and |v| < 1) if and only if it
 * is positive. It is concave in the state.
 *
 * @param q Conserved state.
 * @return E - |S|.
 */
GKYL_CU_DH static inline double
sr_ultra_rel_euler_q(const double *q)
{
  return q[0] - sqrt(q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
}

/**
 * Primitive variables from a conserved state, in closed form. With E + p = (e + p) W^2 and
 * |S| = (E + p) |v|, the pressure is the positive root of
 * p^2 + (2 - gas_gamma) E p - (gas_gamma - 1) (E^2 - |S|^2) = 0, written without the cancellation
 * of its two terms. E^2 - |S|^2 is formed as E^2 x with x = d (2 - d) and d = (E - |S|)/E, so the
 * only digits lost at |S| -> E are those of the difference E - |S| of the state itself, and none
 * at |S| << E. At gas_gamma = 2 the root is p = sqrt(E^2 - |S|^2), and dp/dE = E/p grows as W^2.
 * A state with E <= |S| returns the pressureless limit e = p = 0 with v = S/E.
 *
 * @param gas_gamma Adiabatic index.
 * @param q Conserved state [E, S_x, S_y, S_z], E > 0.
 * @param prim On output, the primitive variables.
 */
GKYL_CU_DH static inline void
sr_ultra_rel_euler_prim_vars(double gas_gamma, const double *q, struct sr_ultra_rel_euler_prim *prim)
{
  double d = fmax(sr_ultra_rel_euler_q(q), 0.0) / q[0];
  double x = d * (2.0 - d);
  double a = 2.0 - gas_gamma, c2 = gas_gamma - 1.0;
  double e = 2.0 * q[0] * x / (a + sqrt(a * a + 4.0 * c2 * x));
  double p = c2 * e;
  // E + p = (e + p) W^2.
  double hinv = 1.0 / (q[0] + p);
  prim->e = e;
  prim->p = p;
  prim->v[0] = q[1] * hinv;
  prim->v[1] = q[2] * hinv;
  prim->v[2] = q[3] * hinv;
  prim->w2inv = gas_gamma * e * hinv;
}

/**
 * Conserved state from primitive variables: E = e (1 + (gas_gamma - 1) |v|^2) W^2 and
 * S = gas_gamma e W^2 v.
 *
 * @param gas_gamma Adiabatic index.
 * @param e Rest-frame energy density.
 * @param vel Velocity (3 components), |vel| < 1.
 * @param q On output, [E, S_x, S_y, S_z].
 */
GKYL_CU_DH static inline void
sr_ultra_rel_euler_cons_vars(double gas_gamma, double e, const double *vel, double *q)
{
  double v2 = vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2];
  double ew2 = e / (1.0 - v2), hw2 = gas_gamma * ew2;
  q[0] = ew2 * (1.0 + (gas_gamma - 1.0) * v2);
  q[1] = hw2 * vel[0];
  q[2] = hw2 * vel[1];
  q[3] = hw2 * vel[2];
}

/**
 * Flux in the x direction (the normal of the local frame).
 *
 * @param q Conserved state.
 * @param prim Primitive variables of q.
 * @param flux On output, the flux.
 */
GKYL_CU_DH static inline void
sr_ultra_rel_euler_flux(const double *q, const struct sr_ultra_rel_euler_prim *prim, double *flux)
{
  double vx = prim->v[0];
  flux[0] = q[1];
  flux[1] = q[1] * vx + prim->p;
  flux[2] = q[2] * vx;
  flux[3] = q[3] * vx;
}

/**
 * Mean and half-difference of the characteristic speeds lambda-+ in the x direction, with the
 * tangential velocity: lambda-+ = (v_x (1 - c^2) -+ c sqrt((1 - v^2)(1 - v_x^2 - c^2 v_t^2)))/
 * (1 - v^2 c^2), written without the cancellations at |v| -> 1. The sound speed squared is
 * c^2 = dp/de = gas_gamma - 1; the other two characteristic speeds of the system are v_x.
 *
 * @param gas_gamma Adiabatic index.
 * @param prim Primitive variables (v and w2inv are read).
 * @param mid On output, (lambda+ + lambda-)/2.
 * @param half On output, (lambda+ - lambda-)/2.
 */
GKYL_CU_DH static inline void
sr_ultra_rel_euler_speeds_mid(
  double gas_gamma, const struct sr_ultra_rel_euler_prim *prim, double *mid, double *half
)
{
  double c2 = gas_gamma - 1.0, w2inv = prim->w2inv;
  double vt2 = prim->v[1] * prim->v[1] + prim->v[2] * prim->v[2];
  double den = (1.0 - c2) + c2 * w2inv;
  *mid = prim->v[0] * (1.0 - c2) / den;
  *half = sqrt(c2 * w2inv * (w2inv + vt2 * (1.0 - c2))) / den;
}

/**
 * Characteristic speeds lambda- and lambda+ in the x direction (see
 * sr_ultra_rel_euler_speeds_mid).
 *
 * @param gas_gamma Adiabatic index.
 * @param prim Primitive variables (v and w2inv are read).
 * @param lm On output, lambda-.
 * @param lp On output, lambda+.
 */
GKYL_CU_DH static inline void
sr_ultra_rel_euler_speeds(
  double gas_gamma, const struct sr_ultra_rel_euler_prim *prim, double *lm, double *lp
)
{
  double mid, half;
  sr_ultra_rel_euler_speeds_mid(gas_gamma, prim, &mid, &half);
  *lm = mid - half;
  *lp = mid + half;
}

/**
 * Largest |lambda| of a state in the x direction.
 *
 * @param gas_gamma Adiabatic index.
 * @param prim Primitive variables.
 * @return Largest absolute characteristic speed.
 */
GKYL_CU_DH static inline double
sr_ultra_rel_euler_max_abs_speed_prim(double gas_gamma, const struct sr_ultra_rel_euler_prim *prim)
{
  double lm, lp;
  sr_ultra_rel_euler_speeds(gas_gamma, prim, &lm, &lp);
  return fmax(fabs(lm), fabs(lp));
}

/**
 * Largest theta in [0, 1] for which uc + theta (ut - uc) keeps E - |S| above 1e-10 of its value at
 * uc (uc admissible). E - |S| is concave, so its chord bound is safe.
 *
 * @param uc Admissible state.
 * @param ut Target state.
 * @return theta.
 */
GKYL_CU_DH static inline double
sr_ultra_rel_euler_theta_to_admissible(const double *uc, const double *ut)
{
  const double r = 1.0 - 1.0e-10;
  double qc = sr_ultra_rel_euler_q(uc), qt = sr_ultra_rel_euler_q(ut);
  return qc * r / fmax(qc - qt, qc * r);
}

/**
 * Common part of the Riemann solvers: primitive variables, fluxes and characteristic speeds of the
 * left and right states.
 *
 * @param gas_gamma Adiabatic index.
 * @param ql Left state.
 * @param qr Right state.
 * @param pl On output, primitive variables of ql.
 * @param pr On output, primitive variables of qr.
 * @param fl On output, flux of ql.
 * @param fr On output, flux of qr.
 * @param lam On output, [lambda-(ql), lambda+(ql), lambda-(qr), lambda+(qr)].
 */
GKYL_CU_DH static inline void
sr_ultra_rel_euler_riemann_sides(
  double gas_gamma, const double *ql, const double *qr, struct sr_ultra_rel_euler_prim *pl,
  struct sr_ultra_rel_euler_prim *pr, double *fl, double *fr, double *lam
)
{
  sr_ultra_rel_euler_prim_vars(gas_gamma, ql, pl);
  sr_ultra_rel_euler_prim_vars(gas_gamma, qr, pr);
  sr_ultra_rel_euler_flux(ql, pl, fl);
  sr_ultra_rel_euler_flux(qr, pr, fr);
  sr_ultra_rel_euler_speeds(gas_gamma, pl, &lam[0], &lam[1]);
  sr_ultra_rel_euler_speeds(gas_gamma, pr, &lam[2], &lam[3]);
}

/**
 * Lax waves: two waves at -+alpha, alpha the largest |lambda| of the two states.
 *
 * @param ql Left state.
 * @param qr Right state.
 * @param fl Flux of ql.
 * @param fr Flux of qr.
 * @param lam Characteristic speeds of the two states (see sr_ultra_rel_euler_riemann_sides).
 * @param waves On output, 2 waves.
 * @param s On output, 2 speeds.
 * @return Largest absolute wave speed.
 */
GKYL_CU_DH static inline double
sr_ultra_rel_euler_lax_waves(
  const double *ql, const double *qr, const double *fl, const double *fr, const double *lam,
  double *waves, double *s
)
{
  double amax = fmax(fmax(fabs(lam[0]), fabs(lam[1])), fmax(fabs(lam[2]), fabs(lam[3])));
  for (int i = 0; i < 4; ++i) {
    waves[i] = 0.5 * ((qr[i] - ql[i]) - (fr[i] - fl[i]) / amax);
    waves[4 + i] = 0.5 * ((qr[i] - ql[i]) + (fr[i] - fl[i]) / amax);
  }
  s[0] = -amax;
  s[1] = amax;
  return amax;
}

/**
 * Lax waves of two states (recovers their primitive variables).
 *
 * @param eqn Equation object.
 * @param ql Left state.
 * @param qr Right state.
 * @param waves On output, 2 waves.
 * @param s On output, 2 speeds.
 * @return Largest absolute wave speed.
 */
GKYL_CU_DH static double
sr_ultra_rel_euler_wave_lax(
  const struct gkyl_wv_eqn *eqn, const double *ql, const double *qr, double *waves, double *s
)
{
  const struct wv_sr_ultra_rel_euler *wv = container_of(eqn, struct wv_sr_ultra_rel_euler, eqn);
  struct sr_ultra_rel_euler_prim pl, pr;
  double fl[4], fr[4], lam[4];
  sr_ultra_rel_euler_riemann_sides(wv->gas_gamma, ql, qr, &pl, &pr, fl, fr, lam);
  return sr_ultra_rel_euler_lax_waves(ql, qr, fl, fr, lam, waves, s);
}

/**
 * Davis wave speeds lambda_L = min lambda-, lambda_R = max lambda+, widened by 1e-8 of the largest
 * speed, and the HLL state. The HLL state divides the flux jump by the bracket width, which is
 * near zero in a flow with W >> 1; the widening bounds the waves that a last-bit difference of the
 * two fluxes gives there. The state is written as
 * q_l + (lambda_R (q_r - q_l) - (f_r - f_l))/(lambda_R - lambda_L), which is q_l when the states
 * are equal and keeps its digits in narrow brackets.
 *
 * @param ql Left state.
 * @param qr Right state.
 * @param fl Flux of ql.
 * @param fr Flux of qr.
 * @param lam Characteristic speeds of the two states (see sr_ultra_rel_euler_riemann_sides).
 * @param sl On output, lambda_L.
 * @param sr On output, lambda_R.
 * @param qh On output, the HLL state.
 */
GKYL_CU_DH static inline void
sr_ultra_rel_euler_hll_state(
  const double *ql, const double *qr, const double *fl, const double *fr, const double *lam,
  double *sl, double *sr, double *qh
)
{
  double lm = fmin(lam[0], lam[2]), lp = fmax(lam[1], lam[3]);
  double m = 1.0e-8 * fmax(fabs(lm), fabs(lp)) + DBL_MIN;
  *sl = lm - m;
  *sr = lp + m;
  double dlinv = 1.0 / (*sr - *sl);
  for (int i = 0; i < 4; ++i) {
    qh[i] = ql[i] + ((*sr) * (qr[i] - ql[i]) - (fr[i] - fl[i])) * dlinv;
  }
}

/**
 * HLL waves: two waves at the Davis speeds.
 *
 * @param ql Left state.
 * @param qr Right state.
 * @param fl Flux of ql.
 * @param fr Flux of qr.
 * @param lam Characteristic speeds of the two states (see sr_ultra_rel_euler_riemann_sides).
 * @param waves On output, 2 waves.
 * @param s On output, 2 speeds.
 * @return Largest absolute wave speed.
 */
GKYL_CU_DH static inline double
sr_ultra_rel_euler_hll_waves(
  const double *ql, const double *qr, const double *fl, const double *fr, const double *lam,
  double *waves, double *s
)
{
  double qh[4];
  sr_ultra_rel_euler_hll_state(ql, qr, fl, fr, lam, &s[0], &s[1], qh);
  for (int i = 0; i < 4; ++i) {
    waves[i] = qh[i] - ql[i];
    waves[4 + i] = qr[i] - qh[i];
  }
  return fmax(fabs(s[0]), fabs(s[1]));
}

/**
 * HLL waves of two states (recovers their primitive variables).
 *
 * @param eqn Equation object.
 * @param ql Left state.
 * @param qr Right state.
 * @param waves On output, 2 waves.
 * @param s On output, 2 speeds.
 * @return Largest absolute wave speed.
 */
GKYL_CU_DH static double
sr_ultra_rel_euler_wave_hll(
  const struct gkyl_wv_eqn *eqn, const double *ql, const double *qr, double *waves, double *s
)
{
  const struct wv_sr_ultra_rel_euler *wv = container_of(eqn, struct wv_sr_ultra_rel_euler, eqn);
  struct sr_ultra_rel_euler_prim pl, pr;
  double fl[4], fr[4], lam[4];
  sr_ultra_rel_euler_riemann_sides(wv->gas_gamma, ql, qr, &pl, &pr, fl, fr, lam);
  return sr_ultra_rel_euler_hll_waves(ql, qr, fl, fr, lam, waves, s);
}

/**
 * Star state of Mignone & Bodo (2005) eq. (16) on one side, from the common lambda* and p*. The
 * gas has no rest-mass density, so the state is their [E, m] without D, E the total energy.
 *
 * @param q State of the side.
 * @param prim Primitive variables of q.
 * @param lam Outer wave speed of the side.
 * @param inv 1/(lam - lambda*).
 * @param ls lambda*.
 * @param ps p*.
 * @param qs On output, the star state.
 */
GKYL_CU_DH static inline void
sr_ultra_rel_euler_hllc_star(
  const double *q, const struct sr_ultra_rel_euler_prim *prim, double lam, double inv, double ls,
  double ps, double *qs
)
{
  double vx = prim->v[0], p = prim->p, lv = lam - vx;
  qs[0] = (q[0] * lv + ps * ls - p * vx) * inv;
  qs[1] = (q[1] * lv + ps - p) * inv;
  qs[2] = q[2] * lv * inv;
  qs[3] = q[3] * lv * inv;
}

/**
 * HLLC waves (Mignone & Bodo 2005, with the sign of their eq. (17) corrected): three waves at
 * lambda_L, lambda* and lambda_R, the middle one the shear wave, across which v_x and p are
 * continuous and the tangential velocity jumps. lambda* and p* come from the energy and the normal
 * momentum of the HLL state and flux only, as in sr_euler_hllc_waves. lambda* is the stable root
 * of their eq. (18), clamped into the HLL bracket with a margin of at least a few ulps of the
 * speeds; p* is that of the HLL relation p* = F_mx - lambda* F_E for both sides, so the three-wave
 * decomposition is conservative for any lambda*. The star states are scaled toward the HLL state
 * by one theta in [0, 1], which keeps the decomposition conservative: the largest theta that keeps
 * both admissible, capped by a conditioning factor that goes to 0 as the distance of lambda* to an
 * outer speed falls to 1e-6 of the largest speed. theta = 1 is HLLC and theta = 0 is HLL.
 *
 * @param ql Left state.
 * @param qr Right state.
 * @param pl Primitive variables of ql.
 * @param pr Primitive variables of qr.
 * @param fl Flux of ql.
 * @param fr Flux of qr.
 * @param lam Characteristic speeds of the two states (see sr_ultra_rel_euler_riemann_sides).
 * @param waves On output, 3 waves.
 * @param s On output, 3 speeds.
 * @return Largest absolute wave speed.
 */
GKYL_CU_DH static inline double
sr_ultra_rel_euler_hllc_waves(
  const double *ql, const double *qr, const struct sr_ultra_rel_euler_prim *pl,
  const struct sr_ultra_rel_euler_prim *pr, const double *fl, const double *fr, const double *lam,
  double *waves, double *s
)
{
  double qh[4], fh[4];
  double sl, sr, ls;
  sr_ultra_rel_euler_hll_state(ql, qr, fl, fr, lam, &sl, &sr, qh);
  double dl = sr - sl;
  // HLL flux from the jump condition across lambda_L.
  for (int i = 0; i < 4; ++i) {
    fh[i] = fl[i] + sl * (qh[i] - ql[i]);
  }

  // lambda*: minus root of F_E lambda^2 - (E + F_mx) lambda + m_x = 0 (HLL averages).
  double a = fh[0], b = -(qh[0] + fh[1]), c = qh[1];
  ls = 2.0 * c / fmax(-b + sqrt(fmax(b * b - 4.0 * a * c, 0.0)), DBL_MIN);
  double lmax = fmax(fabs(sl), fabs(sr));
  double m = 1.0e-12 * dl + 8.0 * DBL_EPSILON * lmax;
  ls = fmin(fmax(ls, sl + m), sr - m);
  double ps = fh[1] - ls * fh[0];

  // Conditioning: the star states carry 1/(lambda - lambda*), so their round-off is about
  // eps |lambda|/(lambda - lambda*). th_cond goes from 1 to 0 as the smaller distance of
  // lambda* to an outer speed falls from 2e-6 to 1e-6 of the largest speed, keeping that
  // round-off below about 1e-10 of the state.
  double r = fmin(ls - sl, sr - ls);
  double th_cond = fmin(fmax(r / (1.0e-6 * lmax + DBL_MIN) - 1.0, 0.0), 1.0);
  int use_star = th_cond > 0.0;
  double qsl[4], qsr[4];
  sr_ultra_rel_euler_hllc_star(ql, pl, sl, 1.0 / (use_star ? sl - ls : 1.0), ls, ps, qsl);
  sr_ultra_rel_euler_hllc_star(qr, pr, sr, 1.0 / (use_star ? sr - ls : 1.0), ls, ps, qsr);
  int ok = sr_ultra_rel_euler_q(qh) > 0.0 && use_star;
  double th = fmin(
    sr_ultra_rel_euler_theta_to_admissible(qh, qsl), sr_ultra_rel_euler_theta_to_admissible(qh, qsr)
  );
  th = ok ? fmin(fmin(fmax(th, 0.0), 1.0), th_cond) : 0.0;
  for (int i = 0; i < 4; ++i) {
    qsl[i] = qh[i] + th * (qsl[i] - qh[i]);
    qsr[i] = qh[i] + th * (qsr[i] - qh[i]);
    waves[i] = qsl[i] - ql[i];
    waves[4 + i] = qsr[i] - qsl[i];
    waves[8 + i] = qr[i] - qsr[i];
  }
  s[0] = sl;
  s[1] = ls;
  s[2] = sr;
  return fmax(fabs(sl), fabs(sr));
}

/**
 * HLLC waves of two states (recovers their primitive variables).
 *
 * @param eqn Equation object.
 * @param ql Left state.
 * @param qr Right state.
 * @param waves On output, 3 waves.
 * @param s On output, 3 speeds.
 * @return Largest absolute wave speed.
 */
GKYL_CU_DH static double
sr_ultra_rel_euler_wave_hllc(
  const struct gkyl_wv_eqn *eqn, const double *ql, const double *qr, double *waves, double *s
)
{
  const struct wv_sr_ultra_rel_euler *wv = container_of(eqn, struct wv_sr_ultra_rel_euler, eqn);
  struct sr_ultra_rel_euler_prim pl, pr;
  double fl[4], fr[4], lam[4];
  sr_ultra_rel_euler_riemann_sides(wv->gas_gamma, ql, qr, &pl, &pr, fl, fr, lam);
  return sr_ultra_rel_euler_hllc_waves(ql, qr, &pl, &pr, fl, fr, lam, waves, s);
}

// Eigensystem of the flux Jacobian at the primitive variables of a state. With D = 1 - v_x^2, the
// acoustic eigenvectors of speeds lambda-+ are [1, lambda, v_y (1 - lambda v_x)/D,
// v_z (1 - lambda v_x)/D], and the two shear waves of speed v_x are the derivatives of the state
// along v_y and v_z at fixed e and v_x, (E + p) [2 v_k, 2 v_k v + (1 - v^2) e_k]/(1 - v^2).
struct sr_ultra_rel_euler_eig {
  double lm, lp; // Acoustic speeds lambda- and lambda+.
  double smid, rhalf; // (lambda+ + lambda-)/2 and 2/(lambda+ - lambda-).
  double vx, vy, vz; // Velocity.
  double vt2; // v_y^2 + v_z^2.
  double dinv; // 1/(1 - v_x^2).
  double rw2inv; // W^2.
  double rep; // 1/(E + p).
  double r_m[4], r_p[4]; // Acoustic eigenvectors.
  double r_vy[4], r_vz[4]; // Shear eigenvectors.
};

/**
 * Eigensystem of the flux Jacobian at a state (recovers its primitive variables).
 *
 * @param gas_gamma Adiabatic index.
 * @param q State.
 * @param eig On output, the eigensystem.
 */
GKYL_CU_DH static inline void
sr_ultra_rel_euler_eig_state(double gas_gamma, const double *q, struct sr_ultra_rel_euler_eig *eig)
{
  struct sr_ultra_rel_euler_prim pc;
  sr_ultra_rel_euler_prim_vars(gas_gamma, q, &pc);
  double smid, shalf;
  sr_ultra_rel_euler_speeds_mid(gas_gamma, &pc, &smid, &shalf);
  const double lm = smid - shalf;
  const double lp = smid + shalf;
  const double vx = pc.v[0];
  const double vy = pc.v[1];
  const double vz = pc.v[2];
  const double vt2 = vy * vy + vz * vz;
  const double dinv = 1.0 / (pc.w2inv + vt2);
  const double rw2inv = 1.0 / pc.w2inv;
  const double ep = q[0] + pc.p;
  const double epw = ep * rw2inv;
  const double tm = (1.0 - lm * vx) * dinv;
  const double tp = (1.0 - lp * vx) * dinv;
  eig->lm = lm;
  eig->lp = lp;
  eig->smid = smid;
  eig->rhalf = 1.0 / shalf;
  eig->vx = vx;
  eig->vy = vy;
  eig->vz = vz;
  eig->vt2 = vt2;
  eig->dinv = dinv;
  eig->rw2inv = rw2inv;
  eig->rep = 1.0 / ep;
  eig->r_m[0] = 1.0;
  eig->r_m[1] = lm;
  eig->r_m[2] = vy * tm;
  eig->r_m[3] = vz * tm;
  eig->r_p[0] = 1.0;
  eig->r_p[1] = lp;
  eig->r_p[2] = vy * tp;
  eig->r_p[3] = vz * tp;
  eig->r_vy[0] = 2.0 * epw * vy;
  eig->r_vy[1] = 2.0 * epw * vy * vx;
  eig->r_vy[2] = 2.0 * epw * vy * vy + ep;
  eig->r_vy[3] = 2.0 * epw * vy * vz;
  eig->r_vz[0] = 2.0 * epw * vz;
  eig->r_vz[1] = 2.0 * epw * vz * vx;
  eig->r_vz[2] = 2.0 * epw * vz * vy;
  eig->r_vz[3] = 2.0 * epw * vz * vz + ep;
}

/**
 * Speeds of the 4 characteristic waves, in the order of their amplitudes
 * (sr_ultra_rel_euler_char_amp).
 *
 * @param eig Eigensystem.
 * @param s On output, the 4 speeds.
 */
GKYL_CU_DH static inline void
sr_ultra_rel_euler_char_speeds(const struct sr_ultra_rel_euler_eig *eig, double *s)
{
  s[0] = eig->lm;
  s[1] = eig->lp;
  s[2] = eig->vx;
  s[3] = eig->vx;
}

/**
 * Amplitudes of the 4 characteristic waves of a jump: [acoustic wave lambda-, acoustic wave
 * lambda+, shear amplitudes dv_y and dv_z]. With dn = (dE - v_x dS_x)/(1 - v_x^2), the shear
 * amplitudes are dv_k = (dS_k - v_k dn)/(E + p), and the acoustic waves take the rest of dE and
 * dS_x. The two acoustic amplitudes have mirror-image formulas. sr_ultra_rel_euler_char_recomp is
 * the inverse.
 *
 * @param eig Eigensystem.
 * @param dq Jump of the state (4 components).
 * @param amp On output, the 4 amplitudes.
 */
GKYL_CU_DH static inline void
sr_ultra_rel_euler_char_amp(const struct sr_ultra_rel_euler_eig *eig, const double *dq, double *amp)
{
  const double vx = eig->vx, vy = eig->vy, vz = eig->vz;
  const double dn = (dq[0] - vx * dq[1]) * eig->dinv;
  const double sig = (vy * dq[2] + vz * dq[3] - eig->vt2 * dn) * eig->rw2inv;
  const double de = dq[0] - 2.0 * sig;
  const double ds = dq[1] - 2.0 * vx * sig;
  const double ac = 0.5 * (eig->smid * de - ds) * eig->rhalf;
  amp[0] = 0.5 * de + ac;
  amp[1] = 0.5 * de - ac;
  amp[2] = (dq[2] - vy * dn) * eig->rep;
  amp[3] = (dq[3] - vz * dn) * eig->rep;
}

/**
 * Jump of the state from the amplitudes of its 4 characteristic waves (inverse of
 * sr_ultra_rel_euler_char_amp).
 *
 * @param eig Eigensystem.
 * @param amp Amplitudes (4).
 * @param dq On output, the jump of the state.
 */
GKYL_CU_DH static inline void
sr_ultra_rel_euler_char_recomp(
  const struct sr_ultra_rel_euler_eig *eig, const double *amp, double *dq
)
{
  for (int i = 0; i < 4; ++i) {
    dq[i] =
      amp[0] * eig->r_m[i] + amp[1] * eig->r_p[i] + amp[2] * eig->r_vy[i] + amp[3] * eig->r_vz[i];
  }
}

/**
 * Fluctuations from waves: amdq = sum min(s, 0) W, apdq = sum max(s, 0) W.
 *
 * @param nwaves Number of waves.
 * @param waves Waves.
 * @param s Speeds.
 * @param amdq On output, the left-going fluctuation.
 * @param apdq On output, the right-going fluctuation.
 */
GKYL_CU_DH static inline void
sr_ultra_rel_euler_qfluct_waves(
  int nwaves, const double *waves, const double *s, double *amdq, double *apdq
)
{
  for (int i = 0; i < 4; ++i) {
    amdq[i] = 0.0;
    apdq[i] = 0.0;
  }
  for (int k = 0; k < nwaves; ++k) {
    double sm = fmin(0.0, s[k]), sp = fmax(0.0, s[k]);
    for (int i = 0; i < 4; ++i) {
      amdq[i] += sm * waves[4 * k + i];
      apdq[i] += sp * waves[4 * k + i];
    }
  }
}

// Numerical flux F(q_l) + amdq of a Riemann solver between two states in the frame of an interface
// (x along the normal), the type of the functions sr_ultra_rel_euler_numerical_flux_<solver>: the adiabatic index, the two
// states, and on output the numerical flux. Returns the largest absolute wave speed. The primitive
// variables of each state are recovered once: the flux of the DG surface terms.
typedef double (*sr_ultra_rel_euler_numerical_flux_t)(
  double gas_gamma, const double *ql, const double *qr, double *flux
);

GKYL_CU_DH static inline double
sr_ultra_rel_euler_numerical_flux_hllc(
  double gas_gamma, const double *ql, const double *qr, double *flux
)
{
  struct sr_ultra_rel_euler_prim pl, pr;
  double fl[4], fr[4], lam[4], waves[12], s[3], amdq[4], apdq[4];
  sr_ultra_rel_euler_riemann_sides(gas_gamma, ql, qr, &pl, &pr, fl, fr, lam);
  double smax = sr_ultra_rel_euler_hllc_waves(ql, qr, &pl, &pr, fl, fr, lam, waves, s);
  sr_ultra_rel_euler_qfluct_waves(3, waves, s, amdq, apdq);
  for (int i = 0; i < 4; ++i) {
    flux[i] = fl[i] + amdq[i];
  }
  return smax;
}

GKYL_CU_DH static inline double
sr_ultra_rel_euler_numerical_flux_hll(
  double gas_gamma, const double *ql, const double *qr, double *flux
)
{
  struct sr_ultra_rel_euler_prim pl, pr;
  double fl[4], fr[4], lam[4], waves[12], s[3], amdq[4], apdq[4];
  sr_ultra_rel_euler_riemann_sides(gas_gamma, ql, qr, &pl, &pr, fl, fr, lam);
  double smax = sr_ultra_rel_euler_hll_waves(ql, qr, fl, fr, lam, waves, s);
  sr_ultra_rel_euler_qfluct_waves(2, waves, s, amdq, apdq);
  for (int i = 0; i < 4; ++i) {
    flux[i] = fl[i] + amdq[i];
  }
  return smax;
}

GKYL_CU_DH static inline double
sr_ultra_rel_euler_numerical_flux_lax(
  double gas_gamma, const double *ql, const double *qr, double *flux
)
{
  struct sr_ultra_rel_euler_prim pl, pr;
  double fl[4], fr[4], lam[4], waves[12], s[3], amdq[4], apdq[4];
  sr_ultra_rel_euler_riemann_sides(gas_gamma, ql, qr, &pl, &pr, fl, fr, lam);
  double smax = sr_ultra_rel_euler_lax_waves(ql, qr, fl, fr, lam, waves, s);
  sr_ultra_rel_euler_qfluct_waves(2, waves, s, amdq, apdq);
  for (int i = 0; i < 4; ++i) {
    flux[i] = fl[i] + amdq[i];
  }
  return smax;
}

/**
 * Numerical flux function of a Riemann solver (sr_ultra_rel_euler_numerical_flux_<solver>).
 *
 * @param rp_type Riemann solver.
 * @return Its numerical flux function.
 */
GKYL_CU_DH static inline sr_ultra_rel_euler_numerical_flux_t
sr_ultra_rel_euler_numerical_flux_func(enum gkyl_wv_sr_ultra_rel_euler_rp rp_type)
{
  switch (rp_type) {
    case WV_SR_ULTRA_REL_EULER_RP_HLL:
      return sr_ultra_rel_euler_numerical_flux_hll;
    case WV_SR_ULTRA_REL_EULER_RP_LAX:
      return sr_ultra_rel_euler_numerical_flux_lax;
    default:
      return sr_ultra_rel_euler_numerical_flux_hllc;
  }
}

/**
 * Numerical flux through a face of a copy or reflecting edge of the domain, in the frame of the
 * face (x along its normal, which points from the lower to the upper side), times the area element
 * of the face: the numerical flux between the state of the boundary cell and, on a copy edge, the
 * exterior state or, at a reflecting wall, the state with its normal momentum reversed (the image
 * of the ghost cell of a reflecting wall, sr_ultra_rel_euler_wall).
 *
 * @param numerical_flux Numerical flux function of the Riemann solver.
 * @param gas_gamma Adiabatic index.
 * @param lenr Area element of the face.
 * @param edge_sign -1: the boundary cell is the upper side of the face (a lower edge); +1: the
 *   lower side (an upper edge).
 * @param is_wall 1: reflecting wall; 0: copy edge.
 * @param q State of the boundary cell.
 * @param q_ext Exterior state (copy edge; not read at a wall).
 * @param flux On output, the numerical flux times lenr.
 * @return lenr times the largest absolute wave speed.
 */
GKYL_CU_DH static inline double
sr_ultra_rel_euler_edge_numerical_flux(
  sr_ultra_rel_euler_numerical_flux_t numerical_flux, double gas_gamma, double lenr, int edge_sign,
  int is_wall, const double *q, const double *q_ext, double *flux
)
{
  const double q_mirror[4] = {q[0], -q[1], q[2], q[3]};
  const double *q_out = is_wall ? q_mirror : q_ext;
  const double *ql = edge_sign < 0 ? q_out : q;
  const double *qr = edge_sign < 0 ? q : q_out;
  double s = numerical_flux(gas_gamma, ql, qr, flux);
  for (int i = 0; i < 4; ++i) {
    flux[i] *= lenr;
  }
  return lenr * s;
}

// Waves of each solver with the low-order fluxes of wave propagation (Lax), and their fluctuations.

GKYL_CU_DH static double
sr_ultra_rel_euler_wave_lax_l(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *delta, const double *ql, const double *qr, double phil,
  double phir, double *waves, double *s
)
{
  return sr_ultra_rel_euler_wave_lax(eqn, ql, qr, waves, s);
}

GKYL_CU_DH static void
sr_ultra_rel_euler_qfluct_lax_l(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *ql, const double *qr, double phil, double phir,
  const double *waves, const double *s, double *amdq, double *apdq
)
{
  sr_ultra_rel_euler_qfluct_waves(2, waves, s, amdq, apdq);
}

GKYL_CU_DH static double
sr_ultra_rel_euler_wave_hll_l(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *delta, const double *ql, const double *qr, double phil,
  double phir, double *waves, double *s
)
{
  return type == GKYL_WV_HIGH_ORDER_FLUX ? sr_ultra_rel_euler_wave_hll(eqn, ql, qr, waves, s) :
                                           sr_ultra_rel_euler_wave_lax(eqn, ql, qr, waves, s);
}

GKYL_CU_DH static void
sr_ultra_rel_euler_qfluct_hll_l(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *ql, const double *qr, double phil, double phir,
  const double *waves, const double *s, double *amdq, double *apdq
)
{
  sr_ultra_rel_euler_qfluct_waves(2, waves, s, amdq, apdq);
}

GKYL_CU_DH static double
sr_ultra_rel_euler_wave_hllc_l(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *delta, const double *ql, const double *qr, double phil,
  double phir, double *waves, double *s
)
{
  if (type == GKYL_WV_HIGH_ORDER_FLUX) {
    return sr_ultra_rel_euler_wave_hllc(eqn, ql, qr, waves, s);
  }
  // Lax in the first two waves, a zero third wave.
  double amax = sr_ultra_rel_euler_wave_lax(eqn, ql, qr, waves, s);
  for (int i = 0; i < 4; ++i) {
    waves[8 + i] = 0.0;
  }
  s[2] = 0.0;
  return amax;
}

GKYL_CU_DH static void
sr_ultra_rel_euler_qfluct_hllc_l(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *ql, const double *qr, double phil, double phir,
  const double *waves, const double *s, double *amdq, double *apdq
)
{
  sr_ultra_rel_euler_qfluct_waves(3, waves, s, amdq, apdq);
}

GKYL_CU_DH static double
sr_ultra_rel_euler_flux_jump(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, const double *ql,
  const double *qr, double *flux_jump
)
{
  const struct wv_sr_ultra_rel_euler *wv = container_of(eqn, struct wv_sr_ultra_rel_euler, eqn);
  struct sr_ultra_rel_euler_prim pl, pr;
  double fl[4], fr[4], lam[4];
  sr_ultra_rel_euler_riemann_sides(wv->gas_gamma, ql, qr, &pl, &pr, fl, fr, lam);
  for (int i = 0; i < 4; ++i) {
    flux_jump[i] = fr[i] - fl[i];
  }
  return fmax(fmax(fabs(lam[0]), fabs(lam[1])), fmax(fabs(lam[2]), fabs(lam[3])));
}

// Flux of a state through a face of the grid (wv_flux_t): the flux in the frame of the face times
// the area of the face per unit area in the computational coordinates.
GKYL_CU_DH static inline void
sr_ultra_rel_euler_face_flux(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  const double *qlocal, double *flux
)
{
  const struct wv_sr_ultra_rel_euler *wv = container_of(eqn, struct wv_sr_ultra_rel_euler, eqn);
  struct sr_ultra_rel_euler_prim prim;
  sr_ultra_rel_euler_prim_vars(wv->gas_gamma, qlocal, &prim);
  sr_ultra_rel_euler_flux(qlocal, &prim, flux);
  for (int i = 0; i < 4; ++i) {
    flux[i] *= geom->lenr[dir];
  }
}

GKYL_CU_DH static bool
sr_ultra_rel_euler_check_inv(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, const double *q
)
{
  return sr_ultra_rel_euler_q(q) > 0.0;
}

GKYL_CU_DH static double
sr_ultra_rel_euler_max_speed(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, const double *q
)
{
  const struct wv_sr_ultra_rel_euler *wv = container_of(eqn, struct wv_sr_ultra_rel_euler, eqn);
  struct sr_ultra_rel_euler_prim prim;
  sr_ultra_rel_euler_prim_vars(wv->gas_gamma, q, &prim);
  return sr_ultra_rel_euler_max_abs_speed_prim(wv->gas_gamma, &prim);
}

// E is a scalar; S rotates.
GKYL_CU_DH static inline void
sr_ultra_rel_euler_frame_rot_to_local(
  const double *tau1, const double *tau2, const double *norm, const double *GKYL_RESTRICT qglobal,
  double *GKYL_RESTRICT qlocal
)
{
  qlocal[0] = qglobal[0];
  qlocal[1] = qglobal[1] * norm[0] + qglobal[2] * norm[1] + qglobal[3] * norm[2];
  qlocal[2] = qglobal[1] * tau1[0] + qglobal[2] * tau1[1] + qglobal[3] * tau1[2];
  qlocal[3] = qglobal[1] * tau2[0] + qglobal[2] * tau2[1] + qglobal[3] * tau2[2];
}

GKYL_CU_DH static inline void
sr_ultra_rel_euler_frame_rot_to_global(
  const double *tau1, const double *tau2, const double *norm, const double *GKYL_RESTRICT qlocal,
  double *GKYL_RESTRICT qglobal
)
{
  qglobal[0] = qlocal[0];
  qglobal[1] = qlocal[1] * norm[0] + qlocal[2] * tau1[0] + qlocal[3] * tau2[0];
  qglobal[2] = qlocal[1] * norm[1] + qlocal[2] * tau1[1] + qlocal[3] * tau2[1];
  qglobal[3] = qlocal[1] * norm[2] + qlocal[2] * tau1[2] + qlocal[3] * tau2[2];
}

// Rotations of the wave equation object.
GKYL_CU_DH static inline void
sr_ultra_rel_euler_rot_to_local(
  const struct gkyl_wv_eqn *eqn, const double *tau1, const double *tau2, const double *norm,
  const double *GKYL_RESTRICT qglobal, double *GKYL_RESTRICT qlocal
)
{
  sr_ultra_rel_euler_frame_rot_to_local(tau1, tau2, norm, qglobal, qlocal);
}

GKYL_CU_DH static inline void
sr_ultra_rel_euler_rot_to_global(
  const struct gkyl_wv_eqn *eqn, const double *tau1, const double *tau2, const double *norm,
  const double *GKYL_RESTRICT qlocal, double *GKYL_RESTRICT qglobal
)
{
  sr_ultra_rel_euler_frame_rot_to_global(tau1, tau2, norm, qlocal, qglobal);
}

// Reflecting wall (in the local frame): the normal momentum changes sign.
GKYL_CU_DH static void
sr_ultra_rel_euler_wall(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, double t, int nc,
  const double *skin, double *GKYL_RESTRICT ghost, void *ctx
)
{
  ghost[0] = skin[0];
  ghost[1] = -skin[1];
  ghost[2] = skin[2];
  ghost[3] = skin[3];
}

// No-slip wall: all momentum components change sign.
GKYL_CU_DH static void
sr_ultra_rel_euler_no_slip(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, double t, int nc,
  const double *skin, double *GKYL_RESTRICT ghost, void *ctx
)
{
  ghost[0] = skin[0];
  ghost[1] = -skin[1];
  ghost[2] = -skin[2];
  ghost[3] = -skin[3];
}

// Parts of a vector in the characteristic fields of a state and the speeds of the fields
// (wv_char_parts_t), from one evaluation of the eigensystem.
GKYL_CU_DH static inline void
sr_ultra_rel_euler_char_parts(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  const double *qstate, const double *vlocal, double *parts, double *speeds
)
{
  const struct wv_sr_ultra_rel_euler *wv = container_of(eqn, struct wv_sr_ultra_rel_euler, eqn);
  struct sr_ultra_rel_euler_eig eig;
  sr_ultra_rel_euler_eig_state(wv->gas_gamma, qstate, &eig);
  double amp[4], unit[4];
  sr_ultra_rel_euler_char_amp(&eig, vlocal, amp);
  for (int p = 0; p < 4; ++p) {
    for (int m = 0; m < 4; ++m) {
      unit[m] = 0.0;
    }
    unit[p] = amp[p];
    sr_ultra_rel_euler_char_recomp(&eig, unit, &parts[p * 4]);
  }
  sr_ultra_rel_euler_char_speeds(&eig, speeds);
}
