#pragma once

// Special relativistic ideal MHD (c = 1) in the frame of a face (x along the normal): primitive
// recovery, fluxes, characteristic structure and Riemann solvers, shared by the finite-volume
// equation object (wv_sr_mhd) and the DG updaters. The state is
// [D, S_n, S_1, S_2, tau, B_n, B_1, B_2, psi] (gkyl_wv_sr_mhd.h), the primitive variables the
// rest-frame density rho, Theta = p/rho, the spatial four-velocity u = W v and B. The equation of
// state is that of SR Euler (struct sr_euler_eos). The functions are static inline and GKYL_CU_DH.
//
// Unlike Newtonian MHD (gkyl_mhd_frame.h), tau does not hold psi^2/2: with S = (rho h W^2 + B^2) v
// - (v.B) B the change of B by the GLM terms moves the gas through S as well as tau, and no
// conservative energy flux removes that coupling except at v = 0 (at W ~ 2 the pressure is as
// sensitive to the cleaning with psi^2/2 in tau as without, and the low-beta tests fail earlier).
// The energy equation is that of Dedner et al. (2002), unchanged by the cleaning.
//
// Notation of the characteristic structure (Anton et al., ApJS 188, 1 (2010)): u^mu = W (1, v),
// b^mu = (W B.v, B/W + W (B.v) v) the comoving field, E = rho h + b^2, and for a wave of speed
// lambda in x the covector phi = (-lambda, 1, 0, 0), a = u.phi = W (v_x - lambda),
// B = b.phi = (B_x + b^0 a)/W and G = phi.phi = 1 - lambda^2 (signature -+++).

#include <float.h>
#include <math.h>

#include <gkyl_mhd_frame.h>
#include <gkyl_wv_mhd.h>
#include <gkyl_wv_sr_euler_priv.h>
#include <gkyl_wv_sr_mhd.h>

#define GKYL_SR_MHD_FRAME_NUM_EQN 9
#define GKYL_SR_MHD_FRAME_NUM_MHD_WAVES 7
// Maximum number of iterations of the root finders.
#define GKYL_SR_MHD_FRAME_MAX_ITER 100

// Primitive variables of a state, with the derived quantities of the fluxes and of the
// characteristic structure.
struct gkyl_sr_mhd_prim {
  double rho; // Rest-frame mass density.
  double theta; // p/rho.
  double eps; // Specific internal energy.
  double h; // Specific enthalpy.
  double cs2; // Sound speed squared.
  double w; // Lorentz factor.
  double u[3]; // Spatial four-velocity (frame components).
  double v[3]; // Velocity.
  double b0; // b^0 = W B.v.
  double b[3]; // Spatial components of b^mu.
  double b2; // b^mu b_mu.
  int corrected; // Whether the recovery moved the state to the admissible set.
};

/**
 * Set the comoving magnetic field of primitive variables from the lab-frame field (the velocity
 * must be set).
 *
 * @param B Lab-frame magnetic field.
 * @param p Primitive variables, on output with b0, b and b2.
 */
GKYL_CU_DH static inline void
gkyl_sr_mhd_prim_set_field(const double *B, struct gkyl_sr_mhd_prim *p)
{
  double bv = B[0] * p->v[0] + B[1] * p->v[1] + B[2] * p->v[2];
  double winv = 1.0 / p->w;
  p->b0 = p->w * bv;
  for (int i = 0; i < 3; ++i) {
    p->b[i] = B[i] * winv + p->b0 * p->v[i];
  }
  p->b2 = (B[0] * B[0] + B[1] * B[1] + B[2] * B[2]) * winv * winv + bv * bv;
}

/**
 * Primitive variables from rho, Theta, the spatial four-velocity and the field.
 *
 * @param eos Equation of state.
 * @param rho Rest-frame mass density.
 * @param theta Theta.
 * @param u Spatial four-velocity.
 * @param B Lab-frame magnetic field.
 * @param p On output, the primitive variables.
 */
GKYL_CU_DH static inline void
gkyl_sr_mhd_prim_init(
  const struct sr_euler_eos *eos, double rho, double theta, const double *u, const double *B,
  struct gkyl_sr_mhd_prim *p
)
{
  double hm1, dh;
  sr_euler_eos_hm1_dh(eos, theta, &hm1, &dh);
  p->rho = rho;
  p->theta = theta;
  p->h = 1.0 + hm1;
  p->eps = hm1 - theta;
  p->cs2 = sr_euler_cs2(theta, p->h, dh);
  p->w = sqrt(1.0 + u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
  for (int i = 0; i < 3; ++i) {
    p->u[i] = u[i];
    p->v[i] = u[i] / p->w;
  }
  p->corrected = 0;
  gkyl_sr_mhd_prim_set_field(B, p);
}

/**
 * D, S and tau of primitive variables (tau written without the rest-mass cancellation).
 *
 * @param p Primitive variables.
 * @param B Lab-frame magnetic field.
 * @param q On output, [D, S_n, S_1, S_2, tau].
 */
GKYL_CU_DH static inline void
gkyl_sr_mhd_frame_cons5(const struct gkyl_sr_mhd_prim *p, const double *B, double *q)
{
  double w = p->w;
  double u2 = p->u[0] * p->u[0] + p->u[1] * p->u[1] + p->u[2] * p->u[2];
  double D = p->rho * w, wt = p->rho * p->h + p->b2;
  q[0] = D;
  for (int i = 0; i < 3; ++i) {
    q[1 + i] = wt * w * p->u[i] - p->b0 * p->b[i];
  }
  double bb = B[0] * B[0] + B[1] * B[1] + B[2] * B[2];
  q[4] = D * (p->eps * w + p->theta * u2 / w + u2 / (1.0 + w)) + bb - 0.5 * p->b2;
}

/**
 * Conserved state of primitive variables.
 *
 * @param p Primitive variables.
 * @param B Lab-frame magnetic field.
 * @param psi Correction potential.
 * @param q On output, the state.
 */
GKYL_CU_DH static inline void
gkyl_sr_mhd_frame_cons(const struct gkyl_sr_mhd_prim *p, const double *B, double psi, double *q)
{
  gkyl_sr_mhd_frame_cons5(p, B, q);
  q[5] = B[0];
  q[6] = B[1];
  q[7] = B[2];
  q[8] = psi;
}

// Normalized conserved variables of the primitive recovery of Kastaun, Kalinani & Ciolfi,
// PRD 103, 023018 (2021): q = tau/D, r = S/D, b = B/sqrt(D).
struct gkyl_sr_mhd_c2p {
  const struct sr_euler_eos *eos; // Equation of state.
  double q; // tau/D.
  double r2; // |r|^2.
  double b2; // |b|^2.
  double rb; // r.b.
  double v0sq; // Bound of |v|^2 of a physical state.
};

/**
 * Auxiliary function (which = 0), mu sqrt(1 + rbar^2) - 1, whose root bounds that of the master
 * function, or master function (which = 1) of the recovery, of mu = 1/(h W). On output, eps_raw is
 * the specific internal energy before it is limited to eps >= 0 (master function only).
 *
 * @param c Normalized conserved variables.
 * @param which 0 for the auxiliary function, 1 for the master function.
 * @param mu Argument.
 * @param eps_raw On output (master function), the unlimited specific internal energy.
 * @return Value of the function.
 */
GKYL_CU_DH static inline double
gkyl_sr_mhd_c2p_func(const struct gkyl_sr_mhd_c2p *c, int which, double mu, double *eps_raw)
{
  double chi = 1.0 / (1.0 + mu * c->b2);
  double rbar2 = c->r2 * chi * chi + mu * chi * (1.0 + chi) * c->rb * c->rb;
  if (which == 0) {
    return mu * sqrt(1.0 + rbar2) - 1.0;
  }
  double qbar = c->q - 0.5 * c->b2 - 0.5 * mu * mu * chi * chi * (c->b2 * c->r2 - c->rb * c->rb);
  double vsq = fmin(mu * mu * rbar2, c->v0sq);
  double w = 1.0 / sqrt(1.0 - vsq);
  double eps = w * (qbar - mu * rbar2) + vsq * w * w / (1.0 + w);
  *eps_raw = eps;
  eps = fmax(eps, 0.0);
  double th = sr_euler_eos_theta_of_eps(c->eos, eps);
  double a = th / (1.0 + eps);
  double nu_a = (1.0 + a) * (1.0 + eps) / w;
  double nu_b = (1.0 + a) * (1.0 + qbar - mu * rbar2);
  double nu = fmax(nu_a, nu_b);
  return mu - 1.0 / (nu + rbar2 * mu);
}

/**
 * Root of a function of the recovery in [lo, hi] (Brent's method, to round-off), with fa = f(lo) and
 * fb = f(hi) of opposite signs.
 *
 * @param c Normalized conserved variables.
 * @param which Function (see gkyl_sr_mhd_c2p_func).
 * @param a Lower end of the bracket.
 * @param b Upper end of the bracket.
 * @param fa f(a).
 * @param fb f(b).
 * @return The root.
 */
GKYL_CU_DH static inline double
gkyl_sr_mhd_c2p_root(
  const struct gkyl_sr_mhd_c2p *c, int which, double a, double b, double fa, double fb
)
{
  double eps_raw;
  if (fa == 0.0) {
    return a;
  }
  if (fb == 0.0) {
    return b;
  }
  double cc = a, fc = fa, d = b - a, e = d;
  for (int it = 0; it < GKYL_SR_MHD_FRAME_MAX_ITER; ++it) {
    if ((fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0)) {
      cc = a;
      fc = fa;
      d = e = b - a;
    }
    if (fabs(fc) < fabs(fb)) {
      a = b;
      b = cc;
      cc = a;
      fa = fb;
      fb = fc;
      fc = fa;
    }
    double tol = 2.0 * DBL_EPSILON * fabs(b);
    double xm = 0.5 * (cc - b);
    if (fabs(xm) <= tol || fb == 0.0) {
      return b;
    }
    if (fabs(e) >= tol && fabs(fa) > fabs(fb)) {
      double s = fb / fa, p, q;
      if (a == cc) {
        p = 2.0 * xm * s;
        q = 1.0 - s;
      } else {
        double qq = fa / fc, r = fb / fc;
        p = s * (2.0 * xm * qq * (qq - r) - (b - a) * (r - 1.0));
        q = (qq - 1.0) * (r - 1.0) * (s - 1.0);
      }
      if (p > 0.0) {
        q = -q;
      } else {
        p = -p;
      }
      if (2.0 * p < fmin(3.0 * xm * q - fabs(tol * q), fabs(e * q))) {
        e = d;
        d = p / q;
      } else {
        d = xm;
        e = d;
      }
    } else {
      d = xm;
      e = d;
    }
    a = b;
    fa = fb;
    b += fabs(d) > tol ? d : (xm > 0.0 ? tol : -tol);
    fb = gkyl_sr_mhd_c2p_func(c, which, b, &eps_raw);
  }
  return b;
}

/**
 * Primitive variables of a state by the recovery of Kastaun, Kalinani & Ciolfi (2021): the root of
 * the master function of mu = 1/(h W) in [0, mu+], mu+ the root of the auxiliary function in
 * (0, 1], exists and is unique for every state with D > 0; the specific internal energy and the
 * velocity are limited to their physical ranges inside the master function, so that a state outside
 * the admissible set is mapped to a nearby admissible one (flagged by corrected). A state with
 * D <= 0 (or not finite) gives a cold fluid at rest of density DBL_MIN, also flagged.
 *
 * @param eos Equation of state.
 * @param q Conserved state.
 * @param p On output, the primitive variables.
 */
GKYL_CU_DH static inline void
gkyl_sr_mhd_frame_prim(const struct sr_euler_eos *eos, const double *q, struct gkyl_sr_mhd_prim *p)
{
  const double *B = &q[5];
  double D = q[0];
  if (!(D > 0.0) || !isfinite(q[1] + q[2] + q[3] + q[4] + B[0] + B[1] + B[2])) {
    double u0[3] = {0.0, 0.0, 0.0}, B0[3] = {0.0, 0.0, 0.0};
    gkyl_sr_mhd_prim_init(eos, DBL_MIN, 0.0, u0, isfinite(B[0] + B[1] + B[2]) ? B : B0, p);
    p->corrected = 1;
    return;
  }
  double dinv = 1.0 / D, sdinv = sqrt(dinv);
  double r[3] = {q[1] * dinv, q[2] * dinv, q[3] * dinv};
  double bv[3] = {B[0] * sdinv, B[1] * sdinv, B[2] * sdinv};
  struct gkyl_sr_mhd_c2p c = {.eos = eos};
  c.q = q[4] * dinv;
  c.r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
  c.b2 = bv[0] * bv[0] + bv[1] * bv[1] + bv[2] * bv[2];
  c.rb = r[0] * bv[0] + r[1] * bv[1] + r[2] * bv[2];
  c.v0sq = c.r2 / (1.0 + c.r2);

  double eps_raw;
  double fa1 = gkyl_sr_mhd_c2p_func(&c, 0, 1.0, &eps_raw);
  double mup = fa1 > 0.0 ? gkyl_sr_mhd_c2p_root(&c, 0, 0.0, 1.0, -1.0, fa1) : 1.0;
  double f0 = gkyl_sr_mhd_c2p_func(&c, 1, 0.0, &eps_raw);
  double fp = gkyl_sr_mhd_c2p_func(&c, 1, mup, &eps_raw);
  double mu = fp > 0.0 ? gkyl_sr_mhd_c2p_root(&c, 1, 0.0, mup, f0, fp) : mup;

  // Primitive variables at the root.
  double chi = 1.0 / (1.0 + mu * c.b2);
  double rbar2 = c.r2 * chi * chi + mu * chi * (1.0 + chi) * c.rb * c.rb;
  double qbar = c.q - 0.5 * c.b2 - 0.5 * mu * mu * chi * chi * (c.b2 * c.r2 - c.rb * c.rb);
  double vsq_raw = mu * mu * rbar2;
  double vsq = fmin(vsq_raw, c.v0sq);
  double w = 1.0 / sqrt(1.0 - vsq);
  double t1 = w * qbar, t2 = w * mu * rbar2, t3 = vsq * w * w / (1.0 + w);
  eps_raw = t1 - t2 + t3;
  double eps = fmax(eps_raw, 0.0);
  int corrected = eps_raw < -8.0 * DBL_EPSILON * (fabs(t1) + t2 + t3 + 1.0) ||
                  vsq_raw > c.v0sq * (1.0 + 8.0 * DBL_EPSILON);
  double vfac = mu * chi, vb = mu * c.rb * sdinv;
  double v[3];
  for (int i = 0; i < 3; ++i) {
    v[i] = vfac * (r[i] + vb * B[i]);
  }
  double vn2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
  double sc = vn2 > vsq && vn2 > 0.0 ? sqrt(vsq / vn2) : 1.0;
  double u[3];
  for (int i = 0; i < 3; ++i) {
    u[i] = w * sc * v[i];
  }
  gkyl_sr_mhd_prim_init(eos, D / w, sr_euler_eos_theta_of_eps(eos, eps), u, B, p);
  p->corrected = corrected;
}

/**
 * Flux in the x direction (the normal of the frame).
 *
 * @param ch Speed of the GLM correction (0 without GLM).
 * @param q Conserved state.
 * @param p Primitive variables of q.
 * @param flux On output, the flux.
 */
GKYL_CU_DH static inline void
gkyl_sr_mhd_frame_flux(double ch, const double *q, const struct gkyl_sr_mhd_prim *p, double *flux)
{
  double vn = p->v[0], winv = 1.0 / p->w;
  double ptot = p->rho * p->theta + 0.5 * p->b2;
  double bn = q[5] * winv;
  flux[0] = q[0] * vn;
  flux[1] = q[1] * vn + ptot - p->b[0] * bn;
  flux[2] = q[2] * vn - p->b[1] * bn;
  flux[3] = q[3] * vn - p->b[2] * bn;
  flux[4] = (q[4] + ptot) * vn - p->b0 * bn;
  flux[5] = ch * q[8];
  flux[6] = vn * q[6] - p->v[1] * q[5];
  flux[7] = vn * q[7] - p->v[2] * q[5];
  flux[8] = ch * q[5];
}

// Geometry of a face of a spacetime (gkyl_wave_cell_geom, general relativistic MHD): a wave of
// speed s in the frame of the face crosses the face at lenr s - shift, and the flux of a state
// through the face is lenr F - shift q for every component (the induction equation without the
// term beta^i div B, see gkyl_wv_gr_mhd.h), so that the waves of the frame are those of flat space,
// the divergence waves at -+c_h included, which cross the face at -+lenr c_h - shift. In flat space
// lenr = 1 and the shift is zero (gkyl_sr_mhd_frame_face_flat).
struct gkyl_sr_mhd_face {
  double lenr; // Lapse times the length of the covector of the face.
  double shift; // Shift through the face, in the units of lenr.
};

/**
 * The face of flat space: lenr = 1, no shift.
 *
 * @return The face.
 */
GKYL_CU_DH static inline struct gkyl_sr_mhd_face
gkyl_sr_mhd_frame_face_flat(void)
{
  return (struct gkyl_sr_mhd_face){.lenr = 1.0, .shift = 0.0};
}

/**
 * Flux of a state through a face, lenr F - shift q (F in flat space).
 *
 * @param face Geometry of the face.
 * @param ch Speed of the GLM correction (0 without GLM).
 * @param q Conserved state.
 * @param p Primitive variables of q.
 * @param flux On output, the flux.
 */
GKYL_CU_DH static inline void
gkyl_sr_mhd_frame_face_flux(
  const struct gkyl_sr_mhd_face *face, double ch, const double *q, const struct gkyl_sr_mhd_prim *p,
  double *flux
)
{
  gkyl_sr_mhd_frame_flux(ch, q, p, flux);
  double lenr = face->lenr, sn = face->shift;
  if (lenr != 1.0 || sn != 0.0) {
    for (int i = 0; i < 9; ++i) {
      flux[i] = lenr * flux[i] - sn * q[i];
    }
  }
}

/**
 * Bound of the largest characteristic speed in any direction: the fast speed is at most the
 * hydrodynamic speed with the sound speed replaced by a, a^2 = c_s^2 + c_a^2 - c_s^2 c_a^2,
 * c_a^2 = b^2/(rho h + b^2) (Leismann et al. 2005), whose largest value over the directions is
 * (|v| + a)/(1 + |v| a).
 *
 * @param p Primitive variables.
 * @return The bound.
 */
GKYL_CU_DH static inline double
gkyl_sr_mhd_frame_speed_bound(const struct gkyl_sr_mhd_prim *p)
{
  double ca2 = p->b2 / (p->rho * p->h + p->b2);
  double a2 = p->cs2 + ca2 - p->cs2 * ca2;
  double a = sqrt(fmin(fmax(a2, 0.0), 1.0));
  double v = sqrt(p->v[0] * p->v[0] + p->v[1] * p->v[1] + p->v[2] * p->v[2]);
  return fmin((v + a) / (1.0 + v * a), 1.0);
}

/**
 * Sound speed squared of the characteristic structure, kept in (0, 1) (a cold state has c_s = 0).
 *
 * @param p Primitive variables.
 * @return c_s^2.
 */
GKYL_CU_DH static inline double
gkyl_sr_mhd_frame_cs2(const struct gkyl_sr_mhd_prim *p)
{
  return fmin(fmax(p->cs2, 1.0e-12), 1.0 - 1.0e-12);
}

/**
 * Coefficients (ascending) of the polynomial of the magnetosonic speeds, Eq. (35) of Anton et al.:
 * N4 = rho h (1/c_s^2 - 1) a^4 - (rho h + b^2/c_s^2) a^2 G + B^2 G. Its four roots are real and in
 * [-1, 1]; its leading coefficient is positive.
 *
 * @param p Primitive variables.
 * @param c On output, the 5 coefficients.
 */
GKYL_CU_DH static inline void
gkyl_sr_mhd_frame_quartic(const struct gkyl_sr_mhd_prim *p, double *c)
{
  double c2 = gkyl_sr_mhd_frame_cs2(p);
  double w2 = p->w * p->w, vx = p->v[0], rh = p->rho * p->h;
  double a4c = rh * (1.0 / c2 - 1.0), bq = rh + p->b2 / c2;
  // a^2 = a0 + a1 lambda + a2 lambda^2.
  double a0 = w2 * vx * vx, a1 = -2.0 * w2 * vx, a2 = w2;
  double a4[5] = {a0 * a0, 2.0 * a0 * a1, a1 * a1 + 2.0 * a0 * a2, 2.0 * a1 * a2, a2 * a2};
  double ag[5] = {a0, a1, a2 - a0, -a1, -a2};
  // B^2 G, B = b^x - b^0 lambda.
  double bx = p->b[0], b0 = p->b0;
  double s0 = bx * bx, s1 = -2.0 * bx * b0, s2 = b0 * b0;
  double bg[5] = {s0, s1, s2 - s0, -s1, -s2};
  for (int k = 0; k < 5; ++k) {
    c[k] = a4c * a4[k] - bq * ag[k] + bg[k];
  }
}

/**
 * Value and derivative of a quartic.
 *
 * @param c Coefficients (ascending).
 * @param x Argument.
 * @param dp On output, the derivative.
 * @return The value.
 */
GKYL_CU_DH static inline double
gkyl_sr_mhd_frame_poly4(const double *c, double x, double *dp)
{
  double p = c[4], d = 0.0;
  for (int k = 3; k >= 0; --k) {
    d = d * x + p;
    p = p * x + c[k];
  }
  *dp = d;
  return p;
}

/**
 * Largest (sgn = 1) or smallest (sgn = -1) root of the magnetosonic polynomial, by Newton from
 * sgn: the polynomial has only real roots, so the iterates move monotonically to the outermost
 * root, of any multiplicity.
 *
 * @param c Coefficients of the polynomial.
 * @param sgn 1 or -1.
 * @return The root.
 */
GKYL_CU_DH static inline double
gkyl_sr_mhd_frame_outer_root(const double *c, double sgn)
{
  double x = sgn;
  for (int it = 0; it < 2 * GKYL_SR_MHD_FRAME_MAX_ITER; ++it) {
    double d, p = gkyl_sr_mhd_frame_poly4(c, x, &d);
    if (!(p > 0.0) || !(sgn * d > 0.0)) {
      break;
    }
    double st = p / d;
    x -= st;
    if (fabs(st) <= 2.0 * DBL_EPSILON * fmax(1.0, fabs(x))) {
      break;
    }
  }
  return x;
}

/**
 * Alfven speeds, Eq. (38) of Anton et al.: lambda_a,+- = (b^x +- sqrt(E) u^x)/(b^0 +- sqrt(E) W)
 * (the denominators are positive), in increasing order.
 *
 * @param p Primitive variables.
 * @param lam On output, [lambda_a^-, lambda_a^+].
 * @return The sign of the class of lambda_a^+: 1 if it is lambda_a,+, -1 otherwise.
 */
GKYL_CU_DH static inline double
gkyl_sr_mhd_frame_alfven(const struct gkyl_sr_mhd_prim *p, double *lam)
{
  double se = sqrt(p->rho * p->h + p->b2);
  double lp = (p->b[0] + se * p->u[0]) / (p->b0 + se * p->w);
  double lm = (p->b[0] - se * p->u[0]) / (p->b0 - se * p->w);
  lam[0] = fmin(lp, lm);
  lam[1] = fmax(lp, lm);
  return lp >= lm ? 1.0 : -1.0;
}

/**
 * Fast magnetosonic speeds in x.
 *
 * @param p Primitive variables.
 * @param lm On output, the left-going fast speed.
 * @param lp On output, the right-going fast speed.
 */
GKYL_CU_DH static inline void
gkyl_sr_mhd_frame_fast_speeds(const struct gkyl_sr_mhd_prim *p, double *lm, double *lp)
{
  double c[5], la[2];
  gkyl_sr_mhd_frame_quartic(p, c);
  gkyl_sr_mhd_frame_alfven(p, la);
  *lm = fmax(fmin(gkyl_sr_mhd_frame_outer_root(c, -1.0), la[0]), -1.0);
  *lp = fmin(fmax(gkyl_sr_mhd_frame_outer_root(c, 1.0), la[1]), 1.0);
}

/**
 * The seven characteristic speeds in x in increasing order: fast-, Alfven-, slow-, entropy, slow+,
 * Alfven+, fast+. The fast speeds are the outer roots of the magnetosonic polynomial, the slow
 * speeds the roots of the quadratic left after deflation (polished by guarded Newton steps); the
 * slow speeds are kept between the Alfven speeds and v_x, the fast ones outside the Alfven speeds.
 * At double roots the speeds are accurate to about the square root of round-off.
 *
 * @param p Primitive variables.
 * @param lam On output, the 7 speeds.
 * @return The sign of the class of lambda_a^+ (see gkyl_sr_mhd_frame_alfven).
 */
GKYL_CU_DH static inline double
gkyl_sr_mhd_frame_speeds(const struct gkyl_sr_mhd_prim *p, double *lam)
{
  double c[5], la[2];
  gkyl_sr_mhd_frame_quartic(p, c);
  double sig = gkyl_sr_mhd_frame_alfven(p, la);
  double vx = p->v[0];
  double lfm = gkyl_sr_mhd_frame_outer_root(c, -1.0), lfp = gkyl_sr_mhd_frame_outer_root(c, 1.0);
  // Deflate: c(x) = (x - lfp)(x - lfm)(q2 x^2 + q1 x + q0).
  double d3[4], d2[3];
  d3[3] = c[4];
  for (int k = 3; k >= 1; --k) {
    d3[k - 1] = c[k] + lfp * d3[k];
  }
  d2[2] = d3[3];
  for (int k = 2; k >= 1; --k) {
    d2[k - 1] = d3[k] + lfm * d2[k];
  }
  double q0 = d2[0], q1 = d2[1], q2 = d2[2];
  double sq = sqrt(fmax(q1 * q1 - 4.0 * q2 * q0, 0.0));
  double r1, r2;
  if (q1 >= 0.0) {
    double t = -q1 - sq;
    r1 = t / (2.0 * q2);
    r2 = t != 0.0 ? 2.0 * q0 / t : r1;
  } else {
    double t = -q1 + sq;
    r1 = 2.0 * q0 / t;
    r2 = t / (2.0 * q2);
  }
  double lsm = fmin(fmax(fmin(r1, r2), la[0]), vx);
  double lsp = fmax(fmin(fmax(r1, r2), la[1]), vx);
  // Polish the slow speeds with guarded Newton steps on the polynomial.
  double lo[2] = {la[0], vx}, hi[2] = {vx, la[1]}, ls[2] = {lsm, lsp};
  for (int j = 0; j < 2; ++j) {
    double x = ls[j], d, pv = gkyl_sr_mhd_frame_poly4(c, x, &d);
    for (int it = 0; it < 4 && d != 0.0; ++it) {
      double xn = x - pv / d;
      if (!(xn >= lo[j] && xn <= hi[j])) {
        break;
      }
      double dn, pn = gkyl_sr_mhd_frame_poly4(c, xn, &dn);
      if (!(fabs(pn) < fabs(pv))) {
        break;
      }
      x = xn;
      pv = pn;
      d = dn;
    }
    ls[j] = x;
  }
  lam[0] = fmax(fmin(lfm, la[0]), -1.0);
  lam[1] = la[0];
  lam[2] = ls[0];
  lam[3] = vx;
  lam[4] = ls[1];
  lam[5] = la[1];
  lam[6] = fmin(fmax(lfp, la[1]), 1.0);
  return sig;
}

/**
 * Linearized change of D, S, tau and B for a change of the primitive variables
 * dV = (drho, dp, dv_x, dv_y, dv_z, dB_x, dB_y, dB_z).
 *
 * @param eos Equation of state.
 * @param p Primitive variables.
 * @param B Lab-frame magnetic field.
 * @param dv Change of the primitive variables (8).
 * @param du On output, [dD, dS_n, dS_1, dS_2, dtau, dB_n, dB_1, dB_2].
 */
GKYL_CU_DH static inline void
gkyl_sr_mhd_frame_dcons(
  const struct sr_euler_eos *eos, const struct gkyl_sr_mhd_prim *p, const double *B,
  const double *dv, double *du
)
{
  double hm1, dhdt;
  sr_euler_eos_hm1_dh(eos, p->theta, &hm1, &dhdt);
  double w = p->w, rho = p->rho, h = p->h;
  const double *v = p->v, *dvel = &dv[2], *dB = &dv[5];
  double vdv = v[0] * dvel[0] + v[1] * dvel[1] + v[2] * dvel[2];
  double dw = w * w * w * vdv;
  double dth = (dv[1] - p->theta * dv[0]) / rho;
  double drh = dv[0] * h + rho * dhdt * dth;
  double dD = dv[0] * w + rho * dw;
  double bv = B[0] * v[0] + B[1] * v[1] + B[2] * v[2];
  double dbv =
    dB[0] * v[0] + dB[1] * v[1] + dB[2] * v[2] + B[0] * dvel[0] + B[1] * dvel[1] + B[2] * dvel[2];
  double db0 = dw * bv + w * dbv;
  double bb = B[0] * B[0] + B[1] * B[1] + B[2] * B[2];
  double dbb = 2.0 * (B[0] * dB[0] + B[1] * dB[1] + B[2] * dB[2]);
  double db2 = dbb / (w * w) - 2.0 * bb * dw / (w * w * w) + 2.0 * bv * dbv;
  double wt = rho * h + p->b2, dwt = drh + db2;
  double db[3];
  for (int i = 0; i < 3; ++i) {
    db[i] = dB[i] / w - B[i] * dw / (w * w) + db0 * v[i] + p->b0 * dvel[i];
  }
  du[0] = dD;
  for (int i = 0; i < 3; ++i) {
    du[1 + i] = (dwt * w * w + 2.0 * wt * w * dw) * v[i] + wt * w * w * dvel[i] - db0 * p->b[i] -
                p->b0 * db[i];
  }
  du[4] = dwt * w * w + 2.0 * wt * w * dw - dv[1] - 0.5 * db2 - 2.0 * p->b0 * db0 - dD;
  du[5] = dB[0];
  du[6] = dB[1];
  du[7] = dB[2];
}

// Characteristic structure of a state: the 7 MHD waves (B_n fixed) with their right eigenvectors in
// the conserved variables [D, S_n, S_1, S_2, tau, B_1, B_2], and the LU factors of the matrix of
// the eigenvectors (the left eigenvectors).
struct gkyl_sr_mhd_frame_eig {
  double lam[7]; // Speeds: fast-, Alfven-, slow-, entropy, slow+, Alfven+, fast+.
  double r[7][7]; // r[k] is the right eigenvector of wave k (normalized to a largest entry of 1).
  double lu[7][7]; // LU factors (with partial pivoting) of the matrix with columns r[k].
  int piv[7]; // Pivots of the factorization.
  double dbn[5]; // d(D, S_n, S_1, S_2, tau)/dB_n at fixed primitive variables.
};

/**
 * Minkowski product of two four-vectors (signature -+++).
 *
 * @param x Four-vector.
 * @param y Four-vector.
 * @return x.y.
 */
GKYL_CU_DH static inline double
gkyl_sr_mhd_frame_dot4(const double *x, const double *y)
{
  return -x[0] * y[0] + x[1] * y[1] + x[2] * y[2] + x[3] * y[3];
}

/**
 * The transverse four-vectors of a wave of speed lambda (Eqs. (58)-(67) and (75) of Anton et al.):
 * the direction of the Alfven eigenvector f_1 alpha_1 + f_2 alpha_2 and the unit vector of the
 * tangential comoving field b_t/|b_t|, both well defined at the degeneracies (f = 1/sqrt(2) where
 * g_1 = g_2 = 0).
 *
 * @param p Primitive variables.
 * @param B Lab-frame magnetic field.
 * @param lam Wave speed.
 * @param d4 On output, f_1 alpha_1 + f_2 alpha_2.
 * @param bt4 On output, b_t/|b_t|.
 */
GKYL_CU_DH static inline void
gkyl_sr_mhd_frame_transverse(
  const struct gkyl_sr_mhd_prim *p, const double *B, double lam, double *d4, double *bt4
)
{
  double w = p->w, vx = p->v[0], vy = p->v[1], vz = p->v[2];
  double om = 1.0 - lam * vx;
  double al1[4] = {w * vz, w * lam * vz, 0.0, w * om};
  double al2[4] = {-w * vy, -w * lam * vy, -w * om, 0.0};
  double g1 = (B[1] + lam * vy * B[0] / om) / w, g2 = (B[2] + lam * vz * B[0] / om) / w;
  double gn = sqrt(g1 * g1 + g2 * g2);
  double f1 = gn > 0.0 ? g1 / gn : M_SQRT1_2, f2 = gn > 0.0 ? g2 / gn : M_SQRT1_2;
  double a11 = gkyl_sr_mhd_frame_dot4(al1, al1), a12 = gkyl_sr_mhd_frame_dot4(al1, al2);
  double a22 = gkyl_sr_mhd_frame_dot4(al2, al2);
  double c1 = f1 * a12 + f2 * a22, c2 = -(f1 * a11 + f2 * a12);
  double den =
    sqrt((a11 * a22 - a12 * a12) * (f1 * f1 * a11 + 2.0 * f1 * f2 * a12 + f2 * f2 * a22));
  for (int m = 0; m < 4; ++m) {
    d4[m] = f1 * al1[m] + f2 * al2[m];
    bt4[m] = (c1 * al1[m] + c2 * al2[m]) / den;
  }
}

/**
 * Change of the primitive variables (drho, dp, dv, dB) of a change of the covariant variables
 * (du^mu, db^mu, dp) with drho = drho_coef dp (or drho = 1 for the entropy wave): dv =
 * (du - v du^0)/W and dB = u^0 db + b du^0 - u db^0 - b^0 du. dB_n is set to zero (the waves
 * of the MHD system do not change B_n).
 *
 * @param p Primitive variables.
 * @param du4 Change of u^mu.
 * @param db4 Change of b^mu.
 * @param dp Change of the pressure.
 * @param drho Change of the density.
 * @param dv On output, the change of the primitive variables (8).
 */
GKYL_CU_DH static inline void
gkyl_sr_mhd_frame_cov_to_prim(
  const struct gkyl_sr_mhd_prim *p, const double *du4, const double *db4, double dp, double drho,
  double *dv
)
{
  double u4[4] = {p->w, p->u[0], p->u[1], p->u[2]};
  double b4[4] = {p->b0, p->b[0], p->b[1], p->b[2]};
  dv[0] = drho;
  dv[1] = dp;
  for (int i = 0; i < 3; ++i) {
    dv[2 + i] = (du4[1 + i] - p->v[i] * du4[0]) / p->w;
    dv[5 + i] = u4[0] * db4[1 + i] + b4[1 + i] * du4[0] - u4[1 + i] * db4[0] - b4[0] * du4[1 + i];
  }
  dv[5] = 0.0;
}

/**
 * Characteristic structure of a state in x: the speeds of gkyl_sr_mhd_frame_speeds and the
 * renormalized right eigenvectors of Anton et al. (2010), regular at the degeneracies of type I
 * (B_n = 0), II (b_t = 0 for a wave) and II' (c_s^2 = b^2/E). The Alfven waves use Eq. (65). A
 * magnetosonic wave uses the scaling of Eqs. (71)-(75) (that of the wave that meets the Alfven wave
 * of its class at type II) or the scaling of Eqs. (76)-(79) (the other), the one whose denominator
 * is the larger in units of its terms; the two are the same vector up to a factor where both are
 * defined. The sign of B/a of a slow wave is sign(B_x) sign(a), of a fast wave that of B a. The
 * eigenvectors go to the conserved variables through the linearization of the state
 * (gkyl_sr_mhd_frame_dcons), and the matrix of the eigenvectors is factored for the amplitudes.
 *
 * @param eos Equation of state.
 * @param p Primitive variables.
 * @param B Lab-frame magnetic field (B_n = B[0]).
 * @param eig On output, the characteristic structure.
 */
GKYL_CU_DH static inline void
gkyl_sr_mhd_frame_eig_init(
  const struct sr_euler_eos *eos, const struct gkyl_sr_mhd_prim *p, const double *B,
  struct gkyl_sr_mhd_frame_eig *eig
)
{
  const double tau_deg = 1.0e-8; // Threshold of the degenerate cases (in units of the terms).
  double sig = gkyl_sr_mhd_frame_speeds(p, eig->lam);
  double w = p->w, rh = p->rho * p->h, c2 = gkyl_sr_mhd_frame_cs2(p);
  double b2 = p->b2, se = sqrt(rh + b2);
  double u4[4] = {w, p->u[0], p->u[1], p->u[2]};
  double b4[4] = {p->b0, p->b[0], p->b[1], p->b[2]};
  double drho_ms = 1.0 / (p->h * c2); // drho/dp at fixed entropy.
  double sbx = B[0] >= 0.0 ? 1.0 : -1.0;

  for (int k = 0; k < 7; ++k) {
    double dv[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double lam = eig->lam[k];
    if (k == 3) {
      dv[0] = 1.0; // Entropy wave: drho at fixed p, v and B.
    } else {
      double d4[4], bt4[4], du4[4], db4[4];
      gkyl_sr_mhd_frame_transverse(p, B, lam, d4, bt4);
      if (k == 1 || k == 5) {
        // Alfven wave of class s (B/a = -s sqrt(E)): Eq. (65).
        double s = k == 5 ? sig : -sig;
        double ba = -s * se;
        for (int m = 0; m < 4; ++m) {
          du4[m] = d4[m];
          db4[m] = ba * d4[m];
        }
        gkyl_sr_mhd_frame_cov_to_prim(p, du4, db4, 0.0, 0.0, dv);
      } else {
        double phi4[4] = {lam, 1.0, 0.0, 0.0};
        double a = w * (p->v[0] - lam), gg = fmax(1.0 - lam * lam, DBL_MIN), ga = gg + a * a;
        double bcc = (B[0] + p->b0 * a) / w;
        double mag = sqrt(fmax(rh + b2 / c2 - rh * (1.0 / c2 - 1.0) * a * a / gg, 0.0));
        double sba = (k == 2 || k == 4) ? (k == 2 ? sbx : -sbx) : (bcc * a >= 0.0 ? 1.0 : -1.0);
        double ba = sba * mag;
        double den = a * a - ga * c2, dd = rh * a * a - b2 * gg;
        double bt[4];
        for (int m = 0; m < 4; ++m) {
          bt[m] = b4[m] - bcc * (phi4[m] + a * u4[m]) / ga;
        }
        double btn = sqrt(fmax(gkyl_sr_mhd_frame_dot4(bt, bt), 0.0));
        double x = den / (ga * c2), y = btn / se, scl = rh * a * a + b2 * gg;
        double z = scl > 0.0 ? dd / scl : 0.0;
        int closer;
        if (y > tau_deg) {
          closer = fabs(x) >= y;
        } else if (fabs(x) > tau_deg || fabs(z) > tau_deg) {
          closer = fabs(x) >= fabs(z);
        } else {
          closer = k == 2 || k == 4; // Type II': the slow waves take the scaling of Eq. (71).
        }
        double cc, ce, cbt, cu, clb;
        if (closer) {
          cc = den != 0.0 ? -ga * c2 * btn / den : 0.0;
          ce = -a * cc / (rh * c2 * ga);
          cbt = -ba / rh;
          cu = -ba * cc / rh;
          clb = -(1.0 + a * a / gg);
        } else {
          double t = dd != 0.0 ? -gg * btn / dd : 0.0;
          cc = -1.0;
          ce = a / (rh * c2 * ga);
          cbt = t * ba / rh;
          cu = ba / rh;
          clb = t * (1.0 + a * a / gg);
        }
        for (int m = 0; m < 4; ++m) {
          du4[m] = ce * (phi4[m] + a * u4[m]) + cbt * bt4[m];
          db4[m] = cu * u4[m] + clb * bt4[m];
        }
        gkyl_sr_mhd_frame_cov_to_prim(p, du4, db4, cc, drho_ms * cc, dv);
      }
    }
    double du[8];
    gkyl_sr_mhd_frame_dcons(eos, p, B, dv, du);
    double rk[7] = {du[0], du[1], du[2], du[3], du[4], du[6], du[7]};
    double nrm = 0.0;
    for (int i = 0; i < 7; ++i) {
      nrm = fmax(nrm, fabs(rk[i]));
    }
    nrm = nrm > 0.0 ? 1.0 / nrm : 1.0;
    for (int i = 0; i < 7; ++i) {
      eig->r[k][i] = rk[i] * nrm;
    }
  }

  // B_n changes D, S and tau at fixed primitive variables.
  double dvn[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0}, dun[8];
  gkyl_sr_mhd_frame_dcons(eos, p, B, dvn, dun);
  for (int i = 0; i < 5; ++i) {
    eig->dbn[i] = dun[i];
  }

  // LU factors with partial pivoting of the matrix A[i][k] = r[k][i].
  for (int i = 0; i < 7; ++i) {
    for (int k = 0; k < 7; ++k) {
      eig->lu[i][k] = eig->r[k][i];
    }
  }
  for (int j = 0; j < 7; ++j) {
    int pv = j;
    for (int i = j + 1; i < 7; ++i) {
      pv = fabs(eig->lu[i][j]) > fabs(eig->lu[pv][j]) ? i : pv;
    }
    eig->piv[j] = pv;
    if (pv != j) {
      for (int k = 0; k < 7; ++k) {
        double t = eig->lu[j][k];
        eig->lu[j][k] = eig->lu[pv][k];
        eig->lu[pv][k] = t;
      }
    }
    double piv = eig->lu[j][j];
    double pinv = piv != 0.0 ? 1.0 / piv : 0.0;
    for (int i = j + 1; i < 7; ++i) {
      double l = eig->lu[i][j] * pinv;
      eig->lu[i][j] = l;
      for (int k = j + 1; k < 7; ++k) {
        eig->lu[i][k] -= l * eig->lu[j][k];
      }
    }
  }
}

/**
 * Amplitudes of the 7 MHD waves of a jump of [D, S_n, S_1, S_2, tau, B_1, B_2] (the solution of
 * R amp = du with the factors of gkyl_sr_mhd_frame_eig_init).
 *
 * @param eig Characteristic structure.
 * @param du Jump (7 components).
 * @param amp On output, the 7 amplitudes.
 */
GKYL_CU_DH static inline void
gkyl_sr_mhd_frame_mhd_amp(const struct gkyl_sr_mhd_frame_eig *eig, const double *du, double *amp)
{
  double y[7];
  for (int i = 0; i < 7; ++i) {
    y[i] = du[i];
  }
  // The factorization swaps whole rows (the stored multipliers too): permute, then substitute.
  for (int j = 0; j < 7; ++j) {
    int pv = eig->piv[j];
    if (pv != j) {
      double t = y[j];
      y[j] = y[pv];
      y[pv] = t;
    }
  }
  for (int j = 0; j < 7; ++j) {
    for (int i = j + 1; i < 7; ++i) {
      y[i] -= eig->lu[i][j] * y[j];
    }
  }
  for (int i = 6; i >= 0; --i) {
    double s = y[i];
    for (int k = i + 1; k < 7; ++k) {
      s -= eig->lu[i][k] * amp[k];
    }
    amp[i] = eig->lu[i][i] != 0.0 ? s / eig->lu[i][i] : 0.0;
  }
}

/**
 * Speeds of the 9 characteristic waves: the divergence wave -c_h (GLM) or 0, the 7 MHD waves, and
 * the divergence wave c_h (GLM) or 0.
 *
 * @param divb Divergence scheme (GLM or none).
 * @param ch Speed of the GLM correction.
 * @param eig Characteristic structure.
 * @param s On output, the 9 speeds.
 */
GKYL_CU_DH static inline void
gkyl_sr_mhd_frame_char_speeds(
  enum gkyl_wv_mhd_div_constraint divb, double ch, const struct gkyl_sr_mhd_frame_eig *eig,
  double *s
)
{
  for (int k = 0; k < 7; ++k) {
    s[1 + k] = eig->lam[k];
  }
  s[0] = divb == GKYL_MHD_DIVB_GLM ? -ch : 0.0;
  s[8] = divb == GKYL_MHD_DIVB_GLM ? ch : 0.0;
}

/**
 * Amplitudes of the 9 characteristic waves of a jump at a state (in the order of
 * gkyl_sr_mhd_frame_char_speeds). The waves of the normal field carry the jumps of B_n and psi with
 * the change of D, S and tau of B_n at fixed primitive variables; with GLM they are the waves
 * (dB_n, dpsi) = (1, -1) and (1, 1) of the linear (B_n, psi) problem, otherwise dpsi and dB_n.
 * gkyl_sr_mhd_frame_char_recomp is the inverse.
 *
 * @param divb Divergence scheme.
 * @param eig Characteristic structure at the state.
 * @param dq Jump of the state (9 components).
 * @param amp On output, the 9 amplitudes.
 */
GKYL_CU_DH static inline void
gkyl_sr_mhd_frame_char_amp(
  enum gkyl_wv_mhd_div_constraint divb, const struct gkyl_sr_mhd_frame_eig *eig, const double *dq,
  double *amp
)
{
  double dbn = dq[5];
  double du[7] = {
    dq[0] - eig->dbn[0] * dbn,
    dq[1] - eig->dbn[1] * dbn,
    dq[2] - eig->dbn[2] * dbn,
    dq[3] - eig->dbn[3] * dbn,
    dq[4] - eig->dbn[4] * dbn,
    dq[6],
    dq[7]
  };
  gkyl_sr_mhd_frame_mhd_amp(eig, du, &amp[1]);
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
 * gkyl_sr_mhd_frame_char_amp).
 *
 * @param divb Divergence scheme.
 * @param eig Characteristic structure at the state.
 * @param amp Amplitudes (9).
 * @param dq On output, the jump of the state.
 */
GKYL_CU_DH static inline void
gkyl_sr_mhd_frame_char_recomp(
  enum gkyl_wv_mhd_div_constraint divb, const struct gkyl_sr_mhd_frame_eig *eig, const double *amp,
  double *dq
)
{
  double du[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  for (int k = 0; k < 7; ++k) {
    for (int i = 0; i < 7; ++i) {
      du[i] += amp[1 + k] * eig->r[k][i];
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
  for (int i = 0; i < 5; ++i) {
    dq[i] = du[i] + eig->dbn[i] * dbn;
  }
  dq[5] = dbn;
  dq[6] = du[5];
  dq[7] = du[6];
  dq[8] = dpsi;
}

/**
 * Decoupled states of the Riemann problem: the two states with B_n and psi set to their middle
 * values at fixed primitive variables (rho, p, v, B_t). With GLM the middle values are those of the
 * linear (B_n, psi) problem, B_n* = (B_n,l + B_n,r)/2 - (psi_r - psi_l)/2 and
 * psi* = (psi_l + psi_r)/2 - (B_n,r - B_n,l)/2 (the same through a face of a spacetime);
 * without cleaning B_n* is the average of B_n and psi* is psi_r. The change of D, S and tau is the
 * difference of the states of the primitive variables with the two fields, so that the decoupled
 * state of a state with B_n* = B_n is the state itself.
 *
 * @param divb Divergence scheme.
 * @param ql Left state.
 * @param qr Right state.
 * @param pl Primitive variables of ql.
 * @param pr Primitive variables of qr.
 * @param qls On output, the decoupled left state.
 * @param qrs On output, the decoupled right state.
 * @param pls On output, the primitive variables of qls.
 * @param prs On output, the primitive variables of qrs.
 */
GKYL_CU_DH static inline void
gkyl_sr_mhd_frame_div_states(
  enum gkyl_wv_mhd_div_constraint divb, const double *ql, const double *qr,
  const struct gkyl_sr_mhd_prim *pl, const struct gkyl_sr_mhd_prim *pr, double *qls, double *qrs,
  struct gkyl_sr_mhd_prim *pls, struct gkyl_sr_mhd_prim *prs
)
{
  double bn = 0.5 * (ql[5] + qr[5]);
  double psi = qr[8];
  if (divb == GKYL_MHD_DIVB_GLM) {
    bn -= 0.5 * (qr[8] - ql[8]);
    psi = 0.5 * (ql[8] + qr[8]) - 0.5 * (qr[5] - ql[5]);
  }
  const double *q[2] = {ql, qr};
  const struct gkyl_sr_mhd_prim *p[2] = {pl, pr};
  double *qs[2] = {qls, qrs};
  struct gkyl_sr_mhd_prim *ps[2] = {pls, prs};
  for (int j = 0; j < 2; ++j) {
    double Bs[3] = {bn, q[j][6], q[j][7]};
    *ps[j] = *p[j];
    gkyl_sr_mhd_prim_set_field(Bs, ps[j]);
    double c0[5], c1[5];
    gkyl_sr_mhd_frame_cons5(p[j], &q[j][5], c0);
    gkyl_sr_mhd_frame_cons5(ps[j], Bs, c1);
    for (int i = 0; i < 5; ++i) {
      qs[j][i] = q[j][i] + (c1[i] - c0[i]);
    }
    qs[j][5] = bn;
    qs[j][6] = q[j][6];
    qs[j][7] = q[j][7];
    qs[j][8] = psi;
  }
}

/**
 * Number of MHD waves of a Riemann solver: 7 (Roe) or 2.
 *
 * @param rp_type Riemann solver.
 * @return Number of waves.
 */
GKYL_CU_DH static inline int
gkyl_sr_mhd_frame_num_base_waves(enum gkyl_wv_sr_mhd_rp rp_type)
{
  return rp_type == WV_SR_MHD_RP_ROE ? 7 : 2;
}

/**
 * Number of waves of a Riemann solver: its MHD waves between the two waves of the divergence
 * scheme.
 *
 * @param rp_type Riemann solver.
 * @return Number of waves.
 */
GKYL_CU_DH static inline int
gkyl_sr_mhd_frame_num_waves(enum gkyl_wv_sr_mhd_rp rp_type)
{
  return gkyl_sr_mhd_frame_num_base_waves(rp_type) + 2;
}

/**
 * Waves, speeds and fluctuations of a Riemann solver between two states. The primitive variables of
 * each state are recovered once. The first wave and the last are those of the divergence scheme:
 * from the left state to its decoupled state with speed -c_h (GLM) or 0, and from the right
 * decoupled state to the right state with speed c_h (GLM) or 0; their fluctuations are
 * F(q_l*) - F(q_l) and F(q_r) - F(q_r*). The MHD waves between the decoupled states are in
 * between:
 * - Lax: two waves at -+alpha, alpha the largest |fast speed| of the two states;
 * - HLL: two waves at the smallest and largest fast speeds of the two states (Davis);
 * - Roe: the 7 characteristic waves at the average of the primitive variables (rho, p, u, B_t)
 *   of the decoupled states, the q-waves amp_k r_k of the jump of the state, and fluctuations of
 *   the projection of the jump of the flux on the same eigenvectors, split by the sign of the
 *   speed (so that they sum to the jump of the flux, without a Roe matrix).
 * The fluctuations sum to the jump of the flux (F(q_r) - F(q_l)) and the waves to the jump of the
 * state (the Roe waves to the round-off of the solve with the eigenvectors). Through a face of a
 * spacetime the flux is that of gkyl_sr_mhd_frame_face_flux and the fluctuations are those of the
 * speeds through the face, lenr s - shift: HLL is the same in both speeds, Lax takes the largest
 * speed through the face, Roe splits by its sign and so do the two divergence waves (the jumps
 * between the states and their decoupled states). The returned speeds are in the frame of the face.
 *
 * @param rp_type Riemann solver.
 * @param divb Divergence scheme (GLM or none).
 * @param eos Equation of state.
 * @param ch Speed of the GLM correction.
 * @param face Geometry of the face.
 * @param ql Left state in the frame.
 * @param qr Right state in the frame.
 * @param waves On output, the waves (gkyl_sr_mhd_frame_num_waves of them, 9 components each).
 * @param s On output, their speeds.
 * @param amdq On output, the left-going fluctuation.
 * @param apdq On output, the right-going fluctuation.
 * @return Largest absolute speed of the MHD waves in the frame.
 */
GKYL_CU_DH static inline double
gkyl_sr_mhd_frame_riemann(
  enum gkyl_wv_sr_mhd_rp rp_type, enum gkyl_wv_mhd_div_constraint divb,
  const struct sr_euler_eos *eos, double ch, const struct gkyl_sr_mhd_face *face, const double *ql,
  const double *qr, double *waves, double *s, double *amdq, double *apdq
)
{
  double chf = divb == GKYL_MHD_DIVB_GLM ? ch : 0.0;
  double lenr = face->lenr, sg = face->shift;
  struct gkyl_sr_mhd_prim pl, pr, pls, prs;
  gkyl_sr_mhd_frame_prim(eos, ql, &pl);
  gkyl_sr_mhd_frame_prim(eos, qr, &pr);
  double qls[9], qrs[9];
  gkyl_sr_mhd_frame_div_states(divb, ql, qr, &pl, &pr, qls, qrs, &pls, &prs);
  double fl[9], fr[9], fls[9], frs[9];
  gkyl_sr_mhd_frame_face_flux(face, chf, ql, &pl, fl);
  gkyl_sr_mhd_frame_face_flux(face, chf, qr, &pr, fr);
  gkyl_sr_mhd_frame_face_flux(face, chf, qls, &pls, fls);
  gkyl_sr_mhd_frame_face_flux(face, chf, qrs, &prs, frs);

  int nb = gkyl_sr_mhd_frame_num_base_waves(rp_type);
  double *wb = &waves[9];
  double *sb = &s[1];
  // The divergence waves (speeds -+c_h in the frame, 0 without cleaning) go to the side of their
  // speed through the face; in flat space the left one to the left and the right one to the right.
  double cl = -lenr * chf - sg, cr = lenr * chf - sg;
  for (int i = 0; i < 9; ++i) {
    double fwl = fls[i] - fl[i], fwr = fr[i] - frs[i];
    amdq[i] = (cl <= 0.0 ? fwl : 0.0) + (cr < 0.0 ? fwr : 0.0);
    apdq[i] = (cl > 0.0 ? fwl : 0.0) + (cr >= 0.0 ? fwr : 0.0);
  }
  double smax = 0.0;
  if (rp_type == WV_SR_MHD_RP_ROE) {
    double rho = 0.5 * (pls.rho + prs.rho);
    double pres = 0.5 * (pls.rho * pls.theta + prs.rho * prs.theta);
    double u[3], B[3] = {qls[5], 0.5 * (qls[6] + qrs[6]), 0.5 * (qls[7] + qrs[7])};
    for (int i = 0; i < 3; ++i) {
      u[i] = 0.5 * (pls.u[i] + prs.u[i]);
    }
    struct gkyl_sr_mhd_prim pa;
    gkyl_sr_mhd_prim_init(eos, rho, pres / rho, u, B, &pa);
    struct gkyl_sr_mhd_frame_eig eig;
    gkyl_sr_mhd_frame_eig_init(eos, &pa, B, &eig);
    double dq[7], df[7], amp[7], bet[7];
    const int idx[7] = {0, 1, 2, 3, 4, 6, 7};
    for (int i = 0; i < 7; ++i) {
      dq[i] = qrs[idx[i]] - qls[idx[i]];
      df[i] = frs[idx[i]] - fls[idx[i]];
    }
    gkyl_sr_mhd_frame_mhd_amp(&eig, dq, amp);
    gkyl_sr_mhd_frame_mhd_amp(&eig, df, bet);
    // Left-going part of the jump of the flux; the right-going part is the rest, so that the
    // fluctuations sum to the jump of the flux whatever the conditioning of the eigenvectors.
    double fm[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (int k = 0; k < 7; ++k) {
      double *wk = &wb[9 * k];
      for (int i = 0; i < 9; ++i) {
        wk[i] = 0.0;
      }
      double lk = lenr * eig.lam[k] - sg; // Speed through the face.
      double sk = lk < 0.0 ? 1.0 : (lk > 0.0 ? 0.0 : 0.5);
      for (int i = 0; i < 7; ++i) {
        wk[idx[i]] = amp[k] * eig.r[k][i];
        fm[i] += sk * bet[k] * eig.r[k][i];
      }
      sb[k] = eig.lam[k];
      smax = fmax(smax, fabs(eig.lam[k]));
    }
    for (int i = 0; i < 7; ++i) {
      amdq[idx[i]] += fm[i];
      apdq[idx[i]] += df[i] - fm[i];
    }
    amdq[5] += 0.5 * (frs[5] - fls[5]); // zero: B_n and psi are continuous between q_l* and q_r*
    apdq[5] += 0.5 * (frs[5] - fls[5]);
    amdq[8] += 0.5 * (frs[8] - fls[8]);
    apdq[8] += 0.5 * (frs[8] - fls[8]);
  } else {
    double lml, lpl, lmr, lpr;
    gkyl_sr_mhd_frame_fast_speeds(&pls, &lml, &lpl);
    gkyl_sr_mhd_frame_fast_speeds(&prs, &lmr, &lpr);
    double sl, sr;
    smax = fmax(fmax(fabs(lml), fabs(lpl)), fmax(fabs(lmr), fabs(lpr)));
    if (rp_type == WV_SR_MHD_RP_HLL) {
      sl = fmin(lml, lmr);
      sr = fmax(lpl, lpr);
    } else {
      // Lax: the largest speed through the face, back in the frame.
      double amax = fmax(
        fmax(fabs(lenr * lml - sg), fabs(lenr * lpl - sg)),
        fmax(fabs(lenr * lmr - sg), fabs(lenr * lpr - sg))
      );
      sl = (-amax + sg) / lenr;
      sr = (amax + sg) / lenr;
    }
    // The middle state of HLL with the flux in the frame (the same with the speeds and the flux
    // through the face, the map being affine).
    double fsl[9], fsr[9];
    gkyl_sr_mhd_frame_flux(chf, qls, &pls, fsl);
    gkyl_sr_mhd_frame_flux(chf, qrs, &prs, fsr);
    double dsr = sr - sl;
    for (int i = 0; i < 9; ++i) {
      double qm = dsr > 0.0 ? (sr * qrs[i] - sl * qls[i] - (fsr[i] - fsl[i])) / dsr :
                              0.5 * (qls[i] + qrs[i]);
      wb[i] = qm - qls[i];
      wb[9 + i] = qrs[i] - qm;
    }
    sb[0] = sl;
    sb[1] = sr;
    for (int k = 0; k < 2; ++k) {
      double sc = lenr * sb[k] - sg;
      double sm = fmin(sc, 0.0), sp = fmax(sc, 0.0);
      for (int i = 0; i < 9; ++i) {
        amdq[i] += sm * wb[9 * k + i];
        apdq[i] += sp * wb[9 * k + i];
      }
    }
  }

  double *wl = &waves[0], *wr = &waves[9 * (nb + 1)];
  for (int i = 0; i < 9; ++i) {
    wl[i] = qls[i] - ql[i];
    wr[i] = qr[i] - qrs[i];
  }
  s[0] = -chf;
  s[nb + 1] = chf;
  return smax;
}

/**
 * Waves, speeds and fluctuations of the local Lax flux of the full system between two states, the
 * low-order flux of gkyl_wave_prop (two waves; the positivity fallback and force_low_order_flux):
 * the jump of the state is split as W_-+ = (dq -+ dF/alpha)/2, with dF the jump of the flux through
 * the face (gkyl_sr_mhd_frame_face_flux) and alpha the largest speed through the face of the fast
 * waves of the two states and, with GLM, of the divergence waves (lenr c_h + |shift|). The
 * fluctuations, -+alpha W_-+, sum to dF. B_n and psi take the same dissipation as the other
 * components. The returned speeds are in the frame of the face, (-+alpha + shift)/lenr.
 *
 * @param divb Divergence scheme (GLM or none).
 * @param eos Equation of state.
 * @param ch Speed of the GLM correction.
 * @param face Geometry of the face.
 * @param ql Left state in the frame.
 * @param qr Right state in the frame.
 * @param waves On output, 2 waves (9 components each).
 * @param s On output, their speeds.
 * @param amdq On output, the left-going fluctuation.
 * @param apdq On output, the right-going fluctuation.
 * @return Largest absolute speed of the MHD waves in the frame.
 */
GKYL_CU_DH static inline double
gkyl_sr_mhd_frame_lax_full(
  enum gkyl_wv_mhd_div_constraint divb, const struct sr_euler_eos *eos, double ch,
  const struct gkyl_sr_mhd_face *face, const double *ql, const double *qr, double *waves, double *s,
  double *amdq, double *apdq
)
{
  double chf = divb == GKYL_MHD_DIVB_GLM ? ch : 0.0;
  double lenr = face->lenr, sg = face->shift;
  struct gkyl_sr_mhd_prim pl, pr;
  gkyl_sr_mhd_frame_prim(eos, ql, &pl);
  gkyl_sr_mhd_frame_prim(eos, qr, &pr);
  double fl[9], fr[9];
  gkyl_sr_mhd_frame_face_flux(face, chf, ql, &pl, fl);
  gkyl_sr_mhd_frame_face_flux(face, chf, qr, &pr, fr);
  double lml, lpl, lmr, lpr;
  gkyl_sr_mhd_frame_fast_speeds(&pl, &lml, &lpl);
  gkyl_sr_mhd_frame_fast_speeds(&pr, &lmr, &lpr);
  double amax = fmax(
    fmax(fabs(lenr * lml - sg), fabs(lenr * lpl - sg)),
    fmax(fabs(lenr * lmr - sg), fabs(lenr * lpr - sg))
  );
  amax = fmax(amax, lenr * chf + fabs(sg));
  double ramax = amax > 0.0 ? 1.0 / amax : 0.0;
  for (int i = 0; i < 9; ++i) {
    double dq = qr[i] - ql[i], df = fr[i] - fl[i];
    waves[i] = 0.5 * (dq - df * ramax);
    waves[9 + i] = 0.5 * (dq + df * ramax);
    amdq[i] = 0.5 * (df - amax * dq);
    apdq[i] = 0.5 * (df + amax * dq);
  }
  s[0] = (-amax + sg) / lenr;
  s[1] = (amax + sg) / lenr;
  return fmax(fmax(fabs(lml), fabs(lpl)), fmax(fabs(lmr), fabs(lpr)));
}

/**
 * Numerical flux through a face of two states in its frame, F(q_l) + amdq with the flux and the
 * fluctuations through the face (gkyl_sr_mhd_frame_riemann).
 *
 * @param rp_type Riemann solver.
 * @param divb Divergence scheme (GLM or none).
 * @param eos Equation of state.
 * @param ch Speed of the GLM correction.
 * @param face Geometry of the face.
 * @param ql Left state in the frame.
 * @param qr Right state in the frame.
 * @param flux On output, the flux in the frame.
 * @return Largest absolute speed through the face (with the GLM speeds).
 */
GKYL_CU_DH static inline double
gkyl_sr_mhd_frame_numerical_flux(
  enum gkyl_wv_sr_mhd_rp rp_type, enum gkyl_wv_mhd_div_constraint divb,
  const struct sr_euler_eos *eos, double ch, const struct gkyl_sr_mhd_face *face, const double *ql,
  const double *qr, double *flux
)
{
  double waves[9 * 9], s[9], amdq[9], apdq[9];
  gkyl_sr_mhd_frame_riemann(rp_type, divb, eos, ch, face, ql, qr, waves, s, amdq, apdq);
  struct gkyl_sr_mhd_prim pl;
  gkyl_sr_mhd_frame_prim(eos, ql, &pl);
  gkyl_sr_mhd_frame_face_flux(face, divb == GKYL_MHD_DIVB_GLM ? ch : 0.0, ql, &pl, flux);
  double smax = 0.0;
  for (int i = 0; i < 9; ++i) {
    flux[i] += amdq[i];
  }
  int nw = gkyl_sr_mhd_frame_num_waves(rp_type);
  for (int k = 0; k < nw; ++k) {
    smax = fmax(smax, fabs(face->lenr * s[k] - face->shift));
  }
  return smax;
}
