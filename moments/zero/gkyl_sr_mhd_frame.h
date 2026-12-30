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

/**
 * Primitive variables of a state for solvers that work at nodes: the velocity, the pressure of the
 * gas and 1/W^2. With the state they give its flux without another recovery
 * (gkyl_sr_mhd_frame_dir_flux).
 *
 * @param eos Equation of state.
 * @param q State.
 * @param prim On output, [v_x, v_y, v_z, p, 1/W^2].
 */
GKYL_CU_DH static inline void
gkyl_sr_mhd_frame_node_prim(const struct sr_euler_eos *eos, const double *q, double *prim)
{
  struct gkyl_sr_mhd_prim p;
  gkyl_sr_mhd_frame_prim(eos, q, &p);
  double winv = 1.0 / p.w;
  for (int i = 0; i < 3; ++i) {
    prim[i] = p.v[i];
  }
  prim[3] = p.rho * p.theta;
  prim[4] = winv * winv;
}

/**
 * Flux of a state along a direction n of space (not necessarily a unit vector), in flat space, from
 * its node primitive variables: n_j F^j with F^j the flux along the axis j,
 * D v_n, S_i v_n + p* n_i - b_i B_n/W, (tau + p*) v_n - (v.B) B_n, n_j (v^j B_i - v_i B^j) +
 * c_h psi n_i, c_h B_n, with v_n = n_j v^j, B_n = n_j B^j, p* = p + b^2/2, b^2 = B^2/W^2 + (v.B)^2
 * and b_i/W = B_i/W^2 + (v.B) v_i. The term j = i of the induction flux vanishes.
 *
 * @param ch Speed of the GLM correction (0 without GLM).
 * @param n Direction.
 * @param q State.
 * @param prim Primitive variables (gkyl_sr_mhd_frame_node_prim).
 * @param flux On output, the flux.
 */
GKYL_CU_DH static inline void
gkyl_sr_mhd_frame_dir_flux(
  double ch, const double *n, const double *q, const double *prim, double *flux
)
{
  const double *v = prim, *B = &q[5];
  double winv2 = prim[4];
  double vb = v[0] * B[0] + v[1] * B[1] + v[2] * B[2];
  double bb = B[0] * B[0] + B[1] * B[1] + B[2] * B[2];
  double pstar = prim[3] + 0.5 * (bb * winv2 + vb * vb);
  double vn = n[0] * v[0] + n[1] * v[1] + n[2] * v[2];
  double bn = n[0] * B[0] + n[1] * B[1] + n[2] * B[2];
  // v^j B_k - v_k B^j for j < k.
  double e01 = v[0] * B[1] - v[1] * B[0];
  double e02 = v[0] * B[2] - v[2] * B[0];
  double e12 = v[1] * B[2] - v[2] * B[1];
  double cpsi = ch * q[8];

  flux[0] = q[0] * vn;
  flux[4] = (q[4] + pstar) * vn - vb * bn;
  for (int i = 0; i < 3; ++i) {
    flux[1 + i] = q[1 + i] * vn - (B[i] * winv2 + vb * v[i]) * bn + pstar * n[i];
  }
  flux[5] = (n[1] * (-e01) + n[2] * (-e02)) + cpsi * n[0];
  flux[6] = (n[0] * e01 + n[2] * (-e12)) + cpsi * n[1];
  flux[7] = (n[0] * e02 + n[1] * e12) + cpsi * n[2];
  flux[8] = ch * bn;
}

/**
 * Damping of the correction potential of GLM at a point (the mixed correction of Dedner et al.
 * 2002): the rate of change of psi, -rate psi. tau does not hold the energy of psi, so nothing else
 * changes.
 *
 * @param rate Damping rate of psi.
 * @param psi Correction potential.
 * @return Rate of change of psi.
 */
GKYL_CU_DH static inline double
gkyl_sr_mhd_frame_glm_source(double rate, double psi)
{
  return -rate * psi;
}

/**
 * The damping of gkyl_sr_mhd_frame_glm_source over a time step, exactly: psi times
 * decay = exp(-rate dt).
 *
 * @param decay Factor of psi over the step.
 * @param psi Correction potential, updated in place.
 */
GKYL_CU_DH static inline void
gkyl_sr_mhd_frame_glm_damp(double decay, double *psi)
{
  *psi *= decay;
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

// Linearized change of the Lorentz factor and of the comoving field b^mu of primitive variables.
struct gkyl_sr_mhd_dfield {
  double dw; // Change of the Lorentz factor.
  double db0; // Change of b^0.
  double db[3]; // Change of the spatial components of b^mu.
  double db2; // Change of b^mu b_mu.
};

/**
 * Linearized change of the Lorentz factor and of the comoving field for a change of the velocity
 * and of the lab-frame field (the changes gkyl_sr_mhd_frame_dcons takes).
 *
 * @param p Primitive variables.
 * @param B Lab-frame magnetic field.
 * @param dvel Change of the velocity.
 * @param dB Change of the lab-frame field.
 * @param df On output, the changes.
 */
GKYL_CU_DH static inline void
gkyl_sr_mhd_frame_dfield(
  const struct gkyl_sr_mhd_prim *p, const double *B, const double *dvel, const double *dB,
  struct gkyl_sr_mhd_dfield *df
)
{
  double w = p->w;
  const double *v = p->v;
  double vdv = v[0] * dvel[0] + v[1] * dvel[1] + v[2] * dvel[2];
  double dw = w * w * w * vdv;
  double bv = B[0] * v[0] + B[1] * v[1] + B[2] * v[2];
  double dbv =
    dB[0] * v[0] + dB[1] * v[1] + dB[2] * v[2] + B[0] * dvel[0] + B[1] * dvel[1] + B[2] * dvel[2];
  double db0 = dw * bv + w * dbv;
  double bb = B[0] * B[0] + B[1] * B[1] + B[2] * B[2];
  double dbb = 2.0 * (B[0] * dB[0] + B[1] * dB[1] + B[2] * dB[2]);
  df->dw = dw;
  df->db0 = db0;
  df->db2 = dbb / (w * w) - 2.0 * bb * dw / (w * w * w) + 2.0 * bv * dbv;
  for (int i = 0; i < 3; ++i) {
    df->db[i] = dB[i] / w - B[i] * dw / (w * w) + db0 * v[i] + p->b0 * dvel[i];
  }
}

/**
 * Linearized change of the primitive variables for a change of D, S, tau and B: the solution dV of
 * gkyl_sr_mhd_frame_dcons(dV) = du, by Gaussian elimination with partial pivoting on the five
 * unknowns (drho, dp, dv) at the given dB. An unknown that the others do not couple to and whose
 * equation has a zero right-hand side is exactly zero.
 *
 * @param eos Equation of state.
 * @param p Primitive variables.
 * @param B Lab-frame magnetic field.
 * @param du Change [dD, dS_n, dS_1, dS_2, dtau, dB_n, dB_1, dB_2].
 * @param dv On output, the change of the primitive variables (8).
 */
GKYL_CU_DH static inline void
gkyl_sr_mhd_frame_dprim(
  const struct sr_euler_eos *eos, const struct gkyl_sr_mhd_prim *p, const double *B,
  const double *du, double *dv
)
{
  double mat[5][5], rhs[5], col[8];
  double dv_field[8] = {0.0, 0.0, 0.0, 0.0, 0.0, du[5], du[6], du[7]};
  gkyl_sr_mhd_frame_dcons(eos, p, B, dv_field, col);
  for (int i = 0; i < 5; ++i) {
    rhs[i] = du[i] - col[i];
  }
  for (int k = 0; k < 5; ++k) {
    double dv_unit[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    dv_unit[k] = 1.0;
    gkyl_sr_mhd_frame_dcons(eos, p, B, dv_unit, col);
    for (int i = 0; i < 5; ++i) {
      mat[i][k] = col[i];
    }
  }
  for (int j = 0; j < 5; ++j) {
    int pv = j;
    for (int i = j + 1; i < 5; ++i) {
      pv = fabs(mat[i][j]) > fabs(mat[pv][j]) ? i : pv;
    }
    for (int k = 0; k < 5; ++k) {
      double t = mat[j][k];
      mat[j][k] = mat[pv][k];
      mat[pv][k] = t;
    }
    double t = rhs[j];
    rhs[j] = rhs[pv];
    rhs[pv] = t;
    double pinv = 1.0 / mat[j][j];
    for (int i = j + 1; i < 5; ++i) {
      double l = mat[i][j] * pinv;
      for (int k = j + 1; k < 5; ++k) {
        mat[i][k] -= l * mat[j][k];
      }
      rhs[i] -= l * rhs[j];
    }
  }
  for (int i = 4; i >= 0; --i) {
    double s = rhs[i];
    for (int k = i + 1; k < 5; ++k) {
      s -= mat[i][k] * dv[k];
    }
    dv[i] = s / mat[i][i];
  }
  dv[5] = du[5];
  dv[6] = du[6];
  dv[7] = du[7];
}

/**
 * Product of the Jacobian of the flux in the x direction (gkyl_sr_mhd_frame_flux) with a vector:
 * the change of the flux with the change dq of the state, to first order, from the change of the
 * primitive variables (gkyl_sr_mhd_frame_dprim). A component of the product whose terms all hold
 * a factor that is zero is exactly zero.
 *
 * @param eos Equation of state.
 * @param ch Speed of the GLM correction (0 without GLM).
 * @param q Conserved state.
 * @param p Primitive variables of q.
 * @param dq Vector (change of the state).
 * @param out On output, the product.
 */
GKYL_CU_DH static inline void
gkyl_sr_mhd_frame_flux_jac_vec(
  const struct sr_euler_eos *eos, double ch, const double *q, const struct gkyl_sr_mhd_prim *p,
  const double *dq, double *out
)
{
  const double *B = &q[5];
  double dv[8];
  gkyl_sr_mhd_frame_dprim(eos, p, B, dq, dv);
  struct gkyl_sr_mhd_dfield df;
  gkyl_sr_mhd_frame_dfield(p, B, &dv[2], &dv[5], &df);

  double vn = p->v[0], dvn = dv[2], winv = 1.0 / p->w;
  double ptot = p->rho * p->theta + 0.5 * p->b2, dptot = dv[1] + 0.5 * df.db2;
  double bn = q[5] * winv, dbn = (dq[5] - bn * df.dw) * winv;
  out[0] = dq[0] * vn + q[0] * dvn;
  out[1] = dq[1] * vn + q[1] * dvn + dptot - df.db[0] * bn - p->b[0] * dbn;
  out[2] = dq[2] * vn + q[2] * dvn - df.db[1] * bn - p->b[1] * dbn;
  out[3] = dq[3] * vn + q[3] * dvn - df.db[2] * bn - p->b[2] * dbn;
  out[4] = (dq[4] + dptot) * vn + (q[4] + ptot) * dvn - df.db0 * bn - p->b0 * dbn;
  out[5] = ch * dq[8];
  out[6] = dvn * q[6] + vn * dq[6] - dv[3] * q[5] - p->v[1] * dq[5];
  out[7] = dvn * q[7] + vn * dq[7] - dv[4] * q[5] - p->v[2] * dq[5];
  out[8] = ch * dq[5];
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

// Side of the HLLD solver of Mignone, Ugliano & Bodo, MNRAS 393, 1141 (2009) between two decoupled
// states (B_n and psi the same on both sides): the outer fast speed lambda of the side and R =
// lambda U - F of its outer state, F the flux in the frame. The energy is held as tau = E - D, and
// R_E = R_tau + R_D is that of the total energy E.
struct gkyl_sr_mhd_hlld_side {
  double lam; // Outer fast speed.
  double sgn; // -1 on the left, +1 on the right.
  double rd; // R of D.
  double rm[3]; // R of the momentum.
  double rtau; // R of tau.
  double re; // R of E.
  double rb[3]; // R of the field (rb[0] = lambda B_n: B_n has no flux).
};

// State of a side behind its outer fast wave (an "a" state) for a trial total pressure, with the
// vector K of its Alfven wave.
struct gkyl_sr_mhd_hlld_state {
  double v[3]; // Velocity.
  double B[3]; // Field (B[0] = B_n).
  double w; // Total enthalpy rho h + b^2.
  double eta; // sgn sign(B_n) sqrt(w).
  double K[3]; // sigma^k/sigma^0 of the Alfven wave of the side, K[0] its speed.
  double q[9]; // Conserved state.
};

/**
 * Side of the HLLD solver from its outer state.
 *
 * @param lam Outer fast speed.
 * @param sgn -1 for the left side, +1 for the right side.
 * @param q Decoupled outer state.
 * @param f Its flux in the frame (gkyl_sr_mhd_frame_flux).
 * @param sd On output, the side.
 */
GKYL_CU_DH static inline void
gkyl_sr_mhd_hlld_side_init(
  double lam, double sgn, const double *q, const double *f, struct gkyl_sr_mhd_hlld_side *sd
)
{
  sd->lam = lam;
  sd->sgn = sgn;
  sd->rd = lam * q[0] - f[0];
  for (int i = 0; i < 3; ++i) {
    sd->rm[i] = lam * q[1 + i] - f[1 + i];
  }
  sd->rtau = lam * q[4] - f[4];
  sd->re = sd->rtau + sd->rd;
  sd->rb[0] = lam * q[5];
  sd->rb[1] = lam * q[6] - f[6];
  sd->rb[2] = lam * q[7] - f[7];
}

/**
 * State behind the outer fast wave of a side for a total pressure p, from the jump conditions
 * across the wave, lambda (U_a - U) = F_a - F: the velocity, the transverse field, the total
 * enthalpy and the conserved state (tau from R_tau, without the cancellation of the rest mass),
 * and the vector K of the Alfven wave of the side, K = (R_m + p e_n + eta R_B)/(lambda p + R_E +
 * eta B_n).
 *
 * @param sd Side.
 * @param bn Normal field.
 * @param psi Correction potential of the decoupled states.
 * @param p Total pressure.
 * @param st On output, the state.
 * @return Whether the state exists (its denominators are not zero, w > 0, all finite).
 */
GKYL_CU_DH static inline bool
gkyl_sr_mhd_hlld_fast_state(
  const struct gkyl_sr_mhd_hlld_side *sd, double bn, double psi, double p,
  struct gkyl_sr_mhd_hlld_state *st
)
{
  double lam = sd->lam, glam = 1.0 - lam * lam, re = sd->re;
  const double *rm = sd->rm, *rb = sd->rb;
  double a = rm[0] - lam * re + p * glam;
  double g = rb[1] * rb[1] + rb[2] * rb[2];
  double c = rm[1] * rb[1] + rm[2] * rb[2];
  double qq = -a - g + bn * bn * glam;
  double x = bn * (a * lam * bn + c) - (a + g) * (lam * p + re);
  if (x == 0.0 || !isfinite(x)) {
    return false;
  }
  double t = c + bn * (lam * rm[0] - re);
  st->v[0] = (bn * (a * bn + lam * c) - (a + g) * (p + rm[0])) / x;
  st->v[1] = (qq * rm[1] + rb[1] * t) / x;
  st->v[2] = (qq * rm[2] + rb[2] * t) / x;
  double dl = lam - st->v[0];
  if (dl == 0.0) {
    return false;
  }
  st->B[0] = bn;
  st->B[1] = (rb[1] - bn * st->v[1]) / dl;
  st->B[2] = (rb[2] - bn * st->v[2]) / dl;
  double vrm = st->v[0] * rm[0] + st->v[1] * rm[1] + st->v[2] * rm[2];
  double vb = st->v[0] * st->B[0] + st->v[1] * st->B[1] + st->v[2] * st->B[2];
  st->w = p + (re - vrm) / dl;
  if (!(st->w > 0.0)) {
    return false;
  }
  double d = sd->rd / dl;
  double tau = (sd->rtau + p * st->v[0] - vb * bn) / dl;
  double ep = tau + d + p;
  st->q[0] = d;
  for (int k = 0; k < 3; ++k) {
    st->q[1 + k] = ep * st->v[k] - vb * st->B[k];
  }
  st->q[4] = tau;
  st->q[5] = bn;
  st->q[6] = st->B[1];
  st->q[7] = st->B[2];
  st->q[8] = psi;
  double sb = bn > 0.0 ? 1.0 : (bn < 0.0 ? -1.0 : 0.0);
  st->eta = sd->sgn * sb * sqrt(st->w);
  double den = lam * p + re + bn * st->eta;
  if (den == 0.0) {
    return false;
  }
  st->K[0] = (rm[0] + p + rb[0] * st->eta) / den;
  st->K[1] = (rm[1] + rb[1] * st->eta) / den;
  st->K[2] = (rm[2] + rb[2] * st->eta) / den;
  bool ok = isfinite(st->w) && isfinite(st->K[0] + st->K[1] + st->K[2]);
  for (int i = 0; i < 8; ++i) {
    ok = ok && isfinite(st->q[i]);
  }
  return ok;
}

/**
 * Factor Y of a side of the HLLD solver, (1 - K^2)/(eta dK - K.Bhat), with which the velocity of
 * the central state of the side is K - Bhat Y.
 *
 * @param st State behind the outer fast wave of the side.
 * @param dk Difference of the Alfven speeds, K_R[0] - K_L[0].
 * @param bhat dK times the field of the central states.
 * @return Y.
 */
GKYL_CU_DH static inline double
gkyl_sr_mhd_hlld_y(const struct gkyl_sr_mhd_hlld_state *st, double dk, const double *bhat)
{
  double k2 = st->K[0] * st->K[0] + st->K[1] * st->K[1] + st->K[2] * st->K[2];
  double kb = st->K[0] * bhat[0] + st->K[1] * bhat[1] + st->K[2] * bhat[2];
  return (1.0 - k2) / (st->eta * dk - kb);
}

/**
 * Function of the total pressure whose root is the HLLD solution: the jump of the normal velocity
 * of the central states across the contact, v_n,cR - v_n,cL = dK (1 - B_n (Y_R - Y_L)), with
 * dK = K_R[0] - K_L[0] and Bhat = dK B_c, B_c the field of the central states from the jumps across
 * the two Alfven waves (written without the division by dK). Without a normal field the function is
 * dK (the Alfven waves and the contact are one tangential discontinuity).
 *
 * @param sl Left side.
 * @param sr Right side.
 * @param bn Normal field.
 * @param psi Correction potential of the decoupled states.
 * @param p Total pressure.
 * @param stl On output, the left state behind the fast wave.
 * @param str On output, the right state behind the fast wave.
 * @param bhat On output, dK B_c.
 * @param f On output, the function.
 * @return Whether the function exists at p.
 */
GKYL_CU_DH static inline bool
gkyl_sr_mhd_hlld_func(
  const struct gkyl_sr_mhd_hlld_side *sl, const struct gkyl_sr_mhd_hlld_side *sr, double bn,
  double psi, double p, struct gkyl_sr_mhd_hlld_state *stl, struct gkyl_sr_mhd_hlld_state *str,
  double *bhat, double *f
)
{
  if (!gkyl_sr_mhd_hlld_fast_state(sl, bn, psi, p, stl) ||
      !gkyl_sr_mhd_hlld_fast_state(sr, bn, psi, p, str)) {
    return false;
  }
  double dk = str->K[0] - stl->K[0];
  bhat[0] = dk * bn;
  for (int k = 1; k < 3; ++k) {
    bhat[k] = (str->B[k] * (str->K[0] - str->v[0]) + bn * str->v[k]) -
              (stl->B[k] * (stl->K[0] - stl->v[0]) + bn * stl->v[k]);
  }
  if (bn == 0.0) {
    *f = dk;
    return true;
  }
  double yl = gkyl_sr_mhd_hlld_y(stl, dk, bhat), yr = gkyl_sr_mhd_hlld_y(str, dk, bhat);
  *f = dk * (1.0 - bn * (yr - yl));
  return isfinite(*f);
}

/**
 * Central state of a side of the HLLD solver from the jump conditions across its Alfven wave:
 * D_c = D_a (lambda_a - v_n,a)/(lambda_a - v_n,c), tau_c from that of tau (written without the
 * cancellation of the rest mass), S_c = (E_c + p) v_c - (v_c.B_c) B_c.
 *
 * @param st State behind the outer fast wave of the side.
 * @param p Total pressure.
 * @param vc Velocity of the central states of the side.
 * @param bc Field of the central states.
 * @param qc On output, the central state.
 * @return Whether the central state exists (D_c > 0, all finite).
 */
GKYL_CU_DH static inline bool
gkyl_sr_mhd_hlld_central_state(
  const struct gkyl_sr_mhd_hlld_state *st, double p, const double *vc, const double *bc, double *qc
)
{
  double la = st->K[0], dc = la - vc[0], da = la - st->v[0];
  if (dc == 0.0) {
    return false;
  }
  double vba = st->v[0] * st->B[0] + st->v[1] * st->B[1] + st->v[2] * st->B[2];
  double vbc = vc[0] * bc[0] + vc[1] * bc[1] + vc[2] * bc[2];
  double d = st->q[0] * da / dc;
  double tau = (st->q[4] * da + p * (vc[0] - st->v[0]) + bc[0] * (vba - vbc)) / dc;
  double ep = tau + d + p;
  qc[0] = d;
  for (int k = 0; k < 3; ++k) {
    qc[1 + k] = ep * vc[k] - vbc * bc[k];
  }
  qc[4] = tau;
  qc[5] = bc[0];
  qc[6] = bc[1];
  qc[7] = bc[2];
  qc[8] = st->q[8];
  bool ok = d > 0.0;
  for (int i = 0; i < 8; ++i) {
    ok = ok && isfinite(qc[i]);
  }
  return ok;
}

/**
 * Waves and speeds of the HLLD solver of Mignone, Ugliano & Bodo (2009) between two decoupled
 * states: the five waves between the six states q_l, U_aL, U_cL, U_cR, U_aR, q_r at the speeds
 * lambda_L, lambda_aL, lambda_c, lambda_aR, lambda_R (fast, Alfven, contact, Alfven, fast). The
 * total pressure is the root of gkyl_sr_mhd_hlld_func by the secant method from the pressure of the
 * HLL state (without a normal field from the solution, the root of a quadratic), to round-off: the
 * iteration stops where the next step is below 4 eps p or, once the secant steps are below 1e-10 p,
 * no longer shrinks (the function is round-off there, and the next step noise that can throw the
 * iterate out of the domain of the function), or where the function takes the same value twice and
 * the last step is below 1e-12 p; an iterate outside the domain of the function moves half-way back
 * to the last one inside, until within 1e-12 of it (the iteration then fails). The velocities of
 * the central states divide by dK = K_x,R - K_x,L, the difference of the Alfven speeds, and amplify
 * the error of the pressure where it is small. Where the Alfven speeds agree to 1e-7 (or there is
 * no normal field) the Alfven waves are empty and the contact carries the jump between U_aL and
 * U_aR at the mean of the two, which moves the Alfven waves by less than dK; with a closer
 * threshold the check of the contact below fails by round-off in a band of small dK. Alfven speeds
 * outside the outer speeds by round-off (1e-12: where the fast and Alfven speeds coincide, as along
 * the field in a cold magnetized state) are clamped to them. In cold magnetized states the function
 * has poles near the solution, and roots of them: the solution is rejected (false: the caller takes
 * HLL) where the iteration does not converge, the velocity of the central states is not continuous
 * across the contact (to 1e-8), an intermediate state is not admissible (its recovery needs a
 * correction), a velocity of the jump conditions behind a fast wave or in a central state is not
 * below the speed of light (the conserved state built on it can still be admissible, with other
 * primitive variables), or the conditions of positivity and ordering of the paper do not hold:
 * w > p and lambda_L < v_n,aL, lambda_aL < v_n,cL on the left (the mirror on the right), D > 0 in
 * every state and lambda_L <= lambda_aL <= lambda_c <= lambda_aR <= lambda_R. Equal states have no
 * waves. Each rejection switches the flux of a face from HLLD to HLL, which round-off can flip: the
 * fewer, the less round-off grows in a simulation.
 *
 * @param ql Decoupled left state.
 * @param qr Decoupled right state.
 * @param pl Primitive variables of ql.
 * @param pr Primitive variables of qr.
 * @param fl Flux of ql in the frame.
 * @param fr Flux of qr in the frame.
 * @param eos Equation of state.
 * @param lam_l Outer left fast speed.
 * @param lam_r Outer right fast speed.
 * @param waves On output, 5 waves (9 components each).
 * @param s On output, their speeds in the frame.
 * @return Whether the HLLD solution is admissible.
 */
GKYL_CU_DH static inline bool
gkyl_sr_mhd_hlld_waves(
  const double *ql, const double *qr, const struct gkyl_sr_mhd_prim *pl,
  const struct gkyl_sr_mhd_prim *pr, const double *fl, const double *fr,
  const struct sr_euler_eos *eos, double lam_l, double lam_r, double *waves, double *s
)
{
  double ds = lam_r - lam_l;
  if (!(ds > 0.0)) {
    return false;
  }
  // Equal states: no waves (exactly).
  bool equal = true;
  for (int i = 0; i < 9; ++i) {
    equal = equal && ql[i] == qr[i];
  }
  if (equal) {
    for (int i = 0; i < 5 * 9; ++i) {
      waves[i] = 0.0;
    }
    double vn = fmin(fmax(pl->v[0], lam_l), lam_r);
    s[0] = lam_l;
    s[1] = s[2] = s[3] = vn;
    s[4] = lam_r;
    return true;
  }

  double bn = ql[5], psi = ql[8];
  struct gkyl_sr_mhd_hlld_side sl, sr;
  gkyl_sr_mhd_hlld_side_init(lam_l, -1.0, ql, fl, &sl);
  gkyl_sr_mhd_hlld_side_init(lam_r, 1.0, qr, fr, &sr);

  // Initial guess: the total pressure of the HLL state or, without a normal field, the solution,
  // the root of p^2 + (E_hll - F_hll,Sn) p + S_hll,n F_hll,E - F_hll,Sn E_hll = 0, which is also
  // the guess where the function does not exist at the pressure of the HLL state. (The paper takes
  // that root where the normal field is weak, B_n^2 < p_hll/10; there, in a cold magnetized state,
  // it can lead the iteration to the spurious root dK = 0.)
  double qh[9];
  for (int i = 0; i < 9; ++i) {
    qh[i] = (lam_r * qr[i] - lam_l * ql[i] - (fr[i] - fl[i])) / ds;
  }
  qh[5] = bn;
  qh[8] = psi;
  struct gkyl_sr_mhd_prim ph;
  gkyl_sr_mhd_frame_prim(eos, qh, &ph);
  double p0 = ph.rho * ph.theta + 0.5 * ph.b2;
  double pq = -1.0;
  {
    double eh = qh[4] + qh[0];
    double fsn = (lam_r * fl[1] - lam_l * fr[1] + lam_l * lam_r * (qr[1] - ql[1])) / ds;
    double fe = (lam_r * (fl[4] + fl[0]) - lam_l * (fr[4] + fr[0]) +
                 lam_l * lam_r * (qr[4] + qr[0] - ql[4] - ql[0])) /
                ds;
    double b = eh - fsn, c = qh[1] * fe - fsn * eh, disc = b * b - 4.0 * c;
    if (disc >= 0.0) {
      double sq = sqrt(disc);
      pq = b > 0.0 ? -2.0 * c / (b + sq) : 0.5 * (sq - b);
    }
  }
  if (bn == 0.0 && pq > 0.0) {
    p0 = pq;
  }
  if (!(p0 > 0.0)) {
    return false;
  }

  // Secant iteration.
  struct gkyl_sr_mhd_hlld_state stl, str;
  double bhat[3], f0, f1;
  if (!gkyl_sr_mhd_hlld_func(&sl, &sr, bn, psi, p0, &stl, &str, bhat, &f0)) {
    if (!(pq > 0.0) || pq == p0 ||
        !gkyl_sr_mhd_hlld_func(&sl, &sr, bn, psi, pq, &stl, &str, bhat, &f0)) {
      return false;
    }
    p0 = pq;
  }
  double p = p0;
  if (f0 != 0.0) {
    double p1 = 1.025 * p0, step = 1.0;
    bool converged = false, valid = true, secant = false; // secant: p1 is a secant step from p0
    for (int it = 0; it < GKYL_SR_MHD_FRAME_MAX_ITER; ++it) {
      valid = gkyl_sr_mhd_hlld_func(&sl, &sr, bn, psi, p1, &stl, &str, bhat, &f1);
      if (!valid) {
        // Outside the domain of the function: half-way back to p0, until within 1e-12 of it.
        p1 = 0.5 * (p0 + p1);
        secant = false;
        if (fabs(p1 - p0) <= 1.0e-12 * p0) {
          break;
        }
        continue;
      }
      p = p1;
      step = fabs(p1 - p0);
      if (f1 == 0.0 || f1 == f0) {
        converged = f1 == 0.0;
        break;
      }
      // The root to round-off, or the function at round-off: once the secant steps are below
      // 1e-10 p, one that does not shrink (the secant converges superlinearly) is noise, which can
      // throw the iterate far from the root.
      double dp = -f1 * (p1 - p0) / (f1 - f0);
      if (fabs(dp) <= 4.0 * DBL_EPSILON * p1 ||
          (secant && step <= 1.0e-10 * p1 && fabs(dp) >= step)) {
        converged = true;
        break;
      }
      double p2 = p1 + dp;
      secant = p2 > 0.0;
      if (!secant) {
        p2 = 0.5 * p1; // a step to a negative pressure is halved instead
      }
      p0 = p1;
      f0 = f1;
      p1 = p2;
    }
    // An iteration that stalls at round-off (f1 == f0) has converged too.
    if (!valid || (!converged && !(step <= 1.0e-12 * p))) {
      return false;
    }
  }

  // States: those behind the fast waves are those of the last evaluation (at p).
  double dk = str.K[0] - stl.K[0];
  double qcl[9], qcr[9], lal = stl.K[0], lar = str.K[0], lac;
  double v2l = stl.v[0] * stl.v[0] + stl.v[1] * stl.v[1] + stl.v[2] * stl.v[2];
  double v2r = str.v[0] * str.v[0] + str.v[1] * str.v[1] + str.v[2] * str.v[2];
  bool ok = v2l < 1.0 && v2r < 1.0 && stl.w > p && str.w > p && stl.v[0] > lam_l &&
            str.v[0] < lam_r && stl.q[0] > 0.0 && str.q[0] > 0.0;
  if (bn == 0.0 || fabs(dk) <= 1.0e-7) {
    for (int i = 0; i < 9; ++i) {
      qcl[i] = stl.q[i];
      qcr[i] = str.q[i];
    }
    lac = 0.5 * (lal + lar);
    lal = lar = lac;
  } else {
    double yl = gkyl_sr_mhd_hlld_y(&stl, dk, bhat), yr = gkyl_sr_mhd_hlld_y(&str, dk, bhat);
    double vcl[3], vcr[3], bc[3] = {bn, bhat[1] / dk, bhat[2] / dk};
    for (int k = 0; k < 3; ++k) {
      vcl[k] = stl.K[k] - bhat[k] * yl;
      vcr[k] = str.K[k] - bhat[k] * yr;
    }
    // The root makes v_n continuous across the contact; a root of the poles of Y (several lie near
    // the solution in cold magnetized states) leaves the transverse velocity discontinuous.
    double dv = fabs(vcr[0] - vcl[0]) + fabs(vcr[1] - vcl[1]) + fabs(vcr[2] - vcl[2]);
    double v2cl = vcl[0] * vcl[0] + vcl[1] * vcl[1] + vcl[2] * vcl[2];
    double v2cr = vcr[0] * vcr[0] + vcr[1] * vcr[1] + vcr[2] * vcr[2];
    ok = ok && dv <= 1.0e-8 && v2cl < 1.0 && v2cr < 1.0 && vcl[0] > lal && vcr[0] < lar &&
         gkyl_sr_mhd_hlld_central_state(&stl, p, vcl, bc, qcl) &&
         gkyl_sr_mhd_hlld_central_state(&str, p, vcr, bc, qcr);
    lac = 0.5 * (vcl[0] + vcr[0]);
  }
  // Speeds outside the outer ones by round-off are clamped to them (a monotone clamp: the order
  // holds, and no speed moves by more than the tolerance).
  const double otol = 1.0e-12;
  ok = ok && lam_l - otol <= lal && lal <= lac && lac <= lar && lar <= lam_r + otol;
  lal = fmax(lal, lam_l);
  lac = fmin(fmax(lac, lam_l), lam_r);
  lar = fmin(lar, lam_r);
  // The intermediate states are admissible (their recovery needs no correction).
  const double *qmid[4] = {stl.q, qcl, qcr, str.q};
  for (int k = 0; k < 4 && ok; ++k) {
    struct gkyl_sr_mhd_prim pk;
    gkyl_sr_mhd_frame_prim(eos, qmid[k], &pk);
    ok = !pk.corrected;
  }
  if (!ok) {
    return false;
  }

  const double *st[6] = {ql, stl.q, qcl, qcr, str.q, qr};
  for (int k = 0; k < 5; ++k) {
    for (int i = 0; i < 9; ++i) {
      waves[9 * k + i] = st[k + 1][i] - st[k][i];
    }
  }
  s[0] = lam_l;
  s[1] = lal;
  s[2] = lac;
  s[3] = lar;
  s[4] = lam_r;
  return true;
}

/**
 * Number of MHD waves of a Riemann solver: 5 (HLLD) or 2.
 *
 * @param rp_type Riemann solver.
 * @return Number of waves.
 */
GKYL_CU_DH static inline int
gkyl_sr_mhd_frame_num_base_waves(enum gkyl_wv_sr_mhd_rp rp_type)
{
  return rp_type == WV_SR_MHD_RP_HLLD ? 5 : 2;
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

// Sides of a Riemann problem: the primitive variables and the fluxes (in the frame) of the two
// states and of their decoupled states (gkyl_sr_mhd_frame_div_states), between which the MHD waves
// of a Riemann solver act, and the jump of the flux that the MHD waves carry: with GLM that of the
// decoupled states (the divergence waves carry the rest); without GLM the divergence waves do not
// move and the MHD waves carry the whole jump, F(q_r) - F(q_l).
struct gkyl_sr_mhd_riemann_sides {
  double chf; // Speed of the GLM correction in the fluxes (0 without GLM).
  struct gkyl_sr_mhd_prim pl, pr; // Primitive variables of the two states.
  struct gkyl_sr_mhd_prim pls, prs; // Primitive variables of the decoupled states.
  double qls[9], qrs[9]; // Decoupled states.
  double fl[9], fr[9]; // Fluxes of the two states.
  double fls[9], frs[9]; // Fluxes of the decoupled states.
  double df[9]; // Jump of the flux carried by the MHD waves.
};

/**
 * Sides of a Riemann problem. The primitive variables of each state are recovered once.
 *
 * @param divb Divergence scheme (GLM or none).
 * @param eos Equation of state.
 * @param ch Speed of the GLM correction.
 * @param ql Left state in the frame.
 * @param qr Right state in the frame.
 * @param sd On output, the sides.
 */
GKYL_CU_DH static inline void
gkyl_sr_mhd_frame_riemann_sides(
  enum gkyl_wv_mhd_div_constraint divb, const struct sr_euler_eos *eos, double ch, const double *ql,
  const double *qr, struct gkyl_sr_mhd_riemann_sides *sd
)
{
  double chf = divb == GKYL_MHD_DIVB_GLM ? ch : 0.0;
  sd->chf = chf;
  gkyl_sr_mhd_frame_prim(eos, ql, &sd->pl);
  gkyl_sr_mhd_frame_prim(eos, qr, &sd->pr);
  gkyl_sr_mhd_frame_div_states(divb, ql, qr, &sd->pl, &sd->pr, sd->qls, sd->qrs, &sd->pls, &sd->prs);
  gkyl_sr_mhd_frame_flux(chf, ql, &sd->pl, sd->fl);
  gkyl_sr_mhd_frame_flux(chf, qr, &sd->pr, sd->fr);
  gkyl_sr_mhd_frame_flux(chf, sd->qls, &sd->pls, sd->fls);
  gkyl_sr_mhd_frame_flux(chf, sd->qrs, &sd->prs, sd->frs);
  // Without GLM the flux jumps of the divergence waves, F(q_l*) - F(q_l) and F(q_r) - F(q_r*), join
  // that of the MHD waves (they are zero where B_n is continuous).
  double keep = chf > 0.0 ? 0.0 : 1.0;
  for (int i = 0; i < 9; ++i) {
    double fdiv = (sd->fls[i] - sd->fl[i]) + (sd->fr[i] - sd->frs[i]);
    sd->df[i] = (sd->frs[i] - sd->fls[i]) + keep * fdiv;
  }
}

/**
 * The two waves of the divergence scheme as jumps of the state, the first and the last of the
 * waves of a Riemann solver: from the left state to its decoupled state with speed -c_h (GLM) or
 * 0, and from the right decoupled state to the right state with speed c_h or 0. With GLM their
 * momentum and energy do not obey the jump conditions (B_n changes at fixed primitive variables):
 * their fluctuations are the jumps of the flux (gkyl_sr_mhd_frame_face_qfluct_glm).
 *
 * @param sd Sides of the Riemann problem.
 * @param nb Number of MHD waves of the Riemann solver.
 * @param ql Left state in the frame.
 * @param qr Right state in the frame.
 * @param waves On output, the first and the last of the nb + 2 waves (9 components each).
 * @param s On output, their speeds in the frame.
 */
GKYL_CU_DH static inline void
gkyl_sr_mhd_frame_sides_div_waves(
  const struct gkyl_sr_mhd_riemann_sides *sd, int nb, const double *ql, const double *qr,
  double *waves, double *s
)
{
  double *wl = &waves[0], *wr = &waves[9 * (nb + 1)];
  for (int i = 0; i < 9; ++i) {
    wl[i] = sd->qls[i] - ql[i];
    wr[i] = qr[i] - sd->qrs[i];
  }
  s[0] = -sd->chf;
  s[nb + 1] = sd->chf;
}

/**
 * The two waves of the divergence scheme in flat space, in the form in which each obeys the jump
 * conditions with its speed: with GLM the jump of the flux over the speed,
 * (F(q_l*) - F(q_l))/(-c_h) and (F(q_r) - F(q_r*))/c_h, which is the jump of the state for B_n and
 * psi; without GLM the jumps of the state, which do not move (the MHD waves carry their flux, see
 * struct gkyl_sr_mhd_riemann_sides). The speed times the wave is then the fluctuation of every
 * wave of a solver (gkyl_sr_mhd_frame_qfluct_speeds).
 *
 * @param sd Sides of the Riemann problem.
 * @param nb Number of MHD waves of the Riemann solver.
 * @param ql Left state in the frame.
 * @param qr Right state in the frame.
 * @param waves On output, the first and the last of the nb + 2 waves (9 components each).
 * @param s On output, their speeds in the frame.
 */
GKYL_CU_DH static inline void
gkyl_sr_mhd_frame_sides_div_waves_flat(
  const struct gkyl_sr_mhd_riemann_sides *sd, int nb, const double *ql, const double *qr,
  double *waves, double *s
)
{
  double chf = sd->chf;
  double *wl = &waves[0], *wr = &waves[9 * (nb + 1)];
  if (chf > 0.0) {
    double rch = 1.0 / chf;
    for (int i = 0; i < 9; ++i) {
      wl[i] = -rch * (sd->fls[i] - sd->fl[i]);
      wr[i] = rch * (sd->fr[i] - sd->frs[i]);
    }
  } else {
    for (int i = 0; i < 9; ++i) {
      wl[i] = sd->qls[i] - ql[i];
      wr[i] = qr[i] - sd->qrs[i];
    }
  }
  s[0] = -chf;
  s[nb + 1] = chf;
}

/**
 * The two waves of an HLL-type flux between the decoupled states, in the first and the last of the
 * places of the MHD waves of a Riemann solver (the others are empty, at the mean of the two
 * speeds): the middle state of HLL with the jump of the flux of the MHD waves in the frame (the
 * same with the speeds and the flux through a face, the map being affine).
 *
 * @param sd Sides of the Riemann problem.
 * @param nb Number of MHD waves of the Riemann solver.
 * @param sl Speed of the left wave in the frame.
 * @param sr Speed of the right wave in the frame.
 * @param wb On output, the nb MHD waves (9 components each).
 * @param sb On output, their speeds.
 */
GKYL_CU_DH static inline void
gkyl_sr_mhd_frame_sides_two_waves(
  const struct gkyl_sr_mhd_riemann_sides *sd, int nb, double sl, double sr, double *wb, double *sb
)
{
  const double *qls = sd->qls, *qrs = sd->qrs;
  double dsr = sr - sl;
  double *wlast = &wb[9 * (nb - 1)];
  for (int i = 0; i < 9 * nb; ++i) {
    wb[i] = 0.0;
  }
  for (int i = 0; i < 9; ++i) {
    double qm = dsr > 0.0 ? (sr * qrs[i] - sl * qls[i] - sd->df[i]) / dsr : 0.5 * (qls[i] + qrs[i]);
    wb[i] = qm - qls[i];
    wlast[i] = qrs[i] - qm;
  }
  sb[0] = sl;
  sb[nb - 1] = sr;
  for (int k = 1; k < nb - 1; ++k) {
    sb[k] = 0.5 * (sl + sr);
  }
}

/**
 * Closes the MHD waves of a solver whose waves do not sum to the jump of the decoupled states or do
 * not obey the jump conditions to round-off (the tolerance of an iteration): the two outer waves
 * take the rest of the jump of the state, e = dq - sum W_k, and of the jump of the flux,
 * R = dF - sum s_k W_k, as the two vectors that sum to e and whose speeds times them sum to R. The
 * side of no wave changes.
 *
 * @param sd Sides of the Riemann problem.
 * @param nb Number of MHD waves.
 * @param wb The MHD waves (9 components each), closed in place.
 * @param sb Their speeds in the frame.
 */
GKYL_CU_DH static inline void
gkyl_sr_mhd_frame_sides_close(
  const struct gkyl_sr_mhd_riemann_sides *sd, int nb, double *wb, const double *sb
)
{
  double dsr = sb[nb - 1] - sb[0];
  double rds = dsr > 0.0 ? 1.0 / dsr : 0.0;
  double *wlast = &wb[9 * (nb - 1)];
  for (int i = 0; i < 9; ++i) {
    double e = sd->qrs[i] - sd->qls[i], res = sd->df[i];
    for (int k = 0; k < nb; ++k) {
      e -= wb[9 * k + i];
      res -= sb[k] * wb[9 * k + i];
    }
    double dlast = rds * (res - sb[0] * e);
    wb[i] += e - dlast;
    wlast[i] += dlast;
  }
}

/**
 * Fast speeds of the decoupled states of a Riemann problem.
 *
 * @param sd Sides of the Riemann problem.
 * @param lam On output, [lambda-(q_l*), lambda+(q_l*), lambda-(q_r*), lambda+(q_r*)].
 * @return Largest absolute fast speed.
 */
GKYL_CU_DH static inline double
gkyl_sr_mhd_frame_sides_fast_speeds(const struct gkyl_sr_mhd_riemann_sides *sd, double *lam)
{
  gkyl_sr_mhd_frame_fast_speeds(&sd->pls, &lam[0], &lam[1]);
  gkyl_sr_mhd_frame_fast_speeds(&sd->prs, &lam[2], &lam[3]);
  return fmax(fmax(fabs(lam[0]), fabs(lam[1])), fmax(fabs(lam[2]), fabs(lam[3])));
}

// MHD waves and speeds (in the frame) of each Riemann solver between the decoupled states of a
// Riemann problem (see gkyl_sr_mhd_frame_waves_t, which documents the solvers). The speeds times
// the
// waves sum to the jump of the flux of the MHD waves. The largest absolute fast speed is returned.

GKYL_CU_DH static inline double
gkyl_sr_mhd_frame_sides_mhd_waves_hlld(
  const struct gkyl_sr_mhd_riemann_sides *sd, const struct sr_euler_eos *eos, double *wb, double *sb
)
{
  double lam[4];
  double smax = gkyl_sr_mhd_frame_sides_fast_speeds(sd, lam);
  double sl = fmin(lam[0], lam[2]), sr = fmax(lam[1], lam[3]);
  if (gkyl_sr_mhd_hlld_waves(
        sd->qls, sd->qrs, &sd->pls, &sd->prs, sd->fls, sd->frs, eos, sl, sr, wb, sb
      )) {
    // The two fast waves take the rest of the jump of the flux (the tolerance of the iteration
    // and, without GLM, the flux of the jump of B_n).
    gkyl_sr_mhd_frame_sides_close(sd, 5, wb, sb);
  } else {
    // HLL where the HLLD solution is rejected.
    gkyl_sr_mhd_frame_sides_two_waves(sd, 5, sl, sr, wb, sb);
  }
  return smax;
}

GKYL_CU_DH static inline double
gkyl_sr_mhd_frame_sides_mhd_waves_hll(
  const struct gkyl_sr_mhd_riemann_sides *sd, double *wb, double *sb
)
{
  double lam[4];
  double smax = gkyl_sr_mhd_frame_sides_fast_speeds(sd, lam);
  double sl = fmin(lam[0], lam[2]), sr = fmax(lam[1], lam[3]);
  gkyl_sr_mhd_frame_sides_two_waves(sd, 2, sl, sr, wb, sb);
  return smax;
}

GKYL_CU_DH static inline double
gkyl_sr_mhd_frame_sides_mhd_waves_lax(
  const struct gkyl_sr_mhd_riemann_sides *sd, const struct gkyl_sr_mhd_face *face, double *wb,
  double *sb
)
{
  double lenr = face->lenr, sg = face->shift;
  double lam[4];
  double smax = gkyl_sr_mhd_frame_sides_fast_speeds(sd, lam);
  // The largest speed through the face, back in the frame.
  double amax = fmax(
    fmax(fabs(lenr * lam[0] - sg), fabs(lenr * lam[1] - sg)),
    fmax(fabs(lenr * lam[2] - sg), fabs(lenr * lam[3] - sg))
  );
  double sl = (-amax + sg) / lenr, sr = (amax + sg) / lenr;
  gkyl_sr_mhd_frame_sides_two_waves(sd, 2, sl, sr, wb, sb);
  return smax;
}

// Waves and speeds of a Riemann solver between two states of flat space, the type of the functions
// gkyl_sr_mhd_frame_waves_<solver>: the divergence scheme (GLM or none), the equation of state, the
// speed ch of the GLM correction, the two states in the frame, and on output the waves
// (gkyl_sr_mhd_frame_num_waves of them, 9 components each) and their speeds. Returns the largest
// absolute speed of the MHD waves. The primitive variables of each state are recovered once. Every
// wave obeys the jump conditions with its speed, so that the fluctuations are those of
// gkyl_sr_mhd_frame_qfluct_speeds and sum to F(q_r) - F(q_l); a solver on a mapped grid scales the
// speeds by the area of the face. The first wave and the last are those of the divergence scheme
// (gkyl_sr_mhd_frame_sides_div_waves_flat), between each state and its decoupled state, with speeds
// -+c_h (GLM) or 0. The MHD waves between the decoupled states are in between:
// - Lax: two waves at -+alpha, alpha the largest |fast speed| of the two states;
// - HLL: two waves at the smallest and largest fast speeds of the two states (Davis);
// - HLLD: the five waves of gkyl_sr_mhd_hlld_waves between the Davis speeds; where its solution is
//   rejected, HLL in the first and the last of the five places (the others empty).
// The two fast waves of HLLD take the rest of the jumps of the state and of the flux
// (gkyl_sr_mhd_frame_sides_close). The MHD waves sum to the jump of the decoupled states.
typedef double (*gkyl_sr_mhd_frame_waves_t)(
  enum gkyl_wv_mhd_div_constraint divb, const struct sr_euler_eos *eos, double ch, const double *ql,
  const double *qr, double *waves, double *s
);

GKYL_CU_DH static inline double
gkyl_sr_mhd_frame_waves_hlld(
  enum gkyl_wv_mhd_div_constraint divb, const struct sr_euler_eos *eos, double ch, const double *ql,
  const double *qr, double *waves, double *s
)
{
  struct gkyl_sr_mhd_riemann_sides sd;
  gkyl_sr_mhd_frame_riemann_sides(divb, eos, ch, ql, qr, &sd);
  double smax = gkyl_sr_mhd_frame_sides_mhd_waves_hlld(&sd, eos, &waves[9], &s[1]);
  gkyl_sr_mhd_frame_sides_div_waves_flat(&sd, 5, ql, qr, waves, s);
  return smax;
}

GKYL_CU_DH static inline double
gkyl_sr_mhd_frame_waves_hll(
  enum gkyl_wv_mhd_div_constraint divb, const struct sr_euler_eos *eos, double ch, const double *ql,
  const double *qr, double *waves, double *s
)
{
  struct gkyl_sr_mhd_riemann_sides sd;
  gkyl_sr_mhd_frame_riemann_sides(divb, eos, ch, ql, qr, &sd);
  double smax = gkyl_sr_mhd_frame_sides_mhd_waves_hll(&sd, &waves[9], &s[1]);
  gkyl_sr_mhd_frame_sides_div_waves_flat(&sd, 2, ql, qr, waves, s);
  return smax;
}

GKYL_CU_DH static inline double
gkyl_sr_mhd_frame_waves_lax(
  enum gkyl_wv_mhd_div_constraint divb, const struct sr_euler_eos *eos, double ch, const double *ql,
  const double *qr, double *waves, double *s
)
{
  struct gkyl_sr_mhd_riemann_sides sd;
  struct gkyl_sr_mhd_face flat = gkyl_sr_mhd_frame_face_flat();
  gkyl_sr_mhd_frame_riemann_sides(divb, eos, ch, ql, qr, &sd);
  double smax = gkyl_sr_mhd_frame_sides_mhd_waves_lax(&sd, &flat, &waves[9], &s[1]);
  gkyl_sr_mhd_frame_sides_div_waves_flat(&sd, 2, ql, qr, waves, s);
  return smax;
}

/**
 * Waves function of a Riemann solver between two states of flat space
 * (gkyl_sr_mhd_frame_waves_<solver>).
 *
 * @param rp_type Riemann solver.
 * @return Its waves function.
 */
GKYL_CU_DH static inline gkyl_sr_mhd_frame_waves_t
gkyl_sr_mhd_frame_waves_func(enum gkyl_wv_sr_mhd_rp rp_type)
{
  switch (rp_type) {
    case WV_SR_MHD_RP_HLLD:
      return gkyl_sr_mhd_frame_waves_hlld;
    case WV_SR_MHD_RP_HLL:
      return gkyl_sr_mhd_frame_waves_hll;
    default:
      return gkyl_sr_mhd_frame_waves_lax;
  }
}

/**
 * Fluctuations of waves that obey the jump conditions with their speeds: amdq = sum min(s, 0) W,
 * apdq = sum max(s, 0) W.
 *
 * @param num_waves Number of waves.
 * @param waves Waves (9 components each).
 * @param s Their speeds (through the face).
 * @param amdq On output, the left-going fluctuation.
 * @param apdq On output, the right-going fluctuation.
 */
GKYL_CU_DH static inline void
gkyl_sr_mhd_frame_qfluct_speeds(
  int num_waves, const double *waves, const double *s, double *amdq, double *apdq
)
{
  for (int i = 0; i < 9; ++i) {
    amdq[i] = apdq[i] = 0.0;
  }
  for (int k = 0; k < num_waves; ++k) {
    double sm = fmin(s[k], 0.0), sp = fmax(s[k], 0.0);
    for (int i = 0; i < 9; ++i) {
      amdq[i] += sm * waves[9 * k + i];
      apdq[i] += sp * waves[9 * k + i];
    }
  }
}

// Waves and speeds (in the frame of the face) of a Riemann solver between two states through a face
// of a spacetime, the type of the functions gkyl_sr_mhd_frame_face_waves_<solver>: the arguments
// of gkyl_sr_mhd_frame_waves_t with the geometry of the face before the states. A speed s of the
// frame crosses the face at lenr s - shift and the flux is that of gkyl_sr_mhd_frame_face_flux. The
// MHD waves are those of gkyl_sr_mhd_frame_waves_t (Lax with the largest speed through the face);
// they obey the jump conditions in the frame and so through the face. The two divergence waves are
// the jumps of the state (gkyl_sr_mhd_frame_sides_div_waves): the form of flat space would divide
// by a speed through the face that changes sign with the shift, so with GLM their fluctuations are
// jumps of the flux (gkyl_sr_mhd_frame_face_qfluct_glm). The waves sum to the jump of the state.
// Returns the largest absolute speed of the MHD waves in the frame.
typedef double (*gkyl_sr_mhd_frame_face_waves_t)(
  enum gkyl_wv_mhd_div_constraint divb, const struct sr_euler_eos *eos, double ch,
  const struct gkyl_sr_mhd_face *face, const double *ql, const double *qr, double *waves, double *s
);

GKYL_CU_DH static inline double
gkyl_sr_mhd_frame_face_waves_hlld(
  enum gkyl_wv_mhd_div_constraint divb, const struct sr_euler_eos *eos, double ch,
  const struct gkyl_sr_mhd_face *face, const double *ql, const double *qr, double *waves, double *s
)
{
  struct gkyl_sr_mhd_riemann_sides sd;
  gkyl_sr_mhd_frame_riemann_sides(divb, eos, ch, ql, qr, &sd);
  double smax = gkyl_sr_mhd_frame_sides_mhd_waves_hlld(&sd, eos, &waves[9], &s[1]);
  gkyl_sr_mhd_frame_sides_div_waves(&sd, 5, ql, qr, waves, s);
  return smax;
}

GKYL_CU_DH static inline double
gkyl_sr_mhd_frame_face_waves_hll(
  enum gkyl_wv_mhd_div_constraint divb, const struct sr_euler_eos *eos, double ch,
  const struct gkyl_sr_mhd_face *face, const double *ql, const double *qr, double *waves, double *s
)
{
  struct gkyl_sr_mhd_riemann_sides sd;
  gkyl_sr_mhd_frame_riemann_sides(divb, eos, ch, ql, qr, &sd);
  double smax = gkyl_sr_mhd_frame_sides_mhd_waves_hll(&sd, &waves[9], &s[1]);
  gkyl_sr_mhd_frame_sides_div_waves(&sd, 2, ql, qr, waves, s);
  return smax;
}

GKYL_CU_DH static inline double
gkyl_sr_mhd_frame_face_waves_lax(
  enum gkyl_wv_mhd_div_constraint divb, const struct sr_euler_eos *eos, double ch,
  const struct gkyl_sr_mhd_face *face, const double *ql, const double *qr, double *waves, double *s
)
{
  struct gkyl_sr_mhd_riemann_sides sd;
  gkyl_sr_mhd_frame_riemann_sides(divb, eos, ch, ql, qr, &sd);
  double smax = gkyl_sr_mhd_frame_sides_mhd_waves_lax(&sd, face, &waves[9], &s[1]);
  gkyl_sr_mhd_frame_sides_div_waves(&sd, 2, ql, qr, waves, s);
  return smax;
}

/**
 * Waves function of a Riemann solver through a face of a spacetime
 * (gkyl_sr_mhd_frame_face_waves_<solver>).
 *
 * @param rp_type Riemann solver.
 * @return Its waves function.
 */
GKYL_CU_DH static inline gkyl_sr_mhd_frame_face_waves_t
gkyl_sr_mhd_frame_face_waves_func(enum gkyl_wv_sr_mhd_rp rp_type)
{
  switch (rp_type) {
    case WV_SR_MHD_RP_HLLD:
      return gkyl_sr_mhd_frame_face_waves_hlld;
    case WV_SR_MHD_RP_HLL:
      return gkyl_sr_mhd_frame_face_waves_hll;
    default:
      return gkyl_sr_mhd_frame_face_waves_lax;
  }
}

/**
 * Fluctuations through a face of the two divergence waves of GLM from the sides of the Riemann
 * problem: F(q_l*) - F(q_l) and F(q_r) - F(q_r*) with the flux through the face, each on the side
 * of its speed through the face (in flat space the left one to the left and the right one to the
 * right).
 *
 * @param sd Sides of the Riemann problem.
 * @param face Geometry of the face.
 * @param ql Left state in the frame.
 * @param qr Right state in the frame.
 * @param amdq Left-going fluctuation, to which that of the two waves is added.
 * @param apdq Right-going fluctuation, to which that of the two waves is added.
 */
GKYL_CU_DH static inline void
gkyl_sr_mhd_frame_sides_div_fluct(
  const struct gkyl_sr_mhd_riemann_sides *sd, const struct gkyl_sr_mhd_face *face, const double *ql,
  const double *qr, double *amdq, double *apdq
)
{
  double lenr = face->lenr, sg = face->shift;
  double cl = -lenr * sd->chf - sg, cr = lenr * sd->chf - sg;
  for (int i = 0; i < 9; ++i) {
    double fwl = lenr * (sd->fls[i] - sd->fl[i]) - sg * (sd->qls[i] - ql[i]);
    double fwr = lenr * (sd->fr[i] - sd->frs[i]) - sg * (qr[i] - sd->qrs[i]);
    amdq[i] += (cl <= 0.0 ? fwl : 0.0) + (cr < 0.0 ? fwr : 0.0);
    apdq[i] += (cl > 0.0 ? fwl : 0.0) + (cr >= 0.0 ? fwr : 0.0);
  }
}

/**
 * Fluctuations through a face of the waves of gkyl_sr_mhd_frame_face_waves_t with GLM, from the
 * waves, their speeds through the face and the two states (no Riemann problem is solved; the
 * primitive variables of the two states are recovered): the speeds times the MHD waves, and the
 * jumps of the flux of the two divergence waves (gkyl_sr_mhd_frame_sides_div_fluct). They sum to
 * the jump of the flux through the face, F(q_r) - F(q_l). Without GLM every wave obeys the jump
 * conditions and the fluctuations are those of gkyl_sr_mhd_frame_qfluct_speeds.
 *
 * @param eos Equation of state.
 * @param ch Speed of the GLM correction.
 * @param face Geometry of the face.
 * @param num_waves Number of waves of the Riemann solver, with the two of the divergence scheme.
 * @param ql Left state in the frame.
 * @param qr Right state in the frame.
 * @param waves Waves of gkyl_sr_mhd_frame_face_waves_t.
 * @param sf Their speeds through the face, lenr s - shift.
 * @param amdq On output, the left-going fluctuation.
 * @param apdq On output, the right-going fluctuation.
 */
GKYL_CU_DH static inline void
gkyl_sr_mhd_frame_face_qfluct_glm(
  const struct sr_euler_eos *eos, double ch, const struct gkyl_sr_mhd_face *face, int num_waves,
  const double *ql, const double *qr, const double *waves, const double *sf, double *amdq,
  double *apdq
)
{
  struct gkyl_sr_mhd_riemann_sides sd;
  gkyl_sr_mhd_frame_riemann_sides(GKYL_MHD_DIVB_GLM, eos, ch, ql, qr, &sd);
  gkyl_sr_mhd_frame_qfluct_speeds(num_waves - 2, &waves[9], &sf[1], amdq, apdq);
  gkyl_sr_mhd_frame_sides_div_fluct(&sd, face, ql, qr, amdq, apdq);
}

/**
 * Waves and speeds of the local Lax flux of the full system between two states, the low-order
 * flux of gkyl_wave_prop (two waves; the positivity fallback and force_low_order_flux): the jump
 * of the state is split as W_-+ = (dq -+ dF/alpha)/2, with dF the jump of the flux through the face
 * (gkyl_sr_mhd_frame_face_flux) and alpha the largest speed through the face of the fast waves of
 * the two states and, with GLM, of the divergence waves (lenr c_h + |shift|). The waves obey the
 * jump conditions with their speeds through the face, -+alpha: their fluctuations
 * (gkyl_sr_mhd_frame_qfluct_speeds) sum to dF. B_n and psi take the same dissipation as the other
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
 * @return Largest absolute speed of the MHD waves in the frame.
 */
GKYL_CU_DH static inline double
gkyl_sr_mhd_frame_lax_full(
  enum gkyl_wv_mhd_div_constraint divb, const struct sr_euler_eos *eos, double ch,
  const struct gkyl_sr_mhd_face *face, const double *ql, const double *qr, double *waves, double *s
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
  }
  s[0] = (-amax + sg) / lenr;
  s[1] = (amax + sg) / lenr;
  return fmax(fmax(fabs(lml), fabs(lpl)), fmax(fabs(lmr), fabs(lpr)));
}

/**
 * Numerical flux through a face from the sides of the Riemann problem and the MHD waves of a
 * solver: the flux of the left state through the face plus the left-going fluctuation, that of the
 * MHD waves with their speeds through the face and that of the two divergence waves (with GLM the
 * jumps of the flux, gkyl_sr_mhd_frame_sides_div_fluct; without it their speed, -shift, times the
 * jump of the state).
 *
 * @param sd Sides of the Riemann problem.
 * @param face Geometry of the face.
 * @param nb Number of MHD waves.
 * @param ql Left state in the frame.
 * @param qr Right state in the frame.
 * @param wb MHD waves.
 * @param sb Their speeds in the frame.
 * @param flux On output, the flux in the frame.
 * @return Largest absolute speed through the face (with the GLM speeds).
 */
GKYL_CU_DH static inline double
gkyl_sr_mhd_frame_sides_numerical_flux(
  const struct gkyl_sr_mhd_riemann_sides *sd, const struct gkyl_sr_mhd_face *face, int nb,
  const double *ql, const double *qr, const double *wb, const double *sb, double *flux
)
{
  double lenr = face->lenr, sg = face->shift;
  double amdq[9], apdq[9], sf[7];
  double smax = lenr * sd->chf + fabs(sg);
  for (int k = 0; k < nb; ++k) {
    sf[k] = lenr * sb[k] - sg;
    smax = fmax(smax, fabs(sf[k]));
  }
  gkyl_sr_mhd_frame_qfluct_speeds(nb, wb, sf, amdq, apdq);
  if (sd->chf > 0.0) {
    gkyl_sr_mhd_frame_sides_div_fluct(sd, face, ql, qr, amdq, apdq);
  } else {
    double sm = fmin(-sg, 0.0);
    for (int i = 0; i < 9; ++i) {
      amdq[i] += sm * ((sd->qls[i] - ql[i]) + (qr[i] - sd->qrs[i]));
    }
  }
  for (int i = 0; i < 9; ++i) {
    flux[i] = lenr * sd->fl[i] - sg * ql[i] + amdq[i];
  }
  return smax;
}

// Numerical flux of a Riemann solver through a face of two states in its frame, the type of the
// functions gkyl_sr_mhd_frame_numerical_flux_<solver>: the divergence scheme (GLM or none), the
// equation of state, the speed ch of the GLM correction, the geometry of the face, the two states
// in the frame, and on output the flux in the frame, F(q_l) + amdq with the flux and the left-going
// fluctuation through the face of the waves of gkyl_sr_mhd_frame_face_waves_t (in flat space,
// lenr = 1 and no shift, those of gkyl_sr_mhd_frame_waves_t to round-off). Returns the largest
// absolute speed through the face (with the GLM speeds). The primitive variables of each state are
// recovered once.
typedef double (*gkyl_sr_mhd_frame_numerical_flux_t)(
  enum gkyl_wv_mhd_div_constraint divb, const struct sr_euler_eos *eos, double ch,
  const struct gkyl_sr_mhd_face *face, const double *ql, const double *qr, double *flux
);

GKYL_CU_DH static inline double
gkyl_sr_mhd_frame_numerical_flux_hlld(
  enum gkyl_wv_mhd_div_constraint divb, const struct sr_euler_eos *eos, double ch,
  const struct gkyl_sr_mhd_face *face, const double *ql, const double *qr, double *flux
)
{
  double wb[5 * 9], sb[5];
  struct gkyl_sr_mhd_riemann_sides sd;
  gkyl_sr_mhd_frame_riemann_sides(divb, eos, ch, ql, qr, &sd);
  gkyl_sr_mhd_frame_sides_mhd_waves_hlld(&sd, eos, wb, sb);
  return gkyl_sr_mhd_frame_sides_numerical_flux(&sd, face, 5, ql, qr, wb, sb, flux);
}

GKYL_CU_DH static inline double
gkyl_sr_mhd_frame_numerical_flux_hll(
  enum gkyl_wv_mhd_div_constraint divb, const struct sr_euler_eos *eos, double ch,
  const struct gkyl_sr_mhd_face *face, const double *ql, const double *qr, double *flux
)
{
  double wb[2 * 9], sb[2];
  struct gkyl_sr_mhd_riemann_sides sd;
  gkyl_sr_mhd_frame_riemann_sides(divb, eos, ch, ql, qr, &sd);
  gkyl_sr_mhd_frame_sides_mhd_waves_hll(&sd, wb, sb);
  return gkyl_sr_mhd_frame_sides_numerical_flux(&sd, face, 2, ql, qr, wb, sb, flux);
}

GKYL_CU_DH static inline double
gkyl_sr_mhd_frame_numerical_flux_lax(
  enum gkyl_wv_mhd_div_constraint divb, const struct sr_euler_eos *eos, double ch,
  const struct gkyl_sr_mhd_face *face, const double *ql, const double *qr, double *flux
)
{
  double wb[2 * 9], sb[2];
  struct gkyl_sr_mhd_riemann_sides sd;
  gkyl_sr_mhd_frame_riemann_sides(divb, eos, ch, ql, qr, &sd);
  gkyl_sr_mhd_frame_sides_mhd_waves_lax(&sd, face, wb, sb);
  return gkyl_sr_mhd_frame_sides_numerical_flux(&sd, face, 2, ql, qr, wb, sb, flux);
}

/**
 * Numerical flux function of a Riemann solver (gkyl_sr_mhd_frame_numerical_flux_<solver>).
 *
 * @param rp_type Riemann solver.
 * @return Its numerical flux function.
 */
GKYL_CU_DH static inline gkyl_sr_mhd_frame_numerical_flux_t
gkyl_sr_mhd_frame_numerical_flux_func(enum gkyl_wv_sr_mhd_rp rp_type)
{
  switch (rp_type) {
    case WV_SR_MHD_RP_HLLD:
      return gkyl_sr_mhd_frame_numerical_flux_hlld;
    case WV_SR_MHD_RP_HLL:
      return gkyl_sr_mhd_frame_numerical_flux_hll;
    default:
      return gkyl_sr_mhd_frame_numerical_flux_lax;
  }
}

/**
 * Numerical flux through a face on an edge of a domain, from the state next to the edge: through a
 * copy edge the flux of the Riemann solver between the state and an exterior state, at a perfectly
 * conducting reflecting wall that between the state and its mirror image (the normal momentum and
 * the normal field reversed, as the reflecting wall of the finite-volume solver).
 *
 * @param numerical_flux Numerical flux function of the Riemann solver.
 * @param divb Divergence scheme (GLM or none).
 * @param eos Equation of state.
 * @param ch Speed of the GLM correction.
 * @param face Geometry of the face.
 * @param edge_sign -1: the state is right of the face (the exterior left of it); +1: the state is
 *   left of the face.
 * @param is_wall 1: reflecting wall (q_ext is not used); 0: copy edge.
 * @param q State in the frame.
 * @param q_ext Exterior state of a copy edge in the frame.
 * @param flux On output, the flux in the frame.
 * @return Largest absolute speed through the face (with the GLM speeds).
 */
GKYL_CU_DH static inline double
gkyl_sr_mhd_frame_edge_numerical_flux(
  gkyl_sr_mhd_frame_numerical_flux_t numerical_flux, enum gkyl_wv_mhd_div_constraint divb,
  const struct sr_euler_eos *eos, double ch, const struct gkyl_sr_mhd_face *face, int edge_sign,
  int is_wall, const double *q, const double *q_ext, double *flux
)
{
  const double q_mirror[9] = {q[0], -q[1], q[2], q[3], q[4], -q[5], q[6], q[7], q[8]};
  const double *q_out = is_wall ? q_mirror : q_ext;
  const double *ql = edge_sign < 0 ? q_out : q;
  const double *qr = edge_sign < 0 ? q : q_out;
  return numerical_flux(divb, eos, ch, face, ql, qr, flux);
}
