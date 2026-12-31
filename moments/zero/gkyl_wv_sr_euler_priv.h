#pragma once

// Private header of wv_sr_euler: the equation of state, the primitive recovery, the fluxes and the
// Riemann solvers of the special relativistic Euler equations, in the state [D, S_x, S_y, S_z, tau]
// (gkyl_wv_sr_euler.h). The primitive variables are the rest-frame density rho, Theta = p/rho and
// the spatial four-velocity u = W v. The functions are static so that other solvers (the DG SR
// Euler updaters of the Vlasov app) can include them; all but sr_euler_eos_init are GKYL_CU_DH.

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#include <gkyl_sr_euler_synge_tables.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_eqn.h>
#include <gkyl_wv_sr_euler.h>

#if (SR_EULER_SYNGE_NCOEFF != 13) || (SR_EULER_SYNGE_INV_NCOEFF != 9)
#error "gkyl_wv_sr_euler_priv.h evaluates Synge tables of degree 12 and 8."
#endif

// Maximum number of safeguarded Newton steps of the primitive recovery.
#define SR_EULER_PRIM_MAX_ITER 50

// Equation of state: the constants derived from the input.
struct sr_euler_eos {
  enum gkyl_wv_sr_euler_eos type; // Equation of state.
  double gas_gamma; // Adiabatic index (ideal).
  int vdim; // Velocity dimensions of the gas (Synge).
  double gfac; // gas_gamma/(gas_gamma - 1) (ideal).
  double k; // Lower bound of eps/Theta, so that Theta <= tau/(k D).
  double a_ur; // 1/(1 + k_inf), k_inf the limit of eps/Theta: p <= a_ur rho h.
  const double (*synge_g)[SR_EULER_SYNGE_NCOEFF]; // Table of (h - 1)/Theta (Synge, vdim 1 and 3).
  const double (*synge_dh)[SR_EULER_SYNGE_NCOEFF]; // Table of h' (Synge, vdim 1 and 3).
  const double (*synge_inv)[SR_EULER_SYNGE_INV_NCOEFF]; // Table of Theta/eps (Synge, vdim 1 and 3).
  // Table of the regular part of the entropy function (Synge, vdim 1 and 3).
  const double (*synge_phi)[SR_EULER_SYNGE_NCOEFF];
  // Scales and offsets of the pieces of the Synge tables. Every table is read through these
  // pointers, so a copy of the structure can point to copies of the tables on the device.
  const double *synge_alpha, *synge_beta;
};

struct wv_sr_euler {
  struct gkyl_wv_eqn eqn; // Base object.
  // Equation of state, with its tables where this object lives (host or device).
  struct sr_euler_eos eos;
  enum gkyl_wv_sr_euler_rp rp_type; // Riemann solver.
  // The equation of state to give to device code: that of the device copy of an object that
  // lives on the device (its tables are in device memory), eos itself on the host.
  struct sr_euler_eos eos_dev;
  double *synge_tables_dev; // Device memory of the Synge tables of the device copy (or NULL).
};

/**
 * Free the SR Euler equation object (and, of one on the device, its device copy and tables).
 *
 * @param ref Reference counter of the equation object.
 */
void gkyl_wv_sr_euler_free(const struct gkyl_ref_count *ref);

/**
 * Device copy of the tables of an equation of state (the Synge gas; the ideal gas has none), for
 * the equation of state that device code reads.
 *
 * @param eos Equation of state, with its tables in host memory.
 * @param eos_dev On output, eos with its tables in device memory.
 * @return Device memory of the tables (to free with gkyl_cu_free), or NULL without tables.
 */
double *gkyl_wv_sr_euler_eos_dev_new(const struct sr_euler_eos *eos, struct sr_euler_eos *eos_dev);

// Primitive variables of a state.
struct sr_euler_prim {
  double rho; // Rest-frame mass density.
  double theta; // p/rho.
  double u[3]; // Spatial four-velocity.
  double w; // Lorentz factor.
  double h; // Specific enthalpy.
  double cs2; // Sound speed squared.
};

/**
 * Equation of state from its input. The input must be valid (checked by the constructor).
 *
 * @param type Equation of state.
 * @param gas_gamma Adiabatic index (ideal).
 * @param vdim Velocity dimensions of the gas (Synge).
 * @return The equation of state.
 */
static inline struct sr_euler_eos
sr_euler_eos_init(enum gkyl_wv_sr_euler_eos type, double gas_gamma, int vdim)
{
  struct sr_euler_eos eos = {.type = type, .gas_gamma = gas_gamma, .vdim = vdim};
  double k_inf = 0.0;
  switch (type) {
    case WV_SR_EULER_EOS_IDEAL:
      eos.gfac = gas_gamma / (gas_gamma - 1.0);
      eos.k = 1.0 / (gas_gamma - 1.0);
      k_inf = eos.k;
      break;
    case WV_SR_EULER_EOS_RC:
      eos.k = 1.5;
      k_inf = 3.0;
      break;
    case WV_SR_EULER_EOS_SYNGE:
      eos.k = 0.5 * vdim;
      k_inf = vdim;
      eos.synge_g = vdim == 1 ? sr_euler_synge1_g : sr_euler_synge3_g;
      eos.synge_dh = vdim == 1 ? sr_euler_synge1_dh : sr_euler_synge3_dh;
      eos.synge_inv = vdim == 1 ? sr_euler_synge1_inv : sr_euler_synge3_inv;
      eos.synge_phi = vdim == 1 ? sr_euler_synge1_phi : sr_euler_synge3_phi;
      eos.synge_alpha = sr_euler_synge_alpha;
      eos.synge_beta = sr_euler_synge_beta;
      break;
  }
  eos.a_ur = 1.0 / (1.0 + k_inf);
  return eos;
}

/**
 * Piece of the Synge tables that holds t >= 0: piece 0 is [0, 2^LOG2_MIN], then half octaves. Read
 * from the exponent and mantissa bits, so no logarithm is taken.
 *
 * @param t Theta or eps, 0 <= t <= SR_EULER_SYNGE_TMAX.
 * @return Piece index.
 */
GKYL_CU_DH static inline int
sr_euler_synge_piece(double t)
{
  uint64_t bits;
  memcpy(&bits, &t, sizeof bits);
  int e = (int)((bits >> 52) & 0x7ff) - 1023;
  // The mantissa of sqrt(2) is 0x6a09e667f3bcd: the upper half of the octave.
  int upper = (bits & 0xfffffffffffffULL) >= 0x6a09e667f3bcdULL;
  int j = 1 + 2 * (e - SR_EULER_SYNGE_LOG2_MIN) + upper;
  j = j < 0 ? 0 : j;
  return j > SR_EULER_SYNGE_NPIECE - 1 ? SR_EULER_SYNGE_NPIECE - 1 : j;
}

/**
 * Degree-12 polynomial by Estrin's scheme (dependency depth 5 instead of the 12 of Horner).
 *
 * @param c The 13 coefficients, constant term first.
 * @param x Variable.
 * @param x2 x^2.
 * @param x4 x^4.
 * @param x8 x^8.
 * @return The polynomial at x.
 */
GKYL_CU_DH static inline double
sr_euler_poly12(const double *c, double x, double x2, double x4, double x8)
{
  double p01 = c[0] + c[1] * x, p23 = c[2] + c[3] * x, p45 = c[4] + c[5] * x;
  double p67 = c[6] + c[7] * x, p89 = c[8] + c[9] * x, p1011 = c[10] + c[11] * x;
  return ((p01 + p23 * x2) + (p45 + p67 * x2) * x4) + ((p89 + p1011 * x2) + c[12] * x4) * x8;
}

/**
 * Degree-8 polynomial by Estrin's scheme.
 *
 * @param c The 9 coefficients, constant term first.
 * @param x Variable.
 * @param x2 x^2.
 * @param x4 x^4.
 * @return The polynomial at x.
 */
GKYL_CU_DH static inline double
sr_euler_poly8(const double *c, double x, double x2, double x4)
{
  double p01 = c[0] + c[1] * x, p23 = c[2] + c[3] * x, p45 = c[4] + c[5] * x, p67 = c[6] + c[7] * x;
  return ((p01 + p23 * x2) + (p45 + p67 * x2) * x4) + c[8] * x4 * x4;
}

/**
 * h - 1 and h' of the equation of state.
 *
 * @param eos Equation of state.
 * @param theta Theta = p/rho >= 0.
 * @param hm1 On output, h - 1.
 * @param dh On output, dh/dTheta.
 */
GKYL_CU_DH static inline void
sr_euler_eos_hm1_dh(const struct sr_euler_eos *eos, double theta, double *hm1, double *dh)
{
  switch (eos->type) {
    case WV_SR_EULER_EOS_IDEAL:
      *hm1 = eos->gfac * theta;
      *dh = eos->gfac;
      break;
    case WV_SR_EULER_EOS_RC: {
      double den = 3.0 * theta + 2.0;
      *hm1 = theta * (12.0 * theta + 5.0) / den;
      *dh = (theta * (36.0 * theta + 48.0) + 10.0) / (den * den);
      break;
    }
    case WV_SR_EULER_EOS_SYNGE:
      if (eos->vdim == 2) {
        double den = 1.0 + theta;
        *hm1 = theta * (2.0 + 3.0 * theta) / den;
        *dh = (2.0 + theta * (6.0 + 3.0 * theta)) / (den * den);
      } else {
        // Above the tables h is continued linearly with the slope at their end (the neglected
        // terms are below 1e-17 of h there).
        double tc = fmin(theta, SR_EULER_SYNGE_TMAX);
        int j = sr_euler_synge_piece(tc);
        double x = eos->synge_alpha[j] * tc + eos->synge_beta[j];
        double x2 = x * x, x4 = x2 * x2, x8 = x4 * x4;
        double g = sr_euler_poly12(eos->synge_g[j], x, x2, x4, x8);
        double dhv = sr_euler_poly12(eos->synge_dh[j], x, x2, x4, x8);
        *hm1 = tc * g + dhv * (theta - tc);
        *dh = dhv;
      }
      break;
  }
}

/**
 * F(theta) - F(theta0) of the Synge gas in one or three velocity dimensions, F the tabulated
 * regular part of its entropy function (gkyl_sr_euler_synge_tables.h). Within one piece of the
 * table the difference of the polynomial is (x - x0) times its quotient by (x - x0), which has no
 * cancellation for nearby temperatures. Above the tables F continues with the exact
 * d/2 (ln(theta/(1 + theta))) of its limit.
 *
 * @param eos Equation of state (Synge, vdim 1 or 3).
 * @param theta0 Reference Theta.
 * @param theta Theta.
 * @param dtheta theta - theta0.
 * @return F(theta) - F(theta0).
 */
GKYL_CU_DH static inline double
sr_euler_synge_dphi_reg(const struct sr_euler_eos *eos, double theta0, double theta, double dtheta)
{
  double t0 = fmin(theta0, SR_EULER_SYNGE_TMAX), t1 = fmin(theta, SR_EULER_SYNGE_TMAX);
  int j0 = sr_euler_synge_piece(t0), j1 = sr_euler_synge_piece(t1);
  double x0 = eos->synge_alpha[j0] * t0 + eos->synge_beta[j0];
  double x1 = eos->synge_alpha[j1] * t1 + eos->synge_beta[j1];
  double diff;
  if (j0 == j1) {
    const double *c = eos->synge_phi[j1];
    double b[SR_EULER_SYNGE_NCOEFF];
    b[SR_EULER_SYNGE_NCOEFF - 1] = c[SR_EULER_SYNGE_NCOEFF - 1];
    for (int k = SR_EULER_SYNGE_NCOEFF - 2; k >= 1; --k) {
      b[k] = c[k] + x1 * b[k + 1];
    }
    double q = b[SR_EULER_SYNGE_NCOEFF - 1];
    for (int k = SR_EULER_SYNGE_NCOEFF - 2; k >= 1; --k) {
      q = b[k] + x0 * q;
    }
    double dt = (theta <= SR_EULER_SYNGE_TMAX && theta0 <= SR_EULER_SYNGE_TMAX) ? dtheta : t1 - t0;
    diff = eos->synge_alpha[j1] * dt * q;
  } else {
    double x02 = x0 * x0, x04 = x02 * x02, x12 = x1 * x1, x14 = x12 * x12;
    diff = sr_euler_poly12(eos->synge_phi[j1], x1, x12, x14, x14 * x14) -
           sr_euler_poly12(eos->synge_phi[j0], x0, x02, x04, x04 * x04);
  }
  double above =
    log1p(1.0 / fmax(theta0, SR_EULER_SYNGE_TMAX)) - log1p(1.0 / fmax(theta, SR_EULER_SYNGE_TMAX));
  return diff + 0.5 * eos->vdim * above;
}

/**
 * Change of the entropy function phi, d phi/d Theta = (h' - 1)/Theta, between two temperatures:
 * phi(theta) - phi(theta0), formed without cancellation from del = ln(theta/theta0) and
 * dtheta = theta - theta0 = theta0 expm1(del). The specific entropy is phi(Theta) - ln rho up to a
 * constant, so a state of rest-frame density rho keeps its entropy when
 * phi(theta) - phi(theta0) = ln(rho/rho0).
 *
 * @param eos Equation of state.
 * @param theta0 Reference Theta.
 * @param del ln(theta/theta0).
 * @param theta Theta.
 * @param dtheta theta - theta0.
 * @return phi(theta) - phi(theta0).
 */
GKYL_CU_DH static inline double
sr_euler_eos_dphi(
  const struct sr_euler_eos *eos, double theta0, double del, double theta, double dtheta
)
{
  switch (eos->type) {
    case WV_SR_EULER_EOS_IDEAL:
      // phi = ln(Theta)/(gas_gamma - 1)
      return del / (eos->gas_gamma - 1.0);
    case WV_SR_EULER_EOS_RC:
      // phi = 3/2 ln(Theta) + 3/2 ln(3 Theta + 2) - 3/(3 Theta + 2)
      return 1.5 * del + 1.5 * log1p(3.0 * dtheta / (3.0 * theta0 + 2.0)) +
             9.0 * dtheta / ((3.0 * theta + 2.0) * (3.0 * theta0 + 2.0));
    default: {
      // Synge, d velocity dimensions: phi = h/Theta + (d - 1)/2 ln(Theta) + ln K_{(d+1)/2}(1/Theta)
      double lg = del + log1p(dtheta / (1.0 + theta0)); // ln(Theta (1 + Theta)), difference
      if (eos->vdim == 2) {
        // phi = ln(Theta) + ln(1 + Theta) - 1/(1 + Theta)
        return lg + dtheta / ((1.0 + theta) * (1.0 + theta0));
      }
      // phi = d/2 ln(Theta (1 + Theta)) + F(Theta), F tabulated
      return 0.5 * eos->vdim * lg + sr_euler_synge_dphi_reg(eos, theta0, theta, dtheta);
    }
  }
}

/**
 * Theta at a specific internal energy eps = h - 1 - Theta >= 0: exact for the ideal, RC and vdim 2
 * Synge gases, from a table (relative error below 2e-11) for the vdim 1 and 3 Synge gases.
 *
 * @param eos Equation of state.
 * @param eps Specific internal energy.
 * @return Theta.
 */
GKYL_CU_DH static inline double
sr_euler_eos_theta_of_eps(const struct sr_euler_eos *eos, double eps)
{
  double th = 0.0;
  switch (eos->type) {
    case WV_SR_EULER_EOS_IDEAL:
      th = (eos->gas_gamma - 1.0) * eps;
      break;
    case WV_SR_EULER_EOS_RC: {
      // Root of 9 Theta^2 + (3 - 3 eps) Theta - 2 eps = 0, in the form without cancellation.
      double b = 3.0 - 3.0 * eps, s = sqrt(b * b + 72.0 * eps);
      th = b >= 0.0 ? 4.0 * eps / fmax(b + s, DBL_MIN) : (s - b) / 18.0;
      break;
    }
    case WV_SR_EULER_EOS_SYNGE:
      if (eos->vdim == 2) {
        // Root of 2 Theta^2 + (1 - eps) Theta - eps = 0.
        double b = 1.0 - eps, s = sqrt(b * b + 8.0 * eps);
        th = b >= 0.0 ? 2.0 * eps / fmax(b + s, DBL_MIN) : (s - b) / 4.0;
      } else {
        // Above the table Theta/eps is held at its value at the end (its limit 1/vdim to 1e-9).
        double ec = fmin(eps, SR_EULER_SYNGE_TMAX);
        int j = sr_euler_synge_piece(ec);
        double x = eos->synge_alpha[j] * ec + eos->synge_beta[j];
        double x2 = x * x;
        th = eps * sr_euler_poly8(eos->synge_inv[j], x, x2, x2 * x2);
      }
      break;
  }
  return th;
}

/**
 * Sound speed squared, Theta h' / (h (h' - 1)).
 *
 * @param theta Theta.
 * @param h Specific enthalpy at theta.
 * @param dh h' at theta.
 * @return Sound speed squared.
 */
GKYL_CU_DH static inline double
sr_euler_cs2(double theta, double h, double dh)
{
  return theta * dh / (h * (dh - 1.0));
}

/**
 * The admissibility function q = tau - |S|^2/(D + sqrt(D^2 + |S|^2)): a state is admissible
 * (D > 0 and a physical root of the recovery) if and only if D > 0 and q > 0 (Wu & Tang 2015). q is
 * concave in the state.
 *
 * @param q Conserved state.
 * @return q.
 */
GKYL_CU_DH static inline double
sr_euler_q(const double *q)
{
  double s2 = q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
  return q[4] - s2 / (q[0] + sqrt(q[0] * q[0] + s2));
}

/**
 * Starting value of the primitive recovery: the smaller of the cold estimate, Theta at the
 * specific internal energy W_c q/D (exact for a gas at rest), and the ultra-relativistic closure
 * p = a_ur rho h (accurate when h >> 1).
 *
 * @param eos Equation of state.
 * @param q Conserved state, D > 0.
 * @return Starting value of Theta.
 */
GKYL_CU_DH static inline double
sr_euler_prim_guess(const struct sr_euler_eos *eos, const double *q)
{
  double D = q[0];
  double s2 = (q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) / (D * D);
  double s = sqrt(s2), t = q[4] / D;
  double wc = sqrt(1.0 + s2);
  double qd = t - s2 / (1.0 + wc);
  double th_cold = sr_euler_eos_theta_of_eps(eos, wc * fmax(qd, 0.0));
  double a = eos->a_ur, tp1 = t + 1.0, x = s / tp1;
  double v = 2.0 * x * (1.0 - a) / (1.0 + sqrt(fmax(1.0 - 4.0 * a * (1.0 - a) * x * x, 0.0)));
  double w2 = 1.0 / fmax(1.0 - v * v, DBL_EPSILON);
  double th_ur = a * tp1 / (w2 - a) * sqrt(w2);
  return fmin(th_cold, th_ur);
}

/**
 * Primitive variables from a conserved state by safeguarded Newton on the master function
 * f(Theta) = e W + Theta u^2/W + u^2/(1 + W) - tau/D, with u = |S|/(D h), W = sqrt(1 + u^2) and
 * e = h - 1 - Theta. f(0) = -q/D; f is increasing for any causal equation of state, so the root is
 * unique, and it lies in [0, tau/(k D)], a bracket set by the state alone. Every iterate stays in
 * the bracket, which shrinks with the sign of f at each iterate. A state with q <= 0 at round-off
 * returns the cold state Theta = 0. Converged when the residual is at round-off of its terms, the
 * step at round-off of Theta, or the bracket at round-off; the last Newton step is still taken.
 *
 * @param eos Equation of state.
 * @param q Conserved state [D, S_x, S_y, S_z, tau], D > 0.
 * @param th_start Starting value of Theta (held to the bracket), such as sr_euler_prim_guess or
 *   the Theta of a nearby state.
 * @param prim On output, the primitive variables.
 * @return Number of Newton steps taken.
 */
GKYL_CU_DH static inline int
sr_euler_prim_vars_from(
  const struct sr_euler_eos *eos, const double *q, double th_start, struct sr_euler_prim *prim
)
{
  double D = q[0];
  double s2 = (q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) / (D * D);
  double s = sqrt(s2), t = q[4] / D;
  double qd = t - s2 / (1.0 + sqrt(1.0 + s2)); // q/D
  double lo = 0.0, hi = fmax(t / eos->k, DBL_MIN);
  double th = fmin(fmax(th_start, 0.0), hi);

  int it = 0;
  // h and h' of the last Newton step; the final step is within the attainable accuracy. At
  // Theta = 0, h' = 1 + k for every equation of state here.
  double h = 1.0, dh = 1.0 + eos->k;
  if (qd > 0.0) {
    for (it = 1; it <= SR_EULER_PRIM_MAX_ITER; ++it) {
      double hm1;
      sr_euler_eos_hm1_dh(eos, th, &hm1, &dh);
      h = 1.0 + hm1;
      double uh = s / h, u2 = uh * uh, w = sqrt(1.0 + u2);
      double t0 = (hm1 - th) * w, t1 = th * u2 / w, t2 = u2 / (1.0 + w);
      double f = t0 + t1 + t2 - t;
      lo = f < 0.0 ? th : lo;
      hi = f > 0.0 ? th : hi;
      double fp = (dh * (1.0 - u2 / (w * w) * th / h) - 1.0) / w;
      double thn = th - f / fp;
      int out = !(thn > lo && thn < hi);
      thn = out ? (lo > 0.0 ? sqrt(lo * hi) : 0.5 * (lo + hi)) : thn;
      int conv = fabs(f) <= 4.0 * DBL_EPSILON * (t0 + t1 + t2 + t) ||
                 fabs(thn - th) <= 2.0 * DBL_EPSILON * th || (hi - lo) <= 2.0 * DBL_EPSILON * hi;
      th = (conv && out) ? th : thn;
      if (conv) {
        break;
      }
    }
  } else {
    th = 0.0;
  }

  double dhinv = 1.0 / (D * h);
  prim->u[0] = q[1] * dhinv;
  prim->u[1] = q[2] * dhinv;
  prim->u[2] = q[3] * dhinv;
  prim->w = sqrt(1.0 + prim->u[0] * prim->u[0] + prim->u[1] * prim->u[1] + prim->u[2] * prim->u[2]);
  prim->rho = D / prim->w;
  prim->theta = th;
  prim->h = h;
  prim->cs2 = sr_euler_cs2(th, h, dh);
  return it;
}

/**
 * Primitive variables from a conserved state (sr_euler_prim_vars_from) from the starting value
 * sr_euler_prim_guess.
 *
 * @param eos Equation of state.
 * @param q Conserved state [D, S_x, S_y, S_z, tau], D > 0.
 * @param prim On output, the primitive variables.
 * @return Number of Newton steps taken.
 */
GKYL_CU_DH static inline int
sr_euler_prim_vars(const struct sr_euler_eos *eos, const double *q, struct sr_euler_prim *prim)
{
  return sr_euler_prim_vars_from(eos, q, sr_euler_prim_guess(eos, q), prim);
}

/**
 * Conserved state from primitive variables (tau without the rest-mass cancellation).
 *
 * @param eos Equation of state.
 * @param rho Rest-frame mass density.
 * @param theta Theta = p/rho.
 * @param u Spatial four-velocity (3 components).
 * @param q On output, [D, S_x, S_y, S_z, tau].
 */
GKYL_CU_DH static inline void
sr_euler_cons_vars(
  const struct sr_euler_eos *eos, double rho, double theta, const double *u, double *q
)
{
  double hm1, dh;
  sr_euler_eos_hm1_dh(eos, theta, &hm1, &dh);
  double u2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2], w = sqrt(1.0 + u2);
  double D = rho * w, Dh = D * (1.0 + hm1);
  q[0] = D;
  q[1] = Dh * u[0];
  q[2] = Dh * u[1];
  q[3] = Dh * u[2];
  q[4] = D * ((hm1 - theta) * w + theta * u2 / w + u2 / (1.0 + w));
}

/**
 * Flux in the x direction (the normal of the local frame).
 *
 * @param q Conserved state.
 * @param prim Primitive variables of q.
 * @param flux On output, the flux.
 */
GKYL_CU_DH static inline void
sr_euler_flux(const double *q, const struct sr_euler_prim *prim, double *flux)
{
  double vx = prim->u[0] / prim->w, p = prim->rho * prim->theta;
  flux[0] = q[0] * vx;
  flux[1] = q[1] * vx + p;
  flux[2] = q[2] * vx;
  flux[3] = q[3] * vx;
  flux[4] = (q[4] + p) * vx;
}

/**
 * Characteristic speeds lambda- and lambda+ in the x direction, with the tangential velocity:
 * (v_x (1 - c^2) -+ c sqrt((1 - v^2)(1 - v_x^2 - c^2 v_t^2)))/(1 - v^2 c^2), written without the
 * cancellations at |v| -> 1.
 *
 * @param prim Primitive variables.
 * @param lm On output, lambda-.
 * @param lp On output, lambda+.
 */
GKYL_CU_DH static inline void
sr_euler_speeds(const struct sr_euler_prim *prim, double *lm, double *lp)
{
  double c2 = prim->cs2, winv = 1.0 / prim->w, vx = prim->u[0] * winv;
  double vt2 = (prim->u[1] * prim->u[1] + prim->u[2] * prim->u[2]) * winv * winv;
  double rad = sqrt(c2) * winv * sqrt(winv * winv + vt2 * (1.0 - c2));
  double den = (1.0 - c2) + c2 * winv * winv;
  *lm = (vx * (1.0 - c2) - rad) / den;
  *lp = (vx * (1.0 - c2) + rad) / den;
}

/**
 * Largest |lambda| of a state in the x direction.
 *
 * @param prim Primitive variables.
 * @return Largest absolute characteristic speed.
 */
GKYL_CU_DH static inline double
sr_euler_max_abs_speed_prim(const struct sr_euler_prim *prim)
{
  double lm, lp;
  sr_euler_speeds(prim, &lm, &lp);
  return fmax(fabs(lm), fabs(lp));
}

/**
 * Largest theta in [0, 1] for which uc + theta (ut - uc) keeps D and q above 1e-10 of their values
 * at uc (uc admissible). q is concave, so its chord bound is safe; D is linear.
 *
 * @param uc Admissible state.
 * @param ut Target state.
 * @return theta.
 */
GKYL_CU_DH static inline double
sr_euler_theta_to_admissible(const double *uc, const double *ut)
{
  const double r = 1.0 - 1.0e-10;
  double dc = uc[0], qc = sr_euler_q(uc), qt = sr_euler_q(ut);
  double td = dc * r / fmax(dc - ut[0], dc * r);
  double tq = qc * r / fmax(qc - qt, qc * r);
  return fmin(td, tq);
}

/**
 * Common part of the Riemann solvers: primitive variables, fluxes and characteristic speeds of the
 * left and right states.
 *
 * @param eos Equation of state.
 * @param ql Left state.
 * @param qr Right state.
 * @param pl On output, primitive variables of ql.
 * @param pr On output, primitive variables of qr.
 * @param fl On output, flux of ql.
 * @param fr On output, flux of qr.
 * @param lam On output, [lambda-(ql), lambda+(ql), lambda-(qr), lambda+(qr)].
 */
GKYL_CU_DH static inline void
sr_euler_riemann_sides(
  const struct sr_euler_eos *eos, const double *ql, const double *qr, struct sr_euler_prim *pl,
  struct sr_euler_prim *pr, double *fl, double *fr, double *lam
)
{
  sr_euler_prim_vars(eos, ql, pl);
  sr_euler_prim_vars(eos, qr, pr);
  sr_euler_flux(ql, pl, fl);
  sr_euler_flux(qr, pr, fr);
  sr_euler_speeds(pl, &lam[0], &lam[1]);
  sr_euler_speeds(pr, &lam[2], &lam[3]);
}

/**
 * Lax waves: two waves at -+alpha, alpha the largest |lambda| of the two states (floored at DBL_MIN
 * for a pair of cold states at rest).
 *
 * @param ql Left state.
 * @param qr Right state.
 * @param fl Flux of ql.
 * @param fr Flux of qr.
 * @param lam Characteristic speeds of the two states (see sr_euler_riemann_sides).
 * @param waves On output, 2 waves.
 * @param s On output, 2 speeds.
 * @return Largest absolute wave speed.
 */
GKYL_CU_DH static inline double
sr_euler_lax_waves(
  const double *ql, const double *qr, const double *fl, const double *fr, const double *lam,
  double *waves, double *s
)
{
  double amax =
    fmax(fmax(fmax(fabs(lam[0]), fabs(lam[1])), fmax(fabs(lam[2]), fabs(lam[3]))), DBL_MIN);
  for (int i = 0; i < 5; ++i) {
    waves[i] = 0.5 * ((qr[i] - ql[i]) - (fr[i] - fl[i]) / amax);
    waves[5 + i] = 0.5 * ((qr[i] - ql[i]) + (fr[i] - fl[i]) / amax);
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
sr_euler_wave_lax(
  const struct gkyl_wv_eqn *eqn, const double *ql, const double *qr, double *waves, double *s
)
{
  const struct wv_sr_euler *wv = container_of(eqn, struct wv_sr_euler, eqn);
  struct sr_euler_prim pl, pr;
  double fl[5], fr[5], lam[4];
  sr_euler_riemann_sides(&wv->eos, ql, qr, &pl, &pr, fl, fr, lam);
  return sr_euler_lax_waves(ql, qr, fl, fr, lam, waves, s);
}

/**
 * Davis wave speeds lambda_L = min lambda-, lambda_R = max lambda+, widened by 1e-8 of the largest
 * speed, and the HLL state. The HLL state divides the flux jump by the bracket width, which is
 * near zero in a cold ultra-relativistic flow; the widening bounds the waves that a last-bit
 * difference of the two fluxes gives there, and changes the flux by 1e-8 of the dissipation where
 * the bracket straddles zero. The state is written as
 * q_l + (lambda_R (q_r - q_l) - (f_r - f_l))/(lambda_R - lambda_L), which is q_l when the states
 * are equal and keeps its digits in narrow brackets.
 *
 * @param ql Left state.
 * @param qr Right state.
 * @param fl Flux of ql.
 * @param fr Flux of qr.
 * @param lam Characteristic speeds of the two states (see sr_euler_riemann_sides).
 * @param sl On output, lambda_L.
 * @param sr On output, lambda_R.
 * @param qh On output, the HLL state.
 */
GKYL_CU_DH static inline void
sr_euler_hll_state(
  const double *ql, const double *qr, const double *fl, const double *fr, const double *lam,
  double *sl, double *sr, double *qh
)
{
  double lm = fmin(lam[0], lam[2]), lp = fmax(lam[1], lam[3]);
  double m = 1.0e-8 * fmax(fabs(lm), fabs(lp)) + DBL_MIN;
  *sl = lm - m;
  *sr = lp + m;
  double dlinv = 1.0 / (*sr - *sl);
  for (int i = 0; i < 5; ++i) {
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
 * @param lam Characteristic speeds of the two states (see sr_euler_riemann_sides).
 * @param waves On output, 2 waves.
 * @param s On output, 2 speeds.
 * @return Largest absolute wave speed.
 */
GKYL_CU_DH static inline double
sr_euler_hll_waves(
  const double *ql, const double *qr, const double *fl, const double *fr, const double *lam,
  double *waves, double *s
)
{
  double qh[5];
  sr_euler_hll_state(ql, qr, fl, fr, lam, &s[0], &s[1], qh);
  for (int i = 0; i < 5; ++i) {
    waves[i] = qh[i] - ql[i];
    waves[5 + i] = qr[i] - qh[i];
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
sr_euler_wave_hll(
  const struct gkyl_wv_eqn *eqn, const double *ql, const double *qr, double *waves, double *s
)
{
  const struct wv_sr_euler *wv = container_of(eqn, struct wv_sr_euler, eqn);
  struct sr_euler_prim pl, pr;
  double fl[5], fr[5], lam[4];
  sr_euler_riemann_sides(&wv->eos, ql, qr, &pl, &pr, fl, fr, lam);
  return sr_euler_hll_waves(ql, qr, fl, fr, lam, waves, s);
}

/**
 * Star state of Mignone & Bodo (2005) eq. (16) on one side, in [D, S, tau], from the common
 * lambda* and p*.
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
sr_euler_hllc_star(
  const double *q, const struct sr_euler_prim *prim, double lam, double inv, double ls, double ps,
  double *qs
)
{
  double vx = prim->u[0] / prim->w, p = prim->rho * prim->theta, lv = lam - vx;
  double e = q[4] + q[0];
  qs[0] = q[0] * lv * inv;
  qs[1] = (q[1] * lv + ps - p) * inv;
  qs[2] = q[2] * lv * inv;
  qs[3] = q[3] * lv * inv;
  qs[4] = (e * lv + ps * ls - p * vx) * inv - qs[0];
}

/**
 * HLLC waves (Mignone & Bodo 2005, with the sign of their eq. (17) corrected). lambda* is the
 * stable root of their eq. (18), clamped into the HLL bracket with a margin of at least a few ulps
 * of the speeds; p* is that of the HLL relation p* = F_mx - lambda* F_E for both sides, so the
 * three-wave decomposition is conservative for any lambda*. The star states are scaled toward the
 * HLL state by one theta in [0, 1], which keeps the decomposition conservative: the largest theta
 * that keeps both admissible, capped by a conditioning factor that goes to 0 as the distance of
 * lambda* to an outer speed falls to 1e-6 of the largest speed. theta = 1 is HLLC and theta = 0 is
 * HLL; theta < 1 guards round-off in cold, ultra-relativistic, high-contrast pairs.
 *
 * @param ql Left state.
 * @param qr Right state.
 * @param pl Primitive variables of ql.
 * @param pr Primitive variables of qr.
 * @param fl Flux of ql.
 * @param fr Flux of qr.
 * @param lam Characteristic speeds of the two states (see sr_euler_riemann_sides).
 * @param waves On output, 3 waves.
 * @param s On output, 3 speeds.
 * @return Largest absolute wave speed.
 */
GKYL_CU_DH static inline double
sr_euler_hllc_waves(
  const double *ql, const double *qr, const struct sr_euler_prim *pl,
  const struct sr_euler_prim *pr, const double *fl, const double *fr, const double *lam,
  double *waves, double *s
)
{
  double qh[5], fh[5];
  double sl, sr, ls;
  sr_euler_hll_state(ql, qr, fl, fr, lam, &sl, &sr, qh);
  double dl = sr - sl;
  // HLL flux from the jump condition across lambda_L.
  for (int i = 0; i < 5; ++i) {
    fh[i] = fl[i] + sl * (qh[i] - ql[i]);
  }

  // lambda*: minus root of F_E lambda^2 - (E + F_mx) lambda + m_x = 0 (HLL averages, E = tau + D).
  double eh = qh[4] + qh[0], feh = fh[4] + fh[0];
  double a = feh, b = -(eh + fh[1]), c = qh[1];
  ls = 2.0 * c / fmax(-b + sqrt(fmax(b * b - 4.0 * a * c, 0.0)), DBL_MIN);
  double lmax = fmax(fabs(sl), fabs(sr));
  double m = 1.0e-12 * dl + 8.0 * DBL_EPSILON * lmax;
  ls = fmin(fmax(ls, sl + m), sr - m);
  double ps = fh[1] - ls * feh;

  // Conditioning: the star states carry 1/(lambda - lambda*), so their round-off is about
  // eps |lambda|/(lambda - lambda*). th_cond goes from 1 to 0 as the smaller distance of
  // lambda* to an outer speed falls from 2e-6 to 1e-6 of the largest speed (cold,
  // ultra-relativistic brackets), keeping that round-off below about 1e-10 of the state.
  double r = fmin(ls - sl, sr - ls);
  double th_cond = fmin(fmax(r / (1.0e-6 * lmax + DBL_MIN) - 1.0, 0.0), 1.0);
  int use_star = th_cond > 0.0;
  double qsl[5], qsr[5];
  sr_euler_hllc_star(ql, pl, sl, 1.0 / (use_star ? sl - ls : 1.0), ls, ps, qsl);
  sr_euler_hllc_star(qr, pr, sr, 1.0 / (use_star ? sr - ls : 1.0), ls, ps, qsr);
  int ok = qh[0] > 0.0 && sr_euler_q(qh) > 0.0 && use_star;
  double th = fmin(sr_euler_theta_to_admissible(qh, qsl), sr_euler_theta_to_admissible(qh, qsr));
  th = ok ? fmin(fmin(fmax(th, 0.0), 1.0), th_cond) : 0.0;
  for (int i = 0; i < 5; ++i) {
    qsl[i] = qh[i] + th * (qsl[i] - qh[i]);
    qsr[i] = qh[i] + th * (qsr[i] - qh[i]);
    waves[i] = qsl[i] - ql[i];
    waves[5 + i] = qsr[i] - qsl[i];
    waves[10 + i] = qr[i] - qsr[i];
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
sr_euler_wave_hllc(
  const struct gkyl_wv_eqn *eqn, const double *ql, const double *qr, double *waves, double *s
)
{
  const struct wv_sr_euler *wv = container_of(eqn, struct wv_sr_euler, eqn);
  struct sr_euler_prim pl, pr;
  double fl[5], fr[5], lam[4];
  sr_euler_riemann_sides(&wv->eos, ql, qr, &pl, &pr, fl, fr, lam);
  return sr_euler_hllc_waves(ql, qr, &pl, &pr, fl, fr, lam, waves, s);
}

// Eigensystem of the flux Jacobian at the primitive variables of a state, for any equation of
// state. The acoustic eigenvectors of speeds lambda-+ are
// r-+ = [1, h W A lambda, h W v_y, h W v_z, h W A - 1], A = (1 - v_x^2)/(1 - v_x lambda) (Donat,
// Font, Ibanez & Marquina 1998). Across the three waves of speed v_x (entropy and shear) the
// pressure and v_x are continuous: their eigenvectors are the derivatives of the state along the
// rest-frame density rho, v_y and v_z at fixed p and v_x,
//   d/drho = [W, g W^2 v, g W^2 - W], g = h - Theta h',
//   d/dv_k = [rho W^3 v_k, rho h (2 W^4 v_k v + W^2 e_k), rho W^3 v_k (2 h W - 1)].
// The terms with the rest mass (dp along dD, h W A - 1, g W^2 - W) are written without its
// cancellation.
struct sr_euler_eig {
  double lm, lp; // Acoustic speeds lambda- and lambda+.
  double vx, vy, vz; // Velocity.
  double v2; // |v|^2.
  double winv; // 1/W.
  double rh; // 1/h.
  double rrhohW2; // 1/(rho h W^2).
  double pE, pS, pD; // dp = pE dtau - pS v.dS + pD dD.
  // dv_x (mat_a, mat_b) and dp (mat_c, mat_d) of the acoustic eigenvectors r-, r+, and the
  // reciprocal of the determinant of this 2 x 2 system.
  double mat_a, mat_b, mat_c, mat_d, rdet;
  double r_m[5], r_p[5]; // Acoustic eigenvectors.
  double r_rho[5], r_vy[5], r_vz[5]; // Eigenvectors of the waves of speed v_x.
};

/**
 * Linearized change of the pressure of a jump of the state,
 * dp = [(kt + c2 v^2) dE - (kt + c2) v.dS + h (c2 - kt) dD/W]/(1 - c2 v^2), dE = dtau + dD,
 * kt = 1/(h' - 1).
 *
 * @param eig Eigensystem.
 * @param dq Jump of the state.
 * @return dp.
 */
GKYL_CU_DH static inline double
sr_euler_eig_dp(const struct sr_euler_eig *eig, const double *dq)
{
  return eig->pE * dq[4] - eig->pS * (eig->vx * dq[1] + eig->vy * dq[2] + eig->vz * dq[3]) +
         eig->pD * dq[0];
}

/**
 * Linearized change of v_x of a jump of the state, dv_x = (dS_x - v_x (dE + dp))/(rho h W^2).
 *
 * @param eig Eigensystem.
 * @param dq Jump of the state.
 * @param dp Linearized change of the pressure of the jump (sr_euler_eig_dp).
 * @return dv_x.
 */
GKYL_CU_DH static inline double
sr_euler_eig_dvx(const struct sr_euler_eig *eig, const double *dq, double dp)
{
  return (dq[1] - eig->vx * (dq[4] + dq[0] + dp)) * eig->rrhohW2;
}

/**
 * Eigensystem of the flux Jacobian at a state (recovers its primitive variables).
 *
 * @param eos Equation of state.
 * @param q State.
 * @param eig On output, the eigensystem.
 */
GKYL_CU_DH static inline void
sr_euler_eig_state(const struct sr_euler_eos *eos, const double *q, struct sr_euler_eig *eig)
{
  struct sr_euler_prim pc;
  sr_euler_prim_vars(eos, q, &pc);
  double hm1, dh;
  sr_euler_eos_hm1_dh(eos, pc.theta, &hm1, &dh);
  const double h = 1.0 + hm1;
  const double c2 = sr_euler_cs2(pc.theta, h, dh);
  const double kt = 1.0 / (dh - 1.0);
  const double W = pc.w;
  const double winv = 1.0 / W;
  const double u2 = pc.u[0] * pc.u[0] + pc.u[1] * pc.u[1] + pc.u[2] * pc.u[2];
  const double wm1 = u2 / (W + 1.0);
  const double vx = pc.u[0] * winv;
  const double vy = pc.u[1] * winv;
  const double vz = pc.u[2] * winv;
  const double v2 = u2 * winv * winv;
  const double vt2 = (pc.u[1] * pc.u[1] + pc.u[2] * pc.u[2]) * winv * winv;
  const double rhohW2 = pc.rho * h * W * W;
  eig->vx = vx;
  eig->vy = vy;
  eig->vz = vz;
  eig->v2 = v2;
  eig->winv = winv;
  eig->rh = 1.0 / h;
  eig->rrhohW2 = 1.0 / rhohW2;
  // dp = pE dtau - pS v.dS + pD dD.
  const double rden = 1.0 / (1.0 - c2 * v2);
  eig->pE = (kt + c2 * v2) * rden;
  eig->pS = (kt + c2) * rden;
  eig->pD = (kt * (wm1 - hm1) * winv + c2 * (v2 + h * winv)) * rden;
  // Acoustic speeds and eigenvectors.
  const double rad = sqrt(c2) * winv * sqrt(winv * winv + vt2 * (1.0 - c2));
  const double lden = 1.0 / ((1.0 - c2) + c2 * winv * winv);
  const double lm = (vx * (1.0 - c2) - rad) * lden;
  const double lp = (vx * (1.0 - c2) + rad) * lden;
  const double hW = h * W;
  const double onemvx2 = winv * winv + vt2;
  const double dm = 1.0 / (1.0 - vx * lm);
  const double dpp = 1.0 / (1.0 - vx * lp);
  const double A_m = onemvx2 * dm;
  const double A_p = onemvx2 * dpp;
  eig->lm = lm;
  eig->lp = lp;
  eig->r_m[0] = 1.0;
  eig->r_m[1] = hW * A_m * lm;
  eig->r_m[2] = hW * vy;
  eig->r_m[3] = hW * vz;
  eig->r_m[4] = (hm1 * W + wm1) * A_m + vx * (lm - vx) * dm;
  eig->r_p[0] = 1.0;
  eig->r_p[1] = hW * A_p * lp;
  eig->r_p[2] = hW * vy;
  eig->r_p[3] = hW * vz;
  eig->r_p[4] = (hm1 * W + wm1) * A_p + vx * (lp - vx) * dpp;
  // dv_x and dp of the acoustic eigenvectors: the 2 x 2 system of the acoustic amplitudes.
  eig->mat_c = sr_euler_eig_dp(eig, eig->r_m);
  eig->mat_d = sr_euler_eig_dp(eig, eig->r_p);
  eig->mat_a = sr_euler_eig_dvx(eig, eig->r_m, eig->mat_c);
  eig->mat_b = sr_euler_eig_dvx(eig, eig->r_p, eig->mat_d);
  eig->rdet = 1.0 / (eig->mat_a * eig->mat_d - eig->mat_b * eig->mat_c);
  // Eigenvectors of speed v_x: d/drho, d/dv_y, d/dv_z at fixed p, v_x.
  const double gW2 = (1.0 + hm1 - pc.theta * dh) * W * W;
  const double rho_w = pc.rho * W;
  const double rhoh2W4 = 2.0 * rhohW2 * W * W;
  const double tw = 2.0 * hW - 1.0;
  eig->r_rho[0] = W;
  eig->r_rho[1] = gW2 * vx;
  eig->r_rho[2] = gW2 * vy;
  eig->r_rho[3] = gW2 * vz;
  eig->r_rho[4] = W * ((hm1 - pc.theta * dh) * W + wm1);
  eig->r_vy[0] = rho_w * W * W * vy;
  eig->r_vy[1] = rhoh2W4 * vy * vx;
  eig->r_vy[2] = rhoh2W4 * vy * vy + rhohW2;
  eig->r_vy[3] = rhoh2W4 * vy * vz;
  eig->r_vy[4] = rho_w * W * W * vy * tw;
  eig->r_vz[0] = rho_w * W * W * vz;
  eig->r_vz[1] = rhoh2W4 * vz * vx;
  eig->r_vz[2] = rhoh2W4 * vz * vy;
  eig->r_vz[3] = rhoh2W4 * vz * vz + rhohW2;
  eig->r_vz[4] = rho_w * W * W * vz * tw;
}

/**
 * Speeds of the 5 characteristic waves, in the order of their amplitudes (sr_euler_char_amp).
 *
 * @param eig Eigensystem.
 * @param s On output, the 5 speeds.
 */
GKYL_CU_DH static inline void
sr_euler_char_speeds(const struct sr_euler_eig *eig, double *s)
{
  s[0] = eig->lm;
  s[1] = eig->lp;
  s[2] = eig->vx;
  s[3] = eig->vx;
  s[4] = eig->vx;
}

/**
 * Amplitudes of the 5 characteristic waves of a jump: [acoustic wave lambda-, acoustic wave
 * lambda+, drho, dv_y, dv_z of the waves of speed v_x]. The acoustic amplitudes follow from the
 * linearized changes of v_x and p alone (the waves of speed v_x change neither), by the 2 x 2
 * solve on their values for the acoustic eigenvectors; the other three are the linearized changes
 * of rho, v_y and v_z of the rest, m = dq - a- r- - a+ r+:
 * drho = m_D/W + (v^2 m_E - v.m_S)/h, dv_k = (m_S_k - v_k m_E)/(rho h W^2). The two acoustic
 * amplitudes have mirror-image formulas. sr_euler_char_recomp is the inverse.
 *
 * @param eig Eigensystem.
 * @param dq Jump of the state (5 components).
 * @param amp On output, the 5 amplitudes.
 */
GKYL_CU_DH static inline void
sr_euler_char_amp(const struct sr_euler_eig *eig, const double *dq, double *amp)
{
  const double dpr = sr_euler_eig_dp(eig, dq);
  const double dvx = sr_euler_eig_dvx(eig, dq, dpr);
  amp[0] = (eig->mat_d * dvx - eig->mat_b * dpr) * eig->rdet;
  amp[1] = (eig->mat_a * dpr - eig->mat_c * dvx) * eig->rdet;
  double m[5];
  for (int i = 0; i < 5; ++i) {
    m[i] = dq[i] - (amp[0] * eig->r_m[i] + amp[1] * eig->r_p[i]);
  }
  const double mE = m[4] + m[0];
  amp[2] = m[0] * eig->winv +
           (eig->v2 * mE - (eig->vx * m[1] + eig->vy * m[2] + eig->vz * m[3])) * eig->rh;
  amp[3] = (m[2] - eig->vy * mE) * eig->rrhohW2;
  amp[4] = (m[3] - eig->vz * mE) * eig->rrhohW2;
}

/**
 * Jump of the state from the amplitudes of its 5 characteristic waves (inverse of
 * sr_euler_char_amp).
 *
 * @param eig Eigensystem.
 * @param amp Amplitudes (5).
 * @param dq On output, the jump of the state.
 */
GKYL_CU_DH static inline void
sr_euler_char_recomp(const struct sr_euler_eig *eig, const double *amp, double *dq)
{
  for (int i = 0; i < 5; ++i) {
    dq[i] = amp[0] * eig->r_m[i] + amp[1] * eig->r_p[i] + amp[2] * eig->r_rho[i] +
            amp[3] * eig->r_vy[i] + amp[4] * eig->r_vz[i];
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
sr_euler_qfluct_waves(int nwaves, const double *waves, const double *s, double *amdq, double *apdq)
{
  for (int i = 0; i < 5; ++i) {
    amdq[i] = 0.0;
    apdq[i] = 0.0;
  }
  for (int k = 0; k < nwaves; ++k) {
    double sm = fmin(0.0, s[k]), sp = fmax(0.0, s[k]);
    for (int i = 0; i < 5; ++i) {
      amdq[i] += sm * waves[5 * k + i];
      apdq[i] += sp * waves[5 * k + i];
    }
  }
}

// Numerical flux F(q_l) + amdq of a Riemann solver between two states in the frame of an interface
// (x along the normal), the type of the functions sr_euler_numerical_flux_<solver>: the equation of state, the two
// states, and on output the numerical flux. Returns the largest absolute wave speed. The primitive
// variables of each state are recovered once: the flux of the DG surface terms.
typedef double (*sr_euler_numerical_flux_t)(
  const struct sr_euler_eos *eos, const double *ql, const double *qr, double *flux
);

GKYL_CU_DH static inline double
sr_euler_numerical_flux_hllc(
  const struct sr_euler_eos *eos, const double *ql, const double *qr, double *flux
)
{
  struct sr_euler_prim pl, pr;
  double fl[5], fr[5], lam[4], waves[15], s[3], amdq[5], apdq[5];
  sr_euler_riemann_sides(eos, ql, qr, &pl, &pr, fl, fr, lam);
  double smax = sr_euler_hllc_waves(ql, qr, &pl, &pr, fl, fr, lam, waves, s);
  sr_euler_qfluct_waves(3, waves, s, amdq, apdq);
  for (int i = 0; i < 5; ++i) {
    flux[i] = fl[i] + amdq[i];
  }
  return smax;
}

GKYL_CU_DH static inline double
sr_euler_numerical_flux_hll(
  const struct sr_euler_eos *eos, const double *ql, const double *qr, double *flux
)
{
  struct sr_euler_prim pl, pr;
  double fl[5], fr[5], lam[4], waves[15], s[3], amdq[5], apdq[5];
  sr_euler_riemann_sides(eos, ql, qr, &pl, &pr, fl, fr, lam);
  double smax = sr_euler_hll_waves(ql, qr, fl, fr, lam, waves, s);
  sr_euler_qfluct_waves(2, waves, s, amdq, apdq);
  for (int i = 0; i < 5; ++i) {
    flux[i] = fl[i] + amdq[i];
  }
  return smax;
}

GKYL_CU_DH static inline double
sr_euler_numerical_flux_lax(
  const struct sr_euler_eos *eos, const double *ql, const double *qr, double *flux
)
{
  struct sr_euler_prim pl, pr;
  double fl[5], fr[5], lam[4], waves[15], s[3], amdq[5], apdq[5];
  sr_euler_riemann_sides(eos, ql, qr, &pl, &pr, fl, fr, lam);
  double smax = sr_euler_lax_waves(ql, qr, fl, fr, lam, waves, s);
  sr_euler_qfluct_waves(2, waves, s, amdq, apdq);
  for (int i = 0; i < 5; ++i) {
    flux[i] = fl[i] + amdq[i];
  }
  return smax;
}

/**
 * Numerical flux function of a Riemann solver (sr_euler_numerical_flux_<solver>).
 *
 * @param rp_type Riemann solver.
 * @return Its numerical flux function.
 */
GKYL_CU_DH static inline sr_euler_numerical_flux_t
sr_euler_numerical_flux_func(enum gkyl_wv_sr_euler_rp rp_type)
{
  switch (rp_type) {
    case WV_SR_EULER_RP_HLL:
      return sr_euler_numerical_flux_hll;
    case WV_SR_EULER_RP_LAX:
      return sr_euler_numerical_flux_lax;
    default:
      return sr_euler_numerical_flux_hllc;
  }
}

/**
 * Numerical flux through a face of a copy or reflecting edge of the domain, in the frame of the
 * face (x along its normal, which points from the lower to the upper side), times the area element
 * of the face: the numerical flux between the state of the boundary cell and, on a copy edge, the
 * exterior state or, at a reflecting wall, the state with its normal momentum reversed (the image
 * of the ghost cell of a reflecting wall, sr_euler_wall).
 *
 * @param numerical_flux Numerical flux function of the Riemann solver.
 * @param eos Equation of state.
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
sr_euler_edge_numerical_flux(
  sr_euler_numerical_flux_t numerical_flux, const struct sr_euler_eos *eos, double lenr,
  int edge_sign, int is_wall, const double *q, const double *q_ext, double *flux
)
{
  const double q_mirror[5] = {q[0], -q[1], q[2], q[3], q[4]};
  const double *q_out = is_wall ? q_mirror : q_ext;
  const double *ql = edge_sign < 0 ? q_out : q;
  const double *qr = edge_sign < 0 ? q : q_out;
  double s = numerical_flux(eos, ql, qr, flux);
  for (int i = 0; i < 5; ++i) {
    flux[i] *= lenr;
  }
  return lenr * s;
}

// Waves of each solver with the low-order fluxes of wave propagation (Lax), and their fluctuations.

GKYL_CU_DH static double
sr_euler_wave_lax_l(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *delta, const double *ql, const double *qr, double phil,
  double phir, double *waves, double *s
)
{
  return sr_euler_wave_lax(eqn, ql, qr, waves, s);
}

GKYL_CU_DH static void
sr_euler_qfluct_lax_l(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *ql, const double *qr, double phil, double phir,
  const double *waves, const double *s, double *amdq, double *apdq
)
{
  sr_euler_qfluct_waves(2, waves, s, amdq, apdq);
}

GKYL_CU_DH static double
sr_euler_wave_hll_l(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *delta, const double *ql, const double *qr, double phil,
  double phir, double *waves, double *s
)
{
  return type == GKYL_WV_HIGH_ORDER_FLUX ? sr_euler_wave_hll(eqn, ql, qr, waves, s) :
                                           sr_euler_wave_lax(eqn, ql, qr, waves, s);
}

GKYL_CU_DH static void
sr_euler_qfluct_hll_l(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *ql, const double *qr, double phil, double phir,
  const double *waves, const double *s, double *amdq, double *apdq
)
{
  sr_euler_qfluct_waves(2, waves, s, amdq, apdq);
}

GKYL_CU_DH static double
sr_euler_wave_hllc_l(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *delta, const double *ql, const double *qr, double phil,
  double phir, double *waves, double *s
)
{
  if (type == GKYL_WV_HIGH_ORDER_FLUX) {
    return sr_euler_wave_hllc(eqn, ql, qr, waves, s);
  }
  // Lax in the first two waves, a zero third wave.
  double amax = sr_euler_wave_lax(eqn, ql, qr, waves, s);
  for (int i = 0; i < 5; ++i) {
    waves[10 + i] = 0.0;
  }
  s[2] = 0.0;
  return amax;
}

GKYL_CU_DH static void
sr_euler_qfluct_hllc_l(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *ql, const double *qr, double phil, double phir,
  const double *waves, const double *s, double *amdq, double *apdq
)
{
  sr_euler_qfluct_waves(3, waves, s, amdq, apdq);
}

GKYL_CU_DH static double
sr_euler_flux_jump(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, const double *ql,
  const double *qr, double *flux_jump
)
{
  const struct wv_sr_euler *wv = container_of(eqn, struct wv_sr_euler, eqn);
  struct sr_euler_prim pl, pr;
  double fl[5], fr[5], lam[4];
  sr_euler_riemann_sides(&wv->eos, ql, qr, &pl, &pr, fl, fr, lam);
  for (int i = 0; i < 5; ++i) {
    flux_jump[i] = fr[i] - fl[i];
  }
  return fmax(fmax(fabs(lam[0]), fabs(lam[1])), fmax(fabs(lam[2]), fabs(lam[3])));
}

// Flux of a state through a face of the grid (wv_flux_t): the flux in the frame of the face times
// the area of the face per unit area in the computational coordinates.
GKYL_CU_DH static inline void
sr_euler_face_flux(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  const double *qlocal, double *flux
)
{
  const struct wv_sr_euler *sr_euler = container_of(eqn, struct wv_sr_euler, eqn);
  struct sr_euler_prim prim;
  sr_euler_prim_vars(&sr_euler->eos, qlocal, &prim);
  sr_euler_flux(qlocal, &prim, flux);
  for (int i = 0; i < 5; ++i) {
    flux[i] *= geom->lenr[dir];
  }
}

GKYL_CU_DH static bool
sr_euler_check_inv(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, const double *q
)
{
  return q[0] > 0.0 && sr_euler_q(q) > 0.0;
}

GKYL_CU_DH static double
sr_euler_max_speed(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, const double *q
)
{
  const struct wv_sr_euler *wv = container_of(eqn, struct wv_sr_euler, eqn);
  struct sr_euler_prim prim;
  sr_euler_prim_vars(&wv->eos, q, &prim);
  return sr_euler_max_abs_speed_prim(&prim);
}

// D and tau are scalars; S rotates.
GKYL_CU_DH static inline void
sr_euler_frame_rot_to_local(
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

GKYL_CU_DH static inline void
sr_euler_frame_rot_to_global(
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

// Rotations of the wave equation object.
GKYL_CU_DH static inline void
sr_euler_rot_to_local(
  const struct gkyl_wv_eqn *eqn, const double *tau1, const double *tau2, const double *norm,
  const double *GKYL_RESTRICT qglobal, double *GKYL_RESTRICT qlocal
)
{
  sr_euler_frame_rot_to_local(tau1, tau2, norm, qglobal, qlocal);
}

GKYL_CU_DH static inline void
sr_euler_rot_to_global(
  const struct gkyl_wv_eqn *eqn, const double *tau1, const double *tau2, const double *norm,
  const double *GKYL_RESTRICT qlocal, double *GKYL_RESTRICT qglobal
)
{
  sr_euler_frame_rot_to_global(tau1, tau2, norm, qlocal, qglobal);
}

// Reflecting wall (in the local frame): the normal momentum changes sign.
GKYL_CU_DH static void
sr_euler_wall(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, double t, int nc,
  const double *skin, double *GKYL_RESTRICT ghost, void *ctx
)
{
  ghost[0] = skin[0];
  ghost[1] = -skin[1];
  ghost[2] = skin[2];
  ghost[3] = skin[3];
  ghost[4] = skin[4];
}

// No-slip wall: all momentum components change sign.
GKYL_CU_DH static void
sr_euler_no_slip(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, double t, int nc,
  const double *skin, double *GKYL_RESTRICT ghost, void *ctx
)
{
  ghost[0] = skin[0];
  ghost[1] = -skin[1];
  ghost[2] = -skin[2];
  ghost[3] = -skin[3];
  ghost[4] = skin[4];
}

// Parts of a vector in the characteristic fields of a state and the speeds of the fields
// (wv_char_parts_t), from one evaluation of the eigensystem.
GKYL_CU_DH static inline void
sr_euler_char_parts(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  const double *qstate, const double *vlocal, double *parts, double *speeds
)
{
  const struct wv_sr_euler *sr_euler = container_of(eqn, struct wv_sr_euler, eqn);
  struct sr_euler_eig eig;
  sr_euler_eig_state(&sr_euler->eos, qstate, &eig);
  double amp[5], unit[5];
  sr_euler_char_amp(&eig, vlocal, amp);
  for (int p = 0; p < 5; ++p) {
    for (int m = 0; m < 5; ++m) {
      unit[m] = 0.0;
    }
    unit[p] = amp[p];
    sr_euler_char_recomp(&eig, unit, &parts[p * 5]);
  }
  sr_euler_char_speeds(&eig, speeds);
}
