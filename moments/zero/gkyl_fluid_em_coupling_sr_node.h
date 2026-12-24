#pragma once

// The fluid-Maxwell source solve of gkyl_fluid_em_coupling_node.h with special relativistic
// species. A general relativistic species is one in the orthonormal frame of the Eulerian
// observer, over the proper time of that observer.

#include <float.h>
#include <math.h>
#include <stdbool.h>

#include <gkyl_fluid_em_coupling_node.h>
#include <gkyl_util.h>
#include <gkyl_wv_sr_euler_priv.h>

// Relativistic species in the node solve. With D fixed the source step keeps the entropy of a
// species, so its state is the momentum per unit D, s = S/D = h u, and its energy per unit D,
// en = tau/D, is a function of sig = |s|^2/2 along the isentrope through the old state, with
// d en/d sig = 1/(h W). The step uses the time-centred velocity vbar = sbar/G with the secant
// inertia G = (sig_1 - sig_0)/(en_1 - en_0) (h W in the limit sig_1 = sig_0): the work of the
// field is then the change of en exactly, and for given G the step is the linear node solve above
// with rho -> D G and qbym -> qbym/G. A Newtonian species is G = 1. The scalars G of the
// relativistic species are found by Newton's method on G = Phi(G), Phi the secant inertia of the
// momentum the linear solve returns; the columns of the Jacobian come from the same linear solve
// with the right-hand side of the derivative.
//
// The isentrope is parameterized by y = ln(Theta/Theta_0): l = ln W = l_0 - (phi(Theta) -
// phi(Theta_0)) with phi the entropy function of the equation of state (sr_euler_eos_dphi).

// Largest number of Newton iterations of a node.
#define FLUID_EM_COUPLING_SR_MAX_ITER 50
// Relative change of G at which the iteration stops.
#define FLUID_EM_COUPLING_SR_TOL 1.0e-12
// A residual below this that no longer halves has reached the accuracy the gyration allows
// (Omega dt times round-off) and stops the iteration.
#define FLUID_EM_COUPLING_SR_STALL 1.0e-9
// |l_1 - l_0| below which the secant inertia is the corrected trapezoid mean of 1/(h W) instead of
// the quotient, whose relative error is round-off over this number.
#define FLUID_EM_COUPLING_SR_NEAR 2.0e-3

// A point of the isentrope of a species, per unit D: y = ln(Theta/Theta_0), l = ln W,
// sig = h^2 (W^2 - 1)/2 and dsig = d sig/d y, M = h W, g = d(1/M)/d sig.
struct fluid_em_coupling_sr_pt {
  double y, th, hm1, dh, l, sig, dsig, M, g;
};

// The old state of a species on its isentrope: Theta, l, sig, en (without rest mass), M and g.
struct fluid_em_coupling_sr_isen {
  double th0, l0, sig0, en0, M0, g0;
};

GKYL_CU_DH static inline void
fluid_em_coupling_sr_point(
  const struct sr_euler_eos *eos, const struct fluid_em_coupling_sr_isen *is, double y,
  struct fluid_em_coupling_sr_pt *p
)
{
  const double dth = is->th0 * expm1(y);
  p->y = y;
  p->th = is->th0 + dth;
  sr_euler_eos_hm1_dh(eos, p->th, &p->hm1, &p->dh);
  p->l = is->l0 - sr_euler_eos_dphi(eos, is->th0, y, p->th, dth);
  const double h = 1.0 + p->hm1, u2 = expm1(2.0 * p->l), W = exp(p->l);
  p->sig = 0.5 * h * h * u2;
  p->dsig = h * p->dh * p->th * u2 - h * h * (u2 + 1.0) * (p->dh - 1.0);
  p->M = h * W;
  p->g = -W * (p->dh * p->th - h * (p->dh - 1.0)) / (p->dsig * p->M * p->M);
}

// en = h W - 1 - Theta/W of a point, without the cancellation of the rest mass.
GKYL_CU_DH static inline double
fluid_em_coupling_sr_energy(const struct fluid_em_coupling_sr_pt *p)
{
  const double W = exp(p->l), u2 = expm1(2.0 * p->l);
  return (p->hm1 - p->th) * W + p->th * u2 / W + u2 / (1.0 + W);
}

// The isentrope through the state with s2 = |S/D|^2 and Theta = th0.
GKYL_CU_DH static inline void
fluid_em_coupling_sr_isen_init(
  const struct sr_euler_eos *eos, double s2, double th0, struct fluid_em_coupling_sr_isen *is
)
{
  double hm1, dh;
  sr_euler_eos_hm1_dh(eos, th0, &hm1, &dh);
  const double h = 1.0 + hm1;
  is->th0 = th0;
  is->l0 = 0.5 * log1p(s2 / (h * h));
  is->sig0 = 0.5 * s2;
  struct fluid_em_coupling_sr_pt p;
  fluid_em_coupling_sr_point(eos, is, 0.0, &p);
  is->en0 = fluid_em_coupling_sr_energy(&p);
  is->M0 = p.M;
  is->g0 = p.g;
}

// Secant inertia G between the old state and a point of its isentrope, and dG/dsig. Near the old
// state 1/G is the mean of 1/M over sig by the corrected trapezoid rule (end values and end
// derivatives, error of fourth order in the change).
GKYL_CU_DH static inline double
fluid_em_coupling_sr_secant(
  const struct fluid_em_coupling_sr_isen *is, const struct fluid_em_coupling_sr_pt *p, double *dG
)
{
  if (fabs(p->l - is->l0) > FLUID_EM_COUPLING_SR_NEAR) {
    const double den = fluid_em_coupling_sr_energy(p) - is->en0;
    const double G = (p->sig - is->sig0) / den;
    *dG = (1.0 - G / p->M) / den;
    return G;
  }
  const double G =
    1.0 / (0.5 * (1.0 / is->M0 + 1.0 / p->M) - (p->sig - is->sig0) / 12.0 * (p->g - is->g0));
  *dG = -0.5 * p->g * G * G;
  return G;
}

// The point of the isentrope with a given sig, from the guess y: Newton's method on ln sig kept
// inside the bracket it builds (sig falls as y grows, and l >= 0 bounds y from above at the rest
// state).
GKYL_CU_DH static inline void
fluid_em_coupling_sr_invert(
  const struct sr_euler_eos *eos, const struct fluid_em_coupling_sr_isen *is, double sig, double y,
  struct fluid_em_coupling_sr_pt *p
)
{
  double lo = 0.0, hi = 0.0;
  bool has_lo = false, has_hi = false;
  for (int it = 0; it < 100; ++it) {
    fluid_em_coupling_sr_point(eos, is, y, p);
    double yn;
    if (p->l < 0.0) {
      // beyond the rest state: Newton's method on l(y) = 0
      if (sig <= 0.0 && p->l >= -4.0 * DBL_EPSILON) {
        break;
      }
      hi = y;
      has_hi = true;
      yn = y + p->l / (p->dh - 1.0);
      if (sig > 0.0) {
        yn = has_lo ? 0.5 * (lo + hi) : yn - 1.0e-3;
      }
    } else if (sig <= 0.0) {
      // the rest state from a moving one: Newton's method on l(y) = 0 (ln sig has no root)
      if (p->l <= 4.0 * DBL_EPSILON) {
        break;
      }
      lo = y;
      has_lo = true;
      yn = y + p->l / (p->dh - 1.0);
      if (has_hi && yn >= hi) {
        yn = 0.5 * (lo + hi);
      }
    } else {
      const double f = p->sig - sig;
      if (fabs(f) <= 4.0 * DBL_EPSILON * sig) {
        break;
      }
      if (f > 0.0) {
        lo = y;
        has_lo = true;
      } else {
        hi = y;
        has_hi = true;
      }
      // Newton's method on ln sig, nearly linear in y for a relativistic state
      yn = p->sig > 0.0 ? y - log(p->sig / sig) * p->sig / p->dsig : y - f / p->dsig;
      if (fabs(yn - y) <= 4.0 * DBL_EPSILON * fmax(1.0, fabs(y))) {
        break;
      }
      if ((has_lo && yn <= lo) || (has_hi && yn >= hi)) {
        yn = (has_lo && has_hi) ? 0.5 * (lo + hi) : (has_lo ? lo + 1.0 : hi - 1.0);
      }
    }
    y = yn;
  }
}

// Start of a run of the staggered split with relativistic species, as
// fluid_em_coupling_coll_node_start (without collisions): S^- = S - (dt/2) f(S) with the Lorentz
// force at the velocity v = S/(tau + D + p) of the state and the applied acceleration on the
// inertia D h W, and the energy of S^- on the isentrope of the state (a relativistic species keeps
// D and its entropy). A Newtonian species keeps its internal energy.
//   rho, energy, accel, M, E, denergy: as in fluid_em_coupling_sr_node_solve; M and E: X in, X^-
//   out.
GKYL_CU_DH static inline void
fluid_em_coupling_sr_node_start(
  int num_species, const double *qbym, const bool *is_sr, const struct sr_euler_eos *sr_eos,
  double epsilon0, bool is_field_static, double dt, double sigma_dt, const double *rho,
  const double *energy, const double *accel, const double *ext_E, const double *B,
  const double *app_current, double *M, double *E, double *denergy
)
{
  double v[GKYL_MAX_SPECIES][3], inertia[GKYL_MAX_SPECIES], J[3];
  struct fluid_em_coupling_sr_isen is[GKYL_MAX_SPECIES];
  for (int c = 0; c < 3; ++c) {
    J[c] = app_current[c];
  }
  for (int s = 0; s < num_species; ++s) {
    inertia[s] = rho[s];
    if (is_sr[s]) {
      const double q5[5] = {rho[s], M[3 * s], M[3 * s + 1], M[3 * s + 2], energy[s]};
      struct sr_euler_prim prim;
      sr_euler_prim_vars(&sr_eos[s], q5, &prim);
      double hm1, dh;
      sr_euler_eos_hm1_dh(&sr_eos[s], prim.theta, &hm1, &dh);
      inertia[s] = rho[s] * (1.0 + hm1) * prim.w;
      const double s2 =
        (M[3 * s] * M[3 * s] + M[3 * s + 1] * M[3 * s + 1] + M[3 * s + 2] * M[3 * s + 2]) /
        (rho[s] * rho[s]);
      fluid_em_coupling_sr_isen_init(&sr_eos[s], s2, prim.theta, &is[s]);
    }
    for (int c = 0; c < 3; ++c) {
      v[s][c] = M[3 * s + c] / inertia[s];
      J[c] += qbym[s] * rho[s] * v[s][c];
    }
  }
  for (int s = 0; s < num_species; ++s) {
    double sd = 0.0;
    for (int c = 0; c < 3; ++c) {
      const int d = (c + 1) % 3, f = (c + 2) % 3;
      const double force_c =
        qbym[s] * rho[s] * (E[c] + ext_E[c] + v[s][d] * B[f] - v[s][f] * B[d]) +
        inertia[s] * accel[3 * s + c];
      const double dM = -0.5 * dt * force_c;
      sd += (M[3 * s + c] + 0.5 * dM) * dM; // the change of |M|^2/2
      M[3 * s + c] += dM;
    }
    if (is_sr[s]) {
      const double sig = is[s].sig0 + sd / (rho[s] * rho[s]);
      struct fluid_em_coupling_sr_pt p;
      fluid_em_coupling_sr_invert(&sr_eos[s], &is[s], fmax(sig, 0.0), 0.0, &p);
      denergy[s] = rho[s] * (fluid_em_coupling_sr_energy(&p) - is[s].en0);
    } else {
      denergy[s] = sd / rho[s];
    }
  }
  if (!is_field_static) {
    fluid_em_coupling_start_field(epsilon0, dt, sigma_dt, J, E);
  }
}

// Locally implicit fluid-Maxwell source solve at one node with relativistic species (see above).
//   is_sr, sr_eos:  whether each species is relativistic, and its equation of state.
//   rho, energy:    density (rho, or D) and, for a relativistic species, tau at the node.
//   accel:          applied acceleration; it acts on the inertia D G of a relativistic species.
//   M, E:           momentum (S of a relativistic species) and E: old time in, new time out.
//   denergy:        change of the energy density of each species: D times the change of en along
//                   the isentrope (relativistic), that of |M|^2/(2 rho) (Newtonian).
// The other arguments are those of fluid_em_coupling_node_solve. A node whose iteration ends at
// FLUID_EM_COUPLING_SR_MAX_ITER keeps its last momentum with the isentropic energy of that
// momentum, an admissible state; the energy it exchanged with the field then differs from
// denergy by the residual.
GKYL_CU_DH static inline void
fluid_em_coupling_sr_node_solve(
  int num_species, const double *qbym, const bool *is_sr, const struct sr_euler_eos *sr_eos,
  double epsilon0, bool is_field_static, double dt, double g2, double phi, double phi2,
  const double *rho, const double *energy, const double *accel, const double *ext_E,
  const double *B, const double *app_current, double *M, double *E, double *denergy
)
{
  struct fluid_em_coupling_sr_isen is[GKYL_MAX_SPECIES];
  struct fluid_em_coupling_sr_pt pt[GKYL_MAX_SPECIES];
  double G[GKYL_MAX_SPECIES], Gn[GKYL_MAX_SPECIES], dG[GKYL_MAX_SPECIES], y[GKYL_MAX_SPECIES];
  double qe[GKYL_MAX_SPECIES], re[GKYL_MAX_SPECIES], Mn[3 * GKYL_MAX_SPECIES],
    Ms[3 * GKYL_MAX_SPECIES], En[3];
  double za[3 * GKYL_MAX_SPECIES];
  const double zero[3] = {0.0, 0.0, 0.0};
  int num_sr = 0;
  for (int s = 0; s < num_species; ++s) {
    G[s] = 1.0;
    Gn[s] = 1.0;
    dG[s] = 0.0;
    y[s] = 0.0;
    for (int c = 0; c < 3; ++c) {
      za[3 * s + c] = 0.0;
    }
    if (is_sr[s]) {
      const double q5[5] = {rho[s], M[3 * s], M[3 * s + 1], M[3 * s + 2], energy[s]};
      struct sr_euler_prim prim;
      sr_euler_prim_vars(&sr_eos[s], q5, &prim);
      const double s2 =
        (M[3 * s] * M[3 * s] + M[3 * s + 1] * M[3 * s + 1] + M[3 * s + 2] * M[3 * s + 2]) /
        (rho[s] * rho[s]);
      fluid_em_coupling_sr_isen_init(&sr_eos[s], s2, prim.theta, &is[s]);
      G[s] = is[s].M0;
      num_sr += 1;
    }
  }
  double errprev = DBL_MAX;
  for (int it = 1;; ++it) {
    // the linear solve with the inertia D G
    for (int s = 0; s < num_species; ++s) {
      qe[s] = qbym[s] / G[s];
      re[s] = rho[s] * G[s];
      for (int c = 0; c < 3; ++c) {
        Mn[3 * s + c] = M[3 * s + c];
      }
    }
    for (int c = 0; c < 3; ++c) {
      En[c] = E[c];
    }
    fluid_em_coupling_node_solve(
      num_species, qe, epsilon0, is_field_static, dt, g2, phi, phi2, re, accel, ext_E, B,
      app_current, Mn, En
    );
    // the secant inertia of the new momentum
    double err = 0.0;
    for (int s = 0; s < num_species; ++s) {
      if (is_sr[s]) {
        const double sig =
          0.5 *
          (Mn[3 * s] * Mn[3 * s] + Mn[3 * s + 1] * Mn[3 * s + 1] + Mn[3 * s + 2] * Mn[3 * s + 2]) /
          (rho[s] * rho[s]);
        fluid_em_coupling_sr_invert(&sr_eos[s], &is[s], sig, y[s], &pt[s]);
        y[s] = pt[s].y;
        Gn[s] = fluid_em_coupling_sr_secant(&is[s], &pt[s], &dG[s]);
        err = fmax(err, fabs(Gn[s] - G[s]) / Gn[s]);
      }
    }
    if (num_sr == 0 || err <= FLUID_EM_COUPLING_SR_TOL ||
        (err <= FLUID_EM_COUPLING_SR_STALL && err >= 0.5 * errprev) ||
        it >= FLUID_EM_COUPLING_SR_MAX_ITER) {
      break;
    }
    errprev = err;
    // Newton step on F = Phi(G) - G: column t of the Jacobian from the linear solve with the
    // right-hand side of d/dG_t (the gyration and applied-force terms of species t, and its term
    // of Ampere's law as an applied current unless the field is static)
    double A[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES + 1], dx[GKYL_MAX_SPECIES];
    for (int s = 0; s < num_species; ++s) {
      for (int t = 0; t < num_species; ++t) {
        A[s][t] = s == t ? -1.0 : 0.0;
      }
      A[s][num_species] = is_sr[s] ? G[s] - Gn[s] : 0.0;
    }
    for (int t = 0; t < num_species; ++t) {
      if (is_sr[t]) {
        double Sb[3], Es[3] = {0.0, 0.0, 0.0}, japp[3];
        for (int c = 0; c < 3 * num_species; ++c) {
          Ms[c] = 0.0;
        }
        for (int c = 0; c < 3; ++c) {
          Sb[c] = 0.5 * (Mn[3 * t + c] + M[3 * t + c]);
        }
        const double f = -0.5 * dt * qbym[t] / (G[t] * G[t]),
                     fj = is_field_static ? 0.0 : -qbym[t] / (G[t] * G[t]);
        const double R0[3] = {
          f * (Sb[1] * B[2] - Sb[2] * B[1]) + 0.5 * dt * rho[t] * accel[3 * t],
          f * (Sb[2] * B[0] - Sb[0] * B[2]) + 0.5 * dt * rho[t] * accel[3 * t + 1],
          f * (Sb[0] * B[1] - Sb[1] * B[0]) + 0.5 * dt * rho[t] * accel[3 * t + 2]
        };
        for (int c = 0; c < 3; ++c) {
          Ms[3 * t + c] = R0[c];
          japp[c] = fj * Sb[c];
        }
        fluid_em_coupling_node_solve(
          num_species, qe, epsilon0, is_field_static, dt, g2, phi, phi2, re, za, zero, B, japp, Ms,
          Es
        );
        for (int s = 0; s < num_species; ++s) {
          if (is_sr[s]) {
            double dot = 0.0;
            for (int c = 0; c < 3; ++c) {
              dot += Mn[3 * s + c] * 0.5 * (Ms[3 * s + c] + (s == t ? R0[c] : 0.0));
            }
            A[s][t] += dG[s] * 2.0 * dot / (rho[s] * rho[s]);
          }
        }
      }
    }
    // Gaussian elimination with partial pivoting (rows of Newtonian species are the identity)
    for (int k = 0; k < num_species; ++k) {
      int piv = k;
      for (int s = k + 1; s < num_species; ++s) {
        piv = fabs(A[s][k]) > fabs(A[piv][k]) ? s : piv;
      }
      for (int t = k; t <= num_species; ++t) {
        const double tmp = A[k][t];
        A[k][t] = A[piv][t];
        A[piv][t] = tmp;
      }
      for (int s = k + 1; s < num_species; ++s) {
        const double m = A[s][k] / A[k][k];
        for (int t = k; t <= num_species; ++t) {
          A[s][t] -= m * A[k][t];
        }
      }
    }
    for (int k = num_species - 1; k >= 0; --k) {
      double v = A[k][num_species];
      for (int t = k + 1; t < num_species; ++t) {
        v -= A[k][t] * dx[t];
      }
      dx[k] = v / A[k][k];
    }
    // a step that leaves [1/4, 4] times the last two values is replaced by the fixed-point one
    for (int s = 0; s < num_species; ++s) {
      if (is_sr[s]) {
        const double Gt = G[s] + dx[s];
        const bool ok = Gt > 0.25 * fmin(G[s], Gn[s]) && Gt < 4.0 * fmax(G[s], Gn[s]);
        G[s] = ok ? Gt : Gn[s];
      }
    }
  }
  for (int s = 0; s < num_species; ++s) {
    // sbar . ds, the change of |M|^2/2 without cancellation
    double sd = 0.0;
    for (int c = 0; c < 3; ++c) {
      sd += 0.5 * (Mn[3 * s + c] + M[3 * s + c]) * (Mn[3 * s + c] - M[3 * s + c]);
      M[3 * s + c] = Mn[3 * s + c];
    }
    denergy[s] = sd / (rho[s] * Gn[s]);
  }
  for (int c = 0; c < 3; ++c) {
    E[c] = En[c];
  }
}
