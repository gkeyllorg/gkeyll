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

// The old state of a species on its isentrope: Theta, l, sig, en (without rest mass), M and g, and
// its point (y = 0), the start of the iterations along the isentrope.
struct fluid_em_coupling_sr_isen {
  double th0, l0, sig0, en0, M0, g0;
  struct fluid_em_coupling_sr_pt p0;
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
  is->p0 = p;
}

// The point of the isentrope at y (fluid_em_coupling_sr_point), the stored one of the old state at
// y = 0.
GKYL_CU_DH static inline void
fluid_em_coupling_sr_point_at(
  const struct sr_euler_eos *eos, const struct fluid_em_coupling_sr_isen *is, double y,
  struct fluid_em_coupling_sr_pt *p
)
{
  if (y == 0.0) {
    *p = is->p0;
  } else {
    fluid_em_coupling_sr_point(eos, is, y, p);
  }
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
    fluid_em_coupling_sr_point_at(eos, is, y, p);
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

// The momentum of the state of the density D and the entropy of q = [D, S, tau] that moves with the
// four-velocity u: D h u at the point of the isentrope of q (D fixed) whose Lorentz factor is
// (1 + |u|^2)^{1/2}. S_iso(q, u_q) = S of q, and S - S_iso(q, u_0) is the change of the momentum of
// a step from a state of four-velocity u_0 to q less what the change of D and of the entropy carry
// at that velocity (the Newtonian rho (u - u_0)). theta: the Theta of q (that of its primitive
// variables, sr_euler_prim_vars). Returns false where q is not a state (S_iso is then S - D u: the
// momentum of a cold state).
GKYL_CU_DH static inline bool
fluid_em_coupling_sr_isen_momentum_theta(
  const struct sr_euler_eos *eos, const double *q, double theta, const double *u, double *S_iso
)
{
  if (!(q[0] > 0.0) || !(theta > 0.0) || !isfinite(theta)) {
    for (int c = 0; c < 3; ++c) {
      S_iso[c] = q[1 + c] - q[0] * u[c];
    }
    return false;
  }
  const double s2 = (q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) / (q[0] * q[0]);
  struct fluid_em_coupling_sr_isen is;
  fluid_em_coupling_sr_isen_init(eos, s2, theta, &is);
  // Newton's method on l(y) = ln W, which falls along the isentrope as Theta grows (dl/dy = 1 - h',
  // h' = dh/dTheta > 1)
  const double l_target = 0.5 * log1p(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
  struct fluid_em_coupling_sr_pt p;
  double y = 0.0;
  for (int it = 0; it < 50; ++it) {
    fluid_em_coupling_sr_point_at(eos, &is, y, &p);
    const double f = p.l - l_target;
    if (fabs(f) <= 4.0 * DBL_EPSILON * fmax(1.0, l_target)) {
      break;
    }
    y += f / (p.dh - 1.0);
  }
  for (int c = 0; c < 3; ++c) {
    S_iso[c] = q[0] * (1.0 + p.hm1) * u[c];
  }
  return true;
}

// fluid_em_coupling_sr_isen_momentum_theta with the Theta of the primitive variables of q.
GKYL_CU_DH static inline bool
fluid_em_coupling_sr_isen_momentum(
  const struct sr_euler_eos *eos, const double *q, const double *u, double *S_iso
)
{
  struct sr_euler_prim prim;
  sr_euler_prim_vars(eos, q, &prim);
  return fluid_em_coupling_sr_isen_momentum_theta(eos, q, prim.theta, u, S_iso);
}

// Locally implicit fluid-Maxwell source solve at one node with relativistic species (see above).
//   is_sr, sr_eos:  whether each species is relativistic, and its equation of state.
//   rho, energy:    density (rho, or D) and, for a relativistic species, tau at the node.
//   accel:          applied acceleration; it acts on the inertia D G of a relativistic species.
//   M, E:           momentum (S of a relativistic species) and E: old time in, new time out.
//   denergy:        change of the energy density of each species: D times the change of en along
//                   the isentrope (relativistic), that of |M|^2/(2 rho) (Newtonian).
//   force:          a force per unit volume on each species besides the applied acceleration
//                   (force[3 s + c]; NULL: none), which does not change with G (the source step of the split,
//                   fluid_em_coupling_sr_node_split_step).
//   theta:          the Theta of each relativistic species before the step (NULL: that of its
//                   primitive variables).
//   theta_new:      output, the Theta of each relativistic species after the step, that of the point
//                   of its isentrope at the new momentum (NULL: not written).
// The other arguments are those of fluid_em_coupling_node_solve. A node whose iteration ends at
// FLUID_EM_COUPLING_SR_MAX_ITER keeps its last momentum with the isentropic energy of that
// momentum, an admissible state; the energy it exchanged with the field then differs from
// denergy by the residual.
GKYL_CU_DH static inline void
fluid_em_coupling_sr_node_solve_theta(
  int num_species, const double *qbym, const bool *is_sr, const struct sr_euler_eos *sr_eos,
  double epsilon0, bool is_field_static, double dt, double g2, double phi, double phi2,
  const double *rho, const double *energy, const double *accel, const double *force,
  const double *ext_E, const double *B, const double *app_current, const double *theta, double *M,
  double *E, double *denergy, double *theta_new
)
{
  double acc[3 * GKYL_MAX_SPECIES];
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
      double th = theta ? theta[s] : 0.0;
      if (!theta) {
        const double q5[5] = {rho[s], M[3 * s], M[3 * s + 1], M[3 * s + 2], energy[s]};
        struct sr_euler_prim prim;
        sr_euler_prim_vars(&sr_eos[s], q5, &prim);
        th = prim.theta;
      }
      const double s2 =
        (M[3 * s] * M[3 * s] + M[3 * s + 1] * M[3 * s + 1] + M[3 * s + 2] * M[3 * s + 2]) /
        (rho[s] * rho[s]);
      fluid_em_coupling_sr_isen_init(&sr_eos[s], s2, th, &is[s]);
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
    // the force as an acceleration of the inertia D G of this iterate
    for (int s = 0; force && s < num_species; ++s) {
      for (int c = 0; c < 3; ++c) {
        acc[3 * s + c] = accel[3 * s + c] + force[3 * s + c] / re[s];
      }
    }
    fluid_em_coupling_node_solve(
      num_species, qe, epsilon0, is_field_static, dt, g2, phi, phi2, re, force ? acc : accel, ext_E,
      B, app_current, Mn, En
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
    if (theta_new) {
      theta_new[s] = is_sr[s] ? pt[s].th : 0.0;
    }
  }
  for (int c = 0; c < 3; ++c) {
    E[c] = En[c];
  }
}

// The solve of fluid_em_coupling_sr_node_solve_theta from the primitive variables of the state.
GKYL_CU_DH static inline void
fluid_em_coupling_sr_node_solve_force(
  int num_species, const double *qbym, const bool *is_sr, const struct sr_euler_eos *sr_eos,
  double epsilon0, bool is_field_static, double dt, double g2, double phi, double phi2,
  const double *rho, const double *energy, const double *accel, const double *force,
  const double *ext_E, const double *B, const double *app_current, double *M, double *E,
  double *denergy
)
{
  fluid_em_coupling_sr_node_solve_theta(
    num_species, qbym, is_sr, sr_eos, epsilon0, is_field_static, dt, g2, phi, phi2, rho, energy,
    accel, force, ext_E, B, app_current, 0, M, E, denergy, 0
  );
}

// The solve without a force besides the applied accelerations (see fluid_em_coupling_sr_node_solve_force).
GKYL_CU_DH static inline void
fluid_em_coupling_sr_node_solve(
  int num_species, const double *qbym, const bool *is_sr, const struct sr_euler_eos *sr_eos,
  double epsilon0, bool is_field_static, double dt, double g2, double phi, double phi2,
  const double *rho, const double *energy, const double *accel, const double *ext_E,
  const double *B, const double *app_current, double *M, double *E, double *denergy
)
{
  fluid_em_coupling_sr_node_solve_force(
    num_species, qbym, is_sr, sr_eos, epsilon0, is_field_static, dt, g2, phi, phi2, rho, energy,
    accel, 0, ext_E, B, app_current, M, E, denergy
  );
}

// Kick of the momentum of a species by dM at fixed D and entropy (relativistic species: the energy
// tau follows the isentrope) or internal energy (Newtonian species). Returns the change of the
// energy density (that of |M|^2/(2 rho) for a Newtonian species); energy (tau, relativistic) and M
// are updated. theta: the Theta of a relativistic species before the kick; theta_new (NULL: not
// written): its Theta after it, that of the point of its isentrope at the new momentum.
GKYL_CU_DH static inline double
fluid_em_coupling_sr_kick_theta(
  const struct sr_euler_eos *eos, bool is_sr, double rho, double theta, double *energy, double *M,
  const double *dM, double *theta_new
)
{
  double sd = 0.0, s2 = 0.0;
  for (int c = 0; c < 3; ++c) {
    sd += (M[c] + 0.5 * dM[c]) * dM[c];
    s2 += M[c] * M[c];
  }
  double de = sd / rho;
  if (is_sr) {
    struct fluid_em_coupling_sr_isen is;
    fluid_em_coupling_sr_isen_init(eos, s2 / (rho * rho), theta, &is);
    struct fluid_em_coupling_sr_pt p;
    fluid_em_coupling_sr_invert(eos, &is, fmax(is.sig0 + sd / (rho * rho), 0.0), 0.0, &p);
    de = rho * (fluid_em_coupling_sr_energy(&p) - is.en0);
    *energy += de;
    if (theta_new) {
      *theta_new = p.th;
    }
  }
  for (int c = 0; c < 3; ++c) {
    M[c] += dM[c];
  }
  return de;
}

// The kick of fluid_em_coupling_sr_kick_theta from the primitive variables of the state.
GKYL_CU_DH static inline double
fluid_em_coupling_sr_kick(
  const struct sr_euler_eos *eos, bool is_sr, double rho, double *energy, double *M,
  const double *dM
)
{
  double theta = 0.0;
  if (is_sr) {
    const double q5[5] = {rho, M[0], M[1], M[2], *energy};
    struct sr_euler_prim prim;
    sr_euler_prim_vars(eos, q5, &prim);
    theta = prim.theta;
  }
  return fluid_em_coupling_sr_kick_theta(eos, is_sr, rho, theta, energy, M, dM, 0);
}

// Velocity of a species at the mean of two of its states (rho, M_a, energy_a) and (rho, M_b,
// energy_b): that of the primitive variables of a relativistic species (from the starting value
// th_start of Theta, sr_euler_prim_vars_from), M/rho of a Newtonian one.
GKYL_CU_DH static inline void
fluid_em_coupling_sr_mean_velocity_from(
  const struct sr_euler_eos *eos, bool is_sr, double rho, const double *M_a, double energy_a,
  const double *M_b, double energy_b, double th_start, double *v
)
{
  if (is_sr) {
    const double q5[5] = {
      rho, 0.5 * (M_a[0] + M_b[0]), 0.5 * (M_a[1] + M_b[1]), 0.5 * (M_a[2] + M_b[2]),
      0.5 * (energy_a + energy_b)
    };
    struct sr_euler_prim prim;
    sr_euler_prim_vars_from(eos, q5, th_start, &prim);
    for (int c = 0; c < 3; ++c) {
      v[c] = prim.u[c] / prim.w;
    }
  } else {
    for (int c = 0; c < 3; ++c) {
      v[c] = 0.5 * (M_a[c] + M_b[c]) / rho;
    }
  }
}

// The velocity of fluid_em_coupling_sr_mean_velocity_from from the starting value
// sr_euler_prim_guess.
GKYL_CU_DH static inline void
fluid_em_coupling_sr_mean_velocity(
  const struct sr_euler_eos *eos, bool is_sr, double rho, const double *M_a, double energy_a,
  const double *M_b, double energy_b, double *v
)
{
  double th_start = 0.0;
  if (is_sr) {
    const double q5[5] = {
      rho, 0.5 * (M_a[0] + M_b[0]), 0.5 * (M_a[1] + M_b[1]), 0.5 * (M_a[2] + M_b[2]),
      0.5 * (energy_a + energy_b)
    };
    th_start = sr_euler_prim_guess(eos, q5);
  }
  fluid_em_coupling_sr_mean_velocity_from(
    eos, is_sr, rho, M_a, energy_a, M_b, energy_b, th_start, v
  );
}

// Source step of the staggered split with relativistic species, as fluid_em_coupling_coll_node_split_step
// without collisions (so without a share): the momenta give back the offset of the transport step
// before, (dt_old/2) F, the solve over dt = (dt_old + dt_new)/2 takes all of the force F of the
// transport step (fluid_em_coupling_sr_node_solve_force), and the momenta take the offset of the
// transport step after, (dt_new/2) F. A relativistic species keeps D and its entropy in the kicks
// (fluid_em_coupling_sr_kick), a Newtonian one its internal energy. The start of a run is
// dt_old = 0.
//   force:          force F of the transport step on each species per unit volume (force[3 s + c]).
//   M, E:           old time in, new time out.
//   denergy:        output, the change of the energy density of each species.
//   rep:            output, the work of the kicks less that of the offsets at the mean velocities
//                   of the solve (see fluid_em_coupling_coll_node_split_step).
// The other arguments are those of fluid_em_coupling_sr_node_solve (sigma_dt: sigma dt of the
// resistive layer at the node, dt = (dt_old + dt_new)/2).
GKYL_CU_DH static inline void
fluid_em_coupling_sr_node_split_step(
  int num_species, const double *qbym, const bool *is_sr, const struct sr_euler_eos *sr_eos,
  double epsilon0, bool is_field_static, double dt_old, double dt_new, double sigma_dt,
  const double *rho, const double *energy, const double *accel, const double *force,
  const double *ext_E, const double *B, const double *app_current, double *M, double *E,
  double *denergy, double *rep
)
{
  const double dt = 0.5 * (dt_old + dt_new);
  double g2, phi, phi2;
  fluid_em_coupling_layer_coeffs(sigma_dt, &g2, &phi, &phi2);
  double en[GKYL_MAX_SPECIES], en_in[GKYL_MAX_SPECIES], M_in[3 * GKYL_MAX_SPECIES];
  // the Theta of a relativistic species after the first kick and after the solve: the kicks and the
  // solve keep its entropy, so that each is that of the point of its isentrope at the momentum
  double th_in[GKYL_MAX_SPECIES], th_new[GKYL_MAX_SPECIES];
  double work = 0.0;
  for (int s = 0; s < num_species; ++s) {
    double dM[3];
    for (int c = 0; c < 3; ++c) {
      dM[c] = -0.5 * dt_old * force[3 * s + c];
    }
    double th = 0.0;
    if (is_sr[s]) {
      const double q5[5] = {rho[s], M[3 * s], M[3 * s + 1], M[3 * s + 2], energy[s]};
      struct sr_euler_prim prim;
      sr_euler_prim_vars(&sr_eos[s], q5, &prim);
      th = prim.theta;
    }
    en[s] = energy[s];
    th_in[s] = 0.0;
    denergy[s] = fluid_em_coupling_sr_kick_theta(
      &sr_eos[s], is_sr[s], rho[s], th, &en[s], &M[3 * s], dM, &th_in[s]
    );
    work += denergy[s];
    en_in[s] = en[s];
    for (int c = 0; c < 3; ++c) {
      M_in[3 * s + c] = M[3 * s + c];
    }
  }
  double dsolve[GKYL_MAX_SPECIES];
  fluid_em_coupling_sr_node_solve_theta(
    num_species, qbym, is_sr, sr_eos, epsilon0, is_field_static, dt, g2, phi, phi2, rho, en, accel,
    force, ext_E, B, app_current, th_in, M, E, dsolve, th_new
  );
  for (int s = 0; s < num_species; ++s) {
    denergy[s] += dsolve[s];
    if (is_sr[s]) {
      en[s] += dsolve[s];
    }
    double v[3], dM[3];
    fluid_em_coupling_sr_mean_velocity_from(
      &sr_eos[s], is_sr[s], rho[s], &M_in[3 * s], en_in[s], &M[3 * s], en[s],
      0.5 * (th_in[s] + th_new[s]), v
    );
    for (int c = 0; c < 3; ++c) {
      dM[c] = -0.5 * dt_new * force[3 * s + c];
      // less the work of the offsets at the mean velocity, -(dt_old/2 + dt_new/2) F . v
      work += dt * force[3 * s + c] * v[c];
    }
    const double de = fluid_em_coupling_sr_kick_theta(
      &sr_eos[s], is_sr[s], rho[s], th_new[s], &en[s], &M[3 * s], dM, 0
    );
    denergy[s] += de;
    work += de;
  }
  *rep = work;
}
