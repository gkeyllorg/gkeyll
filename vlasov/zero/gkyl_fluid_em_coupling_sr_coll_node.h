#pragma once

// Locally implicit fluid-Maxwell source solve at one node with Coulomb collisions among special
// relativistic Euler species (fluid_coll_cross_matrix_coulomb): friction, frictional heating and
// temperature equilibration, together with the Lorentz force and Ampere's law. It is the solve of
// gkyl_fluid_em_coupling_coll_node.h (see there for the motions, theta and the share of the force
// of the transport step) with these changes.
//  - The inertia rho of a species is I = D G, G the secant inertia of
//    gkyl_fluid_em_coupling_sr_node.h: the mean of the secants along the isentropes through the
//    state before and after the step (the same without heat). The velocities are y = S/I, three
//    velocities.
//  - The exchange of a pair is [R^0, R]_a = -L (beta_a - beta_b) = -[R^0, R]_b, beta = alpha [-1, y],
//    alpha = W/T: linear in the velocities for given alpha. L is that of the states with the momenta
//    S_T (fluid_em_coupling_sr_coll_state_momentum: S^n + theta_T (S^{n+1} - S^n) scaled to the
//    magnitude |S^n| + theta_T (|S^{n+1}| - |S^n|)) and the temperatures of the alphas of the solve,
//    found with the other unknowns (time centred for theta_T = 1/2): L is that of the new state.
//  - The coefficients K_ab = lambda_max(L^{ij}) (alpha_a I_b + alpha_b I_a)/(I_a + I_b) of the pairs
//    are those of the state before the step; the motions are the eigenvectors of I^{-1/2} L I^{-1/2}
//    (L_ab = delta_ab sum_c K_ac - K_ab) at the inertias of the solve, with the theta of their rates:
//    functions of the operator, smooth in the inertias, that do not depend on the order of the
//    species. The motions act on the velocities through the root Msq_a of the response of the
//    velocity of each colliding species to its momentum along its isentrope
//    (fluid_em_coupling_sr_coll_response_sqrt): y_th,a = y^n_a + dS_a/(2 I_a) + sum_b Msq_a
//    (I^{-1/2} F I^{-1/2})_ab Msq_b dS_b with F = sum_k (theta_k - 1/2) e_k e_k^T. Stiff motions
//    then take the velocities of the end of the step to second order also where the species move,
//    and the term stays positive.
//  - The energy is tau^{n+1} = tau^n + (S^{n+1} - S^n) . ybar + dt Q + the heat of theta, with
//    ybar = (S^n + S^{n+1})/(2 I), the heat Q = R^0 - y_th . R of the exchange at the flows y_th,
//    and the heat of theta |(F^{1/2} dw)_a|^2 to species a, dw_a = I_a^{-1/2} Msq_a dS_a (as in the
//    Newtonian solve). With the work of the Lorentz force and of the shared force at y_th, and
//    Ampere's law with the current at y_th, the total energy (fluids, field, shared work) is kept
//    exactly for any G, and the friction keeps the momentum.
//  - The alpha of a colliding species is W/T of the state of the magnitude of momentum |S_T| at the
//    temperature Theta_a at which the momenta before and after the step have the energy theta_T of
//    the way: (1 - theta_T) tau(S^n, Theta_a) + theta_T tau(S^{n+1}, Theta_a) = tau^n + theta_T
//    (tau^{n+1} - tau^n). Where the states before and after have one temperature it is that
//    temperature, also where the step boosts or turns the species (the energy of the state of a
//    mean momentum would take a part of the kinetic energy for heat, and the exchange would heat
//    the hotter species). theta_T = theta(x_T) with x_T = dt |d alpha/d tau| sum_r L^00 at the
//    state before the step: time centred where the step resolves the equilibration, backward Euler
//    where it is stiff.
// For given G, alpha and S_T the momenta and the field are a linear system, solved exactly at any
// stiffness. The G of each relativistic species, and ln(W/Theta) = ln(m alpha) and the momentum S_L
// of the state of L of each colliding one, are found by Newton's method (Jacobian by differences,
// steps halved until the residual falls), by continuation in the step where it fails from the old
// state. A Newtonian species may
// be in the solve without collisions (inertia rho).
// The work is isentropic, and the heat of the exchange (at the flows and alphas of the solve) and of
// theta is positive, so the entropy of a step that resolves the changes of the alphas does not fall;
// a solve whose entropy falls (fluid_em_coupling_sr_coll_entropy_ok) is taken as failed, and the
// step in parts. A moving equilibrium (one four-velocity and temperature) is kept exactly, and a stiff
// step takes a pair that moves at v to it geometrically: each step leaves at most about v^2/2 of the
// departure (0.32 at |u| up to 2.6), the part of the velocities at fixed momentum that the heat of
// the step changes, which the response along the isentropes does not hold.

#include <float.h>
#include <math.h>
#include <stdbool.h>

#include <gkyl_fluid_coll_cross_priv.h>
#include <gkyl_fluid_em_coupling_coll_node.h>
#include <gkyl_fluid_em_coupling_sr_node.h>

// Largest number of species of a solve with collisions among relativistic species, and of pairs.
#define FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES FLUID_COLL_CROSS_NEWTON_MAX_SPECIES
#define FLUID_EM_COUPLING_SR_COLL_MAX_PAIRS FLUID_COLL_CROSS_NEWTON_MAX_PAIRS
// Largest number of unknowns of the Newton iteration (G, ln(m alpha) and S_L of each species), and
// of the linear systems (that of the momenta and E, 3 per species and 3, and that of the Newton
// steps).
#define FLUID_EM_COUPLING_SR_COLL_MAX_OUTER (5 * FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES)
#define FLUID_EM_COUPLING_SR_COLL_MAX_VAR FLUID_EM_COUPLING_SR_COLL_MAX_OUTER
// Largest number of Newton steps, and of halvings of a step.
#define FLUID_EM_COUPLING_SR_COLL_MAX_ITER 60
#define FLUID_EM_COUPLING_SR_COLL_MAX_HALVE 50
// Largest number of solves of the continuation in the step, and of parts of a step.
#define FLUID_EM_COUPLING_SR_COLL_MAX_STAGES 80
#define FLUID_EM_COUPLING_SR_COLL_MAX_PARTS 32
// Largest residual (relative) of a solution. The residuals (of G, ln(m alpha) and S_L/I) are held to
// round-off times W^2/Theta, the
// precision with which a conserved state holds Theta: the tolerance of a node is the larger of
// FLUID_EM_COUPLING_SR_COLL_TOL and DBL_EPSILON times the largest 1 + W^2/Theta of its species before
// the step (the residuals of a cold boosted pair stop at about 1/64 of the latter).
#ifndef FLUID_EM_COUPLING_SR_COLL_TOL
#define FLUID_EM_COUPLING_SR_COLL_TOL 1.0e-12
#endif
// Largest residual, in units of the tolerance, at which a step of a new Jacobian that cannot lower
// the residual ends the iteration as converged: the residual is then at the round-off of its
// evaluation, which a stiff exchange (sums of large terms that cancel) can lift above the
// tolerance. The solve keeps the energy for any residual.
#define FLUID_EM_COUPLING_SR_COLL_STALL 1.0e3

// Solve a x = b in place (b: right-hand side in, solution out) by elimination with partial
// pivoting, after the rows and columns are scaled by the inverse square roots of the magnitudes of
// the diagonal entries. Returns false if the matrix is singular to round-off.
GKYL_CU_DH static inline bool
fluid_em_coupling_sr_coll_linsolve(int n, double a[][FLUID_EM_COUPLING_SR_COLL_MAX_VAR], double *b)
{
  double sc[FLUID_EM_COUPLING_SR_COLL_MAX_VAR];
  for (int i = 0; i < n; ++i) {
    const double d = fabs(a[i][i]);
    sc[i] = d > 0.0 ? 1.0 / sqrt(d) : 1.0;
  }
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      a[i][j] *= sc[i] * sc[j];
    }
    b[i] *= sc[i];
  }
  for (int k = 0; k < n; ++k) {
    int piv = k;
    for (int i = k + 1; i < n; ++i) {
      piv = fabs(a[i][k]) > fabs(a[piv][k]) ? i : piv;
    }
    if (!(fabs(a[piv][k]) > 0.0) || !isfinite(a[piv][k])) {
      return false;
    }
    if (piv != k) {
      for (int j = k; j < n; ++j) {
        const double t = a[k][j];
        a[k][j] = a[piv][j];
        a[piv][j] = t;
      }
      const double t = b[k];
      b[k] = b[piv];
      b[piv] = t;
    }
    for (int i = k + 1; i < n; ++i) {
      const double l = a[i][k] / a[k][k];
      if (l == 0.0) {
        continue;
      }
      for (int j = k + 1; j < n; ++j) {
        a[i][j] -= l * a[k][j];
      }
      b[i] -= l * b[k];
    }
  }
  for (int k = n - 1; k >= 0; --k) {
    double v = b[k];
    for (int j = k + 1; j < n; ++j) {
      v -= a[k][j] * b[j];
    }
    b[k] = v / a[k][k];
  }
  for (int i = 0; i < n; ++i) {
    b[i] *= sc[i];
  }
  return true;
}

// Largest eigenvalue of a symmetric 3 x 3 matrix (in closed form).
GKYL_CU_DH static inline double
fluid_em_coupling_sr_coll_max_eig(const double m[3][3])
{
  const double p1 = m[0][1] * m[0][1] + m[0][2] * m[0][2] + m[1][2] * m[1][2];
  const double q = (m[0][0] + m[1][1] + m[2][2]) / 3.0;
  if (p1 == 0.0) {
    return fmax(m[0][0], fmax(m[1][1], m[2][2]));
  }
  const double d0 = m[0][0] - q, d1 = m[1][1] - q, d2 = m[2][2] - q;
  const double p = sqrt((d0 * d0 + d1 * d1 + d2 * d2 + 2.0 * p1) / 6.0);
  // r = det((m - q I)/p)/2
  const double det = d0 * (d1 * d2 - m[1][2] * m[1][2]) -
                     m[0][1] * (m[0][1] * d2 - m[1][2] * m[0][2]) +
                     m[0][2] * (m[0][1] * m[1][2] - d1 * m[0][2]);
  const double r = fmin(1.0, fmax(-1.0, 0.5 * det / (p * p * p)));
  return q + 2.0 * p * cos(acos(r) / 3.0);
}

// Theta of the state with |S/D|^2 = s2 whose W/Theta is am (m alpha), from the guess th > 0:
// ln W - ln Theta falls strictly with Theta at fixed S, so Newton's method in ln Theta, kept inside
// the bracket it builds.
GKYL_CU_DH static inline double
fluid_em_coupling_sr_coll_theta_at(const struct sr_euler_eos *eos, double s2, double am, double th)
{
  const double lam = log(am);
  double x = th > 0.0 ? log(th) : 0.5 * log1p(s2) - lam;
  double lo = -DBL_MAX, hi = DBL_MAX;
  for (int it = 0; it < 100; ++it) {
    const double t = exp(x);
    double hm1, dh;
    sr_euler_eos_hm1_dh(eos, t, &hm1, &dh);
    const double h = 1.0 + hm1, u2 = s2 / (h * h), w2 = 1.0 + u2;
    const double g = 0.5 * log1p(u2) - x - lam;
    if (fabs(g) <= 4.0 * DBL_EPSILON * fmax(1.0, fabs(x))) {
      break; // the residual is round-off
    }
    if (g > 0.0) {
      lo = x;
    } else {
      hi = x;
    }
    const double dg = -1.0 - u2 / w2 * t * dh / h;
    double xn = x - g / dg;
    // the closed bracket: a step of round-off from an end that the last iterate set is converged
    if (!(xn >= lo && xn <= hi)) {
      xn = (lo > -DBL_MAX && hi < DBL_MAX) ? 0.5 * (lo + hi) :
                                             (lo > -DBL_MAX ? lo + 2.0 : hi - 2.0);
    }
    if (fabs(xn - x) <= 4.0 * DBL_EPSILON * fmax(1.0, fabs(x))) {
      x = xn;
      break;
    }
    x = xn;
  }
  return exp(x);
}

// tau of the state of density D, |S/D|^2 = s2 and Theta (tau without the rest mass).
GKYL_CU_DH static inline double
fluid_em_coupling_sr_coll_tau(const struct sr_euler_eos *eos, double D, double s2, double th)
{
  double hm1, dh;
  sr_euler_eos_hm1_dh(eos, th, &hm1, &dh);
  const double h = 1.0 + hm1, u2 = s2 / (h * h), w = sqrt(1.0 + u2);
  return D * ((hm1 - th) * w + th * u2 / w + u2 / (1.0 + w));
}

// The square root of the response D h W dv/dS of the velocity v of the state of density D, momentum
// S and Theta th along its isentrope (at fixed D), 1 - (1 - c_s^2)/(1 - c_s^2 v^2) v v^T, which has
// the eigenvalue 1 across v and m = (1 - v^2)/(1 - c_s^2 v^2) along it (c_s^2 = Theta h'/(h (h' - 1))
// for p = rho Theta): 1 - (1 - m^{1/2}) v v^T/v^2.
GKYL_CU_DH static inline void
fluid_em_coupling_sr_coll_response_sqrt(
  const struct sr_euler_eos *eos, double D, const double *S, double th, double M[3][3]
)
{
  double hm1, dh;
  sr_euler_eos_hm1_dh(eos, th, &hm1, &dh);
  const double h = 1.0 + hm1, Dh2 = D * D * h * h;
  const double cs2 = th * dh / (h * (dh - 1.0));
  const double s2 = S[0] * S[0] + S[1] * S[1] + S[2] * S[2];
  const double u2 = s2 / Dh2, v2 = u2 / (1.0 + u2);
  // 1 - m = (1 - c_s^2) v^2/(1 - c_s^2 v^2), and 1 - m^{1/2} = (1 - m)/(1 + m^{1/2})
  const double m = (1.0 - v2) / (1.0 - cs2 * v2);
  const double c = s2 > 0.0 ? (1.0 - cs2) * v2 / ((1.0 - cs2 * v2) * (1.0 + sqrt(m)) * s2) : 0.0;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      M[i][j] = (i == j ? 1.0 : 0.0) - c * S[i] * S[j];
    }
  }
}

// The motions of the colliding species (those of fluid_em_coupling_coll_motions_new, without
// static species, in the inertias I in place of the densities): the eigenvectors of
// I^{-1/2} L I^{-1/2}, with L_sr = delta_sr sum_q K_sq - K_sr, at the inertias of the solve, with the
// theta of their rates. The motions and theta are then functions of the operator, smooth in the
// inertias, which do not depend on the order of the species nor on the basis of motions of one rate.
struct fluid_em_coupling_sr_coll_motions {
  struct fluid_em_coupling_coll_motions mot;
  double theta[FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES];
};

// The motions of the inertias I and coefficients K (mot), and the theta of their rates in a step dt.
GKYL_CU_DH static inline void
fluid_em_coupling_sr_coll_modes(
  int ns, const double *inertia, const double K[][FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES], double dt,
  struct fluid_em_coupling_sr_coll_motions *sm
)
{
  struct fluid_em_coupling_coll_motions *mot = &sm->mot;
  double a[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES], v[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES];
  double ev[GKYL_MAX_SPECIES], ri[FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES];
  for (int s = 0; s < ns; ++s) {
    ri[s] = 1.0 / sqrt(inertia[s]);
  }
  for (int s = 0; s < ns; ++s) {
    double diag = 0.0;
    for (int r = 0; r < ns; ++r) {
      diag += r == s ? 0.0 : K[s][r];
      a[s][r] = r == s ? 0.0 : -K[s][r] * ri[s] * ri[r];
    }
    a[s][s] = diag * ri[s] * ri[s];
  }
  fluid_em_coupling_coll_eigen(ns, a, ev, v);
  mot->num = ns;
  for (int k = 0; k < ns; ++k) {
    mot->rate[k] = fmax(0.0, ev[k]);
    mot->mu[k] = 1.0;
    sm->theta[k] = fluid_em_coupling_coll_theta(dt * mot->rate[k]);
    for (int s = 0; s < ns; ++s) {
      mot->dir[k][s] = v[s][k] * ri[s];
    }
  }
}

// The momentum S of the state of the alpha and of L of a species, from its momenta S0 before and S1
// after the step: the chord S0 + theta (S1 - S0) scaled to the magnitude |S0| + theta (|S1| - |S0|)
// (along S0 where the chord vanishes). A step that turns the momentum (a gyration, or an oscillation
// of the field that the step does not resolve) shortens the chord, whose state would take the
// kinetic energy for heat and so exchange heat the wrong way; the magnitudes are those of the states
// before and after. It differs from the chord by the square of the change.
GKYL_CU_DH static inline void
fluid_em_coupling_sr_coll_state_momentum(const double *S0, const double *S1, double theta, double *S)
{
  double c2 = 0.0, s0 = 0.0, s1 = 0.0;
  for (int c = 0; c < 3; ++c) {
    S[c] = S0[c] + theta * (S1[c] - S0[c]);
    c2 += S[c] * S[c];
    s0 += S0[c] * S0[c];
    s1 += S1[c] * S1[c];
  }
  s0 = sqrt(s0);
  const double mag = s0 + theta * (sqrt(s1) - s0);
  if (c2 > 0.0) {
    const double f = mag / sqrt(c2);
    for (int c = 0; c < 3; ++c) {
      S[c] *= f;
    }
  } else {
    for (int c = 0; c < 3; ++c) {
      S[c] = s0 > 0.0 ? S0[c] * mag / s0 : 0.0;
    }
  }
}

// A species of the solve: what does not change in it, and the results of the last evaluation.
struct fluid_em_coupling_sr_coll_species {
  bool is_sr; // Special relativistic (else Newtonian).
  bool is_coll; // Colliding at this node (relativistic, with a pair at this node).
  int out_G, out_l; // Index of its G and of its ln(m alpha) in the Newton unknowns (-1: none).
  int out_S; // Index of the first of the components of S_L/I0 in them (-1: none).
  const struct sr_euler_eos *eos; // Equation of state (relativistic).
  double mass, D, qn, tau0, S0[3], accel[3], force[3];
  double extra[3]; // Force per unit volume the solve adds to that of the transport step (take_force).
  double th0, W0, I0, alpha0; // Theta, W, inertia D h W and alpha = W/T before the step.
  double rate_T; // Rate of the equilibration, x_T/dt.
  double theta_T; // Weight of the state of the alpha of the solve.
  struct fluid_em_coupling_sr_isen is; // Isentrope of the state before the step (relativistic).
  double y_isen; // Guess of the point of the new momentum on it (that of the last evaluation).
  double SL[3], thL; // Momentum S_L of the state of L, and its Theta (guess of the next one).
  // Guesses of the iterations of the next evaluation, the results of the last one: the Theta of the
  // alpha at |S_T|, the Theta of the new state, and the point of the old momentum on its isentrope.
  double thT, th1, y1;
  double M0sq[3][3]; // Root of the response of its velocity to its momentum before the step.
  // Last evaluation (proj: the row of the projector of the share, fluid_em_coupling_coll_proj):
  double S1[3], tau1, yth[3], shared[3];
  double proj[FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES];
};

// The solve at one node: the constants, the species and the pairs.
struct fluid_em_coupling_sr_coll_node {
  int ns, np, nout;
  struct fluid_em_coupling_sr_coll_species sp[FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES];
  int pair[FLUID_EM_COUPLING_SR_COLL_MAX_PAIRS][2];
  double coef[FLUID_EM_COUPLING_SR_COLL_MAX_PAIRS];
  double L[FLUID_EM_COUPLING_SR_COLL_MAX_PAIRS][4][4]; // pair matrices of the last evaluation
  double K[FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES][FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES];
  struct fluid_em_coupling_sr_coll_motions sm;
  double epsilon0, dt, dt_share, g2, phi, phi2;
  double sigma; // damping rate of E of the resistive layer (the coefficients g2, phi, phi2 of dt)
  bool is_field_static;
  bool take_force; // all of the force of the transport step in the solve, not its share (the start)
  double E0[3], ext_E[3], B[3], app_current[3];
  double E1[3]; // last evaluation
  bool is_valid; // whether the new states of the last evaluation are states
  double tol; // largest residual of a solution (see FLUID_EM_COUPLING_SR_COLL_TOL)
  // The Jacobian of the residuals by differences, kept while the steps it gives converge.
  double jac[FLUID_EM_COUPLING_SR_COLL_MAX_OUTER][FLUID_EM_COUPLING_SR_COLL_MAX_OUTER];
  bool has_jac;
};

// The pair matrix of the states of species a and b of the given Theta and momentum.
GKYL_CU_DH static inline void
fluid_em_coupling_sr_coll_matrix(
  double coef, const struct fluid_em_coupling_sr_coll_species *a, const double *Sa, double tha,
  const struct fluid_em_coupling_sr_coll_species *b, const double *Sb, double thb, double L[4][4]
)
{
  struct fluid_coll_cross_node_species ab[2];
  const struct fluid_em_coupling_sr_coll_species *s2[2] = {a, b};
  const double *S[2] = {Sa, Sb}, th[2] = {tha, thb};
  for (int i = 0; i < 2; ++i) {
    double hm1, dh;
    sr_euler_eos_hm1_dh(s2[i]->eos, th[i], &hm1, &dh);
    const double rDh = 1.0 / (s2[i]->D * (1.0 + hm1));
    ab[i].mass = s2[i]->mass;
    ab[i].dens = s2[i]->D;
    ab[i].num_dens = s2[i]->D / s2[i]->mass;
    ab[i].theta0 = th[i];
    double u2 = 0.0;
    for (int c = 0; c < 3; ++c) {
      ab[i].four_vel[1 + c] = S[i][c] * rDh;
      u2 += ab[i].four_vel[1 + c] * ab[i].four_vel[1 + c];
    }
    ab[i].four_vel[0] = sqrt(1.0 + u2);
  }
  fluid_coll_cross_matrix_coulomb(coef, &ab[0], &ab[1], L);
}

// The residuals of the solve at the Newton unknowns w (the G of the relativistic species, the
// ln(m alpha) and S_L/I0 of the colliding ones), relative: G against the secant inertia of the new
// momentum, the energy of the state of alpha against theta_T of the way from the old energy to the
// new one (the energy balance gives the new energy), S_L against S_T of the new momentum. The
// results are kept in
// the node, with whether the new states are states (is_valid: the secant of a colliding species
// whose new state is not one is that of the old isentrope only). Returns false where the residuals
// are not defined.
GKYL_CU_DH static inline bool
fluid_em_coupling_sr_coll_eval(
  struct fluid_em_coupling_sr_coll_node *nd, const double *w, double *res
)
{
  const int ns = nd->ns, nv = 3 * ns + (nd->is_field_static ? 0 : 3);
  const double dt = nd->dt;
  nd->is_valid = true;
  double I[FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES], al[FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES];
  for (int s = 0; s < ns; ++s) {
    struct fluid_em_coupling_sr_coll_species *sp = &nd->sp[s];
    const double G = sp->out_G >= 0 ? w[sp->out_G] : 1.0;
    if (!(G > 0.0) || !isfinite(G)) {
      return false;
    }
    I[s] = sp->D * G;
    al[s] = sp->out_l >= 0 ? exp(w[sp->out_l]) / sp->mass : 0.0;
    if (sp->is_coll && !(al[s] > 0.0 && isfinite(al[s]))) {
      return false;
    }
    if (sp->is_coll) {
      // the state of L: its momentum, and the Theta of the alpha
      for (int c = 0; c < 3; ++c) {
        sp->SL[c] = sp->I0 * w[sp->out_S + c];
      }
      const double s2 =
        (sp->SL[0] * sp->SL[0] + sp->SL[1] * sp->SL[1] + sp->SL[2] * sp->SL[2]) / (sp->D * sp->D);
      sp->thL = fluid_em_coupling_sr_coll_theta_at(sp->eos, s2, sp->mass * al[s], sp->thL);
    }
  }
  for (int p = 0; p < nd->np; ++p) {
    const struct fluid_em_coupling_sr_coll_species *a = &nd->sp[nd->pair[p][0]],
                                                   *b = &nd->sp[nd->pair[p][1]];
    fluid_em_coupling_sr_coll_matrix(nd->coef[p], a, a->SL, a->thL, b, b->SL, b->thL, nd->L[p]);
  }
  fluid_em_coupling_sr_coll_modes(ns, I, nd->K, dt, &nd->sm);
  const struct fluid_em_coupling_coll_motions *mot = &nd->sm.mot;
  // The root Msq_s of the response of the velocity of each colliding species to its momentum
  // (fluid_em_coupling_sr_coll_response_sqrt), the mean of that before the step and that of the
  // state of L, and 1 for the others. The motions take the velocities Msq_s F Msq_r: where one is
  // stiff its velocities are then those of the end of the step to second order also where the
  // species move (the secant inertias alone respond along the velocity as 1 - v^2/2 in place of
  // 1 - v^2), and the heat of theta stays positive.
  double Msq[FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES][3][3];
  for (int s = 0; s < ns; ++s) {
    const struct fluid_em_coupling_sr_coll_species *sp = &nd->sp[s];
    if (sp->is_coll) {
      fluid_em_coupling_sr_coll_response_sqrt(sp->eos, sp->D, sp->SL, sp->thL, Msq[s]);
      for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
          Msq[s][i][j] = 0.5 * (Msq[s][i][j] + sp->M0sq[i][j]);
        }
      }
    } else {
      for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
          Msq[s][i][j] = i == j ? 1.0 : 0.0;
        }
      }
    }
  }
  double force[3 * FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES],
    shared[3 * FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES];
  for (int s = 0; s < ns; ++s) {
    for (int c = 0; c < 3; ++c) {
      force[3 * s + c] = nd->sp[s].force[c];
    }
  }
  fluid_em_coupling_coll_share(ns, nd->dt_share, I, mot, force, shared);
  double proj[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES];
  fluid_em_coupling_coll_proj(ns, nd->dt_share, I, mot, proj);

  // y_th = y0 + T dS, T_ai,bj = delta_ab delta_ij/(2 I_a) + sum_k (theta_k - 1/2) dir_ka dir_kb
  // (Msq_a Msq_b)_ij/mu_k
  double T[FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES][3][FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES][3];
  double y0[FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES][3];
  for (int a = 0; a < ns; ++a) {
    for (int i = 0; i < 3; ++i) {
      for (int b = 0; b < ns; ++b) {
        for (int j = 0; j < 3; ++j) {
          double f = 0.0, mm = 0.0;
          for (int k = 0; k < mot->num; ++k) {
            f += (nd->sm.theta[k] - 0.5) * mot->dir[k][a] * mot->dir[k][b] / mot->mu[k];
          }
          for (int m = 0; m < 3; ++m) {
            mm += Msq[a][i][m] * Msq[b][m][j];
          }
          T[a][i][b][j] = (a == b && i == j ? 0.5 / I[a] : 0.0) + f * mm;
        }
      }
    }
    for (int c = 0; c < 3; ++c) {
      y0[a][c] = nd->sp[a].S0[c] / I[a];
    }
  }

  // the linear system in x = [dS (3 per species), Ebar (3)]: dS_a - dt F_a = 0 and Ampere's law,
  //   F_a = q n (Ebar + E_ext + y_th x B) + R_a + I a_accel + P_a  (F_a of the transport step and
  //   the extra force in place of its share P_a with take_force)
  double A[FLUID_EM_COUPLING_SR_COLL_MAX_VAR][FLUID_EM_COUPLING_SR_COLL_MAX_VAR];
  double x[FLUID_EM_COUPLING_SR_COLL_MAX_VAR];
  const double *B = nd->B;
  // (y x B)_i = C_ij y_j
  const double C[3][3] = {{0.0, B[2], -B[1]}, {-B[2], 0.0, B[0]}, {B[1], -B[0], 0.0}};
  double Ebar[3];
  for (int c = 0; c < 3; ++c) {
    Ebar[c] = nd->phi * nd->E0[c] - dt * nd->phi2 * nd->app_current[c] / nd->epsilon0;
  }
  for (int i = 0; i < nv; ++i) {
    for (int j = 0; j < nv; ++j) {
      A[i][j] = i == j ? 1.0 : 0.0;
    }
    x[i] = 0.0;
  }
  for (int a = 0; a < ns; ++a) {
    const struct fluid_em_coupling_sr_coll_species *sp = &nd->sp[a];
    for (int i = 0; i < 3; ++i) {
      double rhs = sp->qn * nd->ext_E[i] + I[a] * sp->accel[i] +
                   (nd->take_force ? sp->force[i] + sp->extra[i] : shared[3 * a + i]);
      for (int j = 0; j < 3; ++j) {
        rhs += sp->qn * C[i][j] * y0[a][j];
      }
      if (nd->is_field_static) {
        rhs += sp->qn * Ebar[i];
      } else {
        A[3 * a + i][3 * ns + i] -= dt * sp->qn;
      }
      x[3 * a + i] = dt * rhs;
      for (int b = 0; b < ns; ++b) {
        for (int j = 0; j < 3; ++j) {
          double cT = 0.0;
          for (int m = 0; m < 3; ++m) {
            cT += C[i][m] * T[a][m][b][j];
          }
          A[3 * a + i][3 * b + j] -= dt * sp->qn * cT;
        }
      }
    }
  }
  // the friction: R_a += L^{i0} (alpha_a - alpha_b) - L^{ij} (alpha_a y_a - alpha_b y_b)_j
  for (int p = 0; p < nd->np; ++p) {
    const int a = nd->pair[p][0], b = nd->pair[p][1];
    double(*L)[4] = nd->L[p];
    for (int i = 0; i < 3; ++i) {
      double f0 = L[1 + i][0] * (al[a] - al[b]);
      for (int j = 0; j < 3; ++j) {
        f0 -= L[1 + i][1 + j] * (al[a] * y0[a][j] - al[b] * y0[b][j]);
      }
      x[3 * a + i] += dt * f0;
      x[3 * b + i] -= dt * f0;
      for (int c = 0; c < ns; ++c) {
        for (int j = 0; j < 3; ++j) {
          double lt = 0.0;
          for (int m = 0; m < 3; ++m) {
            lt += L[1 + i][1 + m] * (al[a] * T[a][m][c][j] - al[b] * T[b][m][c][j]);
          }
          A[3 * a + i][3 * c + j] += dt * lt;
          A[3 * b + i][3 * c + j] -= dt * lt;
        }
      }
    }
  }
  if (!nd->is_field_static) {
    // epsilon0 Ebar/phi2 + dt sum_a q n y_th = epsilon0 (phi/phi2) E^n - dt J_app
    for (int i = 0; i < 3; ++i) {
      const int r = 3 * ns + i;
      A[r][r] = nd->epsilon0 / nd->phi2;
      x[r] = nd->epsilon0 * nd->phi / nd->phi2 * nd->E0[i] - dt * nd->app_current[i];
      for (int a = 0; a < ns; ++a) {
        x[r] -= dt * nd->sp[a].qn * y0[a][i];
        for (int b = 0; b < ns; ++b) {
          for (int j = 0; j < 3; ++j) {
            A[r][3 * b + j] += dt * nd->sp[a].qn * T[a][i][b][j];
          }
        }
      }
    }
  }
  if (!fluid_em_coupling_sr_coll_linsolve(nv, A, x)) {
    return false;
  }
  if (!nd->is_field_static) {
    for (int c = 0; c < 3; ++c) {
      Ebar[c] = x[3 * ns + c];
    }
  }
  const double cEbar = nd->phi / nd->phi2, cE = nd->phi * nd->phi / nd->phi2 - nd->g2;
  for (int c = 0; c < 3; ++c) {
    nd->E1[c] = cEbar * Ebar[c] - cE * nd->E0[c];
  }

  // the flows y_th, the heat of theta and the exchange
  double extra[FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES], R[FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES][4];
  for (int a = 0; a < ns; ++a) {
    extra[a] = 0.0;
    for (int c = 0; c < 4; ++c) {
      R[a][c] = 0.0;
    }
    for (int c = 0; c < 3; ++c) {
      nd->sp[a].yth[c] = y0[a][c];
      for (int b = 0; b < ns; ++b) {
        for (int j = 0; j < 3; ++j) {
          nd->sp[a].yth[c] += T[a][c][b][j] * x[3 * b + j];
        }
      }
      nd->sp[a].shared[c] = shared[3 * a + c];
    }
    for (int b = 0; b < ns; ++b) {
      nd->sp[a].proj[b] = proj[a][b];
    }
  }
  // the heat of theta, |(F^{1/2} dw)_a|^2 to species a in the momenta dw_a = I_a^{-1/2} Msq_a dS_a
  // weighted as the operator: hv_a = sum_k (theta_k - 1/2)^{1/2} I_a^{1/2} dir_ka c_k, c_k =
  // sum_b dir_kb Msq_b dS_b/mu_k
  double hv[FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES][3];
  for (int a = 0; a < ns; ++a) {
    for (int c = 0; c < 3; ++c) {
      hv[a][c] = 0.0;
    }
  }
  for (int k = 0; k < mot->num; ++k) {
    if (nd->sm.theta[k] > 0.5) {
      const double sq = sqrt(nd->sm.theta[k] - 0.5);
      double ck[3];
      for (int i = 0; i < 3; ++i) {
        ck[i] = 0.0;
        for (int b = 0; b < ns; ++b) {
          for (int j = 0; j < 3; ++j) {
            ck[i] += mot->dir[k][b] * Msq[b][i][j] * x[3 * b + j];
          }
        }
        ck[i] /= mot->mu[k];
      }
      for (int a = 0; a < ns; ++a) {
        for (int i = 0; i < 3; ++i) {
          hv[a][i] += sq * sqrt(I[a]) * mot->dir[k][a] * ck[i];
        }
      }
    }
  }
  for (int a = 0; a < ns; ++a) {
    extra[a] = hv[a][0] * hv[a][0] + hv[a][1] * hv[a][1] + hv[a][2] * hv[a][2];
  }
  for (int p = 0; p < nd->np; ++p) {
    const int a = nd->pair[p][0], b = nd->pair[p][1];
    double db[4];
    db[0] = -al[a] + al[b];
    for (int c = 0; c < 3; ++c) {
      db[1 + c] = al[a] * nd->sp[a].yth[c] - al[b] * nd->sp[b].yth[c];
    }
    for (int i = 0; i < 4; ++i) {
      double f = 0.0;
      for (int j = 0; j < 4; ++j) {
        f -= nd->L[p][i][j] * db[j];
      }
      R[a][i] += f;
      R[b][i] -= f;
    }
  }

  // the new states and the residuals
  for (int a = 0; a < ns; ++a) {
    struct fluid_em_coupling_sr_coll_species *sp = &nd->sp[a];
    double work = 0.0, s2 = 0.0, s02 = 0.0, Q = R[a][0];
    for (int c = 0; c < 3; ++c) {
      sp->S1[c] = sp->S0[c] + x[3 * a + c];
      work += x[3 * a + c] * (sp->S0[c] + 0.5 * x[3 * a + c]) / I[a];
      s2 += sp->S1[c] * sp->S1[c];
      s02 += sp->S0[c] * sp->S0[c];
      Q -= sp->yth[c] * R[a][1 + c];
    }
    // |S_T|^2 (fluid_em_coupling_sr_coll_state_momentum)
    const double sa = sqrt(s02) + sp->theta_T * (sqrt(s2) - sqrt(s02)), s2a = sa * sa;
    if (!sp->is_sr) {
      sp->tau1 = sp->tau0 + work;
      continue;
    }
    sp->tau1 = sp->tau0 + work + dt * Q + extra[a];
    if (!isfinite(sp->tau1)) {
      return false;
    }
    const double rD2 = 1.0 / (sp->D * sp->D);
    if (sp->is_coll) {
      // the temperature of the alpha at |S_T|, and the energies of the momenta before and after at
      // it against theta_T of the way to the new energy (defined for any alpha, which a state of
      // those momenta and energies may not have)
      const double th =
        fluid_em_coupling_sr_coll_theta_at(sp->eos, s2a * rD2, sp->mass * al[a], sp->thT);
      sp->thT = th;
      const double tau_a0 = fluid_em_coupling_sr_coll_tau(sp->eos, sp->D, s02 * rD2, th);
      const double tau_a1 = fluid_em_coupling_sr_coll_tau(sp->eos, sp->D, s2 * rD2, th);
      res[sp->out_l] =
        ((1.0 - sp->theta_T) * (tau_a0 - sp->tau0) + sp->theta_T * (tau_a1 - sp->tau1)) /
        (sp->theta_T * sp->tau0);
      double ST[3];
      fluid_em_coupling_sr_coll_state_momentum(sp->S0, sp->S1, sp->theta_T, ST);
      for (int c = 0; c < 3; ++c) {
        res[sp->out_S + c] = (sp->SL[c] - ST[c]) / sp->I0;
      }
    }
    // the secant inertia of the isentrope of the old state at the new momentum, and for a
    // colliding species the mean of it and that of the isentrope of the new state at the old one:
    // the work dS . ybar is then the change of the energy along the isentropes, and only the heat
    // changes the entropy (an inertia of the end state, at which a stiff step would balance the
    // velocities of that state, cools a species that the field accelerates or decelerates)
    struct fluid_em_coupling_sr_pt pt;
    fluid_em_coupling_sr_invert(sp->eos, &sp->is, 0.5 * s2 * rD2, sp->y_isen, &pt);
    sp->y_isen = pt.y;
    double dG, Gt = fluid_em_coupling_sr_secant(&sp->is, &pt, &dG);
    if (sp->is_coll) {
      const double q5[5] = {sp->D, sp->S1[0], sp->S1[1], sp->S1[2], sp->tau1};
      struct sr_euler_prim prim;
      sr_euler_prim_vars_from(sp->eos, q5, sp->th1, &prim);
      if (prim.theta > 0.0) {
        sp->th1 = prim.theta;
        struct fluid_em_coupling_sr_isen is1;
        fluid_em_coupling_sr_isen_init(sp->eos, s2 * rD2, prim.theta, &is1);
        struct fluid_em_coupling_sr_pt pt1;
        fluid_em_coupling_sr_invert(sp->eos, &is1, sp->is.sig0, sp->y1, &pt1);
        sp->y1 = pt1.y;
        Gt = 0.5 * (Gt + fluid_em_coupling_sr_secant(&is1, &pt1, &dG));
      } else {
        nd->is_valid = false;
      }
    }
    res[sp->out_G] = (w[sp->out_G] - Gt) / Gt;
    if (!isfinite(res[sp->out_G]) || (sp->is_coll && !isfinite(res[sp->out_l]))) {
      return false;
    }
  }
  return true;
}

// Newton's method on the residuals of fluid_em_coupling_sr_coll_eval from w (the solution on
// output), to the tolerance of the node (or to round-off within FLUID_EM_COUPLING_SR_COLL_STALL
// times it). Returns the number of steps, or -1 if it fails or ends at new states that are not
// states; the node holds the last evaluation at w.
GKYL_CU_DH static inline int
fluid_em_coupling_sr_coll_newton(struct fluid_em_coupling_sr_coll_node *nd, double *w)
{
  const int n = nd->nout;
  double r[FLUID_EM_COUPLING_SR_COLL_MAX_OUTER], rt[FLUID_EM_COUPLING_SR_COLL_MAX_OUTER];
  double wt[FLUID_EM_COUPLING_SR_COLL_MAX_OUTER];
  bool is_G[FLUID_EM_COUPLING_SR_COLL_MAX_OUTER];
  for (int j = 0; j < n; ++j) {
    is_G[j] = false;
  }
  for (int s = 0; s < nd->ns; ++s) {
    if (nd->sp[s].out_G >= 0) {
      is_G[nd->sp[s].out_G] = true;
    }
  }
  if (!fluid_em_coupling_sr_coll_eval(nd, w, r)) {
    return -1;
  }
  for (int it = 0; it < FLUID_EM_COUPLING_SR_COLL_MAX_ITER; ++it) {
    double rmax = 0.0, rnorm = 0.0;
    for (int i = 0; i < n; ++i) {
      rmax = fmax(rmax, fabs(r[i]));
      rnorm += r[i] * r[i];
    }
    if (rmax <= nd->tol) {
      return nd->is_valid ? it : -1;
    }
    // the Jacobian by differences (G: relative steps, ln(m alpha) and S_L/I0: absolute ones), or
    // the one kept from an earlier step
    const bool is_fresh = !nd->has_jac;
    if (is_fresh) {
      for (int j = 0; j < n; ++j) {
        double h = is_G[j] ? 1.0e-7 * w[j] : 1.0e-7;
        for (int i = 0; i < n; ++i) {
          wt[i] = w[i];
        }
        wt[j] += h;
        if (!fluid_em_coupling_sr_coll_eval(nd, wt, rt)) {
          h = -h;
          wt[j] = w[j] + h;
          if (!fluid_em_coupling_sr_coll_eval(nd, wt, rt)) {
            return -1;
          }
        }
        for (int i = 0; i < n; ++i) {
          nd->jac[i][j] = (rt[i] - r[i]) / h;
        }
      }
      nd->has_jac = true;
    }
    double J[FLUID_EM_COUPLING_SR_COLL_MAX_VAR][FLUID_EM_COUPLING_SR_COLL_MAX_VAR];
    double dw[FLUID_EM_COUPLING_SR_COLL_MAX_VAR];
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) {
        J[i][j] = nd->jac[i][j];
      }
      dw[i] = -r[i];
    }
    if (!fluid_em_coupling_sr_coll_linsolve(n, J, dw)) {
      if (is_fresh) {
        return -1;
      }
      nd->has_jac = false;
      continue;
    }
    // a step changes ln(m alpha) and S_L/I0 by at most 1 and G by at most half of it
    double big = 0.0;
    for (int j = 0; j < n; ++j) {
      big = fmax(big, is_G[j] ? 2.0 * fabs(dw[j] / w[j]) : fabs(dw[j]));
    }
    double t = big > 1.0 ? 1.0 / big : 1.0;
    bool is_done = false;
    // with a kept Jacobian the step must cut the residual tenfold, else the Jacobian is renewed; with a
    // new one the step is halved until the residual falls
    for (int k = 0; k < (is_fresh ? FLUID_EM_COUPLING_SR_COLL_MAX_HALVE : 1); ++k) {
      for (int i = 0; i < n; ++i) {
        wt[i] = w[i] + t * dw[i];
      }
      if (fluid_em_coupling_sr_coll_eval(nd, wt, rt)) {
        double tnorm = 0.0;
        for (int i = 0; i < n; ++i) {
          tnorm += rt[i] * rt[i];
        }
        if (is_fresh ? tnorm < (1.0 - 1.0e-4 * t) * rnorm : tnorm <= 0.01 * rnorm) {
          is_done = true;
          break;
        }
      }
      t *= 0.5;
    }
    if (!is_done) {
      if (!is_fresh) {
        // r is that of w: the next iteration takes a new Jacobian at w
        nd->has_jac = false;
        continue;
      }
      fluid_em_coupling_sr_coll_eval(nd, w, r);
      return rmax <= FLUID_EM_COUPLING_SR_COLL_STALL * nd->tol && nd->is_valid ? it : -1;
    }
    for (int i = 0; i < n; ++i) {
      w[i] = wt[i];
      r[i] = rt[i];
    }
  }
  return -1;
}

// The weights of a step dt: theta of the motions and theta_T of the colliding species, and the
// coefficients of the resistive layer.
GKYL_CU_DH static inline void
fluid_em_coupling_sr_coll_set_dt(struct fluid_em_coupling_sr_coll_node *nd, double dt)
{
  nd->dt = dt;
  nd->has_jac = false;
  fluid_em_coupling_layer_coeffs(nd->sigma * dt, &nd->g2, &nd->phi, &nd->phi2);
  for (int s = 0; s < nd->ns; ++s) {
    struct fluid_em_coupling_sr_coll_species *sp = &nd->sp[s];
    sp->theta_T = sp->is_coll ? fluid_em_coupling_coll_theta(dt * sp->rate_T) : 1.0;
  }
}

// The solve from the unknowns w (the solution on output). Returns the number of Newton steps, or -1
// if it fails.
GKYL_CU_DH static inline int
fluid_em_coupling_sr_coll_solve(struct fluid_em_coupling_sr_coll_node *nd, double *w)
{
  return fluid_em_coupling_sr_coll_newton(nd, w);
}

// Fill the node with the state before a step: the species, the pairs that collide (with their
// matrices), the motions and the rates of the equilibration; extra: a force per unit volume of each
// species the solve adds with take_force (NULL: none); w0: the start of the Newton unknowns. Returns
// the largest rate (of a motion or an equilibration).
GKYL_CU_DH static inline double
fluid_em_coupling_sr_coll_node_init(
  struct fluid_em_coupling_sr_coll_node *nd, int num_species, const double *mass,
  const double *qbym, const bool *is_sr, const struct sr_euler_eos *sr_eos, const double *rho,
  const double *energy, const double *accel, int num_pairs, const int (*pair)[2],
  const double *coef, const double *force, const double *extra, const double *M, const double *E,
  double *w0
)
{
  nd->ns = num_species;
  nd->tol = FLUID_EM_COUPLING_SR_COLL_TOL;
  for (int c = 0; c < 3; ++c) {
    nd->E0[c] = E[c];
  }
  for (int s = 0; s < num_species; ++s) {
    struct fluid_em_coupling_sr_coll_species *sp = &nd->sp[s];
    sp->is_sr = is_sr[s];
    sp->is_coll = false;
    sp->out_G = -1;
    sp->out_l = -1;
    sp->out_S = -1;
    sp->eos = &sr_eos[s];
    sp->mass = mass[s];
    sp->D = rho[s];
    sp->qn = qbym[s] * rho[s];
    sp->tau0 = energy[s];
    sp->rate_T = 0.0;
    sp->y_isen = 0.0;
    double s2 = 0.0;
    for (int c = 0; c < 3; ++c) {
      sp->S0[c] = M[3 * s + c];
      sp->SL[c] = M[3 * s + c];
      sp->accel[c] = accel[3 * s + c];
      sp->force[c] = force ? force[3 * s + c] : 0.0;
      sp->extra[c] = extra ? extra[3 * s + c] : 0.0;
      s2 += M[3 * s + c] * M[3 * s + c];
    }
    sp->th0 = 0.0;
    sp->W0 = 1.0;
    sp->I0 = rho[s];
    sp->alpha0 = 0.0;
    if (sp->is_sr) {
      const double q5[5] = {rho[s], M[3 * s], M[3 * s + 1], M[3 * s + 2], energy[s]};
      struct sr_euler_prim prim;
      sr_euler_prim_vars(sp->eos, q5, &prim);
      sp->th0 = prim.theta;
      sp->W0 = prim.w;
      sp->I0 = rho[s] * prim.h * prim.w;
      sp->alpha0 = prim.theta > 0.0 ? prim.w / (mass[s] * prim.theta) : 0.0;
      fluid_em_coupling_sr_isen_init(sp->eos, s2 / (rho[s] * rho[s]), prim.theta, &sp->is);
      if (prim.theta > 0.0) {
        nd->tol = fmax(nd->tol, DBL_EPSILON * (1.0 + prim.w * prim.w / prim.theta));
      }
    }
    sp->thL = sp->th0;
    sp->thT = sp->th0;
    sp->th1 = sp->th0;
    sp->y1 = 0.0;
  }
  // the pairs that collide at this node, and their matrices before the step
  nd->np = 0;
  for (int p = 0; p < num_pairs; ++p) {
    const int a = pair[p][0], b = pair[p][1];
    if (coef[p] > 0.0 && nd->sp[a].th0 > 0.0 && nd->sp[b].th0 > 0.0) {
      nd->pair[nd->np][0] = a;
      nd->pair[nd->np][1] = b;
      nd->coef[nd->np] = coef[p];
      nd->sp[a].is_coll = true;
      nd->sp[b].is_coll = true;
      fluid_em_coupling_sr_coll_matrix(
        coef[p], &nd->sp[a], nd->sp[a].S0, nd->sp[a].th0, &nd->sp[b], nd->sp[b].S0, nd->sp[b].th0,
        nd->L[nd->np]
      );
      nd->np += 1;
    }
  }
  for (int s = 0; s < num_species; ++s) {
    struct fluid_em_coupling_sr_coll_species *sp = &nd->sp[s];
    if (sp->is_coll) {
      fluid_em_coupling_sr_coll_response_sqrt(sp->eos, sp->D, sp->S0, sp->th0, sp->M0sq);
    }
  }
  // the motions and the rates of the equilibration of the state before the step
  double L00[FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES], I0[FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES];
  for (int s = 0; s < num_species; ++s) {
    L00[s] = 0.0;
    I0[s] = nd->sp[s].I0;
    for (int r = 0; r < num_species; ++r) {
      nd->K[s][r] = 0.0;
    }
  }
  for (int p = 0; p < nd->np; ++p) {
    const int a = nd->pair[p][0], b = nd->pair[p][1];
    double Ls[3][3];
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        Ls[i][j] = nd->L[p][1 + i][1 + j];
      }
    }
    const double lam = fluid_em_coupling_sr_coll_max_eig(Ls);
    const struct fluid_em_coupling_sr_coll_species *sa = &nd->sp[a], *sb = &nd->sp[b];
    const double K = lam * (sa->alpha0 * sb->I0 + sb->alpha0 * sa->I0) / (sa->I0 + sb->I0);
    nd->K[a][b] += K;
    nd->K[b][a] += K;
    L00[a] += nd->L[p][0][0];
    L00[b] += nd->L[p][0][0];
  }
  fluid_em_coupling_sr_coll_modes(num_species, I0, nd->K, 0.0, &nd->sm);
  double rate_max = 0.0;
  for (int k = 0; k < nd->sm.mot.num; ++k) {
    rate_max = fmax(rate_max, nd->sm.mot.rate[k]);
  }
  for (int s = 0; s < num_species; ++s) {
    struct fluid_em_coupling_sr_coll_species *sp = &nd->sp[s];
    if (sp->is_coll) {
      // |d alpha/d tau| at fixed D and S
      const double th = sp->th0;
      double hm1, dh, s2 = 0.0;
      sr_euler_eos_hm1_dh(sp->eos, th, &hm1, &dh);
      for (int c = 0; c < 3; ++c) {
        s2 += sp->S0[c] * sp->S0[c];
      }
      const double h = 1.0 + hm1, u2 = s2 / (sp->D * sp->D * h * h), w2 = 1.0 + u2;
      const double cth = u2 / w2 * th * dh / h;
      const double dal = sp->alpha0 * (1.0 + cth) / th;
      const double dtau = sp->D / sqrt(w2) * (dh - 1.0 - cth);
      sp->rate_T = dal / dtau * L00[s];
      rate_max = fmax(rate_max, sp->rate_T);
    }
  }
  // the Newton unknowns
  nd->nout = 0;
  for (int s = 0; s < num_species; ++s) {
    struct fluid_em_coupling_sr_coll_species *sp = &nd->sp[s];
    if (sp->is_sr) {
      sp->out_G = nd->nout++;
      w0[sp->out_G] = sp->I0 / sp->D;
    }
    if (sp->is_coll) {
      sp->out_l = nd->nout++;
      w0[sp->out_l] = log(sp->mass * sp->alpha0);
      sp->out_S = nd->nout;
      for (int c = 0; c < 3; ++c) {
        w0[nd->nout++] = sp->S0[c] / sp->I0;
      }
    }
  }
  return rate_max;
}

// Whether the last evaluation keeps the entropy sum_s (D_s/m_s) (phi(Theta_s) + ln W_s) of the
// relativistic species of positive Theta (up to a constant at fixed D) from falling by more than the
// precision of the solve: the tolerance times the energies of the species before and after at
// their alpha, the change of the entropy of a change of the energy at fixed momentum. The work is
// isentropic and the heat of the friction and of theta is positive at the alphas of the solve, but
// a step that changes the alphas or the rates of the equilibration far from those of the state
// before (a field that boosts a species) may overshoot the equilibration: such a solve is taken as
// failed, and the step in parts.
GKYL_CU_DH static inline bool
fluid_em_coupling_sr_coll_entropy_ok(const struct fluid_em_coupling_sr_coll_node *nd)
{
  double ds = 0.0, scale = 0.0;
  for (int s = 0; s < nd->ns; ++s) {
    const struct fluid_em_coupling_sr_coll_species *sp = &nd->sp[s];
    if (sp->is_sr && sp->th0 > 0.0) {
      const double q5[5] = {sp->D, sp->S1[0], sp->S1[1], sp->S1[2], sp->tau1};
      struct sr_euler_prim prim;
      sr_euler_prim_vars(sp->eos, q5, &prim);
      if (!(prim.theta > 0.0)) {
        return false;
      }
      const double dphi = sr_euler_eos_dphi(
        sp->eos, sp->th0, log(prim.theta / sp->th0), prim.theta, prim.theta - sp->th0
      );
      ds += sp->D / sp->mass * (dphi + log(prim.w / sp->W0));
      scale += sp->alpha0 * (fabs(sp->tau0) + fabs(sp->tau1));
    }
  }
  return ds >= -10.0 * nd->tol * scale;
}

// The solve of the step dt of a node filled by fluid_em_coupling_sr_coll_node_init, from w0: at
// dt, or by continuation in the step where that fails, from the step that resolves the largest
// rate, doubling it up to dt (each solve from the solution of the step before; theta and theta_T
// are continuous in the step, and the motions do not depend on it). A solve is found where Newton's
// method converges to states that keep the entropy (fluid_em_coupling_sr_coll_entropy_ok). Returns
// the fraction of dt whose solve it found (1, or less where the continuation stops; 0: none), whose
// results the node holds; num_it: the number of Newton steps.
GKYL_CU_DH static inline double
fluid_em_coupling_sr_coll_node_step(
  struct fluid_em_coupling_sr_coll_node *nd, double dt, double rate_max, const double *w0,
  int *num_it
)
{
  double w[FLUID_EM_COUPLING_SR_COLL_MAX_OUTER];
  for (int i = 0; i < nd->nout; ++i) {
    w[i] = w0[i];
  }
  fluid_em_coupling_sr_coll_set_dt(nd, dt);
  *num_it = fluid_em_coupling_sr_coll_solve(nd, w);
  if (*num_it >= 0 && fluid_em_coupling_sr_coll_entropy_ok(nd)) {
    return 1.0;
  }
  struct fluid_em_coupling_sr_coll_node nd_ok = *nd;
  double w_ok[FLUID_EM_COUPLING_SR_COLL_MAX_OUTER];
  for (int i = 0; i < nd->nout; ++i) {
    w_ok[i] = w0[i];
  }
  double f_ok = 0.0, f = rate_max * dt > 1.0 ? 1.0 / (rate_max * dt) : 0.5;
  *num_it = 0;
  for (int stage = 0; stage < FLUID_EM_COUPLING_SR_COLL_MAX_STAGES && f_ok < 1.0; ++stage) {
    fluid_em_coupling_sr_coll_set_dt(nd, f * dt);
    for (int i = 0; i < nd->nout; ++i) {
      w[i] = w_ok[i];
    }
    for (int s = 0; s < nd->ns; ++s) {
      struct fluid_em_coupling_sr_coll_species *sp = &nd->sp[s];
      sp->thL = sp->th0;
      sp->thT = sp->th0;
      sp->th1 = sp->th0;
      sp->y1 = 0.0;
      sp->y_isen = 0.0;
    }
    const int it = fluid_em_coupling_sr_coll_solve(nd, w);
    if (it >= 0 && fluid_em_coupling_sr_coll_entropy_ok(nd)) {
      *num_it += it;
      f_ok = f;
      nd_ok = *nd;
      for (int i = 0; i < nd->nout; ++i) {
        w_ok[i] = w[i];
      }
      f = fmin(1.0, 2.0 * f);
    } else if (f - f_ok > 1.0e-3 * f_ok) {
      f = f_ok + 0.25 * (f - f_ok);
    } else {
      break;
    }
  }
  *nd = nd_ok;
  return f_ok;
}

// Locally implicit fluid-Maxwell source solve at one node with Coulomb collisions among special
// relativistic species (see above).
//   mass, qbym:     mass and charge/mass ratio of each species.
//   is_sr, sr_eos:  whether each species is relativistic, and its equation of state.
//   dt_share:       step of the weights of the shared force (the source step of the staggered
//                   split passes the longer of the transport step after and the solve,
//                   fluid_em_coupling_sr_coll_node_split_step).
//   rho, energy:    density (rho, or D) and energy (tau of a relativistic species; not read for a
//                   Newtonian one) at the node.
//   accel:          applied acceleration; it acts on the inertia D G of a relativistic species.
//   num_pairs, pair, coef: the pairs of relativistic species that collide and their coefficients
//                   kappa at the node (a pair with kappa <= 0 or a species with Theta <= 0 does not
//                   collide).
//   force:          force of the transport step on each species per unit volume (force[3 s + c]).
//   M, E:           momentum (S) and E: old time in, new time out.
//   denergy:        output, the change of the energy density of each species.
//   share:          output, the shared force on each species and its work per unit time.
//   extra:          a force per unit volume of each species that the solve adds to force with
//                   take_force (extra[3 s + c]; NULL: none).
//   proj:           output, the projector of the share (fluid_em_coupling_coll_proj; NULL: not
//                   written).
//   yth_mean:       output, the mean over the parts of the step of the flows y_th of each species
//                   (yth_mean[3 s + c]; NULL: not written).
//   sigma_dt:       sigma dt of the resistive layer at the node (0: none).
//   E_mean:         output, the time mean over the step of the field at which the currents do work,
//                   sum_k (dt_k/dt) (E_k + E_{k+1})/2 over the parts k of the step (below), so that
//                   a known current J does the work -dt J . E_mean on the field (NULL: not
//                   written). With the step in one part it is (E^n + E^{n+1})/2. Where the solve
//                   fails, the field the parts found left stands for the rest of the step.
// The other arguments are those of fluid_em_coupling_coll_node_solve. A solve whose Newton
// iteration fails from the state before the step (where the equilibration or the friction is so
// stiff that the old temperatures are far from the new ones) is found by continuation in the step
// (fluid_em_coupling_sr_coll_node_step). Where that stops short of dt (beyond some step the solve
// may have no solution with states: the energy of a species is not kept positive by construction,
// as in the Newtonian solve), the step is taken in parts, each the solve of the rest of the step
// from the state the part before left, or of what the continuation reaches of it; the shared force,
// its work per unit time and the projector are then the means over the parts. Returns the number of Newton
// steps, or -1 if the solve failed (the node then keeps the state of the parts it found).
GKYL_CU_DH static inline int
fluid_em_coupling_sr_coll_node_solve_mode(
  int num_species, const double *mass, const double *qbym, const bool *is_sr,
  const struct sr_euler_eos *sr_eos, double epsilon0, bool is_field_static, double dt,
  double dt_share, double sigma_dt, const double *rho, const double *energy, const double *accel,
  int num_pairs, const int (*pair)[2], const double *coef, const double *force, bool take_force,
  const double *extra, const double *ext_E, const double *B, const double *app_current, double *M,
  double *E, double *denergy, double share[][FLUID_EM_COUPLING_COLL_NUM_SHARE],
  double proj[][GKYL_MAX_SPECIES], double *yth_mean, double *E_mean
)
{
  struct fluid_em_coupling_sr_coll_node nd;
  nd.take_force = take_force;
  nd.epsilon0 = epsilon0;
  nd.is_field_static = is_field_static;
  nd.dt_share = dt_share;
  nd.sigma = dt > 0.0 ? sigma_dt / dt : 0.0;
  for (int c = 0; c < 3; ++c) {
    nd.ext_E[c] = ext_E[c];
    nd.B[c] = B[c];
    nd.app_current[c] = app_current[c];
  }
  // the state of the node (advanced by the steps of the solve that are found), and the share
  double Mc[3 * FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES], en[FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES];
  double Ec[3], shared[FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES][FLUID_EM_COUPLING_COLL_NUM_SHARE];
  double proj_mean[FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES][FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES];
  double ym[3 * FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES];
  for (int s = 0; s < num_species; ++s) {
    en[s] = is_sr[s] ? energy[s] : 0.0;
    for (int c = 0; c < 3; ++c) {
      Mc[3 * s + c] = M[3 * s + c];
      ym[3 * s + c] = 0.0;
    }
    for (int c = 0; c < FLUID_EM_COUPLING_COLL_NUM_SHARE; ++c) {
      shared[s][c] = 0.0;
    }
    for (int r = 0; r < num_species; ++r) {
      proj_mean[s][r] = 0.0;
    }
  }
  double Em[3];
  for (int c = 0; c < 3; ++c) {
    Ec[c] = E[c];
    Em[c] = 0.0;
  }
  // The step, in parts where the continuation stops short of it: each part keeps the energy and
  // momentum and leaves states, from the state of the part before.
  int num_it = 0;
  double t_done = 0.0;
  for (int part = 0; part < FLUID_EM_COUPLING_SR_COLL_MAX_PARTS && t_done < dt; ++part) {
    double w0[FLUID_EM_COUPLING_SR_COLL_MAX_OUTER];
    const double rate_max = fluid_em_coupling_sr_coll_node_init(
      &nd, num_species, mass, qbym, is_sr, sr_eos, rho, en, accel, num_pairs, pair, coef, force,
      extra, Mc, Ec, w0
    );
    const double dt_part = dt - t_done;
    int it;
    const double f = fluid_em_coupling_sr_coll_node_step(&nd, dt_part, rate_max, w0, &it);
    if (f <= 0.0) {
      break;
    }
    num_it += it;
    const double dt_done = f == 1.0 ? dt_part : f * dt_part;
    for (int s = 0; s < num_species; ++s) {
      const struct fluid_em_coupling_sr_coll_species *sp = &nd.sp[s];
      en[s] = sp->tau1;
      for (int c = 0; c < 3; ++c) {
        Mc[3 * s + c] = sp->S1[c];
        shared[s][c] += dt_done / dt * sp->shared[c];
        shared[s][3] += dt_done / dt * sp->shared[c] * sp->yth[c];
        ym[3 * s + c] += dt_done / dt * sp->yth[c];
      }
      for (int r = 0; r < num_species; ++r) {
        proj_mean[s][r] += dt_done / dt * sp->proj[r];
      }
    }
    for (int c = 0; c < 3; ++c) {
      Em[c] += 0.5 * dt_done * (Ec[c] + nd.E1[c]);
      Ec[c] = nd.E1[c];
    }
    t_done = f == 1.0 ? dt : t_done + dt_done;
  }
  // the parts found (all of the step, or the old state if none)
  for (int s = 0; s < num_species; ++s) {
    denergy[s] = is_sr[s] ? en[s] - energy[s] : en[s];
    for (int c = 0; c < 3; ++c) {
      M[3 * s + c] = Mc[3 * s + c];
    }
    for (int c = 0; c < FLUID_EM_COUPLING_COLL_NUM_SHARE; ++c) {
      share[s][c] = shared[s][c];
    }
    for (int r = 0; proj && r < num_species; ++r) {
      proj[s][r] = proj_mean[s][r];
    }
    for (int c = 0; yth_mean && c < 3; ++c) {
      yth_mean[3 * s + c] = ym[3 * s + c];
    }
  }
  for (int c = 0; c < 3; ++c) {
    E[c] = Ec[c];
  }
  if (E_mean) {
    // over the parts found, and the field they left over the rest of the step (none where the solve
    // succeeded)
    for (int c = 0; c < 3; ++c) {
      E_mean[c] = dt > 0.0 ? (Em[c] + (dt - fmin(t_done, dt)) * E[c]) / dt : E[c];
    }
  }
  return t_done == dt ? num_it : -1;
}

// The solve of the run, with the share of the force of the transport step (see
// fluid_em_coupling_sr_coll_node_solve_mode).
GKYL_CU_DH static inline int
fluid_em_coupling_sr_coll_node_solve(
  int num_species, const double *mass, const double *qbym, const bool *is_sr,
  const struct sr_euler_eos *sr_eos, double epsilon0, bool is_field_static, double dt,
  double dt_share, double sigma_dt, const double *rho, const double *energy, const double *accel,
  int num_pairs, const int (*pair)[2], const double *coef, const double *force, const double *ext_E,
  const double *B, const double *app_current, double *M, double *E, double *denergy,
  double share[][FLUID_EM_COUPLING_COLL_NUM_SHARE]
)
{
  return fluid_em_coupling_sr_coll_node_solve_mode(
    num_species, mass, qbym, is_sr, sr_eos, epsilon0, is_field_static, dt, dt_share, sigma_dt, rho,
    energy, accel, num_pairs, pair, coef, force, false, 0, ext_E, B, app_current, M, E, denergy,
    share, 0, 0, 0
  );
}

// Source step of the staggered split (vlasov_update_op_split.c) with Coulomb collisions among
// relativistic species, as fluid_em_coupling_coll_node_split_step: the momenta give back the offset of
// the transport step before, (dt_old/2)(F - P_old), the solve over dt = (dt_old + dt_new)/2 takes
// all of the force F of the transport step (take_force) and the change Delta of the share of the
// step before to the middle of the solve (fluid_em_coupling_coll_node_split_step), and the momenta
// take the offset of the transport step after, (dt_new/2)(F - P), with P the share of the solve with
// the weights of max(dt_new, dt), the longer of that step and the solve, so that a motion the solve
// takes with theta > 1/2 has all of its force in the share for any steps
// (fluid_em_coupling_coll_node_split_step; the mean over the parts of the step; P_old for the
// output, is_sync). A
// relativistic species keeps D and its entropy in the kicks (fluid_em_coupling_sr_kick), a
// Newtonian one its internal energy. Returns as fluid_em_coupling_sr_coll_node_solve.
//   share_old:  the share the transport step before took back, [P_old (3), W, D (3)]
//               (FLUID_EM_COUPLING_COLL_NUM_SPLIT; NULL: none).
//   M, E:       old time in, new time out.
//   denergy:    output, the change of the energy density of each species.
//   proj:       output, the projector of the share of the transport step after (the mean over the
//               parts of the step, see fluid_em_coupling_coll_node_split_step; not written for the
//               output).
//   rep:        output, the work of the kicks less that of the offsets at the mean velocities of
//               the solve (see fluid_em_coupling_coll_node_split_step).
//   wshare:     output, the work of the impulse of the share in the solve at the mean of its flows
//               y_th over the parts of the step, summed over the species (see
//               fluid_em_coupling_coll_node_split_step).
//   E_mean:     output, the time mean of the field over the solve (see
//               fluid_em_coupling_sr_coll_node_solve_mode; NULL: not written).
// The other arguments are those of fluid_em_coupling_sr_coll_node_solve.
GKYL_CU_DH static inline int
fluid_em_coupling_sr_coll_node_split_step(
  int num_species, const double *mass, const double *qbym, const bool *is_sr,
  const struct sr_euler_eos *sr_eos, double epsilon0, bool is_field_static, double dt_old,
  double dt_new, bool is_sync, double sigma_dt, const double *rho, const double *energy,
  const double *accel, int num_pairs, const int (*pair)[2], const double *coef, const double *force,
  const double share_old[][FLUID_EM_COUPLING_COLL_NUM_SPLIT], const double *ext_E, const double *B,
  const double *app_current, double *M, double *E, double *denergy, double proj[][GKYL_MAX_SPECIES],
  double *rep, double *wshare, double *E_mean
)
{
  const double dt = 0.5 * (dt_old + dt_new);
  // the step of the weights of the share of the transport step after (see above)
  const double dt_share = fmax(dt_new, dt);
  // the change of the share of the step before from its middle to the middle of the solve
  double delta[3 * FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES];
  const double dfac = dt_old > 0.0 ? (dt_old + dt_new) / (4.0 * dt_old) : 0.0;
  for (int s = 0; s < num_species; ++s) {
    for (int c = 0; c < 3; ++c) {
      delta[3 * s + c] = share_old ? dfac * share_old[s][4 + c] : 0.0;
    }
  }
  double en[FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES], en_in[FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES];
  double M_in[3 * FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES];
  double kick_old[3 * FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES];
  double work = 0.0;
  for (int s = 0; s < num_species; ++s) {
    for (int c = 0; c < 3; ++c) {
      kick_old[3 * s + c] =
        -0.5 * dt_old * (force[3 * s + c] - (share_old ? share_old[s][c] : 0.0));
    }
    en[s] = energy[s];
    denergy[s] =
      fluid_em_coupling_sr_kick(&sr_eos[s], is_sr[s], rho[s], &en[s], &M[3 * s], &kick_old[3 * s]);
    work += denergy[s];
    en_in[s] = en[s];
    for (int c = 0; c < 3; ++c) {
      M_in[3 * s + c] = M[3 * s + c];
    }
  }
  double dsolve[FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES],
    ym[3 * FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES];
  double share_solve[FLUID_EM_COUPLING_SR_COLL_MAX_SPECIES][FLUID_EM_COUPLING_COLL_NUM_SHARE];
  const int status = fluid_em_coupling_sr_coll_node_solve_mode(
    num_species, mass, qbym, is_sr, sr_eos, epsilon0, is_field_static, dt, dt_share, sigma_dt, rho,
    en, accel, num_pairs, pair, coef, force, true, delta, ext_E, B, app_current, M, E, dsolve,
    share_solve, is_sync ? 0 : proj, ym, E_mean
  );
  double wsh = 0.0;
  for (int s = 0; s < num_species; ++s) {
    for (int c = 0; c < 3; ++c) {
      const double P_old = share_old ? share_old[s][c] : 0.0;
      wsh += (0.5 * dt_old * P_old + dt * delta[3 * s + c]) * ym[3 * s + c];
      wsh += is_sync ? 0.5 * dt_new * P_old * ym[3 * s + c] : 0.0;
    }
    wsh += is_sync ? 0.0 : 0.5 * dt_new * share_solve[s][3];
  }
  *wshare = wsh;
  for (int s = 0; s < num_species; ++s) {
    denergy[s] += dsolve[s];
    if (is_sr[s]) {
      en[s] += dsolve[s];
    }
    double v[3], dM[3];
    fluid_em_coupling_sr_mean_velocity(
      &sr_eos[s], is_sr[s], rho[s], &M_in[3 * s], en_in[s], &M[3 * s], en[s], v
    );
    for (int c = 0; c < 3; ++c) {
      const double P = is_sync && share_old ? share_old[s][c] : share_solve[s][c];
      dM[c] = -0.5 * dt_new * (force[3 * s + c] - P);
      work -= (kick_old[3 * s + c] + dM[c]) * v[c];
    }
    const double de =
      fluid_em_coupling_sr_kick(&sr_eos[s], is_sr[s], rho[s], &en[s], &M[3 * s], dM);
    denergy[s] += de;
    work += de;
  }
  *rep = work;
  return status;
}
