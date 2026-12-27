#pragma once

// Locally implicit fluid-Maxwell source solve at one point with collisions among any number of
// Newtonian species, and with static ones: friction, frictional heating and temperature
// equilibration, together with the Lorentz force and Ampere's law. As
// gkyl_fluid_em_coupling_node.h it is a solve at a point, for the finite-volume sources (one
// point per cell) and for the DG ones (the nodes of a cell).
//
// The friction must balance two forces that act in different steps of the split: the electric
// field (Ohm's law), which is in this solve, and the pressure gradient (diffusion), which is in
// the transport step. A friction in only one of the two steps gets the balance with the force of
// the other step right only if it is time centred, and a time-centred friction reflects the
// relative flow for nu dt > 2. So
//  - the solve is in the motions of the species that the friction relaxes independently: the
//    eigenvectors of the friction operator in the flows weighted by the square roots of the
//    densities, rho^{-1/2} (L + N) rho^{-1/2} (L_sr = delta_sr sum_q K_sq - K_sr, N_ss = rho_s nu_s
//    the friction with the static species), which relax at the rates x/dt of its eigenvalues and
//    are orthogonal in the kinetic energy. As functions of the operator, the solve, its heat and
//    its share do not depend on the order of the species, nor on the basis of motions of one rate
//    (a pair relaxes at K_ab (1/rho_a + 1/rho_b));
//  - the friction, E, the gyration, Ampere's law and the work take the flows at
//      u_th = u^n + theta (u^{n+1} - u^n),   theta = max(1/2, 1 - 1/(2 x))  for each motion:
//    time centred where the step resolves the friction (x <= 1), and backward Euler for
//    x -> infinity; no motion changes its sign by friction, as x (1 - theta) <= 1/2. (A theta fitted
//    to the exact relaxation, 1/(1 - exp(-x)) - 1/x, is above 1/2 for every x: it damps the
//    electrons that E holds against their pressure, which adds to the ambipolar diffusion where the
//    friction does not.) The temperatures relax to each other by the same rule at their own rates;
//  - a share w = min(1, x)^2 of the force of the transport step on each motion enters this solve, and
//    the transport step takes it back (the force and its work per unit time are returned in share).
//    There is no share without friction, and all of the force is in the solve for a stiff one, which
//    balances the friction with E and with the pressure gradient. The part of the forces that
//    accelerates the colliding species together, which no friction among them balances, stays in the
//    transport step.
// A motion is thus either time centred (x <= 1) or has all of its force in the solve (x >= 1): with
// the solve in the middle of the transport the balance of the friction with the forces of both steps
// is exact for any number of species and any rates. With a theta and a share by species instead, the
// drift of two species is up to 20% off where the friction is stiff for the light one only. The step
// of the staggered split (fluid_em_coupling_coll_node_split_step) takes all of the force in the solve and
// the offsets of the transport steps on each side out of it, which keeps the balance for any
// sequence of steps.
// The solve keeps the total energy exactly (that of the fluids and the field, and the work of the
// shared force and of the external field), and the heat it leaves in the species is not negative:
// the frictional heating at u_th, and (theta - 1/2) mu |v^{n+1} - v^n|^2 for each motion v (mu: its
// mass density) of what theta damps, |(F^{1/2} dw)_s|^2 to species s with F = sum_k (theta_k - 1/2)
// e_k e_k^T in the flows dw_s = rho_s^{1/2} (u_s^{n+1} - u_s^n) weighted as the operator (e_k: the
// motions, unit vectors in them), which a pair shares as rho_b/(rho_a + rho_b) to a.

#include <float.h>
#include <math.h>
#include <stdbool.h>

#include <gkyl_fluid_em_coupling_node.h>
#include <gkyl_util.h>

// Largest number of unknowns of a component: the species and the field.
#define FLUID_EM_COUPLING_COLL_MAX_VAR (GKYL_MAX_SPECIES + 1)

// Number of values per node of the collisions of a species with static species
// [nu, V (3), lam, C, W_0, u_c (3), sum_n W_n |u_n - u_c|^2] (see gkyl_fluid_coll_static.h), of
// the averages the solve returns, [u_th (3), var, e_th] (the input of the gains from the static
// species: var |u - u_th|^2 of the heat of theta, e_th = (3/2) n T_th), and of the shared force,
// [force (3), its work per unit time].
#define FLUID_EM_COUPLING_COLL_NUM_STATIC 11
#define FLUID_EM_COUPLING_COLL_NUM_AVG 5
#define FLUID_EM_COUPLING_COLL_NUM_SHARE 4
// Number of values of a species of the share that the transport step before the source step of the
// staggered split took back (fluid_em_coupling_coll_node_split_step): [P (3), W, D (3)], the
// SSP-RK3 mean P of the shares of its stages, its work per unit time W at the velocities of the
// stages, and D = P_2 - P_1, the share of its second stage (the forward-Euler state at the end of
// the step) less that of its first (the state at its start), h dP/dt to first order, scaled down
// where the stages do not resolve the share in time (gkyl_dg_calc_fluid_em_coupling_stage_share).
#define FLUID_EM_COUPLING_COLL_NUM_SPLIT 7

// Solve a complex linear system in place by elimination with partial pivoting (real and imaginary
// parts apart; ar, ai: the matrix, row after row; br, bi: right-hand side in, solution out). The
// matrix of the solve below, scaled to a unit diagonal, is a positive definite one plus the
// skew one of the gyration and of the coupling to E; the pivoting keeps the accuracy where that is
// large (omega_p dt >> 1), which the elimination in the order of the unknowns loses.
GKYL_CU_DH static inline void
fluid_em_coupling_coll_linsolve(
  int n, double ar[][FLUID_EM_COUPLING_COLL_MAX_VAR], double ai[][FLUID_EM_COUPLING_COLL_MAX_VAR],
  double *br, double *bi
)
{
  for (int k = 0; k < n; ++k) {
    int piv = k;
    double big = 0.0;
    for (int i = k; i < n; ++i) {
      const double mag = ar[i][k] * ar[i][k] + ai[i][k] * ai[i][k];
      if (mag > big) {
        big = mag;
        piv = i;
      }
    }
    if (piv != k) {
      for (int j = k; j < n; ++j) {
        const double tr = ar[k][j], ti = ai[k][j];
        ar[k][j] = ar[piv][j];
        ai[k][j] = ai[piv][j];
        ar[piv][j] = tr;
        ai[piv][j] = ti;
      }
      const double tr = br[k], ti = bi[k];
      br[k] = br[piv];
      bi[k] = bi[piv];
      br[piv] = tr;
      bi[piv] = ti;
    }
    const double pr = ar[k][k] / big, pi = -ai[k][k] / big; // 1/pivot
    for (int i = k + 1; i < n; ++i) {
      const double lr = ar[i][k] * pr - ai[i][k] * pi, li = ar[i][k] * pi + ai[i][k] * pr;
      if (lr == 0.0 && li == 0.0) {
        continue;
      }
      for (int j = k + 1; j < n; ++j) {
        ar[i][j] -= lr * ar[k][j] - li * ai[k][j];
        ai[i][j] -= lr * ai[k][j] + li * ar[k][j];
      }
      br[i] -= lr * br[k] - li * bi[k];
      bi[i] -= lr * bi[k] + li * br[k];
    }
  }
  for (int k = n - 1; k >= 0; --k) {
    double sr = br[k], si = bi[k];
    for (int j = k + 1; j < n; ++j) {
      sr -= ar[k][j] * br[j] - ai[k][j] * bi[j];
      si -= ar[k][j] * bi[j] + ai[k][j] * br[j];
    }
    const double mag = ar[k][k] * ar[k][k] + ai[k][k] * ai[k][k];
    br[k] = (sr * ar[k][k] + si * ai[k][k]) / mag;
    bi[k] = (si * ar[k][k] - sr * ai[k][k]) / mag;
  }
}

// Weight of the new state for a relaxation of x = rate dt in a step.
GKYL_CU_DH static inline double
fluid_em_coupling_coll_theta(double x)
{
  return x > 1.0 ? 1.0 - 0.5 / x : 0.5;
}

// Solve (diag_s + sum_r off_sr) x_s - sum_r off_sr x_r = rhs_s, in place, for off symmetric and
// not negative, diag > 0 and rhs > 0: an elimination that adds and multiplies positive numbers
// only, so x > 0 to round-off for any stiffness.
GKYL_CU_DH static inline void
fluid_em_coupling_coll_relax_solve(int n, double *diag, double off[][GKYL_MAX_SPECIES], double *rhs)
{
  double piv[GKYL_MAX_SPECIES];
  for (int k = 0; k < n; ++k) {
    piv[k] = diag[k];
    for (int j = k + 1; j < n; ++j) {
      piv[k] += off[k][j];
    }
    for (int i = k + 1; i < n; ++i) {
      const double l = off[k][i] / piv[k];
      diag[i] += l * diag[k];
      rhs[i] += l * rhs[k];
      for (int j = k + 1; j < n; ++j) {
        off[i][j] += i == j ? 0.0 : l * off[k][j];
      }
    }
  }
  for (int k = n - 1; k >= 0; --k) {
    double sum = rhs[k];
    for (int j = k + 1; j < n; ++j) {
      sum += off[k][j] * rhs[j];
    }
    rhs[k] = sum / piv[k];
  }
}

// The eigenvalues lam and eigenvectors (the columns of v) of the symmetric matrix a of size n by
// the cyclic Jacobi method (a is overwritten). The rotations keep the eigenvectors orthonormal to
// round-off, and the eigenvalues accurate to round-off of the largest; those within round-off of 0
// are 0 (that of the centre of mass of the friction among the species, which then conserves the
// momentum exactly).
GKYL_CU_DH static inline void
fluid_em_coupling_coll_eigen(
  int n, double a[][GKYL_MAX_SPECIES], double *lam, double v[][GKYL_MAX_SPECIES]
)
{
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      v[i][j] = i == j ? 1.0 : 0.0;
    }
  }
  double norm = 0.0;
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      norm += a[i][j] * a[i][j];
    }
  }
  for (int sweep = 0; sweep < 50; ++sweep) {
    double off = 0.0;
    for (int i = 0; i < n; ++i) {
      for (int j = i + 1; j < n; ++j) {
        off += a[i][j] * a[i][j];
      }
    }
    if (!(off > 1.0e-32 * norm)) {
      break;
    }
    for (int p = 0; p < n; ++p) {
      for (int q = p + 1; q < n; ++q) {
        if (a[p][q] == 0.0) {
          continue;
        }
        // the rotation that zeroes a[p][q]: t = tan of its angle, the root of t^2 + 2 z t = 1 of
        // the smaller magnitude
        const double z = 0.5 * (a[q][q] - a[p][p]) / a[p][q];
        const double t = (z >= 0.0 ? 1.0 : -1.0) / (fabs(z) + sqrt(1.0 + z * z));
        const double c = 1.0 / sqrt(1.0 + t * t), sn = t * c;
        for (int k = 0; k < n; ++k) {
          const double akp = a[k][p], akq = a[k][q];
          a[k][p] = c * akp - sn * akq;
          a[k][q] = sn * akp + c * akq;
        }
        for (int k = 0; k < n; ++k) {
          const double apk = a[p][k], aqk = a[q][k];
          a[p][k] = c * apk - sn * aqk;
          a[q][k] = sn * apk + c * aqk;
        }
        for (int k = 0; k < n; ++k) {
          const double vkp = v[k][p], vkq = v[k][q];
          v[k][p] = c * vkp - sn * vkq;
          v[k][q] = sn * vkp + c * vkq;
        }
      }
    }
  }
  const double tiny = 16.0 * n * DBL_EPSILON * sqrt(norm);
  for (int i = 0; i < n; ++i) {
    lam[i] = fabs(a[i][i]) > tiny ? a[i][i] : 0.0;
  }
}

// The motions of the species that the friction relaxes independently. Motion k moves species s at
// dir[k][s] times its velocity: rho_s dir[k][s] is its momentum, mu[k] = sum_s rho_s dir[k][s]^2 its
// mass, and
//   v_k = sum_s rho_s dir[k][s] u_s/mu[k]
// its velocity in the flows u_s; the motions are orthogonal in the kinetic energy,
// sum_s rho_s dir[k][s] dir[l][s] = mu[k] delta_kl, and complete. A motion of rate 0 has no friction.
struct fluid_em_coupling_coll_motions {
  int num; // number of motions
  double rate[GKYL_MAX_SPECIES]; // relaxation rate of each
  double mu[GKYL_MAX_SPECIES]; // mass density of each
  double dir[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES];
};

// The motions of the friction among the species (K, symmetric) and with the static ones (fric[s][0]
// = nu_s; fric[s] NULL: none) of species of densities rho: the eigenvectors e_k of
// rho^{-1/2} (L + N) rho^{-1/2} (see above), dir[k][s] = e_ks/rho_s^{1/2}, mu[k] = 1, at the rates of
// its eigenvalues.
GKYL_CU_DH static inline void
fluid_em_coupling_coll_motions_new(
  int num_species, const double *rho, const double *const *fric, const double K[][GKYL_MAX_SPECIES],
  struct fluid_em_coupling_coll_motions *mot
)
{
  double a[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES], v[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES];
  double lam[GKYL_MAX_SPECIES], rs[GKYL_MAX_SPECIES];
  for (int s = 0; s < num_species; ++s) {
    rs[s] = 1.0 / sqrt(rho[s]);
  }
  for (int s = 0; s < num_species; ++s) {
    double diag = fric[s] ? rho[s] * fric[s][0] : 0.0;
    for (int r = 0; r < num_species; ++r) {
      diag += r == s ? 0.0 : K[s][r];
      a[s][r] = r == s ? 0.0 : -K[s][r] * rs[s] * rs[r];
    }
    a[s][s] = diag * rs[s] * rs[s];
  }
  fluid_em_coupling_coll_eigen(num_species, a, lam, v);
  mot->num = num_species;
  for (int k = 0; k < num_species; ++k) {
    mot->rate[k] = fmax(0.0, lam[k]);
    mot->mu[k] = 1.0;
    for (int s = 0; s < num_species; ++s) {
      mot->dir[k][s] = v[s][k] * rs[s];
    }
  }
}

// The projector of the share (fluid_em_coupling_coll_share): proj[s][r] the weight of the force of
// species r in the share of species s, rho_s sum_k min(1, dt_share rate_k)^2 dir_ks dir_kr/mu_k.
// The share of a pair of colliding species sums to zero over them (the motions of the friction
// among the species are orthogonal to the common motion in the inertias rho).
GKYL_CU_DH static inline void
fluid_em_coupling_coll_proj(
  int num_species, double dt_share, const double *rho,
  const struct fluid_em_coupling_coll_motions *mot, double proj[][GKYL_MAX_SPECIES]
)
{
  for (int s = 0; s < num_species; ++s) {
    for (int r = 0; r < num_species; ++r) {
      proj[s][r] = 0.0;
    }
  }
  for (int k = 0; k < mot->num; ++k) {
    const double x = fmin(1.0, dt_share * mot->rate[k]);
    const double w = x * x / mot->mu[k];
    for (int s = 0; s < num_species; ++s) {
      for (int r = 0; r < num_species; ++r) {
        proj[s][r] += w * rho[s] * mot->dir[k][s] * mot->dir[k][r];
      }
    }
  }
}

// The share of the forces of the transport step that enters the solve (per unit volume).
GKYL_CU_DH static inline void
fluid_em_coupling_coll_share(
  int num_species, double dt_share, const double *rho,
  const struct fluid_em_coupling_coll_motions *mot, const double *force, double *shared
)
{
  for (int m = 0; m < 3 * num_species; ++m) {
    shared[m] = 0.0;
  }
  for (int k = 0; k < mot->num; ++k) {
    const double x = fmin(1.0, dt_share * mot->rate[k]);
    for (int c = 0; c < 3; ++c) {
      double acc = 0.0;
      for (int s = 0; s < num_species; ++s) {
        acc += mot->dir[k][s] * force[3 * s + c];
      }
      acc *= x * x / mot->mu[k];
      for (int s = 0; s < num_species; ++s) {
        shared[3 * s + c] += rho[s] * mot->dir[k][s] * acc;
      }
    }
  }
}

// The solve at one node. In the unknowns y_s = u_th of the species and Ebar it is
//   sum_r H_sr (y_r - u_r^n) = dt [q_s n_s (Ebar + E_ext + y_s x B) - sum_r K_sr (y_s - y_r)
//                                  - rho_s nu_s y_s + V_s + rho_s a_s + P_s],
//   H_sr = 2 rho_s delta_sr - sum_k (2 - 1/theta_k) rho_s dir_ks rho_r dir_kr/mu_k,
//   epsilon0 Ebar/phi2 + dt sum_s q_s n_s y_s = epsilon0 (phi/phi2) E^n - dt J_app,
// P_s the shared force, a positive definite matrix (the inertia and the friction) plus a skew one
// (the gyration and the coupling to E): the component along B is a real system, the two across B
// a complex one for u_1 + i u_2. Then rho u^{n+1} = rho u^n + H (y - u^n),
// E^{n+1} = (phi/phi2) Ebar - (phi^2/phi2 - g2) E^n, and the internal energies take the heat and the
// equilibration at the rates 3 K_sr/(m_s + m_r) (the static species: lam_s, C_s) with the
// temperatures T_th, which keeps them positive. The temperature of a species is that of its
// equation of state, e = c n T with its heat capacity per particle c (1/(gamma - 1) for an ideal
// gas), so that equal temperatures are an equilibrium for any heat capacities.
//   dt_share:       step of the weights of the share the solve takes itself (0: none; the source
//                   step of the staggered split passes the longer of the transport step after and
//                   the solve, fluid_em_coupling_coll_node_split_step).
//   mass, qbym:     mass and charge/mass ratio of each species.
//   cv:             heat capacity per particle c of each species (NULL: 3/2).
//   rho, accel, M:  density, applied acceleration and momentum at the node, species after species
//                   (rho[s], accel[3 s + c], M[3 s + c]).
//   eint:           internal energy c n T of each species (> 0).
//   fric:           collisions of each species with static ones (NULL: none).
//   K:              exchange coefficient of each pair of species (0: no collisions), symmetric.
//   mot:            the motions of the friction of rho, fric and K
//                   (fluid_em_coupling_coll_motions_new).
//   force:          force of the transport step on each species per unit volume (force[3 s + c]).
//   ext_E, B:       external electric field and total magnetic field at the node.
//   g2, phi, phi2:  coefficients of the resistive layer at the node (1, 1, 1/2 without one).
//   M, eint, E:     old time in, new time out.
//   avg:            output, [u_th (3), var, e_th] of each species (e_th = (3/2) n T_th for any c).
//   share:          output, the shared force on each species and its work per unit time at u_th.
GKYL_CU_DH static inline void
fluid_em_coupling_coll_node_solve_motions(
  int num_species, const double *mass, const double *cv, const double *qbym, double epsilon0,
  bool is_field_static, double dt, double dt_share, double g2, double phi, double phi2,
  const double *rho, const double *accel, const double *const *fric,
  const double K[][GKYL_MAX_SPECIES], const struct fluid_em_coupling_coll_motions *mot,
  const double *force, const double *ext_E, const double *B, const double *app_current, double *M,
  double *eint, double *E, double avg[][FLUID_EM_COUPLING_COLL_NUM_AVG],
  double share[][FLUID_EM_COUPLING_COLL_NUM_SHARE]
)
{
  double shared[3 * GKYL_MAX_SPECIES];
  fluid_em_coupling_coll_share(num_species, dt_share, rho, mot, force, shared);

  // the inertia of the flows at u_th
  double theta[GKYL_MAX_SPECIES], H[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES];
  for (int s = 0; s < num_species; ++s) {
    for (int r = 0; r < num_species; ++r) {
      H[s][r] = s == r ? 2.0 * rho[s] : 0.0;
    }
  }
  for (int k = 0; k < mot->num; ++k) {
    theta[k] = fluid_em_coupling_coll_theta(dt * mot->rate[k]);
    if (theta[k] > 0.5) {
      const double fac = (2.0 - 1.0 / theta[k]) / mot->mu[k];
      for (int s = 0; s < num_species; ++s) {
        for (int r = 0; r < num_species; ++r) {
          H[s][r] -= fac * rho[s] * mot->dir[k][s] * rho[r] * mot->dir[k][r];
        }
      }
    }
  }

  // unit vectors along B (z without B) and across it
  const double Bmag = sqrt(B[0] * B[0] + B[1] * B[1] + B[2] * B[2]);
  double e[3][3] = {{0.0}};
  for (int c = 0; c < 3; ++c) {
    e[2][c] = Bmag > 0.0 ? B[c] / Bmag : (c == 2 ? 1.0 : 0.0);
  }
  int c0 = 0; // the axis with the smallest component along B
  for (int c = 1; c < 3; ++c) {
    c0 = fabs(e[2][c]) < fabs(e[2][c0]) ? c : c0;
  }
  const int c1 = (c0 + 1) % 3, c2 = (c0 + 2) % 3;
  const double enorm = 1.0 / sqrt(e[2][c1] * e[2][c1] + e[2][c2] * e[2][c2]);
  // e_0 = axis x b / |axis x b|, e_1 = b x e_0
  e[0][c1] = -e[2][c2] * enorm;
  e[0][c2] = e[2][c1] * enorm;
  for (int c = 0; c < 3; ++c) {
    const int d = (c + 1) % 3, f = (c + 2) % 3;
    e[1][c] = e[2][d] * e[0][f] - e[2][f] * e[0][d];
  }

  // known terms of the equations, along the three unit vectors
  const int nv = num_species + 1;
  const double kap = dt * phi2;
  double rhs[FLUID_EM_COUPLING_COLL_MAX_VAR][3], uold[GKYL_MAX_SPECIES][3];
  double diag[FLUID_EM_COUPLING_COLL_MAX_VAR], scale[FLUID_EM_COUPLING_COLL_MAX_VAR];
  double Ebar[3]; // of a static field
  for (int d = 0; d < 3; ++d) {
    rhs[num_species][d] = 0.0;
    Ebar[d] = 0.0;
    for (int c = 0; c < 3; ++c) {
      rhs[num_species][d] += e[d][c] * (epsilon0 * phi / phi2 * E[c] - dt * app_current[c]);
      Ebar[d] += e[d][c] * (phi * E[c] - kap * app_current[c] / epsilon0);
    }
  }
  diag[num_species] = epsilon0 / phi2;
  for (int s = 0; s < num_species; ++s) {
    diag[s] = H[s][s] + (fric[s] ? dt * rho[s] * fric[s][0] : 0.0);
    for (int r = 0; r < num_species; ++r) {
      diag[s] += dt * K[s][r];
    }
    for (int d = 0; d < 3; ++d) {
      uold[s][d] = 0.0;
      rhs[s][d] = 0.0;
      for (int c = 0; c < 3; ++c) {
        uold[s][d] += e[d][c] * M[3 * s + c] / rho[s];
        rhs[s][d] += e[d][c] * dt *
                     (rho[s] * (accel[3 * s + c] + qbym[s] * ext_E[c]) + shared[3 * s + c] +
                      (fric[s] ? fric[s][1 + c] : 0.0));
      }
      rhs[s][d] += is_field_static ? dt * qbym[s] * rho[s] * Ebar[d] : 0.0;
    }
  }
  for (int s = 0; s < num_species; ++s) {
    for (int r = 0; r < num_species; ++r) {
      for (int d = 0; d < 3; ++d) {
        rhs[s][d] += H[s][r] * uold[r][d];
      }
    }
  }
  for (int v = 0; v < nv; ++v) {
    scale[v] = 1.0 / sqrt(diag[v]);
  }

  // part 0: across B, part 1: along B
  double y[FLUID_EM_COUPLING_COLL_MAX_VAR][3];
  for (int part = 0; part < 2; ++part) {
    double ar[FLUID_EM_COUPLING_COLL_MAX_VAR][FLUID_EM_COUPLING_COLL_MAX_VAR];
    double ai[FLUID_EM_COUPLING_COLL_MAX_VAR][FLUID_EM_COUPLING_COLL_MAX_VAR];
    double br[FLUID_EM_COUPLING_COLL_MAX_VAR], bi[FLUID_EM_COUPLING_COLL_MAX_VAR];
    const int num = is_field_static ? num_species : nv;
    for (int v = 0; v < num; ++v) {
      for (int k = 0; k < num; ++k) {
        ar[v][k] = v == k ? 1.0 : 0.0;
        ai[v][k] = 0.0;
        if (v < num_species && k < num_species && v != k) {
          ar[v][k] = (H[v][k] - dt * K[v][k]) * scale[v] * scale[k];
        }
      }
      br[v] = scale[v] * (part == 0 ? rhs[v][0] : rhs[v][2]);
      bi[v] = part == 0 ? scale[v] * rhs[v][1] : 0.0;
    }
    for (int s = 0; s < num_species; ++s) {
      const double qn = dt * qbym[s] * rho[s];
      // u x B = -i |B| (u_1 + i u_2)
      ai[s][s] = part == 0 ? qn * Bmag * scale[s] * scale[s] : 0.0;
      if (!is_field_static) {
        ar[s][num_species] = -qn * scale[s] * scale[num_species];
        ar[num_species][s] = qn * scale[s] * scale[num_species];
      }
    }
    fluid_em_coupling_coll_linsolve(num, ar, ai, br, bi);
    for (int v = 0; v < num; ++v) {
      if (part == 0) {
        y[v][0] = scale[v] * br[v];
        y[v][1] = scale[v] * bi[v];
      } else {
        y[v][2] = scale[v] * br[v];
      }
    }
  }

  const double cEbar = phi / phi2, cE = phi * phi / phi2 - g2;
  for (int c = 0; c < 3; ++c) {
    const double *Eb = is_field_static ? Ebar : y[num_species];
    E[c] = cEbar * (e[0][c] * Eb[0] + e[1][c] * Eb[1] + e[2][c] * Eb[2]) - cE * E[c];
  }

  // new momenta: twice the change to u_th without friction, less in the motions with theta > 1/2;
  // hv = F^{1/2} dw of the heat of theta
  double du[GKYL_MAX_SPECIES][3], heat[GKYL_MAX_SPECIES], hv[GKYL_MAX_SPECIES][3];
  for (int s = 0; s < num_species; ++s) {
    heat[s] = 0.0;
    for (int c = 0; c < 3; ++c) {
      hv[s][c] = 0.0;
      double half = 0.0, uth = 0.0;
      for (int d = 0; d < 3; ++d) {
        half += e[d][c] * (y[s][d] - uold[s][d]);
        uth += e[d][c] * y[s][d];
      }
      du[s][c] = 2.0 * half;
      avg[s][c] = uth;
    }
  }
  for (int k = 0; k < mot->num; ++k) {
    if (theta[k] > 0.5) {
      const double sq = sqrt(theta[k] - 0.5);
      for (int c = 0; c < 3; ++c) {
        // du still has twice the change to u_th in this motion, as the motions are orthogonal
        double dv = 0.0;
        for (int s = 0; s < num_species; ++s) {
          dv += rho[s] * mot->dir[k][s] * du[s][c];
        }
        dv *= 0.5 / (mot->mu[k] * theta[k]);
        for (int s = 0; s < num_species; ++s) {
          du[s][c] -= (2.0 * theta[k] - 1.0) * mot->dir[k][s] * dv;
          hv[s][c] += sq * sqrt(rho[s]) * mot->dir[k][s] * dv;
        }
      }
    }
  }
  for (int s = 0; s < num_species; ++s) {
    heat[s] = hv[s][0] * hv[s][0] + hv[s][1] * hv[s][1] + hv[s][2] * hv[s][2];
  }

  // the heat of the step
  double ediag[GKYL_MAX_SPECIES], eoff[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES], temp[GKYL_MAX_SPECIES];
  double var[GKYL_MAX_SPECIES]; // dt times the variance of the heat of theta
  for (int s = 0; s < num_species; ++s) {
    double work = 0.0;
    for (int c = 0; c < 3; ++c) {
      M[3 * s + c] += rho[s] * du[s][c];
      share[s][c] = shared[3 * s + c];
      work += share[s][c] * avg[s][c];
    }
    share[s][3] = work;
    double rate_tot = fric[s] ? rho[s] * fric[s][0] : 0.0;
    for (int r = 0; r < num_species; ++r) {
      rate_tot += K[s][r];
    }
    var[s] = heat[s] > 0.0 ? heat[s] / rate_tot : 0.0;
    avg[s][3] = var[s] / dt;
    temp[s] = 0.0;
    ediag[s] = 0.0;
    if (fric[s]) {
      const double *fr = fric[s];
      double rel2 = 0.0;
      for (int c = 0; c < 3; ++c) {
        rel2 += (avg[s][c] - fr[7 + c]) * (avg[s][c] - fr[7 + c]);
      }
      temp[s] += dt * (fr[5] + fr[6] * rel2 + fr[10]) + fr[6] * var[s];
      ediag[s] = 1.5 * rho[s] / mass[s] * dt * fr[4];
    }
  }
  for (int s = 0; s < num_species; ++s) {
    eoff[s][s] = 0.0;
    for (int r = 0; r < s; ++r) {
      const double rate = dt * K[s][r] / (mass[s] + mass[r]);
      double du2 = (var[s] + var[r]) / dt;
      for (int c = 0; c < 3; ++c) {
        du2 += (avg[s][c] - avg[r][c]) * (avg[s][c] - avg[r][c]);
      }
      temp[s] += rate * mass[r] * du2;
      temp[r] += rate * mass[s] * du2;
      eoff[s][r] = 3.0 * rate;
      eoff[r][s] = 3.0 * rate;
    }
  }
  double theta_T[GKYL_MAX_SPECIES];
  for (int s = 0; s < num_species; ++s) {
    const double cap = (cv ? cv[s] : 1.5) * rho[s] / mass[s];
    double rate = ediag[s];
    for (int r = 0; r < num_species; ++r) {
      rate += eoff[s][r];
    }
    theta_T[s] = fluid_em_coupling_coll_theta(rate / cap);
    ediag[s] += cap / theta_T[s];
    temp[s] += eint[s] / theta_T[s];
  }
  fluid_em_coupling_coll_relax_solve(num_species, ediag, eoff, temp);
  for (int s = 0; s < num_species; ++s) {
    const double cap = (cv ? cv[s] : 1.5) * rho[s] / mass[s];
    eint[s] += (cap * temp[s] - eint[s]) / theta_T[s];
    avg[s][4] = 1.5 * rho[s] / mass[s] * temp[s];
  }
}

// The solve at one node (fluid_em_coupling_coll_node_solve_motions) with the motions of its friction
// computed here.
GKYL_CU_DH static inline void
fluid_em_coupling_coll_node_solve(
  int num_species, const double *mass, const double *cv, const double *qbym, double epsilon0,
  bool is_field_static, double dt, double dt_share, double g2, double phi, double phi2,
  const double *rho, const double *accel, const double *const *fric,
  const double K[][GKYL_MAX_SPECIES], const double *force, const double *ext_E, const double *B,
  const double *app_current, double *M, double *eint, double *E,
  double avg[][FLUID_EM_COUPLING_COLL_NUM_AVG], double share[][FLUID_EM_COUPLING_COLL_NUM_SHARE]
)
{
  struct fluid_em_coupling_coll_motions mot;
  fluid_em_coupling_coll_motions_new(num_species, rho, fric, K, &mot);
  fluid_em_coupling_coll_node_solve_motions(
    num_species, mass, cv, qbym, epsilon0, is_field_static, dt, dt_share, g2, phi, phi2, rho, accel,
    fric, K, &mot, force, ext_E, B, app_current, M, eint, E, avg, share
  );
}

// Kick of the momenta of the step of the staggered split (fluid_em_coupling_coll_node_split_step): M_s
// gains -dt (F_s - P_s), P NULL for none; the internal energies are unchanged. Returns the change of
// the kinetic energy, |M|^2/(2 rho) summed over the species.
GKYL_CU_DH static inline double
fluid_em_coupling_coll_node_kick(
  int num_species, double dt, const double *rho, const double *force, const double *shared,
  double *M, double *kick
)
{
  double dke = 0.0;
  for (int s = 0; s < num_species; ++s) {
    for (int c = 0; c < 3; ++c) {
      const int m = 3 * s + c;
      kick[m] = -dt * (force[m] - (shared ? shared[m] : 0.0));
      dke += (M[m] + 0.5 * kick[m]) * kick[m] / rho[s];
      M[m] += kick[m];
    }
  }
  return dke;
}

// Source step of the staggered split (vlasov_update_op_split.c) at a node: the step from the
// midpoint of the transport step before it, of length dt_old (0 at the start of a run), to the
// midpoint of the one after it, dt_new, over dt = (dt_old + dt_new)/2. The transport step of length
// h adds h (F - P) to the momenta, F its force and P the share of F the solve takes (P = 0 for a
// motion without friction), so between the steps the momenta are offset by (h/2)(F - P) from those
// of the time-centred state (exactly so in an equilibrium of the solve and the transport step).
// The step
//  - takes the offset of the transport step before back, M -= (dt_old/2)(F - P_old), P_old the
//    share that step took back;
//  - solves over dt with all of F in it (fluid_em_coupling_coll_node_solve with collisions among
//    the species, fluid_em_coupling_fric_node_step with static partners only,
//    fluid_em_coupling_node_solve otherwise), so that an equilibrium of the solve with all of F
//    (the friction, E and the pressure gradient in balance) stays one for any theta, and the solve
//    leaves no heat of theta in it. The shared part of F is moved to the middle of the solve: the
//    solve adds Delta = D (dt_old + dt_new)/(4 dt_old), D = P_2 - P_1 the change of the share over
//    the stages of the transport step before (h dP/dt from the middle of that step, where F and
//    P_old are, to the middle of the solve, (dt_old + dt_new)/4 later). The friction then balances
//    the force of the transport step at the time of E, of the applied current and of the work of
//    the solve (a force that changes as A t gives a drift off by A dt_old/2 without it, which E and
//    a stiff friction turn into a relative current of the wrong sign where the forces nearly
//    cancel). Delta is a linear extrapolation, which amplifies a share that oscillates on the scale
//    of the step (the grid-scale relative modes at the CFL step of the transport, where they are
//    near the stability bound of SSP-RK3, grow with it for nu dt of 0.5 to 0.6); the transport step
//    scales D down by 1/(1 + theta^2) for a phase theta of the share per step, measured from its
//    stages, which keeps the share at the middle of the solve second order in dt and the modes
//    stable;
//  - gives the offset of the transport step after, M -= (dt_new/2)(F - P), P = Pi F the share of F
//    with the projector Pi of the weights of dt_share = max(dt_new, dt)
//    (fluid_em_coupling_coll_proj; with static partners only, each species with an energy against
//    them, Pi_ss = min(1, nu_s dt_share)^2, so that stiff static friction balances F with no
//    offset). That step takes the share of its own force back stage by stage with Pi (proj;
//    gkyl_dg_calc_fluid_em_coupling_stage_share), and what it took is P_old of the next step. The
//    weights are those of the longer of the step after and the solve, so that a motion the solve
//    takes with theta > 1/2 (rate dt > 1) has all of its force in the share for any sequence of
//    steps: the kicks are zero for it, as the solve damps what they would take back. With the
//    weights of dt_new, a step after shorter than the solve (dt_new < dt_old) left a part of F out
//    of the share of such a motion, offset by kicks around a solve that does not take it time
//    centred: an error of order one in the drift of a stiff motion at every shorter step (19% of
//    a drift balancing a ramped force after a step of a tenth of the one before at rate dt_old = 5,
//    not decreasing with the step while rate dt_new > 1), which these weights remove (the error
//    left at a change of the step is the second order one of a motion that is not stiff);
// The solve adds the impulse dt F + dt Delta - (dt_old/2)(F - P_old) - (dt_new/2)(F - P) =
// (dt_old/2) P_old + dt Delta + (dt_new/2) P of the share, dt times the share at the middle of its
// interval, as the transport steps take h times the share at the middle of theirs: the sums over
// the steps of the two are the midpoint rule of the integral of the share on the two staggered sets
// of intervals, which differ by the impulse of the offsets (bounded, not growing with the number of
// steps). An equilibrium stays one for any sequence of steps (D = 0), whose heat is the work of the
// forces at the flows of the equilibrium. The start of a run, dt_old = 0, is the solve over
// dt_new/2 from the initial state with all of F (no Delta), after which the momenta give back
// (dt_new/2)(F - P); for dt_old = dt_new and the same share, for a motion that the solve takes time
// centred, the step is the solve of the share alone (the kicks then are the change of variables of
// the time-centred solve); and for any steps, for a motion with theta > 1/2 the share is all of F
// and the kicks are zero. Without a field, collisions or a force (no frictionless motion that the
// force drives) the step is the solve over dt.
// The output (is_sync): the step with dt_old = dt_new and P = P_old, whose states before and after
// have the time-centred state as their mean.
// The kicks keep the internal energies; their work (the change of the kinetic energy less the work
// of the offsets at the time-centred flows, sum_s (a_s + b_s) . u_th_s), which changes the energy of
// the staggered state by the change of the energy of its offsets, is returned in rep. The solve does
// the work of the impulse of the share at its flows u_th (as that of E, of the friction and of the
// rest of F), returned in wshare; the transport steps take back the work of their shares at the
// flows of their stages (W), which differs from it by the change of the flows over a step: the
// energy of the staggered state changes by the difference, of second order in the step (the books
// of vlasov_update_op_split.c). The work is not reconciled into the internal energies: the heat of
// a balance of large forces (an applied force against E) is their small difference at one set of
// flows, which the work at the flows of the stages would spoil.
//   mass:           mass of each species (NULL: no collisions among the species).
//   cv:             heat capacity per particle c of each species, e = c n T (NULL: 3/2); the
//                   relaxation rates lam of the static partners are those of c = 3/2.
//   dt_old, dt_new: the steps of the transport before and after.
//   is_sync:        the step of the output (dt_old = dt_new, P = P_old).
//   sigma_dt:       sigma dt of the resistive layer at the node, dt = (dt_old + dt_new)/2 (0: none).
//   has_energy:     whether the state of each species carries an energy (NULL: all). With static
//                   partners only, a species without one (isothermal Euler, ten-moment) takes no
//                   share: the transport step could not take back its work.
//   force:          force F of the transport step on each species per unit volume (force[3 s + c]).
//   fric:           collisions of each species with static species (NULL, or NULL for a species:
//                   none).
//   K:              exchange coefficient of each pair (0: no collisions); not read without masses.
//   share_old:      the share the transport step before took back, [P_old (3), W, D (3)]
//                   (FLUID_EM_COUPLING_COLL_NUM_SPLIT; NULL: none).
//   M, eint, E:     old time in, new time out (eint: internal energy c n T of each species; not
//                   read without collisions).
//   avg:            output with collisions (among the species or with static ones), the averages
//                   of the solve (fluid_em_coupling_coll_node_solve, fluid_em_coupling_fric_node_step;
//                   e_th = (3/2) n T_th for any c).
//   proj:           output, the projector of the share of the transport step after: proj[s][r] the
//                   weight of the force of species r in the share of species s (the weights of
//                   max(dt_new, dt); zeros without collisions; not written for the output). That step
//                   takes the
//                   share of its force back stage by stage (gkyl_dg_calc_fluid_em_coupling_stage_share),
//                   and its share_old of the next step is what it took.
//   rep:            output, the work of the kicks (see above).
//   wshare:         output, the work of the impulse of the share in the solve at its flows u_th,
//                   ((dt_old/2) P_old + dt Delta + (dt_new/2) P) . u_th summed over the species.
// The other arguments are those of fluid_em_coupling_coll_node_solve.
GKYL_CU_DH static inline void
fluid_em_coupling_coll_node_split_step(
  int num_species, const double *mass, const double *cv, const double *qbym, double epsilon0,
  bool is_field_static, double dt_old, double dt_new, bool is_sync, double sigma_dt,
  const bool *has_energy, const double *rho, const double *accel, const double *const *fric,
  const double K[][GKYL_MAX_SPECIES], const double *force,
  const double share_old[][FLUID_EM_COUPLING_COLL_NUM_SPLIT], const double *ext_E, const double *B,
  const double *app_current, double *M, double *eint, double *E,
  double avg[][FLUID_EM_COUPLING_COLL_NUM_AVG], double proj[][GKYL_MAX_SPECIES], double *rep,
  double *wshare
)
{
  const double dt = 0.5 * (dt_old + dt_new);
  // the step of the weights of the share of the transport step after (see above)
  const double dt_share = fmax(dt_new, dt);
  double g2, phi, phi2;
  fluid_em_coupling_layer_coeffs(sigma_dt, &g2, &phi, &phi2);
  bool has_fric = false;
  for (int s = 0; s < num_species; ++s) {
    has_fric = has_fric || fric[s];
  }
  // the share of the transport step before, and the one of the step after: that of the solve of
  // the collisions among the species (with the weights of dt_share), which the solve adds itself, or,
  // with static partners only, each species against them at its rate nu
  double shared_old[3 * GKYL_MAX_SPECIES], shared[3 * GKYL_MAX_SPECIES];
  double shared_solve[3 * GKYL_MAX_SPECIES];
  // the change of the share of the step before from its middle to the middle of the solve
  double delta[3 * GKYL_MAX_SPECIES];
  const double dfac = dt_old > 0.0 ? (dt_old + dt_new) / (4.0 * dt_old) : 0.0;
  for (int s = 0; s < num_species; ++s) {
    for (int c = 0; c < 3; ++c) {
      const int m = 3 * s + c;
      shared_old[m] = share_old ? share_old[s][c] : 0.0;
      delta[m] = share_old ? dfac * share_old[s][4 + c] : 0.0;
      shared_solve[m] = 0.0;
      shared[m] = 0.0;
    }
  }
  double proj_new[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES];
  for (int s = 0; s < num_species; ++s) {
    for (int r = 0; r < num_species; ++r) {
      proj_new[s][r] = 0.0;
    }
  }
  // the motions of the friction among the species, of the projector and of the solve
  struct fluid_em_coupling_coll_motions mot;
  if (mass) {
    fluid_em_coupling_coll_motions_new(num_species, rho, fric, K, &mot);
    fluid_em_coupling_coll_proj(num_species, dt_share, rho, &mot, proj_new);
  } else if (has_fric) {
    for (int s = 0; s < num_species; ++s) {
      const bool can_share = fric[s] && (!has_energy || has_energy[s]);
      const double x = can_share ? fmin(1.0, fric[s][0] * dt_share) : 0.0;
      proj_new[s][s] = x * x;
    }
  }
  for (int s = 0; s < num_species; ++s) {
    for (int c = 0; c < 3; ++c) {
      double acc = 0.0;
      for (int r = 0; r < num_species; ++r) {
        acc += proj_new[s][r] * force[3 * r + c];
      }
      shared[3 * s + c] = acc;
      shared_solve[3 * s + c] = mass ? acc : 0.0;
    }
    for (int r = 0; proj && !is_sync && r < num_species; ++r) {
      proj[s][r] = proj_new[s][r];
    }
  }
  for (int m = 0; m < 3 * num_species && is_sync; ++m) {
    shared[m] = shared_old[m];
  }

  // the offset of the transport step before
  double kick_old[3 * GKYL_MAX_SPECIES], kick_new[3 * GKYL_MAX_SPECIES];
  double M_in[3 * GKYL_MAX_SPECIES], uth[3 * GKYL_MAX_SPECIES];
  double work = fluid_em_coupling_coll_node_kick(
    num_species, 0.5 * dt_old, rho, force, shared_old, M, kick_old
  );
  for (int m = 0; m < 3 * num_species; ++m) {
    M_in[m] = M[m];
  }

  // the solve with all of the force: the part of it besides the share of the solve of the
  // collisions among the species, and the change of the share to the middle of the solve, as an
  // applied acceleration
  double acc[3 * GKYL_MAX_SPECIES];
  for (int s = 0; s < num_species; ++s) {
    for (int c = 0; c < 3; ++c) {
      const int m = 3 * s + c;
      acc[m] = accel[m] + (force[m] - shared_solve[m] + delta[m]) / rho[s];
    }
  }
  if (mass) {
    double share_solve[GKYL_MAX_SPECIES][FLUID_EM_COUPLING_COLL_NUM_SHARE];
    fluid_em_coupling_coll_node_solve_motions(
      num_species, mass, cv, qbym, epsilon0, is_field_static, dt, dt_share, g2, phi, phi2, rho, acc,
      fric, K, &mot, force, ext_E, B, app_current, M, eint, E, avg, share_solve
    );
    for (int s = 0; s < num_species; ++s) {
      for (int c = 0; c < 3; ++c) {
        uth[3 * s + c] = avg[s][c];
      }
    }
  } else if (has_fric) {
    // the relaxation of the internal energy at the rate of the heat capacity c, lam (3/2)/c, and
    // the average e_th = (3/2) n T_th of the averaged energy c n T_th
    double fric_c[GKYL_MAX_SPECIES][FLUID_EM_COUPLING_COLL_NUM_STATIC], deint[GKYL_MAX_SPECIES];
    const double *fric_s[GKYL_MAX_SPECIES];
    for (int s = 0; s < num_species; ++s) {
      fric_s[s] = fric[s];
      if (fric[s] && cv) {
        for (int c = 0; c < FLUID_EM_COUPLING_COLL_NUM_STATIC; ++c) {
          fric_c[s][c] = fric[s][c];
        }
        fric_c[s][4] *= 1.5 / cv[s];
        fric_s[s] = fric_c[s];
      }
    }
    fluid_em_coupling_fric_node_step(
      num_species, qbym, epsilon0, is_field_static, dt, g2, phi, phi2, rho, acc, fric_s, ext_E, B,
      app_current, M, E, eint, deint, avg
    );
    for (int s = 0; s < num_species; ++s) {
      avg[s][4] *= cv && fric[s] ? 1.5 / cv[s] : 1.0;
      eint[s] += deint[s];
      for (int c = 0; c < 3; ++c) {
        uth[3 * s + c] = avg[s][c];
      }
    }
  } else {
    fluid_em_coupling_node_solve(
      num_species, qbym, epsilon0, is_field_static, dt, g2, phi, phi2, rho, acc, ext_E, B,
      app_current, M, E
    );
    for (int s = 0; s < num_species; ++s) {
      for (int c = 0; c < 3; ++c) {
        uth[3 * s + c] = 0.5 * (M_in[3 * s + c] + M[3 * s + c]) / rho[s];
      }
    }
  }

  // the offset of the transport step after
  work +=
    fluid_em_coupling_coll_node_kick(num_species, 0.5 * dt_new, rho, force, shared, M, kick_new);
  double wsh = 0.0;
  for (int m = 0; m < 3 * num_species; ++m) {
    work -= (kick_old[m] + kick_new[m]) * uth[m];
    wsh += (0.5 * dt_old * shared_old[m] + dt * delta[m] + 0.5 * dt_new * shared[m]) * uth[m];
  }
  *rep = work;
  *wshare = wsh;
}
