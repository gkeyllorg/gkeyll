#pragma once

// Locally implicit source solve at one point with collisions among Newtonian species. The solve
// couples friction, frictional heating and temperature equilibration with the Lorentz force and
// Ampere's law (gkyl_fluid_em_coupling_node.h has the solve without collisions).
//
// The friction balances two forces that act in different steps of the split. The electric field
// (Ohm's law) is part of this solve. The pressure gradient (diffusion) is part of the transport
// step. A friction that acts in one of the two steps balances the force of the other step only if
// it is time centered, and a time-centered friction reflects the relative flow for nu dt > 2.
//
// The solve works in the motions of the species that the friction relaxes independently. The
// motions are the eigenvectors of the friction operator rho^{-1/2} (L + N) rho^{-1/2}, which acts
// on the flows weighted by the square roots of the densities. L_sr = delta_sr sum_q K_sq - K_sr
// is the exchange among the species and N_ss = rho_s nu_s the friction with static species. Each
// motion relaxes at the rate x/dt of its eigenvalue, and the motions are orthogonal in the
// kinetic energy. A pair of species relaxes at K_ab (1/rho_a + 1/rho_b). The solve, its heat and
// its share are functions of the operator, so they do not depend on the order of the species.
//
// The friction, the electric field, the gyration, Ampere's law and the work take the flows at
//   u_th = u^n + theta (u^{n+1} - u^n),   theta = max(1/2, 1 - 1/(2 x))
// for each motion. The step is time centered where it resolves the friction (x <= 1) and tends to
// backward Euler for x -> infinity. No motion changes its sign by friction, because
// x (1 - theta) <= 1/2. A theta fitted to the exact relaxation, 1/(1 - exp(-x)) - 1/x, exceeds 1/2
// for every x. It would damp the electrons that the electric field holds against their pressure
// and add to the ambipolar diffusion. The temperatures relax to each other by the same rule at
// their own rates.
//
// A share w = min(1, x)^2 of the force of the transport step on each motion belongs to the solve,
// and the transport step gives it up. Without friction there is no share. A stiff friction takes
// all of the force, and the solve balances it against the electric field and the pressure
// gradient. The part of the forces that accelerates the colliding species together stays in the
// transport step, because no friction among them balances it. A motion is therefore time centered
// (x <= 1) or has all of its force in the solve (x >= 1). With the solve in the middle of the
// transport, the balance of the friction with the forces of both steps is exact for any number of
// species and any rates. A theta and a share per species put the drift of two species off by up to
// 20% where the friction is stiff for the light species only.
//
// The solve conserves the total energy of the fluids and the field, with the work of the shared
// force and of the external field. The heat it leaves in each species is not negative. The heat is
// the frictional heating at u_th plus the kinetic energy that theta > 1/2 damps,
// (theta - 1/2) mu |v^{n+1} - v^n|^2 for a motion of velocity v and mass density mu. Species s
// receives |(F^{1/2} dw)_s|^2 of the damped energy, with F = sum_k (theta_k - 1/2) e_k e_k^T, the
// unit eigenvectors e_k and the weighted changes dw_s = rho_s^{1/2} (u_s^{n+1} - u_s^n). A pair
// gives the fraction rho_b/(rho_a + rho_b) of it to species a.

#include <float.h>
#include <math.h>
#include <stdbool.h>

#include <gkyl_fluid_em_coupling_node.h>
#include <gkyl_util.h>

// Largest number of unknowns of a vector component, which are the species and the field.
#define FLUID_EM_COUPLING_COLL_MAX_VAR (GKYL_MAX_SPECIES + 1)

// Number of coefficients of the collisions of a species with static species,
// [nu, V (3), lam, C, W_0, u_c (3), W_var]. nu is the friction rate and V the momentum source
// per unit volume. The temperature T of the species gains C + W_0 |u_th - u_c|^2 + W_var and
// loses (3/2) n lam T per unit time.
#define FLUID_EM_COUPLING_COLL_NUM_STATIC 11
// Number of averages of a species that the solve returns, [u_th (3), var, e_th]. var is the
// variance of the flow from the heat of theta and e_th = (3/2) n T_th.
#define FLUID_EM_COUPLING_COLL_NUM_AVG 5
// Number of values of the shared force on a species, [force (3), work per unit time].
#define FLUID_EM_COUPLING_COLL_NUM_SHARE 4

/**
 * Solve a complex linear system in place by Gaussian elimination with partial pivoting. The
 * matrix of the collision solve, scaled to a unit diagonal, is positive definite plus the skew
 * part of the gyration and of the coupling to the electric field. The skew part is large for
 * omega_p dt >> 1. Pivoting keeps the accuracy there, and elimination in the order of the unknowns
 * loses it.
 *
 * @param n Number of unknowns.
 * @param ar Real part of the matrix, by rows. The solve overwrites it.
 * @param ai Imaginary part of the matrix, by rows. The solve overwrites it.
 * @param br Real part of the right-hand side on input and of the solution on output.
 * @param bi Imaginary part of the right-hand side on input and of the solution on output.
 */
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

/**
 * Compute the weight theta of the new state in a relaxation step.
 *
 * @param x Relaxation rate times the time step.
 * @return Weight, 1/2 for x <= 1 and 1 - 1/(2 x) above.
 */
GKYL_CU_DH static inline double
fluid_em_coupling_coll_theta(double x)
{
  return x > 1.0 ? 1.0 - 0.5 / x : 0.5;
}

/**
 * Solve (diag_s + sum_r off_sr) x_s - sum_r off_sr x_r = rhs_s in place, for a symmetric off with
 * no negative entries, diag > 0 and rhs > 0. The elimination adds and multiplies positive numbers,
 * so the solution stays positive to round-off for any stiffness.
 *
 * @param n Number of unknowns.
 * @param diag Diagonal coefficients. The solve overwrites them.
 * @param off Exchange coefficients. The solve overwrites them.
 * @param rhs Right-hand side on input, solution on output.
 */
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

/**
 * Compute the eigenvalues and eigenvectors of a symmetric matrix by the cyclic Jacobi method. The
 * rotations keep the eigenvectors orthonormal to round-off and the eigenvalues accurate to
 * round-off of the largest one. We set eigenvalues within round-off of 0 to 0. The center of mass
 * of the friction among the species has that eigenvalue, and the friction then conserves the
 * momentum.
 *
 * @param n Size of the matrix.
 * @param a Symmetric matrix. The method overwrites it.
 * @param lam On output, the eigenvalues.
 * @param v On output, the eigenvectors as columns.
 */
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
        // The rotation zeroes a[p][q]. The tangent t of its angle is the root of
        // t^2 + 2 z t = 1 with the smaller magnitude.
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

// Motions of the species that the friction relaxes independently. Motion k moves species s at
// dir[k][s] times the velocity of the motion, so its momentum density in species s is
// rho_s dir[k][s] and its mass density is mu[k] = sum_s rho_s dir[k][s]^2. The velocity of the
// motion in the flows u_s is
//   v_k = sum_s rho_s dir[k][s] u_s/mu[k].
// The motions are complete and orthogonal in the kinetic energy,
// sum_s rho_s dir[k][s] dir[l][s] = mu[k] delta_kl. A motion of rate 0 has no friction.
struct fluid_em_coupling_coll_motions {
  int num; // Number of motions.
  double rate[GKYL_MAX_SPECIES]; // Relaxation rate of each motion.
  double mu[GKYL_MAX_SPECIES]; // Mass density of each motion.
  double dir[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES]; // Velocity of each species in each motion.
};

/**
 * Compute the motions of the friction among the species and with static species. The motions are
 * the eigenvectors e_k of rho^{-1/2} (L + N) rho^{-1/2}, with dir[k][s] = e_ks/rho_s^{1/2} and
 * mu[k] = 1. Their rates are the eigenvalues.
 *
 * @param num_species Number of species.
 * @param rho Mass density of each species.
 * @param fric Coefficients of the collisions of each species with static species, of which
 *   fric[s][0] is the friction rate. An entry is NULL for a species without them.
 * @param K Symmetric exchange coefficient of each pair of species.
 * @param mot On output, the motions.
 */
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

/**
 * Compute the share of the forces of the transport step that belongs to the solve. Each motion
 * takes the fraction min(1, x)^2 of the force on it, with x = dt_share times its rate.
 *
 * @param num_species Number of species.
 * @param dt_share Time step of the weights of the share.
 * @param rho Mass density of each species.
 * @param mot Motions of the friction.
 * @param force Force of the transport step on each species per unit volume, force[3 s + c].
 * @param shared On output, the shared force on each species per unit volume.
 */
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

/**
 * Solve the fluids with the field and the collisions at one point, given the motions of the
 * friction. In the unknowns y_s = u_th of the species and Ebar the system is
 *   sum_r H_sr (y_r - u_r^n) = dt [q_s n_s (Ebar + E_ext + y_s x B) - sum_r K_sr (y_s - y_r)
 *                                  - rho_s nu_s y_s + V_s + rho_s a_s + P_s],
 *   H_sr = 2 rho_s delta_sr - sum_k (2 - 1/theta_k) rho_s dir_ks rho_r dir_kr/mu_k,
 *   epsilon0 Ebar/phi2 + dt sum_s q_s n_s y_s = epsilon0 (phi/phi2) E^n - dt J_app,
 * with the shared force P_s. The matrix is positive definite (the inertia and the friction) plus
 * a skew part (the gyration and the coupling to the field). The component along B is a real
 * system. The two components across B form a complex system for u_1 + i u_2. The new values are
 * rho u^{n+1} = rho u^n + H (y - u^n) and E^{n+1} = (phi/phi2) Ebar - (phi^2/phi2 - g2) E^n.
 *
 * The internal energies take the heat and the equilibration at the rates 3 K_sr/(m_s + m_r) with
 * the temperatures T_th, which keeps them positive. The temperature of a species is that of its
 * equation of state, e = c n T, with the heat capacity per particle c (1/(gamma - 1) for an ideal
 * gas). Equal temperatures are then an equilibrium for any heat capacities.
 *
 * @param num_species Number of species.
 * @param mass Particle mass of each species.
 * @param cv Heat capacity per particle of each species (NULL for 3/2).
 * @param qbym Charge-to-mass ratio of each species.
 * @param epsilon0 Permittivity of free space.
 * @param is_field_static True if the currents of the species do not act on the field.
 * @param dt Time step.
 * @param dt_share Time step of the weights of the share of force that the solve takes (0 for no
 *   share).
 * @param g2 Decay factor of the resistive layer (1 without a layer).
 * @param phi Weight of the old field in the layer (1 without a layer).
 * @param phi2 Weight of the current in the layer (1/2 without a layer).
 * @param rho Mass density of each species.
 * @param accel Applied acceleration of each species, accel[3 s + c].
 * @param fric Coefficients of the collisions of each species with static species. An entry is
 *   NULL for a species without them.
 * @param K Symmetric exchange coefficient of each pair of species (0 for no collisions).
 * @param mot Motions of the friction of rho, fric and K (fluid_em_coupling_coll_motions_new).
 * @param force Force of the transport step on each species per unit volume, force[3 s + c].
 * @param ext_E External electric field.
 * @param B Total magnetic field.
 * @param app_current Applied current density.
 * @param M Momentum density of each species, M[3 s + c]. Old time on input, new time on output.
 * @param eint Internal energy density c n T > 0 of each species. Old time on input, new time on
 *   output.
 * @param E Electric field. Old time on input, new time on output.
 * @param avg On output, [u_th (3), var, e_th] of each species, with e_th = (3/2) n T_th for any c.
 * @param share On output, the shared force on each species and its work per unit time at u_th.
 */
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

  // Inertia of the flows at u_th.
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

  // Unit vectors along B and across it. Without B the vector along it is z.
  const double Bmag = sqrt(B[0] * B[0] + B[1] * B[1] + B[2] * B[2]);
  double e[3][3] = {{0.0}};
  for (int c = 0; c < 3; ++c) {
    e[2][c] = Bmag > 0.0 ? B[c] / Bmag : (c == 2 ? 1.0 : 0.0);
  }
  int c0 = 0; // Axis with the smallest component along B.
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

  // Known terms of the equations along the three unit vectors.
  const int nv = num_species + 1;
  const double kap = dt * phi2;
  double rhs[FLUID_EM_COUPLING_COLL_MAX_VAR][3], uold[GKYL_MAX_SPECIES][3];
  double diag[FLUID_EM_COUPLING_COLL_MAX_VAR], scale[FLUID_EM_COUPLING_COLL_MAX_VAR];
  double Ebar[3]; // Time average of a static field.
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

  // Part 0 is the solve across B and part 1 the solve along B.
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

  // New momenta. The change is twice the change to u_th, and less in the motions with
  // theta > 1/2. hv = F^{1/2} dw gives the heat of theta.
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
        // du holds twice the change to u_th in this motion, because the motions are orthogonal.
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

  // Heat of the step.
  double ediag[GKYL_MAX_SPECIES], eoff[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES], temp[GKYL_MAX_SPECIES];
  double var[GKYL_MAX_SPECIES]; // dt times the variance of the flow from the heat of theta.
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

/**
 * Solve the fluids with the field and the collisions at one point. The function computes the
 * motions of the friction and calls fluid_em_coupling_coll_node_solve_motions, which documents
 * the solve.
 *
 * @param num_species Number of species.
 * @param mass Particle mass of each species.
 * @param cv Heat capacity per particle of each species (NULL for 3/2).
 * @param qbym Charge-to-mass ratio of each species.
 * @param epsilon0 Permittivity of free space.
 * @param is_field_static True if the currents of the species do not act on the field.
 * @param dt Time step.
 * @param dt_share Time step of the weights of the share of force that the solve takes (0 for no
 *   share).
 * @param g2 Decay factor of the resistive layer (1 without a layer).
 * @param phi Weight of the old field in the layer (1 without a layer).
 * @param phi2 Weight of the current in the layer (1/2 without a layer).
 * @param rho Mass density of each species.
 * @param accel Applied acceleration of each species, accel[3 s + c].
 * @param fric Coefficients of the collisions of each species with static species. An entry is
 *   NULL for a species without them.
 * @param K Symmetric exchange coefficient of each pair of species (0 for no collisions).
 * @param force Force of the transport step on each species per unit volume, force[3 s + c].
 * @param ext_E External electric field.
 * @param B Total magnetic field.
 * @param app_current Applied current density.
 * @param M Momentum density of each species, M[3 s + c]. Old time on input, new time on output.
 * @param eint Internal energy density c n T > 0 of each species. Old time on input, new time on
 *   output.
 * @param E Electric field. Old time on input, new time on output.
 * @param avg On output, [u_th (3), var, e_th] of each species, with e_th = (3/2) n T_th for any c.
 * @param share On output, the shared force on each species and its work per unit time at u_th.
 */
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
