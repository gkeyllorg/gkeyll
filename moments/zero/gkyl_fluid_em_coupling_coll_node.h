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
//  - the solve is in the relative motions of the species. The two species that relax to each other
//    fastest are taken together first, then the two fastest groups that are left, and so on (static
//    species are one more group, which does not move). Each of these steps is the motion of two
//    groups A and B against each other, that relaxes at the rate
//      x/dt = sum_{s in A, r in B} K_sr (1/rho_A + 1/rho_B),
//    and the motions are orthogonal in the kinetic energy;
//  - the friction, E, the gyration, Ampere's law and the work take the flows at
//      u_th = u^n + theta (u^{n+1} - u^n),   theta = max(1/2, 1 - 1/(2 x))  for each motion:
//    time centred where the step resolves the friction (x <= 1), and backward Euler for
//    x -> infinity; no motion changes its sign by friction, as x (1 - theta) <= 1/2. (A theta fitted
//    to the exact relaxation, 1/(1 - exp(-x)) - 1/x, is above 1/2 for every x: it damps the
//    electrons that E holds against their pressure, which adds to the ambipolar diffusion where the
//    friction does not.) The temperatures relax to each other by the same rule at their own rates;
//  - a share w = min(1, x)^2 of the force of the transport step on each motion enters this solve, and
//    the transport step takes it back (the force and its work are returned in share: the transport
//    step takes back the force over its own time, which may differ from that of the solve, and all
//    of the work). There is no share without friction, and all of the force is in the solve for a
//    stiff one, which balances the friction with E and with the pressure gradient. The part of the
//    forces that accelerates the colliding species together, which no friction among them balances,
//    stays in the transport step.
// A motion is thus either time centred (x <= 1) or has all of its force in the solve (x >= 1): with
// the solve in the middle of the transport the balance of the friction with the forces of both steps
// is exact for any number of species and any rates. With a theta and a share by species instead, the
// drift of two species is up to 20% off where the friction is stiff for the light one only.
// The half step that brings the staggered state to one time for output is half of the solve it
// stands for, so it takes the weights w of the full step (dt_share), not those of its own dt: the
// transport step before it left the rest of the force in the momenta, and the half step has to meet
// that.
// The solve keeps the total energy exactly (that of the fluids and the field, and the work of the
// shared force and of the external field), and the heat it leaves in the species is not negative:
// the frictional heating at u_th, and (theta - 1/2) mu |v^{n+1} - v^n|^2 for each motion v (mu: its
// reduced mass density) of what theta damps, which the partners share as the frictional heating.

#include <math.h>
#include <stdbool.h>

#include <gkyl_fluid_em_coupling_node.h>
#include <gkyl_util.h>

// Largest number of unknowns of a component: the species and the field.
#define FLUID_EM_COUPLING_COLL_MAX_VAR (GKYL_MAX_SPECIES + 1)

// Number of values per node of the collisions of a species with static species
// [nu, V (3), lam, C, W_0, u_c (3), sum_n W_n |u_n - u_c|^2] (see gkyl_fluid_coll_static.h), of
// the averages the solve returns, [u_th (3), var, e_th] (the input of the gains from the static
// species: var |u - u_th|^2 of the heat of theta, e_th = (3/2) n T_th), and of the shared force, [force (3), its work over the step].
#define FLUID_EM_COUPLING_COLL_NUM_STATIC 11
#define FLUID_EM_COUPLING_COLL_NUM_AVG 5
#define FLUID_EM_COUPLING_COLL_NUM_SHARE 4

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

// The relative motions of the colliding species. Motion k moves species s at dir[k][s] times its
// velocity: rho_s dir[k][s] is its momentum, mu[k] = sum_s rho_s dir[k][s]^2 its mass, and
//   v_k = sum_s rho_s dir[k][s] u_s/mu[k]
// its velocity in the flows u_s. What is left are the motions without friction.
struct fluid_em_coupling_coll_motions {
  int num; // number of motions
  double rate[GKYL_MAX_SPECIES]; // relaxation rate of each
  double mu[GKYL_MAX_SPECIES]; // mass density of each
  double dir[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES];
  double heat[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES]; // fraction of its heat each species gets
};

GKYL_CU_DH static inline void
fluid_em_coupling_coll_motions_new(
  int num_species, const double *rho, const double *const *fric, const double K[][GKYL_MAX_SPECIES],
  struct fluid_em_coupling_coll_motions *mot
)
{
  // A group has the index of one of its species; stat: exchange with the static species and with
  // the groups that have been taken together with them.
  int group[GKYL_MAX_SPECIES];
  bool is_static[GKYL_MAX_SPECIES], is_open[GKYL_MAX_SPECIES];
  double rho_g[GKYL_MAX_SPECIES], stat[GKYL_MAX_SPECIES], K_g[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES];
  for (int s = 0; s < num_species; ++s) {
    group[s] = s;
    is_static[s] = false;
    is_open[s] = true;
    rho_g[s] = rho[s];
    stat[s] = fric[s] ? rho[s] * fric[s][0] : 0.0;
    for (int r = 0; r < num_species; ++r) {
      K_g[s][r] = K[s][r];
    }
  }
  mot->num = 0;
  for (int k = 0; k < num_species; ++k) {
    // the fastest motion of two groups (b = -1: against the static species)
    int a = -1, b = -1;
    double rate = 0.0;
    for (int g = 0; g < num_species; ++g) {
      if (!is_open[g]) {
        continue;
      }
      if (stat[g] > rate * rho_g[g]) {
        rate = stat[g] / rho_g[g];
        a = g;
        b = -1;
      }
      for (int h = 0; h < g; ++h) {
        const double rate_gh = is_open[h] ? K_g[g][h] * (1.0 / rho_g[g] + 1.0 / rho_g[h]) : 0.0;
        if (rate_gh > rate) {
          rate = rate_gh;
          a = g;
          b = h;
        }
      }
    }
    if (a < 0) {
      break;
    }
    const double mu = b < 0 ? rho_g[a] : rho_g[a] * rho_g[b] / (rho_g[a] + rho_g[b]);
    const double K_ab = b < 0 ? stat[a] : K_g[a][b];
    mot->rate[k] = rate;
    mot->mu[k] = mu;
    for (int s = 0; s < num_species; ++s) {
      // The heat goes to the groups as the kinetic energy they lose, and to the species of a group
      // as they collide with the other one.
      const bool is_a = !is_static[s] && group[s] == a;
      const bool is_b = b >= 0 && !is_static[s] && group[s] == b;
      double K_s = b < 0 && is_a && fric[s] ? rho[s] * fric[s][0] : 0.0;
      for (int r = 0; r < num_species; ++r) {
        const bool is_other = b < 0 ? is_static[r] : !is_static[r] && group[r] == (is_a ? b : a);
        K_s += (is_a || is_b) && is_other ? K[s][r] : 0.0;
      }
      mot->dir[k][s] = is_a ? mu / rho_g[a] : (is_b ? -mu / rho_g[b] : 0.0);
      mot->heat[k][s] = fabs(mot->dir[k][s]) * K_s / K_ab;
    }
    mot->num += 1;
    // b takes a
    is_open[a] = false;
    for (int s = 0; s < num_species; ++s) {
      if (!is_static[s] && group[s] == a) {
        is_static[s] = b < 0;
        group[s] = b;
      }
    }
    for (int g = 0; g < num_species; ++g) {
      if (b < 0) {
        stat[g] += K_g[g][a];
      } else if (g != b) {
        K_g[b][g] += K_g[a][g];
        K_g[g][b] += K_g[g][a];
      }
    }
    if (b >= 0) {
      rho_g[b] += rho_g[a];
      stat[b] += stat[a];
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

// Start of a run of the staggered split (vlasov_update_op_split.c): the state X^- whose solve over
// dt has the given state X as its time-centred one, (X^- + S(X^-))/2 = X, in the time-centred part
// of the solve: X^- = X - (dt/2) f(X), with f the forces of the solve at X (the Lorentz force, the
// applied accelerations, the friction with each other and with static species, and the shared
// force with the weights of dt_share) and Ampere's law (fluid_em_coupling_start_field). The
// motions with theta > 1/2 (fluid_em_coupling_coll_motions_new) keep their velocities: they relax
// within a step from any start, and X - (dt/2) f would overshoot their relaxation by dt times its
// rate. A static field does not change.
// The change of the momenta by the collisions, the start's change less -(dt/2) times the other
// forces, is -(dt/2) times the friction at the flows ubar that solve
//   sum_r K_sr (ubar_s - ubar_r) + rho_s nu_s ubar_s = that of u less (I - P) f,
// with (I - P) f the part of f along the motions that keep their velocities (ubar = u where there
// is none; a group of species without static partners keeps its mean flow): the friction of each
// pair and with each static partner at ubar is what the start takes from it, which the gains of the
// collisions record (avg, as from a solve over -dt/2). With the masses, the internal energies take
// the start e^- = e - (dt/2) de/dt, with the rate of the solve at ubar and the temperatures Tbar
// (the heat of the friction and the equilibration with the other species and with the static ones,
// fluid_em_coupling_coll_node_solve): without it the friction of the first steps would turn the
// kinetic energy X^- gains in a motion into heat that X does not have. A motion that keeps its
// velocity has the friction at ubar of the forces it balances, and its heat. The species whose
// equilibration is stiff (theta > 1/2) move with their stiff partners: a group of them takes the
// start of its rate of heating and of equilibration with the rest at its temperature in X, or keeps
// its internal energies at temperatures Tbar that balance their rates if that equilibration is
// stiff too, which their partners see (the temperatures Tbar are those of X otherwise); so the
// equilibration and the heat at ubar and Tbar are what the start takes from each partner, but for
// a species whose start would leave less than half its internal energy, which keeps half.
// Without the masses (and pairs) the internal energies stand for the temperatures: the static
// partners need no other. A species without a positive internal energy keeps it. The caller changes
// the energy by the change of |M|^2/(2 rho) and of the internal energy.
//   mass:           mass of each species (NULL: none of the species collide with each other).
//   rho, accel, M:  as in fluid_em_coupling_coll_node_solve; M: X in, X^- out.
//   fric, K, force: as there (fric NULL for a species without static partners, K 0 for a pair that
//                   does not collide, force not read without pairs or static partners).
//   sigma_dt:       sigma dt of the resistive layer at the node (0: none).
//   eint:           internal energy (3/2) n T of each species: X in, X^- out (0 for a species
//                   without an energy).
//   E:              X in, X^- out.
//   avg:            output (NULL: not written), [ubar (3), 0, (3/2) n Tbar] of each species: the
//                   averages of fluid_em_coupling_coll_node_solve whose gains over -dt/2 are those
//                   of the start.
GKYL_CU_DH static inline void
fluid_em_coupling_coll_node_start(
  int num_species, const double *mass, const double *qbym, double epsilon0, bool is_field_static,
  double dt, double dt_share, double sigma_dt, const double *rho, const double *accel,
  const double *const *fric, const double K[][GKYL_MAX_SPECIES], const double *force,
  const double *ext_E, const double *B, const double *app_current, double *M, double *eint,
  double *E, double avg[][FLUID_EM_COUPLING_COLL_NUM_AVG]
)
{
  struct fluid_em_coupling_coll_motions mot;
  double shared[3 * GKYL_MAX_SPECIES];
  fluid_em_coupling_coll_motions_new(num_species, rho, fric, K, &mot);
  fluid_em_coupling_coll_share(num_species, dt_share, rho, &mot, force, shared);

  double u[GKYL_MAX_SPECIES][3], dM[3 * GKYL_MAX_SPECIES], dM_free[3 * GKYL_MAX_SPECIES], J[3];
  for (int c = 0; c < 3; ++c) {
    J[c] = app_current[c];
  }
  for (int s = 0; s < num_species; ++s) {
    for (int c = 0; c < 3; ++c) {
      u[s][c] = M[3 * s + c] / rho[s];
      J[c] += qbym[s] * rho[s] * u[s][c];
    }
  }
  for (int s = 0; s < num_species; ++s) {
    for (int c = 0; c < 3; ++c) {
      const int d = (c + 1) % 3, f = (c + 2) % 3;
      double force_c = qbym[s] * rho[s] * (E[c] + ext_E[c] + u[s][d] * B[f] - u[s][f] * B[d]) +
                       rho[s] * accel[3 * s + c] + shared[3 * s + c];
      if (fric[s]) {
        force_c += fric[s][1 + c] - rho[s] * fric[s][0] * u[s][c];
      }
      for (int r = 0; r < num_species; ++r) {
        force_c -= K[s][r] * (u[s][c] - u[r][c]);
      }
      dM[3 * s + c] = -0.5 * dt * force_c;
      dM_free[3 * s + c] = dM[3 * s + c];
    }
  }
  // the motions with theta > 1/2 (dt rate > 1) keep their velocities
  bool is_projected = false;
  for (int k = 0; k < mot.num; ++k) {
    if (dt * mot.rate[k] > 1.0) {
      is_projected = true;
      for (int c = 0; c < 3; ++c) {
        double v = 0.0;
        for (int s = 0; s < num_species; ++s) {
          v += mot.dir[k][s] * dM[3 * s + c];
        }
        v /= mot.mu[k];
        for (int s = 0; s < num_species; ++s) {
          dM[3 * s + c] -= rho[s] * mot.dir[k][s] * v;
        }
      }
    }
  }

  {
    // ubar = u + delta: L delta = (I - P) f = -(2/dt) (dM_free - dM), with L the matrix of the
    // friction, and in a group of colliding species without static partners (whose rows of L add
    // up to zero, as do those of (I - P) f) the row of its first species replaced by its mean flow
    double ubar[GKYL_MAX_SPECIES][3];
    for (int s = 0; s < num_species; ++s) {
      for (int c = 0; c < 3; ++c) {
        ubar[s][c] = u[s][c];
      }
    }
    if (is_projected) {
      int comp[GKYL_MAX_SPECIES];
      bool is_anchored[GKYL_MAX_SPECIES];
      for (int s = 0; s < num_species; ++s) {
        comp[s] = s;
      }
      // the groups of colliding species (the smallest index of each)
      for (int pass = 0; pass < num_species; ++pass) {
        for (int s = 0; s < num_species; ++s) {
          for (int r = 0; r < num_species; ++r) {
            if (K[s][r] > 0.0 && comp[r] < comp[s]) {
              comp[s] = comp[r];
            }
          }
        }
      }
      for (int s = 0; s < num_species; ++s) {
        is_anchored[s] = false;
      }
      for (int s = 0; s < num_species; ++s) {
        is_anchored[comp[s]] = is_anchored[comp[s]] || (fric[s] && fric[s][0] > 0.0);
      }
      for (int c = 0; c < 3; ++c) {
        double ar[FLUID_EM_COUPLING_COLL_MAX_VAR][FLUID_EM_COUPLING_COLL_MAX_VAR];
        double ai[FLUID_EM_COUPLING_COLL_MAX_VAR][FLUID_EM_COUPLING_COLL_MAX_VAR];
        double br[FLUID_EM_COUPLING_COLL_MAX_VAR], bi[FLUID_EM_COUPLING_COLL_MAX_VAR];
        for (int s = 0; s < num_species; ++s) {
          double diag = fric[s] ? rho[s] * fric[s][0] : 0.0;
          for (int r = 0; r < num_species; ++r) {
            ar[s][r] = r == s ? 0.0 : -K[s][r];
            ai[s][r] = 0.0;
            diag += r == s ? 0.0 : K[s][r];
          }
          ar[s][s] = diag;
          br[s] = -2.0 / dt * (dM_free[3 * s + c] - dM[3 * s + c]);
          bi[s] = 0.0;
        }
        for (int s = 0; s < num_species; ++s) {
          if (comp[s] == s && !is_anchored[s]) {
            for (int r = 0; r < num_species; ++r) {
              ar[s][r] = comp[r] == s ? rho[r] : 0.0;
            }
            br[s] = 0.0;
          }
        }
        fluid_em_coupling_coll_linsolve(num_species, ar, ai, br, bi);
        for (int s = 0; s < num_species; ++s) {
          ubar[s][c] += br[s];
        }
      }
    }
    // de/dt of the time-centred solve at ubar and the temperatures Tbar, linear in Tbar:
    //   rate_s = a_s + sum_r b_sr Tbar_r - c_s Tbar_s,
    // from the static partners (fric[4] the relaxation rate of e, fric[5] and fric[10] the heat,
    // fric[6] the coefficient of the friction heat at the flow fric[7..9]) and the pairs
    // (equilibration b_sr = 3 K/(m_s + m_r), friction heat K m_r/(m_s + m_r) |ubar_s - ubar_r|^2).
    // A species whose equilibration is time centred (theta = 1/2) has Tbar the temperature of X
    // and takes e - (dt/2) rate. The others (stiff) form groups through their pairs, whose
    // temperatures move together: rate_s = cap_s lambda with cap_s = (3/2) n_s and a rate lambda
    // of the group, that of its heat and of its equilibration with the rest. A group whose
    // equilibration with the rest is stiff too keeps its internal energies (lambda = 0) and its
    // Tbar are the temperatures at which they balance, which its partners see (quasi steady); the
    // others take e - (dt/2) cap lambda, with Tbar in the group at the temperature of X,
    // sum cap Tbar = sum cap T.
    double cap[GKYL_MAX_SPECIES], temp[GKYL_MAX_SPECIES], a[GKYL_MAX_SPECIES];
    double c_s[GKYL_MAX_SPECIES], b[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES], tbar[GKYL_MAX_SPECIES];
    bool is_stiff[GKYL_MAX_SPECIES];
    int group[GKYL_MAX_SPECIES];
    for (int s = 0; s < num_species; ++s) {
      cap[s] = mass ? 1.5 * rho[s] / mass[s] : 1.0;
      temp[s] = eint[s] / cap[s];
      tbar[s] = temp[s];
      a[s] = 0.0;
      c_s[s] = 0.0;
      double x_eq = 0.0;
      if (fric[s]) {
        const double *fr = fric[s];
        double rel2 = 0.0;
        for (int c = 0; c < 3; ++c) {
          rel2 += (ubar[s][c] - fr[7 + c]) * (ubar[s][c] - fr[7 + c]);
        }
        a[s] += fr[5] + fr[10] + fr[6] * rel2;
        c_s[s] += fr[4] * cap[s];
        x_eq += dt * fr[4];
      }
      for (int r = 0; r < num_species; ++r) {
        b[s][r] = 0.0;
        if (r == s || !(K[s][r] > 0.0)) {
          continue;
        }
        double du2 = 0.0;
        for (int c = 0; c < 3; ++c) {
          du2 += (ubar[s][c] - ubar[r][c]) * (ubar[s][c] - ubar[r][c]);
        }
        const double rate = K[s][r] / (mass[s] + mass[r]);
        a[s] += rate * mass[r] * du2;
        b[s][r] = 3.0 * rate;
        c_s[s] += 3.0 * rate;
        x_eq += 3.0 * dt * rate / cap[s];
      }
      is_stiff[s] = fluid_em_coupling_coll_theta(x_eq) > 0.5;
      group[s] = s;
    }
    for (int s = 0; s < num_species; ++s) {
      for (int r = 0; r < s; ++r) {
        if (is_stiff[s] && is_stiff[r] && b[s][r] > 0.0 && group[s] != group[r]) {
          const int from = group[s] > group[r] ? group[s] : group[r];
          const int to = group[s] > group[r] ? group[r] : group[s];
          for (int q = 0; q < num_species; ++q) {
            group[q] = group[q] == from ? to : group[q];
          }
        }
      }
    }
    double lambda[GKYL_MAX_SPECIES] = {0.0};
    for (int g = 0; g < num_species; ++g) {
      if (!is_stiff[g] || group[g] != g) {
        continue;
      }
      int idx[GKYL_MAX_SPECIES], num = 0;
      double cap_g = 0.0, ext = 0.0, level = 0.0;
      for (int s = 0; s < num_species; ++s) {
        if (group[s] == g) {
          idx[num++] = s;
          cap_g += cap[s];
          level += cap[s] * temp[s];
          ext += c_s[s];
          for (int r = 0; r < num_species; ++r) {
            ext -= group[r] == g ? b[s][r] : 0.0;
          }
        }
      }
      const bool is_moving = !(fluid_em_coupling_coll_theta(dt * ext / cap_g) > 0.5);
      const int n = num + (is_moving ? 1 : 0);
      double ar[FLUID_EM_COUPLING_COLL_MAX_VAR][FLUID_EM_COUPLING_COLL_MAX_VAR];
      double ai[FLUID_EM_COUPLING_COLL_MAX_VAR][FLUID_EM_COUPLING_COLL_MAX_VAR];
      double br[FLUID_EM_COUPLING_COLL_MAX_VAR], bi[FLUID_EM_COUPLING_COLL_MAX_VAR];
      for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
          ar[i][j] = ai[i][j] = 0.0;
        }
        bi[i] = 0.0;
      }
      for (int i = 0; i < num; ++i) {
        const int s = idx[i];
        br[i] = a[s];
        for (int r = 0; r < num_species; ++r) {
          br[i] += group[r] == g ? 0.0 : b[s][r] * temp[r];
        }
        for (int j = 0; j < num; ++j) {
          ar[i][j] = (j == i ? c_s[s] : 0.0) - b[s][idx[j]];
        }
        if (is_moving) {
          ar[i][num] = cap[s];
          ar[num][i] = cap[s];
        }
      }
      if (is_moving) {
        br[num] = level;
      }
      fluid_em_coupling_coll_linsolve(n, ar, ai, br, bi);
      for (int i = 0; i < num; ++i) {
        tbar[idx[i]] = br[i];
        lambda[idx[i]] = is_moving ? br[num] : 0.0;
      }
    }
    // e^- keeps at least half of e
    double eint_new[GKYL_MAX_SPECIES];
    for (int s = 0; s < num_species; ++s) {
      double rate = cap[s] * lambda[s];
      if (!is_stiff[s]) {
        rate = a[s] - c_s[s] * tbar[s];
        for (int r = 0; r < num_species; ++r) {
          rate += b[s][r] * tbar[r];
        }
      }
      eint_new[s] = eint[s] > 0.0 ? fmax(eint[s] - 0.5 * dt * rate, 0.5 * eint[s]) : eint[s];
      if (avg) {
        for (int c = 0; c < 3; ++c) {
          avg[s][c] = ubar[s][c];
        }
        avg[s][3] = 0.0;
        avg[s][4] = cap[s] * tbar[s];
      }
    }
    for (int s = 0; s < num_species; ++s) {
      eint[s] = eint_new[s];
    }
  }
  for (int m = 0; m < 3 * num_species; ++m) {
    M[m] += dM[m];
  }
  if (!is_field_static) {
    fluid_em_coupling_start_field(epsilon0, dt, sigma_dt, J, E);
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
// temperatures T_th, which keeps them positive.
//   dt_share:       step of the weights of the shared force (dt, but for the half step of the output).
//   mass, qbym:     mass and charge/mass ratio of each species.
//   rho, accel, M:  density, applied acceleration and momentum at the node, species after species
//                   (rho[s], accel[3 s + c], M[3 s + c]).
//   eint:           internal energy (3/2) n T of each species (> 0).
//   fric:           collisions of each species with static ones (NULL: none).
//   K:              exchange coefficient of each pair of species (0: no collisions), symmetric.
//   force:          force of the transport step on each species per unit volume (force[3 s + c]).
//   ext_E, B:       external electric field and total magnetic field at the node.
//   g2, phi, phi2:  coefficients of the resistive layer at the node (1, 1, 1/2 without one).
//   M, eint, E:     old time in, new time out.
//   avg:            output, [u_th (3), var, e_th] of each species.
//   share:          output, the shared force on each species and its work over the step.
GKYL_CU_DH static inline void
fluid_em_coupling_coll_node_solve(
  int num_species, const double *mass, const double *qbym, double epsilon0, bool is_field_static,
  double dt, double dt_share, double g2, double phi, double phi2, const double *rho,
  const double *accel, const double *const *fric, const double K[][GKYL_MAX_SPECIES],
  const double *force, const double *ext_E, const double *B, const double *app_current, double *M,
  double *eint, double *E, double avg[][FLUID_EM_COUPLING_COLL_NUM_AVG],
  double share[][FLUID_EM_COUPLING_COLL_NUM_SHARE]
)
{
  struct fluid_em_coupling_coll_motions mot;
  double shared[3 * GKYL_MAX_SPECIES];
  fluid_em_coupling_coll_motions_new(num_species, rho, fric, K, &mot);
  fluid_em_coupling_coll_share(num_species, dt_share, rho, &mot, force, shared);

  // the inertia of the flows at u_th
  double theta[GKYL_MAX_SPECIES], H[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES];
  for (int s = 0; s < num_species; ++s) {
    for (int r = 0; r < num_species; ++r) {
      H[s][r] = s == r ? 2.0 * rho[s] : 0.0;
    }
  }
  for (int k = 0; k < mot.num; ++k) {
    theta[k] = fluid_em_coupling_coll_theta(dt * mot.rate[k]);
    if (theta[k] > 0.5) {
      const double fac = (2.0 - 1.0 / theta[k]) / mot.mu[k];
      for (int s = 0; s < num_species; ++s) {
        for (int r = 0; r < num_species; ++r) {
          H[s][r] -= fac * rho[s] * mot.dir[k][s] * rho[r] * mot.dir[k][r];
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

  // new momenta: twice the change to u_th without friction, less in the motions with theta > 1/2
  double du[GKYL_MAX_SPECIES][3], heat[GKYL_MAX_SPECIES];
  for (int s = 0; s < num_species; ++s) {
    heat[s] = 0.0;
    for (int c = 0; c < 3; ++c) {
      double half = 0.0, uth = 0.0;
      for (int d = 0; d < 3; ++d) {
        half += e[d][c] * (y[s][d] - uold[s][d]);
        uth += e[d][c] * y[s][d];
      }
      du[s][c] = 2.0 * half;
      avg[s][c] = uth;
    }
  }
  for (int k = 0; k < mot.num; ++k) {
    if (theta[k] > 0.5) {
      double dv2 = 0.0;
      for (int c = 0; c < 3; ++c) {
        // du still has twice the change to u_th in this motion, as the motions are orthogonal
        double dv = 0.0;
        for (int s = 0; s < num_species; ++s) {
          dv += rho[s] * mot.dir[k][s] * du[s][c];
        }
        dv *= 0.5 / (mot.mu[k] * theta[k]);
        dv2 += dv * dv;
        for (int s = 0; s < num_species; ++s) {
          du[s][c] -= (2.0 * theta[k] - 1.0) * mot.dir[k][s] * dv;
        }
      }
      for (int s = 0; s < num_species; ++s) {
        heat[s] += (theta[k] - 0.5) * mot.mu[k] * dv2 * mot.heat[k][s];
      }
    }
  }

  // the heat of the step
  double ediag[GKYL_MAX_SPECIES], eoff[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES], temp[GKYL_MAX_SPECIES];
  double var[GKYL_MAX_SPECIES]; // dt times the variance of the heat of theta
  for (int s = 0; s < num_species; ++s) {
    double work = 0.0;
    for (int c = 0; c < 3; ++c) {
      M[3 * s + c] += rho[s] * du[s][c];
      share[s][c] = shared[3 * s + c];
      work += dt * share[s][c] * avg[s][c];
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
    const double cap = 1.5 * rho[s] / mass[s];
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
    avg[s][4] = 1.5 * rho[s] / mass[s] * temp[s];
    eint[s] += (avg[s][4] - eint[s]) / theta_T[s];
  }
}
