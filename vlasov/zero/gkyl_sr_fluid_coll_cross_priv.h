// Private header: not for direct use
#pragma once

#include <float.h>
#include <math.h>

#include <gkyl_array.h>
#include <gkyl_dg_conf_nodal_priv.h>
#include <gkyl_range.h>
#include <gkyl_sr_fluid_coll_cross.h>
#include <gkyl_sr_fluid_coll_cross_tables.h>
#include <gkyl_util.h>
#include <gkyl_wv_sr_euler_priv.h>

// Largest number of interior Gauss-Legendre nodes of a cell (3x, p = 1).
#define SR_FLUID_COLL_CROSS_MAX_NODES 8
// Largest number of pairs of species.
#define SR_FLUID_COLL_CROSS_MAX_PAIRS (GKYL_MAX_SPECIES * (GKYL_MAX_SPECIES - 1) / 2)
// Number of unknowns of a species in the node solve, [u (3), ln(Theta)], and of all species.
#define SR_FLUID_COLL_CROSS_NUM_VAR 4
#define SR_FLUID_COLL_CROSS_MAX_VAR (SR_FLUID_COLL_CROSS_NUM_VAR * GKYL_MAX_SPECIES)
// Maximum number of Newton steps of the node solve, and of halvings of a step.
#define SR_FLUID_COLL_CROSS_MAX_ITER 60
#define SR_FLUID_COLL_CROSS_MAX_HALVE 30
// Relative tolerance of the node solve on the thermal energy density.
#define SR_FLUID_COLL_CROSS_TOL 1.0e-11

struct gkyl_sr_fluid_coll_cross {
  int num_nodes; // Number of nodes (and of basis functions) of a cell.
  int num_species; // Number of species.
  double mass[GKYL_MAX_SPECIES]; // Species masses.
  // Equations of state, with their tables where this object lives (host or device).
  struct sr_euler_eos eos[GKYL_MAX_SPECIES];
  int num_pairs; // Number of pairs of species that collide.
  int pair[SR_FLUID_COLL_CROSS_MAX_PAIRS][2]; // The two species of each pair.
  double coef[SR_FLUID_COLL_CROSS_MAX_PAIRS]; // Coefficient kappa of each pair.
  dg_conf_nodal_kern_t conf_to_nodal; // Expansion to node values.
  dg_conf_nodal_kern_t conf_to_modal; // Node values to expansion.
  uint32_t flags;
  struct gkyl_sr_fluid_coll_cross *on_dev; // Pointer to itself or device data.
};

// sinh(x)/x.
GKYL_CU_DH static inline double
sr_fluid_coll_cross_sinhc(double x)
{
  double x2 = x * x;
  return x2 < 1.0e-6 ? 1.0 + x2 / 6.0 : sinh(x) / x;
}

// atanh(x)/x, |x| < 1.
GKYL_CU_DH static inline double
sr_fluid_coll_cross_atanhc(double x)
{
  double x2 = x * x;
  return x2 < 1.0e-6 ? 1.0 + x2 / 3.0 : atanh(x) / x;
}

// expm1(x)/x.
GKYL_CU_DH static inline double
sr_fluid_coll_cross_expm1c(double x)
{
  return fabs(x) < 1.0e-8 ? 1.0 + 0.5 * x : expm1(x) / x;
}

// Weights of the cubic Lagrange interpolation on a uniform grid of num points, spacing 1, at the
// coordinate x (in grid units, held to the grid): the first point of the stencil and the weights.
GKYL_CU_DH static inline int
sr_fluid_coll_cross_stencil(double x, int num, double wgt[4])
{
  double xc = fmin(fmax(x, 0.0), num - 1.0);
  int i0 = (int)floor(xc) - 1;
  i0 = i0 < 0 ? 0 : (i0 > num - 4 ? num - 4 : i0);
  double s = xc - i0; // in [0, 3]
  double s1 = s - 1.0, s2 = s - 2.0, s3 = s - 3.0;
  wgt[0] = -s1 * s2 * s3 / 6.0;
  wgt[1] = 0.5 * s * s2 * s3;
  wgt[2] = -0.5 * s * s1 * s3;
  wgt[3] = s * s1 * s2 / 6.0;
  return i0;
}

/**
 * The four table functions of the pair matrix at (Theta_a, Theta_b, t) by cubic Lagrange
 * interpolation in ln(Theta_a), ln(Theta_b) and t, each held to the range of the table.
 *
 * @param theta_a Theta of the first species.
 * @param theta_b Theta of the second species.
 * @param t Drift coordinate y/(1 + y).
 * @param tab On output, the table functions.
 */
GKYL_CU_DH static inline void
sr_fluid_coll_cross_table(double theta_a, double theta_b, double t, double tab[4])
{
  double wa[4], wb[4], wt[4];
  double rdx = 1.0 / SR_FLUID_COLL_CROSS_DLTH;
  int ia = sr_fluid_coll_cross_stencil(
    (log(theta_a) - SR_FLUID_COLL_CROSS_LTH_MIN) * rdx, SR_FLUID_COLL_CROSS_NTH, wa
  );
  int ib = sr_fluid_coll_cross_stencil(
    (log(theta_b) - SR_FLUID_COLL_CROSS_LTH_MIN) * rdx, SR_FLUID_COLL_CROSS_NTH, wb
  );
  int it = sr_fluid_coll_cross_stencil(t / SR_FLUID_COLL_CROSS_DT, SR_FLUID_COLL_CROSS_NT, wt);
  for (int k = 0; k < 4; ++k) {
    double sum = 0.0;
    for (int a = 0; a < 4; ++a) {
      for (int b = 0; b < 4; ++b) {
        const double *row = sr_fluid_coll_cross_tab[k][ia + a][ib + b];
        double line =
          wt[0] * row[it] + wt[1] * row[it + 1] + wt[2] * row[it + 2] + wt[3] * row[it + 3];
        sum += wa[a] * wb[b] * line;
      }
    }
    tab[k] = sum;
  }
}

/**
 * Pair matrix of the Beliaev-Budker collision operator between two drifting Maxwell-Juttner
 * fluids a and b, per unit kappa n_a n_b (n the rest-frame number densities, c = 1): the
 * four-momentum exchange is
 *
 *   R_a^nu = -kappa n_a n_b l^{nu mu} (U_a/T_a - U_b/T_b)_mu = -R_b^nu,
 *
 * with l symmetric and positive semi-definite. In the frame e0 that diagonalizes its block in the
 * plane of the two four-velocities, at the rapidities phi rho_f from U_a and (1 - phi) rho_f from
 * U_b (rho_f the relative rapidity),
 *
 *   l = l22 (g + e0 e0) + lam0 e0 e0 + (lam1 - l22) e1 e1,
 *
 * e1 the unit vector of the plane normal to e0. lam0, lam1, l22 and phi are closed forms that are
 * exact for cold beams, times factors read from a table in (Theta_a, Theta_b, rho_f)
 * (gkyl_sr_fluid_coll_cross_tables.h). The coefficients are held above the relative rapidity
 * SR_FLUID_COLL_CROSS_RHO_MAX.
 *
 * @param theta_a Theta = T/(m c^2) of species a.
 * @param ua Four-velocity [W, u (3)] of species a.
 * @param theta_b Theta of species b.
 * @param ub Four-velocity of species b.
 * @param lmat On output, l^{nu mu} (index 0 is time).
 */
GKYL_CU_DH static inline void
sr_fluid_coll_cross_pair_matrix(
  double theta_a, const double ua[4], double theta_b, const double ub[4], double lmat[4][4]
)
{
  // Relative four-velocity squared, w^2 = |W_b u_a - W_a u_b|^2 - |u_a x u_b|^2.
  double dv[3], cr[3];
  for (int i = 0; i < 3; ++i) {
    dv[i] = ub[0] * ua[i + 1] - ua[0] * ub[i + 1];
  }
  cr[0] = ua[2] * ub[3] - ua[3] * ub[2];
  cr[1] = ua[3] * ub[1] - ua[1] * ub[3];
  cr[2] = ua[1] * ub[2] - ua[2] * ub[1];
  double w2 =
    dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2] - cr[0] * cr[0] - cr[1] * cr[1] - cr[2] * cr[2];
  double rho_g = asinh(sqrt(fmax(w2, 0.0))); // relative rapidity
  double rho = fmin(rho_g, SR_FLUID_COLL_CROSS_RHO_MAX); // that of the coefficients
  double r = cosh(rho), w = sinh(rho);

  double va = theta_a / (1.0 + theta_a), vb = theta_b / (1.0 + theta_b), sig2 = va + vb;
  double y = rho / sqrt(2.0 * sig2), y2 = y * y;
  double tab[4];
  sr_fluid_coll_cross_table(theta_a, theta_b, y / (1.0 + y), tab);

  // Reference frame: tanh(2 rho_a) = v_a sinh(2 rho)/(v_b + v_a cosh(2 rho)), as fractions of rho.
  double s2 = sinh(2.0 * rho), c2 = cosh(2.0 * rho), shc2 = sr_fluid_coll_cross_sinhc(2.0 * rho);
  double fa = sr_fluid_coll_cross_atanhc(va * s2 / (vb + va * c2)) * va / (vb + va * c2) * shc2;
  double fb = sr_fluid_coll_cross_atanhc(vb * s2 / (va + vb * c2)) * vb / (va + vb * c2) * shc2;
  double ra = fa * rho, rb = fb * rho;
  double cha = cosh(ra), chb = cosh(rb);
  double sha = sr_fluid_coll_cross_sinhc(ra) * fa, shb = sr_fluid_coll_cross_sinhc(rb) * fb;
  double shc = sr_fluid_coll_cross_sinhc(rho);

  // Reference values and the tabulated factors.
  double soft = 1.5 * sqrt(0.5 * M_PI * sig2);
  double l22 = r * r / sqrt(w * w + soft * soft) * exp(tab[2]);
  double lam0 = l22 * exp(tab[0] - tab[2]) * 2.0 * (va * shb * shb + vb * sha * sha) / (shc * shc) *
                (1.0 + 0.5 / (1.0 + y2));
  double aniso = va * chb * chb + vb * cha * cha;
  double gfun = tab[1] * y2 / (1.0 + y2); // ln(lam1/l22) + ln(1 + w^2/(2 aniso))

  // Frame of the pair: e0 = alpha U_a + beta U_b, and d = |d| e1.
  double x = exp(tab[3]) * fa / fb; // phi/(1 - phi)
  double phi = x / (1.0 + x), phic = 1.0 / (1.0 + x);
  double rs = phi * rho_g, rr = phic * rho_g;
  double shcs = sr_fluid_coll_cross_sinhc(rs), shcr = sr_fluid_coll_cross_sinhc(rr);
  double shcg = sr_fluid_coll_cross_sinhc(rho_g);
  double alpha = phic * shcr / shcg, beta = phi * shcs / shcg;
  double dch = cosh(rs) - cosh(rr);
  double dfac = phi * shcs + phic * shcr; // |d|/rho_g
  // (lam1 - l22)/|d|^2, regular at zero drift.
  double held = SR_FLUID_COLL_CROSS_RHO_MAX / fmax(rho_g, SR_FLUID_COLL_CROSS_RHO_MAX);
  double c1 = l22 *
              (sr_fluid_coll_cross_expm1c(gfun) * tab[1] / ((1.0 + y2) * 2.0 * sig2) -
               shc * shc / (2.0 * aniso)) /
              (1.0 + w * w / (2.0 * aniso)) * held * held / (dfac * dfac);

  double e0[4], d[4];
  for (int i = 0; i < 4; ++i) {
    e0[i] = alpha * ua[i] + beta * ub[i];
    d[i] = ua[i] - ub[i] - dch * e0[i];
  }
  for (int i = 0; i < 4; ++i) {
    for (int j = i; j < 4; ++j) {
      lmat[i][j] = (l22 + lam0) * (e0[i] * e0[j]) + c1 * (d[i] * d[j]);
      lmat[j][i] = lmat[i][j];
    }
    lmat[i][i] += i == 0 ? -l22 : l22;
  }
}

// Solve the n x n system mat x = rhs by Gaussian elimination with partial pivoting, after scaling
// every row by its largest entry; mat is overwritten and rhs holds x on output.
GKYL_CU_DH static inline void
sr_fluid_coll_cross_linsolve(
  int n, double mat[SR_FLUID_COLL_CROSS_MAX_VAR][SR_FLUID_COLL_CROSS_MAX_VAR], double *rhs
)
{
  for (int i = 0; i < n; ++i) {
    double big = 0.0;
    for (int j = 0; j < n; ++j) {
      big = fmax(big, fabs(mat[i][j]));
    }
    double rbig = 1.0 / big;
    for (int j = 0; j < n; ++j) {
      mat[i][j] *= rbig;
    }
    rhs[i] *= rbig;
  }
  for (int k = 0; k < n; ++k) {
    int piv = k;
    for (int i = k + 1; i < n; ++i) {
      piv = fabs(mat[i][k]) > fabs(mat[piv][k]) ? i : piv;
    }
    for (int j = 0; j < n; ++j) {
      double tmp = mat[k][j];
      mat[k][j] = mat[piv][j];
      mat[piv][j] = tmp;
    }
    double tmp = rhs[k];
    rhs[k] = rhs[piv];
    rhs[piv] = tmp;
    double rpiv = 1.0 / mat[k][k];
    for (int i = k + 1; i < n; ++i) {
      double fac = mat[i][k] * rpiv;
      for (int j = k + 1; j < n; ++j) {
        mat[i][j] -= fac * mat[k][j];
      }
      rhs[i] -= fac * rhs[k];
    }
  }
  for (int k = n - 1; k >= 0; --k) {
    double sum = rhs[k];
    for (int j = k + 1; j < n; ++j) {
      sum -= mat[k][j] * rhs[j];
    }
    rhs[k] = sum / mat[k][k];
  }
}

// A species in the node solve: what does not change in it.
struct sr_fluid_coll_cross_node_species {
  double dens; // D.
  double num_dens; // D/m.
  double pvec0[4]; // [tau, S (3)] before the step.
  double ln_theta0, theta0; // ln(Theta) and Theta before the step.
};

// State of a species in the node solve at the unknowns var = [u (3), ln(Theta)]: its energy
// (without rest mass) and momentum densities pvec = [tau, S (3)], the covariant inverse-temperature
// four-vector beta = [-W, u (3)]/(m Theta), and (if jac_p is not NULL) their derivatives with
// respect to var, jac_p[i][j] = d pvec[i]/d var[j] and jac_b likewise. Returns the term of the
// species in the function the step maximizes (sr_fluid_coll_cross_residual), and adds the
// magnitudes of its parts to mag.
GKYL_CU_DH static inline double
sr_fluid_coll_cross_species_state(
  const struct sr_euler_eos *eos, double mass, const struct sr_fluid_coll_cross_node_species *sp,
  const double *var, double pvec[4], double beta[4], double jac_p[4][4], double jac_b[4][4],
  double *mag
)
{
  double dens = sp->dens;
  double del = var[3] - sp->ln_theta0, dtheta = sp->theta0 * expm1(del);
  double theta = sp->theta0 + dtheta;
  double hm1, dh;
  sr_euler_eos_hm1_dh(eos, theta, &hm1, &dh);
  double h = 1.0 + hm1;
  double u2 = var[0] * var[0] + var[1] * var[1] + var[2] * var[2], lor = sqrt(1.0 + u2);
  double rtemp = 1.0 / (mass * theta);
  double kin = u2 / (1.0 + lor); // W - 1
  pvec[0] = dens * ((hm1 - theta) * lor + theta * u2 / lor + kin);
  beta[0] = -lor * rtemp;
  double work = 0.0;
  for (int i = 0; i < 3; ++i) {
    pvec[i + 1] = dens * h * var[i];
    beta[i + 1] = var[i] * rtemp;
    work += var[i] * sp->pvec0[i + 1];
  }
  if (jac_p) {
    for (int j = 0; j < 3; ++j) {
      jac_p[0][j] = dens * (h + theta / (lor * lor)) * var[j] / lor;
      jac_b[0][j] = -var[j] * rtemp / lor;
      for (int i = 0; i < 3; ++i) {
        jac_p[i + 1][j] = i == j ? dens * h : 0.0;
        jac_b[i + 1][j] = i == j ? rtemp : 0.0;
      }
    }
    jac_p[0][3] = theta * dens * (dh * lor - 1.0 / lor);
    jac_b[0][3] = -beta[0];
    for (int i = 0; i < 3; ++i) {
      jac_p[i + 1][3] = theta * dens * dh * var[i];
      jac_b[i + 1][3] = -beta[i + 1];
    }
  }
  // theta . (P - P0) - s per unit D/m, theta = [W, -u]/T the entropy gradient: the rest masses
  // cancel in h - W - W tau0/D + u . S0/D, and the entropy is taken from the state before the step.
  double dphi = sr_euler_eos_dphi(eos, sp->theta0, del, theta, dtheta);
  double tau_term = lor * sp->pvec0[0] / dens, ln_lor = log1p(kin);
  *mag +=
    sp->num_dens * ((hm1 + kin + tau_term + fabs(work) / dens) / theta + 1.0 + fabs(dphi) + ln_lor);
  return sp->num_dens * ((hm1 - kin - tau_term + work / dens) / theta - 1.0 - dphi - ln_lor);
}

// Residual of the node solve at the unknowns var of all species,
//   res_s = pvec_s(var_s) - pvec_s^0 + dt sum_r L_sr (beta_s - beta_r),
// with the frozen pair matrices lmat (times kappa n_s n_r), and (if jac is not NULL) its Jacobian
// and the derivatives jac_b of beta of each species. res is the gradient, with respect to the
// entropy gradients theta_s = -beta_s, of the concave function
//   sum_s [theta_s . (P_s - P_s^0) - s_s] - (dt/2) sum_pairs (theta_s - theta_r) . L (theta_s - theta_r),
// which is returned; mag is the sum of the magnitudes of its parts. With jac, rhs is minus the
// residual, except that the rows of the species last (in jac and in rhs) are those of the sum of
// the residuals of all species, the conservation of the totals, formed without the exchange
// terms: they cancel in it, and the system stays well conditioned when dt times the exchange
// rates is large.
GKYL_CU_DH static inline double
sr_fluid_coll_cross_residual(
  const struct gkyl_sr_fluid_coll_cross *up, double dt,
  const struct sr_fluid_coll_cross_node_species *species, double (*lmat)[4][4], const double *var,
  double (*pvec)[4], double *res,
  double jac[SR_FLUID_COLL_CROSS_MAX_VAR][SR_FLUID_COLL_CROSS_MAX_VAR], double (*jac_b)[4][4],
  int last, double *rhs, double *mag
)
{
  int ns = up->num_species, nv = SR_FLUID_COLL_CROSS_NUM_VAR;
  double beta[GKYL_MAX_SPECIES][4];
  double jac_p_all[GKYL_MAX_SPECIES][4][4];
  double func = 0.0;
  *mag = 0.0;
  for (int s = 0; s < ns; ++s) {
    double(*jac_p)[4] = jac_p_all[s];
    func += sr_fluid_coll_cross_species_state(
      &up->eos[s], up->mass[s], &species[s], &var[nv * s], pvec[s], beta[s], jac ? jac_p : 0,
      jac ? jac_b[s] : 0, mag
    );
    for (int i = 0; i < 4; ++i) {
      res[nv * s + i] = pvec[s][i] - species[s].pvec0[i];
    }
    if (jac) {
      for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < nv * ns; ++j) {
          jac[nv * s + i][j] = 0.0;
        }
        for (int j = 0; j < 4; ++j) {
          jac[nv * s + i][nv * s + j] = jac_p[i][j];
        }
      }
    }
  }
  for (int p = 0; p < up->num_pairs; ++p) {
    int s = up->pair[p][0], r = up->pair[p][1];
    double quad = 0.0;
    for (int i = 0; i < 4; ++i) {
      double flux = 0.0;
      for (int k = 0; k < 4; ++k) {
        flux += dt * lmat[p][i][k] * (beta[s][k] - beta[r][k]);
      }
      quad += flux * (beta[s][i] - beta[r][i]);
      res[nv * s + i] += flux;
      res[nv * r + i] -= flux;
      if (jac) {
        for (int j = 0; j < 4; ++j) {
          double ds = 0.0, dr = 0.0;
          for (int k = 0; k < 4; ++k) {
            ds += dt * lmat[p][i][k] * jac_b[s][k][j];
            dr += dt * lmat[p][i][k] * jac_b[r][k][j];
          }
          jac[nv * s + i][nv * s + j] += ds;
          jac[nv * s + i][nv * r + j] -= dr;
          jac[nv * r + i][nv * s + j] -= ds;
          jac[nv * r + i][nv * r + j] += dr;
        }
      }
    }
    func -= 0.5 * quad;
    *mag += 0.5 * fabs(quad);
  }
  if (jac) {
    for (int k = 0; k < nv * ns; ++k) {
      rhs[k] = -res[k];
    }
    for (int i = 0; i < 4; ++i) {
      double total = 0.0;
      for (int s = 0; s < ns; ++s) {
        total += pvec[s][i] - species[s].pvec0[i];
        for (int j = 0; j < 4; ++j) {
          jac[nv * last + i][nv * s + j] = jac_p_all[s][i][j];
        }
      }
      rhs[nv * last + i] = -total;
    }
  }
  return func;
}

/**
 * Backward-Euler step of the four-momentum exchange of the species of the updater at one node,
 *
 *   P_s' - P_s = -dt sum_r kappa_sr n_s n_r l_sr (U_s'/T_s' - U_r'/T_r'),   P = [tau, S],
 *
 * with the pair matrices l_sr of the states before the step (sr_fluid_coll_cross_pair_matrix).
 * -U/T is the gradient of the entropy density with respect to P (at fixed D), so the equations
 * are the stationarity of a strictly concave function of the entropy gradients
 * (sr_fluid_coll_cross_residual): the step has one solution, the entropy does not decrease, and
 * the species tend to a common flow and temperature as dt grows. It is solved by Newton's method
 * in [u, ln(Theta)] of every species; a step is halved until that function increases (the Newton
 * direction is one of ascent). The new states are those of the solution, except for the species
 * with the largest tau, which takes the opposite of the changes of the others, so the total
 * momentum and energy are conserved to round-off.
 *
 * @param up Updater.
 * @param dt Time step.
 * @param state Conserved states [D, S (3), tau] of the species, updated in place.
 * @return Number of Newton steps.
 */
GKYL_CU_DH static inline int
sr_fluid_coll_cross_node_solve(
  const struct gkyl_sr_fluid_coll_cross *up, double dt, double state[][5]
)
{
  int ns = up->num_species, nv = SR_FLUID_COLL_CROSS_NUM_VAR, ntot = nv * ns;
  struct sr_fluid_coll_cross_node_species species[GKYL_MAX_SPECIES];
  double tol[GKYL_MAX_SPECIES];
  double four_vel[GKYL_MAX_SPECIES][4], beta_max[GKYL_MAX_SPECIES];
  double var[SR_FLUID_COLL_CROSS_MAX_VAR];
  for (int s = 0; s < ns; ++s) {
    struct sr_euler_prim prim;
    sr_euler_prim_vars(&up->eos[s], state[s], &prim);
    species[s].dens = state[s][0];
    species[s].num_dens = state[s][0] / up->mass[s];
    species[s].theta0 = prim.theta;
    species[s].ln_theta0 = log(prim.theta);
    species[s].pvec0[0] = state[s][4];
    four_vel[s][0] = prim.w;
    for (int i = 0; i < 3; ++i) {
      four_vel[s][i + 1] = prim.u[i];
      species[s].pvec0[i + 1] = state[s][i + 1];
      var[nv * s + i] = prim.u[i];
    }
    var[nv * s + 3] = species[s].ln_theta0;
    beta_max[s] = prim.w / (up->mass[s] * prim.theta);
    double mom =
      sqrt(state[s][1] * state[s][1] + state[s][2] * state[s][2] + state[s][3] * state[s][3]);
    tol[s] =
      SR_FLUID_COLL_CROSS_TOL * state[s][0] * prim.theta + 16.0 * DBL_EPSILON * (state[s][4] + mom);
  }

  // Pair matrices of the state before the step, times kappa n_s n_r (n = D/(m W)); the round-off
  // of the exchange terms adds to the tolerance.
  double lmat[SR_FLUID_COLL_CROSS_MAX_PAIRS][4][4];
  for (int p = 0; p < up->num_pairs; ++p) {
    int s = up->pair[p][0], r = up->pair[p][1];
    sr_fluid_coll_cross_pair_matrix(
      species[s].theta0, four_vel[s], species[r].theta0, four_vel[r], lmat[p]
    );
    double fac =
      up->coef[p] * species[s].num_dens / four_vel[s][0] * species[r].num_dens / four_vel[r][0];
    double lmax = 0.0;
    for (int i = 0; i < 4; ++i) {
      for (int j = 0; j < 4; ++j) {
        lmat[p][i][j] *= fac;
        lmax = fmax(lmax, fabs(lmat[p][i][j]));
      }
    }
    double floor_pair = 16.0 * DBL_EPSILON * dt * lmax * (beta_max[s] + beta_max[r]);
    tol[s] += floor_pair;
    tol[r] += floor_pair;
  }

  // The species with the largest tau closes the totals.
  int last = 0;
  for (int s = 1; s < ns; ++s) {
    last = species[s].pvec0[0] > species[last].pvec0[0] ? s : last;
  }

  double pvec[GKYL_MAX_SPECIES][4], res[SR_FLUID_COLL_CROSS_MAX_VAR];
  double jac[SR_FLUID_COLL_CROSS_MAX_VAR][SR_FLUID_COLL_CROSS_MAX_VAR];
  double step[SR_FLUID_COLL_CROSS_MAX_VAR];
  double jac_b[GKYL_MAX_SPECIES][4][4], mag = 0.0;
  double func = sr_fluid_coll_cross_residual(
    up, dt, species, lmat, var, pvec, res, jac, jac_b, last, step, &mag
  );
  int it = 0;
  for (it = 0; it < SR_FLUID_COLL_CROSS_MAX_ITER; ++it) {
    int conv = 1;
    for (int k = 0; k < ntot; ++k) {
      conv = conv && fabs(res[k]) <= tol[k / nv];
    }
    if (conv) {
      break;
    }
    // Newton step, with the change of ln(Theta) of a step held to ln(4), and the rate at which
    // the function increases along it: res . d(theta), theta = -beta.
    sr_fluid_coll_cross_linsolve(ntot, jac, step);
    double dln = 0.0, slope = 0.0;
    for (int s = 0; s < ns; ++s) {
      dln = fmax(dln, fabs(step[nv * s + 3]));
      for (int i = 0; i < 4; ++i) {
        double dbeta = 0.0;
        for (int j = 0; j < 4; ++j) {
          dbeta += jac_b[s][i][j] * step[nv * s + j];
        }
        slope -= res[nv * s + i] * dbeta;
      }
    }
    double lam = fmin(1.0, log(4.0) / fmax(dln, DBL_MIN));
    double var_new[SR_FLUID_COLL_CROSS_MAX_VAR], res_new[SR_FLUID_COLL_CROSS_MAX_VAR];
    double pvec_new[GKYL_MAX_SPECIES][4], func_new = func, mag_new = mag;
    int halve = 0;
    for (halve = 0; halve < SR_FLUID_COLL_CROSS_MAX_HALVE; ++halve) {
      for (int k = 0; k < ntot; ++k) {
        var_new[k] = var[k] + lam * step[k];
      }
      func_new = sr_fluid_coll_cross_residual(
        up, dt, species, lmat, var_new, pvec_new, res_new, 0, 0, last, 0, &mag_new
      );
      if (func_new >= func + 1.0e-4 * lam * slope - 16.0 * DBL_EPSILON * (mag + mag_new)) {
        break;
      }
      lam *= 0.5;
    }
    if (halve == SR_FLUID_COLL_CROSS_MAX_HALVE) {
      break; // at round-off: no step increases the function
    }
    for (int k = 0; k < ntot; ++k) {
      var[k] = var_new[k];
    }
    func = sr_fluid_coll_cross_residual(
      up, dt, species, lmat, var, pvec, res, jac, jac_b, last, step, &mag
    );
  }

  // New states: those of the solution, and the opposite of their changes for the species last.
  double sum[4] = {0.0, 0.0, 0.0, 0.0};
  for (int s = 0; s < ns; ++s) {
    if (s != last) {
      for (int i = 0; i < 4; ++i) {
        double incr = pvec[s][i] - species[s].pvec0[i];
        sum[i] += incr;
        state[s][i == 0 ? 4 : i] = species[s].pvec0[i] + incr;
      }
    }
  }
  for (int i = 0; i < 4; ++i) {
    state[last][i == 0 ? 4 : i] = species[last].pvec0[i] - sum[i];
  }
  return it;
}

// Step of one cell: the fluid states [D, S (3), tau] of the species times the Jacobian jacob
// (expansions), in place.
GKYL_CU_DH static inline void
sr_fluid_coll_cross_advance_cell(
  const struct gkyl_sr_fluid_coll_cross *up, double dt, double jacob, double *const fluid[]
)
{
  int nn = up->num_nodes, ns = up->num_species;
  double nodal[GKYL_MAX_SPECIES][5][SR_FLUID_COLL_CROSS_MAX_NODES];
  double incr[GKYL_MAX_SPECIES][4][SR_FLUID_COLL_CROSS_MAX_NODES];
  double rjacob = 1.0 / jacob;
  for (int s = 0; s < ns; ++s) {
    for (int c = 0; c < 5; ++c) {
      up->conf_to_nodal(&fluid[s][c * nn], nodal[s][c]);
    }
  }
  for (int q = 0; q < nn; ++q) {
    double state[GKYL_MAX_SPECIES][5];
    for (int s = 0; s < ns; ++s) {
      for (int c = 0; c < 5; ++c) {
        state[s][c] = nodal[s][c][q] * rjacob;
      }
    }
    double state0[GKYL_MAX_SPECIES][4];
    for (int s = 0; s < ns; ++s) {
      for (int c = 0; c < 4; ++c) {
        state0[s][c] = state[s][c + 1];
      }
    }
    sr_fluid_coll_cross_node_solve(up, dt, state);
    for (int s = 0; s < ns; ++s) {
      for (int c = 0; c < 4; ++c) {
        incr[s][c][q] = jacob * (state[s][c + 1] - state0[s][c]);
      }
    }
  }
  for (int s = 0; s < ns; ++s) {
    for (int c = 0; c < 4; ++c) {
      double incr_modal[SR_FLUID_COLL_CROSS_MAX_NODES];
      up->conf_to_modal(incr[s][c], incr_modal);
      for (int i = 0; i < nn; ++i) {
        fluid[s][(c + 1) * nn + i] += incr_modal[i];
      }
    }
  }
}

/**
 * Set the members of an updater that do not depend on where it lives: the masses, the equations
 * of state (with the tables of the host) and the pairs of species.
 *
 * @param up Updater.
 * @param inp Input parameters.
 */
void sr_fluid_coll_cross_setup(
  struct gkyl_sr_fluid_coll_cross *up, const struct gkyl_sr_fluid_coll_cross_inp *inp
);

/**
 * Create an updater on the device. The equation objects of the species must live on the device.
 *
 * @param inp Input parameters.
 * @return New updater pointer.
 */
struct gkyl_sr_fluid_coll_cross *gkyl_sr_fluid_coll_cross_cu_dev_inew(
  const struct gkyl_sr_fluid_coll_cross_inp *inp
);

/**
 * Backward-Euler step of the exchange on the device (see gkyl_sr_fluid_coll_cross_advance).
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param dt Time step.
 * @param jacob Position-map Jacobian (first component, constant in a cell).
 * @param fluid Fluid states times the Jacobian, in the order of the species of the updater.
 */
void gkyl_sr_fluid_coll_cross_advance_cu(
  const struct gkyl_sr_fluid_coll_cross *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *jacob, struct gkyl_array *const fluid[]
);
