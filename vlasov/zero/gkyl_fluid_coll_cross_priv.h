// Private header: not for direct use
#pragma once

#include <float.h>
#include <math.h>

#include <gkyl_array.h>
#include <gkyl_dg_conf_nodal_priv.h>
#include <gkyl_fluid_coll_cross.h>
#include <gkyl_fluid_coll_cross_tables.h>
#include <gkyl_range.h>
#include <gkyl_util.h>
#include <gkyl_wv_sr_euler_priv.h>

// Largest number of interior Gauss-Legendre nodes of a cell (3x, p = 1).
#define FLUID_COLL_CROSS_MAX_NODES 8
// Largest number of pairs of species.
#define FLUID_COLL_CROSS_MAX_PAIRS (GKYL_MAX_SPECIES * (GKYL_MAX_SPECIES - 1) / 2)
// Largest number of species of the Newton step (a pair not of the Greene closure), and of their
// pairs. Its node solve holds a dense Jacobian of the unknowns of all species, whose size sets the
// stack of its kernels, and the driver reserves the largest stack of a launched kernel for every
// resident thread.
#define FLUID_COLL_CROSS_NEWTON_MAX_SPECIES GKYL_FLUID_COLL_CROSS_NEWTON_MAX_SPECIES
#define FLUID_COLL_CROSS_NEWTON_MAX_PAIRS \
  (FLUID_COLL_CROSS_NEWTON_MAX_SPECIES * (FLUID_COLL_CROSS_NEWTON_MAX_SPECIES - 1) / 2)
// Number of unknowns of a species in the node solve, [u (3), ln(Theta)], and of all species.
#define FLUID_COLL_CROSS_NUM_VAR 4
#define FLUID_COLL_CROSS_MAX_VAR (FLUID_COLL_CROSS_NUM_VAR * FLUID_COLL_CROSS_NEWTON_MAX_SPECIES)
// Maximum number of Newton steps of the node solve, and of halvings of a step.
#define FLUID_COLL_CROSS_MAX_ITER 60
#define FLUID_COLL_CROSS_MAX_HALVE 30
// Relative tolerance of the node solve on the thermal energy density.
#define FLUID_COLL_CROSS_TOL 1.0e-9

struct gkyl_fluid_coll_cross;

// A species in the node solve: what does not change in it.
struct fluid_coll_cross_node_species {
  double mass; // m.
  double dens; // Mass density of the state (D, or rho of a Newtonian species).
  double num_dens; // dens/m.
  double pvec0[4]; // Energy and momentum densities [tau or E, S or M (3)] before the step.
  double ln_theta0, theta0; // ln(Theta) and Theta = T/m before the step.
  double four_vel[4]; // Four-velocity [W, u (3)] before the step (W = 1 for a Newtonian species).
  double vel_ref; // Speed that relates the tolerances of the momentum and of the energy.
};

// The state of a species before the step (see fluid_coll_cross_prim_newtonian).
typedef void (*fluid_coll_cross_prim_t)(
  const struct sr_euler_eos *eos, const double *state, struct fluid_coll_cross_node_species *sp
);
// The state of a species at the unknowns of the node solve (see fluid_coll_cross_state_newtonian).
typedef double (*fluid_coll_cross_state_t)(
  const struct sr_euler_eos *eos, const struct fluid_coll_cross_node_species *sp, const double *var,
  double pvec[4], double beta[4], double jac_p[4][4], double jac_b[4][4], double *mag
);
// The matrix of a pair (see fluid_coll_cross_matrix_greene).
typedef void (*fluid_coll_cross_matrix_t)(
  double coef, const struct fluid_coll_cross_node_species *sa,
  const struct fluid_coll_cross_node_species *sb, double lmat[4][4]
);

// The step of one cell (see fluid_coll_cross_advance_cell_newton).
typedef void (*fluid_coll_cross_cell_t)(
  const struct gkyl_fluid_coll_cross *up, double dt, const double *jacob, double *const fluid[],
  long loc
);

// The step of one cell with the pair matrices of given states (see
// fluid_coll_cross_advance_cell_newton_at).
typedef void (*fluid_coll_cross_cell_at_t)(
  const struct gkyl_fluid_coll_cross *up, double dt, const double *jacob,
  const double *const fluid_rate[], double *const fluid[], long loc
);

// Solve the equations of the linear step, in place (see fluid_coll_cross_greene_solve_2).
typedef void (*fluid_coll_cross_greene_solve_t)(
  int num, const double *diag, const double (*off)[GKYL_MAX_SPECIES], int num_rhs,
  double (*rhs)[GKYL_MAX_SPECIES]
);

struct gkyl_fluid_coll_cross {
  int num_nodes; // Number of nodes (and of basis functions) of a cell.
  int num_species; // Number of species.
  double mass[GKYL_MAX_SPECIES]; // Species masses.
  bool is_sr[GKYL_MAX_SPECIES]; // Whether each species is special relativistic.
  bool all_greene; // Whether every pair has the Greene closure.
  struct sr_euler_eos eos[GKYL_MAX_SPECIES]; // Equations of state (relativistic species).
  // Node values [n, u (3), vtsq] of the Newtonian species before the step (the linear step).
  const struct gkyl_array *prim_nodal[GKYL_MAX_SPECIES];
  struct gkyl_array *temp_ratio[GKYL_MAX_SPECIES]; // Output: temperature before over after.
  fluid_coll_cross_prim_t prim[GKYL_MAX_SPECIES]; // State before the step.
  fluid_coll_cross_state_t state[GKYL_MAX_SPECIES]; // State at the unknowns.
  int num_partners[GKYL_MAX_SPECIES]; // Number of partners of each species.
  int partner[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES]; // Its partners.
  int partner_pair[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES]; // The pair of each with it.
  int num_pairs; // Number of pairs of species that collide.
  int pair[FLUID_COLL_CROSS_MAX_PAIRS][2]; // The two species of each pair.
  enum gkyl_fluid_coll_cross_model model[FLUID_COLL_CROSS_MAX_PAIRS]; // Model of each pair.
  const struct gkyl_array *coef[FLUID_COLL_CROSS_MAX_PAIRS]; // Node values of its coefficient.
  fluid_coll_cross_matrix_t matrix[FLUID_COLL_CROSS_MAX_PAIRS]; // Its matrix.
  // Solve of the linear step: in closed form for two or three species, by an elimination without
  // subtraction for more.
  fluid_coll_cross_greene_solve_t greene_solve;
  // Step of a cell: the linear step if every pair has the Greene closure, the Newton solve
  // otherwise. Host only: the device kernels call the step directly (fluid_coll_cross_cu.cu).
  fluid_coll_cross_cell_t advance_cell;
  // The same with the pair matrices of given states (a further iteration of the step).
  fluid_coll_cross_cell_at_t advance_cell_at;
  dg_conf_nodal_kern_t conf_to_nodal; // Expansion to node values.
  dg_conf_nodal_kern_t conf_to_modal; // Node values to expansion.

  uint32_t flags;
  struct gkyl_fluid_coll_cross *on_dev; // pointer to itself or device data
};

/**
 * Fill the host data of an updater from its input, and acquire the arrays (shared by the host
 * and the device constructors).
 *
 * @param up Updater.
 * @param inp Input parameters.
 */
void fluid_coll_cross_setup(
  struct gkyl_fluid_coll_cross *up, const struct gkyl_fluid_coll_cross_inp *inp
);

/**
 * Create the updater on the device.
 *
 * @param inp Input parameters.
 * @return New updater pointer.
 */
struct gkyl_fluid_coll_cross *gkyl_fluid_coll_cross_cu_dev_inew(
  const struct gkyl_fluid_coll_cross_inp *inp
);

/**
 * The step on the device (see gkyl_fluid_coll_cross_advance).
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param dt Time step.
 * @param jacob Jacobian of the grid at the configuration-space nodes of each cell.
 * @param fluid Fluid states of the species.
 */
void gkyl_fluid_coll_cross_advance_cu(
  const struct gkyl_fluid_coll_cross *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *jacob, struct gkyl_array *const fluid[]
);

/**
 * The momentum and energy each species gained from each of its partners in the linear step, with
 * arrays on the device (see gkyl_fluid_coll_cross_transfer).
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param dt Time step.
 * @param jacob Jacobian of the grid at the configuration-space nodes of each cell.
 * @param prim Node values [n, u (3), vtsq] of each species after the step.
 * @param transfer Output, for each species: four components for each of its partners.
 */
void gkyl_fluid_coll_cross_transfer_cu(
  const struct gkyl_fluid_coll_cross *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *jacob, const struct gkyl_array *const prim[],
  struct gkyl_array *const transfer[]
);

/**
 * The step on the device with the pair matrices of given states (see
 * gkyl_fluid_coll_cross_advance_at).
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param dt Time step.
 * @param jacob Jacobian of the grid at the configuration-space nodes of each cell.
 * @param fluid_rate Fluid states of the species at which the pair matrices are evaluated.
 * @param fluid Fluid states of the species.
 */
void gkyl_fluid_coll_cross_advance_at_cu(
  const struct gkyl_fluid_coll_cross *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *jacob, struct gkyl_array *const fluid_rate[],
  struct gkyl_array *const fluid[]
);

// sinh(x)/x.
GKYL_CU_DH static inline double
fluid_coll_cross_sinhc(double x)
{
  double x2 = x * x;
  return x2 < 1.0e-6 ? 1.0 + x2 / 6.0 : sinh(x) / x;
}

// atanh(x)/x, |x| < 1.
GKYL_CU_DH static inline double
fluid_coll_cross_atanhc(double x)
{
  double x2 = x * x;
  return x2 < 1.0e-6 ? 1.0 + x2 / 3.0 : atanh(x) / x;
}

// expm1(x)/x.
GKYL_CU_DH static inline double
fluid_coll_cross_expm1c(double x)
{
  return fabs(x) < 1.0e-8 ? 1.0 + 0.5 * x : expm1(x) / x;
}

// Weights of the cubic Lagrange interpolation on a uniform grid of num points, spacing 1, at the
// coordinate x (in grid units, held to the grid): the first point of the stencil and the weights.
GKYL_CU_DH static inline int
fluid_coll_cross_stencil(double x, int num, double wgt[4])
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
 * The four table functions of the Coulomb pair matrix at (Theta_a, Theta_b, t) by cubic Lagrange
 * interpolation in ln(Theta_a), ln(Theta_b) and t, each held to the range of the table
 * (gkyl_fluid_coll_cross_tables.h, which the host and the device read in place).
 *
 * @param theta_a Theta of the first species.
 * @param theta_b Theta of the second species.
 * @param t Drift coordinate y/(1 + y).
 * @param tab On output, the table functions.
 */
GKYL_CU_DH static inline void
fluid_coll_cross_table(double theta_a, double theta_b, double t, double tab[4])
{
  double wa[4], wb[4], wt[4];
  double rdx = 1.0 / FLUID_COLL_CROSS_DLTH;
  int ia = fluid_coll_cross_stencil(
    (log(theta_a) - FLUID_COLL_CROSS_LTH_MIN) * rdx, FLUID_COLL_CROSS_NTH, wa
  );
  int ib = fluid_coll_cross_stencil(
    (log(theta_b) - FLUID_COLL_CROSS_LTH_MIN) * rdx, FLUID_COLL_CROSS_NTH, wb
  );
  int it = fluid_coll_cross_stencil(t / FLUID_COLL_CROSS_DT, FLUID_COLL_CROSS_NT, wt);
  for (int k = 0; k < 4; ++k) {
    double sum = 0.0;
    for (int a = 0; a < 4; ++a) {
      for (int b = 0; b < 4; ++b) {
        const double *row = fluid_coll_cross_tab[k][ia + a][ib + b];
        double line =
          wt[0] * row[it] + wt[1] * row[it + 1] + wt[2] * row[it + 2] + wt[3] * row[it + 3];
        sum += wa[a] * wb[b] * line;
      }
    }
    tab[k] = sum;
  }
}

/**
 * Matrix of a pair with Coulomb collisions (GKYL_FLUID_COLL_CROSS_COULOMB): the Beliaev-Budker
 * collision operator between two drifting Maxwell-Juttner fluids a and b (c = 1). Their
 * four-momentum exchange is
 *
 *   R_a^nu = -L^{nu mu} (U_a/T_a - U_b/T_b)_mu = -R_b^nu,   L = kappa n_a n_b l,
 *
 * with n the rest-frame number densities and l symmetric and positive semi-definite. In the frame
 * e0 that diagonalizes its block in the plane of the two four-velocities, at the rapidities
 * phi rho_f from U_a and (1 - phi) rho_f from U_b (rho_f the relative rapidity),
 *
 *   l = l22 (g + e0 e0) + lam0 e0 e0 + (lam1 - l22) e1 e1,
 *
 * e1 the unit vector of the plane normal to e0. lam0, lam1, l22 and phi are closed forms that are
 * exact for cold beams, times factors read from a table in (Theta_a, Theta_b, rho_f)
 * (gkyl_fluid_coll_cross_tables.h). The coefficients are held above the relative rapidity
 * FLUID_COLL_CROSS_RHO_MAX.
 *
 * @param coef Coefficient kappa of the pair.
 * @param sa Species a before the step.
 * @param sb Species b before the step.
 * @param lmat On output, L^{nu mu} (index 0 is time).
 */
GKYL_CU_DH static inline void
fluid_coll_cross_matrix_coulomb(
  double coef, const struct fluid_coll_cross_node_species *sa,
  const struct fluid_coll_cross_node_species *sb, double lmat[4][4]
)
{
  const double *ua = sa->four_vel, *ub = sb->four_vel;
  double theta_a = sa->theta0, theta_b = sb->theta0;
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
  double rho = fmin(rho_g, FLUID_COLL_CROSS_RHO_MAX); // that of the coefficients
  double r = cosh(rho), w = sinh(rho);

  double va = theta_a / (1.0 + theta_a), vb = theta_b / (1.0 + theta_b), sig2 = va + vb;
  double y = rho / sqrt(2.0 * sig2), y2 = y * y;
  double tab[4];
  fluid_coll_cross_table(theta_a, theta_b, y / (1.0 + y), tab);

  // Reference frame: tanh(2 rho_a) = v_a sinh(2 rho)/(v_b + v_a cosh(2 rho)), as fractions of rho.
  double s2 = sinh(2.0 * rho), c2 = cosh(2.0 * rho), shc2 = fluid_coll_cross_sinhc(2.0 * rho);
  double fa = fluid_coll_cross_atanhc(va * s2 / (vb + va * c2)) * va / (vb + va * c2) * shc2;
  double fb = fluid_coll_cross_atanhc(vb * s2 / (va + vb * c2)) * vb / (va + vb * c2) * shc2;
  double ra = fa * rho, rb = fb * rho;
  double cha = cosh(ra), chb = cosh(rb);
  double sha = fluid_coll_cross_sinhc(ra) * fa, shb = fluid_coll_cross_sinhc(rb) * fb;
  double shc = fluid_coll_cross_sinhc(rho);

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
  double shcs = fluid_coll_cross_sinhc(rs), shcr = fluid_coll_cross_sinhc(rr);
  double shcg = fluid_coll_cross_sinhc(rho_g);
  double alpha = phic * shcr / shcg, beta = phi * shcs / shcg;
  double dch = cosh(rs) - cosh(rr);
  double dfac = phi * shcs + phic * shcr; // |d|/rho_g
  // (lam1 - l22)/|d|^2, regular at zero drift.
  double held = FLUID_COLL_CROSS_RHO_MAX / fmax(rho_g, FLUID_COLL_CROSS_RHO_MAX);
  double c1 = l22 *
              (fluid_coll_cross_expm1c(gfun) * tab[1] / ((1.0 + y2) * 2.0 * sig2) -
               shc * shc / (2.0 * aniso)) /
              (1.0 + w * w / (2.0 * aniso)) * held * held / (dfac * dfac);

  double fac = coef * sa->num_dens / ua[0] * sb->num_dens / ub[0];
  double e0[4], d[4];
  for (int i = 0; i < 4; ++i) {
    e0[i] = alpha * ua[i] + beta * ub[i];
    d[i] = ua[i] - ub[i] - dch * e0[i];
  }
  for (int i = 0; i < 4; ++i) {
    for (int j = i; j < 4; ++j) {
      lmat[i][j] = fac * ((l22 + lam0) * (e0[i] * e0[j]) + c1 * (d[i] * d[j]));
      lmat[j][i] = lmat[i][j];
    }
    lmat[i][i] += i == 0 ? -fac * l22 : fac * l22;
  }
}

/**
 * Matrix of a pair of Newtonian species with the Greene closure (GKYL_FLUID_COLL_CROSS_GREENE):
 * the exchange of the BGK and LBO collision operators,
 *
 *   R_a = K (u_b - u_a),   Q_a = u_a . R_a + K [3 (T_b - T_a) + m_b |u_b - u_a|^2]/(m_a + m_b),
 *
 * with the exchange coefficient K = 2 A_a A_b/(A_a + A_b), A_a = rho_a nu_ab. In the form
 * [Q_a, R_a] = -L ([-1, u_a]/T_a - [-1, u_b]/T_b), L is the matrix that is diagonal in the frame of
 * the centre of mass of the pair, w = (m_a u_a + m_b u_b)/(m_a + m_b), with the energy entry
 * e = 3 K T_a T_b/(m_a + m_b) and the momentum entries a = K (m_a + m_b)/(m_a/T_b + m_b/T_a):
 *
 *   L^{00} = e + a |w|^2,   L^{0i} = a w_i,   L^{ij} = a delta_ij.
 *
 * @param coef Exchange coefficient K of the pair.
 * @param sa Species a before the step.
 * @param sb Species b before the step.
 * @param lmat On output, L^{nu mu} (index 0 is the energy).
 */
GKYL_CU_DH static inline void
fluid_coll_cross_matrix_greene(
  double coef, const struct fluid_coll_cross_node_species *sa,
  const struct fluid_coll_cross_node_species *sb, double lmat[4][4]
)
{
  double mass_a = sa->mass, mass_b = sb->mass, rmass = 1.0 / (mass_a + mass_b);
  double temp_a = mass_a * sa->theta0, temp_b = mass_b * sb->theta0;
  double mom = coef * (mass_a + mass_b) / (mass_a / temp_b + mass_b / temp_a);
  double heat = 3.0 * coef * temp_a * temp_b * rmass;
  double flow[3], flow_sq = 0.0;
  for (int i = 0; i < 3; ++i) {
    flow[i] = (mass_a * sa->four_vel[i + 1] + mass_b * sb->four_vel[i + 1]) * rmass;
    flow_sq += flow[i] * flow[i];
  }
  lmat[0][0] = heat + mom * flow_sq;
  for (int i = 0; i < 3; ++i) {
    lmat[0][i + 1] = mom * flow[i];
    lmat[i + 1][0] = lmat[0][i + 1];
    for (int j = 0; j < 3; ++j) {
      lmat[i + 1][j + 1] = i == j ? mom : 0.0;
    }
  }
}

// Solve the n x n system mat x = rhs by Gaussian elimination with partial pivoting, the pivots
// chosen relative to the largest entry of their rows; mat (row-major, n entries per row) is
// overwritten and rhs holds x on output.
GKYL_CU_DH static inline void
fluid_coll_cross_linsolve(int n, double *GKYL_RESTRICT mat, double *GKYL_RESTRICT rhs)
{
  double scale[FLUID_COLL_CROSS_MAX_VAR];
  for (int i = 0; i < n; ++i) {
    double big = 0.0;
    for (int j = 0; j < n; ++j) {
      big = fmax(big, fabs(mat[i * n + j]));
    }
    scale[i] = 1.0 / big;
  }
  for (int k = 0; k < n; ++k) {
    int piv = k;
    double best = fabs(mat[k * n + k]) * scale[k];
    for (int i = k + 1; i < n; ++i) {
      double val = fabs(mat[i * n + k]) * scale[i];
      piv = val > best ? i : piv;
      best = fmax(val, best);
    }
    for (int j = k; j < n; ++j) {
      double tmp = mat[k * n + j];
      mat[k * n + j] = mat[piv * n + j];
      mat[piv * n + j] = tmp;
    }
    double tmp = rhs[k];
    rhs[k] = rhs[piv];
    rhs[piv] = tmp;
    scale[piv] = scale[k];
    double rpiv = 1.0 / mat[k * n + k];
    for (int i = k + 1; i < n; ++i) {
      double fac = mat[i * n + k] * rpiv;
      for (int j = k + 1; j < n; ++j) {
        mat[i * n + j] -= fac * mat[k * n + j];
      }
      rhs[i] -= fac * rhs[k];
    }
    mat[k * n + k] = rpiv;
  }
  for (int k = n - 1; k >= 0; --k) {
    double sum = rhs[k];
    for (int j = k + 1; j < n; ++j) {
      sum -= mat[k * n + j] * rhs[j];
    }
    rhs[k] = sum * mat[k * n + k];
  }
}

// A Newtonian species (three degrees of freedom) before the step, from its state [rho, M (3), E].
GKYL_CU_DH static inline void
fluid_coll_cross_prim_newtonian(
  const struct sr_euler_eos *eos, const double *state, struct fluid_coll_cross_node_species *sp
)
{
  double rdens = 1.0 / state[0], u2 = 0.0;
  sp->four_vel[0] = 1.0;
  for (int i = 0; i < 3; ++i) {
    sp->four_vel[i + 1] = state[i + 1] * rdens;
    u2 += sp->four_vel[i + 1] * sp->four_vel[i + 1];
  }
  // thermal energy (3/2) rho Theta = E - |M|^2 / (2 rho)
  sp->theta0 = (state[4] * rdens - 0.5 * u2) / 1.5;
  sp->vel_ref = sqrt(sp->theta0 + u2);
}

// A special relativistic species before the step, from its state [D, S (3), tau].
GKYL_CU_DH static inline void
fluid_coll_cross_prim_sr(
  const struct sr_euler_eos *eos, const double *state, struct fluid_coll_cross_node_species *sp
)
{
  struct sr_euler_prim prim;
  sr_euler_prim_vars(eos, state, &prim);
  sp->four_vel[0] = prim.w;
  for (int i = 0; i < 3; ++i) {
    sp->four_vel[i + 1] = prim.u[i];
  }
  sp->theta0 = prim.theta;
  double speed_sq = prim.theta + prim.w * prim.w - 1.0;
  sp->vel_ref = sqrt(speed_sq / (1.0 + speed_sq));
}

// State of a Newtonian species in the node solve at the unknowns var = [u (3), ln(Theta)]: its
// energy and momentum densities pvec = [E, M (3)], the covariant inverse-temperature vector
// beta = [-1, u (3)]/(m Theta), and (if jac_p is not NULL) their derivatives with respect to var,
// jac_p[i][j] = d pvec[i]/d var[j] and jac_b likewise. Returns the term of the species in the
// function the step maximizes (fluid_coll_cross_residual), theta . (P - P0) - s with theta = -beta
// the entropy gradient, and adds the magnitudes of its parts to mag.
GKYL_CU_DH static inline double
fluid_coll_cross_state_newtonian(
  const struct sr_euler_eos *eos, const struct fluid_coll_cross_node_species *sp, const double *var,
  double pvec[4], double beta[4], double jac_p[4][4], double jac_b[4][4], double *mag
)
{
  double dens = sp->dens;
  double del = var[3] - sp->ln_theta0, dtheta = sp->theta0 * expm1(del);
  double theta = sp->theta0 + dtheta;
  double u2 = var[0] * var[0] + var[1] * var[1] + var[2] * var[2];
  double rtemp = 1.0 / (sp->mass * theta);
  pvec[0] = dens * (1.5 * theta + 0.5 * u2);
  beta[0] = -rtemp;
  double work = 0.0;
  for (int i = 0; i < 3; ++i) {
    pvec[i + 1] = dens * var[i];
    beta[i + 1] = var[i] * rtemp;
    work += var[i] * sp->pvec0[i + 1];
  }
  if (jac_p) {
    for (int j = 0; j < 3; ++j) {
      jac_p[0][j] = dens * var[j];
      jac_b[0][j] = 0.0;
      for (int i = 0; i < 3; ++i) {
        jac_p[i + 1][j] = i == j ? dens : 0.0;
        jac_b[i + 1][j] = i == j ? rtemp : 0.0;
      }
    }
    jac_p[0][3] = 1.5 * dens * theta;
    jac_b[0][3] = -beta[0];
    for (int i = 0; i < 3; ++i) {
      jac_p[i + 1][3] = 0.0;
      jac_b[i + 1][3] = -beta[i + 1];
    }
  }
  double energy = sp->pvec0[0] / dens;
  *mag += sp->num_dens * ((0.5 * u2 + energy + fabs(work) / dens) / theta + 1.5 + 1.5 * fabs(del));
  return sp->num_dens * (1.5 - (0.5 * u2 + energy - work / dens) / theta - 1.5 * del);
}

// The same for a special relativistic species: pvec = [tau, S (3)] and
// beta = [-W, u (3)]/(m Theta).
GKYL_CU_DH static inline double
fluid_coll_cross_state_sr(
  const struct sr_euler_eos *eos, const struct fluid_coll_cross_node_species *sp, const double *var,
  double pvec[4], double beta[4], double jac_p[4][4], double jac_b[4][4], double *mag
)
{
  double dens = sp->dens;
  double del = var[3] - sp->ln_theta0, dtheta = sp->theta0 * expm1(del);
  double theta = sp->theta0 + dtheta;
  double hm1, dh;
  sr_euler_eos_hm1_dh(eos, theta, &hm1, &dh);
  double h = 1.0 + hm1;
  double u2 = var[0] * var[0] + var[1] * var[1] + var[2] * var[2], lor = sqrt(1.0 + u2);
  double rtemp = 1.0 / (sp->mass * theta);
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
  // The rest masses cancel in h - W - W tau0/D + u . S0/D, and the entropy is taken from the
  // state before the step.
  double dphi = sr_euler_eos_dphi(eos, sp->theta0, del, theta, dtheta);
  double tau_term = lor * sp->pvec0[0] / dens, ln_lor = log1p(kin);
  *mag +=
    sp->num_dens * ((hm1 + kin + tau_term + fabs(work) / dens) / theta + 1.0 + fabs(dphi) + ln_lor);
  return sp->num_dens * ((hm1 - kin - tau_term + work / dens) / theta - 1.0 - dphi - ln_lor);
}

// Residual of the node solve at the unknowns var of all species,
//   res_s = pvec_s(var_s) - pvec_s^0 + dt sum_r L_sr (beta_s - beta_r),
// with the frozen pair matrices lmat, and (if jac is not NULL) its Jacobian (row-major, one row
// per unknown) and the derivatives jac_b of beta of each species. res is the gradient, with
// respect to the entropy gradients theta_s = -beta_s, of the concave function
//   sum_s [theta_s . (P_s - P_s^0) - s_s]
//     - (dt/2) sum_pairs (theta_s - theta_r) . L (theta_s - theta_r),
// which is returned; mag is the sum of the magnitudes of its parts. With jac, rhs is minus the
// residual, except in the rows of the species last (in jac and in rhs): those are the sum of the
// residuals of all species (the conservation of the totals), formed without the exchange terms,
// which cancel in it, so the system stays well conditioned when dt times the exchange rates is
// large.
GKYL_CU_DH static inline double
fluid_coll_cross_residual(
  const struct gkyl_fluid_coll_cross *up, double dt,
  const struct fluid_coll_cross_node_species *species, double (*lmat)[4][4], const double *var,
  double (*pvec)[4], double *res, double *jac, double (*jac_b)[4][4], int last, double *rhs,
  double *mag
)
{
  int ns = up->num_species, nv = FLUID_COLL_CROSS_NUM_VAR, ntot = nv * ns;
  double beta[FLUID_COLL_CROSS_NEWTON_MAX_SPECIES][4];
  double jac_p_all[FLUID_COLL_CROSS_NEWTON_MAX_SPECIES][4][4];
  double func = 0.0;
  *mag = 0.0;
  for (int s = 0; s < ns; ++s) {
    double(*jac_p)[4] = jac_p_all[s];
    func += up->state[s](
      &up->eos[s], &species[s], &var[nv * s], pvec[s], beta[s], jac ? jac_p : 0, jac ? jac_b[s] : 0,
      mag
    );
    for (int i = 0; i < 4; ++i) {
      res[nv * s + i] = pvec[s][i] - species[s].pvec0[i];
    }
    if (jac) {
      for (int i = 0; i < 4; ++i) {
        double *row = &jac[(nv * s + i) * ntot];
        for (int j = 0; j < ntot; ++j) {
          row[j] = 0.0;
        }
        for (int j = 0; j < 4; ++j) {
          row[nv * s + j] = jac_p[i][j];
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
          jac[(nv * s + i) * ntot + nv * s + j] += ds;
          jac[(nv * s + i) * ntot + nv * r + j] -= dr;
          jac[(nv * r + i) * ntot + nv * s + j] -= ds;
          jac[(nv * r + i) * ntot + nv * r + j] += dr;
        }
      }
    }
    func -= 0.5 * quad;
    *mag += 0.5 * fabs(quad);
  }
  if (jac) {
    for (int k = 0; k < ntot; ++k) {
      rhs[k] = -res[k];
    }
    for (int i = 0; i < 4; ++i) {
      double total = 0.0;
      for (int s = 0; s < ns; ++s) {
        total += pvec[s][i] - species[s].pvec0[i];
        for (int j = 0; j < 4; ++j) {
          jac[(nv * last + i) * ntot + nv * s + j] = jac_p_all[s][i][j];
        }
      }
      rhs[nv * last + i] = -total;
    }
  }
  return func;
}

// The species of the updater at the node states state, for the node solve.
GKYL_CU_DH static inline void
fluid_coll_cross_node_species_init(
  const struct gkyl_fluid_coll_cross *up, double state[][5],
  struct fluid_coll_cross_node_species *species
)
{
  for (int s = 0; s < up->num_species; ++s) {
    struct fluid_coll_cross_node_species *sp = &species[s];
    sp->mass = up->mass[s];
    sp->dens = state[s][0];
    sp->num_dens = state[s][0] / up->mass[s];
    sp->pvec0[0] = state[s][4];
    for (int i = 0; i < 3; ++i) {
      sp->pvec0[i + 1] = state[s][i + 1];
    }
    up->prim[s](&up->eos[s], state[s], sp);
    sp->ln_theta0 = log(sp->theta0);
  }
}

/**
 * Backward-Euler step of the momentum and energy exchange of the species of the updater at one
 * node,
 *
 *   P_s' - P_s = -dt sum_r L_sr (beta_s' - beta_r'),   P = [energy, momentum],
 *
 * with the pair matrices L_sr of the states species_rate (fluid_coll_cross_matrix_greene,
 * fluid_coll_cross_matrix_coulomb; the states before the step, or in a further iteration of the
 * step those a previous iteration predicted) and beta = [-W, u]/T after it. -beta is the gradient
 * of the entropy density with respect to P (at fixed density), so the equations are the
 * stationarity of a strictly concave function of the entropy gradients
 * (fluid_coll_cross_residual): the step has one solution and the entropy does not decrease. It is
 * solved by Newton's method in [u, ln(Theta)] of every species (at least one step) until the
 * residuals are below their tolerances or the step is at round-off; a step is halved until that
 * function increases. The new states are those of the solution, except for the species with the
 * largest energy, which takes the opposite of the changes of the others, so the total momentum
 * and energy are conserved to round-off.
 *
 * @param up Updater.
 * @param dt Time step.
 * @param coef Coefficient of each pair at the node (K or kappa).
 * @param species The species at the states before the step (fluid_coll_cross_node_species_init).
 * @param species_rate The species at the states of the pair matrices.
 * @param state States [D, S (3), tau] or [rho, M (3), E] of the species, updated in place.
 * @param temp_ratio On output, the temperature of each species before the step over that after.
 * @return Number of Newton steps.
 */
GKYL_CU_DH static inline int
fluid_coll_cross_node_solve_at(
  const struct gkyl_fluid_coll_cross *up, double dt, const double *coef,
  const struct fluid_coll_cross_node_species *species,
  const struct fluid_coll_cross_node_species *species_rate, double state[][5], double *temp_ratio
)
{
  int ns = up->num_species, nv = FLUID_COLL_CROSS_NUM_VAR, ntot = nv * ns;
  double tol[FLUID_COLL_CROSS_MAX_VAR];
  double var[FLUID_COLL_CROSS_MAX_VAR];
  for (int s = 0; s < ns; ++s) {
    const struct fluid_coll_cross_node_species *sp = &species[s];
    double mom_sq = 0.0;
    for (int i = 0; i < 3; ++i) {
      mom_sq += state[s][i + 1] * state[s][i + 1];
      var[nv * s + i] = sp->four_vel[i + 1];
    }
    var[nv * s + 3] = sp->ln_theta0;
    // Tolerances of the energy and of the momentum: the thermal energy density, and round-off.
    double tol_energy =
      FLUID_COLL_CROSS_TOL * sp->dens * sp->theta0 + 16.0 * DBL_EPSILON * state[s][4];
    double tol_mom = tol_energy / sp->vel_ref + 16.0 * DBL_EPSILON * sqrt(mom_sq);
    tol[nv * s] = tol_energy;
    for (int i = 0; i < 3; ++i) {
      tol[nv * s + i + 1] = tol_mom;
    }
  }

  // Pair matrices, of the states species_rate; the round-off of the exchange terms adds to the
  // tolerances.
  double lmat[FLUID_COLL_CROSS_NEWTON_MAX_PAIRS][4][4];
  for (int p = 0; p < up->num_pairs; ++p) {
    int s = up->pair[p][0], r = up->pair[p][1];
    up->matrix[p](coef[p], &species_rate[s], &species_rate[r], lmat[p]);
    double rtemp_s = 1.0 / (species[s].mass * species[s].theta0);
    double rtemp_r = 1.0 / (species[r].mass * species[r].theta0);
    for (int i = 0; i < 4; ++i) {
      double floor_row = 0.0;
      for (int k = 0; k < 4; ++k) {
        floor_row += fabs(lmat[p][i][k]) * (fabs(species[s].four_vel[k]) * rtemp_s +
                                            fabs(species[r].four_vel[k]) * rtemp_r);
      }
      floor_row *= 16.0 * DBL_EPSILON * dt;
      tol[nv * s + i] += floor_row;
      tol[nv * r + i] += floor_row;
    }
  }

  // The species with the largest energy closes the totals.
  int last = 0;
  for (int s = 1; s < ns; ++s) {
    last = species[s].pvec0[0] > species[last].pvec0[0] ? s : last;
  }

  // The residual, its Jacobian and the right-hand side of the Newton step at the iterate; a trial
  // step is evaluated with them, so an accepted step needs one evaluation.
  double pvec[FLUID_COLL_CROSS_NEWTON_MAX_SPECIES][4], res[FLUID_COLL_CROSS_MAX_VAR];
  double jac[FLUID_COLL_CROSS_MAX_VAR * FLUID_COLL_CROSS_MAX_VAR];
  double step[FLUID_COLL_CROSS_MAX_VAR];
  double jac_b[FLUID_COLL_CROSS_NEWTON_MAX_SPECIES][4][4], mag = 0.0;
  double func =
    fluid_coll_cross_residual(up, dt, species, lmat, var, pvec, res, jac, jac_b, last, step, &mag);
  int it = 0;
  for (it = 0; it < FLUID_COLL_CROSS_MAX_ITER; ++it) {
    int conv = 1;
    for (int k = 0; k < ntot; ++k) {
      conv = conv && fabs(res[k]) <= tol[k];
    }
    if (conv && it > 0) {
      break; // at least one step: an exchange below the tolerances is still taken
    }
    // Newton step, with the change of ln(Theta) of a step held to ln(4), and the rate at which
    // the function increases along it: res . d(theta), theta = -beta.
    fluid_coll_cross_linsolve(ntot, jac, step);
    double dln = 0.0, slope = 0.0, dvel = 0.0;
    for (int s = 0; s < ns; ++s) {
      dln = fmax(dln, fabs(step[nv * s + 3]));
      for (int i = 0; i < 3; ++i) {
        dvel = fmax(dvel, fabs(step[nv * s + i]) / species[s].vel_ref);
      }
      for (int i = 0; i < 4; ++i) {
        double dbeta = 0.0;
        for (int j = 0; j < 4; ++j) {
          dbeta += jac_b[s][i][j] * step[nv * s + j];
        }
        slope -= res[nv * s + i] * dbeta;
      }
    }
    if (dln <= 8.0 * DBL_EPSILON && dvel <= 8.0 * DBL_EPSILON) {
      break; // the step is at round-off of the unknowns
    }
    double lam = fmin(1.0, log(4.0) / fmax(dln, DBL_MIN));
    double var_new[FLUID_COLL_CROSS_MAX_VAR], res_new[FLUID_COLL_CROSS_MAX_VAR];
    double step_new[FLUID_COLL_CROSS_MAX_VAR];
    double pvec_new[FLUID_COLL_CROSS_NEWTON_MAX_SPECIES][4], func_new = func, mag_new = mag;
    int halve = 0;
    for (halve = 0; halve < FLUID_COLL_CROSS_MAX_HALVE; ++halve) {
      for (int k = 0; k < ntot; ++k) {
        var_new[k] = var[k] + lam * step[k];
      }
      func_new = fluid_coll_cross_residual(
        up, dt, species, lmat, var_new, pvec_new, res_new, jac, jac_b, last, step_new, &mag_new
      );
      if (func_new >= func + 1.0e-4 * lam * slope - 16.0 * DBL_EPSILON * (mag + mag_new)) {
        break;
      }
      lam *= 0.5;
    }
    if (halve == FLUID_COLL_CROSS_MAX_HALVE) {
      break; // at round-off: no step increases the function
    }
    func = func_new;
    mag = mag_new;
    for (int k = 0; k < ntot; ++k) {
      var[k] = var_new[k];
      res[k] = res_new[k];
      step[k] = step_new[k];
    }
    for (int s = 0; s < ns; ++s) {
      for (int i = 0; i < 4; ++i) {
        pvec[s][i] = pvec_new[s][i];
      }
    }
  }

  // New states: those of the solution, and the opposite of their changes for the species last.
  double sum[4] = {0.0, 0.0, 0.0, 0.0};
  for (int s = 0; s < ns; ++s) {
    temp_ratio[s] = exp(species[s].ln_theta0 - var[nv * s + 3]);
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

// The node solve with the pair matrices of the states before the step.
GKYL_CU_DH static inline int
fluid_coll_cross_node_solve(
  const struct gkyl_fluid_coll_cross *up, double dt, const double *coef, double state[][5],
  double *temp_ratio
)
{
  struct fluid_coll_cross_node_species species[FLUID_COLL_CROSS_NEWTON_MAX_SPECIES];
  fluid_coll_cross_node_species_init(up, state, species);
  return fluid_coll_cross_node_solve_at(up, dt, coef, species, species, state, temp_ratio);
}

// Newton step at the node q of the cell at the linear index loc (any pair models): the node values
// state[s] of the fluid states of the species (without the Jacobian), in place, with the pair
// matrices of the node values state_rate[s] (state itself for those of the states before the
// step: they are read before it); the temperature ratios of the species at the node are written.
// The updater must be the copy that lives where this runs (the device copy in a kernel).
GKYL_CU_DH static inline void
fluid_coll_cross_node_newton(
  const struct gkyl_fluid_coll_cross *up, double dt, long loc, int q, double state_rate[][5],
  double state[][5]
)
{
  double coef[FLUID_COLL_CROSS_NEWTON_MAX_PAIRS], ratio[FLUID_COLL_CROSS_NEWTON_MAX_SPECIES];
  for (int p = 0; p < up->num_pairs; ++p) {
    const double *coef_d = (const double *)gkyl_array_cfetch(up->coef[p], loc);
    coef[p] = coef_d[q];
  }
  struct fluid_coll_cross_node_species species[FLUID_COLL_CROSS_NEWTON_MAX_SPECIES];
  struct fluid_coll_cross_node_species species_rate[FLUID_COLL_CROSS_NEWTON_MAX_SPECIES];
  fluid_coll_cross_node_species_init(up, state, species);
  fluid_coll_cross_node_species_init(up, state_rate, species_rate);
  fluid_coll_cross_node_solve_at(up, dt, coef, species, species_rate, state, ratio);
  for (int s = 0; s < up->num_species; ++s) {
    double *ratio_d = (double *)gkyl_array_fetch(up->temp_ratio[s], loc);
    ratio_d[q] = ratio[s];
  }
}

// Node values of the fluid states of the species of one cell, without the Jacobian.
GKYL_CU_DH static inline void
fluid_coll_cross_cell_nodal(
  const struct gkyl_fluid_coll_cross *up, const double *jacob, const double *const fluid[],
  double nodal[FLUID_COLL_CROSS_NEWTON_MAX_SPECIES][5][FLUID_COLL_CROSS_MAX_NODES]
)
{
  int nn = up->num_nodes;
  for (int s = 0; s < up->num_species; ++s) {
    for (int c = 0; c < 5; ++c) {
      up->conf_to_nodal(&fluid[s][c * nn], nodal[s][c]);
      for (int q = 0; q < nn; ++q) {
        nodal[s][c][q] *= 1.0 / jacob[q];
      }
    }
  }
}

// Newton step of the cell at the linear index loc (any pair models): the fluid states of the
// species times the Jacobian jacob (expansions), in place, and the temperature ratios of the
// species at its nodes. The pair matrices are those of the states fluid_rate (times the
// Jacobian). The updater must be the copy that lives where this runs.
GKYL_CU_DH static inline void
fluid_coll_cross_advance_cell_newton_at(
  const struct gkyl_fluid_coll_cross *up, double dt, const double *jacob,
  const double *const fluid_rate[], double *const fluid[], long loc
)
{
  int nn = up->num_nodes, ns = up->num_species;
  double nodal[FLUID_COLL_CROSS_NEWTON_MAX_SPECIES][5][FLUID_COLL_CROSS_MAX_NODES];
  double nodal_rate[FLUID_COLL_CROSS_NEWTON_MAX_SPECIES][5][FLUID_COLL_CROSS_MAX_NODES];
  double incr[FLUID_COLL_CROSS_NEWTON_MAX_SPECIES][4][FLUID_COLL_CROSS_MAX_NODES];
  fluid_coll_cross_cell_nodal(up, jacob, (const double *const *)fluid, nodal);
  fluid_coll_cross_cell_nodal(up, jacob, fluid_rate, nodal_rate);
  for (int q = 0; q < nn; ++q) {
    double state[FLUID_COLL_CROSS_NEWTON_MAX_SPECIES][5];
    double state_rate[FLUID_COLL_CROSS_NEWTON_MAX_SPECIES][5];
    for (int s = 0; s < ns; ++s) {
      for (int c = 0; c < 5; ++c) {
        state[s][c] = nodal[s][c][q];
        state_rate[s][c] = nodal_rate[s][c][q];
      }
    }
    fluid_coll_cross_node_newton(up, dt, loc, q, state_rate, state);
    for (int s = 0; s < ns; ++s) {
      for (int c = 0; c < 4; ++c) {
        incr[s][c][q] = jacob[q] * (state[s][c + 1] - nodal[s][c + 1][q]);
      }
    }
  }
  for (int s = 0; s < ns; ++s) {
    for (int c = 0; c < 4; ++c) {
      double incr_modal[FLUID_COLL_CROSS_MAX_NODES];
      up->conf_to_modal(incr[s][c], incr_modal);
      for (int i = 0; i < nn; ++i) {
        fluid[s][(c + 1) * nn + i] += incr_modal[i];
      }
    }
  }
}

// The same with the pair matrices of the states before the step.
GKYL_CU_DH static inline void
fluid_coll_cross_advance_cell_newton(
  const struct gkyl_fluid_coll_cross *up, double dt, const double *jacob, double *const fluid[],
  long loc
)
{
  fluid_coll_cross_advance_cell_newton_at(up, dt, jacob, (const double *const *)fluid, fluid, loc);
}

// Solves of the equations of the linear step. The matrix of num species has the diagonal diag[a]
// plus the sum of the off[a][b] over b, and the entries -off[a][b] (symmetric, non-negative: a
// positive diagonal plus the Laplacian of the collisions). Each of the num_rhs right-hand sides
// rhs[c] is overwritten by its solution. In closed form the inverse is the matrix of cofactors
// over the determinant, both sums of products of the diag and off (the spanning forests of the
// collisions): no difference is taken, so there is no cancellation at any dt, and every solution
// is a weighted mean of the rhs[c][b] / diag[b] with non-negative weights that sum to one.

// Two species: det = d0 d1 + k (d0 + d1).
GKYL_CU_DH static inline void
fluid_coll_cross_greene_solve_2(
  int num, const double *diag, const double (*off)[GKYL_MAX_SPECIES], int num_rhs,
  double (*rhs)[GKYL_MAX_SPECIES]
)
{
  double d0 = diag[0], d1 = diag[1], k01 = off[0][1];
  double rdet = 1.0 / (d0 * d1 + k01 * (d0 + d1));
  for (int c = 0; c < num_rhs; ++c) {
    double b0 = rhs[c][0], b1 = rhs[c][1];
    rhs[c][0] = rdet * ((d1 + k01) * b0 + k01 * b1);
    rhs[c][1] = rdet * (k01 * b0 + (d0 + k01) * b1);
  }
}

// Three species: with s = k01 k02 + k01 k12 + k02 k12, the cofactors are
//   c00 = d1 d2 + d1 (k02 + k12) + d2 (k01 + k12) + s,   c01 = k01 d2 + s,
// and their permutations, and det = c00 d0 + c01 d1 + c02 d2.
GKYL_CU_DH static inline void
fluid_coll_cross_greene_solve_3(
  int num, const double *diag, const double (*off)[GKYL_MAX_SPECIES], int num_rhs,
  double (*rhs)[GKYL_MAX_SPECIES]
)
{
  double d0 = diag[0], d1 = diag[1], d2 = diag[2];
  double k01 = off[0][1], k02 = off[0][2], k12 = off[1][2];
  double pair_sum = k01 * k02 + k01 * k12 + k02 * k12;
  double c00 = d1 * d2 + d1 * (k02 + k12) + d2 * (k01 + k12) + pair_sum;
  double c11 = d0 * d2 + d0 * (k02 + k12) + d2 * (k01 + k02) + pair_sum;
  double c22 = d0 * d1 + d0 * (k01 + k12) + d1 * (k01 + k02) + pair_sum;
  double c01 = k01 * d2 + pair_sum;
  double c02 = k02 * d1 + pair_sum;
  double c12 = k12 * d0 + pair_sum;
  double rdet = 1.0 / (c00 * d0 + c01 * d1 + c02 * d2);
  for (int c = 0; c < num_rhs; ++c) {
    double b0 = rhs[c][0], b1 = rhs[c][1], b2 = rhs[c][2];
    rhs[c][0] = rdet * (c00 * b0 + c01 * b1 + c02 * b2);
    rhs[c][1] = rdet * (c01 * b0 + c11 * b1 + c12 * b2);
    rhs[c][2] = rdet * (c02 * b0 + c12 * b1 + c22 * b2);
  }
}

// Four species or more: elimination without subtraction. Eliminating the species k from the
// equations of the others leaves a system of the same form (a positive diagonal plus the
// Laplacian of non-negative couplings), with
//   diag_i += f_ik diag_k,   off_ij += f_ik off_kj,   rhs_i += f_ik rhs_k,   f_ik = off_ik / p_k,
// and the pivot p_k = diag_k + sum_{j > k} off_kj: sums and products of non-negative terms only
// (an LU factorization of the matrix takes its pivots as differences, which lose the diagonal
// where the couplings are large).
GKYL_CU_DH static inline void
fluid_coll_cross_greene_solve_factor(
  int num, const double *diag, const double (*off)[GKYL_MAX_SPECIES], int num_rhs,
  double (*rhs)[GKYL_MAX_SPECIES]
)
{
  double dg[GKYL_MAX_SPECIES], piv[GKYL_MAX_SPECIES];
  double cpl[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES], fac[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES];
  for (int a = 0; a < num; ++a) {
    dg[a] = diag[a];
    for (int b = 0; b < num; ++b) {
      cpl[a][b] = off[a][b];
    }
  }
  for (int k = 0; k < num; ++k) {
    piv[k] = dg[k];
    for (int j = k + 1; j < num; ++j) {
      piv[k] += cpl[k][j];
    }
    for (int i = k + 1; i < num; ++i) {
      fac[i][k] = cpl[i][k] / piv[k];
      dg[i] += fac[i][k] * dg[k];
      for (int j = k + 1; j < num; ++j) {
        cpl[i][j] += j != i ? fac[i][k] * cpl[k][j] : 0.0;
      }
    }
  }
  for (int c = 0; c < num_rhs; ++c) {
    for (int k = 0; k < num; ++k) {
      for (int i = k + 1; i < num; ++i) {
        rhs[c][i] += fac[i][k] * rhs[c][k];
      }
    }
    for (int k = num - 1; k >= 0; --k) {
      for (int j = k + 1; j < num; ++j) {
        rhs[c][k] += cpl[k][j] * rhs[c][j];
      }
      rhs[c][k] /= piv[k];
    }
  }
}

// The solve of the linear step of the given number of species.
GKYL_CU_DH static inline fluid_coll_cross_greene_solve_t
fluid_coll_cross_greene_solve(int num)
{
  return num == 2 ? fluid_coll_cross_greene_solve_2 :
         num == 3 ? fluid_coll_cross_greene_solve_3 :
                    fluid_coll_cross_greene_solve_factor;
}

// Linear step of the cell at the linear index loc, for Newtonian species that all collide through
// the Greene closure: the backward-Euler step with the exchange coefficients K_sr of the state
// before the step,
//
//   rho_s (u_s' - u_s) = dt sum_r K_sr (u_r' - u_s')
//   (3/2) n_s (T_s' - T_s) = dt sum_r K_sr [3 (T_r' - T_s') + m_r |u_r' - u_s'|^2] / (m_s + m_r)
//                            + rho_s |u_s' - u_s|^2 / 2,
//
// which is linear in the flows and then in the temperatures: each flow after the step is a
// weighted average of the flows before it, and each temperature a weighted average of the
// temperatures before it plus a non-negative heating. Each pair has one coefficient (the array of
// its first species), so both matrices are symmetric (solved by up->greene_solve). The fluid
// states [rho, M (3), E] times the Jacobian jacob (expansions) are updated in place, from the
// node values [n, u (3), vtsq] of the species; the temperature ratios are written. The updater
// must be the copy that lives where this runs (the device copy in a kernel).
GKYL_CU_DH static inline void
fluid_coll_cross_advance_cell_greene(
  const struct gkyl_fluid_coll_cross *up, double dt, const double *jacob, double *const fluid[],
  long loc
)
{
  int num_nodes = up->num_nodes;
  int num_species = up->num_species;

  const double *prim_d[GKYL_MAX_SPECIES];
  for (int s = 0; s < num_species; ++s) {
    prim_d[s] = (const double *)gkyl_array_cfetch(up->prim_nodal[s], loc);
  }
  const double *coef_d[FLUID_COLL_CROSS_MAX_PAIRS];
  for (int p = 0; p < up->num_pairs; ++p) {
    coef_d[p] = (const double *)gkyl_array_cfetch(up->coef[p], loc);
  }

  // increments of [M (3), E] of every species at the nodes
  double incr[GKYL_MAX_SPECIES][4][FLUID_COLL_CROSS_MAX_NODES];
  for (int q = 0; q < num_nodes; ++q) {
    double diag[GKYL_MAX_SPECIES], off[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES];
    double dens[GKYL_MAX_SPECIES], rho[GKYL_MAX_SPECIES], temp[GKYL_MAX_SPECIES];
    double flow[3][GKYL_MAX_SPECIES], flow_new[3][GKYL_MAX_SPECIES];

    // flows: (rho_s + dt sum_r K_sr) u_s' - dt sum_r K_sr u_r' = rho_s u_s
    for (int s = 0; s < num_species; ++s) {
      dens[s] = prim_d[s][q];
      rho[s] = up->mass[s] * dens[s];
      temp[s] = up->mass[s] * prim_d[s][4 * num_nodes + q];
      diag[s] = rho[s];
      for (int k = 0; k < 3; ++k) {
        flow[k][s] = prim_d[s][(1 + k) * num_nodes + q];
        flow_new[k][s] = rho[s] * flow[k][s];
      }
      for (int r = 0; r < num_species; ++r) {
        off[s][r] = 0.0;
      }
    }
    for (int p = 0; p < up->num_pairs; ++p) {
      int a = up->pair[p][0], b = up->pair[p][1];
      double rate = dt * coef_d[p][q];
      off[a][b] = rate;
      off[b][a] = rate;
    }
    up->greene_solve(num_species, diag, off, 3, flow_new);

    // temperatures, with (3/2) n_s and 3 K_sr / (m_s + m_r): the kinetic energy the step of each
    // species gives up, rho |du|^2 / 2, and the frictional heating of each pair at the flows
    // after the step, on the right-hand side
    double temp_new[1][GKYL_MAX_SPECIES], kin_incr[GKYL_MAX_SPECIES];
    for (int s = 0; s < num_species; ++s) {
      double step_sq = 0.0;
      kin_incr[s] = 0.0;
      for (int k = 0; k < 3; ++k) {
        double step = flow_new[k][s] - flow[k][s];
        step_sq += step * step;
        kin_incr[s] += rho[s] * step * (flow[k][s] + 0.5 * step);
        incr[s][k][q] = jacob[q] * rho[s] * step;
      }
      diag[s] = 1.5 * dens[s];
      temp_new[0][s] = 1.5 * dens[s] * temp[s] + 0.5 * rho[s] * step_sq;
    }
    for (int p = 0; p < up->num_pairs; ++p) {
      int a = up->pair[p][0], b = up->pair[p][1];
      double rate = dt * coef_d[p][q] / (up->mass[a] + up->mass[b]);
      double du_sq = 0.0;
      for (int k = 0; k < 3; ++k) {
        double du = flow_new[k][b] - flow_new[k][a];
        du_sq += du * du;
      }
      off[a][b] = 3.0 * rate;
      off[b][a] = 3.0 * rate;
      temp_new[0][a] += rate * up->mass[b] * du_sq;
      temp_new[0][b] += rate * up->mass[a] * du_sq;
    }
    up->greene_solve(num_species, diag, off, 1, temp_new);

    for (int s = 0; s < num_species; ++s) {
      double *temp_ratio_d = (double *)gkyl_array_fetch(up->temp_ratio[s], loc);
      incr[s][3][q] = jacob[q] * (kin_incr[s] + 1.5 * dens[s] * (temp_new[0][s] - temp[s]));
      temp_ratio_d[q] = temp[s] / temp_new[0][s];
    }
  }

  for (int s = 0; s < num_species; ++s) {
    for (int c = 0; c < 4; ++c) {
      double incr_modal[FLUID_COLL_CROSS_MAX_NODES];
      up->conf_to_modal(incr[s][c], incr_modal);
      for (int i = 0; i < num_nodes; ++i) {
        fluid[s][(1 + c) * num_nodes + i] += incr_modal[i];
      }
    }
  }
}

// Momentum and energy the species of the linear step gained from each of their partners in a step
// over dt, in the cell at the linear index loc, from the node values prim = [n, u (3), vtsq] of
// the species after the step and the exchange coefficients of the step: for each species four
// values per partner, the cell averages of jacob times the momentum (3) and the energy gained
// (see gkyl_fluid_coll_cross_transfer). The updater must be the copy that lives where this runs.
GKYL_CU_DH static inline void
fluid_coll_cross_transfer_cell(
  const struct gkyl_fluid_coll_cross *up, double dt, const double *jacob,
  const double *const prim[], double *const transfer[], long loc
)
{
  int num_nodes = up->num_nodes;
  for (int s = 0; s < up->num_species; ++s) {
    for (int c = 0; c < 4 * up->num_partners[s]; ++c) {
      transfer[s][c] = 0.0;
    }
    for (int i = 0; i < up->num_partners[s]; ++i) {
      int r = up->partner[s][i];
      const double *coef_d =
        (const double *)gkyl_array_cfetch(up->coef[up->partner_pair[s][i]], loc);
      double rmass_sum = 1.0 / (up->mass[s] + up->mass[r]);
      for (int q = 0; q < num_nodes; ++q) {
        double rate = dt * coef_d[q];
        double node_wgt = jacob[q] / num_nodes;
        double work = 0.0, du_sq = 0.0;
        for (int k = 0; k < 3; ++k) {
          double flow = prim[s][(1 + k) * num_nodes + q];
          double du = prim[r][(1 + k) * num_nodes + q] - flow;
          work += du * flow;
          du_sq += du * du;
          transfer[s][4 * i + k] += node_wgt * rate * du;
        }
        double dtemp =
          up->mass[r] * prim[r][4 * num_nodes + q] - up->mass[s] * prim[s][4 * num_nodes + q];
        transfer[s][4 * i + 3] +=
          node_wgt * rate * (work + (3.0 * dtemp + up->mass[r] * du_sq) * rmass_sum);
      }
    }
  }
}

// The same from the averages of the source solve of the fluid-EM coupling, 5 values per node, node
// after node (see gkyl_fluid_coll_cross_transfer_avg).
GKYL_CU_DH static inline void
fluid_coll_cross_transfer_avg_cell(
  const struct gkyl_fluid_coll_cross *up, double dt, const double *jacob,
  const double *const prim[], const double *const avg[], double *const transfer[], long loc
)
{
  int num_nodes = up->num_nodes;
  for (int s = 0; s < up->num_species; ++s) {
    for (int c = 0; c < 4 * up->num_partners[s]; ++c) {
      transfer[s][c] = 0.0;
    }
    for (int i = 0; i < up->num_partners[s]; ++i) {
      int r = up->partner[s][i];
      const double *coef_d =
        (const double *)gkyl_array_cfetch(up->coef[up->partner_pair[s][i]], loc);
      double rmass_sum = 1.0 / (up->mass[s] + up->mass[r]);
      for (int q = 0; q < num_nodes; ++q) {
        const double *avg_s = &avg[s][5 * q], *avg_r = &avg[r][5 * q];
        double rate = dt * coef_d[q] * jacob[q] / num_nodes;
        double work = 0.0, du_sq = 0.0;
        for (int k = 0; k < 3; ++k) {
          double du = avg_r[k] - avg_s[k];
          work += du * avg_s[k];
          du_sq += du * du;
          transfer[s][4 * i + k] += rate * du;
        }
        // 3 (Tbar_r - Tbar_s)
        double dtemp = 2.0 * (avg_r[4] / prim[r][q] - avg_s[4] / prim[s][q]);
        transfer[s][4 * i + 3] +=
          rate *
          (work - avg_s[3] + (dtemp + up->mass[r] * (du_sq + avg_s[3] + avg_r[3])) * rmass_sum);
      }
    }
  }
}

// The exchange of the species of one cell with their partners at their states fluid (expansions
// times the Jacobian jacob): at each node the gains per unit time [R^0, R]_s =
// -sum_r L_sr (beta_s - beta_r) with the pair matrices and beta of the node states, written as the
// expansions (without the Jacobian) of [R (3), R^0, Q], Q = R^0 - v . R with v = u/W the
// three-velocity of the species. A pair whose two species do not both have a positive density and
// temperature at a node exchanges nothing there. exch[s] NULL: not written.
GKYL_CU_DH static inline void
fluid_coll_cross_exchange_cell(
  const struct gkyl_fluid_coll_cross *up, const double *jacob, const double *const fluid[],
  double *const exch[], long loc
)
{
  int nn = up->num_nodes;
  double nodal[GKYL_MAX_SPECIES][5][FLUID_COLL_CROSS_MAX_NODES];
  for (int s = 0; s < up->num_species; ++s) {
    for (int c = 0; c < 5; ++c) {
      up->conf_to_nodal(&fluid[s][c * nn], nodal[s][c]);
      for (int q = 0; q < nn; ++q) {
        nodal[s][c][q] *= 1.0 / jacob[q];
      }
    }
  }
  double out[GKYL_MAX_SPECIES][5][FLUID_COLL_CROSS_MAX_NODES];
  for (int q = 0; q < nn; ++q) {
    double state[GKYL_MAX_SPECIES][5], gain[GKYL_MAX_SPECIES][4];
    struct fluid_coll_cross_node_species species[GKYL_MAX_SPECIES];
    for (int s = 0; s < up->num_species; ++s) {
      for (int c = 0; c < 5; ++c) {
        state[s][c] = nodal[s][c][q];
      }
      for (int c = 0; c < 4; ++c) {
        gain[s][c] = 0.0;
      }
    }
    fluid_coll_cross_node_species_init(up, state, species);
    for (int p = 0; p < up->num_pairs; ++p) {
      const struct fluid_coll_cross_node_species *sa = &species[up->pair[p][0]];
      const struct fluid_coll_cross_node_species *sb = &species[up->pair[p][1]];
      if (!(sa->dens > 0.0 && sb->dens > 0.0 && sa->theta0 > 0.0 && sb->theta0 > 0.0)) {
        continue;
      }
      const double *coef_d = (const double *)gkyl_array_cfetch(up->coef[p], loc);
      double lmat[4][4];
      up->matrix[p](coef_d[q], sa, sb, lmat);
      // beta_a - beta_b, beta = [-W, u]/(m Theta)
      const double rtemp_a = 1.0 / (sa->mass * sa->theta0), rtemp_b = 1.0 / (sb->mass * sb->theta0);
      double dbeta[4];
      dbeta[0] = -sa->four_vel[0] * rtemp_a + sb->four_vel[0] * rtemp_b;
      for (int i = 1; i < 4; ++i) {
        dbeta[i] = sa->four_vel[i] * rtemp_a - sb->four_vel[i] * rtemp_b;
      }
      for (int i = 0; i < 4; ++i) {
        double f = 0.0;
        for (int j = 0; j < 4; ++j) {
          f -= lmat[i][j] * dbeta[j];
        }
        gain[up->pair[p][0]][i] += f;
        gain[up->pair[p][1]][i] -= f;
      }
    }
    for (int s = 0; s < up->num_species; ++s) {
      double heat = gain[s][0];
      for (int i = 0; i < 3; ++i) {
        out[s][i][q] = gain[s][i + 1];
        heat -= species[s].four_vel[i + 1] / species[s].four_vel[0] * gain[s][i + 1];
      }
      out[s][3][q] = gain[s][0];
      out[s][4][q] = heat;
    }
  }
  for (int s = 0; s < up->num_species; ++s) {
    for (int c = 0; exch[s] && c < 5; ++c) {
      up->conf_to_modal(out[s][c], &exch[s][c * nn]);
    }
  }
}

// The linear step in a further iteration of the step: it has no pair matrices, and reads its
// exchange coefficients and node values from the arrays of the species as they are.
GKYL_CU_DH static inline void
fluid_coll_cross_advance_cell_greene_at(
  const struct gkyl_fluid_coll_cross *up, double dt, const double *jacob,
  const double *const fluid_rate[], double *const fluid[], long loc
)
{
  fluid_coll_cross_advance_cell_greene(up, dt, jacob, fluid, loc);
}
