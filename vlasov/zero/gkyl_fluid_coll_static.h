#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_range.h>
#include <gkyl_util.h>

// Object type
typedef struct gkyl_fluid_coll_static gkyl_fluid_coll_static;

// Number of values per node of the coefficients (gkyl_fluid_coll_static_coefs) and of the time
// averages of a species (gkyl_fluid_coll_static_transfer).
#define GKYL_FLUID_COLL_STATIC_NUM_COEF 11
#define GKYL_FLUID_COLL_STATIC_NUM_AVG 5

// Input packaged as a struct
struct gkyl_fluid_coll_static_inp {
  const struct gkyl_basis *conf_basis; // Configuration-space basis functions (p=1).
  double mass; // Mass of the species.
  int num_partners; // Number of static species it collides with.
  double partner_mass[GKYL_MAX_SPECIES]; // Their masses.
  // The arrays below are acquired at the creation of the updater, which reads their current
  // values in every call; they must live where the updater does.
  const struct gkyl_array *prim; // Node values [n, u (3), vtsq] of the species.
  // Node values [n, u (3), vtsq] of each static species.
  const struct gkyl_array *partner_prim[GKYL_MAX_SPECIES];
  // Node values of the exchange coefficient K of the species with each static species.
  const struct gkyl_array *coef[GKYL_MAX_SPECIES];
  bool use_gpu; // bool to determine if on GPU.
};

/**
 * Create an updater for the collisions of a Newtonian species with a fluid state [rho, M (3), E]
 * (three degrees of freedom: an Euler fluid, the fluid aspect of a PKPM species) with static
 * species n, whose flows u_n and temperatures T_n do not change, at the 2^cdim interior
 * Gauss-Legendre nodes of configuration space. With the Greene closure and the exchange
 * coefficients K_n the species gains from the static species n
 *
 *   R_n = K_n (u_n - u),   Q_n = u . R_n + K_n [3 (T_n - T) + m_n |u_n - u|^2] / (m + m_n),
 *
 * which is, summed over n, a friction and a relaxation of the internal energy e = (3/2) n T,
 *
 *   dM/dt = -nu M + V,            nu = sum_n K_n / rho,   V = sum_n K_n u_n,
 *   de/dt = -lam e + C + P,       lam = sum_n 2 K_n / ((m + m_n) n),
 *                                 C = sum_n 3 K_n T_n / (m + m_n),
 *   P = W_0 |u - u_c|^2 + sum_n W_n |u_n - u_c|^2,   W_n = K_n m_n / (m + m_n),
 *
 * with W_0 = sum_n W_n and u_c = sum_n W_n u_n / W_0 the centre of the static flows (P is the
 * share of the frictional heating the species keeps; about u_c it is a sum of squares, with no
 * difference of large terms where the species drifts with the static ones). What the species
 * gains leaves the static species, whose states are a reservoir.
 *
 * @param inp Input parameters defined in gkyl_fluid_coll_static_inp struct.
 * @return New updater pointer.
 */
struct gkyl_fluid_coll_static *gkyl_fluid_coll_static_inew(
  const struct gkyl_fluid_coll_static_inp *inp
);

/**
 * The coefficients of the friction and of the relaxation of the internal energy at the nodes,
 * from the exchange coefficients and the node values held by the updater: 11 values per node,
 * node after node,
 *
 *   [nu, V (3), lam, C, W_0, u_c (3), sum_n W_n |u_n - u_c|^2],
 *
 * the input of the source solve with collisions with static species
 * (gkyl_dg_calc_fluid_em_coupling) and of gkyl_fluid_coll_static_rhs.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param fric Output: the coefficients (11 values per node).
 */
void gkyl_fluid_coll_static_coefs(
  const struct gkyl_fluid_coll_static *up, const struct gkyl_range *conf_range,
  struct gkyl_array *fric
);

/**
 * The collisions as an explicit source: the friction -nu M + V and the energy source
 * u . (-nu M + V) - lam e + C + P at the node values of the species held by the updater, as
 * p=1 expansions added to the right-hand side of the fluid state [rho, M (3), E], and the
 * largest of nu and lam over the nodes of each cell added to the rate of the step bound.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param jacob Jacobian of the grid that the right-hand side carries, at the nodes of each cell
 *   (the source at a node times the Jacobian there); NULL: none (the right-hand side of the
 *   physical state).
 * @param fric The coefficients (gkyl_fluid_coll_static_coefs).
 * @param state Output: the 5 values per node [u (3), 0, e] of the species, node after node,
 *   the input of gkyl_fluid_coll_static_transfer for the gains per unit time.
 * @param cflrate Rate of the step bound of the species, incremented.
 * @param rhs Right-hand side of the fluid state (p=1 expansions), incremented.
 */
void gkyl_fluid_coll_static_rhs(
  const struct gkyl_fluid_coll_static *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *jacob, const struct gkyl_array *fric, struct gkyl_array *state,
  struct gkyl_array *cflrate, struct gkyl_array *rhs
);

/**
 * The momentum and energy the species gained from each static species over dt, from the time
 * averages of its flow and internal energy over that time, the 5 values per node
 * avg = [ubar (3), var, ebar] (var the time average of |u - ubar|^2): from the static species n
 *
 *   dt K_n (u_n - ubar)  and
 *   dt K_n {(u_n - ubar) . ubar - var + [3 (T_n - Tbar) + m_n (|u_n - ubar|^2 + var)] / (m + m_n)},
 *
 * with Tbar = (2/3) ebar / n: the Greene exchange at the averages, with the variance of the flow
 * in the work of the friction and in the frictional heating. With the averages of the source
 * solve (gkyl_dg_calc_fluid_em_coupling) the gains from all static species sum, node by node, to
 * the change of the momentum by the friction and to the change of the energy less the work of
 * the other forces; with avg = [u (3), 0, e] and dt = 1 they are the gains per unit time
 * (gkyl_fluid_coll_static_rhs).
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param dt Time the averages are taken over.
 * @param jacob Jacobian of the grid at the nodes of each cell.
 * @param avg The time averages (5 values per node, node after node).
 * @param transfer Output: four components for each static species (in their order in the
 *   input), the cell averages of the Jacobian times the momentum (3) and the energy gained.
 */
void gkyl_fluid_coll_static_transfer(
  const struct gkyl_fluid_coll_static *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *jacob, const struct gkyl_array *avg, struct gkyl_array *transfer
);

/**
 * Delete updater.
 *
 * @param up Updater to delete.
 */
void gkyl_fluid_coll_static_release(struct gkyl_fluid_coll_static *up);
