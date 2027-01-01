// Private header: not for direct use
#pragma once

#include <assert.h>
#include <math.h>
#include <string.h>

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_dg_array_mask_priv.h>
#include <gkyl_dg_fluid_limiter.h>
#include <gkyl_euler_kernels.h>
#include <gkyl_fluid_limiter_kernels.h>
#include <gkyl_gauss_quad_data.h>
#include <gkyl_gr_metric_point.h>
#include <gkyl_iso_euler_kernels.h>
#include <gkyl_mhd_kernels.h>
#include <gkyl_range.h>
#include <gkyl_sr_euler_kernels.h>
#include <gkyl_sr_ultra_rel_euler_kernels.h>
#include <gkyl_ten_moment_kernels.h>
#include <gkyl_util.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_euler.h>
#include <gkyl_wv_gr_euler.h>
#include <gkyl_wv_gr_ultra_rel_euler.h>
#include <gkyl_wv_iso_euler.h>
#include <gkyl_wv_mhd.h>
#include <gkyl_wv_sr_euler_priv.h>
#include <gkyl_wv_sr_mhd_priv.h>
#include <gkyl_wv_sr_ultra_rel_euler.h>
#include <gkyl_wv_sr_ultra_rel_euler_priv.h>
#include <gkyl_wv_ten_moment.h>

// Largest number of equations of a system (ten-moment).
#define DG_FLUID_LIMITER_MAX_NEQ 10
// Largest number of coefficients of the state of a cell (10 equations, 8 basis functions in 3x).
#define DG_FLUID_LIMITER_MAX_NCOMP 80
// Largest number of nodes of a cell.
#define DG_FLUID_LIMITER_MAX_NNODE 8
// Largest number of points of the positivity limiter in a cell (in 3x, 8 nodes of the cell and 4 of
// each of its 6 faces).
#define DG_FLUID_LIMITER_MAX_NPOINT 32

// Systems of the limiters: the state in an orthonormal frame, where that of a general relativistic
// gas is that of the special relativistic one. The eigensystem of the first three has one parameter
// (the adiabatic index, or the thermal speed of isothermal Euler), that of SR Euler the equation of
// state, those of MHD the parameters of gkyl_mhd_inp or gkyl_sr_mhd_inp (the divergence scheme, with
// the adiabatic index or the equation of state), and that of the ten-moment system none. The vectors (one, or
// two for MHD) start at the components 1 + 4 v, and the other components are scalars
// (dg_fluid_limiter_is_scalar). The second moment of the ten-moment system is a tensor, which only
// a frame of the coordinate axes at every node (no chart) maps as its six components: the system
// takes them as scalars and has no chart.
enum dg_fluid_limiter_system {
  DG_FLUID_LIMITER_EULER = 0, // [rho, M, E]
  DG_FLUID_LIMITER_ISO_EULER, // [rho, M]
  DG_FLUID_LIMITER_ULTRA_REL, // [E, S]
  DG_FLUID_LIMITER_NUM_PARAM,
  DG_FLUID_LIMITER_SR_EULER = DG_FLUID_LIMITER_NUM_PARAM, // [D, S, tau]
  DG_FLUID_LIMITER_MHD, // [rho, M, E, B, psi]
  DG_FLUID_LIMITER_SR_MHD, // [D, S, tau, B, psi]
  DG_FLUID_LIMITER_TEN_MOMENT, // [rho, M, P_xx, P_xy, P_xz, P_yy, P_yz, P_zz]
  DG_FLUID_LIMITER_NUM_SYSTEM
};

// Physical state from the evolved state of a cell, and the change of the evolved state from that of
// the physical state, each for a scalar and for the momentum (the arrays of the geometry are those
// of struct dg_fluid_limiter_geom).
typedef void (*dg_fluid_limiter_phys_scalar_t)(
  const double *rjac, double avg_fac, const double *fluid, double *GKYL_RESTRICT phys
);
typedef void (*dg_fluid_limiter_phys_vector_t)(
  const double *leg, const double *avg_mat, const double *fluid, double *GKYL_RESTRICT phys
);
typedef void (*dg_fluid_limiter_change_scalar_t)(
  const double *jac, double avg_fac, const double *dphys, double *GKYL_RESTRICT fluid
);
typedef void (*dg_fluid_limiter_change_vector_t)(
  const double *coleg, const double *avg_mat, const double *dphys, double *GKYL_RESTRICT fluid
);

// Values of a component of the evolved state at the points of the positivity limiter, times
// 2^(cdim/2).
typedef void (*dg_fluid_limiter_point_vals_t)(const double *fluid, double *GKYL_RESTRICT vals);

// Positivity limiter of a cell for the system and the dimensions of the updater.
typedef void (*dg_fluid_limiter_positivity_t)(
  const struct gkyl_dg_fluid_limiter *up, const struct gkyl_range *range, const int *idx,
  struct gkyl_array *fluid, double *count
);

// Characteristic limiter of the cell q_c in one direction, from the cell averages of its neighbors
// q_l and q_r, with the parameter or the equation of state of the updater: a wrapper of one
// generated kernel (dg_fluid_limiter_param_kernels, dg_fluid_limiter_eos_kernels). The wrappers keep
// the argument types of the kernels (a double and five pointers). nvlink bounds an indirect device
// call by every address-taken device function of the same PTX prototype, and a register-capped
// kernel family (MOM_MAX_REGS in the top-level Makefile) must not reach the large kernels of this
// one: other prototypes, such as a pointer and an int first, match the indirect calls of the moment
// kernels.
typedef void (*dg_fluid_limiter_dir_t)(
  double limiter_fac, const struct gkyl_dg_fluid_limiter *up,
  const struct gkyl_wave_cell_geom *geom, double *q_l, double *q_c, double *q_r
);

// Kernels by cdim (polynomial order 1).
GKYL_CU_D static const dg_fluid_limiter_phys_scalar_t dg_fluid_limiter_phys_scalar_kernels[3] = {
  fluid_limiter_phys_scalar_1x_ser_p1, fluid_limiter_phys_scalar_2x_ser_p1,
  fluid_limiter_phys_scalar_3x_ser_p1
};
GKYL_CU_D static const dg_fluid_limiter_phys_vector_t dg_fluid_limiter_phys_vector_kernels[3] = {
  fluid_limiter_phys_vector_1x_ser_p1, fluid_limiter_phys_vector_2x_ser_p1,
  fluid_limiter_phys_vector_3x_ser_p1
};
GKYL_CU_D static const dg_fluid_limiter_change_scalar_t dg_fluid_limiter_change_scalar_kernels[3] =
  {fluid_limiter_change_scalar_1x_ser_p1, fluid_limiter_change_scalar_2x_ser_p1,
   fluid_limiter_change_scalar_3x_ser_p1};
GKYL_CU_D static const dg_fluid_limiter_change_vector_t dg_fluid_limiter_change_vector_kernels[3] =
  {fluid_limiter_change_vector_1x_ser_p1, fluid_limiter_change_vector_2x_ser_p1,
   fluid_limiter_change_vector_3x_ser_p1};

GKYL_CU_D static const dg_fluid_limiter_point_vals_t dg_fluid_limiter_vertices_kernels[3] = {
  fluid_limiter_vertices_1x_ser_p1, fluid_limiter_vertices_2x_ser_p1,
  fluid_limiter_vertices_3x_ser_p1
};
GKYL_CU_D static const dg_fluid_limiter_point_vals_t dg_fluid_limiter_nodes_kernels[3] = {
  fluid_limiter_nodes_1x_ser_p1, fluid_limiter_nodes_2x_ser_p1, fluid_limiter_nodes_3x_ser_p1
};

// Number of interior Gauss-Legendre nodes of a cell, 2^cdim.
GKYL_CU_DH static inline int
dg_fluid_limiter_num_nodes(int cdim)
{
  return cdim == 1 ? 2 : (cdim == 2 ? 4 : 8);
}

// Whether a system is one of MHD.
GKYL_CU_DH static inline bool
dg_fluid_limiter_is_mhd(enum dg_fluid_limiter_system system)
{
  return system == DG_FLUID_LIMITER_MHD || system == DG_FLUID_LIMITER_SR_MHD;
}

// Number of equations of a system.
GKYL_CU_DH static inline int
dg_fluid_limiter_num_equations(enum dg_fluid_limiter_system system)
{
  if (system == DG_FLUID_LIMITER_TEN_MOMENT) {
    return 10;
  }
  if (dg_fluid_limiter_is_mhd(system)) {
    return 9;
  }
  return system == DG_FLUID_LIMITER_EULER || system == DG_FLUID_LIMITER_SR_EULER ? 5 : 4;
}

// Number of vectors of a system (the momentum, and the magnetic field of MHD).
GKYL_CU_DH static inline int
dg_fluid_limiter_num_vectors(enum dg_fluid_limiter_system system)
{
  return dg_fluid_limiter_is_mhd(system) ? 2 : 1;
}

// Whether the component m of a system is a scalar: m % 4 = 0, and the second moment of the
// ten-moment system (m >= 4).
GKYL_CU_DH static inline bool
dg_fluid_limiter_is_scalar(enum dg_fluid_limiter_system system, int m)
{
  return m % 4 == 0 || (system == DG_FLUID_LIMITER_TEN_MOMENT && m >= 4);
}

/**
 * Margin of a state in an orthonormal frame: the admissible set of the system is where the first
 * component and the margin are positive. The margin is concave in the state where the first
 * component is positive, and the set is a cone: a positive factor of the state does not matter.
 * Euler: the internal energy E - |M|^2/(2 rho). Relativistic gases: e - sqrt(m^2 + |S|^2), with m the
 * rest-mass density (0 for an ultra-relativistic gas) and e the energy density with the rest mass.
 * Isothermal Euler has no condition but the density. MHD: the internal energy
 * E - |M|^2/(2 rho) - |B|^2/2 - psi^2/2 (E holds the energy of psi) of the state with its field and
 * psi over sqrt(mu_0) (dg_fluid_limiter_true_state). SR MHD: that of SR Euler, the
 * condition tau + D > sqrt(D^2 + |S|^2), which every admissible state meets (Wu & Tang 2017) but
 * which does not ensure one with the magnetic field: the primitive recovery
 * (gkyl_sr_mhd_frame_prim) maps a state with D > 0 outside the admissible set to a nearby one.
 * Ten-moment: the smallest eigenvalue of the pressure tensor P - M M^T/rho (concave: P - M M^T/rho
 * is matrix-concave and the smallest eigenvalue concave and nondecreasing).
 *
 * @param system System.
 * @param q State.
 * @return Margin.
 */
GKYL_CU_DH static inline double
dg_fluid_limiter_margin(enum dg_fluid_limiter_system system, const double *q)
{
  switch (system) {
    case DG_FLUID_LIMITER_EULER:
      return q[4] - 0.5 * (q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) / q[0];
    case DG_FLUID_LIMITER_ULTRA_REL:
      return sr_ultra_rel_euler_q(q);
    case DG_FLUID_LIMITER_SR_EULER:
    case DG_FLUID_LIMITER_SR_MHD:
      return sr_euler_q(q);
    case DG_FLUID_LIMITER_MHD:
      return q[4] - 0.5 * (q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) / q[0] -
             0.5 * (q[5] * q[5] + q[6] * q[6] + q[7] * q[7] + q[8] * q[8]);
    case DG_FLUID_LIMITER_TEN_MOMENT:
      return gkyl_ten_moment_frame_pressure_min_eig(q);
    default:
      return 1.0;
  }
}

/**
 * Factor from the states the limiter forms up to a positive factor to the states themselves: the
 * cell averages of the slope limiter and the point states of the positivity limiter are 2^(cdim/2)
 * times them (dg_fluid_limiter_point_vals_t, and the coefficient of the first basis function). The
 * margin of MHD is not homogeneous of degree 1 in the state (|B|^2/2 and psi^2/2): it is taken at
 * the states themselves. The other margins keep their sign, and theta its value, under a positive
 * factor: their factor is 1, which keeps their states bit for bit.
 *
 * @param system System.
 * @param cdim Configuration-space dimensions.
 * @return 2^(-cdim/2) for MHD, 1 otherwise.
 */
GKYL_CU_DH static inline double
dg_fluid_limiter_true_fac(enum dg_fluid_limiter_system system, int cdim)
{
  if (system != DG_FLUID_LIMITER_MHD) {
    return 1.0;
  }
  return cdim == 1 ? 0.7071067811865476 : (cdim == 2 ? 0.5 : 0.3535533905932738);
}

/**
 * Coefficients of the polynomial coef[0] t^2 + coef[1] t + coef[2] whose smallest positive root is
 * that of margin(q + t dq) = margin_min. Euler: rho(t) (margin(t) - margin_min). Relativistic gases
 * (with SR MHD): (e(t) - margin_min)^2 - m(t)^2 - |S(t)|^2. (Isothermal Euler has a constant margin;
 * the roots of MHD and of the ten-moment system are those of dg_fluid_limiter_mhd_root and
 * dg_fluid_limiter_ten_moment_root.)
 *
 * @param system System.
 * @param q State with margin > margin_min.
 * @param dq Direction.
 * @param margin Margin of q.
 * @param margin_min Floor of the margin.
 * @param coef On output, the coefficients.
 */
GKYL_CU_DH static inline void
dg_fluid_limiter_margin_poly(
  enum dg_fluid_limiter_system system, const double *q, const double *dq, double margin,
  double margin_min, double *coef
)
{
  double q_dq = q[1] * dq[1] + q[2] * dq[2] + q[3] * dq[3];
  double dq_sq = dq[1] * dq[1] + dq[2] * dq[2] + dq[3] * dq[3];
  if (system == DG_FLUID_LIMITER_EULER) {
    coef[0] = dq[0] * dq[4] - 0.5 * dq_sq;
    coef[1] = q[0] * dq[4] + dq[0] * q[4] - q_dq - margin_min * dq[0];
    coef[2] = q[0] * (margin - margin_min);
  } else {
    bool has_mass = system == DG_FLUID_LIMITER_SR_EULER || system == DG_FLUID_LIMITER_SR_MHD;
    double m = has_mass ? q[0] : 0.0, dm = has_mass ? dq[0] : 0.0;
    double e_min = (has_mass ? q[4] + q[0] : q[0]) - margin_min;
    double de = has_mass ? dq[4] + dq[0] : dq[0];
    double q_sq = q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    coef[0] = de * de - dm * dm - dq_sq;
    coef[1] = 2.0 * (e_min * de - m * dm - q_dq);
    coef[2] = (margin - margin_min) * (e_min + sqrt(m * m + q_sq));
  }
}

/**
 * Root in (0, 1) of g(t) = margin(q + t dq) - margin_min for MHD, whose rho(t) (margin(t) -
 * margin_min) is a cubic: Newton iterations from t = 1. With g concave, g(0) > 0 > g(1) and rho > 0
 * on [0, 1], the iterates decrease to the root and stay at or above it, so the last one is an upper
 * bound that dg_fluid_limiter_theta shrinks to a safe value.
 *
 * @param q State with margin > margin_min and rho > 0.
 * @param dq Direction, with rho + dq_rho > 0.
 * @param margin_min Floor of the margin.
 * @return The root estimate.
 */
GKYL_CU_DH static inline double
dg_fluid_limiter_mhd_root(const double *q, const double *dq, double margin_min)
{
  double t = 1.0;
  for (int it = 0; it < 4; ++it) {
    double qt[9];
    for (int m = 0; m < 9; ++m) {
      qt[m] = q[m] + t * dq[m];
    }
    double rinv = 1.0 / qt[0];
    double m_dm = qt[1] * dq[1] + qt[2] * dq[2] + qt[3] * dq[3];
    double m_sq = qt[1] * qt[1] + qt[2] * qt[2] + qt[3] * qt[3];
    double b_db = qt[5] * dq[5] + qt[6] * dq[6] + qt[7] * dq[7] + qt[8] * dq[8];
    double g = dg_fluid_limiter_margin(DG_FLUID_LIMITER_MHD, qt) - margin_min;
    double dg = dq[4] - b_db - m_dm * rinv + 0.5 * m_sq * dq[0] * rinv * rinv;
    if (!(dg < 0.0) || !(g < 0.0)) {
      break;
    }
    t -= g / dg;
  }
  return t;
}

/**
 * Lower bound of the root in (0, 1] of g(t) = margin(q + t dq) - margin_min for the ten-moment
 * system, whose margin is concave but not the root of a polynomial of low degree: regula falsi
 * between the chord root t_0 = g(0)/(g(0) - g(1)) and t = 1. With g concave, the secant between
 * a point where g >= 0 and t = 1 (where g < 0) crosses zero at or below the root, so every
 * iterate is a lower bound (safe as it is) and they increase to the root.
 *
 * @param q State with margin > margin_min and rho > 0.
 * @param dq Direction, with rho + dq_rho > 0.
 * @param margin Margin of q.
 * @param margin_pt Margin of q + dq (< margin_min).
 * @param margin_min Floor of the margin.
 * @return The lower bound of the root.
 */
GKYL_CU_DH static inline double
dg_fluid_limiter_ten_moment_root(
  const double *q, const double *dq, double margin, double margin_pt, double margin_min
)
{
  double g1 = margin_pt - margin_min;
  double t = (margin - margin_min) / (margin - margin_pt);
  for (int it = 0; it < 3; ++it) {
    double qt[10];
    for (int m = 0; m < 10; ++m) {
      qt[m] = q[m] + t * dq[m];
    }
    double g = gkyl_ten_moment_frame_pressure_min_eig(qt) - margin_min;
    if (!(g > 0.0)) {
      break;
    }
    t += (1.0 - t) * g / (g - g1);
  }
  return t;
}

// Geometry of a cell between the evolved state [s, S_i] (s a scalar density) and the physical state
// [s/J, S_i e_a^i/J] at its nodes, with J the Jacobian of the node geometry, e_a the legs of the frame of
// the node and e^a their reciprocals: an array of num_nodes values per entry and node, and the
// reciprocals of the sums of jac and of the triple coleg over the nodes, which give the constant
// physical state of a cell average of the evolved state. The coefficients k >= 1 of the evolved
// state of this constant physical state, the others being the cell averages, are the products of
// the averages with the arrays const_scalar and const_vector of num_nodes values per entry (those
// of k = 0 are not used). They are zero where J and the frame do not change in the cell.
// A contravariant vector B^i (the field of general relativistic MHD) has its own block, with the
// roles of the legs and of their reciprocals exchanged: [B^i e^a_i/J] at the nodes, and the
// change J e_a^i; without one the block is that of the covariant vectors.
struct dg_fluid_limiter_geom {
  const double *rjac; // 1/J.
  const double *leg; // e_a^i/J, entry 3 a + i.
  const double *jac; // J.
  const double *coleg; // J e^a_i, entry 3 a + i.
  const double *avg_fac; // Reciprocal of the sum of jac.
  const double *avg_mat; // Reciprocal triple of the sums of coleg, entry 3 a + i.
  const double *const_scalar; // Coefficients of a scalar over its average.
  const double *const_vector; // Coefficients of S_i for an average of S_j, entry 3 i + j.
  // The second vector (B, at the components 5): those of the block of the covariant vectors, or of
  // the contravariant one (leg_b = e^a_i/J, coleg_b = J e_a^i).
  const double *leg_b;
  const double *coleg_b;
  const double *avg_mat_b;
  const double *const_vector_b;
};

struct gkyl_dg_fluid_limiter {
  const struct gkyl_wv_eqn *wv_eqn; // Wave equation object (acquired).
  enum dg_fluid_limiter_system system; // System of the state in an orthonormal frame.
  struct sr_euler_eos eos; // Equation of state (relativistic gas with a rest-mass density).
  double param; // Parameter of the other systems.
  gkyl_mhd_inp mhd; // Parameters of MHD (divergence scheme, adiabatic index, permeability).
  gkyl_sr_mhd_inp sr_mhd; // Parameters of SR and GR MHD (divergence scheme, equation of state).
  gkyl_ten_moment_inp ten_moment; // Parameters of the ten-moment system (none the limiter reads).
  int cdim; // Configuration-space dimensions.
  int num_equations; // Equations of the system.
  int num_nodes; // Interior Gauss-Legendre nodes of a cell (2^cdim).
  // Whether the second vector is contravariant (general relativistic MHD: B^i), with its own block
  // of the geometry.
  bool contra_b;
  double limiter_fac; // Factor of the differences of the neighboring cell averages.
  // Positivity limiter.
  double positivity_eps; // Floor relative to the values of the constant physical state.
  int num_points; // Points of a cell: its vertices, or its volume nodes and those of its faces.
  int num_face_dirs; // Directions whose faces have points (0: none).
  struct gkyl_array *face; // Frames of the lower faces (acquired from the node geometry).
  bool axis[2 * GKYL_MAX_CDIM]; // Edges on an axis of the chart ([dir] lower, [dir + cdim] upper).
  // Geometry of the grid, with element stride*loc that of cell loc: the values of a struct
  // dg_fluid_limiter_geom (dg_fluid_limiter_geom_num of them).
  int stride;
  struct gkyl_array *geom;
  // Slope limiter (0 without it): the frames of the center of the cell for each direction (norm,
  // tau1, tau2 of a struct gkyl_wave_cell_geom), by their components along the legs of the frame of
  // the coordinate directions at the center, and the physical state in the range of the node geometry.
  struct gkyl_array *frame;
  struct gkyl_array *phys;
  // Mask of the live cells (host pointer on the host struct, device pointer on the device copy;
  // a mask of no type, true everywhere, without excised cells), and whether the surface of the
  // excised cells is a wall, or a boundary whose excised cells hold a state.
  struct gkyl_dg_array_mask *mask;
  bool excision_is_wall;
  bool excision_is_held;
  dg_fluid_limiter_phys_scalar_t phys_scalar; // Physical from evolved state.
  dg_fluid_limiter_phys_vector_t phys_vector;
  dg_fluid_limiter_change_scalar_t change_scalar; // Change of the evolved state.
  dg_fluid_limiter_change_vector_t change_vector;
  dg_fluid_limiter_point_vals_t point_vals; // Values of a component at the points.
  dg_fluid_limiter_positivity_t positivity; // Positivity limiter of a cell.
  dg_fluid_limiter_dir_t limit[3]; // Characteristic limiter of each direction.

  uint32_t flags;
  struct gkyl_dg_fluid_limiter *on_dev; // pointer to itself or device data
};

/**
 * State the margin takes from a state the limiter forms up to a positive factor: the state times
 * dg_fluid_limiter_true_fac and, for MHD, with its field and psi over sqrt(mu_0), the units of the
 * margin (the other systems keep their states bit for bit).
 *
 * @param up Updater.
 * @param system System of the updater.
 * @param cdim Configuration-space dimensions of the updater.
 * @param q In/out state.
 */
GKYL_CU_DH static inline void
dg_fluid_limiter_true_state(
  const struct gkyl_dg_fluid_limiter *up, enum dg_fluid_limiter_system system, int cdim, double *q
)
{
  if (system != DG_FLUID_LIMITER_MHD) {
    return;
  }
  double fac = dg_fluid_limiter_true_fac(system, cdim), fac_field = fac * up->mhd.rsqrt_mu0;
  for (int m = 0; m < 5; ++m) {
    q[m] *= fac;
  }
  for (int m = 5; m < 9; ++m) {
    q[m] *= fac_field;
  }
}

#define DG_FLUID_LIMITER_PARAM_DIR(kern)                                          \
  GKYL_CU_DH static void dg_##kern(                                               \
    double limiter_fac, const struct gkyl_dg_fluid_limiter *up,                   \
    const struct gkyl_wave_cell_geom *geom, double *q_l, double *q_c, double *q_r \
  )                                                                               \
  {                                                                               \
    kern(limiter_fac, up->param, geom, q_l, q_c, q_r);                            \
  }
#define DG_FLUID_LIMITER_EOS_DIR(kern)                                            \
  GKYL_CU_DH static void dg_##kern(                                               \
    double limiter_fac, const struct gkyl_dg_fluid_limiter *up,                   \
    const struct gkyl_wave_cell_geom *geom, double *q_l, double *q_c, double *q_r \
  )                                                                               \
  {                                                                               \
    kern(limiter_fac, &up->eos, geom, q_l, q_c, q_r);                             \
  }
DG_FLUID_LIMITER_PARAM_DIR(fluid_vars_limiterx_1x_ser_p1)
DG_FLUID_LIMITER_PARAM_DIR(fluid_vars_limiterx_2x_ser_p1)
DG_FLUID_LIMITER_PARAM_DIR(fluid_vars_limitery_2x_ser_p1)
DG_FLUID_LIMITER_PARAM_DIR(fluid_vars_limiterx_3x_ser_p1)
DG_FLUID_LIMITER_PARAM_DIR(fluid_vars_limitery_3x_ser_p1)
DG_FLUID_LIMITER_PARAM_DIR(fluid_vars_limiterz_3x_ser_p1)
DG_FLUID_LIMITER_PARAM_DIR(fluid_vars_iso_limiterx_1x_ser_p1)
DG_FLUID_LIMITER_PARAM_DIR(fluid_vars_iso_limiterx_2x_ser_p1)
DG_FLUID_LIMITER_PARAM_DIR(fluid_vars_iso_limitery_2x_ser_p1)
DG_FLUID_LIMITER_PARAM_DIR(fluid_vars_iso_limiterx_3x_ser_p1)
DG_FLUID_LIMITER_PARAM_DIR(fluid_vars_iso_limitery_3x_ser_p1)
DG_FLUID_LIMITER_PARAM_DIR(fluid_vars_iso_limiterz_3x_ser_p1)
DG_FLUID_LIMITER_PARAM_DIR(fluid_vars_sr_ultra_rel_limiterx_1x_ser_p1)
DG_FLUID_LIMITER_PARAM_DIR(fluid_vars_sr_ultra_rel_limiterx_2x_ser_p1)
DG_FLUID_LIMITER_PARAM_DIR(fluid_vars_sr_ultra_rel_limitery_2x_ser_p1)
DG_FLUID_LIMITER_PARAM_DIR(fluid_vars_sr_ultra_rel_limiterx_3x_ser_p1)
DG_FLUID_LIMITER_PARAM_DIR(fluid_vars_sr_ultra_rel_limitery_3x_ser_p1)
DG_FLUID_LIMITER_PARAM_DIR(fluid_vars_sr_ultra_rel_limiterz_3x_ser_p1)
DG_FLUID_LIMITER_EOS_DIR(fluid_vars_sr_limiterx_1x_ser_p1)
DG_FLUID_LIMITER_EOS_DIR(fluid_vars_sr_limiterx_2x_ser_p1)
DG_FLUID_LIMITER_EOS_DIR(fluid_vars_sr_limitery_2x_ser_p1)
DG_FLUID_LIMITER_EOS_DIR(fluid_vars_sr_limiterx_3x_ser_p1)
DG_FLUID_LIMITER_EOS_DIR(fluid_vars_sr_limitery_3x_ser_p1)
DG_FLUID_LIMITER_EOS_DIR(fluid_vars_sr_limiterz_3x_ser_p1)
#define DG_FLUID_LIMITER_MHD_DIR(kern, par)                                       \
  GKYL_CU_DH static void dg_##kern(                                               \
    double limiter_fac, const struct gkyl_dg_fluid_limiter *up,                   \
    const struct gkyl_wave_cell_geom *geom, double *q_l, double *q_c, double *q_r \
  )                                                                               \
  {                                                                               \
    kern(limiter_fac, &up->par, geom, q_l, q_c, q_r);                             \
  }
DG_FLUID_LIMITER_MHD_DIR(fluid_vars_mhd_limiterx_1x_ser_p1, mhd)
DG_FLUID_LIMITER_MHD_DIR(fluid_vars_mhd_limiterx_2x_ser_p1, mhd)
DG_FLUID_LIMITER_MHD_DIR(fluid_vars_mhd_limitery_2x_ser_p1, mhd)
DG_FLUID_LIMITER_MHD_DIR(fluid_vars_mhd_limiterx_3x_ser_p1, mhd)
DG_FLUID_LIMITER_MHD_DIR(fluid_vars_mhd_limitery_3x_ser_p1, mhd)
DG_FLUID_LIMITER_MHD_DIR(fluid_vars_mhd_limiterz_3x_ser_p1, mhd)
DG_FLUID_LIMITER_MHD_DIR(fluid_vars_sr_mhd_limiterx_1x_ser_p1, sr_mhd)
DG_FLUID_LIMITER_MHD_DIR(fluid_vars_sr_mhd_limiterx_2x_ser_p1, sr_mhd)
DG_FLUID_LIMITER_MHD_DIR(fluid_vars_sr_mhd_limitery_2x_ser_p1, sr_mhd)
DG_FLUID_LIMITER_MHD_DIR(fluid_vars_sr_mhd_limiterx_3x_ser_p1, sr_mhd)
DG_FLUID_LIMITER_MHD_DIR(fluid_vars_sr_mhd_limitery_3x_ser_p1, sr_mhd)
DG_FLUID_LIMITER_MHD_DIR(fluid_vars_sr_mhd_limiterz_3x_ser_p1, sr_mhd)
#define DG_FLUID_LIMITER_TEN_MOMENT_DIR(kern)                                     \
  GKYL_CU_DH static void dg_##kern(                                               \
    double limiter_fac, const struct gkyl_dg_fluid_limiter *up,                   \
    const struct gkyl_wave_cell_geom *geom, double *q_l, double *q_c, double *q_r \
  )                                                                               \
  {                                                                               \
    kern(limiter_fac, &up->ten_moment, geom, q_l, q_c, q_r);                      \
  }
DG_FLUID_LIMITER_TEN_MOMENT_DIR(fluid_vars_ten_moment_limiterx_1x_ser_p1)
DG_FLUID_LIMITER_TEN_MOMENT_DIR(fluid_vars_ten_moment_limiterx_2x_ser_p1)
DG_FLUID_LIMITER_TEN_MOMENT_DIR(fluid_vars_ten_moment_limitery_2x_ser_p1)
DG_FLUID_LIMITER_TEN_MOMENT_DIR(fluid_vars_ten_moment_limiterx_3x_ser_p1)
DG_FLUID_LIMITER_TEN_MOMENT_DIR(fluid_vars_ten_moment_limitery_3x_ser_p1)
DG_FLUID_LIMITER_TEN_MOMENT_DIR(fluid_vars_ten_moment_limiterz_3x_ser_p1)
#undef DG_FLUID_LIMITER_PARAM_DIR
#undef DG_FLUID_LIMITER_EOS_DIR
#undef DG_FLUID_LIMITER_MHD_DIR
#undef DG_FLUID_LIMITER_TEN_MOMENT_DIR

// Characteristic limiter by system, cdim and direction.
GKYL_CU_D static const dg_fluid_limiter_dir_t
  dg_fluid_limiter_param_kernels[DG_FLUID_LIMITER_NUM_PARAM][3][3] = {
    {{dg_fluid_vars_limiterx_1x_ser_p1, NULL, NULL},
     {dg_fluid_vars_limiterx_2x_ser_p1, dg_fluid_vars_limitery_2x_ser_p1, NULL},
     {dg_fluid_vars_limiterx_3x_ser_p1, dg_fluid_vars_limitery_3x_ser_p1,
      dg_fluid_vars_limiterz_3x_ser_p1}},
    {{dg_fluid_vars_iso_limiterx_1x_ser_p1, NULL, NULL},
     {dg_fluid_vars_iso_limiterx_2x_ser_p1, dg_fluid_vars_iso_limitery_2x_ser_p1, NULL},
     {dg_fluid_vars_iso_limiterx_3x_ser_p1, dg_fluid_vars_iso_limitery_3x_ser_p1,
      dg_fluid_vars_iso_limiterz_3x_ser_p1}},
    {{dg_fluid_vars_sr_ultra_rel_limiterx_1x_ser_p1, NULL, NULL},
     {dg_fluid_vars_sr_ultra_rel_limiterx_2x_ser_p1, dg_fluid_vars_sr_ultra_rel_limitery_2x_ser_p1,
      NULL},
     {dg_fluid_vars_sr_ultra_rel_limiterx_3x_ser_p1, dg_fluid_vars_sr_ultra_rel_limitery_3x_ser_p1,
      dg_fluid_vars_sr_ultra_rel_limiterz_3x_ser_p1}}
};
// Characteristic limiter of the gas with an equation of state by cdim and direction.
GKYL_CU_D static const dg_fluid_limiter_dir_t dg_fluid_limiter_eos_kernels[3][3] = {
  {dg_fluid_vars_sr_limiterx_1x_ser_p1, NULL, NULL},
  {dg_fluid_vars_sr_limiterx_2x_ser_p1, dg_fluid_vars_sr_limitery_2x_ser_p1, NULL},
  {dg_fluid_vars_sr_limiterx_3x_ser_p1, dg_fluid_vars_sr_limitery_3x_ser_p1,
   dg_fluid_vars_sr_limiterz_3x_ser_p1}
};
// Characteristic limiter of MHD (Newtonian, then special relativistic) by cdim and direction.
GKYL_CU_D static const dg_fluid_limiter_dir_t dg_fluid_limiter_mhd_kernels[2][3][3] = {
  {{dg_fluid_vars_mhd_limiterx_1x_ser_p1, NULL, NULL},
   {dg_fluid_vars_mhd_limiterx_2x_ser_p1, dg_fluid_vars_mhd_limitery_2x_ser_p1, NULL},
   {dg_fluid_vars_mhd_limiterx_3x_ser_p1, dg_fluid_vars_mhd_limitery_3x_ser_p1,
    dg_fluid_vars_mhd_limiterz_3x_ser_p1}},
  {{dg_fluid_vars_sr_mhd_limiterx_1x_ser_p1, NULL, NULL},
   {dg_fluid_vars_sr_mhd_limiterx_2x_ser_p1, dg_fluid_vars_sr_mhd_limitery_2x_ser_p1, NULL},
   {dg_fluid_vars_sr_mhd_limiterx_3x_ser_p1, dg_fluid_vars_sr_mhd_limitery_3x_ser_p1,
    dg_fluid_vars_sr_mhd_limiterz_3x_ser_p1}}
};
// Characteristic limiter of the ten-moment system by cdim and direction.
GKYL_CU_D static const dg_fluid_limiter_dir_t dg_fluid_limiter_ten_moment_kernels[3][3] = {
  {dg_fluid_vars_ten_moment_limiterx_1x_ser_p1, NULL, NULL},
  {dg_fluid_vars_ten_moment_limiterx_2x_ser_p1, dg_fluid_vars_ten_moment_limitery_2x_ser_p1, NULL},
  {dg_fluid_vars_ten_moment_limiterx_3x_ser_p1, dg_fluid_vars_ten_moment_limitery_3x_ser_p1,
   dg_fluid_vars_ten_moment_limiterz_3x_ser_p1}
};

// System of an equation type.
static inline enum dg_fluid_limiter_system
dg_fluid_limiter_system_of(enum gkyl_eqn_type eqn_type)
{
  switch (eqn_type) {
    case GKYL_EQN_EULER:
      return DG_FLUID_LIMITER_EULER;
    case GKYL_EQN_ISO_EULER:
      return DG_FLUID_LIMITER_ISO_EULER;
    case GKYL_EQN_SR_ULTRA_REL_EULER:
    case GKYL_EQN_GR_ULTRA_REL_EULER:
      return DG_FLUID_LIMITER_ULTRA_REL;
    case GKYL_EQN_MHD:
      return DG_FLUID_LIMITER_MHD;
    case GKYL_EQN_SR_MHD:
    case GKYL_EQN_GR_MHD:
      return DG_FLUID_LIMITER_SR_MHD;
    case GKYL_EQN_TEN_MOMENT:
      return DG_FLUID_LIMITER_TEN_MOMENT;
    default:
      assert(eqn_type == GKYL_EQN_SR_EULER || eqn_type == GKYL_EQN_GR_EULER);
      return DG_FLUID_LIMITER_SR_EULER;
  }
}

// Number of values of the geometry of a cell with num_nodes nodes, with or without the block of a
// contravariant vector.
GKYL_CU_DH static inline int
dg_fluid_limiter_geom_num(int num_nodes, bool contra_b)
{
  return 30 * num_nodes + 10 + (contra_b ? 27 * num_nodes + 9 : 0);
}

// Geometry of a cell from its array of values.
GKYL_CU_DH static inline struct dg_fluid_limiter_geom
dg_fluid_limiter_geom_at(int num_nodes, bool contra_b, const double *vals)
{
  struct dg_fluid_limiter_geom geom = {
    .rjac = vals,
    .leg = vals + num_nodes,
    .jac = vals + 10 * num_nodes,
    .coleg = vals + 11 * num_nodes,
    .avg_fac = vals + 20 * num_nodes,
    .avg_mat = vals + 20 * num_nodes + 1,
    .const_scalar = vals + 20 * num_nodes + 10,
    .const_vector = vals + 21 * num_nodes + 10,
  };
  if (contra_b) {
    const double *b = vals + 30 * num_nodes + 10;
    geom.leg_b = b;
    geom.coleg_b = b + 9 * num_nodes;
    geom.avg_mat_b = b + 18 * num_nodes;
    geom.const_vector_b = b + 18 * num_nodes + 9;
  } else {
    geom.leg_b = geom.leg;
    geom.coleg_b = geom.coleg;
    geom.avg_mat_b = geom.avg_mat;
    geom.const_vector_b = geom.const_vector;
  }
  return geom;
}

/**
 * Physical state of a cell: its cell average is the constant physical state whose evolved state has
 * the cell average of the cell, and its other coefficients are those of the expansion that takes
 * the values of the physical state at the nodes. Of the equations, the vectors start at 1 + 4 v (the
 * momentum, and the magnetic field of MHD) and the others are scalars (dg_fluid_limiter_is_scalar).
 *
 * @param up Updater.
 * @param loc Linear index of the cell in the range of the node geometry.
 * @param fluid Evolved state of the cell.
 * @param phys On output, physical state of the cell.
 */
GKYL_CU_DH static inline void
dg_fluid_limiter_phys_cell(
  const struct gkyl_dg_fluid_limiter *up, long loc, const double *fluid, double *phys
)
{
  int nn = up->num_nodes;
  struct dg_fluid_limiter_geom geom = dg_fluid_limiter_geom_at(
    nn, up->contra_b, (const double *)gkyl_array_cfetch(up->geom, up->stride * loc)
  );
  for (int m = 0; m < up->num_equations; ++m) {
    if (dg_fluid_limiter_is_scalar(up->system, m)) {
      up->phys_scalar(geom.rjac, geom.avg_fac[0], &fluid[m * nn], &phys[m * nn]);
    }
  }
  for (int v = 0; v < dg_fluid_limiter_num_vectors(up->system); ++v) {
    up->phys_vector(
      v == 0 ? geom.leg : geom.leg_b, v == 0 ? geom.avg_mat : geom.avg_mat_b,
      &fluid[(1 + 4 * v) * nn], &phys[(1 + 4 * v) * nn]
    );
  }
}

// Cell averages that stand in for an excised neighbor of a live cell in direction dir that holds
// no state (phys_nb, its other coefficients zero): where the surface of the excised cells is a
// wall, the averages of the cell (phys_c) with its vectors (the momentum and, for MHD, the field:
// the wall is perfectly conducting) reversed along the normal of the direction; otherwise their
// extrapolation through the cell from its neighbor on the other side (phys_other; 0 when that one
// is excised too: the averages of the cell).
GKYL_CU_DH static inline void
dg_fluid_limiter_excised_neighbor(
  const struct gkyl_dg_fluid_limiter *up, const struct gkyl_wave_cell_geom *frame, int dir,
  const double *phys_c, const double *phys_other, double *phys_nb
)
{
  int nn = up->num_nodes;
  for (int k = 0; k < up->num_equations * nn; ++k) {
    phys_nb[k] = 0.0;
  }
  for (int m = 0; m < up->num_equations; ++m) {
    double other = phys_other && !up->excision_is_wall ? phys_other[m * nn] : phys_c[m * nn];
    phys_nb[m * nn] = 2.0 * phys_c[m * nn] - other;
  }
  if (up->excision_is_wall) {
    const double *norm = frame->norm[dir];
    for (int v = 0; v < dg_fluid_limiter_num_vectors(up->system); ++v) {
      const double *vec_c = &phys_c[(1 + 4 * v) * nn];
      double *vec_nb = &phys_nb[(1 + 4 * v) * nn], vec_n = 0.0;
      for (int i = 0; i < 3; ++i) {
        vec_n += vec_c[i * nn] * norm[i];
      }
      for (int i = 0; i < 3; ++i) {
        vec_nb[i * nn] = vec_c[i * nn] - 2.0 * vec_n * norm[i];
      }
    }
  }
}

/**
 * Limit the slopes of a cell: the change of its physical state is the sum of those of the
 * directions, each from the unlimited cell, and the evolved state takes it in its coefficients
 * above the cell average. The system has no real characteristic speeds at a cell average outside its
 * admissible set: there the cell takes the constant physical state.
 *
 * An excised cell is left as it is; an excised neighbor of a live cell stands for the state it
 * holds or, when it holds none, for the averages of dg_fluid_limiter_excised_neighbor.
 *
 * @param up Updater (phys holds the physical state of the cell and of its neighbors with a state).
 * @param range Range of the arrays.
 * @param idx Index of the cell.
 * @param fluid In/out evolved state.
 */
GKYL_CU_DH static inline void
dg_fluid_limiter_slope_cell(
  const struct gkyl_dg_fluid_limiter *up, const struct gkyl_range *range, const int *idx,
  struct gkyl_array *fluid
)
{
  if (!gkyl_dg_array_mask_eval_idx_ker(up->mask, idx)) {
    return;
  }
  int nn = up->num_nodes, ncomp = up->num_equations * nn, idx_nb[GKYL_MAX_DIM];
  long loc = gkyl_range_idx(range, idx);
  struct dg_fluid_limiter_geom geom = dg_fluid_limiter_geom_at(
    nn, up->contra_b, (const double *)gkyl_array_cfetch(up->geom, up->stride * loc)
  );
  const struct gkyl_wave_cell_geom *frame =
    (const struct gkyl_wave_cell_geom *)gkyl_array_cfetch(up->frame, up->stride * loc);

  const double *phys_c = (const double *)gkyl_array_cfetch(up->phys, loc);
  double phys_dir[DG_FLUID_LIMITER_MAX_NCOMP], dphys[DG_FLUID_LIMITER_MAX_NCOMP] = {0.0};
  double q_avg[DG_FLUID_LIMITER_MAX_NEQ];
  for (int m = 0; m < up->num_equations; ++m) {
    q_avg[m] = phys_c[m * nn];
  }
  dg_fluid_limiter_true_state(up, up->system, up->cdim, q_avg);
  bool is_admissible = q_avg[0] > 0.0 && dg_fluid_limiter_margin(up->system, q_avg) > 0.0;
  for (int k = 0; k < ncomp; ++k) {
    dphys[k] = is_admissible || k % nn == 0 ? 0.0 : -phys_c[k];
  }
  for (int dir = 0; dir < up->cdim && is_admissible; ++dir) {
    gkyl_copy_int_arr(up->cdim, idx, idx_nb);
    idx_nb[dir] = idx[dir] - 1;
    bool is_live_l = up->excision_is_held || gkyl_dg_array_mask_eval_idx_ker(up->mask, idx_nb);
    double *phys_l = (double *)gkyl_array_fetch(up->phys, gkyl_range_idx(range, idx_nb));
    idx_nb[dir] = idx[dir] + 1;
    bool is_live_r = up->excision_is_held || gkyl_dg_array_mask_eval_idx_ker(up->mask, idx_nb);
    double *phys_r = (double *)gkyl_array_fetch(up->phys, gkyl_range_idx(range, idx_nb));
    double phys_excised_l[DG_FLUID_LIMITER_MAX_NCOMP], phys_excised_r[DG_FLUID_LIMITER_MAX_NCOMP];
    if (!is_live_l) {
      dg_fluid_limiter_excised_neighbor(
        up, frame, dir, phys_c, is_live_r ? phys_r : 0, phys_excised_l
      );
    }
    if (!is_live_r) {
      dg_fluid_limiter_excised_neighbor(
        up, frame, dir, phys_c, is_live_l ? phys_l : 0, phys_excised_r
      );
    }
    phys_l = is_live_l ? phys_l : phys_excised_l;
    phys_r = is_live_r ? phys_r : phys_excised_r;
    for (int k = 0; k < ncomp; ++k) {
      phys_dir[k] = phys_c[k];
    }
    up->limit[dir](up->limiter_fac, up, frame, phys_l, phys_dir, phys_r);
    for (int k = 0; k < ncomp; ++k) {
      dphys[k] += phys_dir[k] - phys_c[k];
    }
  }

  double *fluid_c = (double *)gkyl_array_fetch(fluid, loc);
  for (int m = 0; m < up->num_equations; ++m) {
    if (dg_fluid_limiter_is_scalar(up->system, m)) {
      up->change_scalar(geom.jac, geom.avg_fac[0], &dphys[m * nn], &fluid_c[m * nn]);
    }
  }
  for (int v = 0; v < dg_fluid_limiter_num_vectors(up->system); ++v) {
    up->change_vector(
      v == 0 ? geom.coleg : geom.coleg_b, v == 0 ? geom.avg_mat : geom.avg_mat_b,
      &dphys[(1 + 4 * v) * nn], &fluid_c[(1 + 4 * v) * nn]
    );
  }
}

// State q of a system in the frame of a point from the evolved state there, whose component m is
// val[m * val_inc]: the scalars times fac, and the components of each vector along the legs of the
// frame, the component i of leg a being leg[a][i * leg_inc] for the first vector and
// leg_b[a][i * leg_inc] for the second.
GKYL_CU_DH static inline void
dg_fluid_limiter_point_state(
  enum dg_fluid_limiter_system system, double fac, const double *const *leg,
  const double *const *leg_b, int leg_inc, const double *val, int val_inc, double *q
)
{
  for (int m = 0; m < dg_fluid_limiter_num_equations(system); ++m) {
    if (dg_fluid_limiter_is_scalar(system, m)) {
      q[m] = fac * val[m * val_inc];
    }
  }
  for (int v = 0; v < dg_fluid_limiter_num_vectors(system); ++v) {
    const double *vec = &val[(1 + 4 * v) * val_inc];
    const double *const *lg = v == 0 ? leg : leg_b;
    for (int a = 0; a < 3; ++a) {
      q[1 + 4 * v + a] =
        lg[a][0] * vec[0] + lg[a][leg_inc] * vec[val_inc] + lg[a][2 * leg_inc] * vec[2 * val_inc];
    }
  }
}

/**
 * Evolved state of the constant physical state with the cell averages of a cell.
 *
 * @param system System.
 * @param num_nodes Number of nodes of the cell.
 * @param geom Geometry of the cell.
 * @param fluid Evolved state of the cell.
 * @param fluid_const On output, that of the constant physical state, with the same cell averages.
 */
GKYL_CU_DH static inline void
dg_fluid_limiter_const_state(
  enum dg_fluid_limiter_system system, int num_nodes, const struct dg_fluid_limiter_geom *geom,
  const double *fluid, double *fluid_const
)
{
  int nn = num_nodes;
  for (int m = 0; m < dg_fluid_limiter_num_equations(system); ++m) {
    if (dg_fluid_limiter_is_scalar(system, m)) {
      fluid_const[m * nn] = fluid[m * nn];
      for (int k = 1; k < nn; ++k) {
        fluid_const[m * nn + k] = geom->const_scalar[k] * fluid[m * nn];
      }
    }
  }
  for (int v = 0; v < dg_fluid_limiter_num_vectors(system); ++v) {
    const double *vec = &fluid[(1 + 4 * v) * nn];
    double *vec_const = &fluid_const[(1 + 4 * v) * nn];
    const double *const_vector = v == 0 ? geom->const_vector : geom->const_vector_b;
    for (int i = 0; i < 3; ++i) {
      const double *mat = &const_vector[3 * i * nn];
      vec_const[i * nn] = vec[i * nn];
      for (int k = 1; k < nn; ++k) {
        vec_const[i * nn + k] =
          mat[k] * vec[0] + mat[nn + k] * vec[nn] + mat[2 * nn + k] * vec[2 * nn];
      }
    }
  }
}

/**
 * States at the points of the positivity limiter in a cell where a state is formed, each in an
 * orthonormal frame at the point and up to a positive factor. The first num_nodes points take the
 * frames of the volume nodes: they are these nodes, or the vertices of the cell in a Cartesian
 * basis, whose frame is the same at every point. The points of the faces take the frames of their
 * nodes, without the faces on an axis of the chart.
 *
 * @param up Updater.
 * @param system System of the updater.
 * @param cdim Configuration-space dimensions of the updater.
 * @param geom Geometry of the cell.
 * @param range Range of the arrays, whose edges are those of axis.
 * @param idx Index of the cell.
 * @param fluid Evolved state of the cell.
 * @param q On output, states at the points.
 * @return Number of points.
 */
GKYL_CU_DH __attribute__((always_inline)) static inline int
dg_fluid_limiter_point_states(
  const struct gkyl_dg_fluid_limiter *up, enum dg_fluid_limiter_system system, int cdim,
  const struct dg_fluid_limiter_geom *geom, const struct gkyl_range *range, const int *idx,
  const double *fluid, double (*q)[DG_FLUID_LIMITER_MAX_NEQ]
)
{
  int nn = dg_fluid_limiter_num_nodes(cdim), ns = nn / 2, np = up->num_points, num = 0;
  double vals[DG_FLUID_LIMITER_MAX_NEQ * DG_FLUID_LIMITER_MAX_NPOINT];
  for (int m = 0; m < dg_fluid_limiter_num_equations(system); ++m) {
    up->point_vals(&fluid[m * nn], &vals[m * np]);
  }
  for (int n = 0; n < nn; ++n) {
    const double *leg[3] = {&geom->leg[n], &geom->leg[3 * nn + n], &geom->leg[6 * nn + n]};
    const double *leg_b[3] = {&geom->leg_b[n], &geom->leg_b[3 * nn + n], &geom->leg_b[6 * nn + n]};
    dg_fluid_limiter_point_state(system, geom->rjac[n], leg, leg_b, nn, &vals[n], np, q[num]);
    num += 1;
  }
  for (int d = 0; d < up->num_face_dirs; ++d) {
    for (int side = 0; side < 2; ++side) {
      // The upper faces of the cell are the lower faces of its upper neighbors.
      int idx_face[GKYL_MAX_DIM];
      gkyl_copy_int_arr(cdim, idx, idx_face);
      idx_face[d] = idx[d] + side;
      const struct gkyl_gr_face_frame *frame =
        gkyl_dg_node_geom_face_frames(up->face, up->stride, ns, d, gkyl_range_idx(range, idx_face));
      const double *face_vals = &vals[nn + (2 * d + side) * ns];
      bool is_axis = up->axis[d + side * cdim] &&
                     idx[d] == (side == 0 ? range->lower[d] : range->upper[d]);
      for (int n = 0; n < ns; ++n) {
        if (!is_axis && frame[n].lenr > 0.0) {
          const double *leg[3] = {frame[n].norm, frame[n].tau1, frame[n].tau2};
          // A contravariant vector takes the reciprocal triple of the legs.
          double co[3][3];
          const double *leg_b[3] = {leg[0], leg[1], leg[2]};
          if (up->contra_b) {
            gkyl_gr_metric_point_recip_triple(leg[0], leg[1], leg[2], co[0], co[1], co[2]);
            leg_b[0] = co[0];
            leg_b[1] = co[1];
            leg_b[2] = co[2];
          }
          dg_fluid_limiter_point_state(system, 1.0, leg, leg_b, 1, &face_vals[n], np, q[num]);
          num += 1;
        }
      }
    }
  }
  for (int k = 0; k < num; ++k) {
    dg_fluid_limiter_true_state(up, system, cdim, q[k]);
  }
  return num;
}

/**
 * Largest theta in [0, 1] for which the margin of q_const + theta (q - q_const) is not below
 * margin_min. Along the segment the margin is concave, so the chord to q crosses margin_min at a
 * theta_0 that is safe. The exact crossing is the smallest root of the polynomial of the system. The
 * root, clamped to [theta_0, 1], is shrunk by the chord from q_const to it, which is safe by the same
 * concavity, never falls below theta_0 and leaves the root unchanged where the margin passes
 * margin_min there: theta is continuous in the state, also where the polynomial loses digits.
 *
 * @param system System.
 * @param q_const State with margin > margin_min.
 * @param margin Margin of q_const.
 * @param margin_min Floor of the margin.
 * @param q State at a point, in the same frame, with a positive first component.
 * @return theta.
 */
GKYL_CU_DH static inline double
dg_fluid_limiter_theta(
  enum dg_fluid_limiter_system system, const double *q_const, double margin, double margin_min,
  const double *q
)
{
  int neq = dg_fluid_limiter_num_equations(system);
  double margin_pt = dg_fluid_limiter_margin(system, q);
  if (!(margin_pt < margin_min)) {
    return 1.0;
  }
  double dq[DG_FLUID_LIMITER_MAX_NEQ], q_root[DG_FLUID_LIMITER_MAX_NEQ], root;
  for (int m = 0; m < neq; ++m) {
    dq[m] = q[m] - q_const[m];
  }
  if (system == DG_FLUID_LIMITER_MHD) {
    root = dg_fluid_limiter_mhd_root(q_const, dq, margin_min);
  } else if (system == DG_FLUID_LIMITER_TEN_MOMENT) {
    root = dg_fluid_limiter_ten_moment_root(q_const, dq, margin, margin_pt, margin_min);
  } else {
    double coef[3];
    dg_fluid_limiter_margin_poly(system, q_const, dq, margin, margin_min, coef);
    // The roots in the form without cancellation (2: none in (0, 1]).
    double disc = sqrt(fmax(coef[1] * coef[1] - 4.0 * coef[0] * coef[2], 0.0));
    double qq = -0.5 * (coef[1] + (coef[1] >= 0.0 ? disc : -disc));
    double r1 = qq != 0.0 ? coef[2] / qq : 2.0, r2 = coef[0] != 0.0 ? qq / coef[0] : 2.0;
    root = fmin(r1 > 0.0 ? r1 : 2.0, r2 > 0.0 ? r2 : 2.0);
  }

  double drop = margin - margin_min;
  root = fmin(fmax(root, drop / (margin - margin_pt)), 1.0);
  for (int m = 0; m < neq; ++m) {
    q_root[m] = q_const[m] + root * dq[m];
  }
  return root * drop / fmax(margin - dg_fluid_limiter_margin(system, q_root), drop);
}

/**
 * Positivity limiter of a cell: the differences of its evolved state from that of the constant
 * physical state with its cell averages, first those of the density, then those of every component,
 * are scaled by the largest factors that keep the density and the margin of the system at every
 * point above positivity_eps times those of the constant physical state there. The energy of an
 * ultra-relativistic gas has no floor of its own. The system and the dimensions are constants of
 * each function below: inlined there, the loops have constant lengths.
 *
 * @param up Updater.
 * @param system System of the updater.
 * @param cdim Configuration-space dimensions of the updater.
 * @param range Range of the arrays.
 * @param idx Index of the cell.
 * @param fluid In/out evolved state.
 * @param count Three values, increased by one where the limiter scaled the density, scaled every
 *   component, and kept the state of a cell whose constant physical state is inadmissible.
 */
GKYL_CU_DH __attribute__((always_inline)) static inline void
dg_fluid_limiter_positivity_cell(
  const struct gkyl_dg_fluid_limiter *up, enum dg_fluid_limiter_system system, int cdim,
  const struct gkyl_range *range, const int *idx, struct gkyl_array *fluid, double *count
)
{
  int nn = dg_fluid_limiter_num_nodes(cdim), neq = dg_fluid_limiter_num_equations(system);
  bool has_density = system != DG_FLUID_LIMITER_ULTRA_REL;
  long loc = gkyl_range_idx(range, idx);
  double *fluid_c = (double *)gkyl_array_fetch(fluid, loc);
  struct dg_fluid_limiter_geom geom = dg_fluid_limiter_geom_at(
    nn, up->contra_b, (const double *)gkyl_array_cfetch(up->geom, up->stride * loc)
  );

  // The constant physical state: avg_fac and avg_mat, reciprocals of sums over the 2^cdim nodes,
  // give 2^(-cdim/2) times it (MHD: the state itself, with its field and psi over sqrt(mu_0)).
  double phys[DG_FLUID_LIMITER_MAX_NEQ];
  const double *avg_mat[3] = {&geom.avg_mat[0], &geom.avg_mat[3], &geom.avg_mat[6]};
  const double *avg_mat_b[3] = {&geom.avg_mat_b[0], &geom.avg_mat_b[3], &geom.avg_mat_b[6]};
  dg_fluid_limiter_point_state(system, geom.avg_fac[0], avg_mat, avg_mat_b, 1, fluid_c, nn, phys);
  double phys_fac = dg_fluid_limiter_true_fac(system, cdim);
  if (phys_fac != 1.0) {
    for (int m = 0; m < neq; ++m) {
      phys[m] /= phys_fac;
    }
    for (int m = 5; m < neq; ++m) {
      phys[m] *= up->mhd.rsqrt_mu0;
    }
  }
  if (!(phys[0] > 0.0 && dg_fluid_limiter_margin(system, phys) > 0.0)) {
    count[2] += 1.0;
    return;
  }

  double fluid_const[DG_FLUID_LIMITER_MAX_NCOMP];
  dg_fluid_limiter_const_state(system, nn, &geom, fluid_c, fluid_const);
  double q[DG_FLUID_LIMITER_MAX_NPOINT][DG_FLUID_LIMITER_MAX_NEQ];
  double q_const[DG_FLUID_LIMITER_MAX_NPOINT][DG_FLUID_LIMITER_MAX_NEQ];
  dg_fluid_limiter_point_states(up, system, cdim, &geom, range, idx, fluid_c, q);
  int num =
    dg_fluid_limiter_point_states(up, system, cdim, &geom, range, idx, fluid_const, q_const);

  // Where J or the frame changes in the cell, the polynomial of the constant physical state can be
  // inadmissible at a point other than the volume nodes: such a point sets no bound.
  double margin[DG_FLUID_LIMITER_MAX_NPOINT];
  for (int k = 0; k < num; ++k) {
    margin[k] = q_const[k][0] > 0.0 ? dg_fluid_limiter_margin(system, q_const[k]) : 0.0;
  }

  double eps = up->positivity_eps, theta = 1.0;
  for (int k = 0; k < num && has_density; ++k) {
    if (margin[k] > 0.0 && q[k][0] < eps * q_const[k][0]) {
      theta = fmin(theta, (1.0 - eps) * q_const[k][0] / (q_const[k][0] - q[k][0]));
    }
  }
  if (theta < 1.0) {
    for (int i = 1; i < nn; ++i) {
      fluid_c[i] = fluid_const[i] + theta * (fluid_c[i] - fluid_const[i]);
    }
    for (int k = 0; k < num; ++k) {
      q[k][0] = q_const[k][0] + theta * (q[k][0] - q_const[k][0]);
    }
    count[0] += 1.0;
  }

  theta = 1.0;
  for (int k = 0; k < num; ++k) {
    if (margin[k] > 0.0) {
      theta =
        fmin(theta, dg_fluid_limiter_theta(system, q_const[k], margin[k], eps * margin[k], q[k]));
    }
  }
  if (theta < 1.0) {
    for (int m = 0; m < neq; ++m) {
      for (int i = 1; i < nn; ++i) {
        double *coef = &fluid_c[m * nn + i];
        *coef = fluid_const[m * nn + i] + theta * (*coef - fluid_const[m * nn + i]);
      }
    }
    count[1] += 1.0;
  }
}

// The positivity limiter of a cell of each system in 1x, 2x and 3x.
#define DG_FLUID_LIMITER_POSITIVITY(name, system, cdim)                                     \
  GKYL_CU_D static void dg_fluid_limiter_positivity_##name##_##cdim##x(                     \
    const struct gkyl_dg_fluid_limiter *up, const struct gkyl_range *range, const int *idx, \
    struct gkyl_array *fluid, double *count                                                 \
  )                                                                                         \
  {                                                                                         \
    dg_fluid_limiter_positivity_cell(up, system, cdim, range, idx, fluid, count);           \
  }
DG_FLUID_LIMITER_POSITIVITY(euler, DG_FLUID_LIMITER_EULER, 1)
DG_FLUID_LIMITER_POSITIVITY(euler, DG_FLUID_LIMITER_EULER, 2)
DG_FLUID_LIMITER_POSITIVITY(euler, DG_FLUID_LIMITER_EULER, 3)
DG_FLUID_LIMITER_POSITIVITY(iso_euler, DG_FLUID_LIMITER_ISO_EULER, 1)
DG_FLUID_LIMITER_POSITIVITY(iso_euler, DG_FLUID_LIMITER_ISO_EULER, 2)
DG_FLUID_LIMITER_POSITIVITY(iso_euler, DG_FLUID_LIMITER_ISO_EULER, 3)
DG_FLUID_LIMITER_POSITIVITY(ultra_rel, DG_FLUID_LIMITER_ULTRA_REL, 1)
DG_FLUID_LIMITER_POSITIVITY(ultra_rel, DG_FLUID_LIMITER_ULTRA_REL, 2)
DG_FLUID_LIMITER_POSITIVITY(ultra_rel, DG_FLUID_LIMITER_ULTRA_REL, 3)
DG_FLUID_LIMITER_POSITIVITY(sr_euler, DG_FLUID_LIMITER_SR_EULER, 1)
DG_FLUID_LIMITER_POSITIVITY(sr_euler, DG_FLUID_LIMITER_SR_EULER, 2)
DG_FLUID_LIMITER_POSITIVITY(sr_euler, DG_FLUID_LIMITER_SR_EULER, 3)
DG_FLUID_LIMITER_POSITIVITY(mhd, DG_FLUID_LIMITER_MHD, 1)
DG_FLUID_LIMITER_POSITIVITY(mhd, DG_FLUID_LIMITER_MHD, 2)
DG_FLUID_LIMITER_POSITIVITY(mhd, DG_FLUID_LIMITER_MHD, 3)
DG_FLUID_LIMITER_POSITIVITY(sr_mhd, DG_FLUID_LIMITER_SR_MHD, 1)
DG_FLUID_LIMITER_POSITIVITY(sr_mhd, DG_FLUID_LIMITER_SR_MHD, 2)
DG_FLUID_LIMITER_POSITIVITY(sr_mhd, DG_FLUID_LIMITER_SR_MHD, 3)
DG_FLUID_LIMITER_POSITIVITY(ten_moment, DG_FLUID_LIMITER_TEN_MOMENT, 1)
DG_FLUID_LIMITER_POSITIVITY(ten_moment, DG_FLUID_LIMITER_TEN_MOMENT, 2)
DG_FLUID_LIMITER_POSITIVITY(ten_moment, DG_FLUID_LIMITER_TEN_MOMENT, 3)
#undef DG_FLUID_LIMITER_POSITIVITY

// By system and cdim.
GKYL_CU_D static const dg_fluid_limiter_positivity_t
  dg_fluid_limiter_positivity_cells[DG_FLUID_LIMITER_NUM_SYSTEM][3] = {
    {dg_fluid_limiter_positivity_euler_1x, dg_fluid_limiter_positivity_euler_2x,
     dg_fluid_limiter_positivity_euler_3x},
    {dg_fluid_limiter_positivity_iso_euler_1x, dg_fluid_limiter_positivity_iso_euler_2x,
     dg_fluid_limiter_positivity_iso_euler_3x},
    {dg_fluid_limiter_positivity_ultra_rel_1x, dg_fluid_limiter_positivity_ultra_rel_2x,
     dg_fluid_limiter_positivity_ultra_rel_3x},
    {dg_fluid_limiter_positivity_sr_euler_1x, dg_fluid_limiter_positivity_sr_euler_2x,
     dg_fluid_limiter_positivity_sr_euler_3x},
    {dg_fluid_limiter_positivity_mhd_1x, dg_fluid_limiter_positivity_mhd_2x,
     dg_fluid_limiter_positivity_mhd_3x},
    {dg_fluid_limiter_positivity_sr_mhd_1x, dg_fluid_limiter_positivity_sr_mhd_2x,
     dg_fluid_limiter_positivity_sr_mhd_3x},
    {dg_fluid_limiter_positivity_ten_moment_1x, dg_fluid_limiter_positivity_ten_moment_2x,
     dg_fluid_limiter_positivity_ten_moment_3x}
};

// Set the kernels of the updater, from its system and its points.
GKYL_CU_D static void
dg_fluid_limiter_set_kernels(struct gkyl_dg_fluid_limiter *up)
{
  bool is_eos = up->system == DG_FLUID_LIMITER_SR_EULER;
  up->phys_scalar = dg_fluid_limiter_phys_scalar_kernels[up->cdim - 1];
  up->phys_vector = dg_fluid_limiter_phys_vector_kernels[up->cdim - 1];
  up->change_scalar = dg_fluid_limiter_change_scalar_kernels[up->cdim - 1];
  up->change_vector = dg_fluid_limiter_change_vector_kernels[up->cdim - 1];
  up->point_vals = up->num_face_dirs > 0 ? dg_fluid_limiter_nodes_kernels[up->cdim - 1] :
                                           dg_fluid_limiter_vertices_kernels[up->cdim - 1];
  up->positivity = dg_fluid_limiter_positivity_cells[up->system][up->cdim - 1];
  for (int d = 0; d < 3; ++d) {
    if (dg_fluid_limiter_is_mhd(up->system)) {
      int kind = up->system == DG_FLUID_LIMITER_SR_MHD;
      up->limit[d] = dg_fluid_limiter_mhd_kernels[kind][up->cdim - 1][d];
    } else if (up->system == DG_FLUID_LIMITER_TEN_MOMENT) {
      up->limit[d] = dg_fluid_limiter_ten_moment_kernels[up->cdim - 1][d];
    } else {
      up->limit[d] = is_eos ? dg_fluid_limiter_eos_kernels[up->cdim - 1][d] :
                              dg_fluid_limiter_param_kernels[up->system][up->cdim - 1][d];
    }
  }
}

// Range of the cells of conf_range and of one layer of cells beyond it in every direction.
static inline void
dg_fluid_limiter_ext_range(const struct gkyl_range *conf_range, struct gkyl_range *ext_range)
{
  int ext[GKYL_MAX_DIM];
  for (int d = 0; d < GKYL_MAX_DIM; ++d) {
    ext[d] = 1;
  }
  gkyl_range_extend(ext_range, conf_range, ext, ext);
}

// Host copy of an array of the node geometry (of the array itself on the host).
static inline struct gkyl_array *
dg_fluid_limiter_host_copy(const struct gkyl_array *arr)
{
  struct gkyl_array *arr_ho = gkyl_array_new(GKYL_USER, arr->esznc, arr->size);
  gkyl_array_copy(arr_ho, arr);
  return arr_ho;
}

// Geometry of the nodes of a cell (the values of a struct dg_fluid_limiter_geom) from the metric and
// the terms of the map there. basis_at_nodes holds basis function k over function 0 at node n, in
// element n num_nodes + k.
static inline void
dg_fluid_limiter_geom_set(
  int num_nodes, bool contra_b, const double *basis_at_nodes,
  const struct gkyl_gr_node_metric *metric, const struct gkyl_dg_map_vol *map, double *vals
)
{
  const double ex[3] = {1.0, 0.0, 0.0}, ey[3] = {0.0, 1.0, 0.0}, ez[3] = {0.0, 0.0, 1.0};
  const int comp[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
  struct dg_fluid_limiter_geom geom = dg_fluid_limiter_geom_at(num_nodes, contra_b, vals);
  double jac_sum = 0.0, coleg_sum[3][3] = {{0.0}}, coleg[3][3], coleg_b_sum[3][3] = {{0.0}};
  double *rjac = (double *)geom.rjac, *jac = (double *)geom.jac;
  for (int n = 0; n < num_nodes; ++n) {
    struct gkyl_gr_metric_point mp = {.lapse = metric[n].lapse};
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        mp.metric[i][j] = metric[n].metric[comp[i][j]];
      }
    }
    struct gkyl_gr_face_frame frame;
    gkyl_gr_metric_point_face_frame(&mp, ex, ey, ez, &frame);
    gkyl_gr_metric_point_recip_triple(
      frame.norm, frame.tau1, frame.tau2, coleg[0], coleg[1], coleg[2]
    );
    const double *leg[3] = {frame.norm, frame.tau1, frame.tau2};
    rjac[n] = map[n].rjac;
    jac[n] = 1.0 / map[n].rjac;
    jac_sum += jac[n];
    for (int a = 0; a < 3; ++a) {
      for (int i = 0; i < 3; ++i) {
        ((double *)geom.leg)[(3 * a + i) * num_nodes + n] = rjac[n] * leg[a][i];
        ((double *)geom.coleg)[(3 * a + i) * num_nodes + n] = jac[n] * coleg[a][i];
        coleg_sum[a][i] += jac[n] * coleg[a][i];
        if (contra_b) {
          ((double *)geom.leg_b)[(3 * a + i) * num_nodes + n] = rjac[n] * coleg[a][i];
          ((double *)geom.coleg_b)[(3 * a + i) * num_nodes + n] = jac[n] * leg[a][i];
          coleg_b_sum[a][i] += jac[n] * leg[a][i];
        }
      }
    }
  }
  double *avg_mat = (double *)geom.avg_mat;
  *(double *)geom.avg_fac = 1.0 / jac_sum;
  gkyl_gr_metric_point_recip_triple(
    coleg_sum[0], coleg_sum[1], coleg_sum[2], &avg_mat[0], &avg_mat[3], &avg_mat[6]
  );
  double *avg_mat_b = (double *)geom.avg_mat_b;
  if (contra_b) {
    gkyl_gr_metric_point_recip_triple(
      coleg_b_sum[0], coleg_b_sum[1], coleg_b_sum[2], &avg_mat_b[0], &avg_mat_b[3], &avg_mat_b[6]
    );
  }

  // The weights of the 2 Gauss-Legendre nodes per direction are 1.
  for (int k = 0; k < num_nodes; ++k) {
    double jac_k = 0.0, coleg_k[3][3] = {{0.0}}, coleg_b_k[3][3] = {{0.0}};
    for (int n = 0; n < num_nodes; ++n) {
      double phi = basis_at_nodes[n * num_nodes + k];
      jac_k += phi * jac[n];
      for (int a = 0; a < 3; ++a) {
        for (int i = 0; i < 3; ++i) {
          coleg_k[a][i] += phi * geom.coleg[(3 * a + i) * num_nodes + n];
          if (contra_b) {
            coleg_b_k[a][i] += phi * geom.coleg_b[(3 * a + i) * num_nodes + n];
          }
        }
      }
    }
    ((double *)geom.const_scalar)[k] = jac_k * geom.avg_fac[0];
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        ((double *)geom.const_vector)[(3 * i + j) * num_nodes + k] =
          coleg_k[0][i] * avg_mat[j] + coleg_k[1][i] * avg_mat[3 + j] +
          coleg_k[2][i] * avg_mat[6 + j];
        if (contra_b) {
          ((double *)geom.const_vector_b)[(3 * i + j) * num_nodes + k] =
            coleg_b_k[0][i] * avg_mat_b[j] + coleg_b_k[1][i] * avg_mat_b[3 + j] +
            coleg_b_k[2][i] * avg_mat_b[6 + j];
        }
      }
    }
  }
}

// Frames of the directions of a cell by their components along the legs of the last frame of its
// center, that of the coordinate directions.
static inline struct gkyl_wave_cell_geom
dg_fluid_limiter_center_frames(int cdim, const struct gkyl_gr_face_frame *center)
{
  const struct gkyl_gr_face_frame *coord = &center[cdim];
  double coleg[3][3];
  gkyl_gr_metric_point_recip_triple(
    coord->norm, coord->tau1, coord->tau2, coleg[0], coleg[1], coleg[2]
  );
  struct gkyl_wave_cell_geom frame = {.kappa = 1.0};
  for (int d = 0; d < cdim; ++d) {
    frame.lenr[d] = 1.0;
    for (int a = 0; a < 3; ++a) {
      for (int i = 0; i < 3; ++i) {
        frame.norm[d][a] += coleg[a][i] * center[d].norm[i];
        frame.tau1[d][a] += coleg[a][i] * center[d].tau1[i];
        frame.tau2[d][a] += coleg[a][i] * center[d].tau2[i];
      }
    }
  }
  return frame;
}

// Geometry of the nodes and, where the node geometry holds them, frames of the centers of the cells (host
// arrays of the updater) from the node geometry.
static inline void
dg_fluid_limiter_set_geom(
  struct gkyl_dg_fluid_limiter *up, const struct gkyl_basis *cbasis,
  const struct gkyl_dg_node_geom *node_geom
)
{
  // The basis functions at the interior Gauss-Legendre nodes (row-major).
  int nn = up->num_nodes, shape[GKYL_MAX_CDIM], idx[GKYL_MAX_CDIM];
  double basis_at_nodes[DG_FLUID_LIMITER_MAX_NNODE * DG_FLUID_LIMITER_MAX_NNODE];
  for (int d = 0; d < up->cdim; ++d) {
    shape[d] = 2;
  }
  struct gkyl_range nodes;
  gkyl_range_init_from_shape(&nodes, up->cdim, shape);
  for (int n = 0; n < nn; ++n) {
    double eta[GKYL_MAX_CDIM], *phi = &basis_at_nodes[n * nn];
    gkyl_sub_range_inv_idx(&nodes, n, idx);
    for (int d = 0; d < up->cdim; ++d) {
      eta[d] = gkyl_gauss_ordinates[2][idx[d]];
    }
    cbasis->eval(eta, phi);
    for (int k = nn - 1; k >= 0; --k) {
      phi[k] /= phi[0];
    }
  }

  struct gkyl_array *vol = dg_fluid_limiter_host_copy(node_geom->vol);
  struct gkyl_array *vol_map = dg_fluid_limiter_host_copy(node_geom->vol_map);
  long num_elem = vol->size;
  up->geom = gkyl_array_new(GKYL_DOUBLE, dg_fluid_limiter_geom_num(nn, up->contra_b), num_elem);
  for (long loc = 0; loc < num_elem; ++loc) {
    dg_fluid_limiter_geom_set(
      nn, up->contra_b, basis_at_nodes,
      (const struct gkyl_gr_node_metric *)gkyl_array_cfetch(vol, loc),
      (const struct gkyl_dg_map_vol *)gkyl_array_cfetch(vol_map, node_geom->map_stride * loc),
      (double *)gkyl_array_fetch(up->geom, loc)
    );
  }
  gkyl_array_release(vol);
  gkyl_array_release(vol_map);

  up->frame = 0;
  if (node_geom->center) {
    struct gkyl_array *center = dg_fluid_limiter_host_copy(node_geom->center);
    up->frame = gkyl_array_new(GKYL_USER, sizeof(struct gkyl_wave_cell_geom), num_elem);
    for (long loc = 0; loc < num_elem; ++loc) {
      *(struct gkyl_wave_cell_geom *)gkyl_array_fetch(up->frame, loc) =
        dg_fluid_limiter_center_frames(
          up->cdim, (const struct gkyl_gr_face_frame *)gkyl_array_cfetch(center, loc)
        );
    }
    gkyl_array_release(center);
  }
}

// Parameter of the eigensystem of a system without a general equation of state.
static inline double
dg_fluid_limiter_param(const struct gkyl_wv_eqn *eqn)
{
  switch (eqn->type) {
    case GKYL_EQN_EULER:
      return gkyl_wv_euler_gas_gamma(eqn);
    case GKYL_EQN_ISO_EULER:
      return gkyl_wv_iso_euler_vt(eqn);
    case GKYL_EQN_SR_ULTRA_REL_EULER:
    case GKYL_EQN_GR_ULTRA_REL_EULER: // Starts with the flat object, with its adiabatic index.
      return gkyl_wv_sr_ultra_rel_euler_gas_gamma(eqn);
    default:
      return 0.0;
  }
}

// Fill the updater (host object, without the kernels and the physical state) from the input.
static inline void
dg_fluid_limiter_set(struct gkyl_dg_fluid_limiter *up, const struct gkyl_dg_fluid_limiter_inp *inp)
{
  const struct gkyl_wv_eqn *eqn = inp->wv_eqn;
  const struct gkyl_dg_node_geom *node_geom = inp->node_geom;
  assert(inp->cbasis->poly_order == 1);
  assert(node_geom->num_quad == 2);
  assert(eqn->num_equations * node_geom->num_vol_nodes <= DG_FLUID_LIMITER_MAX_NCOMP);

  up->wv_eqn = gkyl_wv_eqn_acquire(eqn);
  up->system = dg_fluid_limiter_system_of(eqn->type);
  up->contra_b = eqn->type == GKYL_EQN_GR_MHD;
  // The general relativistic objects start with the flat object, with its equation of state.
  memset(&up->eos, 0, sizeof(up->eos));
  if (up->system == DG_FLUID_LIMITER_SR_EULER) {
    up->eos = container_of(eqn, struct wv_sr_euler, eqn)->eos;
  }
  up->param = dg_fluid_limiter_param(eqn);
  memset(&up->mhd, 0, sizeof(up->mhd));
  if (up->system == DG_FLUID_LIMITER_MHD) {
    up->mhd.divb = gkyl_wv_mhd_divergence_constraint(eqn);
    up->mhd.gas_gamma = gkyl_wv_mhd_gas_gamma(eqn);
    up->mhd.sqrt_mu0 = sqrt(gkyl_wv_mhd_mu0(eqn));
    up->mhd.rsqrt_mu0 = 1.0 / up->mhd.sqrt_mu0;
  }
  memset(&up->sr_mhd, 0, sizeof(up->sr_mhd));
  if (up->system == DG_FLUID_LIMITER_SR_MHD) {
    up->sr_mhd.divb = gkyl_wv_mhd_divergence_constraint(eqn);
    up->sr_mhd.eos = container_of(eqn, struct wv_sr_mhd, eqn)->eos;
  }
  memset(&up->ten_moment, 0, sizeof(up->ten_moment));
  if (up->system == DG_FLUID_LIMITER_TEN_MOMENT) {
    up->ten_moment.rp_type = gkyl_wv_ten_moment_rp_type(eqn);
  }
  up->cdim = inp->cbasis->ndim;
  up->num_equations = eqn->num_equations;
  up->num_nodes = node_geom->num_vol_nodes;
  up->limiter_fac = inp->limiter_fac == 0.0 ? 1.0 / sqrt(3.0) : inp->limiter_fac;
  up->stride = node_geom->stride;
  dg_fluid_limiter_set_geom(up, inp->cbasis, node_geom);

  // The points are the nodes of the cell and of its faces where the basis of the momentum varies in
  // a cell: in a chart, whose states carry sqrt(det gamma_ij) (gkyl_dg_node_geom).
  bool is_chart = node_geom->chart_src || node_geom->vol_gr_geom;
  up->positivity_eps = inp->positivity_eps == 0.0 ? 1.0e-2 : inp->positivity_eps;
  up->num_face_dirs = is_chart ? up->cdim : 0;
  // The kernels of the face points read as many nodes per direction of a face as in the volume.
  assert(!is_chart || node_geom->num_surf_quad == node_geom->num_quad);
  // The states of the face points carry the Jacobian (dg_fluid_limiter_point_states), which the
  // margin of MHD does not take as a factor.
  assert(!(is_chart && up->system == DG_FLUID_LIMITER_MHD));
  // The second moment of the ten-moment system is a tensor that the frames of a chart (or of
  // mapc2p) rotate: the system has its components as scalars, along the coordinate axes.
  assert(!(up->system == DG_FLUID_LIMITER_TEN_MOMENT && (is_chart || node_geom->is_mapped)));
  up->num_points = up->num_nodes + 2 * up->num_face_dirs * node_geom->num_surf_nodes;
  assert(up->num_points <= DG_FLUID_LIMITER_MAX_NPOINT);
  up->face = gkyl_array_acquire(node_geom->face);
  for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
    up->axis[e] = inp->axis[e];
  }
  assert(
    inp->excision_bc == GKYL_DG_FLUID_FLUX_BC_NONE ||
    inp->excision_bc == GKYL_DG_FLUID_FLUX_BC_COPY ||
    inp->excision_bc == GKYL_DG_FLUID_FLUX_BC_REFLECT
  );
  up->excision_is_wall = inp->excision_bc == GKYL_DG_FLUID_FLUX_BC_REFLECT;
  up->excision_is_held = inp->mask && inp->excision_bc == GKYL_DG_FLUID_FLUX_BC_NONE;
}
