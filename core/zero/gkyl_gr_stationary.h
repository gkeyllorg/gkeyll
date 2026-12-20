#pragma once

#include <gkyl_chart.h>

// Stationary states of matter and fields in a stationary spacetime. A state is evaluated at a
// point of a chart of the spacetime in a form that does not depend on the solver: scalars of the
// rest frame of the matter and the spatial contravariant components U^i of its four-velocity in
// the chart, the electric and magnetic fields of the normal observers, or a distribution as a
// function of the constants of the motion of a particle. A solver converts these to its own
// variables with its own metric.

// Identifiers of the states.
enum gkyl_gr_stationary_id {
  // Gas at rest with respect to the observers at rest in the coordinates, with uniform specific
  // entropy: h sqrt(-g_tt) is uniform, h the specific enthalpy. Any stationary spacetime, where
  // g_tt < 0.
  GKYL_GR_STATIONARY_HYDROSTATIC = 0,
  // Juttner gas at rest with respect to the same observers in global thermal equilibrium (Tolman):
  // T sqrt(-g_tt) is uniform, and so is the chemical potential times sqrt(-g_tt). The distribution
  // is A exp(-E / T_inf), E the energy of a particle.
  GKYL_GR_STATIONARY_TOLMAN,
  // Adiabatic flow along the first direction of the caller on a slab whose metric depends on that
  // direction only and has no component between it and the other two:
  // sqrt(-g) rho U^x = -Mdot and h u_t = -B are uniform.
  GKYL_GR_STATIONARY_SLAB_INFLOW,
  // Adiabatic spherical accretion onto a black hole without spin through a sonic radius (Michel):
  // r^2 rho U^r = -Mdot and h u_t = -B, supersonic inside the sonic radius, subsonic outside.
  // At the sonic radius the two branches meet in a double root, found there to the square root of
  // round-off.
  GKYL_GR_STATIONARY_MICHEL,
  // Accretion of a stiff gas (p = e) onto a black hole of any spin at rest in the gas (Petrich,
  // Shapiro and Teukolsky 1988): 2 sqrt(e) u_mu is the gradient of psi = -psi_t t + G(r), with
  // t the ingoing Kerr time, G' = 2 M psi_t / (r - r-) and psi_t = 2 sqrt(e) far from the hole.
  GKYL_GR_STATIONARY_PETRICH_SHAPIRO_TEUKOLSKY,
  // Vacuum field of a black hole in a magnetic field uniform far from it and along its axis
  // (Wald 1974): the potential A_mu = (B_0 / 2) (psi_mu + 2 a eta_mu), psi and eta the generators
  // of the rotations about the axis and of the time translations.
  GKYL_GR_STATIONARY_WALD,
  // Collisionless ring of bound orbits around a black hole: the distribution
  // n_0 exp(-(E - E_c(L)) / T) exp(-(L - L_c)^2 / (2 m^2 sigma^2)), with E_c(L) the energy of the
  // circular equatorial orbit of angular momentum L about the axis and L_c that of the orbit of a
  // given radius; zero where no stable circular orbit has the angular momentum L.
  GKYL_GR_STATIONARY_RING_ORBITS
};

// Equations of state of the gas.
enum gkyl_gr_stationary_eos {
  // Ideal gas with rest mass, p = (gas_gamma - 1) (e - rho).
  GKYL_GR_STATIONARY_EOS_IDEAL = 0,
  // Gas without rest mass, p = (gas_gamma - 1) e.
  GKYL_GR_STATIONARY_EOS_ULTRA_REL,
  // Juttner gas of particles of one mass (Synge): h = K_3(m / T) / K_2(m / T). Thermal
  // quantities lose digits in proportion to m / T.
  GKYL_GR_STATIONARY_EOS_SYNGE
};

// Input of gkyl_gr_stationary_new. A state reads the members that its description names.
struct gkyl_gr_stationary_inp {
  enum gkyl_gr_stationary_id id; // State.
  // Chart, spacetime and coordinates of the directions of the caller. Without a rotation of the
  // frame.
  struct gkyl_chart_metric_ctx chart_ctx;

  enum gkyl_gr_stationary_eos eos; // Equation of state of the gas.
  double gas_gamma; // Adiabatic index (ideal and ultra-relativistic gases).
  double mass; // Mass of a particle (number densities, temperatures and distributions).

  // Point of the reference state, in the coordinates of the caller (hydrostatic, Tolman and slab
  // inflow).
  double ref_point[3];
  // Rest-mass density, or the energy density of the ultra-relativistic gas: at the reference
  // point (hydrostatic, Tolman, slab inflow) or at the sonic radius (Michel).
  double ref_dens;
  // Pressure at the reference point (hydrostatic, Tolman, slab inflow; not the ultra-relativistic
  // gas).
  double ref_pres;
  double ref_vel; // U^x at the reference point (slab inflow).

  // Sonic radius (Michel; the ultra-relativistic gas has it at M (3 gas_gamma - 2) /
  // (2 (gas_gamma - 1))).
  double sonic_radius;
  // Michel on a black hole with spin: the gas of the flow of the hole without spin at the
  // Boyer-Lindquist radius (density, pressure and the energy h u_t), falling in with
  // u_phi = u_theta = 0. It is the same gas in every coordinate system of the hole, is not
  // stationary and relaxes; it exists where (r^2 + a^2)^2 u_t^2 >= Delta (Sigma + a^2 sin^2(theta)
  // u_t^2).
  bool michel_relax_spin;

  double energy_inf; // Energy density far from the hole (Petrich, Shapiro and Teukolsky).
  double field_inf; // Magnetic field B_0 far from the hole (Wald).
  // Magnetic field along the flow of a fluid state, for an MHD species (0: none): the ratio k of
  // the densitized field to the rest-mass flux, sqrt(gamma) B^i = k sqrt(-g) rho U^i, so that
  // B^i = k alpha rho U^i. Frozen into the stationary flow and without divergence, it is
  // stationary; it is an exact solution with the flow where it is a vacuum field (no current):
  // the uniform field of the slab inflow and the monopole of Michel on a hole without spin.
  double flow_field;

  double ring_dens; // Amplitude n_0 of the distribution (ring orbits).
  double ring_radius; // Boyer-Lindquist radius of the central circular orbit (ring orbits).
  double ring_temp; // Energy spread T about the circular orbits (ring orbits).
  // Width sigma of the specific angular momentum L / m about that of the central orbit (ring
  // orbits).
  double ring_width;
};

// Object type.
typedef struct gkyl_gr_stationary gkyl_gr_stationary;

/**
 * Create a new stationary state.
 *
 * @param inp Input parameters.
 * @return New stationary state. Delete it with gkyl_gr_stationary_release.
 */
struct gkyl_gr_stationary *gkyl_gr_stationary_new(const struct gkyl_gr_stationary_inp *inp);

/**
 * Number of values gkyl_gr_stationary_eval_fluid sets: 4 for the ultra-relativistic gas, else 5.
 *
 * @param stationary Stationary state.
 * @return Number of values.
 */
int gkyl_gr_stationary_num_fluid(const struct gkyl_gr_stationary *stationary);

/**
 * Fluid of a state at a point, for updaters that take an evalf_t: rest-mass density, the spatial
 * components U^i of the four-velocity along the directions of the caller and the pressure
 * (5 values), or for the ultra-relativistic gas the energy density and U^i (4 values). For the
 * hydrostatic, Tolman, slab inflow, Michel and Petrich, Shapiro and Teukolsky states.
 *
 * @param t Time.
 * @param xn Coordinates of the point (ndim of the chart context of them).
 * @param fout On output, the fluid.
 * @param ctx Pointer to the struct gkyl_gr_stationary.
 */
void gkyl_gr_stationary_eval_fluid(double t, const double *xn, double *fout, void *ctx);

/**
 * Local thermal equilibrium of a state at a point, for updaters that take an evalf_t: number
 * density, the spatial components U^i of the four-velocity along the directions of the caller and
 * the temperature (5 values). For the states of gkyl_gr_stationary_eval_fluid, except with the
 * ultra-relativistic gas.
 *
 * @param t Time.
 * @param xn Coordinates of the point (ndim of the chart context of them).
 * @param fout On output, the equilibrium.
 * @param ctx Pointer to the struct gkyl_gr_stationary.
 */
void gkyl_gr_stationary_eval_lte(double t, const double *xn, double *fout, void *ctx);

/**
 * Electromagnetic field of a state at a point, for updaters that take an evalf_t: the electric
 * field D^i and the magnetic field B^i of the normal observers, contravariant along the directions
 * of the caller (6 values). For the Wald state.
 *
 * @param t Time.
 * @param xn Coordinates of the point (ndim of the chart context of them).
 * @param fout On output, the field.
 * @param ctx Pointer to the struct gkyl_gr_stationary.
 */
void gkyl_gr_stationary_eval_field(double t, const double *xn, double *fout, void *ctx);

/**
 * Generator of the rotations about the axis of the hole of a state at a point, for updaters that
 * take an evalf_t: its contravariant components along the directions of the caller (3 values).
 * The angular momentum of a particle about the axis is L = p_i psi^i. For states on the
 * spacetime of a black hole.
 *
 * @param t Time.
 * @param xn Coordinates of the point (ndim of the chart context of them).
 * @param fout On output, the generator.
 * @param ctx Pointer to the struct gkyl_gr_stationary.
 */
void gkyl_gr_stationary_eval_rot(double t, const double *xn, double *fout, void *ctx);

/**
 * Whether a state is given as a distribution of the constants of the motion of a particle
 * (gkyl_gr_stationary_distf): the Tolman and ring orbits states.
 *
 * @param stationary Stationary state.
 * @return Whether the state has a distribution.
 */
bool gkyl_gr_stationary_is_distf(const struct gkyl_gr_stationary *stationary);

/**
 * Distribution of a state for a particle with given constants of its motion, a density in the
 * covariant momenta p_i. For the Tolman and ring orbits states.
 *
 * @param stationary Stationary state.
 * @param energy Energy E = -p_t of the particle (gkyl_gr_metric_point_energy).
 * @param ang_mom Angular momentum L = p_i psi^i about the axis of the hole (not read by Tolman).
 * @return Distribution.
 */
double gkyl_gr_stationary_distf(
  const struct gkyl_gr_stationary *stationary, double energy, double ang_mom
);

/**
 * Delete a stationary state.
 *
 * @param stationary Stationary state to delete.
 */
void gkyl_gr_stationary_release(struct gkyl_gr_stationary *stationary);
