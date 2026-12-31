#pragma once

#include <gkyl_eqn_type.h>
#include <gkyl_ref_count.h>
#include <gkyl_util.h>
#include <gkyl_evalf_def.h>

// Flux type for use in wave/qfluct methods. The low-order flux has (at most) two waves, in the first
// two places of the waves and speeds: wave_prop reads only those with force_low_order_flux, and in
// its positivity sweep the others start at zero.
enum gkyl_wv_flux_type { GKYL_WV_HIGH_ORDER_FLUX, GKYL_WV_LOW_ORDER_FLUX };

// Boundary condition of the surface of the masked (excised) cells of a spacetime, for the equation
// objects that read the mask in their wave functions: the state of the masked side of a face
// between a masked and an unmasked cell. A masked cell takes no fluctuation.
enum gkyl_wv_excision_bc {
  GKYL_WV_EXCISION_COPY = 0, // The state of the unmasked cell: an outflow boundary.
  GKYL_WV_EXCISION_REFLECT, // The image of the unmasked cell in a wall at rest in the coordinates.
  GKYL_WV_EXCISION_ABSORB, // No state: waves leave and none enter.
  GKYL_WV_EXCISION_FIXED_FUNC // The state the masked cell holds.
};

// Forward declare for use in function pointers
struct gkyl_wv_eqn;
struct gkyl_wave_cell_geom;

// The functions of an equation that act at a face take the face as the geometry record that holds
// it, geom (the record of the cell whose lower face it is), and its direction, dir: its frame
// (norm, tau1, tau2), its area factor lenr and the shift of a spacetime through it. The states
// they take are in the frame of the face unless stated otherwise. An equation of flat space reads
// the face in its flux function only (the area factor).

// Function pointer to compute waves from RP solver
typedef double (*wv_waves_t)(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *delta, const double *ql, const double *qr, double phil,
  double phir, double *waves, double *speeds
);

// Function pointer to compute q-fluctuations from waves
typedef void (*wv_qfluct_t)(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *ql, const double *qr, double phil, double phir,
  const double *waves, const double *speeds, double *amdq, double *apdq
);

// Function pointer to compute jump in flux. Returns absolute maximum
// wave-speed
typedef double (*wv_flux_jump_t)(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, const double *ql,
  const double *qr, double *flux_jump
);

// Function pointer to check if invariant domain is preserved: the state q is in the global frame,
// and an equation that uses the geometry of the face checks it in the frame of the face.
typedef bool (*wv_check_inv)(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, const double *q
);

// Function pointer to compute maximum speed given local state: the state q is in the global
// frame, and an equation that uses the geometry of the face gives the largest speed through the
// face.
typedef double (*wv_max_speed_t)(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, const double *q
);

// Function pointer to rotate conserved variables to local
// tangent-normal frame: tau1 X tau2 = norm
typedef void (*wv_rotate_to_local)(
  const struct gkyl_wv_eqn *eqn, const double *tau1, const double *tau2, const double *norm,
  const double *qglobal, double *qlocal
);

// Function pointer to rotate conserved variables to local
// tangent-normal frame: tau1 X tau2 = norm
typedef void (*wv_rotate_to_global)(
  const struct gkyl_wv_eqn *eqn, const double *tau1, const double *tau2, const double *norm,
  const double *qlocal, double *qglobal
);

// Function pointer to compute diagnostic variables from conserved
// variables
typedef void (*wv_cons_to_diag)(const struct gkyl_wv_eqn *eqn, const double *qin, double *diag);

// Function pointer to compute the forcing/source term vector, the rate of change of the state by
// the source of the equation (for solvers that add it to the rate of a stage).
typedef void (*wv_source_func_t)(const struct gkyl_wv_eqn *eqn, const double *qin, double *sout);

// Function pointer to advance a state over a time step by the source of the equation alone, the
// solution of dq/dt = source(q) (for solvers that split the source from the transport).
typedef void (*wv_source_step_t)(const struct gkyl_wv_eqn *eqn, double dt, double *q);

// Function pointer to compute the flux of a state through the face in direction dir of a geometry
// record, per unit area of the face in the computational coordinates, in the local frame of the
// face.
typedef void (*wv_flux_t)(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  const double *qlocal, double *flux
);

// Limiter function of a ratio r of consecutive jumps; type selects the limiter of the solver.
typedef double (*wv_limiter_func_t)(double r, int type);

// Function to limit all the waves of a face together (all num_waves of them), with one factor per
// variable shared by every wave instead of one factor per wave. Limiting the waves independently
// breaks the relations between them: as an example, we do not want to limit the Lax waves
// independently as this can cause spurious numerical asymmetries (the two waves of the pair move at
// opposite speeds and neither has an upwind side). The waves of a divergence scheme, and the
// correction waves of a characteristic decomposition, likewise carry parts that cancel in their
// sum. The equation takes the factor of each variable from both neighbouring faces (it knows which
// components are scalars and which form a vector or a tensor): the waves of a variable are scaled
// by the smaller of the limiter function of their projections on the waves of the same variable of
// the two neighbouring faces (wavesl, wavesr), at most 1. The limited waves go to waves_out.
typedef void (*wv_joint_limiter_t)(
  const struct gkyl_wv_eqn *eqn, wv_limiter_func_t limiter, int type, const double *wavesl,
  const double *waves, const double *wavesr, double *waves_out
);

// Function to give the weight of each component of the state in the scalar product of two waves
// (num_equations weights), for solvers that compare waves by it (the wave limiter). An equation
// whose components are held in different units sets it so that the product does not depend on a
// constant of the unit system.
typedef void (*wv_limiter_weights_t)(const struct gkyl_wv_eqn *eqn, double *weights);

// Function to split a vector of the local frame of a face into its parts in the characteristic
// fields of a state, and to give
// the speeds of the fields in the frame, as the speeds of the waves of the equation (a solver
// maps them to the speeds through the face). The parts are num_equations vectors of
// num_equations components, part p at parts + p num_equations: each is an eigenvector of the
// Jacobian of the flux in the frame at the state, with the speed p as its eigenvalue, and they
// add up to the vector. Only an equation whose characteristic fields span the Jacobian of its
// whole flux sets it; one whose fields are those of a part of the flux gives the product with
// the whole Jacobian instead, flux_jac_vec_func.
typedef void (*wv_char_parts_t)(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  const double *qstate, const double *vlocal, double *parts, double *speeds
);

// Function to give the product of the Jacobian of the flux in the local frame of a face with a
// vector, as the characteristic speeds: a solver maps it to the product with the Jacobian of the
// flux through the face, lenr times it minus the shift times the vector.
typedef void (*wv_flux_jac_vec_t)(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  const double *qlocal, const double *vlocal, double *out
);

// Function to correct a cell after a sweep of a solver along the grid direction dir: it adds to the
// state of the cell after the sweep, qout, the terms of second order in the time step that neither
// the waves of the sweep nor the flux of the cell through its own faces hold (those of the
// components advanced by fluctuations alone, without a flux), from the state of the cell before
// the sweep, qin. geom_lo and geom_up are the geometry records that hold the lower and the upper
// face of the cell along dir (those of the cell and of the next cell), extent is the vector from
// the centre of the lower face to the centre of the upper one, and dtdx the time step over the
// grid spacing along dir.
typedef void (*wv_sweep_corr_t)(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom_lo,
  const struct gkyl_wave_cell_geom *geom_up, int dir, const double *extent, double dtdx,
  const double *qin, double *qout
);

struct gkyl_wv_eqn {
  enum gkyl_eqn_type type; // Equation type
  int num_equations; // number of equations in system
  int num_waves; // number of waves in system
  int num_diag; // number of diagnostic variables

  wv_waves_t waves_func; // function to compute waves and speeds
  wv_qfluct_t qfluct_func; // function to compute q-fluctuations
  wv_qfluct_t ffluct_func; // function to compute f-fluctuations

  wv_flux_jump_t flux_jump; // function to compute jump in flux

  wv_check_inv check_inv_func; // function to check invariant domains
  wv_max_speed_t max_speed_func; // function to compute max-speed
  wv_rotate_to_local rotate_to_local_func; // function to rotate to local frame
  wv_rotate_to_global rotate_to_global_func; // function to rotate to global frame

  wv_bc_func_t wall_bc_func; // function to apply wall BC
  wv_bc_func_t no_slip_bc_func; // function to apply no-slip BC

  wv_cons_to_diag cons_to_diag; // function for diagnostic variables

  wv_source_func_t source_func; // function for computing the forcing/source term vector.
  // Optional (0 for an equation whose source no solver splits from the transport). Advances a
  // state by the source of the equation over a time step.
  wv_source_step_t source_step_func;

  // Optional. With it a solver advances a cell by the difference of the fluxes of its two faces
  // where the geometry varies: the fluctuations of a face are measured against the flux of each
  // cell's state at the geometry of that face, and the flux of the cell's state through its own
  // two faces makes up the difference.
  wv_flux_t flux_func; // function to compute the flux of a state through a face

  // Optional (0 to limit the waves one by one). Limits all the waves of a face together, with one
  // factor per variable for every wave (wv_joint_limiter_t).
  wv_joint_limiter_t joint_limiter_func;
  // Optional (0 for unit weights). Weights of the components in the scalar product of two waves.
  wv_limiter_weights_t limiter_weights_func;
  // Parts of a vector in the characteristic fields of a state, and their speeds
  // (wv_char_parts_t): of an equation whose characteristic fields span the Jacobian of its whole
  // flux (0 otherwise). A solver needs it, or flux_jac_vec_func, where the geometry of the faces
  // varies.
  wv_char_parts_t char_parts_func;
  // Product of the Jacobian of the flux with a vector, for an equation whose characteristic
  // fields are those of a part of its flux (the flux of MHD at a fixed normal field, the flux of
  // Maxwell's equations in a spacetime without the shift along the face, the flux of the Einstein
  // equations at a fixed metric, lapse and shift); 0 for an equation with
  // char_parts_func, which gkyl_wv_eqn_char_jac_vec serves. A solver does not limit the parts of
  // such an equation as waves of its flux.
  wv_flux_jac_vec_t flux_jac_vec_func;
  // Optional (0 for none). Correction of a cell after each sweep of a solver (wv_sweep_corr_t).
  wv_sweep_corr_t sweep_corr_func;

  struct gkyl_wv_embed_geo *embed_geo;

  uint32_t flags;
  struct gkyl_ref_count ref_count; // reference count
  struct gkyl_wv_eqn *on_dev; // pointer to itself or device data
};

/**
 * Joint limiting of all the waves of a face for a state made of variables stored one after the
 * other: variable b holds components var_start[b] to var_start[b + 1] - 1 (one component for a
 * scalar, three for a vector, nine for a tensor), and var_start[num_vars] is the number of
 * components. For each variable, with r_l and r_r the scalar products of its part of all the waves
 * of the face with the same part of the waves of the two neighbouring faces, divided by its scalar
 * product with itself, every wave is scaled by min(1, limiter(r_l), limiter(r_r)). The ratios are
 * those of the quantities that are scaled: a variable whose waves are at round-off takes a factor
 * that acts on round-off, whatever the jump of the state (the sum of the waves).
 *
 * @param num_vars Number of variables.
 * @param var_start First component of each variable, and the number of components.
 * @param num_waves Number of waves.
 * @param limiter Limiter function.
 * @param type Limiter choice passed to the limiter function.
 * @param wavesl Waves of the neighbouring face on the lower side, one after the other.
 * @param waves Waves of the face.
 * @param wavesr Waves of the neighbouring face on the upper side.
 * @param waves_out On output, the limited waves of the face (not an alias of the inputs).
 */
GKYL_CU_DH static inline void
gkyl_wv_eqn_joint_limit_vars(
  int num_vars, const int *var_start, int num_waves, wv_limiter_func_t limiter, int type,
  const double *wavesl, const double *waves, const double *wavesr, double *GKYL_RESTRICT waves_out
)
{
  int meqn = var_start[num_vars];
  for (int b = 0; b < num_vars; ++b) {
    double norm2 = 0.0, dotl = 0.0, dotr = 0.0;
    for (int w = 0; w < num_waves; ++w) {
      for (int c = var_start[b]; c < var_start[b + 1]; ++c) {
        double wc = waves[w * meqn + c];
        norm2 += wc * wc;
        dotl += wavesl[w * meqn + c] * wc;
        dotr += wavesr[w * meqn + c] * wc;
      }
    }
    double fac = 1.0;
    if (norm2 > 0.0) {
      double fac_l = limiter(dotl / norm2, type), fac_r = limiter(dotr / norm2, type);
      fac = fac_l < fac_r ? fac_l : fac_r;
      fac = fac < 1.0 ? fac : 1.0;
    }
    for (int w = 0; w < num_waves; ++w) {
      for (int c = var_start[b]; c < var_start[b + 1]; ++c) {
        waves_out[w * meqn + c] = fac * waves[w * meqn + c];
      }
    }
  }
}

/**
 * Check if equation is on device.
 *
 * @param eqn Equation to check
 * @return true if eqn on device, false otherwise
 */
bool gkyl_wv_eqn_is_cu_dev(const struct gkyl_wv_eqn *eqn);

/**
 * Acquire pointer to equation object. Delete using the release()
 * method
 *
 * @param eqn Equation object.
 * @return Acquired eqn obj pointer
 */
struct gkyl_wv_eqn *gkyl_wv_eqn_acquire(const struct gkyl_wv_eqn *eqn);

/**
 * Default function to convert conserved vars to diagostics: for many
 * eqn systems the conserved vara are the diagnostics one wishes to
 * compute.
 */
GKYL_CU_DH static inline void
gkyl_default_cons_to_diag(const struct gkyl_wv_eqn *eqn, const double *qin, double *diag)
{
  for (int i = 0; i < eqn->num_equations; ++i) {
    diag[i] = qin[i];
  }
}

/**
* Default function to compute forcing/source term vector: assumes that the system of equations being solved is strictly homogeneous
* (i.e. source-free).
*
* @param eqn Base equation object.
* @param qin Conserved variable vector (input).
* @param sout Forcing/source term vector (output).
*/
GKYL_CU_DH static inline void
gkyl_default_source_func(const struct gkyl_wv_eqn *eqn, const double *qin, double *sout)
{
  for (int i = 0; i < eqn->num_equations; i++) {
    sout[i] = 0.0;
  }
}

/**
 * Compute waves and speeds from left/right conserved variables. The
 * 'waves' array has size num_equations X num_waves in length. The 'm'
 * wave (m = 0 ... num_waves-1) is stored starting at location
 * waves[m*num_equations].
 *
 * @param eqn Equation object
 * @param geom Geometry record that holds the face.
 * @param dir Direction of the face.
 * @param delta Jump across interface to split
 * @param ql Conserved variables on left of interface
 * @param qr Conserved variables on right of interface
 * @param waves On output, waves
 * @param speeds On output wave speeds[num_wave]
 * @return Maximum wave speed.
 */
GKYL_CU_DH static inline double
gkyl_wv_eqn_waves(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *delta, const double *ql, const double *qr,
  const double phil, const double phir, double *waves, double *speeds
)
{
  return eqn->waves_func(eqn, geom, dir, type, delta, ql, qr, phil, phir, waves, speeds);
}

/**
 * Compute waves and speeds from left/right conserved variables. The
 * 'waves' array has size num_equations X num_waves in length. The 'm'
 * wave (m = 0 ... num_waves-1) is stored starting at location
 * waves[m*num_equations].
 *
 * @param eqn Equation object
 * @param geom Geometry record that holds the face.
 * @param dir Direction of the face.
 * @param ql Conserved variables on left of interface
 * @param qr Conserved variables on right of interface
 * @param waves Waves computed from waves() method
 * @param speeds Wave speeds[num_wave]
 * @param amdq On output, the left-going fluctuations.
 * @param apdq On output, the right-going fluctuations.
 */
GKYL_CU_DH static inline void
gkyl_wv_eqn_qfluct(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *ql, const double *qr, const double phil,
  const double phir, const double *waves, const double *speeds, double *amdq, double *apdq
)
{
  eqn->qfluct_func(eqn, geom, dir, type, ql, qr, phil, phir, waves, speeds, amdq, apdq);
}

/**
 * See signature for gkyl_wv_eqn_qfluct. This function computes the
 * fluctuations using f-waves rather than q-waves.
 */
GKYL_CU_DH static inline void
gkyl_wv_eqn_ffluct(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  enum gkyl_wv_flux_type type, const double *ql, const double *qr, const double phil,
  const double phir, const double *waves, const double *speeds, double *amdq, double *apdq
)
{
  eqn->ffluct_func(eqn, geom, dir, type, ql, qr, phil, phir, waves, speeds, amdq, apdq);
}

/**
 * Compute jump in flux given two conserved variable states.
 *
 * @param eqn Equation object
 * @param geom Geometry record that holds the face.
 * @param dir Direction of the face.
 * @param ql Conserved variables on left
 * @param qr Conserved variables on right
 * @param flux_jump Jump in flux (F(qr)-F(ql))
 * @return Maximum wave speed for states qr and ql.
 */
GKYL_CU_DH static inline double
gkyl_wv_eqn_flux_jump(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, const double *ql,
  const double *qr, double *flux_jump
)
{
  return eqn->flux_jump(eqn, geom, dir, ql, qr, flux_jump);
}

/**
 * Check invariant domain of equation system (e.g., pressure > 0.0)
 *
 * @param eqn Equation object
 * @param geom Geometry record that holds the face.
 * @param dir Direction of the face.
 * @param q Conserved variables
 * @return boolean (true if invariant domain is satisfied, false if not)
 */
GKYL_CU_DH static inline bool
gkyl_wv_eqn_check_inv(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, const double *q
)
{
  return eqn->check_inv_func(eqn, geom, dir, q);
}

/**
 * Compute waves and speeds from left/right conserved variables. The
 * 'waves' array has size num_equations X num_waves in length. The 'm'
 * wave (m = 0 ... num_waves-1) is stored starting at location
 * waves[m*num_equations].
 *
 * @param eqn Equation object
 * @param geom Geometry record that holds the face.
 * @param dir Direction of the face.
 * @param q Conserved variables
 * @return maximum wave-speed in direction 'dir'
 */
GKYL_CU_DH static inline double
gkyl_wv_eqn_max_speed(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, const double *q
)
{
  return eqn->max_speed_func(eqn, geom, dir, q);
}

/**
 * Rotate state (conserved/primitive) vector to local tangent-normal coordinate frame.
 *
 * @param eqn Equation object
 * @param tau1 Tangent vector
 * @param tau2 Tangent vector
 * @param norm Normal vector such that norm = tau1 x tau2
 * @param qglobal State vector in global coordinates
 * @param qlocal State vector in local coordinates
 */
GKYL_CU_DH static inline void
gkyl_wv_eqn_rotate_to_local(
  const struct gkyl_wv_eqn *eqn, const double *tau1, const double *tau2, const double *norm,
  const double *GKYL_RESTRICT qglobal, double *GKYL_RESTRICT qlocal
)
{
  eqn->rotate_to_local_func(eqn, tau1, tau2, norm, qglobal, qlocal);
}

/**
 * Rotate state (conserved/primitive) vector to global coordinate frame.
 *
 * @param eqn Equation object
 * @param tau1 Tangent vector
 * @param tau2 Tangent vector
 * @param norm Normal vector such that norm = tau1 x tau2
 * @param qlocal State vector in local coordinates
 * @param qglobal State vector in local coordinates
 */
GKYL_CU_DH static inline void
gkyl_wv_eqn_rotate_to_global(
  const struct gkyl_wv_eqn *eqn, const double *tau1, const double *tau2, const double *norm,
  const double *GKYL_RESTRICT qlocal, double *GKYL_RESTRICT qglobal
)
{
  eqn->rotate_to_global_func(eqn, tau1, tau2, norm, qlocal, qglobal);
}

/**
* Compute forcing/source term vector from conserved variables.
*
* @param eqn Base equation object.
* @param qin Conserved variable vector (input).
* @param sout Forcing/source term vector (output).
*/
GKYL_CU_DH static inline void
gkyl_wv_eqn_source(const struct gkyl_wv_eqn *eqn, const double *qin, double *sout)
{
  eqn->source_func(eqn, qin, sout);
}

/**
 * Advance a state over a time step by the source of the equation alone.
 *
 * @param eqn Base equation object.
 * @param dt Time step.
 * @param q Conserved variable vector; updated in place.
 */
GKYL_CU_DH static inline void
gkyl_wv_eqn_source_step(const struct gkyl_wv_eqn *eqn, double dt, double *q)
{
  eqn->source_step_func(eqn, dt, q);
}

/**
 * Product of the Jacobian of the flux in the local frame of a face with a vector, from the
 * characteristic fields of the state, the sum of the parts of the vector times their speeds: the
 * product of wv_flux_jac_vec_t for an equation with char_parts_func.
 *
 * @param eqn Equation object.
 * @param geom Geometry record that holds the face.
 * @param dir Direction of the face.
 * @param qlocal State in the local frame.
 * @param vlocal Vector in the local frame.
 * @param out On output, the product in the local frame (not an alias of the inputs).
 */
GKYL_CU_DH static inline void
gkyl_wv_eqn_char_jac_vec(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir,
  const double *qlocal, const double *vlocal, double *out
)
{
  int meqn = eqn->num_equations;
  double parts[meqn * meqn], speeds[meqn];
  eqn->char_parts_func(eqn, geom, dir, qlocal, vlocal, parts, speeds);
  for (int m = 0; m < meqn; ++m) {
    out[m] = 0.0;
  }
  for (int p = 0; p < meqn; ++p) {
    for (int m = 0; m < meqn; ++m) {
      out[m] += speeds[p] * parts[p * meqn + m];
    }
  }
}

/**
 * Delete equation object
 *
 * @param eqn Equation object to delete.
 */
void gkyl_wv_eqn_release(const struct gkyl_wv_eqn *eqn);
