#pragma once

// Private header, not for direct use in user code

#include <math.h>
#include <stdint.h>
#include <string.h>
#include <gkyl_array.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wave_prop.h>
#include <gkyl_wv_eqn.h>

// Largest number of equations for which the updater computes the geometry terms
// (is_geom_varying). It sets the size of their work arrays.
#define GKYL_WAVE_PROP_MAX_GEOM_EQN 10

// Largest numbers of equations and waves of the fused cell update of the device. They set the
// size of the work arrays of each thread.
#define GKYL_WAVE_PROP_FUSED_MAX_EQN 10
#define GKYL_WAVE_PROP_FUSED_MAX_WAVES 6

struct gkyl_wave_prop {
  struct gkyl_rect_grid grid; // grid object
  int ndim; // number of dimensions
  int num_up_dirs; // number of update directions
  int update_dirs[GKYL_MAX_DIM]; // directions to update
  enum gkyl_wave_limiter limiter; // limiter to use
  double cfl; // CFL number
  const struct gkyl_wv_eqn *equation; // equation object

  bool force_low_order_flux; // only use Lax flux
  bool check_inv_domain; // flag to indicate if invariant domains are checked

  enum gkyl_wave_split_type split_type; // type of splitting to use

  struct gkyl_wave_geom *geom; // geometry object
  struct gkyl_range update_range_ext; // range of the arrays (cells and ghost cells)
  struct gkyl_comm *comm; // communcator

  struct gkyl_range update_range; // range of the cells to update (default: the whole grid)

  // has_geom_flux: the update includes the flux of each cell state through the two faces of the
  // cell. has_geom_face_corr: the second-order correction includes the geometry terms.
  bool has_geom_flux, has_geom_face_corr;
  // number of ghost layers that hold geom_flux
  int num_geom_flux_ghost;
  // Wall edges and physical-boundary edges of the grid, lower and upper (see
  // gkyl_wave_prop_inp). They are false unless has_geom_face_corr is set.
  bool is_wall_edge[GKYL_MAX_DIM][2];
  bool is_physical_edge[GKYL_MAX_DIM][2];

  // Waves, speeds, fluctuations and second-order correction flux of the faces. The host arrays
  // hold one 1D slice. The device arrays hold all the cells, with a face at the index of the cell
  // above it.
  struct gkyl_array *waves, *apdq, *amdq, *speeds, *flux2;
  // flux of each cell state through the two faces of the cell, upper minus lower
  struct gkyl_array *geom_flux;
  // Geometry terms of each face: the parts of the mean of geom_flux of the two cells in the
  // characteristic fields of their mean state, in the global frame (geom_waves), and the speeds
  // of the fields through the face (geom_speeds).
  struct gkyl_array *geom_waves, *geom_speeds;

  // Invariant-domain flags of the sweep along one direction: 0 for a cell inside the domain, or
  // the number of the pass that found the cell outside (from 1). The faces of a flagged cell take
  // the low-order flux. The ghost layers hold the flags of the neighbouring ranks and of the other
  // side of a periodic direction, so that both copies of a shared face take the same flux.
  struct gkyl_array *cell_flags;
  bool is_flag_synced; // whether the flags are synced by the communicator
  bool is_flag_periodic[GKYL_MAX_DIM]; // directions whose two edges are the same faces

  // Device arrays: CFL number of each face and new flag of each cell, with their reductions.
  struct gkyl_array *cfla, *new_flags;
  double *cfla_ptr, *new_flags_ptr;

  bool use_gpu; // are we using GPUs?
  // The device update computes each cell in one kernel and stores no face array (see
  // fuse_cell_update in gkyl_wave_prop_inp).
  bool is_cell_update_fused;

  // some stats
  long n_calls; // number of calls to updater
  long n_bad_advance_calls; // number of calls in which positivity had to be fixed
  long n_bad_cells; // number  of cells fixed
  long n_max_bad_cells; // maximum number of cells fixed in a call
};

GKYL_CU_DH static inline double
fmax3(double a, double b, double c)
{
  return fmax(fmax(a, b), c);
}

GKYL_CU_DH static inline double
fmin3(double a, double b, double c)
{
  return fmin(fmin(a, b), c);
}

// limiter function
GKYL_CU_DH static inline double
limiter_function(double r, enum gkyl_wave_limiter limiter)
{
  double theta = 0.0;
  switch (limiter) {
    case GKYL_NO_LIMITER:
      theta = 1.0;
      break;

    // ** Fully formally-verified implementation of the minmod flux limiter **
    // ** Proof of symmetry (equivalent action on forward and backward gradients): ../proofs/finite_volume/proof_limiter_minmod_symmetry.rkt **
    // ** Proof of second-order TVD (total variation diminishing): ../proofs/finite_volume/proof_limiter_minmod_tvd.rkt **
    case GKYL_MIN_MOD:
      theta = fmax(0.0, fmin(1.0, r));
      break;

    // ** Partially formally-verified implementation of the superbee flux limiter **
    // ** Proof of symmetry (equivalent action on forward and backward gradients): NOT PROVEN **
    // ** Proof of second-order TVD (total variation diminishing): ../proofs/finite_volume/proof_limiter_superbee_tvd.rkt **
    case GKYL_SUPERBEE:
      theta = fmax3(0.0, fmin((2.0 * r), 1.0), fmin(r, 2.0));
      break;

    // ** Partially formally-verified implementation of the van Leer flux limiter **
    // ** Proof of symmetry (equivalent action on forward and backward gradients): ../proofs/finite_volume/proof_limiter_van_leer_symmetry.rkt **
    // ** Proof of second-order TVD (total variation diminishing): NOT PROVEN **
    case GKYL_VAN_LEER:
      theta = ((r + fabs(r)) / (1.0 + fabs(r)));
      break;

    // ** Fully formally-verified implementation of the monotonized-centered flux limiter **
    // ** Proof of symmetry (equivalent action on forward and backward gradients): ../proofs/finite_volume/proof_limiter_monotonized_centered_symmetry.rkt **
    // ** Proof of second-order TVD (total variation diminishing): ../proofs/finite_volume/proof_limiter_monotonized_centered_tvd.rkt **
    case GKYL_MONOTONIZED_CENTERED:
      theta = fmax(0.0, fmin3((2.0 * r), ((1.0 + r) / 2.0), 2.0));
      break;

    case GKYL_BEAM_WARMING:
      theta = r;
      break;

    case GKYL_ZERO:
      theta = 0;
      break;
  }
  return theta;
}

// some helper functions
GKYL_CU_DH static inline void
copy_wv_vec(int n, double *GKYL_RESTRICT out, const double *GKYL_RESTRICT inp)
{
  for (int i = 0; i < n; ++i) {
    out[i] = inp[i];
  }
}

GKYL_CU_DH static inline void
calc_jump(int n, const double *ql, const double *qr, double *GKYL_RESTRICT jump)
{
  for (int d = 0; d < n; ++d) {
    jump[d] = qr[d] - ql[d];
  }
}

GKYL_CU_DH static inline void
calc_first_order_update(
  int meqn, double dtdx, double *GKYL_RESTRICT q, const double *GKYL_RESTRICT amdq_r,
  const double *GKYL_RESTRICT apdq_l
)
{
  for (int i = 0; i < meqn; ++i) {
    q[i] = q[i] - dtdx * (apdq_l[i] + amdq_r[i]);
  }
}

/**
 * Check that a number is finite by reading its bits. The library is built with -ffast-math by
 * default, which lets the compiler assume finite numbers and remove an isfinite test.
 *
 * @param x Number to check.
 * @return True if x is finite.
 */
GKYL_CU_DH static inline bool
wave_prop_is_finite(double x)
{
  uint64_t bits;
  memcpy(&bits, &x, sizeof(bits));
  return ((bits >> 52) & 0x7ff) != 0x7ff;
}

/**
 * Compute the largest CFL number of the waves of a face. A right-going wave moves into the cell
 * above the face and a left-going wave into the cell below, and the volumes of the two cells
 * differ on a mapped grid. A Riemann solver can return a speed that is not finite. We skip such
 * a speed, so that it cannot replace the largest CFL number found so far, and the
 * invariant-domain check catches the cells of the face.
 *
 * @param mwaves Number of waves of the face.
 * @param cfla Largest CFL number found so far.
 * @param dtdxl dt/(dx kappa) of the cell below the face.
 * @param dtdxr dt/(dx kappa) of the cell above the face.
 * @param s Wave speeds of the face.
 * @return Largest of cfla and the CFL numbers of the waves.
 */
GKYL_CU_DH static inline double
calc_cfla(int mwaves, double cfla, double dtdxl, double dtdxr, const double *s)
{
  double c = cfla;
  for (int i = 0; i < mwaves; ++i) {
    double ci = s[i] > 0.0 ? dtdxr * s[i] : -dtdxl * s[i];
    if (wave_prop_is_finite(ci) && ci > c) {
      c = ci;
    }
  }
  return c;
}

/**
 * Compute the flux of a state through a face, in the global frame, per unit area of the face in
 * computational coordinates.
 *
 * @param eqn Equation object.
 * @param dir Direction normal to the face.
 * @param cg Geometry of the cell above the face, which holds the geometry of the face.
 * @param q State, in the global frame.
 * @param flux On output, flux through the face.
 */
GKYL_CU_DH static inline void
wave_prop_face_flux(
  const struct gkyl_wv_eqn *eqn, int dir, const struct gkyl_wave_cell_geom *cg, const double *q,
  double *flux
)
{
  int meqn = eqn->num_equations;
  double qlocal[GKYL_WAVE_PROP_MAX_GEOM_EQN], flocal[GKYL_WAVE_PROP_MAX_GEOM_EQN];

  eqn->rotate_to_local_func(eqn, cg->tau1[dir], cg->tau2[dir], cg->norm[dir], q, qlocal);
  eqn->flux_func(eqn, qlocal, flocal);
  for (int m = 0; m < meqn; ++m) {
    flocal[m] *= cg->lenr[dir];
  }
  eqn->rotate_to_global_func(eqn, cg->tau1[dir], cg->tau2[dir], cg->norm[dir], flocal, flux);
}

/**
 * Compute the flux of a cell state through the two faces of the cell, upper minus lower.
 *
 * The fluctuations of a face split the flux jump between its two cells at the geometry of that
 * face. On a mapped grid the two faces of a cell differ in geometry, and the update by the
 * fluctuations alone misses this flux difference. With it, the update of the cell equals the
 * difference of the fluxes of its two faces.
 *
 * @param eqn Equation object.
 * @param dir Direction of the sweep.
 * @param cg_lo Geometry of the cell, which holds the geometry of its lower face.
 * @param cg_up Geometry of the cell above, which holds the geometry of the upper face.
 * @param q State of the cell.
 * @param geom_flux On output, flux through the upper face minus flux through the lower face.
 */
GKYL_CU_DH static inline void
wave_prop_cell_geom_flux(
  const struct gkyl_wv_eqn *eqn, int dir, const struct gkyl_wave_cell_geom *cg_lo,
  const struct gkyl_wave_cell_geom *cg_up, const double *q, double *geom_flux
)
{
  int meqn = eqn->num_equations;
  double flux_lo[GKYL_WAVE_PROP_MAX_GEOM_EQN], flux_up[GKYL_WAVE_PROP_MAX_GEOM_EQN];

  wave_prop_face_flux(eqn, dir, cg_lo, q, flux_lo);
  wave_prop_face_flux(eqn, dir, cg_up, q, flux_up);
  for (int m = 0; m < meqn; ++m) {
    geom_flux[m] = flux_up[m] - flux_lo[m];
  }
}

/**
 * Split the mean of geom_flux of the two cells of a face into its parts in the characteristic
 * fields of the mean state of the two cells.
 *
 * @param eqn Equation object.
 * @param dir Direction normal to the face.
 * @param cg Geometry of the cell above the face, which holds the geometry of the face.
 * @param ql State of the cell below the face.
 * @param qr State of the cell above the face.
 * @param gfl geom_flux of the cell below the face.
 * @param gfr geom_flux of the cell above the face.
 * @param parts On output, num_equations parts in the global frame, with part p at
 *   parts + p*num_equations.
 * @param speeds On output, speeds of the fields through the face.
 */
GKYL_CU_DH static inline void
wave_prop_face_geom_parts(
  const struct gkyl_wv_eqn *eqn, int dir, const struct gkyl_wave_cell_geom *cg, const double *ql,
  const double *qr, const double *gfl, const double *gfr, double *parts, double *speeds
)
{
  int meqn = eqn->num_equations;
  const double *tau1 = cg->tau1[dir], *tau2 = cg->tau2[dir], *norm = cg->norm[dir];
  double ql_local[GKYL_WAVE_PROP_MAX_GEOM_EQN], qr_local[GKYL_WAVE_PROP_MAX_GEOM_EQN];
  double vec[GKYL_WAVE_PROP_MAX_GEOM_EQN], vec_local[GKYL_WAVE_PROP_MAX_GEOM_EQN];
  double parts_local[GKYL_WAVE_PROP_MAX_GEOM_EQN * GKYL_WAVE_PROP_MAX_GEOM_EQN];

  eqn->rotate_to_local_func(eqn, tau1, tau2, norm, ql, ql_local);
  eqn->rotate_to_local_func(eqn, tau1, tau2, norm, qr, qr_local);
  for (int m = 0; m < meqn; ++m) {
    ql_local[m] = 0.5 * (ql_local[m] + qr_local[m]); // mean state, in the frame of the face
    vec[m] = 0.5 * (gfl[m] + gfr[m]);
  }
  eqn->rotate_to_local_func(eqn, tau1, tau2, norm, vec, vec_local);
  eqn->char_parts_func(eqn, ql_local, vec_local, parts_local, speeds);
  for (int p = 0; p < meqn; ++p) {
    eqn->rotate_to_global_func(eqn, tau1, tau2, norm, &parts_local[p * meqn], &parts[p * meqn]);
    speeds[p] *= cg->lenr[dir];
  }
}

GKYL_CU_DH static inline double
wave_dot_prod(int meqn, const double *GKYL_RESTRICT wa, const double *GKYL_RESTRICT wb)
{
  double dot = 0.0;
  for (int i = 0; i < meqn; ++i) {
    dot += wa[i] * wb[i];
  }
  return dot;
}

GKYL_CU_DH static inline void
wave_rescale(int meqn, double fact, double *w, double *ws)
{
  for (int i = 0; i < meqn; ++i) {
    ws[i] = w[i] * fact;
  }
}

GKYL_CU_DH static inline void
calc_second_order_qflux(
  int meqn, double dtdx, double s, const double *waves, double *GKYL_RESTRICT flux2
)
{
  double sfact = 0.5 * fabs(s) * (1 - fabs(s) * dtdx);
  for (int i = 0; i < meqn; ++i) {
    flux2[i] += sfact * waves[i];
  }
}

// this is the sign function for doubles
GKYL_CU_DH static inline int
sign_double(double val)
{
  return (0.0 < val) - (val < 0.0);
}

GKYL_CU_DH static inline void
calc_second_order_fflux(
  int meqn, double dtdx, double s, const double *waves, double *GKYL_RESTRICT flux2
)
{
  double sfact = 0.5 * sign_double(s) * (1 - fabs(s) * dtdx);
  for (int i = 0; i < meqn; ++i) {
    flux2[i] += sfact * waves[i];
  }
}

GKYL_CU_DH static inline void
calc_second_order_update(
  int meqn, double dtdx, double *GKYL_RESTRICT qout, const double *fl, const double *fr
)
{
  for (int i = 0; i < meqn; ++i) {
    qout[i] += -dtdx * (fr[i] - fl[i]);
  }
}

#ifdef GKYL_HAVE_CUDA

/**
 * Compute wave-propagation update on the device. The update_range MUST be a sub-range
 * of the range on which the array is defined. That is, it must be
 * either the same range as the array range, or one created using the
 * gkyl_sub_range_init method.
 *
 * @param wv Updater object
 * @param tm Current time
 * @param dt time-step
 * @param update_range Range on which to compute.
 * @param phi Embedded mask
 * @param qin Input to updater
 * @param qout Solution at tm+dt
 * @return Status of the update, with the suggested time-step.
 */
struct gkyl_wave_prop_status gkyl_wave_prop_advance_cu(
  gkyl_wave_prop *wv, double tm, double dt, const struct gkyl_range *update_range,
  const struct gkyl_array *phi, const struct gkyl_array *qin, struct gkyl_array *qout
);

/**
 * Compute an estimate of maximum stable time-step for given input
 * state 'qin' on device.
 *
 * @param wv Updater object
 * @param update_range Range on which to compute.
 * @param qin Input to compute dt for
 * @return maximum stable time-step
 */
double gkyl_wave_prop_max_dt_cu(
  const gkyl_wave_prop *wv, const struct gkyl_range *update_range, const struct gkyl_array *qin
);

#endif
