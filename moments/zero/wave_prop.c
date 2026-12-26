#include <float.h>
#include <math.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_null_comm.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_util.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wave_prop.h>

#include <gkyl_level_set.h>

struct gkyl_wave_prop;

// Function pointer type for the correction of the update of a cell by the flux of its own state
// through its two faces in direction dir.
typedef void (*wave_prop_geom_flux_update_t)(
  const struct gkyl_wave_prop *wv, int dir, const struct gkyl_wave_cell_geom *cg_lo,
  const struct gkyl_wave_cell_geom *cg_up, double dtdx, const double *qin, double *qout
);

// Function pointer type for the limiter of the waves of the faces lower to upper of a 1D slice.
typedef void (*wave_prop_limit_waves_t)(
  const struct gkyl_wave_prop *wv, int mwaves, const struct gkyl_range *slice_range, int lower,
  int upper, struct gkyl_array *waves, const struct gkyl_array *speed
);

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

  // Limiter of the waves: wave by wave with the plain scalar product of two waves, wave by wave
  // with the weights of the equation in the product, or jointly by the equation (a Lax flux).
  wave_prop_limit_waves_t limit_waves;
  // Weights of the components of the state in the scalar product of two waves (those of the
  // equation, or 1).
  double *limiter_weights;

  struct gkyl_wave_geom *geom; // geometry object
  struct gkyl_comm *comm; // communcator

  // Gives the equation the geometry of a face (does nothing for equations that do not take it).
  wv_set_face_geom_t set_face_geom;
  // Corrects the update of a cell by the flux of its own state through its two faces (does
  // nothing for equations without a flux function).
  wave_prop_geom_flux_update_t geom_flux_update;

  // data for 1D slice update
  struct gkyl_array *waves, *apdq, *amdq, *speeds, *flux2;

  // Cells outside the invariant domain in the sweep along one direction: 0 for a cell inside it, or
  // the number of the pass that found it outside (from 1). The faces of a flagged cell take the
  // low-order flux. The ghost layers hold the flags of the neighbouring ranks and of the other
  // side of a periodic direction, so that the two copies of a shared face take the same flux.
  struct gkyl_range range, range_ext; // ranges of the flags
  struct gkyl_array *cell_flags;
  struct gkyl_array *mask_none; // mask without masked cells, for updates that are given none
  bool is_flag_periodic[GKYL_MAX_DIM]; // directions whose two edges are the same faces

  // some stats
  long n_calls; // number of calls to updater
  long n_bad_advance_calls; // number of calls in which positivity had to be fixed
  long n_bad_cells; // number  of cells fixed
  long n_max_bad_cells; // maximum number of cells fixed in a call
};

static void
wave_prop_set_face_geom_none(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir
)
{
}

static void
wave_prop_geom_flux_update_none(
  const struct gkyl_wave_prop *wv, int dir, const struct gkyl_wave_cell_geom *cg_lo,
  const struct gkyl_wave_cell_geom *cg_up, double dtdx, const double *qin, double *qout
)
{
}

// The fluctuations of a face are measured against the flux of each cell's state at the geometry
// of that face. A cell has two faces, so its update holds F_lo(q) - F_up(q), which is not zero
// when the geometry varies across the cell. This adds F_up(q) - F_lo(q) back: the update is then
// the difference of the two face fluxes.
static void
wave_prop_geom_flux_update(
  const struct gkyl_wave_prop *wv, int dir, const struct gkyl_wave_cell_geom *cg_lo,
  const struct gkyl_wave_cell_geom *cg_up, double dtdx, const double *qin, double *qout
)
{
  const struct gkyl_wv_eqn *eqn = wv->equation;
  int meqn = eqn->num_equations;
  double qlocal[meqn], flocal[meqn], flux_lo[meqn], flux_up[meqn];

  eqn->set_face_geom_func(eqn, cg_lo, dir);
  gkyl_wv_eqn_rotate_to_local(
    eqn, cg_lo->tau1[dir], cg_lo->tau2[dir], cg_lo->norm[dir], qin, qlocal
  );
  eqn->flux_func(eqn, qlocal, flocal);
  gkyl_wv_eqn_rotate_to_global(
    eqn, cg_lo->tau1[dir], cg_lo->tau2[dir], cg_lo->norm[dir], flocal, flux_lo
  );

  eqn->set_face_geom_func(eqn, cg_up, dir);
  gkyl_wv_eqn_rotate_to_local(
    eqn, cg_up->tau1[dir], cg_up->tau2[dir], cg_up->norm[dir], qin, qlocal
  );
  eqn->flux_func(eqn, qlocal, flocal);
  gkyl_wv_eqn_rotate_to_global(
    eqn, cg_up->tau1[dir], cg_up->tau2[dir], cg_up->norm[dir], flocal, flux_up
  );

  for (int i = 0; i < meqn; ++i) {
    qout[i] -= dtdx * (flux_up[i] - flux_lo[i]);
  }
}

static inline double
fmax3(double a, double b, double c)
{
  return fmax(fmax(a, b), c);
}

static inline double
fmin3(double a, double b, double c)
{
  return fmin(fmin(a, b), c);
}

// limiter function
static inline double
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

static inline void
copy_wv_vec(int n, double *GKYL_RESTRICT out, const double *GKYL_RESTRICT inp)
{
  for (int i = 0; i < n; ++i) {
    out[i] = inp[i];
  }
}

static inline void
calc_jump(int n, const double *ql, const double *qr, double *GKYL_RESTRICT jump)
{
  for (int d = 0; d < n; ++d) {
    jump[d] = qr[d] - ql[d];
  }
}

static inline void
calc_first_order_update(
  int meqn, double dtdx, double *GKYL_RESTRICT q, const double *GKYL_RESTRICT amdq_r,
  const double *GKYL_RESTRICT apdq_l
)
{
  for (int i = 0; i < meqn; ++i) {
    q[i] = q[i] - dtdx * (apdq_l[i] + amdq_r[i]);
  }
}

// Largest CFL number of the waves of a face: a wave going right moves into the cell on the right of
// the face, one going left into the cell on its left, whose volumes differ on a mapped grid.
static inline double
calc_cfla(int mwaves, double cfla, double dtdxl, double dtdxr, const double *s)
{
  double c = cfla;
  for (int i = 0; i < mwaves; ++i) {
    c = fmax(c, s[i] > 0.0 ? dtdxr * s[i] : -dtdxl * s[i]);
  }
  return c;
}

static inline double
wave_dot_prod(int meqn, const double *GKYL_RESTRICT wa, const double *GKYL_RESTRICT wb)
{
  double dot = 0.0;
  for (int i = 0; i < meqn; ++i) {
    dot += wa[i] * wb[i];
  }
  return dot;
}

// Scalar product of two waves with the weights wgt of the components.
static inline double
wave_dot_prod_weighted(
  int meqn, const double *GKYL_RESTRICT wgt, const double *GKYL_RESTRICT wa,
  const double *GKYL_RESTRICT wb
)
{
  double dot = 0.0;
  for (int i = 0; i < meqn; ++i) {
    dot += wgt[i] * wa[i] * wb[i];
  }
  return dot;
}

static inline void
wave_rescale(int meqn, double fact, double *w)
{
  for (int i = 0; i < meqn; ++i) {
    w[i] *= fact;
  }
}

static inline void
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
static inline int
sign_double(double val)
{
  return (0.0 < val) - (val < 0.0);
}

static inline void
calc_second_order_fflux(
  int meqn, double dtdx, double s, const double *waves, double *GKYL_RESTRICT flux2
)
{
  double sfact = 0.5 * sign_double(s) * (1 - fabs(s) * dtdx);
  for (int i = 0; i < meqn; ++i) {
    flux2[i] += sfact * waves[i];
  }
}

static inline void
calc_second_order_update(
  int meqn, double dtdx, double *GKYL_RESTRICT qout, const double *fl, const double *fr
)
{
  for (int i = 0; i < meqn; ++i) {
    qout[i] += -dtdx * (fr[i] - fl[i]);
  }
}

// The limiter function of the solver, in the form the joint limiter of an equation takes.
static double
wave_prop_limiter(double r, int type)
{
  return limiter_function(r, type);
}

// The equation limits all the waves of each face together, one factor per variable for every wave,
// from the waves of the two neighbouring faces before those are limited (wl, wc and wr hold the
// waves of the lower face, the face and the upper face as the solver gave them). It takes all
// num_waves of its waves: those past the mwaves of the flux (two under the low-order flux) are
// zero.
static void
limit_waves_joint(
  const gkyl_wave_prop *wv, int mwaves, const struct gkyl_range *slice_range, int lower, int upper,
  struct gkyl_array *waves, const struct gkyl_array *speed
)
{
  int meqn = wv->equation->num_equations, num_waves = wv->equation->num_waves;
  double wbuf[3][meqn * num_waves];
  for (int b = 0; b < 3; ++b) {
    for (int m = 0; m < meqn * num_waves; ++m) {
      wbuf[b][m] = 0.0;
    }
  }
  double *wl = wbuf[0], *wc = wbuf[1], *wr = wbuf[2];
  copy_wv_vec(meqn * mwaves, wl, gkyl_array_cfetch(waves, gkyl_ridx(*slice_range, lower - 1)));
  copy_wv_vec(meqn * mwaves, wc, gkyl_array_cfetch(waves, gkyl_ridx(*slice_range, lower)));
  for (int i = lower; i <= upper; ++i) {
    double *GKYL_RESTRICT wi = gkyl_array_fetch(waves, gkyl_ridx(*slice_range, i));
    copy_wv_vec(meqn * mwaves, wr, gkyl_array_cfetch(waves, gkyl_ridx(*slice_range, i + 1)));
    wv->equation->joint_limiter_func(wv->equation, wave_prop_limiter, wv->limiter, wl, wc, wr, wi);
    double *wt = wl;
    wl = wc;
    wc = wr;
    wr = wt;
  }
}

// Each wave is limited by the ratio of its scalar product with the same wave of the upwind face
// to its scalar product with itself.
static void
limit_waves(
  const gkyl_wave_prop *wv, int mwaves, const struct gkyl_range *slice_range, int lower, int upper,
  struct gkyl_array *waves, const struct gkyl_array *speed
)
{
  int meqn = wv->equation->num_equations;

  for (int mw = 0; mw < mwaves; ++mw) {
    const double *wl = gkyl_array_cfetch(waves, gkyl_ridx(*slice_range, lower - 1));
    const double *wr = gkyl_array_cfetch(waves, gkyl_ridx(*slice_range, lower));

    double dotr = wave_dot_prod(meqn, &wl[mw * meqn], &wr[mw * meqn]);

    for (int i = lower; i <= upper; ++i) {
      double dotl = dotr;

      double *GKYL_RESTRICT wi = gkyl_array_fetch(waves, gkyl_ridx(*slice_range, i));
      const double *GKYL_RESTRICT wi1 = gkyl_array_cfetch(waves, gkyl_ridx(*slice_range, i + 1));

      double wnorm2 = wave_dot_prod(meqn, &wi[mw * meqn], &wi[mw * meqn]);
      dotr = wave_dot_prod(meqn, &wi[mw * meqn], &wi1[mw * meqn]);

      if (wnorm2 > 0) {
        const double *s = gkyl_array_cfetch(speed, gkyl_ridx(*slice_range, i));
        double r = s[mw] > 0 ? dotl / wnorm2 : dotr / wnorm2;
        double theta = limiter_function(r, wv->limiter);
        wave_rescale(meqn, theta, &wi[mw * meqn]);
      }
    }
  }
}

// As limit_waves, with the weights of the equation in the scalar products.
static void
limit_waves_weighted(
  const gkyl_wave_prop *wv, int mwaves, const struct gkyl_range *slice_range, int lower, int upper,
  struct gkyl_array *waves, const struct gkyl_array *speed
)
{
  int meqn = wv->equation->num_equations;
  const double *wgt = wv->limiter_weights;

  for (int mw = 0; mw < mwaves; ++mw) {
    const double *wl = gkyl_array_cfetch(waves, gkyl_ridx(*slice_range, lower - 1));
    const double *wr = gkyl_array_cfetch(waves, gkyl_ridx(*slice_range, lower));

    double dotr = wave_dot_prod_weighted(meqn, wgt, &wl[mw * meqn], &wr[mw * meqn]);

    for (int i = lower; i <= upper; ++i) {
      double dotl = dotr;

      double *GKYL_RESTRICT wi = gkyl_array_fetch(waves, gkyl_ridx(*slice_range, i));
      const double *GKYL_RESTRICT wi1 = gkyl_array_cfetch(waves, gkyl_ridx(*slice_range, i + 1));

      double wnorm2 = wave_dot_prod_weighted(meqn, wgt, &wi[mw * meqn], &wi[mw * meqn]);
      dotr = wave_dot_prod_weighted(meqn, wgt, &wi[mw * meqn], &wi1[mw * meqn]);

      if (wnorm2 > 0) {
        const double *s = gkyl_array_cfetch(speed, gkyl_ridx(*slice_range, i));
        double r = s[mw] > 0 ? dotl / wnorm2 : dotr / wnorm2;
        double theta = limiter_function(r, wv->limiter);
        wave_rescale(meqn, theta, &wi[mw * meqn]);
      }
    }
  }
}

gkyl_wave_prop *
gkyl_wave_prop_new(const struct gkyl_wave_prop_inp *winp)
{
  gkyl_wave_prop *up = gkyl_malloc(sizeof(*up));

  up->grid = *(winp->grid);
  up->ndim = up->grid.ndim;

  up->num_up_dirs = winp->num_up_dirs;
  for (int i = 0; i < winp->num_up_dirs; ++i) {
    up->update_dirs[i] = winp->update_dirs[i];
  }

  up->limiter = winp->limiter == 0 ? GKYL_MONOTONIZED_CENTERED : winp->limiter;
  up->cfl = winp->cfl;
  up->equation = gkyl_wv_eqn_acquire(winp->equation);
  // An equation that takes the geometry of the face must also give its flux.
  assert(!winp->equation->set_face_geom_func == !winp->equation->flux_func);
  up->set_face_geom = winp->equation->set_face_geom_func ? winp->equation->set_face_geom_func :
                                                           wave_prop_set_face_geom_none;
  up->geom_flux_update = winp->equation->flux_func ? wave_prop_geom_flux_update :
                                                     wave_prop_geom_flux_update_none;

  if (winp->comm) {
    up->comm = gkyl_comm_acquire(winp->comm);
  } else {
    up->comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){});
  }

  up->force_low_order_flux = winp->force_low_order_flux;
  up->check_inv_domain = winp->check_inv_domain;

  up->split_type = winp->split_type;

  if (winp->update_range_ext) {
    up->range = *winp->update_range;
    up->range_ext = *winp->update_range_ext;
  } else {
    int nghost[3] = {2, 2, 2};
    gkyl_create_grid_ranges(&up->grid, nghost, &up->range_ext, &up->range);
  }

  int max_1d = 0;
  for (int d = 0; d < up->range_ext.ndim; ++d) {
    int shape = gkyl_range_shape(&up->range_ext, d);
    max_1d = max_1d > shape ? max_1d : shape;
  }

  // allocate memory to store 1D slices of waves, speeds and
  // second-order correction flux
  int meqn = winp->equation->num_equations, mwaves = winp->equation->num_waves;
  up->waves = gkyl_array_new(GKYL_DOUBLE, meqn * mwaves, max_1d);
  up->apdq = gkyl_array_new(GKYL_DOUBLE, meqn, max_1d);
  up->amdq = gkyl_array_new(GKYL_DOUBLE, meqn, max_1d);
  up->speeds = gkyl_array_new(GKYL_DOUBLE, mwaves, max_1d);
  up->flux2 = gkyl_array_new(GKYL_DOUBLE, meqn, max_1d);

  up->cell_flags = 0;
  if (up->check_inv_domain) {
    up->cell_flags = gkyl_array_new(GKYL_DOUBLE, 1, up->range_ext.volume);
  }
  up->mask_none = gkyl_array_new(GKYL_DOUBLE, 1, up->range_ext.volume);
  gkyl_array_clear(up->mask_none, 1.0);
  for (int d = 0; d < GKYL_MAX_DIM; ++d) {
    up->is_flag_periodic[d] = false;
  }
  for (int i = 0; i < winp->num_periodic_dir; ++i) {
    up->is_flag_periodic[winp->periodic_dirs[i]] = true;
  }

  up->limiter_weights = gkyl_malloc(sizeof(double[meqn]));
  for (int i = 0; i < meqn; ++i) {
    up->limiter_weights[i] = 1.0;
  }
  up->limit_waves = limit_waves;
  if (winp->equation->limiter_weights_func) {
    winp->equation->limiter_weights_func(winp->equation, up->limiter_weights);
    up->limit_waves = limit_waves_weighted;
  }
  if (winp->equation->joint_limiter_func) {
    up->limit_waves = limit_waves_joint;
  }

  up->geom = gkyl_wave_geom_acquire(winp->geom);

  up->n_calls = up->n_bad_advance_calls = 0;
  up->n_bad_cells = up->n_max_bad_cells = 0;

  return up;
}

// Waves, speeds and fluctuations of the face between the cells idxl and idxr in direction dir, for a
// flux of type ftype. The waves and the fluctuations are in the global frame, and the speeds are
// those through the face. Returns the largest speed of the equation at the face.
static double
wave_prop_solve_face(
  const gkyl_wave_prop *wv, int dir, enum gkyl_wv_flux_type ftype, const int *idxl, const int *idxr,
  const struct gkyl_range *update_range, const struct gkyl_array *phi, const struct gkyl_array *qin,
  double *waves, double *s, double *amdq, double *apdq
)
{
  int meqn = wv->equation->num_equations, num_waves = wv->equation->num_waves;
  // When only the Lax flux is used, there are two waves only.
  int mwaves = wv->force_low_order_flux ? 2 : num_waves;

  double ql_local[meqn], qr_local[meqn], delta[meqn];
  // Sized for all waves of the equation: the low-order flux takes the first two.
  double waves_local[meqn * num_waves];
  double amdq_local[meqn], apdq_local[meqn];

  long lidx = gkyl_range_idx(update_range, idxl), ridx = gkyl_range_idx(update_range, idxr);
  const double *phil = gkyl_array_cfetch(phi, lidx), *phir = gkyl_array_cfetch(phi, ridx);
  const struct gkyl_wave_cell_geom *cg = gkyl_wave_geom_get(wv->geom, idxr);
  const double *tau1 = cg->tau1[dir], *tau2 = cg->tau2[dir], *norm = cg->norm[dir];

  wv->set_face_geom(wv->equation, cg, dir);
  gkyl_wv_eqn_rotate_to_local(
    wv->equation, tau1, tau2, norm, gkyl_array_cfetch(qin, lidx), ql_local
  );
  gkyl_wv_eqn_rotate_to_local(
    wv->equation, tau1, tau2, norm, gkyl_array_cfetch(qin, ridx), qr_local
  );

  if (wv->split_type == GKYL_WAVE_QWAVE) {
    calc_jump(meqn, ql_local, qr_local, delta);
  } else {
    gkyl_wv_eqn_flux_jump(wv->equation, ql_local, qr_local, delta);
  }

  // The low-order flux may have two waves only (the contract of GKYL_WV_LOW_ORDER_FLUX): the
  // others are zero.
  if (ftype == GKYL_WV_LOW_ORDER_FLUX) {
    for (int mw = 2; mw < mwaves; ++mw) {
      s[mw] = 0.0;
      for (int m = 0; m < meqn; ++m) {
        waves_local[mw * meqn + m] = 0.0;
      }
    }
  }
  double max_speed = gkyl_wv_eqn_waves(
    wv->equation, ftype, delta, ql_local, qr_local, phil[0], phir[0], waves_local, s
  );

  // Speeds through the face: rescaled by the face area (and the lapse of a spacetime), and shifted
  // by the shift of a spacetime through the face (zero without one).
  double lenr = cg->lenr[dir], shift = cg->shift[dir][0];
  for (int mw = 0; mw < mwaves; ++mw) {
    s[mw] = lenr * s[mw] - shift;
  }

  // compute fluctuations in local coordinates
  if (wv->split_type == GKYL_WAVE_QWAVE) {
    gkyl_wv_eqn_qfluct(
      wv->equation, ftype, ql_local, qr_local, phil[0], phir[0], waves_local, s, amdq_local,
      apdq_local
    );
  } else {
    gkyl_wv_eqn_ffluct(
      wv->equation, ftype, ql_local, qr_local, phil[0], phir[0], waves_local, s, amdq_local,
      apdq_local
    );
  }

  // rotate waves and fluctuations back
  for (int mw = 0; mw < mwaves; ++mw) {
    gkyl_wv_eqn_rotate_to_global(
      wv->equation, tau1, tau2, norm, &waves_local[mw * meqn], &waves[mw * meqn]
    );
  }
  gkyl_wv_eqn_rotate_to_global(wv->equation, tau1, tau2, norm, amdq_local, amdq);
  gkyl_wv_eqn_rotate_to_global(wv->equation, tau1, tau2, norm, apdq_local, apdq);

  return max_speed;
}

// Whether the state of the cell idx is in the invariant domain. An equation that takes the geometry
// of the face checks the state in the frames of both faces of the cell, whose fluxes its update
// takes (one face alone would make the check differ between mirror-image cells).
static bool
wave_prop_is_admissible(const gkyl_wave_prop *wv, int dir, const int *idx, const double *q)
{
  wv->set_face_geom(wv->equation, gkyl_wave_geom_get(wv->geom, idx), dir);
  bool is_admissible = gkyl_wv_eqn_check_inv(wv->equation, q);
  if (is_admissible && wv->set_face_geom != wave_prop_set_face_geom_none) {
    int idx_up[GKYL_MAX_DIM];
    gkyl_copy_int_arr(wv->ndim, idx, idx_up);
    idx_up[dir] += 1; // cell that owns the upper face
    wv->set_face_geom(wv->equation, gkyl_wave_geom_get(wv->geom, idx_up), dir);
    is_admissible = gkyl_wv_eqn_check_inv(wv->equation, q);
  }
  return is_admissible;
}

// What the sweep of the slices of a direction finds, reduced over the ranks after each pass.
struct wave_prop_reduce {
  double cfla; // largest CFL number of the faces
  double is_cfl_violated; // 1 if it is above the largest one allowed, 0 otherwise
  double max_speed; // largest speed of the equation at the faces
  double num_new_flags; // number of cells the pass found outside of the invariant domain
};

// Update the cells of the 1D slice through idx along dir. In pass 0 every face takes the high-order
// flux; in the next ones, the faces of the cells flagged in the passes before take the low-order
// flux without second-order correction, and the other faces the flux of pass 0. Flags the cells
// that leave the invariant domain in this pass.
static void
wave_prop_update_slice(
  gkyl_wave_prop *wv, int dir, int pass, double dt, const int *idx,
  const struct gkyl_range *update_range, const struct gkyl_array *phi, const struct gkyl_array *qin,
  struct gkyl_array *qout, struct wave_prop_reduce *red
)
{
  int ndim = update_range->ndim;
  int meqn = wv->equation->num_equations;
  int mwaves = wv->force_low_order_flux ? 2 : wv->equation->num_waves;
  double cflm = 1.1 * wv->cfl;
  double dtdx = dt / wv->grid.dx[dir];

  // upper/lower bounds in direction 'dir'. These are edge indices
  int loidx = update_range->lower[dir] - 1;
  int upidx = update_range->upper[dir] + 2;
  // cell indices in 1D slice for interior cells
  int loidx_c = update_range->lower[dir];
  int upidx_c = update_range->upper[dir];

  struct gkyl_range slice_range;
  gkyl_range_init(&slice_range, 1, (int[]){loidx}, (int[]){upidx});

  int idxl[GKYL_MAX_DIM], idxr[GKYL_MAX_DIM];
  gkyl_copy_int_arr(ndim, idx, idxl);
  gkyl_copy_int_arr(ndim, idx, idxr);

  enum gkyl_wv_flux_type ftype = wv->force_low_order_flux ? GKYL_WV_LOW_ORDER_FLUX :
                                                            GKYL_WV_HIGH_ORDER_FLUX;

  idxl[dir] = loidx - 1;
  double kappal = gkyl_wave_geom_get(wv->geom, idxl)->kappa;
  for (int i = loidx; i <= upidx; ++i) {
    idxl[dir] = i - 1;
    idxr[dir] = i;
    long sidx = gkyl_ridx(slice_range, i);
    double *s = gkyl_array_fetch(wv->speeds, sidx);

    double max_speed = wave_prop_solve_face(
      wv, dir, ftype, idxl, idxr, update_range, phi, qin, gkyl_array_fetch(wv->waves, sidx), s,
      gkyl_array_fetch(wv->amdq, sidx), gkyl_array_fetch(wv->apdq, sidx)
    );
    red->max_speed = fmax(red->max_speed, max_speed);

    double kappar = gkyl_wave_geom_get(wv->geom, idxr)->kappa;
    red->cfla = calc_cfla(mwaves, red->cfla, dtdx / kappal, dtdx / kappar, s);
    kappal = kappar;
  }

  // apply limiters to waves for all edges in update range, including edges that are on the range
  // boundary
  wv->limit_waves(wv, mwaves, &slice_range, loidx_c, upidx_c + 1, wv->waves, wv->speeds);

  // Compute second-order correction fluxes at each interface: note that there is one extra edge
  // than cell. A face of a masked cell has none: it would let conserved quantities through a wall.
  gkyl_array_clear(wv->flux2, 0.0);
  idxl[dir] = loidx_c - 1;
  kappal = gkyl_wave_geom_get(wv->geom, idxl)->kappa; // kappa in the first ghost cell on left
  bool is_livel = ((const double *)gkyl_array_cfetch(phi, gkyl_range_idx(update_range, idxl)))[0] >
                  0.0;
  for (int i = loidx_c; i <= upidx_c + 1; ++i) {
    long sidx = gkyl_ridx(slice_range, i);

    const double *waves = gkyl_array_cfetch(wv->waves, sidx);
    const double *s = gkyl_array_cfetch(wv->speeds, sidx);
    double *flux2 = gkyl_array_fetch(wv->flux2, sidx);

    idxr[dir] = i;
    double kappar = gkyl_wave_geom_get(wv->geom, idxr)->kappa;
    bool is_liver =
      ((const double *)gkyl_array_cfetch(phi, gkyl_range_idx(update_range, idxr)))[0] > 0.0;

    if (is_livel && is_liver) {
      for (int mw = 0; mw < mwaves; ++mw) {
        if (wv->split_type == GKYL_WAVE_QWAVE) {
          calc_second_order_qflux(
            meqn, dtdx / (0.5 * (kappal + kappar)), s[mw], &waves[mw * meqn], flux2
          );
        } else {
          calc_second_order_fflux(
            meqn, dtdx / (0.5 * (kappal + kappar)), s[mw], &waves[mw * meqn], flux2
          );
        }
      }
    }

    kappal = kappar;
    is_livel = is_liver;
  }

  if (pass > 0) {
    // The faces of the flagged cells take the low-order flux.
    idxl[dir] = loidx_c - 1;
    const double *flagl = gkyl_array_cfetch(wv->cell_flags, gkyl_range_idx(&wv->range_ext, idxl));
    for (int i = loidx_c; i <= upidx_c + 1; ++i) {
      idxl[dir] = i - 1;
      idxr[dir] = i;
      const double *flagr = gkyl_array_cfetch(wv->cell_flags, gkyl_range_idx(&wv->range_ext, idxr));
      if (flagl[0] > 0.0 || flagr[0] > 0.0) {
        long sidx = gkyl_ridx(slice_range, i);
        double *s = gkyl_array_fetch(wv->speeds, sidx);
        double max_speed = wave_prop_solve_face(
          wv, dir, GKYL_WV_LOW_ORDER_FLUX, idxl, idxr, update_range, phi, qin,
          gkyl_array_fetch(wv->waves, sidx), s, gkyl_array_fetch(wv->amdq, sidx),
          gkyl_array_fetch(wv->apdq, sidx)
        );
        red->max_speed = fmax(red->max_speed, max_speed);
        red->cfla = calc_cfla(
          mwaves, red->cfla, dtdx / gkyl_wave_geom_get(wv->geom, idxl)->kappa,
          dtdx / gkyl_wave_geom_get(wv->geom, idxr)->kappa, s
        );
        double *flux2 = gkyl_array_fetch(wv->flux2, sidx);
        for (int m = 0; m < meqn; ++m) {
          flux2[m] = 0.0;
        }
      }
      flagl = flagr;
    }
  }

  if (red->cfla > cflm) {
    red->is_cfl_violated = 1.0;
  }
  if (red->is_cfl_violated > 0.0) {
    // The step is taken again: no update, but the slices left still give their speeds, so that the
    // time step suggested does not depend on the order of the slices nor on the decomposition.
    return;
  }

  // Compute the update in each cell. A masked cell exchanges no flux with its neighbours and is
  // left as it is.
  for (int i = loidx_c; i <= upidx_c; ++i) { // loop is over cells
    idxl[dir] = i; // cell index and left-edge index
    idxr[dir] = i + 1; // cell that owns the upper face
    long lidx = gkyl_range_idx(update_range, idxl);
    long sidx = gkyl_ridx(slice_range, i), sidx_up = gkyl_ridx(slice_range, i + 1);
    const double *q = gkyl_array_cfetch(qin, lidx);
    double *qnew = gkyl_array_fetch(qout, lidx);

    copy_wv_vec(meqn, qnew, q);
    const double *phic = gkyl_array_cfetch(phi, lidx);
    if (!(phic[0] > 0.0)) {
      continue;
    }

    const struct gkyl_wave_cell_geom *cg = gkyl_wave_geom_get(wv->geom, idxl);
    calc_first_order_update(
      meqn, dtdx / cg->kappa, qnew, gkyl_array_cfetch(wv->amdq, sidx_up),
      gkyl_array_cfetch(wv->apdq, sidx)
    );
    wv->geom_flux_update(wv, dir, cg, gkyl_wave_geom_get(wv->geom, idxr), dtdx / cg->kappa, q, qnew);
  }
  for (int i = loidx_c; i <= upidx_c; ++i) {
    idxl[dir] = i;
    long lidx = gkyl_range_idx(update_range, idxl);
    const double *phic = gkyl_array_cfetch(phi, lidx);
    if (phic[0] > 0.0) {
      calc_second_order_update(
        meqn, dtdx / gkyl_wave_geom_get(wv->geom, idxl)->kappa, gkyl_array_fetch(qout, lidx),
        gkyl_array_cfetch(wv->flux2, gkyl_ridx(slice_range, i)),
        gkyl_array_cfetch(wv->flux2, gkyl_ridx(slice_range, i + 1))
      );
    }
  }

  // Flag the cells that left the invariant domain (a masked cell holds no state).
  if (wv->check_inv_domain) {
    for (int i = loidx_c; i <= upidx_c; ++i) {
      idxl[dir] = i;
      long lidx = gkyl_range_idx(update_range, idxl);
      const double *phic = gkyl_array_cfetch(phi, lidx);
      double *flag = gkyl_array_fetch(wv->cell_flags, gkyl_range_idx(&wv->range_ext, idxl));
      if (phic[0] > 0.0 && flag[0] == 0.0 &&
          !wave_prop_is_admissible(wv, dir, idxl, gkyl_array_cfetch(qout, lidx))) {
        flag[0] = pass + 1;
        red->num_new_flags += 1.0;
      }
    }
  }

  if (wv->equation->type == GKYL_EQN_EULER_RGFM) {
    euler_rgfm_reinit_level_set(wv, update_range, idxl, loidx_c, upidx_c, qout, dir);
  }
  if (wv->equation->type == GKYL_EQN_GR_EULER_PACKED) {
    gr_euler_impose_gauge(wv, update_range, idxl, loidx_c, upidx_c, qout, dir);
  }
  if (wv->equation->type == GKYL_EQN_GR_TWOFLUID) {
    gr_twofluid_impose_gauge(wv, update_range, idxl, loidx_c, upidx_c, qout, dir);
  }
  if (wv->equation->type == GKYL_EQN_GR_TWOFLUID_TETRAD) {
    gr_twofluid_tetrad_impose_gauge(wv, update_range, idxl, loidx_c, upidx_c, qout, dir);
  }
}

// Whether the last pass flagged a cell of the slice through idx along dir, or one next to it.
static bool
wave_prop_has_new_flags(
  const gkyl_wave_prop *wv, int dir, int pass, const int *idx, const struct gkyl_range *update_range
)
{
  int idxc[GKYL_MAX_DIM];
  gkyl_copy_int_arr(update_range->ndim, idx, idxc);
  for (int i = update_range->lower[dir] - 1; i <= update_range->upper[dir] + 1; ++i) {
    idxc[dir] = i;
    const double *flag = gkyl_array_cfetch(wv->cell_flags, gkyl_range_idx(&wv->range_ext, idxc));
    if (flag[0] == pass) {
      return true;
    }
  }
  return false;
}

// advance method
struct gkyl_wave_prop_status
gkyl_wave_prop_advance(
  gkyl_wave_prop *wv, double tm, double dt, const struct gkyl_range *update_range,
  const struct gkyl_array *phi, const struct gkyl_array *qin, struct gkyl_array *qout
)
{
  wv->n_calls += 1;
  phi = phi ? phi : wv->mask_none;

  // reduced over the ranks
  struct wave_prop_reduce red = {0};
  long num_bad_cells = 0;

  for (int d = 0; d < wv->num_up_dirs; ++d) {
    int dir = wv->update_dirs[d];

    struct gkyl_range perp_range;
    gkyl_range_shorten_from_above(&perp_range, update_range, dir, 1);

    if (wv->check_inv_domain) {
      gkyl_array_clear(wv->cell_flags, 0.0);
    }

    // Pass 0 updates every slice. While a pass finds cells outside of the invariant domain, on any
    // rank, the next one updates the slices around them again with their faces at low order. The
    // fluxes of the other faces do not change, so a neighbour of a flagged cell may only then leave
    // the domain: the passes end when none does (every cell is flagged at most once).
    for (int pass = 0;; ++pass) {
      red.num_new_flags = 0.0;

      struct gkyl_range_iter iter;
      gkyl_range_iter_init(&iter, &perp_range);
      while (gkyl_range_iter_next(&iter)) {
        if (pass == 0 || wave_prop_has_new_flags(wv, dir, pass, iter.idx, update_range)) {
          wave_prop_update_slice(wv, dir, pass, dt, iter.idx, update_range, phi, qin, qout, &red);
        }
      }
      num_bad_cells += red.num_new_flags;

      double red_vars[4] = {red.cfla, red.is_cfl_violated, red.max_speed, red.num_new_flags};
      double red_vars_global[4] = {0.0, 0.0, 0.0, 0.0};
      gkyl_comm_allreduce(wv->comm, GKYL_DOUBLE, GKYL_MAX, 4, red_vars, red_vars_global);
      red = (struct wave_prop_reduce){
        .cfla = red_vars_global[0],
        .is_cfl_violated = red_vars_global[1],
        .max_speed = red_vars_global[2],
        .num_new_flags = red_vars_global[3],
      };

      if (red.is_cfl_violated > 0.0 || !(red.num_new_flags > 0.0)) {
        break;
      }

      // the faces the flagged cells share with another rank or across a periodic edge
      gkyl_comm_array_sync(wv->comm, &wv->range, &wv->range_ext, wv->cell_flags);
      if (wv->is_flag_periodic[dir]) {
        gkyl_comm_array_per_sync(
          wv->comm, &wv->range, &wv->range_ext, 1, (int[]){dir}, wv->cell_flags
        );
      }
    }

    if (red.is_cfl_violated > 0.0) {
      break;
    }
  }

  wv->n_bad_cells += num_bad_cells;
  wv->n_bad_advance_calls += num_bad_cells > 0 ? 1 : 0;
  wv->n_max_bad_cells = wv->n_max_bad_cells > num_bad_cells ? wv->n_max_bad_cells : num_bad_cells;

  double dt_suggested = dt * wv->cfl / fmax(red.cfla, DBL_MIN);
  bool success = !(red.is_cfl_violated > 0.0);

  // On failure, return the smaller stable time step. On success, suggest only bigger time-step;
  // (Only way dt can reduce is if the update fails. If the code comes here the update succeeded and
  // so we should not allow dt to reduce).
  return (struct gkyl_wave_prop_status){
    .success = success,
    .dt_suggested = success ? fmax(dt_suggested, dt) : dt_suggested,
    .max_speed = red.max_speed,
  };
}

double
gkyl_wave_prop_max_dt(
  const gkyl_wave_prop *wv, const struct gkyl_range *update_range, const struct gkyl_array *qin
)
{
  double max_dt = DBL_MAX;

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, update_range);
  while (gkyl_range_iter_next(&iter)) {
    for (int d = 0; d < wv->num_up_dirs; ++d) {
      int dir = wv->update_dirs[d];
      double dx = wv->grid.dx[dir];

      const double *q = gkyl_array_cfetch(qin, gkyl_range_idx(update_range, iter.idx));
      wv->set_face_geom(wv->equation, gkyl_wave_geom_get(wv->geom, iter.idx), dir);
      double maxs = gkyl_wv_eqn_max_speed(wv->equation, q);
      max_dt = fmin(max_dt, wv->cfl * dx / maxs);
    }
  }

  return max_dt;
}

struct gkyl_wave_prop_stats
gkyl_wave_prop_stats(const gkyl_wave_prop *wv)
{
  return (struct gkyl_wave_prop_stats){
    .n_calls = wv->n_calls,
    .n_bad_advance_calls = wv->n_bad_advance_calls,
    .n_bad_cells = wv->n_bad_cells,
    .n_max_bad_cells = wv->n_max_bad_cells,
  };
}

void
gkyl_wave_prop_release(gkyl_wave_prop *up)
{
  gkyl_wv_eqn_release(up->equation);
  gkyl_array_release(up->waves);
  gkyl_array_release(up->apdq);
  gkyl_array_release(up->amdq);
  gkyl_array_release(up->speeds);
  gkyl_array_release(up->flux2);
  if (up->cell_flags) {
    gkyl_array_release(up->cell_flags);
  }
  gkyl_array_release(up->mask_none);
  gkyl_free(up->limiter_weights);
  gkyl_comm_release(up->comm);

  gkyl_wave_geom_release(up->geom);

  gkyl_free(up);
}
