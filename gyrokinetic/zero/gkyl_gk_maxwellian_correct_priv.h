// Private header: not for direct use
#pragma once

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_gk_geometry.h>
#include <gkyl_gk_maxwellian_correct.h>
#include <gkyl_gk_maxwellian_moments.h>
#include <gkyl_gk_maxwellian_proj_on_basis.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>

struct gk_max_correct_fast_cu;

// Compact device-side summary written atomically by the fused GPU moment corrector.
// Non-negative errors are stored as IEEE-754 ordered unsigned long long (NaN -> 0x7ff8000000000000ULL)
// so atomicMax computes the exact max across CTAs with NaN dominating finite values.
struct gk_max_correct_dev_status {
  unsigned long long err_bits[4];
  int max_iter;
  int failed;
};

struct gkyl_gk_maxwellian_correct {
  int num_conf_basis; // Number of configuration-space basis functions
  int num_comp; // Number of components being corrected
  // 3 for a Maxwellian (n, upar, T/m), 4 for a bi-Maxwellian (n, upar, Tpar/m, Tperp/m)
  bool bimaxwellian; // Bool for whether we are correcting a bi-Maxwellian's moments.

  struct gkyl_velocity_map *vel_map; // Velocity space mapping object.

  struct gkyl_array *moms_iter;
  struct gkyl_array *d_moms;
  struct gkyl_array *dd_moms;

  struct gkyl_gk_maxwellian_moments *moments_up;
  struct gkyl_gk_maxwellian_proj_on_basis *proj_max;

  // error estimate (n, u_par, T/m), or (n, u_par, T_par/m, T_perp/m) 0 - success., num. picard iterations
  double *error; // absolute value of difference in cell averages between iteration and target
  double eps; // tolerance for the iterator
  int max_iter; // number of total iterations
  bool use_last_converged; // Boolean for if we are using the results of the iterative scheme
  // *even if* the scheme fails to converge.

  bool use_gpu; // Boolean if we are performing projection on device.
  double *error_cu; // error on device if using GPUs
  struct gkyl_array *abs_diff_moms;
  struct gk_max_correct_fast_cu
    *fast_cu; // Fused 1-CTA-per-cell GPU corrector (1x2v/2x2v/3x2v p1), or NULL.
};

bool gkyl_gk_maxwellian_correct_is_fast_cu(const struct gkyl_gk_maxwellian_correct *up);

void gkyl_gk_maxwellian_correct_proj_and_correct_async_cu(
  struct gkyl_gk_maxwellian_correct *up, struct gkyl_array *f_max,
  const struct gkyl_array *moms_target, const struct gkyl_range *phase_range,
  const struct gkyl_range *conf_range, struct gk_max_correct_dev_status *status_slot_dev
);

void gk_max_correct_fast_cu_decode_status(
  const struct gk_max_correct_dev_status *dev_st, int num_comp,
  struct gkyl_gk_maxwellian_correct_status *out
);

#ifdef GKYL_HAVE_CUDA
struct gk_max_correct_fast_cu *gk_max_correct_fast_cu_new(
  const struct gkyl_gk_maxwellian_correct_inp *inp,
  const struct gkyl_gk_maxwellian_proj_on_basis *proj_max
);

struct gkyl_gk_maxwellian_correct_status gk_max_correct_fast_cu_advance(
  struct gk_max_correct_fast_cu *fast, struct gkyl_array *f_max,
  const struct gkyl_array *moms_target, const struct gkyl_range *phase_range,
  const struct gkyl_range *conf_range, bool fuse_init, double eps, int max_iter,
  bool use_last_converged
);

void gk_max_correct_fast_cu_advance_async(
  struct gk_max_correct_fast_cu *fast, struct gkyl_array *f_max,
  const struct gkyl_array *moms_target, const struct gkyl_range *phase_range,
  const struct gkyl_range *conf_range, bool fuse_init, double eps, int max_iter,
  bool use_last_converged, struct gk_max_correct_dev_status *status_slot_dev
);

void gk_max_correct_fast_cu_release(struct gk_max_correct_fast_cu *fast);
#endif
