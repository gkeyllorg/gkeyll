#pragma once

#include <gkyl_mom_type.h>
#include <gkyl_rect_grid.h>

struct gkyl_array;
struct gkyl_range;
struct gkyl_mom_calc;

#ifdef GKYL_HAVE_CUDA
typedef void (*mom_calc_advance_cu_t)(
  const struct gkyl_mom_calc *mcalc, const struct gkyl_range *phase_range,
  const struct gkyl_range *conf_range, const struct gkyl_array *GKYL_RESTRICT fin,
  struct gkyl_array *GKYL_RESTRICT mout
);
#endif

struct gkyl_mom_calc {
  struct gkyl_rect_grid grid;
  const struct gkyl_mom_type *momt;

  uint32_t flags;
  struct gkyl_mom_calc *on_dev; // pointer to itself or device data
  bool use_gpu; // Whether to run on the gpu.
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  struct gkyl_mom_calc_buffer *buffer; // Reusable host-owned GPU buffers.
#endif
#ifdef GKYL_HAVE_CUDA
  // Host-only specialized GPU launcher (NULL on device copy; falls back to generic RDC kernel).
  mom_calc_advance_cu_t advance_cu;
#endif
};

#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
struct gkyl_mom_calc_buffer {
  double *partial_dev;
  size_t partial_bytes;
};
#endif

#ifdef GKYL_HAVE_CUDA
mom_calc_advance_cu_t gkyl_mom_calc_select_fast_cu(const struct gkyl_mom_type *momt);
bool gkyl_mom_calc_is_fast_cu(const struct gkyl_mom_calc *calc);
#endif
