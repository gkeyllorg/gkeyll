/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_util.h>

#include "ctest_wv_eqn_eval.h"
}

// One thread: the face geometry may be state of the object.
__global__ static void
ker_cu_wv_eqn_eval(
  const struct gkyl_wv_eqn *eqn, int meqn, const struct gkyl_wave_cell_geom *geom, int dir,
  int npairs, const double *ql, const double *qr, double *out
)
{
  for (int p = 0; p < npairs; ++p) {
    wv_eqn_eval_pair(eqn, geom, dir, ql + p * meqn, qr + p * meqn, out + p * WV_EQN_EVAL_NOUT);
  }
}

void
cu_wv_eqn_eval(
  const struct gkyl_wv_eqn *eqn_dev, int meqn, const struct gkyl_wave_cell_geom *geom, int dir,
  int npairs, const double *ql, const double *qr, double *out
)
{
  size_t sz_q = sizeof(double) * meqn * npairs, sz_out = sizeof(double) * WV_EQN_EVAL_NOUT * npairs;
  struct gkyl_wave_cell_geom *geom_dev =
    (struct gkyl_wave_cell_geom *)gkyl_cu_malloc(sizeof(*geom_dev));
  double *ql_dev = (double *)gkyl_cu_malloc(sz_q), *qr_dev = (double *)gkyl_cu_malloc(sz_q);
  double *out_dev = (double *)gkyl_cu_malloc(sz_out);
  gkyl_cu_memcpy(geom_dev, geom, sizeof(*geom), GKYL_CU_MEMCPY_H2D);
  gkyl_cu_memcpy(ql_dev, ql, sz_q, GKYL_CU_MEMCPY_H2D);
  gkyl_cu_memcpy(qr_dev, qr, sz_q, GKYL_CU_MEMCPY_H2D);

  ker_cu_wv_eqn_eval<<<1, 1>>>(eqn_dev, meqn, geom_dev, dir, npairs, ql_dev, qr_dev, out_dev);
  checkCuda(cudaGetLastError());
  gkyl_cu_memcpy(out, out_dev, sz_out, GKYL_CU_MEMCPY_D2H);

  gkyl_cu_free(geom_dev);
  gkyl_cu_free(ql_dev);
  gkyl_cu_free(qr_dev);
  gkyl_cu_free(out_dev);
}
