/* -*- c++ -*- */

extern "C" {
#include <gkyl_segmented_reduce.h>
void seg_reduce_test_sum_cu(
  const struct gkyl_segmented_reduce *red, const double *data_dev, long nseg, long nelem, int nacc,
  double *out_dev, int *visits_dev
);
}

#include <gkyl_segmented_reduce_cu_priv.h>

// Sums dense data laid out as data[(seg * nelem + elem) * nacc + k] into out[seg * nacc + k],
// and counts the visits of each element.
struct seg_reduce_test_op {
  const double *data;
  double *out;
  int *visits;
  long nelem;
  int nacc;

  struct seg_ctx {
    long seg;
  };

  __device__ seg_ctx segment(long seg) const
  {
    return seg_ctx{seg};
  }

  __device__ void accumulate(const seg_ctx &ctx, long elem, double *acc) const
  {
    long cell = ctx.seg * nelem + elem;
    for (int k = 0; k < nacc; ++k) {
      acc[k] += data[cell * nacc + k];
    }
    visits[cell] += 1; // Not atomic: each element is visited exactly once.
  }

  __device__ void write(const seg_ctx &ctx, int comp, double value) const
  {
    out[ctx.seg * nacc + comp] = value;
  }
};

void
seg_reduce_test_sum_cu(
  const struct gkyl_segmented_reduce *red, const double *data_dev, long nseg, long nelem, int nacc,
  double *out_dev, int *visits_dev
)
{
  struct seg_reduce_test_op op = {data_dev, out_dev, visits_dev, nelem, nacc};
  seg_reduce_sum<32>(red, op, nseg, nelem, nacc);
  cudaDeviceSynchronize();
}
