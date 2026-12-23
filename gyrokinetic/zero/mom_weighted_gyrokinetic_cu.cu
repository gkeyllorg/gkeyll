/* -*- c++ -*- */

extern "C" {
#include <gkyl_mom_weighted_gyrokinetic.h>
#include <gkyl_mom_weighted_gyrokinetic_priv.h>
#include <gkyl_array_ops.h>
#include <float.h>
}

// Constrain the indirect call to this interface's registry. The runtime pointer
// still selects the kernel; unrelated functions with the same PTX signature are
// not candidates. Every selected kernel must occur in the registry.
GKYL_CU_D static __forceinline__ void
mom_weighted_gk_call(
  wmomf_t kernel, const double *dxv, const double *vmap, double mass, double charge,
  const double *bmag, const double *phi, const double *f, const double *wgt, double *out
)
{
  asm volatile("{\n"
               " .param .b64 a0, a1, a2, a3, a4, a5, a6, a7, a8;\n"
               " st.param.b64 [a0], %1;\n"
               " st.param.b64 [a1], %2;\n"
               " st.param.f64 [a2], %3;\n"
               " st.param.f64 [a3], %4;\n"
               " st.param.b64 [a4], %5;\n"
               " st.param.b64 [a5], %6;\n"
               " st.param.b64 [a6], %7;\n"
               " st.param.b64 [a7], %8;\n"
               " st.param.b64 [a8], %9;\n"
               " targets: .calltargets " GKYL_MOM_WEIGHTED_GK_CALL_TARGETS ";\n"
               " call %0, (a0, a1, a2, a3, a4, a5, a6, a7, a8), targets;\n"
               "}\n"
               :
               : "l"(kernel), "l"(dxv), "l"(vmap), "d"(mass), "d"(charge), "l"(bmag), "l"(phi),
                 "l"(f), "l"(wgt), "l"(out)
               : "memory");
}

// CUDA kernel to set device pointers to kernels.
__global__ static void
gkyl_mom_weighted_gk_set_cu_ker_ptrs(
  struct gkyl_mom_weighted_gyrokinetic_kernels *kernels, int *num_mom,
  const struct gkyl_basis cbasis, const struct gkyl_basis pbasis,
  enum gkyl_distribution_moments mom_type, enum gkyl_mom_weight_type wgt_type, bool is_integrated
)
{
  mom_weighted_gk_choose_kernel(
    kernels, num_mom, &cbasis, &pbasis, mom_type, wgt_type, is_integrated
  );
};

void
mom_weighted_gk_choose_kernel_cu(
  struct gkyl_mom_weighted_gyrokinetic_kernels *kernels, int *num_mom,
  const struct gkyl_basis *cbasis, const struct gkyl_basis *pbasis,
  enum gkyl_distribution_moments mom_type, enum gkyl_mom_weight_type wgt_type, bool is_integrated
)
{
  // Allocate num_mom on device so we can copy it back to host.
  int *num_mom_dev = (int *)gkyl_cu_malloc(sizeof(int));

  gkyl_mom_weighted_gk_set_cu_ker_ptrs<<<1, 1>>>(
    kernels, num_mom_dev, *cbasis, *pbasis, mom_type, wgt_type, is_integrated
  );

  gkyl_cu_memcpy(num_mom, num_mom_dev, sizeof(int), GKYL_CU_MEMCPY_D2H);
  gkyl_cu_free(num_mom_dev);
}

#include <gkyl_segmented_reduce_cu_priv.h>

// Largest number of moment coefficients (6 moments x 8 conf-space coefficients).
enum { MOM_WEIGHTED_GK_MAX_NACC = 48 };

// A weighted moment of f in each conf-space cell (segment), summed over its velocity cells.
struct mom_weighted_gk_op {
  double mass, charge;
  struct gkyl_mom_weighted_gyrokinetic_kernels *kernels;
  struct gkyl_rect_grid phase_grid;
  struct gkyl_range conf_rng, vel_rng, phase_rng, wgt_rng;
  enum gkyl_mom_weight_type wgt_type;
  const struct gkyl_array *bmag, *vmap, *wgt, *phi, *fin;
  struct gkyl_array *mout;

  struct seg_ctx {
    int cidx[GKYL_MAX_CDIM]; // Conf-space index.
    long clin; // Conf-space linear index.
    const double *bmag_c, *phi_c; // Conf-space data of the cell.
  };

  __device__ seg_ctx segment(long seg) const
  {
    seg_ctx ctx;
    gkyl_sub_range_inv_idx(&conf_rng, seg, ctx.cidx);
    ctx.clin = gkyl_range_idx(&conf_rng, ctx.cidx);
    ctx.bmag_c = (const double *)gkyl_array_cfetch(bmag, ctx.clin);
    ctx.phi_c = phi ? (const double *)gkyl_array_cfetch(phi, ctx.clin) : NULL;
    return ctx;
  }

  __device__ void accumulate(const seg_ctx &ctx, long vel, double *acc) const
  {
    int cdim = conf_rng.ndim, pidx[GKYL_MAX_DIM];
    seg_reduce_phase_idx(&phase_rng, cdim, ctx.cidx, vel, pidx);
    const double *vmap_c =
      (const double *)gkyl_array_cfetch(vmap, gkyl_range_idx(&vel_rng, pidx + cdim));
    const double *f_c = (const double *)gkyl_array_cfetch(fin, gkyl_range_idx(&phase_rng, pidx));
    const double *wgt_c =
      wgt ?
        (const double *)gkyl_array_cfetch(
          wgt, gkyl_range_idx(&wgt_rng, wgt_type == GKYL_F_MOMENT_WEIGHT_CONF ? pidx : pidx + cdim)
        ) :
        NULL;
    mom_weighted_gk_call(
      kernels->wmom, phase_grid.dx, vmap_c, mass, charge, ctx.bmag_c, ctx.phi_c, f_c, wgt_c, acc
    );
  }

  __device__ void write(const seg_ctx &ctx, int comp, double value) const
  {
    ((double *)gkyl_array_fetch(mout, ctx.clin))[comp] = value;
  }
};

void
gkyl_mom_weighted_gyrokinetic_advance_cu(
  struct gkyl_mom_weighted_gyrokinetic *up, const struct gkyl_range *phase_rng,
  const struct gkyl_range *conf_rng, const struct gkyl_range *wgt_rng,
  const struct gkyl_array *GKYL_RESTRICT wgt, const struct gkyl_array *GKYL_RESTRICT phi,
  const struct gkyl_array *GKYL_RESTRICT fin, struct gkyl_array *GKYL_RESTRICT mout
)
{
  struct mom_weighted_gk_op op = {
    up->mass,
    up->charge,
    up->kernels,
    up->phase_grid,
    *conf_rng,
    up->vel_map->local_vel,
    *phase_rng,
    *wgt_rng,
    up->wgt_type,
    up->gk_geom->geo_corn.bmag->on_dev,
    up->vel_map->vmap->on_dev,
    wgt ? wgt->on_dev : NULL,
    phi ? phi->on_dev : NULL,
    fin->on_dev,
    mout->on_dev
  };
  long num_vel = seg_reduce_num_vel(phase_rng, conf_rng->ndim);
  seg_reduce_sum<MOM_WEIGHTED_GK_MAX_NACC>(up->red, op, conf_rng->volume, num_vel, mout->ncomp);
}
