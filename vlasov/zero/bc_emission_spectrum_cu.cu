/* -*- c++ -*- */

extern "C" {
#include <gkyl_bc_emission_spectrum.h>
#include <gkyl_bc_emission_spectrum_priv.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_ops_priv.h>
}

// start ID for use in various loops
#define START_ID (threadIdx.x + blockIdx.x * blockDim.x)

__global__ static void
gkyl_bc_emission_spectrum_set_exterm_params_cu_ker(
  struct gkyl_emission_spectrum_model *spectrum_model,
  struct gkyl_emission_yield_model *yield_model, int cdim, int vdim, double mass_in, double mass_out
)
{
  spectrum_model->cdim = cdim;
  spectrum_model->vdim = vdim;
  spectrum_model->mass = mass_out;

  yield_model->cdim = cdim;
  yield_model->vdim = vdim;
  yield_model->mass = mass_in;
}

#include <gkyl_segmented_reduce_cu_priv.h>

// Numerator and denominator of the weighted mean yield in each conf-space cell of the impact
// buffer (segment), summed over its velocity cells.
struct bc_emission_spectrum_weight_op {
  int cdim, dir;
  enum gkyl_edge_loc edge;
  struct gkyl_rect_grid grid; // Impact grid.
  struct gkyl_range impact_buff_r, impact_cbuff_r;
  const struct gkyl_array *bflux, *yield;
  struct gkyl_array *weight;

  struct seg_ctx {
    int cidx[GKYL_MAX_CDIM]; // Conf-space index.
    long clin; // Conf-space linear index.
  };

  __device__ seg_ctx segment(long seg) const
  {
    seg_ctx ctx;
    gkyl_sub_range_inv_idx(&impact_cbuff_r, seg, ctx.cidx);
    ctx.clin = gkyl_range_idx(&impact_cbuff_r, ctx.cidx);
    return ctx;
  }

  __device__ void accumulate(const seg_ctx &ctx, long vel, double *acc) const
  {
    int pidx[GKYL_MAX_DIM];
    double xc[GKYL_MAX_DIM];
    seg_reduce_phase_idx(&impact_buff_r, impact_cbuff_r.ndim, ctx.cidx, vel, pidx);
    gkyl_rect_grid_cell_center(&grid, pidx, xc);
    long plin = gkyl_range_idx(&impact_buff_r, pidx);
    const double *inp = (const double *)gkyl_array_cfetch(bflux, plin);
    const double *gain = (const double *)gkyl_array_cfetch(yield, plin);
    bc_weighted_delta(inp, cdim, dir, edge, xc, gain, acc);
  }

  __device__ void write(const seg_ctx &ctx, int comp, double value) const
  {
    ((double *)gkyl_array_fetch(weight, ctx.clin))[comp] = value;
  }
};

__global__ static void
gkyl_bc_emission_spectrum_advance_cu_normalize_ker(
  const struct gkyl_array *weight, struct gkyl_array *k, const struct gkyl_array *flux,
  const struct gkyl_range impact_cbuff_r, struct gkyl_emission_spectrum_model *spectrum_model
)
{
  int cidx[GKYL_MAX_CDIM];
  for (unsigned long tid = threadIdx.x + blockIdx.x * blockDim.x; tid < impact_cbuff_r.volume;
       tid += blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&impact_cbuff_r, tid, cidx);
    long lincC = gkyl_range_idx(&impact_cbuff_r, cidx);

    const double *w = (const double *)gkyl_array_cfetch(weight, lincC);
    const double *boundary_flux = (const double *)gkyl_array_cfetch(flux, lincC);
    double *fac = (double *)gkyl_array_fetch(k, lincC);
    // With no incident flux there is nothing to emit (and the mean yield is 0/0).
    double effective_delta = w[1] != 0.0 ? w[0] / w[1] : 0.0;
    spectrum_model->normalization(fac, spectrum_model, boundary_flux, effective_delta);
  }
}

__global__ static void
gkyl_bc_emission_spectrum_advance_cu_accumulate_ker(
  const struct gkyl_array *spectrum, struct gkyl_array *f_emit, const struct gkyl_array *k,
  const struct gkyl_range emit_buff_r, const struct gkyl_range impact_cbuff_r
)
{
  int pidx[GKYL_MAX_DIM], cidx[GKYL_MAX_CDIM];

  for (unsigned long tid = threadIdx.x + blockIdx.x * blockDim.x; tid < emit_buff_r.volume;
       tid += blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&emit_buff_r, tid, pidx);

    // get conf-space linear index.
    for (unsigned int i = 0; i < impact_cbuff_r.ndim; i++) {
      cidx[i] = pidx[i];
    }
    long lincC = gkyl_range_idx(&impact_cbuff_r, cidx);

    long lincP = gkyl_range_idx(&emit_buff_r, pidx);

    const double *inp = (const double *)gkyl_array_cfetch(spectrum, lincP);
    const double *fac = (const double *)gkyl_array_cfetch(k, lincC);
    double *out = (double *)gkyl_array_fetch(f_emit, lincP);

    for (int c = 0; c < spectrum->ncomp; ++c) {
      out[c] += fac[0] * inp[c];
    }
  }
}

void
gkyl_bc_emission_spectrum_set_extern_params_cu(
  const struct gkyl_bc_emission_spectrum *up, int cdim, int vdim, double mass_in, double mass_out
)
{
  gkyl_bc_emission_spectrum_set_exterm_params_cu_ker<<<1, 1>>>(
    up->spectrum_model->on_dev, up->yield_model->on_dev, cdim, vdim, mass_in, mass_out
  );
}

void
gkyl_bc_emission_spectrum_advance_cu(
  const struct gkyl_bc_emission_spectrum *up, struct gkyl_range *impact_buff_r,
  struct gkyl_range *impact_cbuff_r, struct gkyl_range *emit_buff_r, struct gkyl_array *bflux,
  struct gkyl_array *f_emit, struct gkyl_array *yield, struct gkyl_array *spectrum,
  struct gkyl_array *weight, struct gkyl_array *flux, struct gkyl_array *k
)
{
  // Calculate weighted mean numerator and denominator.
  assert(weight->ncomp == 2);
  struct bc_emission_spectrum_weight_op op = {up->cdim,      up->dir,        up->edge,
                                              *up->grid,     *impact_buff_r, *impact_cbuff_r,
                                              bflux->on_dev, yield->on_dev,  weight->on_dev};
  seg_reduce_sum<2>(
    up->red, op, impact_cbuff_r->volume, seg_reduce_num_vel(impact_buff_r, impact_cbuff_r->ndim), 2
  );

  int nblocks = impact_cbuff_r->nblocks, nthreads = impact_cbuff_r->nthreads;
  gkyl_bc_emission_spectrum_advance_cu_normalize_ker<<<nblocks, nthreads>>>(
    weight->on_dev, k->on_dev, flux->on_dev, *impact_cbuff_r, up->spectrum_model->on_dev
  );

  nblocks = emit_buff_r->nblocks;
  nthreads = emit_buff_r->nthreads;

  // Finish weighted mean calculation and accumulate to buffer
  gkyl_bc_emission_spectrum_advance_cu_accumulate_ker<<<nblocks, nthreads>>>(
    spectrum->on_dev, f_emit->on_dev, k->on_dev, *emit_buff_r, *impact_cbuff_r
  );
}
