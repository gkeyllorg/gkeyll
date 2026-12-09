/* -*- c++ -*- */

#include <math.h>
#include <time.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_ops_priv.h>
#include <gkyl_dg_calc_pkpm_vars.h>
#include <gkyl_dg_calc_pkpm_vars_priv.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_eqn.h>
#include <gkyl_util.h>
}

extern "C" bool
gkyl_dg_calc_pkpm_vars_pressure_fast_cu(struct gkyl_dg_calc_pkpm_vars *, const struct gkyl_range *, const struct gkyl_array *, const struct gkyl_array *, struct gkyl_array *);
extern "C" bool
gkyl_dg_calc_pkpm_vars_set_fast_cu(struct gkyl_dg_calc_pkpm_vars *, const struct gkyl_range *, const struct gkyl_array *, const struct gkyl_array *, const struct gkyl_array *, const struct gkyl_array *, struct gkyl_array *);
extern "C" bool
gkyl_dg_calc_pkpm_vars_copy_fast_cu(struct gkyl_dg_calc_pkpm_vars *, const struct gkyl_range *, struct gkyl_array *, struct gkyl_array *);
extern "C" bool
gkyl_dg_calc_pkpm_vars_u_set_fast_cu(struct gkyl_dg_calc_pkpm_vars *, const struct gkyl_range *, const struct gkyl_array *, const struct gkyl_array *, struct gkyl_array *);
extern "C" bool
gkyl_dg_calc_pkpm_vars_u_copy_fast_cu(struct gkyl_dg_calc_pkpm_vars *, const struct gkyl_range *, struct gkyl_array *);
extern "C" bool
gkyl_dg_calc_pkpm_vars_accel_fast_cu(struct gkyl_dg_calc_pkpm_vars *, const struct gkyl_range *, const struct gkyl_array *, const struct gkyl_array *, const struct gkyl_array *, const struct gkyl_array *, const struct gkyl_array *, struct gkyl_array *);
extern "C" bool
gkyl_dg_calc_pkpm_vars_penalization_fast_cu(struct gkyl_dg_calc_pkpm_vars *, const struct gkyl_range *, const struct gkyl_range *, const struct gkyl_array *, const struct gkyl_array *, const struct gkyl_array *, const struct gkyl_array *, struct gkyl_array *, struct gkyl_array *);
extern "C" bool
gkyl_dg_calc_pkpm_integrated_vars_fast_cu(struct gkyl_dg_calc_pkpm_vars *, const struct gkyl_range *, const struct gkyl_array *, const struct gkyl_array *, const struct gkyl_array *, struct gkyl_array *);
extern "C" bool
gkyl_dg_calc_pkpm_vars_source_fast_cu(struct gkyl_dg_calc_pkpm_vars *, const struct gkyl_range *, const struct gkyl_array *, const struct gkyl_array *, const struct gkyl_array *, struct gkyl_array *);

// Constrain the indirect call to this interface's registry. The runtime pointer
// still selects the kernel; unrelated functions with the same PTX signature are
// not candidates. Every selected kernel must occur in the registry.
GKYL_CU_D static __forceinline__ void
pkpm_accel_call(
  pkpm_accel_t kernel, const double *dxv, const double *prim_surf_l, const double *prim_surf_c,
  const double *prim_surf_r, const double *prim_c, const double *bvar_c, const double *nu_c,
  double *pkpm_accel
)
{
  asm volatile("{\n"
               " .param .b64 a0, a1, a2, a3, a4, a5, a6, a7;\n"
               " st.param.b64 [a0], %1;\n"
               " st.param.b64 [a1], %2;\n"
               " st.param.b64 [a2], %3;\n"
               " st.param.b64 [a3], %4;\n"
               " st.param.b64 [a4], %5;\n"
               " st.param.b64 [a5], %6;\n"
               " st.param.b64 [a6], %7;\n"
               " st.param.b64 [a7], %8;\n"
               " targets: .calltargets " GKYL_PKPM_ACCEL_CALL_TARGETS ";\n"
               " call %0, (a0, a1, a2, a3, a4, a5, a6, a7), targets;\n"
               "}\n"
               :
               : "l"(kernel), "l"(dxv), "l"(prim_surf_l), "l"(prim_surf_c), "l"(prim_surf_r),
                 "l"(prim_c), "l"(bvar_c), "l"(nu_c), "l"(pkpm_accel)
               : "memory");
}

__global__ static void
gkyl_dg_calc_pkpm_vars_set_cu_kernel(
  gkyl_dg_calc_pkpm_vars *up, struct gkyl_nmat *As, struct gkyl_nmat *xs,
  struct gkyl_range conf_range, const struct gkyl_array *vlasov_pkpm_moms,
  const struct gkyl_array *euler_pkpm, const struct gkyl_array *p_ij,
  const struct gkyl_array *pkpm_div_ppar, struct gkyl_array *cell_avg_prim
)
{
  int idx[GKYL_MAX_DIM];

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)conf_range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&conf_range, linc1, idx);

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long loc = gkyl_range_idx(&conf_range, idx);
    // fetch the correct count in the matrix (since we solve Ncomp systems in each cell)
    long count = linc1 * up->Ncomp;

    const double *vlasov_pkpm_moms_d = (const double *)gkyl_array_cfetch(vlasov_pkpm_moms, loc);
    const double *euler_pkpm_d = (const double *)gkyl_array_cfetch(euler_pkpm, loc);
    const double *p_ij_d = (const double *)gkyl_array_cfetch(p_ij, loc);
    const double *pkpm_div_ppar_d = (const double *)gkyl_array_cfetch(pkpm_div_ppar, loc);

    int *cell_avg_prim_d = (int *)gkyl_array_fetch(cell_avg_prim, loc);

    struct gkyl_nmat As_cell = gkyl_nmat_view_at(As, (size_t)count);
    struct gkyl_nmat xs_cell = gkyl_nmat_view_at(xs, (size_t)count);
    cell_avg_prim_d[0] = up->pkpm_set(
      0, &As_cell, &xs_cell, vlasov_pkpm_moms_d, euler_pkpm_d, p_ij_d, pkpm_div_ppar_d
    );
  }
}

__global__ static void
gkyl_dg_calc_pkpm_vars_copy_cu_kernel(
  gkyl_dg_calc_pkpm_vars *up, struct gkyl_nmat *xs, struct gkyl_range conf_range,
  struct gkyl_array *prim, struct gkyl_array *prim_surf
)
{
  int idx[GKYL_MAX_DIM];

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)conf_range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&conf_range, linc1, idx);

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long loc = gkyl_range_idx(&conf_range, idx);
    // fetch the correct count in the matrix (since we solve Ncomp systems in each cell)
    long count = linc1 * up->Ncomp;

    double *prim_d = (double *)gkyl_array_fetch(prim, loc);
    double *prim_surf_d = (double *)gkyl_array_fetch(prim_surf, loc);

    struct gkyl_nmat xs_cell = gkyl_nmat_view_at(xs, (size_t)count);
    up->pkpm_copy(0, &xs_cell, prim_d, prim_surf_d);
  }
}

// Host-side wrapper for pkpm primitive variable calculation
void
gkyl_dg_calc_pkpm_vars_advance_cu(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_array *vlasov_pkpm_moms,
  const struct gkyl_array *euler_pkpm, const struct gkyl_array *p_ij,
  const struct gkyl_array *pkpm_div_ppar, struct gkyl_array *cell_avg_prim, struct gkyl_array *prim,
  struct gkyl_array *prim_surf
)
{
  struct gkyl_range conf_range = up->mem_range;
  if (conf_range.volume <= 0) {
    return;
  }

  if (up->use_fast_vars_cu) {
    if (gkyl_dg_calc_pkpm_vars_set_fast_cu(
          up, &conf_range, vlasov_pkpm_moms, euler_pkpm, p_ij, pkpm_div_ppar, cell_avg_prim
        ) &&
        gkyl_dg_calc_pkpm_vars_copy_fast_cu(up, &conf_range, prim, prim_surf)) {
      return;
    }
  }

  int nthreads = (conf_range.nthreads > 0 && conf_range.nthreads <= 1024) ?
                   conf_range.nthreads :
                   GKYL_DEFAULT_NUM_THREADS;
  int nblocks = gkyl_cu_nblocks_capped(conf_range.volume, nthreads, 65535);
  if (nblocks <= 0) {
    return;
  }
  gkyl_dg_calc_pkpm_vars_set_cu_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
    up->on_dev, up->As->on_dev, up->xs->on_dev, conf_range, vlasov_pkpm_moms->on_dev,
    euler_pkpm->on_dev, p_ij->on_dev, pkpm_div_ppar->on_dev, cell_avg_prim->on_dev
  );

  if (up->poly_order > 1) {
    bool status = gkyl_nmat_linsolve_lu_pa(up->mem, up->As, up->xs);
    assert(status);
  }

  gkyl_dg_calc_pkpm_vars_copy_cu_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
    up->on_dev, up->xs->on_dev, conf_range, prim->on_dev, prim_surf->on_dev
  );
}

__global__ static void
gkyl_dg_calc_pkpm_vars_u_set_cu_kernel(
  gkyl_dg_calc_pkpm_vars *up, struct gkyl_nmat *As, struct gkyl_nmat *xs,
  struct gkyl_range conf_range, const struct gkyl_array *vlasov_pkpm_moms,
  const struct gkyl_array *euler_pkpm, struct gkyl_array *cell_avg_prim
)
{
  int idx[GKYL_MAX_DIM];

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)conf_range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&conf_range, linc1, idx);

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long loc = gkyl_range_idx(&conf_range, idx);
    // fetch the correct count in the matrix (since we solve Ncomp systems in each cell)
    long count = linc1 * 3;

    const double *vlasov_pkpm_moms_d = (const double *)gkyl_array_cfetch(vlasov_pkpm_moms, loc);
    const double *euler_pkpm_d = (const double *)gkyl_array_cfetch(euler_pkpm, loc);

    int *cell_avg_prim_d = (int *)gkyl_array_fetch(cell_avg_prim, loc);

    struct gkyl_nmat As_cell = gkyl_nmat_view_at(As, (size_t)count);
    struct gkyl_nmat xs_cell = gkyl_nmat_view_at(xs, (size_t)count);
    cell_avg_prim_d[0] = up->pkpm_u_set(0, &As_cell, &xs_cell, vlasov_pkpm_moms_d, euler_pkpm_d);
  }
}

__global__ static void
gkyl_dg_calc_pkpm_vars_u_copy_cu_kernel(
  gkyl_dg_calc_pkpm_vars *up, struct gkyl_nmat *xs, struct gkyl_range conf_range,
  struct gkyl_array *pkpm_u
)
{
  int idx[GKYL_MAX_DIM];

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)conf_range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&conf_range, linc1, idx);

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long loc = gkyl_range_idx(&conf_range, idx);
    // fetch the correct count in the matrix (since we solve Ncomp systems in each cell)
    long count = linc1 * 3;

    double *pkpm_u_d = (double *)gkyl_array_fetch(pkpm_u, loc);

    struct gkyl_nmat xs_cell = gkyl_nmat_view_at(xs, (size_t)count);
    up->pkpm_u_copy(0, &xs_cell, pkpm_u_d);
  }
}

// Host-side wrapper for pkpm flow velocity calculation
void
gkyl_dg_calc_pkpm_vars_u_cu(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_array *vlasov_pkpm_moms,
  const struct gkyl_array *euler_pkpm, struct gkyl_array *cell_avg_prim, struct gkyl_array *pkpm_u
)
{
  struct gkyl_range conf_range = up->mem_range;
  if (conf_range.volume <= 0) {
    return;
  }

  if (up->use_fast_vars_cu) {
    if (gkyl_dg_calc_pkpm_vars_u_set_fast_cu(
          up, &conf_range, vlasov_pkpm_moms, euler_pkpm, cell_avg_prim
        ) &&
        gkyl_dg_calc_pkpm_vars_u_copy_fast_cu(up, &conf_range, pkpm_u)) {
      return;
    }
  }

  int nthreads = (conf_range.nthreads > 0 && conf_range.nthreads <= 1024) ?
                   conf_range.nthreads :
                   GKYL_DEFAULT_NUM_THREADS;
  int nblocks = gkyl_cu_nblocks_capped(conf_range.volume, nthreads, 65535);
  if (nblocks <= 0) {
    return;
  }
  gkyl_dg_calc_pkpm_vars_u_set_cu_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
    up->on_dev, up->As_u->on_dev, up->xs_u->on_dev, conf_range, vlasov_pkpm_moms->on_dev,
    euler_pkpm->on_dev, cell_avg_prim->on_dev
  );

  if (up->poly_order > 1) {
    bool status = gkyl_nmat_linsolve_lu_pa(up->mem_u, up->As_u, up->xs_u);
    assert(status);
  }

  gkyl_dg_calc_pkpm_vars_u_copy_cu_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
    up->on_dev, up->xs_u->on_dev, conf_range, pkpm_u->on_dev
  );
}

__global__ void
gkyl_calc_pkpm_vars_pressure_cu_kernel(
  struct gkyl_dg_calc_pkpm_vars *up, struct gkyl_range conf_range, const struct gkyl_array *bvar,
  const struct gkyl_array *vlasov_pkpm_moms, struct gkyl_array *p_ij
)
{
  int idx[GKYL_MAX_DIM];

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)conf_range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&conf_range, linc1, idx);

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long loc = gkyl_range_idx(&conf_range, idx);

    const double *bvar_d = (const double *)gkyl_array_cfetch(bvar, loc);
    const double *vlasov_pkpm_moms_d = (const double *)gkyl_array_cfetch(vlasov_pkpm_moms, loc);

    double *p_ij_d = (double *)gkyl_array_fetch(p_ij, loc);
    up->pkpm_pressure(bvar_d, vlasov_pkpm_moms_d, p_ij_d);
  }
}

// Host-side wrapper for pkpm pressure calculation
void
gkyl_dg_calc_pkpm_vars_pressure_cu(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *bvar, const struct gkyl_array *vlasov_pkpm_moms, struct gkyl_array *p_ij
)
{
  if (!conf_range || conf_range->volume <= 0) {
    return;
  }
  if (gkyl_dg_calc_pkpm_vars_pressure_fast_cu(up, conf_range, bvar, vlasov_pkpm_moms, p_ij)) {
    return;
  }
  int nthreads = (conf_range->nthreads > 0 && conf_range->nthreads <= 1024) ?
                   conf_range->nthreads :
                   GKYL_DEFAULT_NUM_THREADS;
  int nblocks = gkyl_cu_nblocks_capped(conf_range->volume, nthreads, 65535);
  if (nblocks <= 0) {
    return;
  }
  gkyl_calc_pkpm_vars_pressure_cu_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
    up->on_dev, *conf_range, bvar->on_dev, vlasov_pkpm_moms->on_dev, p_ij->on_dev
  );
}

__global__ void
gkyl_dg_calc_pkpm_vars_accel_cu_kernel(
  struct gkyl_dg_calc_pkpm_vars *up, struct gkyl_range conf_range,
  const struct gkyl_array *prim_surf, const struct gkyl_array *prim, const struct gkyl_array *bvar,
  const struct gkyl_array *div_b, const struct gkyl_array *nu, struct gkyl_array *pkpm_accel
)
{
  int cdim = up->cdim;
  int idxl[GKYL_MAX_DIM], idxc[GKYL_MAX_DIM], idxr[GKYL_MAX_DIM];
  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)conf_range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&conf_range, linc1, idxc);

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long linc = gkyl_range_idx(&conf_range, idxc);

    const double *prim_surf_c = (const double *)gkyl_array_cfetch(prim_surf, linc);

    const double *prim_d = (const double *)gkyl_array_cfetch(prim, linc);
    const double *bvar_d = (const double *)gkyl_array_cfetch(bvar, linc);
    const double *div_b_d = (const double *)gkyl_array_cfetch(div_b, linc);
    const double *nu_d = (const double *)gkyl_array_cfetch(nu, linc);

    double *pkpm_accel_d = (double *)gkyl_array_fetch(pkpm_accel, linc);

    // Compute T_perp/m div(b) and p_force
    up->pkpm_p_force(prim_d, div_b_d, pkpm_accel_d);

    for (int dir = 0; dir < cdim; ++dir) {
      gkyl_copy_int_arr(cdim, idxc, idxl);
      gkyl_copy_int_arr(cdim, idxc, idxr);

      idxl[dir] = idxl[dir] - 1;
      idxr[dir] = idxr[dir] + 1;

      long linl = gkyl_range_idx(&conf_range, idxl);
      long linr = gkyl_range_idx(&conf_range, idxr);

      const double *prim_surf_l = (const double *)gkyl_array_cfetch(prim_surf, linl);
      const double *prim_surf_r = (const double *)gkyl_array_cfetch(prim_surf, linr);

      pkpm_accel_call(
        up->pkpm_accel[dir], up->conf_grid.dx, prim_surf_l, prim_surf_c, prim_surf_r, prim_d,
        bvar_d, nu_d, pkpm_accel_d
      );
    }
  }
}

// Host-side wrapper for pkpm acceleration variable calculations with averaging for gradients
void
gkyl_dg_calc_pkpm_vars_accel_cu(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *prim_surf, const struct gkyl_array *prim, const struct gkyl_array *bvar,
  const struct gkyl_array *div_b, const struct gkyl_array *nu, struct gkyl_array *pkpm_accel
)
{
  if (!conf_range || conf_range->volume <= 0) {
    return;
  }
  if (gkyl_dg_calc_pkpm_vars_accel_fast_cu(
        up, conf_range, prim_surf, prim, bvar, div_b, nu, pkpm_accel
      )) {
    return;
  }
  int nthreads = (conf_range->nthreads > 0 && conf_range->nthreads <= 1024) ?
                   conf_range->nthreads :
                   GKYL_DEFAULT_NUM_THREADS;
  int nblocks = gkyl_cu_nblocks_capped(conf_range->volume, nthreads, 65535);
  if (nblocks <= 0) {
    return;
  }
  gkyl_dg_calc_pkpm_vars_accel_cu_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
    up->on_dev, *conf_range, prim_surf->on_dev, prim->on_dev, bvar->on_dev, div_b->on_dev,
    nu->on_dev, pkpm_accel->on_dev
  );
}

__global__ void
gkyl_dg_calc_pkpm_vars_penalization_cu_kernel(
  struct gkyl_dg_calc_pkpm_vars *up, struct gkyl_range conf_range, struct gkyl_range conf_range_ext,
  const struct gkyl_array *vlasov_pkpm_moms, const struct gkyl_array *p_ij,
  const struct gkyl_array *prim, const struct gkyl_array *euler_pkpm, struct gkyl_array *pkpm_lax,
  struct gkyl_array *pkpm_penalization
)
{
  int cdim = up->cdim;
  int idxl[GKYL_MAX_DIM], idxc[GKYL_MAX_DIM], idxr[GKYL_MAX_DIM];
  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)conf_range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&conf_range, linc1, idxc);

    const struct gkyl_wave_cell_geom *geom = gkyl_wave_geom_get(up->geom, idxc);

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long linc = gkyl_range_idx(&conf_range, idxc);

    const double *vlasov_pkpm_moms_d = (const double *)gkyl_array_cfetch(vlasov_pkpm_moms, linc);
    const double *p_ij_d = (const double *)gkyl_array_cfetch(p_ij, linc);
    const double *prim_d = (const double *)gkyl_array_cfetch(prim, linc);
    const double *euler_pkpm_d = (const double *)gkyl_array_cfetch(euler_pkpm, linc);

    double *pkpm_lax_d = (double *)gkyl_array_fetch(pkpm_lax, linc);
    double *pkpm_penalization_d = (double *)gkyl_array_fetch(pkpm_penalization, linc);

    for (int dir = 0; dir < cdim; ++dir) {
      gkyl_copy_int_arr(cdim, idxc, idxl);

      // Each cell owns their *lower* edge surface evaluation so we need both
      // the cell we are in (linc) and our lower neighbor (linl) to compute
      // the penalization surface expansions at the lower edge surface.
      idxl[dir] = idxl[dir] - 1;
      long linl = gkyl_range_idx(&conf_range, idxl);

      const double *vlasov_pkpm_moms_l = (const double *)gkyl_array_cfetch(vlasov_pkpm_moms, linl);
      const double *p_ij_l = (const double *)gkyl_array_cfetch(p_ij, linl);
      const double *prim_l = (const double *)gkyl_array_cfetch(prim, linl);
      const double *euler_pkpm_l = (const double *)gkyl_array_cfetch(euler_pkpm, linl);

      up->pkpm_penalization[dir](
        up->tol, up->force_lax, up->wv_eqn, geom, vlasov_pkpm_moms_l, vlasov_pkpm_moms_d, p_ij_l,
        p_ij_d, prim_l, prim_d, euler_pkpm_l, euler_pkpm_d, pkpm_lax_d, pkpm_penalization_d
      );

      // If the configuration-space index is at the local configuration space upper value,
      // we are at the configuration space upper edge and we also need to evaluate the
      // penalization terms at the upper edge interface. We index into the ghost cells (linr)
      // and following the convention of each cell owning their lower surface expansion,
      // the upper edge surface expansions are store in the ghost cells of the array.
      if (idxc[dir] == conf_range.upper[dir]) {
        gkyl_copy_int_arr(cdim, idxc, idxr);
        idxr[dir] = idxr[dir] + 1;
        long linr = gkyl_range_idx(&conf_range_ext, idxr);

        const struct gkyl_wave_cell_geom *geom_r = gkyl_wave_geom_get(up->geom, idxr);

        const double *vlasov_pkpm_moms_r =
          (const double *)gkyl_array_cfetch(vlasov_pkpm_moms, linr);
        const double *p_ij_r = (const double *)gkyl_array_cfetch(p_ij, linr);
        const double *prim_r = (const double *)gkyl_array_cfetch(prim, linr);
        const double *euler_pkpm_r = (const double *)gkyl_array_cfetch(euler_pkpm, linr);

        double *pkpm_lax_r = (double *)gkyl_array_fetch(pkpm_lax, linr);
        double *pkpm_penalization_r = (double *)gkyl_array_fetch(pkpm_penalization, linr);

        up->pkpm_penalization[dir](
          up->tol, up->force_lax, up->wv_eqn, geom_r, vlasov_pkpm_moms_d, vlasov_pkpm_moms_r,
          p_ij_d, p_ij_r, prim_d, prim_r, euler_pkpm_d, euler_pkpm_r, pkpm_lax_r,
          pkpm_penalization_r
        );
      }
    }
  }
}

// Host-side wrapper for surface expansions of pkpm penalization variables calculation
void
gkyl_dg_calc_pkpm_vars_penalization_cu(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *conf_range_ext, const struct gkyl_array *vlasov_pkpm_moms,
  const struct gkyl_array *p_ij, const struct gkyl_array *prim, const struct gkyl_array *euler_pkpm,
  struct gkyl_array *pkpm_lax, struct gkyl_array *pkpm_penalization
)
{
  if (!up || !conf_range || conf_range->volume <= 0 || !conf_range_ext ||
      conf_range_ext->volume <= 0) {
    return;
  }
  if (gkyl_dg_calc_pkpm_vars_penalization_fast_cu(
        up, conf_range, conf_range_ext, vlasov_pkpm_moms, p_ij, prim, euler_pkpm, pkpm_lax,
        pkpm_penalization
      )) {
    return;
  }
  int nthreads = (conf_range->nthreads > 0 && conf_range->nthreads <= 1024) ?
                   conf_range->nthreads :
                   GKYL_DEFAULT_NUM_THREADS;
  int nblocks = gkyl_cu_nblocks_capped(conf_range->volume, nthreads, 65535);
  if (nblocks <= 0) {
    return;
  }
  gkyl_dg_calc_pkpm_vars_penalization_cu_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
    up->on_dev, *conf_range, *conf_range_ext, vlasov_pkpm_moms->on_dev, p_ij->on_dev, prim->on_dev,
    euler_pkpm->on_dev, pkpm_lax->on_dev, pkpm_penalization->on_dev
  );
}

__global__ void
gkyl_dg_calc_pkpm_integrated_vars_cu_kernel(
  struct gkyl_dg_calc_pkpm_vars *up, struct gkyl_range conf_range,
  const struct gkyl_array *vlasov_pkpm_moms, const struct gkyl_array *euler_pkpm,
  const struct gkyl_array *prim, struct gkyl_array *int_pkpm_vars
)
{
  int idx[GKYL_MAX_DIM];

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)conf_range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&conf_range, linc1, idx);

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long loc = gkyl_range_idx(&conf_range, idx);

    const double *vlasov_pkpm_moms_d = (const double *)gkyl_array_cfetch(vlasov_pkpm_moms, loc);
    const double *euler_pkpm_d = (const double *)gkyl_array_cfetch(euler_pkpm, loc);
    const double *prim_d = (const double *)gkyl_array_cfetch(prim, loc);

    double *int_pkpm_vars_d = (double *)gkyl_array_fetch(int_pkpm_vars, loc);
    up->pkpm_int(vlasov_pkpm_moms_d, euler_pkpm_d, prim_d, int_pkpm_vars_d);
  }
}

// Host-side wrapper for pkpm integrated variables calculation
void
gkyl_dg_calc_pkpm_integrated_vars_cu(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *vlasov_pkpm_moms, const struct gkyl_array *euler_pkpm,
  const struct gkyl_array *prim, struct gkyl_array *int_pkpm_vars
)
{
  if (!conf_range || conf_range->volume <= 0) {
    return;
  }
  if (gkyl_dg_calc_pkpm_integrated_vars_fast_cu(
        up, conf_range, vlasov_pkpm_moms, euler_pkpm, prim, int_pkpm_vars
      )) {
    return;
  }
  int nthreads = (conf_range->nthreads > 0 && conf_range->nthreads <= 1024) ?
                   conf_range->nthreads :
                   GKYL_DEFAULT_NUM_THREADS;
  int nblocks = gkyl_cu_nblocks_capped(conf_range->volume, nthreads, 65535);
  if (nblocks <= 0) {
    return;
  }
  gkyl_dg_calc_pkpm_integrated_vars_cu_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
    up->on_dev, *conf_range, vlasov_pkpm_moms->on_dev, euler_pkpm->on_dev, prim->on_dev,
    int_pkpm_vars->on_dev
  );
}

__global__ void
gkyl_dg_calc_pkpm_vars_source_cu_kernel(
  struct gkyl_dg_calc_pkpm_vars *up, struct gkyl_range conf_range, const struct gkyl_array *qmem,
  const struct gkyl_array *vlasov_pkpm_moms, const struct gkyl_array *euler_pkpm,
  struct gkyl_array *rhs
)
{
  int idx[GKYL_MAX_DIM];

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)conf_range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&conf_range, linc1, idx);

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long loc = gkyl_range_idx(&conf_range, idx);

    const double *qmem_d = (const double *)gkyl_array_cfetch(qmem, loc);
    const double *vlasov_pkpm_moms_d = (const double *)gkyl_array_cfetch(vlasov_pkpm_moms, loc);
    const double *euler_pkpm_d = (const double *)gkyl_array_cfetch(euler_pkpm, loc);

    double *rhs_d = (double *)gkyl_array_fetch(rhs, loc);
    up->pkpm_source(qmem_d, vlasov_pkpm_moms_d, euler_pkpm_d, rhs_d);
  }
}

// Host-side wrapper for pkpm source term calculations
void
gkyl_dg_calc_pkpm_vars_source_cu(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *qmem, const struct gkyl_array *vlasov_pkpm_moms,
  const struct gkyl_array *euler_pkpm, struct gkyl_array *rhs
)
{
  if (!conf_range || conf_range->volume <= 0) {
    return;
  }
  if (gkyl_dg_calc_pkpm_vars_source_fast_cu(
        up, conf_range, qmem, vlasov_pkpm_moms, euler_pkpm, rhs
      )) {
    return;
  }
  int nthreads = (conf_range->nthreads > 0 && conf_range->nthreads <= 1024) ?
                   conf_range->nthreads :
                   GKYL_DEFAULT_NUM_THREADS;
  int nblocks = gkyl_cu_nblocks_capped(conf_range->volume, nthreads, 65535);
  if (nblocks <= 0) {
    return;
  }
  gkyl_dg_calc_pkpm_vars_source_cu_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
    up->on_dev, *conf_range, qmem->on_dev, vlasov_pkpm_moms->on_dev, euler_pkpm->on_dev, rhs->on_dev
  );
}

__global__ void
gkyl_dg_calc_pkpm_vars_io_cu_kernel(
  struct gkyl_dg_calc_pkpm_vars *up, struct gkyl_range conf_range,
  const struct gkyl_array *vlasov_pkpm_moms, const struct gkyl_array *euler_pkpm,
  const struct gkyl_array *p_ij, const struct gkyl_array *prim, const struct gkyl_array *pkpm_accel,
  struct gkyl_array *fluid_io, struct gkyl_array *pkpm_vars_io
)
{
  int idx[GKYL_MAX_DIM];

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)conf_range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&conf_range, linc1, idx);

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long loc = gkyl_range_idx(&conf_range, idx);

    const double *vlasov_pkpm_moms_d = (const double *)gkyl_array_cfetch(vlasov_pkpm_moms, loc);
    const double *euler_pkpm_d = (const double *)gkyl_array_cfetch(euler_pkpm, loc);
    const double *p_ij_d = (const double *)gkyl_array_cfetch(p_ij, loc);
    const double *prim_d = (const double *)gkyl_array_cfetch(prim, loc);
    const double *pkpm_accel_d = (const double *)gkyl_array_cfetch(pkpm_accel, loc);

    double *fluid_io_d = (double *)gkyl_array_fetch(fluid_io, loc);
    double *pkpm_vars_io_d = (double *)gkyl_array_fetch(pkpm_vars_io, loc);
    up->pkpm_io(
      vlasov_pkpm_moms_d, euler_pkpm_d, p_ij_d, prim_d, pkpm_accel_d, fluid_io_d, pkpm_vars_io_d
    );
  }
}

// Host-side wrapper for pkpm io. Computes conserved variables and copies primitive and acceleration variables to output array
void
gkyl_dg_calc_pkpm_vars_io_cu(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *vlasov_pkpm_moms, const struct gkyl_array *euler_pkpm,
  const struct gkyl_array *p_ij, const struct gkyl_array *prim, const struct gkyl_array *pkpm_accel,
  struct gkyl_array *fluid_io, struct gkyl_array *pkpm_vars_io
)
{
  if (!conf_range || conf_range->volume <= 0) {
    return;
  }
  if (gkyl_dg_calc_pkpm_vars_io_fast_cu(
        up, conf_range, vlasov_pkpm_moms, euler_pkpm, p_ij, prim, pkpm_accel, fluid_io, pkpm_vars_io
      )) {
    return;
  }
  int nthreads = (conf_range->nthreads > 0 && conf_range->nthreads <= 1024) ?
                   conf_range->nthreads :
                   GKYL_DEFAULT_NUM_THREADS;
  int nblocks = gkyl_cu_nblocks_capped(conf_range->volume, nthreads, 65535);
  if (nblocks <= 0) {
    return;
  }
  gkyl_dg_calc_pkpm_vars_io_cu_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
    up->on_dev, *conf_range, vlasov_pkpm_moms->on_dev, euler_pkpm->on_dev, p_ij->on_dev,
    prim->on_dev, pkpm_accel->on_dev, fluid_io->on_dev, pkpm_vars_io->on_dev
  );
}

__global__ void
gkyl_dg_calc_pkpm_vars_limiter_cu_kernel(
  struct gkyl_dg_calc_pkpm_vars *up, struct gkyl_range conf_range, const struct gkyl_array *prim,
  const struct gkyl_array *vlasov_pkpm_moms, const struct gkyl_array *p_ij, struct gkyl_array *fluid
)
{
  int cdim = up->cdim;
  int idxl[GKYL_MAX_DIM], idxc[GKYL_MAX_DIM], idxr[GKYL_MAX_DIM];
  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)conf_range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&conf_range, linc1, idxc);
    const struct gkyl_wave_cell_geom *geom = gkyl_wave_geom_get(up->geom, idxc);

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long linc = gkyl_range_idx(&conf_range, idxc);

    const double *prim_c = (const double *)gkyl_array_cfetch(prim, linc);
    const double *vlasov_pkpm_moms_c = (const double *)gkyl_array_cfetch(vlasov_pkpm_moms, linc);
    const double *p_ij_c = (const double *)gkyl_array_cfetch(p_ij, linc);

    double *fluid_c = (double *)gkyl_array_fetch(fluid, linc);
    for (int dir = 0; dir < cdim; ++dir) {
      gkyl_copy_int_arr(cdim, idxc, idxl);
      gkyl_copy_int_arr(cdim, idxc, idxr);

      idxl[dir] = idxl[dir] - 1;
      idxr[dir] = idxr[dir] + 1;

      long linl = gkyl_range_idx(&conf_range, idxl);
      long linr = gkyl_range_idx(&conf_range, idxr);

      const double *vlasov_pkpm_moms_l = (const double *)gkyl_array_cfetch(vlasov_pkpm_moms, linl);
      const double *vlasov_pkpm_moms_r = (const double *)gkyl_array_cfetch(vlasov_pkpm_moms, linr);
      const double *p_ij_l = (const double *)gkyl_array_cfetch(p_ij, linl);
      const double *p_ij_r = (const double *)gkyl_array_cfetch(p_ij, linr);

      double *fluid_l = (double *)gkyl_array_fetch(fluid, linl);
      double *fluid_r = (double *)gkyl_array_fetch(fluid, linr);

      up->pkpm_limiter[dir](
        up->limiter_fac, up->wv_eqn, geom, prim_c, vlasov_pkpm_moms_l, vlasov_pkpm_moms_c,
        vlasov_pkpm_moms_r, p_ij_l, p_ij_c, p_ij_r, fluid_l, fluid_c, fluid_r
      );
    }
  }
}

// Host-side wrapper for slope limiter of fluid variables
void
gkyl_dg_calc_pkpm_vars_limiter_cu(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *prim, const struct gkyl_array *vlasov_pkpm_moms,
  const struct gkyl_array *p_ij, struct gkyl_array *fluid
)
{
  if (!conf_range || conf_range->volume <= 0) {
    return;
  }
  if (gkyl_dg_calc_pkpm_vars_limiter_fast_cu(up, conf_range, prim, vlasov_pkpm_moms, p_ij, fluid)) {
    return;
  }

  // Fallback for bases without a direct-dispatch specialization (1x p3,
  // 2x tensor p2): the original indirect-call kernel.
  int nthreads = (conf_range->nthreads > 0 && conf_range->nthreads <= 1024) ?
                   conf_range->nthreads :
                   GKYL_DEFAULT_NUM_THREADS;
  int nblocks = gkyl_cu_nblocks_capped(conf_range->volume, nthreads, 65535);
  if (nblocks <= 0) {
    return;
  }
  gkyl_dg_calc_pkpm_vars_limiter_cu_kernel<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
    up->on_dev, *conf_range, prim->on_dev, vlasov_pkpm_moms->on_dev, p_ij->on_dev, fluid->on_dev
  );
}

// CUDA kernel to set device pointers to pkpm vars kernel functions
// Doing function pointer stuff in here avoids troublesome cudaMemcpyFromSymbol
__global__ static void
dg_calc_pkpm_vars_set_cu_dev_ptrs(
  struct gkyl_dg_calc_pkpm_vars *up, enum gkyl_basis_type b_type, int cdim, int poly_order
)
{
  up->pkpm_set = choose_pkpm_set_kern(b_type, cdim, poly_order);
  up->pkpm_copy = choose_pkpm_copy_kern(b_type, cdim, poly_order);
  up->pkpm_u_set = choose_pkpm_u_set_kern(b_type, cdim, poly_order);
  up->pkpm_u_copy = choose_pkpm_u_copy_kern(b_type, cdim, poly_order);
  up->pkpm_pressure = choose_pkpm_pressure_kern(b_type, cdim, poly_order);
  up->pkpm_p_force = choose_pkpm_p_force_kern(b_type, cdim, poly_order);
  up->pkpm_source = choose_pkpm_source_kern(b_type, cdim, poly_order);
  up->pkpm_int = choose_pkpm_int_kern(b_type, cdim, poly_order);
  up->pkpm_io = choose_pkpm_io_kern(b_type, cdim, poly_order);
  // Fetch the kernels in each direction
  for (int d = 0; d < cdim; ++d) {
    up->pkpm_accel[d] = choose_pkpm_accel_kern(d, b_type, cdim, poly_order);
    up->pkpm_penalization[d] = choose_pkpm_penalization_kern(d, b_type, cdim, poly_order);
    up->pkpm_limiter[d] = choose_pkpm_limiter_kern(d, b_type, cdim, poly_order);
  }
}

gkyl_dg_calc_pkpm_vars *
gkyl_dg_calc_pkpm_vars_cu_dev_new(
  const struct gkyl_rect_grid *conf_grid, const struct gkyl_basis *cbasis,
  const struct gkyl_range *mem_range, const struct gkyl_wv_eqn *wv_eqn,
  const struct gkyl_wave_geom *wg, double limiter_fac
)
{
  struct gkyl_dg_calc_pkpm_vars *up =
    (struct gkyl_dg_calc_pkpm_vars *)gkyl_calloc(1, sizeof(gkyl_dg_calc_pkpm_vars));

  up->conf_grid = *conf_grid;
  int nc = cbasis->num_basis;
  int cdim = cbasis->ndim;
  int poly_order = cbasis->poly_order;
  enum gkyl_basis_type b_type = cbasis->b_type;
  up->cdim = cdim;
  up->poly_order = poly_order;
  up->Ncomp = 9;
  up->mem_range = *mem_range;

  // The direct-dispatch -rdc=false limiter specializes 1x p1/p2 and 2x/3x p1.
  // Tensor p1/p2 select the same generated limiter kernels in those bases.
  up->use_fast_limiter_cu =
    ((b_type == GKYL_BASIS_MODAL_SERENDIPITY || b_type == GKYL_BASIS_MODAL_TENSOR) &&
     ((cdim == 1 && (poly_order == 1 || poly_order == 2)) ||
      ((cdim == 2 || cdim == 3) && poly_order == 1)));
  up->b_type = b_type;
  up->use_fast_vars_cu =
    (b_type == GKYL_BASIS_MODAL_SERENDIPITY && poly_order == 1 && cdim >= 1 && cdim <= 3);

  // acquire pointer to wave equation object
  struct gkyl_wv_eqn *eqn = gkyl_wv_eqn_acquire(wv_eqn);
  up->wv_eqn = eqn->on_dev; // this is so the memcpy below has eqn on_dev

  // acquire pointer to wave equation object
  struct gkyl_wave_geom *geom = gkyl_wave_geom_acquire(wg);
  up->geom = geom->on_dev; // this is so the memcpy below has geom on_dev

  // Limiter factor for relationship between slopes and cell average differences
  // By default, this factor is 1/sqrt(3) because cell_avg(f) = f0/sqrt(2^cdim)
  // and a cell slope estimate from two adjacent cells is (for the x variation):
  // integral(psi_1 [cell_avg(f_{i+1}) - cell_avg(f_{i})]*x) = sqrt(2^cdim)/sqrt(3)*[cell_avg(f_{i+1}) - cell_avg(f_{i})]
  // where psi_1 is the x cell slope basis in our orthonormal expansion psi_1 = sqrt(3)/sqrt(2^cdim)*x
  // This factor can be made smaller (larger) to increase (decrease) the diffusion from the slope limiter
  if (limiter_fac == 0.0) {
    up->limiter_fac = 0.5773502691896258;
  } else {
    up->limiter_fac = limiter_fac;
  }

  // Tolerance in mass density and average normal velocity at the interface
  // for switching to Lax fluxes in computing penalization of the momentum solve
  up->tol = 1.0e-12;
  up->force_lax = false;

  // There are Ncomp*range->volume linear systems to be solved
  // 6 components: ux, uy, uz, div(p_par b)/rho, p_perp/rho, rho/p_perp
  up->As = gkyl_nmat_cu_dev_new(up->Ncomp * mem_range->volume, nc, nc);
  up->xs = gkyl_nmat_cu_dev_new(up->Ncomp * mem_range->volume, nc, 1);
  up->mem = gkyl_nmat_linsolve_lu_cu_dev_new(up->As->num, up->As->nr);

  // Linear system for just solving for ux, uy, uz
  up->As_u = gkyl_nmat_cu_dev_new(3 * mem_range->volume, nc, nc);
  up->xs_u = gkyl_nmat_cu_dev_new(3 * mem_range->volume, nc, 1);
  up->mem_u = gkyl_nmat_linsolve_lu_cu_dev_new(up->As_u->num, up->As_u->nr);

  up->flags = 0;
  GKYL_SET_CU_ALLOC(up->flags);

  struct gkyl_dg_calc_pkpm_vars *up_cu =
    (struct gkyl_dg_calc_pkpm_vars *)gkyl_cu_malloc(sizeof(gkyl_dg_calc_pkpm_vars));
  gkyl_cu_memcpy(up_cu, up, sizeof(gkyl_dg_calc_pkpm_vars), GKYL_CU_MEMCPY_H2D);

  dg_calc_pkpm_vars_set_cu_dev_ptrs<<<1, 1>>>(up_cu, b_type, cdim, poly_order);

  // set parent on_dev pointer
  up->on_dev = up_cu;

  up->wv_eqn = eqn; // updater should store host pointer
  up->geom = geom;

  return up;
}
