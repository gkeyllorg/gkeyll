/* -*- c++ -*- */

// Fused 1x2v p1 (serendipity conf, gkhybrid phase) electrostatic gyrokinetic collisionless
// RHS + CFL + on-the-fly boundary-flux GPU kernels (-rdc=false, STACK:0, LOCAL:0, zero flux_surf).

#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_gk_collisionless_fused_1x2v_priv.h>
}

#include <gkyl_gk_collisionless_1x2v_dev_priv.h>

namespace
{

static constexpr int GK_CLESS_1X2V_THREADS = 128;

struct gk_cless_fused_1x2v_args {
  gk_cless_1x2v_inl::gk_cless_1x2v_dev_args c;
  const double *fin;
  double *cflrate;
  double *rhs;
  int nvpar;
  int nmu;
  uint8_t overwrite_rhs;
  uint8_t overwrite_cflrate;
};

// minBlocksPerSM = 3 (<= 170 registers): at 4 (128 registers) ptxas spills 128 bytes.
__global__
__launch_bounds__(GK_CLESS_1X2V_THREADS, 3) static void gk_cless_fused_1x2v_ker(
  gk_cless_fused_1x2v_args A
)
{
  __shared__ gk_cless_1x2v_inl::gk_cless_1x2v_conf_cache sc;

  const int iz = A.c.lo[0] + (int)blockIdx.x;
  if (threadIdx.x == 0) {
    gk_cless_1x2v_inl::load_conf_cache(A.c, iz, sc);
  }
  __syncthreads();

  const int nvel = A.nvpar * A.nmu;
  const int iv = (int)blockIdx.y * GK_CLESS_1X2V_THREADS + (int)threadIdx.x;
  if (iv >= nvel) {
    return;
  }

  const int ivp_off = iv / A.nmu;
  const int imu_off = iv - ivp_off * A.nmu;
  const int ivp = A.c.lo[1] + ivp_off;
  const int imu = A.c.lo[2] + imu_off;

  const long pid_c = gk_cless_1x2v_inl::eval_ridx3(A.c.phase_r, iz, ivp, imu);
  const double cfl_init = A.overwrite_cflrate ? 0.0 : A.cflrate[pid_c];

  double out[12] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  double cfl = gk_cless_1x2v_inl::eval_cell(A.c, sc, A.fin, iz, ivp, imu, cfl_init, out);

  if (A.c.scale_fac != 1.0) {
#pragma unroll
    for (int k = 0; k < 12; ++k) {
      out[k] *= A.c.scale_fac;
    }
    if (A.overwrite_cflrate) {
      cfl *= A.c.scale_fac;
    } else {
      cfl = cfl_init + (cfl - cfl_init) * A.c.scale_fac;
    }
  }

  A.cflrate[pid_c] = cfl;

  double *rhs_c = A.rhs + pid_c * 12L;
  if (A.overwrite_rhs) {
#pragma unroll
    for (int k = 0; k < 12; ++k) {
      rhs_c[k] = out[k];
    }
  } else {
#pragma unroll
    for (int k = 0; k < 12; ++k) {
      rhs_c[k] += out[k];
    }
  }
}

struct gk_cless_fused_1x2v_bflux_args {
  const double *phi;
  const double *bmag;
  const struct gkyl_dg_surf_geom *dgs;
  const struct gkyl_gk_dg_surf_geom *gkdgs;
  int dgs_ncomp;
  int gkdgs_ncomp;

  const double *vmap;
  const double *vmap_sq;
  int vmap_ncomp;
  int vmap_sq_ncomp;

  const double *fin_skin;
  const double *fin_ghost;
  double *rhs_out;
  double *flux_copy_out;

  gk_cless_1x2v_inl::gk_ridx1_desc conf_r;
  gk_cless_1x2v_inl::gk_ridx1_desc dgg_r;
  gk_cless_1x2v_inl::gk_ridx1_desc gkdgg_r;
  gk_cless_1x2v_inl::gk_ridx2_desc vel_r;
  gk_cless_1x2v_inl::gk_ridx3_desc phase_ext_r;
  gk_cless_1x2v_inl::gk_ridx3_desc ghost_nosub_r;

  int iz_skin;
  int iz_ghost;
  int vp_lo;
  int mu_lo;
  int nvpar;
  int nmu;

  double dx[3];
  double q;
  double m;
  uint8_t upper_edge;
  uint8_t overwrite_rhs;
  uint8_t fin_ghost_uses_nosub;
};

__global__
__launch_bounds__(GK_CLESS_1X2V_THREADS, 4) static void gk_cless_fused_1x2v_bflux_ker(
  gk_cless_fused_1x2v_bflux_args B
)
{
  __shared__ double s_phi[2];
  __shared__ double s_bmag[2];
  __shared__ struct gkyl_dg_surf_geom s_dgs;
  __shared__ struct gkyl_gk_dg_surf_geom s_gkdgs;

  if (threadIdx.x == 0) {
    const long cid_s = gk_cless_1x2v_inl::eval_ridx1(B.conf_r, B.iz_skin);
    s_phi[0] = B.phi[cid_s * 2L + 0];
    s_phi[1] = B.phi[cid_s * 2L + 1];
    s_bmag[0] = B.bmag[cid_s * 2L + 0];
    s_bmag[1] = B.bmag[cid_s * 2L + 1];

    // Lower edge face belongs to skin cell; upper edge face belongs to ghost cell (skin + 1).
    const int iz_face = B.upper_edge ? B.iz_ghost : B.iz_skin;
    const long dgg_f = gk_cless_1x2v_inl::eval_ridx1(B.dgg_r, iz_face);
    const long gkdgg_f = gk_cless_1x2v_inl::eval_ridx1(B.gkdgg_r, iz_face);
    s_dgs = B.dgs[dgg_f * (long)B.dgs_ncomp];
    s_gkdgs = B.gkdgs[gkdgg_f * (long)B.gkdgs_ncomp];
  }
  __syncthreads();

  const int nvel = B.nvpar * B.nmu;
  const int iv = (int)blockIdx.x * GK_CLESS_1X2V_THREADS + (int)threadIdx.x;
  if (iv >= nvel) {
    return;
  }

  const int ivp_off = iv / B.nmu;
  const int imu_off = iv - ivp_off * B.nmu;
  const int ivp = B.vp_lo + ivp_off;
  const int imu = B.mu_lo + imu_off;

  const long loc_s = gk_cless_1x2v_inl::eval_ridx3(B.phase_ext_r, B.iz_skin, ivp, imu);
  const long loc_g = gk_cless_1x2v_inl::eval_ridx3(B.phase_ext_r, B.iz_ghost, ivp, imu);
  const long loc_ns = gk_cless_1x2v_inl::eval_ridx3(B.ghost_nosub_r, B.iz_ghost, ivp, imu);
  const long vid = gk_cless_1x2v_inl::eval_ridx2(B.vel_r, ivp, imu);

  // Load BOTH fin_skin and fin_ghost into registers BEFORE any write (100% alias-safe for fin==rhs).
  const double *fs_ptr = B.fin_skin + loc_s * 12L;
  const double *fg_ptr = B.fin_ghost + (B.fin_ghost_uses_nosub ? loc_ns : loc_g) * 12L;
  double f_skin[12];
  double f_ghost[12];
#pragma unroll
  for (int k = 0; k < 12; ++k) {
    f_skin[k] = fs_ptr[k];
    f_ghost[k] = fg_ptr[k];
  }

  const double *vm = B.vmap + vid * (long)B.vmap_ncomp;
  const double *vmsq = B.vmap_sq + vid * (long)B.vmap_sq_ncomp;

  double flux_nodal[10] = {0.0};
  double flux_zero[10] = {0.0};
  double out[12] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

  if (!B.upper_edge) {
    (void)gk_cless_1x2v_inl::gk_collisionless_flux_surfx_1x2v_ser_p1(
      nullptr, B.dx, vm, vmsq, B.q, B.m, &s_dgs, &s_gkdgs, s_bmag, nullptr, nullptr, s_phi, f_ghost,
      f_skin, flux_nodal
    );
    (void)gk_cless_1x2v_inl::ns_bsx::dg_gyrokinetic_boundary_surfx_1x2v_ser_p1(
      nullptr, B.dx, nullptr, nullptr, flux_nodal, flux_zero, -1, out
    );
  } else {
    (void)gk_cless_1x2v_inl::gk_collisionless_flux_edge_surfx_1x2v_ser_p1(
      nullptr, B.dx, vm, vmsq, B.q, B.m, &s_dgs, &s_gkdgs, s_bmag, nullptr, nullptr, s_phi, f_skin,
      f_ghost, flux_nodal
    );
    (void)gk_cless_1x2v_inl::ns_bsx::dg_gyrokinetic_boundary_surfx_1x2v_ser_p1(
      nullptr, B.dx, nullptr, nullptr, flux_zero, flux_nodal, 1, out
    );
  }

  double *rhs_g = B.rhs_out + loc_g * 12L;
  double *cpy_ns = B.flux_copy_out ? (B.flux_copy_out + loc_ns * 12L) : nullptr;
#pragma unroll
  for (int k = 0; k < 12; ++k) {
    double val = B.overwrite_rhs ? out[k] : (rhs_g[k] + out[k]);
    rhs_g[k] = val;
    if (cpy_ns != nullptr) {
      cpy_ns[k] = val;
    }
  }
}

} // namespace

extern "C" void
gkyl_gk_collisionless_fused_1x2v_advance_cu(
  const struct gkyl_gk_collisionless_fused_1x2v_inp *inp, const struct gkyl_array *phi,
  const struct gkyl_array *fin, struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
  if (inp->phase_range.volume <= 0) {
    return;
  }

  gk_cless_fused_1x2v_args A = {};
  A.c.phi = (const double *)phi->data;
  A.c.bmag = (const double *)inp->gk_geom->geo_corn.bmag->data;
  A.c.dcbB = (const double *)inp->gk_geom->geo_int.dualcurlbhatoverB->data;
  A.c.B3B = (const double *)inp->gk_geom->geo_int.B3overB->data;
  A.c.biJB = (const double *)inp->gk_geom->geo_int.bioverJB->data;
  A.c.dgs = (const struct gkyl_dg_surf_geom *)inp->dg_geom->surf_geom[0]->data;
  A.c.gkdgs = (const struct gkyl_gk_dg_surf_geom *)inp->gk_dg_geom->surf_geom[0]->data;
  A.c.dgv = (const struct gkyl_dg_vol_geom *)inp->dg_geom->vol_geom->data;
  A.c.gkdgv = (const struct gkyl_gk_dg_vol_geom *)inp->gk_dg_geom->vol_geom->data;
  A.c.dgs_ncomp = (int)(inp->dg_geom->surf_geom[0]->esznc / sizeof(struct gkyl_dg_surf_geom));
  A.c.gkdgs_ncomp =
    (int)(inp->gk_dg_geom->surf_geom[0]->esznc / sizeof(struct gkyl_gk_dg_surf_geom));
  A.c.dgv_ncomp = (int)(inp->dg_geom->vol_geom->esznc / sizeof(struct gkyl_dg_vol_geom));
  A.c.gkdgv_ncomp = (int)(inp->gk_dg_geom->vol_geom->esznc / sizeof(struct gkyl_gk_dg_vol_geom));

  A.c.vmap = (const double *)inp->vel_map->vmap->data;
  A.c.vmap_sq = (const double *)inp->vel_map->vmap_sq->data;
  A.c.vmap_prime = (const double *)inp->vel_map->vmap_prime->data;
  A.c.vmap_ncomp = (int)inp->vel_map->vmap->ncomp;
  A.c.vmap_sq_ncomp = (int)inp->vel_map->vmap_sq->ncomp;
  A.c.vmap_prime_ncomp = (int)inp->vel_map->vmap_prime->ncomp;

  A.c.conf_r = gk_cless_1x2v_inl::pack_ridx1(inp->conf_range);
  A.c.dgg_r = gk_cless_1x2v_inl::pack_ridx1(inp->dg_geom->range);
  A.c.gkdgg_r = gk_cless_1x2v_inl::pack_ridx1(inp->gk_dg_geom->range);
  A.c.vel_r = gk_cless_1x2v_inl::pack_ridx2(inp->vel_map->local_vel);
  A.c.phase_r = gk_cless_1x2v_inl::pack_ridx3(inp->phase_range);

  for (int d = 0; d < 3; ++d) {
    A.c.lo[d] = inp->phase_range.lower[d];
    A.c.up[d] = inp->phase_range.upper[d];
    A.c.dx[d] = inp->phase_grid.dx[d];
  }
  A.c.q = inp->charge;
  A.c.m = inp->mass;
  A.c.scale_fac = inp->scale_fac;
  A.c.zero_flux_lo = inp->zero_flux_lo ? 1u : 0u;
  A.c.zero_flux_up = inp->zero_flux_up ? 1u : 0u;
  A.c.phys_upper_z = (inp->phase_range.upper[0] == inp->phase_grid.cells[0]) ? 1u : 0u;

  A.fin = (const double *)fin->data;
  A.cflrate = (double *)cflrate->data;
  A.rhs = (double *)rhs->data;
  A.nvpar = A.c.up[1] - A.c.lo[1] + 1;
  A.nmu = A.c.up[2] - A.c.lo[2] + 1;
  A.overwrite_rhs = inp->overwrite_rhs ? 1u : 0u;
  A.overwrite_cflrate = inp->overwrite_cflrate ? 1u : 0u;

  const int nz = A.c.up[0] - A.c.lo[0] + 1;
  const int nvel = A.nvpar * A.nmu;
  const int nvel_tiles = (nvel + GK_CLESS_1X2V_THREADS - 1) / GK_CLESS_1X2V_THREADS;

  dim3 grid((unsigned int)nz, (unsigned int)nvel_tiles);
  dim3 block(GK_CLESS_1X2V_THREADS);
  gk_cless_fused_1x2v_ker<<<grid, block, 0, gkyl_cu_active_stream()>>>(A);
}

extern "C" void
gkyl_gk_collisionless_fused_1x2v_bflux_cu(
  const struct gkyl_gk_collisionless_fused_1x2v_bflux_inp *inp, const struct gkyl_array *phi,
  const struct gkyl_array *fin_skin, const struct gkyl_array *fin_ghost, struct gkyl_array *rhs_out,
  struct gkyl_array *flux_copy_out
)
{
  if (inp->ghost_r.volume <= 0 || inp->skin_r.volume <= 0) {
    return;
  }
  assert(inp->dir == 0);

  gk_cless_fused_1x2v_bflux_args B = {};
  B.phi = (const double *)phi->data;
  B.bmag = (const double *)inp->gk_geom->geo_corn.bmag->data;
  B.dgs = (const struct gkyl_dg_surf_geom *)inp->dg_geom->surf_geom[0]->data;
  B.gkdgs = (const struct gkyl_gk_dg_surf_geom *)inp->gk_dg_geom->surf_geom[0]->data;
  B.dgs_ncomp = (int)(inp->dg_geom->surf_geom[0]->esznc / sizeof(struct gkyl_dg_surf_geom));
  B.gkdgs_ncomp = (int)(inp->gk_dg_geom->surf_geom[0]->esznc / sizeof(struct gkyl_gk_dg_surf_geom));

  B.vmap = (const double *)inp->vel_map->vmap->data;
  B.vmap_sq = (const double *)inp->vel_map->vmap_sq->data;
  B.vmap_ncomp = (int)inp->vel_map->vmap->ncomp;
  B.vmap_sq_ncomp = (int)inp->vel_map->vmap_sq->ncomp;

  B.fin_skin = (const double *)fin_skin->data;
  B.fin_ghost = (const double *)fin_ghost->data;
  B.rhs_out = (double *)rhs_out->data;
  B.flux_copy_out = flux_copy_out ? (double *)flux_copy_out->data : nullptr;

  B.conf_r = gk_cless_1x2v_inl::pack_ridx1(inp->conf_range);
  B.dgg_r = gk_cless_1x2v_inl::pack_ridx1(inp->dg_geom->range);
  B.gkdgg_r = gk_cless_1x2v_inl::pack_ridx1(inp->gk_dg_geom->range);
  B.vel_r = gk_cless_1x2v_inl::pack_ridx2(inp->vel_map->local_vel);
  B.phase_ext_r = gk_cless_1x2v_inl::pack_ridx3(inp->phase_ext_range);
  B.ghost_nosub_r = gk_cless_1x2v_inl::pack_ridx3(inp->ghost_nosub_r);

  B.iz_skin = inp->skin_r.lower[0];
  B.iz_ghost = inp->ghost_r.lower[0];
  B.vp_lo = inp->skin_r.lower[1];
  B.mu_lo = inp->skin_r.lower[2];
  B.nvpar = inp->skin_r.upper[1] - inp->skin_r.lower[1] + 1;
  B.nmu = inp->skin_r.upper[2] - inp->skin_r.lower[2] + 1;

  for (int d = 0; d < 3; ++d) {
    B.dx[d] = inp->phase_grid.dx[d];
  }
  B.q = inp->charge;
  B.m = inp->mass;
  B.upper_edge = (inp->edge == GKYL_UPPER_EDGE) ? 1u : 0u;
  B.overwrite_rhs = inp->overwrite_rhs ? 1u : 0u;
  B.fin_ghost_uses_nosub = inp->fin_ghost_uses_nosub ? 1u : 0u;

  const int nvel = B.nvpar * B.nmu;
  const int nblocks = (nvel + GK_CLESS_1X2V_THREADS - 1) / GK_CLESS_1X2V_THREADS;
  gk_cless_fused_1x2v_bflux_ker<<<
    (unsigned int)nblocks, GK_CLESS_1X2V_THREADS, 0, gkyl_cu_active_stream()>>>(B);
}
