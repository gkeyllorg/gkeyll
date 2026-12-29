/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_wv_sr_euler.h>
#include <gkyl_wv_sr_euler_priv.h>
}

#include <cassert>

// CUDA kernel to set device pointers to the SR Euler functions.
// Doing function pointer stuff in here avoids troublesome cudaMemcpyFromSymbol
__global__ static void
wv_sr_euler_set_cu_dev_ptrs(enum gkyl_wv_sr_euler_rp rp_type, struct wv_sr_euler *sr_euler)
{
  switch (rp_type) {
    case WV_SR_EULER_RP_HLLC:
      sr_euler->eqn.num_waves = 3;
      sr_euler->eqn.waves_func = sr_euler_wave_hllc_l;
      sr_euler->eqn.qfluct_func = sr_euler_qfluct_hllc_l;
      break;

    case WV_SR_EULER_RP_HLL:
      sr_euler->eqn.num_waves = 2;
      sr_euler->eqn.waves_func = sr_euler_wave_hll_l;
      sr_euler->eqn.qfluct_func = sr_euler_qfluct_hll_l;
      break;

    case WV_SR_EULER_RP_LAX:
      sr_euler->eqn.num_waves = 2;
      sr_euler->eqn.waves_func = sr_euler_wave_lax_l;
      sr_euler->eqn.qfluct_func = sr_euler_qfluct_lax_l;
      break;
  }
  sr_euler->eqn.ffluct_func = 0;

  sr_euler->eqn.flux_jump = sr_euler_flux_jump;
  sr_euler->eqn.check_inv_func = sr_euler_check_inv;
  sr_euler->eqn.max_speed_func = sr_euler_max_speed;
  sr_euler->eqn.rotate_to_local_func = sr_euler_rot_to_local;
  sr_euler->eqn.rotate_to_global_func = sr_euler_rot_to_global;

  sr_euler->eqn.wall_bc_func = sr_euler_wall;
  sr_euler->eqn.no_slip_bc_func = sr_euler_no_slip;

  sr_euler->eqn.cons_to_riem = sr_euler_cons_to_riem;
  sr_euler->eqn.riem_to_cons = sr_euler_riem_to_cons;

  sr_euler->eqn.cons_to_diag = gkyl_default_cons_to_diag;
  sr_euler->eqn.source_func = gkyl_default_source_func;
  sr_euler->eqn.source_step_func = 0;
}

double *
gkyl_wv_sr_euler_eos_dev_new(const struct sr_euler_eos *eos, struct sr_euler_eos *eos_dev)
{
  // alpha and beta, then the four tables of the velocity dimension.
  *eos_dev = *eos;
  if (!eos->synge_g) {
    return 0;
  }
  size_t sz_piece = sizeof(double[SR_EULER_SYNGE_NPIECE]);
  size_t sz_coeff = sizeof(double[SR_EULER_SYNGE_NPIECE][SR_EULER_SYNGE_NCOEFF]);
  size_t sz_inv = sizeof(double[SR_EULER_SYNGE_NPIECE][SR_EULER_SYNGE_INV_NCOEFF]);
  double *tables = (double *)gkyl_cu_malloc(2 * sz_piece + 3 * sz_coeff + sz_inv);
  double *alpha = tables, *beta = alpha + SR_EULER_SYNGE_NPIECE;
  double *g = beta + SR_EULER_SYNGE_NPIECE;
  double *dh = g + SR_EULER_SYNGE_NPIECE * SR_EULER_SYNGE_NCOEFF;
  double *phi = dh + SR_EULER_SYNGE_NPIECE * SR_EULER_SYNGE_NCOEFF;
  double *inv = phi + SR_EULER_SYNGE_NPIECE * SR_EULER_SYNGE_NCOEFF;
  gkyl_cu_memcpy(alpha, eos->synge_alpha, sz_piece, GKYL_CU_MEMCPY_H2D);
  gkyl_cu_memcpy(beta, eos->synge_beta, sz_piece, GKYL_CU_MEMCPY_H2D);
  gkyl_cu_memcpy(g, eos->synge_g, sz_coeff, GKYL_CU_MEMCPY_H2D);
  gkyl_cu_memcpy(dh, eos->synge_dh, sz_coeff, GKYL_CU_MEMCPY_H2D);
  gkyl_cu_memcpy(phi, eos->synge_phi, sz_coeff, GKYL_CU_MEMCPY_H2D);
  gkyl_cu_memcpy(inv, eos->synge_inv, sz_inv, GKYL_CU_MEMCPY_H2D);
  eos_dev->synge_alpha = alpha;
  eos_dev->synge_beta = beta;
  eos_dev->synge_g = (const double(*)[SR_EULER_SYNGE_NCOEFF])g;
  eos_dev->synge_dh = (const double(*)[SR_EULER_SYNGE_NCOEFF])dh;
  eos_dev->synge_phi = (const double(*)[SR_EULER_SYNGE_NCOEFF])phi;
  eos_dev->synge_inv = (const double(*)[SR_EULER_SYNGE_INV_NCOEFF])inv;
  return tables;
}

struct gkyl_wv_eqn *
gkyl_wv_sr_euler_cu_dev_inew(const struct gkyl_wv_sr_euler_inp *inp)
{
  struct wv_sr_euler *sr_euler = (struct wv_sr_euler *)gkyl_malloc(sizeof(struct wv_sr_euler));

  sr_euler->eqn.type = GKYL_EQN_SR_EULER;
  sr_euler->eqn.num_equations = 5;
  sr_euler->eqn.num_diag = 5;
  sr_euler->eqn.num_waves = inp->rp_type == WV_SR_EULER_RP_HLLC ? 3 : 2;
  sr_euler->eqn.embed_geo = 0;

  // The host object keeps the equation of state with the tables of the host; the device copy and
  // eos_dev, for other device objects, point to copies of the tables in device memory.
  sr_euler->eos = sr_euler_eos_init(inp->eos, inp->gas_gamma, inp->vdim);
  sr_euler->synge_tables_dev = gkyl_wv_sr_euler_eos_dev_new(&sr_euler->eos, &sr_euler->eos_dev);
  sr_euler->rp_type = inp->rp_type;

  sr_euler->eqn.flags = 0;
  GKYL_SET_CU_ALLOC(sr_euler->eqn.flags);
  sr_euler->eqn.set_face_geom_func = 0;
  sr_euler->eqn.flux_func = 0;
  sr_euler->eqn.joint_limiter_func = 0;
  sr_euler->eqn.limiter_weights_func = 0;
  sr_euler->eqn.char_speeds_func = sr_euler_riem_speeds;
  sr_euler->eqn.flux_jac_vec_func = 0;
  sr_euler->eqn.has_char_waves = inp->rp_type == WV_SR_EULER_RP_HLLC;
  sr_euler->eqn.ref_count = gkyl_ref_count_init(gkyl_wv_sr_euler_free);

  // copy the host struct to the device struct, with the equation of state of the device
  struct wv_sr_euler sr_euler_dev = *sr_euler;
  sr_euler_dev.eos = sr_euler->eos_dev;
  struct wv_sr_euler *sr_euler_cu =
    (struct wv_sr_euler *)gkyl_cu_malloc(sizeof(struct wv_sr_euler));
  gkyl_cu_memcpy(sr_euler_cu, &sr_euler_dev, sizeof(struct wv_sr_euler), GKYL_CU_MEMCPY_H2D);

  wv_sr_euler_set_cu_dev_ptrs<<<1, 1>>>(inp->rp_type, sr_euler_cu);

  sr_euler->eqn.on_dev = &sr_euler_cu->eqn;
  return &sr_euler->eqn;
}
