/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_wv_sr_ultra_rel_euler.h>
#include <gkyl_wv_sr_ultra_rel_euler_priv.h>
}

#include <cassert>

// CUDA kernel to set device pointers to the ultra-relativistic SR Euler functions.
// Doing function pointer stuff in here avoids troublesome cudaMemcpyFromSymbol
__global__ static void
wv_sr_ultra_rel_euler_set_cu_dev_ptrs(
  enum gkyl_wv_sr_ultra_rel_euler_rp rp_type, struct wv_sr_ultra_rel_euler *sr_ultra_rel_euler
)
{
  switch (rp_type) {
    case WV_SR_ULTRA_REL_EULER_RP_HLLC:
      sr_ultra_rel_euler->eqn.num_waves = 3;
      sr_ultra_rel_euler->eqn.waves_func = sr_ultra_rel_euler_wave_hllc_l;
      sr_ultra_rel_euler->eqn.qfluct_func = sr_ultra_rel_euler_qfluct_hllc_l;
      break;

    case WV_SR_ULTRA_REL_EULER_RP_ROE:
      sr_ultra_rel_euler->eqn.num_waves = 3;
      sr_ultra_rel_euler->eqn.waves_func = sr_ultra_rel_euler_wave_roe_l;
      sr_ultra_rel_euler->eqn.qfluct_func = sr_ultra_rel_euler_qfluct_roe_l;
      break;

    case WV_SR_ULTRA_REL_EULER_RP_HLL:
      sr_ultra_rel_euler->eqn.num_waves = 2;
      sr_ultra_rel_euler->eqn.waves_func = sr_ultra_rel_euler_wave_hll_l;
      sr_ultra_rel_euler->eqn.qfluct_func = sr_ultra_rel_euler_qfluct_hll_l;
      break;

    case WV_SR_ULTRA_REL_EULER_RP_LAX:
      sr_ultra_rel_euler->eqn.num_waves = 2;
      sr_ultra_rel_euler->eqn.waves_func = sr_ultra_rel_euler_wave_lax_l;
      sr_ultra_rel_euler->eqn.qfluct_func = sr_ultra_rel_euler_qfluct_lax_l;
      break;
  }
  sr_ultra_rel_euler->eqn.ffluct_func = 0;

  sr_ultra_rel_euler->eqn.flux_jump = sr_ultra_rel_euler_flux_jump;
  sr_ultra_rel_euler->eqn.check_inv_func = sr_ultra_rel_euler_check_inv;
  sr_ultra_rel_euler->eqn.max_speed_func = sr_ultra_rel_euler_max_speed;
  sr_ultra_rel_euler->eqn.rotate_to_local_func = sr_ultra_rel_euler_rot_to_local;
  sr_ultra_rel_euler->eqn.rotate_to_global_func = sr_ultra_rel_euler_rot_to_global;

  sr_ultra_rel_euler->eqn.wall_bc_func = sr_ultra_rel_euler_wall;
  sr_ultra_rel_euler->eqn.no_slip_bc_func = sr_ultra_rel_euler_no_slip;

  sr_ultra_rel_euler->eqn.cons_to_riem = sr_ultra_rel_euler_cons_to_riem;
  sr_ultra_rel_euler->eqn.riem_to_cons = sr_ultra_rel_euler_riem_to_cons;

  sr_ultra_rel_euler->eqn.cons_to_diag = gkyl_default_cons_to_diag;
  sr_ultra_rel_euler->eqn.source_func = gkyl_default_source_func;
  sr_ultra_rel_euler->eqn.source_step_func = 0;
}

struct gkyl_wv_eqn *
gkyl_wv_sr_ultra_rel_euler_cu_dev_inew(const struct gkyl_wv_sr_ultra_rel_euler_inp *inp)
{
  struct wv_sr_ultra_rel_euler *sr_ultra_rel_euler =
    (struct wv_sr_ultra_rel_euler *)gkyl_malloc(sizeof(struct wv_sr_ultra_rel_euler));

  sr_ultra_rel_euler->eqn.type = GKYL_EQN_SR_ULTRA_REL_EULER;
  sr_ultra_rel_euler->eqn.num_equations = 4;
  sr_ultra_rel_euler->eqn.num_diag = 4;
  // HLLC and Roe have a middle (shear) wave.
  bool has_shear_wave = inp->rp_type == WV_SR_ULTRA_REL_EULER_RP_HLLC ||
                        inp->rp_type == WV_SR_ULTRA_REL_EULER_RP_ROE;
  sr_ultra_rel_euler->eqn.num_waves = has_shear_wave ? 3 : 2;
  sr_ultra_rel_euler->eqn.embed_geo = 0;

  sr_ultra_rel_euler->gas_gamma = inp->gas_gamma;
  sr_ultra_rel_euler->rp_type = inp->rp_type;

  sr_ultra_rel_euler->eqn.flags = 0;
  GKYL_SET_CU_ALLOC(sr_ultra_rel_euler->eqn.flags);
  sr_ultra_rel_euler->eqn.set_face_geom_func = 0;
  sr_ultra_rel_euler->eqn.flux_func = 0;
  sr_ultra_rel_euler->eqn.lax_limiter_func = 0;
  sr_ultra_rel_euler->eqn.limiter_weights_func = 0;
  sr_ultra_rel_euler->eqn.ref_count = gkyl_ref_count_init(gkyl_wv_sr_ultra_rel_euler_free);

  // copy the host struct to the device struct
  struct wv_sr_ultra_rel_euler *sr_ultra_rel_euler_cu =
    (struct wv_sr_ultra_rel_euler *)gkyl_cu_malloc(sizeof(struct wv_sr_ultra_rel_euler));
  gkyl_cu_memcpy(
    sr_ultra_rel_euler_cu, sr_ultra_rel_euler, sizeof(struct wv_sr_ultra_rel_euler),
    GKYL_CU_MEMCPY_H2D
  );

  wv_sr_ultra_rel_euler_set_cu_dev_ptrs<<<1, 1>>>(inp->rp_type, sr_ultra_rel_euler_cu);

  sr_ultra_rel_euler->eqn.on_dev = &sr_ultra_rel_euler_cu->eqn;
  return &sr_ultra_rel_euler->eqn;
}
