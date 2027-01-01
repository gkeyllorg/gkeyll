/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_wv_euler.h>
#include <gkyl_wv_euler_priv.h>
}

#include <cassert>

#include <gkyl_wave_prop_cu_priv.h>

/**
 * Functions of the Euler equations for the device sweep of gkyl_wave_prop (see
 * gkyl_wave_prop_cu_priv.h).
 *
 * @tparam WAVES_QFLUCT Fused wave and fluctuation function of the Riemann solver.
 * @tparam NUM_WAVES Number of waves of the Riemann solver.
 */
template <wv_fuse_waves_qfluct_t WAVES_QFLUCT, int NUM_WAVES> struct wv_euler_sweep_funcs {
  static constexpr int num_equations = 5, num_waves = NUM_WAVES;
  static constexpr wv_fuse_waves_qfluct_t waves_qfluct = WAVES_QFLUCT;
  static constexpr wv_check_inv check_inv = ::check_inv;
  static constexpr wv_rotate_to_local rotate_to_local = rot_to_local;
  static constexpr wv_rotate_to_global rotate_to_global = rot_to_global;
  static constexpr wv_flux_t flux = euler_local_flux;
  static constexpr wv_char_parts_t char_parts = euler_char_parts;
};

// CUDA kernel to set device pointers to euler kernel functions
// Doing function pointer stuff in here avoids troublesome cudaMemcpyFromSymbol
__global__ static void
wv_euler_set_cu_dev_ptrs(enum gkyl_wv_euler_rp rp_type, struct wv_euler *euler)
{
  switch (rp_type) {
    case WV_EULER_RP_ROE:
      euler->eqn.waves_func = wave_roe_l;
      euler->eqn.qfluct_func = qfluct_roe_l;
      euler->eqn.fuse_waves_qfluct_func = fused_rotate_waves_qfluct_roe_l;
      break;

    case WV_EULER_RP_HLLC:
      euler->eqn.waves_func = wave_hllc_l;
      euler->eqn.qfluct_func = qfluct_hllc_l;
      euler->eqn.fuse_waves_qfluct_func = fused_rotate_waves_qfluct_hllc_l;
      break;

    case WV_EULER_RP_LAX:
      euler->eqn.waves_func = wave_lax_l;
      euler->eqn.qfluct_func = qfluct_lax_l;
      euler->eqn.fuse_waves_qfluct_func = fused_rotate_waves_qfluct_lax_l;
      break;

    case WV_EULER_RP_HLL:
      euler->eqn.waves_func = wave_hll_l;
      euler->eqn.qfluct_func = qfluct_hll_l;
      euler->eqn.fuse_waves_qfluct_func = fused_rotate_waves_qfluct_hll_l;
      break;
  }

  euler->eqn.flux_jump = flux_jump;
  euler->eqn.check_inv_func = check_inv;
  euler->eqn.fuse_check_inv_func = fuse_check_inv;
  euler->eqn.max_speed_func = max_speed;
  euler->eqn.rotate_to_local_func = rot_to_local;
  euler->eqn.rotate_to_global_func = rot_to_global;

  euler->eqn.wall_bc_func = euler_wall;
  euler->eqn.no_slip_bc_func = euler_no_slip;

  euler->eqn.cons_to_riem = cons_to_riem;
  euler->eqn.riem_to_cons = riem_to_cons;

  euler->eqn.cons_to_diag = euler_cons_to_diag;

  euler->eqn.source_func = euler_source;

  euler->eqn.flux_func = euler_local_flux;
  euler->eqn.char_parts_func = euler_char_parts;
}

struct gkyl_wv_eqn *
gkyl_wv_euler_cu_dev_inew(const struct gkyl_wv_euler_inp *inp)
{
  // Embedded geometry is not available on the device.
  assert(inp->embed_geo == 0);

  // Zero the object, so that the members not set below (the embedded geometry and the unused
  // function pointers) are NULL on the host.
  struct wv_euler *euler = (struct wv_euler *)gkyl_calloc(1, sizeof(struct wv_euler));

  euler->eqn.type = GKYL_EQN_EULER;
  euler->eqn.num_equations = 5;
  euler->eqn.num_diag = 6; // KE and PE stored separate

  euler->gas_gamma = inp->gas_gamma;

  // Set the number of waves and the device sweep of the Riemann solver on the host.
  switch (inp->rp_type) {
    case WV_EULER_RP_ROE:
      euler->eqn.num_waves = 3;
      euler->eqn.wave_prop_sweep_cu_func =
        gkyl_wave_prop_sweep_cu<wv_euler_sweep_funcs<fused_rotate_waves_qfluct_roe_l, 3>>;
      break;

    case WV_EULER_RP_HLLC:
      euler->eqn.num_waves = 3;
      euler->eqn.wave_prop_sweep_cu_func =
        gkyl_wave_prop_sweep_cu<wv_euler_sweep_funcs<fused_rotate_waves_qfluct_hllc_l, 3>>;
      break;

    case WV_EULER_RP_LAX:
      euler->eqn.num_waves = 2;
      euler->eqn.wave_prop_sweep_cu_func =
        gkyl_wave_prop_sweep_cu<wv_euler_sweep_funcs<fused_rotate_waves_qfluct_lax_l, 2>>;
      break;

    case WV_EULER_RP_HLL:
      euler->eqn.num_waves = 2;
      euler->eqn.wave_prop_sweep_cu_func =
        gkyl_wave_prop_sweep_cu<wv_euler_sweep_funcs<fused_rotate_waves_qfluct_hll_l, 2>>;
      break;
  }

  // Set the host copies of the pointers, which the host reads to check for the device functions.
  euler->eqn.flux_func = euler_local_flux;
  euler->eqn.char_parts_func = euler_char_parts;

  euler->eqn.flags = 0;
  GKYL_SET_CU_ALLOC(euler->eqn.flags);
  euler->eqn.ref_count = gkyl_ref_count_init(gkyl_euler_free);

  // copy the host struct to device struct
  struct wv_euler *euler_cu = (struct wv_euler *)gkyl_cu_malloc(sizeof(struct wv_euler));
  gkyl_cu_memcpy(euler_cu, euler, sizeof(struct wv_euler), GKYL_CU_MEMCPY_H2D);

  wv_euler_set_cu_dev_ptrs<<<1, 1>>>(inp->rp_type, euler_cu);

  euler->eqn.on_dev = &euler_cu->eqn; // CPU eqn obj points to itself
  return &euler->eqn;
}
