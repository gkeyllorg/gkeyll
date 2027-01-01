/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_wv_maxwell.h>
#include <gkyl_wv_maxwell_priv.h>
}

#include <cassert>

#include <gkyl_wave_prop_cu_priv.h>

// Functions of the equations for the device sweep of gkyl_wave_prop (see
// gkyl_wave_prop_cu_priv.h).
struct wv_maxwell_sweep_funcs {
  static constexpr int num_equations = 8, num_waves = 6;
  static constexpr wv_fuse_waves_qfluct_t waves_qfluct = fused_rotate_waves_qfluct;
  static constexpr wv_check_inv check_inv = ::check_inv;
  static constexpr wv_rotate_to_local rotate_to_local = rot_to_local;
  static constexpr wv_rotate_to_global rotate_to_global = rot_to_global;
  static constexpr wv_flux_t flux = maxwell_local_flux;
  static constexpr wv_char_parts_t char_parts = maxwell_char_parts;
};

// CUDA kernel to set device pointers to maxwell kernel functions
// Doing function pointer stuff in here avoids troublesome cudaMemcpyFromSymbol
__global__ static void
wv_maxwell_set_cu_dev_ptrs(struct wv_maxwell *maxwell)
{
  maxwell->eqn.waves_func = wave;
  maxwell->eqn.qfluct_func = qfluct;
  maxwell->eqn.fuse_waves_qfluct_func = fused_rotate_waves_qfluct;

  maxwell->eqn.flux_jump = flux_jump;
  maxwell->eqn.check_inv_func = check_inv;
  maxwell->eqn.fuse_check_inv_func = fuse_check_inv;
  maxwell->eqn.max_speed_func = max_speed;
  maxwell->eqn.rotate_to_local_func = rot_to_local;
  maxwell->eqn.rotate_to_global_func = rot_to_global;

  maxwell->eqn.cons_to_riem = cons_to_riem;
  maxwell->eqn.riem_to_cons = riem_to_cons;

  maxwell->eqn.wall_bc_func = maxwell_wall;
  maxwell->eqn.no_slip_bc_func = maxwell_no_slip;

  maxwell->eqn.cons_to_diag = maxwell_cons_to_diag;

  maxwell->eqn.flux_func = maxwell_local_flux;
  maxwell->eqn.char_parts_func = maxwell_char_parts;
}

struct gkyl_wv_eqn *
gkyl_wv_maxwell_cu_dev_inew(const struct gkyl_wv_maxwell_inp *inp)
{
  assert(inp->rp_type == WV_MAXWELL_RP_ROE);
  assert(inp->embed_geo == 0);

  // Zero the object, so that the members not set below are NULL on the host.
  struct wv_maxwell *maxwell = (struct wv_maxwell *)gkyl_calloc(1, sizeof(struct wv_maxwell));

  maxwell->eqn.type = GKYL_EQN_MAXWELL;
  maxwell->eqn.num_equations = 8;
  maxwell->eqn.num_waves = 6;
  maxwell->eqn.num_diag = 6; // Ex^2, Ey^2, Ez^2, Bx^2, By^2, Bz^2

  maxwell->c = inp->c;
  maxwell->e_fact = inp->e_fact;
  maxwell->b_fact = inp->b_fact;

  // The host reads the resistive layer to compute its conductivity profile.
  maxwell->eqn.resistive_layer = inp->resistive_layer;

  // Set the host copies of the pointers, which the host reads to check for the device functions.
  maxwell->eqn.flux_func = maxwell_local_flux;
  maxwell->eqn.char_parts_func = maxwell_char_parts;
  // device sweep of gkyl_wave_prop for these equations
  maxwell->eqn.wave_prop_sweep_cu_func = gkyl_wave_prop_sweep_cu<wv_maxwell_sweep_funcs>;

  maxwell->eqn.flags = 0;
  GKYL_SET_CU_ALLOC(maxwell->eqn.flags);
  maxwell->eqn.ref_count = gkyl_ref_count_init(gkyl_wv_maxwell_free);

  // copy the host struct to device struct
  struct wv_maxwell *maxwell_cu = (struct wv_maxwell *)gkyl_cu_malloc(sizeof(struct wv_maxwell));
  gkyl_cu_memcpy(maxwell_cu, maxwell, sizeof(struct wv_maxwell), GKYL_CU_MEMCPY_H2D);

  wv_maxwell_set_cu_dev_ptrs<<<1, 1>>>(maxwell_cu);

  maxwell->eqn.on_dev = &maxwell_cu->eqn; // CPU eqn obj points to itself
  return &maxwell->eqn;
}

struct gkyl_wv_eqn *
gkyl_wv_maxwell_cu_dev_new(double c, double e_fact, double b_fact)
{
  struct gkyl_wv_maxwell_inp inp = {
    .c = c,
    .e_fact = e_fact,
    .b_fact = b_fact,
    .rp_type = WV_MAXWELL_RP_ROE,
    .use_gpu = true,
  };
  return gkyl_wv_maxwell_cu_dev_inew(&inp);
}
