/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_wv_ten_moment.h>
#include <gkyl_wv_ten_moment_priv.h>
}

#include <cassert>

#include <gkyl_wave_prop_cu_priv.h>

// Functions of the equations for the device sweep of gkyl_wave_prop (see
// gkyl_wave_prop_cu_priv.h).
struct wv_ten_moment_sweep_funcs {
  static constexpr int num_equations = 10, num_waves = 5;
  static constexpr wv_fuse_waves_qfluct_t waves_qfluct = fused_rotate_waves_qfluct;
  static constexpr wv_check_inv check_inv = ::check_inv;
  static constexpr wv_rotate_to_local rotate_to_local = rot_to_local;
  static constexpr wv_rotate_to_global rotate_to_global = rot_to_global;
  static constexpr wv_flux_t flux = ten_moment_local_flux;
  static constexpr wv_char_parts_t char_parts = ten_moment_char_parts;
};

// CUDA kernel to set device pointers to ten moment kernel functions
// Doing function pointer stuff in here avoids troublesome cudaMemcpyFromSymbol
__global__ static void
wv_ten_moment_set_cu_dev_ptrs(struct wv_ten_moment *ten_moment)
{
  ten_moment->eqn.waves_func = wave;
  ten_moment->eqn.qfluct_func = qfluct;
  ten_moment->eqn.fuse_waves_qfluct_func = fused_rotate_waves_qfluct;

  ten_moment->eqn.check_inv_func = check_inv;
  ten_moment->eqn.fuse_check_inv_func = fuse_check_inv;
  ten_moment->eqn.max_speed_func = max_speed;
  ten_moment->eqn.rotate_to_local_func = rot_to_local;
  ten_moment->eqn.rotate_to_global_func = rot_to_global;

  ten_moment->eqn.cons_to_riem = cons_to_riem;
  ten_moment->eqn.riem_to_cons = riem_to_cons;

  ten_moment->eqn.wall_bc_func = ten_moment_wall;

  ten_moment->eqn.cons_to_diag = gkyl_default_cons_to_diag;

  ten_moment->eqn.flux_func = ten_moment_local_flux;
  ten_moment->eqn.char_parts_func = ten_moment_char_parts;
}

struct gkyl_wv_eqn *
gkyl_wv_ten_moment_cu_dev_inew(const struct gkyl_wv_ten_moment_inp *inp)
{
  bool use_grad_closure = inp->use_grad_closure;
  bool use_nn_closure = inp->use_nn_closure;
  // The closure parameter is kept as given. The relaxation rate of the local closure in the source
  // solve is k0, unless the gradient-based closure is in use: that one defines its heat flux
  // through k0, and the relaxation then takes its own parameter (nu0, zero by default).
  double k0 = inp->k0;
  double nu0 = (use_grad_closure) ? inp->nu0 : inp->k0;
  int poly_order = inp->poly_order;
  struct gkyl_kann_net *ann = inp->ann;

  struct wv_ten_moment *ten_moment =
    (struct wv_ten_moment *)gkyl_calloc(1, sizeof(struct wv_ten_moment));

  ten_moment->k0 = k0;
  ten_moment->nu0 = nu0;
  ten_moment->use_grad_closure = use_grad_closure;
  ten_moment->use_nn_closure = use_nn_closure;
  ten_moment->poly_order = poly_order;
  ten_moment->ann = ann;

  ten_moment->eqn.type = GKYL_EQN_TEN_MOMENT;
  ten_moment->eqn.num_equations = 10;
  ten_moment->eqn.num_waves = 5;
  ten_moment->eqn.num_diag = 10;

  // Set the host copies of the pointers, which the host reads to check for the device functions.
  ten_moment->eqn.flux_func = ten_moment_local_flux;
  ten_moment->eqn.char_parts_func = ten_moment_char_parts;
  // device sweep of gkyl_wave_prop for these equations
  ten_moment->eqn.wave_prop_sweep_cu_func = gkyl_wave_prop_sweep_cu<wv_ten_moment_sweep_funcs>;

  ten_moment->eqn.flags = 0;
  GKYL_SET_CU_ALLOC(ten_moment->eqn.flags);
  ten_moment->eqn.ref_count = gkyl_ref_count_init(gkyl_ten_moment_free);

  // copy the host struct to device struct
  struct wv_ten_moment *ten_moment_cu =
    (struct wv_ten_moment *)gkyl_cu_malloc(sizeof(struct wv_ten_moment));
  gkyl_cu_memcpy(ten_moment_cu, ten_moment, sizeof(struct wv_ten_moment), GKYL_CU_MEMCPY_H2D);

  wv_ten_moment_set_cu_dev_ptrs<<<1, 1>>>(ten_moment_cu);

  ten_moment->eqn.on_dev = &ten_moment_cu->eqn; // CPU eqn obj points to itself
  return &ten_moment->eqn;
}

struct gkyl_wv_eqn *
gkyl_wv_ten_moment_cu_dev_new(
  double k0, bool use_grad_closure, bool use_nn_closure, int poly_order, struct gkyl_kann_net *ann,
  bool use_gpu
)
{
  struct gkyl_wv_ten_moment_inp ten_moment_inp = {
    .k0 = k0,
    .use_grad_closure = use_grad_closure,
    .use_nn_closure = use_nn_closure,
    .poly_order = poly_order,
    .ann = ann,
    .use_gpu = use_gpu,
  };

  return gkyl_wv_ten_moment_cu_dev_inew(&ten_moment_inp);
}