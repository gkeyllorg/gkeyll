#include <assert.h>
#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_mhd_src.h>
#include <gkyl_wv_mhd.h>

struct gkyl_mhd_src {
  struct gkyl_wv_eqn *equation; // MHD equation object (host copy).
  double dxyz_min; // Smallest cell spacing.
};

gkyl_mhd_src *
gkyl_mhd_src_new(struct gkyl_mhd_src_inp inp)
{
  assert(gkyl_wv_eqn_is_mhd(inp.equation));
  gkyl_mhd_src *up = gkyl_malloc(sizeof(*up));
  up->equation = gkyl_wv_eqn_acquire(inp.equation);
  up->dxyz_min = inp.dxyz_min;
  return up;
}

void
gkyl_mhd_src_advance(
  const gkyl_mhd_src *up, double dt, const struct gkyl_range *update_rng, struct gkyl_array *q
)
{
  if (gkyl_wv_mhd_divergence_constraint(up->equation) != GKYL_MHD_DIVB_GLM) {
    return;
  }
  double rate =
    gkyl_wv_mhd_glm_alpha(up->equation) * gkyl_wv_mhd_glm_ch(up->equation) / up->dxyz_min;
  double decay = exp(-rate * dt);
  bool newtonian = up->equation->type == GKYL_EQN_MHD;
  // Energy of psi per psi^2: 1/(2 mu_0) (Newtonian MHD).
  double psi_energy_fac = newtonian ? 0.5 / gkyl_wv_mhd_mu0(up->equation) : 0.0;

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, update_rng);
  while (gkyl_range_iter_next(&iter)) {
    double *qc = gkyl_array_fetch(q, gkyl_range_idx(update_rng, iter.idx));
    if (newtonian) {
      // The energy holds psi^2/(2 mu_0) (gkyl_wv_mhd.h): remove what the damping takes.
      qc[4] -= psi_energy_fac * qc[8] * qc[8] * (1.0 - decay * decay);
    }
    qc[8] *= decay;
  }
}

void
gkyl_mhd_src_release(gkyl_mhd_src *up)
{
  gkyl_wv_eqn_release(up->equation);
  gkyl_free(up);
}
