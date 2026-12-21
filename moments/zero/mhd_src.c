#include <assert.h>
#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_mhd_frame.h>
#include <gkyl_mhd_src.h>
#include <gkyl_sr_mhd_frame.h>
#include <gkyl_wv_mhd.h>

// Damping of psi of the state of a cell by the factor decay.
typedef void (*mhd_src_damp_t)(const gkyl_mhd_src *up, double decay, double *q);

struct gkyl_mhd_src {
  struct gkyl_wv_eqn *equation; // MHD equation object (host copy).
  double dxyz_min; // Smallest cell spacing.
  // Square root of the permeability of free space and its reciprocal (Newtonian MHD; 1 otherwise).
  double sqrt_mu0, rsqrt_mu0;
  mhd_src_damp_t damp_func; // Damping of the system of the equation object.
};

// Newtonian MHD: psi in the units of gkyl_mhd_frame.h, in which the energy holds psi^2/2.
static void
mhd_src_damp_newtonian(const gkyl_mhd_src *up, double decay, double *q)
{
  double psi = up->rsqrt_mu0 * q[8];
  gkyl_mhd_frame_glm_damp(decay, &psi, &q[4]);
  q[8] = up->sqrt_mu0 * psi;
}

// SR and GR MHD (in GR, the densitized potential sqrt(gamma) psi).
static void
mhd_src_damp_sr(const gkyl_mhd_src *up, double decay, double *q)
{
  gkyl_sr_mhd_frame_glm_damp(decay, &q[8]);
}

gkyl_mhd_src *
gkyl_mhd_src_inew(const struct gkyl_mhd_src_inp *inp)
{
  assert(gkyl_wv_eqn_is_mhd(inp->equation));
  assert(gkyl_wv_mhd_divergence_constraint(inp->equation) == GKYL_MHD_DIVB_GLM);
  gkyl_mhd_src *up = gkyl_malloc(sizeof(*up));
  up->equation = gkyl_wv_eqn_acquire(inp->equation);
  up->dxyz_min = inp->dxyz_min;
  up->sqrt_mu0 = 1.0;
  up->damp_func = mhd_src_damp_sr;
  if (inp->equation->type == GKYL_EQN_MHD) {
    up->sqrt_mu0 = sqrt(gkyl_wv_mhd_mu0(inp->equation));
    up->damp_func = mhd_src_damp_newtonian;
  }
  up->rsqrt_mu0 = 1.0 / up->sqrt_mu0;
  return up;
}

void
gkyl_mhd_src_advance(
  const gkyl_mhd_src *up, double dt, const struct gkyl_range *update_rng, struct gkyl_array *q
)
{
  double rate =
    gkyl_wv_mhd_glm_alpha(up->equation) * gkyl_wv_mhd_glm_ch(up->equation) / up->dxyz_min;
  double decay = exp(-rate * dt);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, update_rng);
  while (gkyl_range_iter_next(&iter)) {
    double *qc = gkyl_array_fetch(q, gkyl_range_idx(update_rng, iter.idx));
    up->damp_func(up, decay, qc);
  }
}

void
gkyl_mhd_src_release(gkyl_mhd_src *up)
{
  gkyl_wv_eqn_release(up->equation);
  gkyl_free(up);
}
