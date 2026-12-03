#include <assert.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_ops_priv.h>
#include <gkyl_dg_calc_fluid_em_coupling.h>
#include <gkyl_dg_calc_fluid_em_coupling_priv.h>
#include <gkyl_util.h>

struct gkyl_dg_calc_fluid_em_coupling *
gkyl_dg_calc_fluid_em_coupling_inew(const struct gkyl_dg_calc_fluid_em_coupling_inp *inp)
{
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_dg_calc_fluid_em_coupling_cu_dev_inew(inp);
  }
#endif
  gkyl_dg_calc_fluid_em_coupling *up = gkyl_malloc(sizeof(gkyl_dg_calc_fluid_em_coupling));

  int cdim = inp->conf_basis->ndim;
  int poly_order = inp->conf_basis->poly_order;
  enum gkyl_basis_type b_type = inp->conf_basis->b_type;
  up->conf_range = *inp->conf_range;

  up->fluid_em_coupling = choose_fluid_em_coupling_kern(b_type, cdim, poly_order);
  up->fluid_em_coupling_sr = choose_fluid_em_coupling_sr_kern(b_type, cdim, poly_order);

  // Boolean for whether or not self-consistent EM fields are static
  up->is_field_static = inp->is_field_static;

  // Needed constants for the source solve
  assert(inp->num_species <= GKYL_MAX_SPECIES);
  up->num_species = inp->num_species;
  up->epsilon0 = inp->epsilon0;
  for (int n = 0; n < inp->num_species; ++n) {
    up->qbym[n] = inp->qbym[n];
    up->has_energy[n] = inp->has_energy ? inp->has_energy[n] : true;
  }
  // Special relativistic species: their equation of state, which gives the isentrope of the solve.
  up->num_sr = 0;
  for (int n = 0; n < inp->num_species; ++n) {
    up->is_sr[n] = inp->sr_eqn && inp->sr_eqn[n];
    up->sr_eos[n] = (struct sr_euler_eos){0};
    if (up->is_sr[n]) {
      assert(inp->sr_eqn[n]->type == GKYL_EQN_SR_EULER && up->has_energy[n]);
      up->sr_eos[n] = container_of(inp->sr_eqn[n], struct wv_sr_euler, eqn)->eos;
      assert(sr_euler_eos_has_entropy(&up->sr_eos[n]));
      up->num_sr += 1;
    }
  }

  up->flags = 0;
  GKYL_CLEAR_CU_ALLOC(up->flags);
  up->on_dev = up; // self-reference on host

  return up;
}

void
gkyl_dg_calc_fluid_em_coupling_advance(
  struct gkyl_dg_calc_fluid_em_coupling *up, double dt,
  const struct gkyl_array *app_accel[GKYL_MAX_SPECIES], const struct gkyl_array *ext_em,
  const struct gkyl_array *app_current, const struct gkyl_array *curl_current,
  const struct gkyl_array *sigma, struct gkyl_array *fluid[GKYL_MAX_SPECIES], struct gkyl_array *em
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(em)) {
    return gkyl_dg_calc_fluid_em_coupling_advance_cu(
      up, dt, app_accel, ext_em, app_current, curl_current, sigma, fluid, em
    );
  }
#endif
  int num_species = up->num_species;
  double *fluids[GKYL_MAX_SPECIES];
  const double *app_accels[GKYL_MAX_SPECIES];

  // Solve the nodes of every cell.
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &up->conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&up->conf_range, iter.idx);
    for (int n = 0; n < num_species; ++n) {
      app_accels[n] = gkyl_array_cfetch(app_accel[n], loc);
      fluids[n] = gkyl_array_fetch(fluid[n], loc);
    }
    if (up->num_sr > 0) {
      up->fluid_em_coupling_sr(
        num_species, up->qbym, up->has_energy, up->is_sr, up->sr_eos, up->epsilon0,
        up->is_field_static, dt, app_accels, gkyl_array_cfetch(ext_em, loc),
        gkyl_array_cfetch(app_current, loc), gkyl_array_cfetch(curl_current, loc),
        sigma ? gkyl_array_cfetch(sigma, loc) : 0, fluids, gkyl_array_fetch(em, loc)
      );
    } else {
      up->fluid_em_coupling(
        num_species, up->qbym, up->has_energy, up->epsilon0, up->is_field_static, dt, app_accels,
        gkyl_array_cfetch(ext_em, loc), gkyl_array_cfetch(app_current, loc),
        gkyl_array_cfetch(curl_current, loc), sigma ? gkyl_array_cfetch(sigma, loc) : 0, fluids,
        gkyl_array_fetch(em, loc)
      );
    }
  }
}

void
gkyl_dg_calc_fluid_em_coupling_release(gkyl_dg_calc_fluid_em_coupling *up)
{
  if (GKYL_IS_CU_ALLOC(up->flags)) {
    gkyl_cu_free(up->on_dev);
  }

  gkyl_free(up);
}
