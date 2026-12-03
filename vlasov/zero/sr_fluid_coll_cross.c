#include <assert.h>
#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_sr_fluid_coll_cross.h>
#include <gkyl_sr_fluid_coll_cross_priv.h>

static const sr_fluid_coll_cross_nodal_t sr_fluid_coll_cross_to_nodal_kernels[3] = {
  dg_conf_nodal_conf_to_nodal_1x_ser_p1, dg_conf_nodal_conf_to_nodal_2x_ser_p1,
  dg_conf_nodal_conf_to_nodal_3x_ser_p1
};
static const sr_fluid_coll_cross_nodal_t sr_fluid_coll_cross_to_modal_kernels[3] = {
  dg_conf_nodal_conf_to_modal_1x_ser_p1, dg_conf_nodal_conf_to_modal_2x_ser_p1,
  dg_conf_nodal_conf_to_modal_3x_ser_p1
};

struct gkyl_sr_fluid_coll_cross *
gkyl_sr_fluid_coll_cross_inew(const struct gkyl_sr_fluid_coll_cross_inp *inp)
{
  // The table of the pair matrix is read on the host only.
  assert(!inp->use_gpu);
  assert(
    (inp->conf_basis->b_type == GKYL_BASIS_MODAL_SERENDIPITY ||
     inp->conf_basis->b_type == GKYL_BASIS_MODAL_TENSOR) &&
    inp->conf_basis->poly_order == 1
  );
  assert(inp->num_species >= 2 && inp->num_species <= GKYL_MAX_SPECIES);

  struct gkyl_sr_fluid_coll_cross *up = gkyl_malloc(sizeof(*up));
  int cdim = inp->conf_basis->ndim;
  up->num_nodes = inp->conf_basis->num_basis;
  up->num_species = inp->num_species;
  up->conf_to_nodal = sr_fluid_coll_cross_to_nodal_kernels[cdim - 1];
  up->conf_to_modal = sr_fluid_coll_cross_to_modal_kernels[cdim - 1];
  up->num_pairs = 0;
  for (int s = 0; s < up->num_species; ++s) {
    const struct gkyl_sr_fluid_coll_cross_species *species = &inp->species[s];
    assert(species->eqn->type == GKYL_EQN_SR_EULER);
    up->mass[s] = species->mass;
    up->eos[s] = container_of(species->eqn, struct wv_sr_euler, eqn)->eos;
    for (int i = 0; i < species->num_partners; ++i) {
      int r = species->partner[i];
      assert(r >= 0 && r < up->num_species && r != s);
      // Every pair once, from its first species; the partner lists it back with the same kappa.
      const struct gkyl_sr_fluid_coll_cross_species *other = &inp->species[r];
      int back = -1;
      for (int j = 0; j < other->num_partners; ++j) {
        back = other->partner[j] == s ? j : back;
      }
      assert(back >= 0 && other->coef[back] == species->coef[i]);
      if (s < r) {
        int p = up->num_pairs++;
        up->pair[p][0] = s;
        up->pair[p][1] = r;
        up->coef[p] = species->coef[i];
      }
    }
  }
  return up;
}

void
gkyl_sr_fluid_coll_cross_advance(
  const struct gkyl_sr_fluid_coll_cross *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *jacob, struct gkyl_array *const fluid[]
)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    double *fluid_d[GKYL_MAX_SPECIES];
    for (int s = 0; s < up->num_species; ++s) {
      fluid_d[s] = gkyl_array_fetch(fluid[s], loc);
    }
    const double *jacob_d = gkyl_array_cfetch(jacob, loc);
    sr_fluid_coll_cross_advance_cell(up, dt, jacob_d[0], fluid_d);
  }
}

void
gkyl_sr_fluid_coll_cross_release(struct gkyl_sr_fluid_coll_cross *up)
{
  gkyl_free(up);
}
