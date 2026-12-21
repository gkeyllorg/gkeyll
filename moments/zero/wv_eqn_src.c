#include <assert.h>

#include <gkyl_alloc.h>
#include <gkyl_wv_eqn_src.h>

struct gkyl_wv_eqn_src {
  struct gkyl_wv_eqn *equation; // Equation object (host copy).
};

gkyl_wv_eqn_src *
gkyl_wv_eqn_src_inew(const struct gkyl_wv_eqn_src_inp *inp)
{
  assert(inp->equation->source_step_func);
  gkyl_wv_eqn_src *up = gkyl_malloc(sizeof(*up));
  up->equation = gkyl_wv_eqn_acquire(inp->equation);
  return up;
}

void
gkyl_wv_eqn_src_advance(
  const gkyl_wv_eqn_src *up, double dt, const struct gkyl_range *update_rng, struct gkyl_array *q
)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, update_rng);
  while (gkyl_range_iter_next(&iter)) {
    double *qc = gkyl_array_fetch(q, gkyl_range_idx(update_rng, iter.idx));
    gkyl_wv_eqn_source_step(up->equation, dt, qc);
  }
}

void
gkyl_wv_eqn_src_release(gkyl_wv_eqn_src *up)
{
  gkyl_wv_eqn_release(up->equation);
  gkyl_free(up);
}
