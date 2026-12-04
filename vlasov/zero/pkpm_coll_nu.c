#include <assert.h>

#include <gkyl_alloc.h>
#include <gkyl_array_ops.h>
#include <gkyl_pkpm_coll_nu.h>
#include <gkyl_pkpm_coll_nu_priv.h>

// The reference frequency as it is (host and device arrays).
static void
pkpm_coll_nu_advance_ref(
  const struct gkyl_pkpm_coll_nu *up, const struct gkyl_range *range,
  const struct gkyl_array *nu_ref, const struct gkyl_array *prim_self,
  const struct gkyl_array *prim_other, struct gkyl_array *nu
)
{
  gkyl_array_copy_range(nu, nu_ref, range);
}

static void
pkpm_coll_nu_advance_spitzer(
  const struct gkyl_pkpm_coll_nu *up, const struct gkyl_range *range,
  const struct gkyl_array *nu_ref, const struct gkyl_array *prim_self,
  const struct gkyl_array *prim_other, struct gkyl_array *nu
)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(range, iter.idx);
    pkpm_coll_nu_spitzer_cell(
      up->num_nodes, up->vtsq_min, gkyl_array_cfetch(nu_ref, loc),
      gkyl_array_cfetch(prim_self, loc), gkyl_array_cfetch(prim_other, loc),
      gkyl_array_fetch(nu, loc)
    );
  }
}

static void
pkpm_coll_nu_advance_table(
  const struct gkyl_pkpm_coll_nu *up, const struct gkyl_range *range,
  const struct gkyl_array *nu_ref, const struct gkyl_array *prim_self,
  const struct gkyl_array *prim_other, struct gkyl_array *nu
)
{
  const double *table = gkyl_array_cfetch(up->table, 0);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(range, iter.idx);
    pkpm_coll_nu_table_cell(
      up->num_nodes, up->num_table, up->ln_w_lower, up->rdln_w, table,
      gkyl_array_cfetch(nu_ref, loc), gkyl_array_cfetch(prim_self, loc),
      gkyl_array_cfetch(prim_other, loc), gkyl_array_fetch(nu, loc)
    );
  }
}

struct gkyl_pkpm_coll_nu *
gkyl_pkpm_coll_nu_inew(const struct gkyl_pkpm_coll_nu_inp *inp)
{
  assert(
    (inp->conf_basis->b_type == GKYL_BASIS_MODAL_SERENDIPITY ||
     inp->conf_basis->b_type == GKYL_BASIS_MODAL_TENSOR) &&
    inp->conf_basis->poly_order == 1
  );

  struct gkyl_pkpm_coll_nu *up = gkyl_malloc(sizeof(*up));
  up->num_nodes = inp->conf_basis->num_basis;
  up->vtsq_min = inp->vtsq_min;
  up->advance = pkpm_coll_nu_advance_ref;
  if (inp->spitzer) {
    up->advance = inp->use_gpu ? pkpm_coll_nu_advance_spitzer_cu : pkpm_coll_nu_advance_spitzer;
  }
  up->num_table = inp->num_table;
  up->ln_w_lower = inp->ln_w_lower;
  up->rdln_w = 0.0;
  up->table = 0;
  if (inp->num_table > 0) {
    assert(!inp->spitzer && inp->num_table >= 2 && inp->ln_w_upper > inp->ln_w_lower);
    up->rdln_w = (inp->num_table - 1) / (inp->ln_w_upper - inp->ln_w_lower);
    // The table as one cell of an array, where the updater lives.
    struct gkyl_array *table_ho = gkyl_array_new(GKYL_DOUBLE, inp->num_table, 1);
    double *table_d = gkyl_array_fetch(table_ho, 0);
    for (int i = 0; i < inp->num_table; ++i) {
      table_d[i] = inp->table[i];
    }
    up->table = table_ho;
    if (inp->use_gpu) {
      up->table = gkyl_array_cu_dev_new(GKYL_DOUBLE, inp->num_table, 1);
      gkyl_array_copy(up->table, table_ho);
      gkyl_array_release(table_ho);
    }
    up->advance = inp->use_gpu ? pkpm_coll_nu_advance_table_cu : pkpm_coll_nu_advance_table;
  }
  return up;
}

void
gkyl_pkpm_coll_nu_advance(
  const struct gkyl_pkpm_coll_nu *up, const struct gkyl_range *range,
  const struct gkyl_array *nu_ref, const struct gkyl_array *prim_self,
  const struct gkyl_array *prim_other, struct gkyl_array *nu
)
{
  up->advance(up, range, nu_ref, prim_self, prim_other, nu);
}

void
gkyl_pkpm_coll_nu_release(struct gkyl_pkpm_coll_nu *up)
{
  if (up->table) {
    gkyl_array_release(up->table);
  }
  gkyl_free(up);
}

#ifndef GKYL_HAVE_CUDA

void
pkpm_coll_nu_advance_spitzer_cu(
  const struct gkyl_pkpm_coll_nu *up, const struct gkyl_range *range,
  const struct gkyl_array *nu_ref, const struct gkyl_array *prim_self,
  const struct gkyl_array *prim_other, struct gkyl_array *nu
)
{
  assert(false);
}

void
pkpm_coll_nu_advance_table_cu(
  const struct gkyl_pkpm_coll_nu *up, const struct gkyl_range *range,
  const struct gkyl_array *nu_ref, const struct gkyl_array *prim_self,
  const struct gkyl_array *prim_other, struct gkyl_array *nu
)
{
  assert(false);
}

#endif
