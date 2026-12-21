#include <gkyl_gyrokinetic_priv.h>

void
gk_stepped_moms_init(struct gk_stepped_moms *sm, int num)
{
  assert(num >= 0 && !sm->f && !sm->range && !sm->fstates);
  sm->num = num;
  sm->f = num ? gkyl_calloc(num, sizeof(*sm->f)) : NULL;
  sm->range = num ? gkyl_calloc(num, sizeof(*sm->range)) : NULL;
}

void
gk_stepped_moms_init_mom(
  struct gk_stepped_moms *sm, int idx, bool use_gpu, long ncomp, long size,
  const struct gkyl_range *range
)
{
  assert(!sm->fstates && idx >= 0 && idx < sm->num && !sm->f[idx]);
  // Allocate the persistent moment now; remaining fstates follow method selection.
  sm->f[idx] = gkyl_array_clear(mkarr(use_gpu, ncomp, size), 0.0);
  sm->range[idx] = range;
}

void
gk_stepped_moms_alloc_fstates(struct gk_stepped_moms *sm, bool use_gpu, int num_fstates)
{
  assert(num_fstates > 0 && !sm->fstates);

  sm->num_fstates = num_fstates;
  sm->fstates = gkyl_malloc(sizeof(*sm->fstates) * num_fstates);

  for (int fsi = 0; fsi < num_fstates; ++fsi) {
    sm->fstates[fsi] = sm->num ? gkyl_malloc(sizeof(*sm->fstates[fsi]) * sm->num) : NULL;
    for (int m = 0; m < sm->num; ++m) {
      sm->fstates[fsi][m] =
        fsi == 0 ? gkyl_array_acquire(sm->f[m]) :
                   gkyl_array_clear(mkarr(use_gpu, sm->f[m]->ncomp, sm->f[m]->size), 0.0);
    }
  }

  sm->rate = sm->num ? gkyl_malloc(sizeof(*sm->rate) * sm->num) : NULL;
  for (int m = 0; m < sm->num; ++m) {
    sm->rate[m] = gkyl_array_clear(mkarr(use_gpu, sm->f[m]->ncomp, sm->f[m]->size), 0.0);
  }
}

void
gk_stepped_moms_init_window(
  struct gk_stepped_moms *win, int num_fstates, int num_owners,
  struct gk_stepped_moms *const owners[]
)
{
  assert(!win->num && !win->fstates);

  win->num_fstates = num_fstates;
  for (int o = 0; o < num_owners; ++o) {
    win->num += owners[o]->num;
  }

  // Allocate the complete pointer tables once, then bind owners in their registered order.
  win->fstates = gkyl_malloc(sizeof(*win->fstates) * num_fstates);
  for (int fsi = 0; fsi < num_fstates; ++fsi) {
    win->fstates[fsi] = win->num ? gkyl_malloc(sizeof(*win->fstates[fsi]) * win->num) : NULL;
  }

  win->f = win->fstates[0];
  win->rate = win->num ? gkyl_malloc(sizeof(*win->rate) * win->num) : NULL;
  win->range = win->num ? gkyl_malloc(sizeof(*win->range) * win->num) : NULL;
  int idx = 0;
  for (int o = 0; o < num_owners; ++o) {
    const struct gk_stepped_moms *owner = owners[o];
    assert(!owner->num || owner->num_fstates == num_fstates);
    for (int m = 0; m < owner->num; ++m, ++idx) {
      for (int fsi = 0; fsi < num_fstates; ++fsi) {
        win->fstates[fsi][idx] = owner->fstates[fsi][m];
      }
      win->rate[idx] = owner->rate[m];
      win->range[idx] = owner->range[m];
    }
  }
}

void
gk_stepped_moms_clear(const struct gk_stepped_moms *sm, struct gkyl_array **fout, double value)
{
  for (int i = 0; i < sm->num; i++) {
    gkyl_array_clear_range(fout[i], value, sm->range[i]);
  }
}

void
gk_stepped_moms_step_f(
  const struct gk_stepped_moms *sm, struct gkyl_array **fout, double dt, struct gkyl_array **fin
)
{
  for (int i = 0; i < sm->num; i++) {
    gkyl_array_accumulate_range(
      gkyl_array_scale_range(fout[i], dt, sm->range[i]), 1.0, fin[i], sm->range[i]
    );
  }
}

void
gk_stepped_moms_set(
  const struct gk_stepped_moms *sm, struct gkyl_array **fout, double fac, struct gkyl_array **fin
)
{
  for (int i = 0; i < sm->num; i++) {
    gkyl_array_set_range(fout[i], fac, fin[i], sm->range[i]);
  }
}

void
gk_stepped_moms_accumulate(
  const struct gk_stepped_moms *sm, struct gkyl_array **fout, double fac, struct gkyl_array **fin
)
{
  for (int i = 0; i < sm->num; i++) {
    gkyl_array_accumulate_range(fout[i], fac, fin[i], sm->range[i]);
  }
}

void
gk_stepped_moms_combine(
  const struct gk_stepped_moms *sm, struct gkyl_array **fout, double fac1, struct gkyl_array **fin1,
  double fac2, struct gkyl_array **fin2
)
{
  for (int i = 0; i < sm->num; i++) {
    gkyl_array_accumulate_range(
      gkyl_array_set_range(fout[i], fac1, fin1[i], sm->range[i]), fac2, fin2[i], sm->range[i]
    );
  }
}

void
gk_stepped_moms_copy(
  const struct gk_stepped_moms *sm, struct gkyl_array **fout, struct gkyl_array **fin
)
{
  for (int i = 0; i < sm->num; i++) {
    gkyl_array_copy_range(fout[i], fin[i], sm->range[i]);
  }
}

void
gk_stepped_moms_release_window(const struct gk_stepped_moms *win)
{
  for (int fsi = 0; fsi < win->num_fstates; ++fsi) {
    gkyl_free(win->fstates[fsi]);
  }
  gkyl_free(win->fstates);
  gkyl_free(win->rate);
  gkyl_free(win->range);
}

// Free storage allocated by alloc_fstates, leaving f and range with the module.
static void
gk_stepped_moms_free_fstates(const struct gk_stepped_moms *sm)
{
  for (int fsi = 0; fsi < sm->num_fstates; ++fsi) {
    for (int m = 0; m < sm->num; ++m) {
      gkyl_array_release(sm->fstates[fsi][m]);
    }
    gkyl_free(sm->fstates[fsi]);
  }
  if (sm->rate) {
    for (int m = 0; m < sm->num; ++m) {
      gkyl_array_release(sm->rate[m]);
    }
  }
  gkyl_free(sm->fstates);
  gkyl_free(sm->rate);
}

void
gk_stepped_moms_release_fstates(struct gk_stepped_moms *sm)
{
  gk_stepped_moms_free_fstates(sm);
  sm->fstates = NULL;
  sm->rate = NULL;
  sm->num_fstates = 0;
}

void
gk_stepped_moms_release(const struct gk_stepped_moms *sm)
{
  gk_stepped_moms_free_fstates(sm);
  for (int m = 0; m < sm->num; ++m) {
    gkyl_array_release(sm->f[m]);
  }
  gkyl_free(sm->f);
  gkyl_free(sm->range);
}
