#include <gkyl_sundials_gk_priv.h>

#ifdef GKYL_HAVE_SUNDIALS
#include <gkyl_alloc.h>
#include <sundials/sundials_errors.h>

struct gkyl_sundials_gk *
gkyl_sundials_gk_new(void)
{
  struct gkyl_sundials_gk *sgk = gkyl_malloc(sizeof *sgk);

  sgk->ctx = NULL;

  if (SUNContext_Create(SUN_COMM_NULL, &sgk->ctx) != SUN_SUCCESS) {
    gkyl_free(sgk);
    return NULL;
  }

  return sgk;
}

void
gkyl_sundials_gk_release(struct gkyl_sundials_gk *sgk)
{
  if (sgk) {
    SUNContext_Free(&sgk->ctx);
    gkyl_free(sgk);
  }
}
#endif
