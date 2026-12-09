#pragma once

#include <gkyl_sundials_gk.h>

#ifdef GKYL_HAVE_SUNDIALS
#include <sundials/sundials_context.h>

struct gkyl_sundials_gk {
  SUNContext ctx; // Shared context; must outlive its vectors and steppers.
};
#endif
