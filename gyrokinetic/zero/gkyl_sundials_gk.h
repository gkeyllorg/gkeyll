#pragma once

#ifdef GKYL_HAVE_SUNDIALS
struct gkyl_sundials_gk;

/**
 * Create shared SUNDIALS resources for gyrokinetic vectors and steppers.
 *
 * @return Owned object, or NULL if context creation fails.
 */
struct gkyl_sundials_gk *gkyl_sundials_gk_new(void);

/**
 * Release shared resources after all associated vectors and steppers.
 *
 * @param sgk Object to release; NULL is accepted.
 */
void gkyl_sundials_gk_release(struct gkyl_sundials_gk *sgk);
#endif
