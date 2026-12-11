#pragma once

// Private header, not for direct use in user code

#include <gkyl_dg_geom.h>

/**
 * Free DG geometry object.
 *
 * @param ref Reference counter for DG geometry
 */
void gkyl_dg_geom_free(const struct gkyl_ref_count *ref);
