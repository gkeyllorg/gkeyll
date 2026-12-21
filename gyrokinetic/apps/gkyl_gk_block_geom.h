#pragma once

#include <gkyl_block_topo.h>
#include <gkyl_util.h>
#include <gkyl_gyrokinetic.h>

// Geometry info a single config-space block
struct gkyl_gk_block_geom_info {
  // lower and upper extents of blocks
  double lower[GKYL_MAX_CDIM], upper[GKYL_MAX_CDIM];
  int cells[GKYL_MAX_CDIM]; // cells extents in each direction
  int cuts[GKYL_MAX_CDIM]; // domain split to use

  struct gkyl_gyrokinetic_geometry geometry; // GK geometry

  struct gkyl_target_edge connections[GKYL_MAX_CDIM][2]; // block connections
};

typedef struct gkyl_gk_block_geom gkyl_gk_block_geom;

/**
 * Construct a new empty N-dim block geometry with given total number
 * of blocks. The returned block geometry needs to constructed using
 * the set_block method before it can be used.
 *
 * @param ndim Dimension of space
 * @param nblocks Total number of blocks in geometry
 * @return New block geometry
 */
struct gkyl_gk_block_geom *gkyl_gk_block_geom_new(int ndim, int nblocks);

/**
 * Return geometry dimension
 *
 * @param bgeom Block geometry
 * @return Dimension
 */
int gkyl_gk_block_geom_ndim(const struct gkyl_gk_block_geom *bgeom);

/**
 * Return number of blocks in domain
 *
 * @param bgeom Block geometry
 * @return number of blocks
 */
int gkyl_gk_block_geom_num_blocks(const struct gkyl_gk_block_geom *bgeom);

/**
 * Acquire pointer to block-geometry. The pointer must be released
 * using release method.
 *
 * @param bgeom Block geometry to which reference is required
 * @return Pointer to acquired block-topo
 */
struct gkyl_gk_block_geom *gkyl_gk_block_geom_acquire(const struct gkyl_gk_block_geom *bgeom);

/**
 * Acquire a pointer to the block topology. The caller must release
 * the returned object by calling the gkyl_block_topo_release method.
 *
 * @param bgeom Geometry object from which to fetch topology
 * @return topology object
 */
struct gkyl_block_topo *gkyl_gk_block_geom_topo(const struct gkyl_gk_block_geom *bgeom);

/**
 * Set geometry and connectivity information about a block.
 *
 * @param bgeom Geometry object
 * @param bidx Block index
 * @param info Geometry info for block @a bidx
 *
 */
void gkyl_gk_block_geom_set_block(
  struct gkyl_gk_block_geom *bgeom, int bidx, const struct gkyl_gk_block_geom_info *info
);

/**
 * Reset grid extents for block geometry info
 *
 * @param bgeom Geometry object
 * @param bidx Block index
 * @param lower Lower extents
 * @param upper Upper extents
 */
void gkyl_gk_block_geom_reset_block_extents(
  struct gkyl_gk_block_geom *bgeom, int bidx, double *lower, double *upper
);

/**
 * Record a selected, guard-checked X-point cut delta-s coefficient for a
 * tokamak block in place, so later queries of this block's geometry info
 * (diagnostics, restart/checkpoint reconstruction) see the coefficient
 * actually in use rather than the pre-selection default. Does not itself
 * rebuild any geometry; the caller is responsible for that.
 *
 * @param bgeom Geometry object
 * @param bidx Block index (must be a GKYL_GEOMETRY_TOKAMAK block)
 * @param coefficient Selected relaxed_xptcut_delta_s_coeff [m]
 * @param bound Hard displacement bound [m]
 */
void gkyl_gk_block_geom_apply_xptcut_selection(
  struct gkyl_gk_block_geom *bgeom, int bidx, double coefficient, double bound
);

/**
 * Get geometry and connectivity information about a block.
 *
 * @param bgeom Geometry object
 * @param bidx Block index
 * @return Geometry info for block @a bidx
 *
 */
const struct gkyl_gk_block_geom_info *gkyl_gk_block_geom_get_block(
  const struct gkyl_gk_block_geom *bgeom, int bidx
);

// Whether a mixed radial interface (one block legacy, its peer extended)
// places its shared separatrix row identically from both sides.  Both blocks
// place that row uniformly in arc length along the same contour, so they agree
// exactly when they trace the same curve.  This is the property that decides
// whether mixed extended-construction participation across that interface can
// actually misparameterize the row.
enum gkyl_gk_shared_sep_row_status {
  GKYL_GK_SHARED_SEP_ROW_NONE = 0, // not a mixed radial interface
  GKYL_GK_SHARED_SEP_ROW_SHARED, // both sides trace the same curve
  GKYL_GK_SHARED_SEP_ROW_UNSUPPORTED // mixed, but the descriptors disagree
};

/**
 * Shared-separatrix-row status of one interface, asked from the LEGACY block's
 * side: @a legacy takes the legacy construction, @a peer the extended one.
 * Used by the X-point cut-participation guard to decide whether a mixed interface
 * can misparameterize its shared row.
 *
 * @param legacy Legacy-construction block
 * @param peer Its extended-construction radial peer
 * @param src_dir Direction of @a legacy's edge at this interface
 * @param tgt_dir Direction of @a peer's edge at this interface
 * @return Whether the row is shared, unsupported, or the interface is not mixed
 */
enum gkyl_gk_shared_sep_row_status gkyl_gk_block_geom_shared_sep_row_status(
  const struct gkyl_gk_block_geom_info *legacy, const struct gkyl_gk_block_geom_info *peer,
  int src_dir, int tgt_dir
);

/**
 * Check consistency of block geometry: the geometry typically has
 * redundant data in it. This method ensures the redundant data is
 * consistent. It also checks if there are any blocks with unspecified
 * connections.
 *
 * @param bgeom Block geometry to check
 * @return 1 if geometry is consistent, 0 otherwise.
 */
int gkyl_gk_block_geom_check_consistency(const struct gkyl_gk_block_geom *bgeom);

/**
 * Whether any block's geometry asks for construction diagnostics
 * (gkyl_gyrokinetic_geometry.is_verbose). Multiblock-level reports follow it.
 *
 * @param bgeom Block geometry (may be NULL).
 * @return true if some block sets is_verbose.
 */
bool gkyl_gk_block_geom_is_verbose(const struct gkyl_gk_block_geom *bgeom);

/**
 * Free block geometry.
 *
 * @return Block geometry to free
 */
void gkyl_gk_block_geom_release(struct gkyl_gk_block_geom *bgeom);
