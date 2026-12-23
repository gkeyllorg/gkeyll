#pragma once

// Private header of the fixed-order segmented sum, not for direct use by the user. See
// gkyl_segmented_reduce.h for what it computes and gkyl_segmented_reduce_cu_priv.h for the kernels.

#include <gkyl_segmented_reduce.h>

// Tile policy. The summation order is a function of these constants, nseg and nelem only, so
// changing a constant changes sums at round-off but keeps them reproducible.
enum {
  SEG_REDUCE_BLOCK_SIZE = 128, // Threads per tile (CUDA block).
  SEG_REDUCE_TARGET_BLOCKS = 1024, // Tiles to aim for when there are few segments.
  SEG_REDUCE_MIN_TILES = 4, // Below this many tiles per segment use a single pass.
  SEG_REDUCE_WARP_MAX = 32 // Segments of at most this many elements get one warp, not a block.
};

struct gkyl_segmented_reduce {
  int max_nacc; // Largest number of components per segment.
  long capacity; // Number of doubles in buffer_dev.
  double *buffer_dev; // Partial sums of the tiles of each segment.
};

/**
 * Split the elements of each segment into tiles (used for segments longer than
 * SEG_REDUCE_WARP_MAX, which otherwise get one warp each). A single tile per segment means
 * one pass that writes the sums directly; otherwise each tile writes a partial sum
 * to the buffer and a second pass adds the partials of a segment in order. Tiles
 * are a multiple of SEG_REDUCE_BLOCK_SIZE long and never empty. In the two-pass
 * case nseg * ntile < 2 * SEG_REDUCE_TARGET_BLOCKS, so a buffer of
 * 2 * SEG_REDUCE_TARGET_BLOCKS * nacc doubles always suffices.
 *
 * @param nseg Number of segments (> 0).
 * @param nelem Number of elements per segment (>= 0).
 * @param ntile On output, number of tiles per segment.
 * @param tile_size On output, number of elements per tile (the last may be shorter).
 */
static inline void
seg_reduce_plan(long nseg, long nelem, long *ntile, long *tile_size)
{
  const long block = SEG_REDUCE_BLOCK_SIZE;
  long nt = (SEG_REDUCE_TARGET_BLOCKS + nseg - 1) / nseg;
  long max_tiles = (nelem + block - 1) / block;
  if (nt > max_tiles) {
    nt = max_tiles;
  }
  if (nt < SEG_REDUCE_MIN_TILES) {
    *ntile = 1;
    *tile_size = nelem;
    return;
  }
  // Round the tile length up to whole blocks; this can only reduce the tile count.
  long size = ((nelem + nt - 1) / nt + block - 1) / block * block;
  *tile_size = size;
  *ntile = (nelem + size - 1) / size;
}
