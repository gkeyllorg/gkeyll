#pragma once

#include <gkyl_array.h>

/**
 * State pointers used by gyrokinetic RHS evaluation and time stepping.
 * The app owns the top-level pointer arrays; their entries borrow arrays
 * owned by other modules. RHS evaluation writes instantaneous moment rates to
 * smom_out. Time stepping advances moment integrals with the same arithmetic as
 * distributions; smom_in holds the input integral state and must not alias rate
 * outputs. Whole steps start with zero integrals; substeps and their retries
 * preserve their initial integrals. Accepted smoms remain in step_moms.fstates[0]; separate
 * step_moms.rate arrays hold their averages over the accepted dt for consumers.
 */
struct gkyl_gyrokinetic_fdot_args {
  int num_species; // Total number of species (per block for multiblock).
  const struct gkyl_array **fin; // Input states.
  struct gkyl_array **fout; // Rates or updated states.
  struct gkyl_array ***smom_in; // Stepped-moment lists.
  struct gkyl_array ***smom_out; // Output stepped-moment lists.
};

/**
 * Multiblock state pointers with the same ownership as the single-block args.
 * Entries use b*num_species+i, where b is the local block index. These arrays do not own child-app storage.
 */
struct gkyl_gyrokinetic_multib_fdot_args {
  int nblocks_local; // Number of blocks on this rank.
  int num_species; // Total number of species (per block for multiblock).
  const struct gkyl_array **fin; // Input states.
  struct gkyl_array **fout; // Rates or updated states.
  struct gkyl_array ***smom_in; // Stepped-moment lists.
  struct gkyl_array ***smom_out; // Output stepped-moment lists.
};
