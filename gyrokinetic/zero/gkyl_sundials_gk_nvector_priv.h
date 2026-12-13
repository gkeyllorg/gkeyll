#pragma once

#include <gkyl_sundials_gk_nvector.h>

#ifdef GKYL_HAVE_SUNDIALS
#include <gkyl_array.h>
#include <gkyl_comm.h>
#include <gkyl_range.h>
#include <sundials/sundials_nvector.h>

#ifndef SUNDIALS_DOUBLE_PRECISION
#error "Gkeyll requires double-precision SUNDIALS."
#endif

#ifndef SUNDIALS_INT64_T
#error "Gkeyll requires 64-bit SUNDIALS indices."
#endif

#if SUNDIALS_MPI_ENABLED && !defined(GKYL_HAVE_MPI)
#error "MPI-enabled SUNDIALS requires --use-mpi=yes in Gkeyll."
#endif

struct sundials_gk_nvector {
  N_Vector nvector; // SUNDIALS shell; array vector content points back to this wrapper.
  bool is_manyvector; // Composite borrows vectors; remaining members apply only to array vectors.
  struct gkyl_array *array; // Acquired application array or owned clone.
  struct gkyl_range range; // Active cells, retaining parent-array indexing.
  struct gkyl_comm *comm; // Acquired communicator for global reductions.
  sunindextype global_length; // Global number of active scalar entries.
  size_t ncomp, size; // Array shape, also available in empty clones.
  bool use_gpu; // Location of array and buffer storage.
  struct gkyl_array *work; // Product/absolute-value buffers, shared by clones.
  struct gkyl_array *reduction, *reduction_ho; // Shared per-component reduction buffers.
};

// Use N_V operations directly with nvector. Compose array vectors with ordinary
// ManyVector, not MPIManyVector: each array vector already performs global reductions.
// Layouts/backends must match; outputs may alias inputs. Constraint masks,
// masked norms, and direct contiguous data access are unsupported.
#endif
