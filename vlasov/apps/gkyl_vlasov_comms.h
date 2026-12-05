#pragma once

#include <gkyl_util.h>

#include <gkyl_null_comm.h>

#ifdef GKYL_HAVE_MPI
#include <mpi.h>
#include <gkyl_mpi_comm.h>
#ifdef GKYL_HAVE_NCCL
#include <gkyl_nccl_comm.h>
#endif
#endif

/**
 * Create a new communicator for the Vlasov app.
 *
 * @param use_mpi Whether using MPI to run a parallel sim.
 * @param use_gpu Whether to run on GPU(s).
 * @param sync_corners Whether the communicator also syncs the corner ghost cells.
 * @param iostream Pointer to place where to put error messages.
 * @return New gkyl_comm communicator object.
 */
struct gkyl_comm *gkyl_vlasov_comms_new(
  bool use_mpi, bool use_gpu, bool sync_corners, FILE *iostream
);

/**
 * Free the communicator of the Vlasov app.
 *
 * @param comm Communicator object.
 */
void gkyl_vlasov_comms_release(struct gkyl_comm *comm);
