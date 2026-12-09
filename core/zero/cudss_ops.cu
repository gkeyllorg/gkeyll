#ifdef GKYL_HAVE_CUDSS

#include <cudss.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_cu_capture_check_priv.h>
#include <gkyl_mat_triples.h>
#include <gkyl_array_ops.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_culinsolver_ops.h>
}

#define checkCUDSS(call, status, msg)                                                            \
  do {                                                                                           \
    status = call;                                                                               \
    if (status != CUDSS_STATUS_SUCCESS) {                                                        \
      fprintf(                                                                                   \
        stderr,                                                                                  \
        "Example FAILED: CUDSS call ended unsuccessfully with status = %d, details: " #msg "\n", \
        status                                                                                   \
      );                                                                                         \
      exit(EXIT_FAILURE);                                                                        \
    }                                                                                            \
  } while (0);

struct gkyl_culinsolver_prob {
  double *rhs_ho, *rhs_cu; // right-hand side vector.
  double *x_ho, *x_cu; // solution vector.
  int nprob; // number of problems to solve.
  int num_solvers; // One uniform batch normally; one solver per problem in deterministic builds.
  int mrow, ncol; // A is a mrow x ncol matrix.
  int nnz; // number of non-zero entries in A.
  int rhs_batches; // One column per solve in deterministic builds; one batch otherwise.
  int nrhs; // number of columns in B (B is an mrow x nrhs matrix).

  cudaStream_t stream; // CUDA stream cuDSS runs on.
  cudssHandle_t handle; // cuDSS handle.
  cudssConfig_t *solverConfig;
  cudssData_t *solverData;

  cudssMatrix_t *A; // cuDSS object holding the LHS matrix.
  cudssMatrix_t *x, *b; // cuDSS objects holding the unknowns vector and RHS vector.

  // Arrays used to populate the LHS matrix in CSR format.
  double *csr_val_ho;
  double *csr_val_cu;
  int *csr_rowptr_cu, *csr_colind_cu;
};

gkyl_culinsolver_prob *
gkyl_culinsolver_prob_new(int nprob, int mrow, int ncol, int nrhs)
{
  struct gkyl_culinsolver_prob *prob = (struct gkyl_culinsolver_prob *)gkyl_malloc(sizeof(*prob));

  prob->nprob = nprob;
  prob->mrow = mrow;
  prob->ncol = ncol;
  prob->nrhs = nrhs;
  // Uniform batches require one RHS column per problem.
  assert(nprob == 1 || nrhs == 1);
  prob->num_solvers = 1;
  prob->rhs_batches = 1;
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  prob->num_solvers = nprob;
  prob->rhs_batches = nrhs;
#endif

  size_t total_rhs = (size_t)nprob * (size_t)nrhs * (size_t)mrow;
  size_t rhs_bytes = total_rhs * sizeof(double);
  prob->rhs_ho = (double *)gkyl_malloc(rhs_bytes);
  prob->rhs_cu = (double *)gkyl_cu_malloc(rhs_bytes);
  prob->x_ho = (double *)gkyl_malloc(rhs_bytes);
  prob->x_cu = (double *)gkyl_cu_malloc(rhs_bytes);

  cudssStatus_t status = CUDSS_STATUS_SUCCESS;

  /* Create a CUDA stream */
  prob->stream = NULL;
  gkyl_cu_check_capture(cudaStreamCreate(&prob->stream));

  /* Creating the cuDSS library handle */
  checkCUDSS(cudssCreate(&prob->handle), status, "cudssCreate");

  /* (optional) Setting the custom stream for the library handle */
  checkCUDSS(cudssSetStream(prob->handle, prob->stream), status, "cudssSetStream");

  /* Creating cuDSS solver configuration and data objects */
  prob->solverConfig = (cudssConfig_t *)gkyl_malloc(prob->num_solvers * sizeof(cudssConfig_t));
  prob->solverData = (cudssData_t *)gkyl_malloc(prob->num_solvers * sizeof(cudssData_t));
  for (int i = 0; i < prob->num_solvers; i++) {
    checkCUDSS(cudssConfigCreate(&prob->solverConfig[i]), status, "cudssConfigCreate");
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
    // cuDSS deterministic mode supports neither uniform batches nor multiple RHS columns.
    {
      int deterministic_mode = 1;
      checkCUDSS(
        cudssConfigSet(
          prob->solverConfig[i], CUDSS_CONFIG_DETERMINISTIC_MODE, &deterministic_mode,
          sizeof(deterministic_mode)
        ),
        status, "cudssConfigSet deterministic mode"
      );
    }
#else
    if (nprob > 1) {
      checkCUDSS(
        cudssConfigSet(prob->solverConfig[i], CUDSS_CONFIG_UBATCH_SIZE, &nprob, sizeof(nprob)),
        status, "cudssConfigSet for UBATCH_SIZE"
      );
    }
#endif
    checkCUDSS(cudssDataCreate(prob->handle, &prob->solverData[i]), status, "cudssDataCreate");
  }

  /* Create matrix objects for the right-hand side b and solution x (as dense matrices). */
  int64_t mrow_64 = mrow, ncol_64 = ncol;
  int ldb = ncol_64, ldx = mrow_64;
  for (size_t i = 0; i < total_rhs; i++) {
    prob->rhs_ho[i] = 1.0;
  }
  gkyl_cu_memcpy(prob->rhs_cu, prob->rhs_ho, rhs_bytes, GKYL_CU_MEMCPY_H2D);
  gkyl_cu_memcpy(prob->x_cu, prob->rhs_ho, rhs_bytes, GKYL_CU_MEMCPY_H2D);

  prob->b =
    (cudssMatrix_t *)gkyl_malloc(prob->num_solvers * prob->rhs_batches * sizeof(cudssMatrix_t));
  prob->x =
    (cudssMatrix_t *)gkyl_malloc(prob->num_solvers * prob->rhs_batches * sizeof(cudssMatrix_t));

  // A uniform batch views all contiguous problem vectors from the first pointer.
  // Deterministic solves instead reuse each factorization through single-column views.
  for (int i = 0; i < prob->num_solvers; i++) {
    for (int j = 0; j < prob->rhs_batches; j++) {
      long off = i * nrhs * mrow + j * mrow;
      int view = i * prob->rhs_batches + j;
      int cols = nrhs / prob->rhs_batches;
      checkCUDSS(
        cudssMatrixCreateDn(
          &prob->b[view], ncol_64, cols, ldb, prob->rhs_cu + off, CUDA_R_64F, CUDSS_LAYOUT_COL_MAJOR
        ),
        status, "cudssMatrixCreateDn for b"
      );
      checkCUDSS(
        cudssMatrixCreateDn(
          &prob->x[view], mrow_64, cols, ldx, prob->x_cu + off, CUDA_R_64F, CUDSS_LAYOUT_COL_MAJOR
        ),
        status, "cudssMatrixCreateDn for x"
      );
    }
  }

  return prob;
}

void
gkyl_culinsolver_amat_from_triples(struct gkyl_culinsolver_prob *prob, struct gkyl_mat_triples **tri)
{
  prob->nnz = gkyl_mat_triples_size(tri[0]);
  for (size_t k = 0; k < prob->nprob; k++) {
    assert(
      gkyl_mat_triples_size(tri[k]) == prob->nnz
    ); // No. of nonzeros must be the same for every problem.
    assert(gkyl_mat_triples_is_rowmaj(tri[k])); // Triples must be in rowmaj order for cusolver.
  }

  // Convert triples to CSR arrays on device.
  // Use CSR format
  size_t csr_val_bytes = (size_t)prob->nprob * (size_t)prob->nnz * sizeof(double);
  prob->csr_val_ho = (double *)gkyl_malloc(csr_val_bytes); // non-zero matrix elements.
  int *csr_colind =
    (int *)gkyl_malloc(sizeof(int) * (size_t)prob->nnz); // col index of entries in csrvalA.
  int *csr_rowptr = (int *)gkyl_malloc(
    sizeof(int) * ((size_t)prob->mrow + 1)
  ); // 1st entry of each row as index in csrvalA.

  bool *csr_rowptr_assigned = (bool *)gkyl_malloc(sizeof(bool) * prob->mrow);
  for (size_t i = 0; i < prob->mrow; i++) {
    csr_rowptr_assigned[i] = false;
  }

  // Sorted (row-major order) keys (linear indices to flattened matrix).
  for (size_t k = 0; k < prob->nprob; k++) {
    gkyl_mat_triples_iter *iter = gkyl_mat_triples_iter_new(tri[k]);
    for (size_t i = 0; i < prob->nnz; ++i) {
      gkyl_mat_triples_iter_next(iter); // bump iterator.
      struct gkyl_mtriple mt = gkyl_mat_triples_iter_at(iter);
      size_t idx[2] = {mt.row, mt.col};

      prob->csr_val_ho[k * prob->nnz + i] = mt.val;
      if (k == 0) {
        csr_colind[i] = idx[1];
        if (!csr_rowptr_assigned[idx[0]]) {
          csr_rowptr[idx[0]] = i;
          csr_rowptr_assigned[idx[0]] = true;
        }
      }
    }
    gkyl_mat_triples_iter_release(iter);
  }
  csr_rowptr[prob->mrow] = prob->nnz;
  gkyl_free(csr_rowptr_assigned);

  // Copy arrays to device.
  prob->csr_val_cu = (double *)gkyl_cu_malloc(csr_val_bytes); // Non-zero matrix elements.
  prob->csr_colind_cu =
    (int *)gkyl_cu_malloc(sizeof(int) * (size_t)prob->nnz); // Col index of entries in csrvalA.
  prob->csr_rowptr_cu = (int *)gkyl_cu_malloc(
    sizeof(int) * ((size_t)prob->mrow + 1)
  ); // 1st entry of each row as index in csrvalA.
  gkyl_cu_memcpy(prob->csr_val_cu, prob->csr_val_ho, csr_val_bytes, GKYL_CU_MEMCPY_H2D);
  gkyl_cu_memcpy(
    prob->csr_colind_cu, csr_colind, sizeof(int) * (size_t)prob->nnz, GKYL_CU_MEMCPY_H2D
  );
  gkyl_cu_memcpy(
    prob->csr_rowptr_cu, csr_rowptr, sizeof(int) * ((size_t)prob->mrow + 1), GKYL_CU_MEMCPY_H2D
  );

  // Create a matrix object for the sparse input matrix.
  cudssStatus_t status = CUDSS_STATUS_SUCCESS;
  //  cudssMatrixType_t mtype     = CUDSS_MTYPE_SPD;
  cudssMatrixType_t mtype = CUDSS_MTYPE_GENERAL;
  cudssMatrixViewType_t mview = CUDSS_MVIEW_UPPER;
  cudssIndexBase_t base = CUDSS_BASE_ZERO;
  prob->A = (cudssMatrix_t *)gkyl_malloc(prob->num_solvers * sizeof(cudssMatrix_t));
  for (int i = 0; i < prob->num_solvers; i++) {
    long off = i * prob->nnz;

    checkCUDSS(
      cudssMatrixCreateCsr(
        &prob->A[i], prob->mrow, prob->ncol, prob->nnz, prob->csr_rowptr_cu, NULL,
        prob->csr_colind_cu, prob->csr_val_cu + off, CUDA_R_32I, CUDA_R_64F, mtype, mview, base
      ),
      status, "cudssMatrixCreateCsr"
    );

    // Symbolic factorization.
    checkCUDSS(
      cudssExecute(
        prob->handle, CUDSS_PHASE_ANALYSIS, prob->solverConfig[i], prob->solverData[i], prob->A[i],
        prob->x[i * prob->rhs_batches], prob->b[i * prob->rhs_batches]
      ),
      status, "cudssExecute for analysis"
    );

    // Factorization.
    checkCUDSS(
      cudssExecute(
        prob->handle, CUDSS_PHASE_FACTORIZATION, prob->solverConfig[i], prob->solverData[i],
        prob->A[i], prob->x[i * prob->rhs_batches], prob->b[i * prob->rhs_batches]
      ),
      status, "cudssExecute for factor"
    );
  }

  gkyl_free(csr_colind);
  gkyl_free(csr_rowptr);
}

void
gkyl_culinsolver_amat_update_from_triples(
  struct gkyl_culinsolver_prob *prob, struct gkyl_mat_triples **tri
)
{
  if (gkyl_cu_capture_active()) {
    gkyl_cu_capture_abort_mark();
    return;
  }
  // Convert triples to CSR arrays on device.
  // Sorted (row-major order) keys (linear indices to flattened matrix).
  for (size_t k = 0; k < prob->nprob; k++) {
    gkyl_mat_triples_iter *iter = gkyl_mat_triples_iter_new(tri[k]);
    for (size_t i = 0; i < prob->nnz; ++i) {
      gkyl_mat_triples_iter_next(iter); // bump iterator.
      struct gkyl_mtriple mt = gkyl_mat_triples_iter_at(iter);
      prob->csr_val_ho[k * prob->nnz + i] = mt.val;
    }
    gkyl_mat_triples_iter_release(iter);
  }

  // Copy arrays to device.
  gkyl_cu_memcpy(
    prob->csr_val_cu, prob->csr_val_ho, (size_t)prob->nprob * (size_t)prob->nnz * sizeof(double),
    GKYL_CU_MEMCPY_H2D
  );

  for (int i = 0; i < prob->num_solvers; i++) {
    long off = i * prob->nnz;

    cudssStatus_t status = CUDSS_STATUS_SUCCESS;
    // Set matrix values.
    checkCUDSS(
      cudssMatrixSetValues(prob->A[i], prob->csr_val_cu + off), status,
      "cudssMatrixSetValues for resetting A."
    );

    // Factorize.
    checkCUDSS(
      cudssExecute(
        prob->handle, CUDSS_PHASE_FACTORIZATION, prob->solverConfig[i], prob->solverData[i],
        prob->A[i], prob->x[i * prob->rhs_batches], prob->b[i * prob->rhs_batches]
      ),
      status, "cudssExecute for factor"
    );
  }
}

void
gkyl_culinsolver_amat_update(struct gkyl_culinsolver_prob *prob, double *csr_values)
{
  if (gkyl_cu_capture_active()) {
    gkyl_cu_capture_abort_mark();
    return;
  }
  for (int i = 0; i < prob->num_solvers; i++) {
    long off = i * prob->nnz;

    cudssStatus_t status = CUDSS_STATUS_SUCCESS;
    // Set matrix values.
    checkCUDSS(
      cudssMatrixSetValues(prob->A[i], csr_values + off), status,
      "cudssMatrixSetValues for resetting A."
    );

    // Factorize.
    checkCUDSS(
      cudssExecute(
        prob->handle, CUDSS_PHASE_FACTORIZATION, prob->solverConfig[i], prob->solverData[i],
        prob->A[i], prob->x[i * prob->rhs_batches], prob->b[i * prob->rhs_batches]
      ),
      status, "cudssExecute for factor"
    );
  }
}

void
gkyl_culinsolver_brhs_from_triples(struct gkyl_culinsolver_prob *prob, gkyl_mat_triples *tri)
{
  long nnz_rhs = gkyl_mat_triples_size(tri); // Number of non-zero entries in RHS matrix B.

  // Sorted (column-major order) keys (linear indices to flattened matrix).
  gkyl_mat_triples_iter *iter = gkyl_mat_triples_iter_new(tri);
  for (size_t i = 0; i < nnz_rhs; i++) {
    gkyl_mat_triples_iter_next(iter); // bump iterator
    struct gkyl_mtriple mt = gkyl_mat_triples_iter_at(iter);
    prob->rhs_ho[i] = mt.val;
  }
  gkyl_mat_triples_iter_release(iter);

  gkyl_cu_memcpy(
    prob->rhs_cu, prob->rhs_ho,
    (size_t)prob->nprob * (size_t)prob->mrow * (size_t)prob->nrhs * sizeof(double),
    GKYL_CU_MEMCPY_H2D
  );
}

void
gkyl_culinsolver_solve(struct gkyl_culinsolver_prob *prob)
{
  // cuDSS 0.7.x internally issues cudaMalloc + host-buffer cudaMemcpyAsync inside
  // cudssExecute(CUDSS_PHASE_SOLVE), which corrupts CUDA Graph replay if captured.
  // Mark capture aborted cleanly so the caller transitions the slot to UNCAPTURABLE
  // and runs cuDSS on its normal stream while pure-CUDA phases stay graphed.
  if (gkyl_cu_capture_active()) {
    gkyl_cu_capture_abort_mark();
    return;
  }
  cudssStatus_t status = CUDSS_STATUS_SUCCESS;

  for (size_t i = 0; i < prob->num_solvers; i++) {
    for (int j = 0; j < prob->rhs_batches; j++) {
      int view = i * prob->rhs_batches + j;
      checkCUDSS(
        cudssExecute(
          prob->handle, CUDSS_PHASE_SOLVE, prob->solverConfig[i], prob->solverData[i], prob->A[i],
          prob->x[view], prob->b[view]
        ),
        status, "cudssExecute for solve"
      );
    }
  }
}

void
gkyl_culinsolver_sync(struct gkyl_culinsolver_prob *prob)
{
  if (gkyl_cu_active_stream() != 0) {
    return;
  }
  cudaStreamSynchronize(prob->stream);
}

void
gkyl_culinsolver_finish_host(struct gkyl_culinsolver_prob *prob)
{
  //cudaStreamSynchronize(prob->stream); // not needed when using blocking stream
  gkyl_cu_memcpy(
    prob->x_ho, prob->x_cu,
    (size_t)prob->nprob * (size_t)prob->mrow * (size_t)prob->nrhs * sizeof(double),
    GKYL_CU_MEMCPY_D2H
  );
}

void
gkyl_culinsolver_clear_rhs(struct gkyl_culinsolver_prob *prob, double val)
{
  gkyl_cu_memset(
    prob->rhs_cu, val,
    (size_t)prob->nprob * (size_t)prob->mrow * (size_t)prob->nrhs * sizeof(double)
  );
}

void
gkyl_culinsolver_clear_csr_values(struct gkyl_culinsolver_prob *prob, double val)
{
  gkyl_cu_memset(prob->csr_val_cu, val, (size_t)prob->nprob * (size_t)prob->nnz * sizeof(double));
}

double *
gkyl_culinsolver_get_rhs_ptr(struct gkyl_culinsolver_prob *prob, long loc)
{
  return prob->rhs_cu + loc;
}

double *
gkyl_culinsolver_get_sol_ptr(struct gkyl_culinsolver_prob *prob, long loc)
{
  return prob->x_cu + loc;
}

double *
gkyl_culinsolver_get_csr_values_ptr(struct gkyl_culinsolver_prob *prob, long loc)
{
  return prob->csr_val_cu + loc;
}

double
gkyl_culinsolver_get_sol_lin(struct gkyl_culinsolver_prob *prob, long loc)
{
  return prob->x_ho[loc];
}

void
gkyl_culinsolver_prob_release(struct gkyl_culinsolver_prob *prob)
{
  cudssStatus_t status = CUDSS_STATUS_SUCCESS;

  for (size_t i = 0; i < prob->num_solvers; i++) {
    checkCUDSS(cudssMatrixDestroy(prob->A[i]), status, "cudssMatrixDestroy for A");
    for (int j = 0; j < prob->rhs_batches; j++) {
      int view = i * prob->rhs_batches + j;
      checkCUDSS(cudssMatrixDestroy(prob->b[view]), status, "cudssMatrixDestroy for b");
      checkCUDSS(cudssMatrixDestroy(prob->x[view]), status, "cudssMatrixDestroy for x");
    }
    checkCUDSS(cudssDataDestroy(prob->handle, prob->solverData[i]), status, "cudssDataDestroy");
    checkCUDSS(cudssConfigDestroy(prob->solverConfig[i]), status, "cudssConfigDestroy");
  }
  checkCUDSS(cudssDestroy(prob->handle), status, "cudssHandleDestroy");
  gkyl_free(prob->A);
  gkyl_free(prob->b);
  gkyl_free(prob->x);
  gkyl_free(prob->solverData);
  gkyl_free(prob->solverConfig);

  gkyl_cu_free(prob->csr_colind_cu);
  gkyl_cu_free(prob->csr_rowptr_cu);
  gkyl_cu_free(prob->csr_val_cu);
  gkyl_free(prob->csr_val_ho);

  gkyl_cu_check_capture(cudaStreamSynchronize(prob->stream));
  cudaStreamDestroy(prob->stream);

  gkyl_free(prob->rhs_ho);
  gkyl_free(prob->x_ho);
  gkyl_cu_free(prob->rhs_cu);
  gkyl_cu_free(prob->x_cu);

  gkyl_free(prob);
}

// End ifdef GKYL_HAVE_CUDSS statement.
#endif
