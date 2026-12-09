#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_mat.h>
#include <gkyl_mat_priv.h>
#include <gkyl_ref_count.h>
#include <gkyl_util.h>

#include <stdbool.h>

#ifdef GKYL_HAVE_CUDA
#include <cuda_runtime.h>
#include <cublas_v2.h>
#endif

// BLAS and LAPACKE includes
#ifdef GKYL_USING_FRAMEWORK_ACCELERATE
#include <Accelerate/Accelerate.h>
#else

#ifdef GKYL_HAVE_LAPACK_LITE
// use the lite library included in Gkeyll
#include <blas_lite.h>
#include <dlapack_lite.h>

#else

// On non-Darwin platforms use OpenBLAS
#include <cblas.h>
#include <lapacke.h>

#endif

#endif

#include <assert.h>
#include <string.h>

#ifdef GKYL_HAVE_LAPACK_LITE

/** Map Gkyl flags to CBLAS flags */
static char *cblas_trans_flags[] =
  {[GKYL_NO_TRANS] = "N", [GKYL_TRANS] = "T", [GKYL_CONJ_TRANS] = "C"};

#else

/** Map Gkyl flags to CBLAS flags */
static int cblas_trans_flags[] =
  {[GKYL_NO_TRANS] = CblasNoTrans, [GKYL_TRANS] = CblasTrans, [GKYL_CONJ_TRANS] = CblasConjTrans};

#endif

/** Helper functions to determine sizes needed in BLAS/LAPACKE routines */
struct mat_sizes {
  size_t nr, nc;
};

static inline struct mat_sizes
get_mat_sizes(enum gkyl_mat_trans trans, const struct gkyl_mat *A)
{
  if (trans == GKYL_NO_TRANS) {
    return (struct mat_sizes){.nr = A->nr, .nc = A->nc};
  }
  return (struct mat_sizes){.nr = A->nc, .nc = A->nr};
}

struct gkyl_mat *
gkyl_mat_clone(const struct gkyl_mat *in)
{
  // A host matrix made by gkyl_mat_new (flags, on_dev and reference count set, as
  // gkyl_mat_release needs them), holding a copy of in's values.
  struct gkyl_mat *m = gkyl_mat_new(in->nr, in->nc, 0.0);
  memcpy(m->data, in->data, sizeof(double[in->nr * in->nc]));
  return m;
}

struct gkyl_mat *
gkyl_mat_diag(struct gkyl_mat *mat, double val)
{
  gkyl_mat_clear(mat, 0.0);
  for (size_t i = 0; i < GKYL_MIN2(mat->nr, mat->nc); ++i) {
    gkyl_mat_set(mat, i, i, val);
  }
  return mat;
}

void
gkyl_mat_show(const char *name, FILE *fp, const struct gkyl_mat *mat)
{
  fprintf(fp, "%s : matrix( ", name);

  for (int i = 0; i < mat->nr - 1; ++i) {
    fprintf(fp, "[");
    for (int j = 0; j < mat->nc - 1; ++j) {
      fprintf(fp, "%lg, ", gkyl_mat_get(mat, i, j));
    }
    fprintf(fp, "%lg ", gkyl_mat_get(mat, i, mat->nc - 1));
    fprintf(fp, "], ");
  }

  fprintf(fp, "[");
  for (int j = 0; j < mat->nc - 1; ++j) {
    fprintf(fp, "%lg, ", gkyl_mat_get(mat, mat->nr - 1, j));
  }
  fprintf(fp, "%lg ", gkyl_mat_get(mat, mat->nr - 1, mat->nc - 1));
  fprintf(fp, "] ");

  fprintf(fp, " )\n");
}

#ifdef GKYL_HAVE_CUDA
static void
cu_mat_mm(
  cublasHandle_t cuh, double alpha, double beta, enum gkyl_mat_trans transa,
  const struct gkyl_mat *A, enum gkyl_mat_trans transb, const struct gkyl_mat *B, struct gkyl_mat *C
)
{
  // determine matrix sizes
  struct mat_sizes sza = get_mat_sizes(transa, A);
  struct mat_sizes szb = get_mat_sizes(transb, B);
  struct mat_sizes szc = get_mat_sizes(GKYL_NO_TRANS, C);

  // intermediate size
  size_t k = sza.nc; // same as szb.nr
  size_t lda = transa == GKYL_NO_TRANS ? C->nr : k;
  size_t ldb = transb == GKYL_NO_TRANS ? k : C->nc;
  size_t ldc = C->nr;

  assert((sza.nr == szc.nr) && (sza.nc == k) && (szb.nr == k) && (szb.nc == szc.nc));

  // call BLAS routine to perform matrix-matrix multiply
  cudaStream_t act = gkyl_cu_active_stream();
  if (act != 0) {
    if (cublasSetStream(cuh, act) != CUBLAS_STATUS_SUCCESS) {
      gkyl_cu_capture_abort_mark();
      return;
    }
  }
  cublasStatus_t st = cublasDgemm(
    cuh, transa, transb, C->nr, C->nc, k, &alpha, A->data, lda, B->data, ldb, &beta, C->data, ldc
  );
  if (act != 0) {
    (void)cublasSetStream(cuh, 0);
    if (st != CUBLAS_STATUS_SUCCESS) {
      gkyl_cu_capture_abort_mark();
    }
  }
}
#endif

void
ho_mat_mm(
  double alpha, double beta, enum gkyl_mat_trans transa, const struct gkyl_mat *A,
  enum gkyl_mat_trans transb, const struct gkyl_mat *B, struct gkyl_mat *C
)
{
  // determine matrix sizes
  struct mat_sizes sza = get_mat_sizes(transa, A);
  struct mat_sizes szb = get_mat_sizes(transb, B);
  struct mat_sizes szc = get_mat_sizes(GKYL_NO_TRANS, C);

#ifdef GKYL_HAVE_LAPACK_LITE

  int nr = C->nr;
  int nc = C->nc;

  // intermediate size
  int k = sza.nc; // same as szb.nr
  int lda = transa == GKYL_NO_TRANS ? C->nr : k;
  int ldb = transb == GKYL_NO_TRANS ? k : C->nc;
  int ldc = C->nr;

  assert((sza.nr == szc.nr) && (sza.nc == k) && (szb.nr == k) && (szb.nc == szc.nc));

  dgemm_(
    cblas_trans_flags[transa], cblas_trans_flags[transb], &nr, &nc, &k, &alpha, A->data, &lda,
    B->data, &ldb, &beta, C->data, &ldc
  );

#else

  // intermediate size
  size_t k = sza.nc; // same as szb.nr
  size_t lda = transa == GKYL_NO_TRANS ? C->nr : k;
  size_t ldb = transb == GKYL_NO_TRANS ? k : C->nc;
  size_t ldc = C->nr;

  assert((sza.nr == szc.nr) && (sza.nc == k) && (szb.nr == k) && (szb.nc == szc.nc));

  // call BLAS routine to perform matrix-matrix multiply
  cblas_dgemm(
    CblasColMajor, cblas_trans_flags[transa], cblas_trans_flags[transb], C->nr, C->nc, k, alpha,
    A->data, lda, B->data, ldb, beta, C->data, ldc
  );
#endif
}

struct gkyl_mat *
gkyl_mat_mm(
  double alpha, double beta, enum gkyl_mat_trans transa, const struct gkyl_mat *A,
  enum gkyl_mat_trans transb, const struct gkyl_mat *B, struct gkyl_mat *C, bool on_gpu
)
{
#ifdef GKYL_HAVE_CUDA
  // Now do the matrix multiply using either the cublas or lapack funcs.
  if (on_gpu) {
    gkyl_mat_mm_mem *mem = gkyl_mat_mm_mem_new(true);
    gkyl_mat_mm_pa(mem, alpha, beta, transa, A, transb, B, C);
    gkyl_mat_mm_mem_release(mem);
    return C;
  }
#endif

  ho_mat_mm(alpha, beta, transa, A, transb, B, C);
  return C;
}

static void
mat_mm_mem_free(const struct gkyl_ref_count *ref)
{
  gkyl_mat_mm_mem *mem = container_of(ref, struct gkyl_mat_mm_mem, ref_count);
#ifdef GKYL_HAVE_CUDA
  if (mem->on_gpu) {
    cublasDestroy(mem->cuh);
  }
#endif
  gkyl_free(mem);
}

gkyl_mat_mm_mem *
gkyl_mat_mm_mem_new(bool use_gpu)
{
  gkyl_mat_mm_mem *mem = gkyl_malloc(sizeof(*mem));

  mem->on_gpu = use_gpu;

#ifdef GKYL_HAVE_CUDA
  mem->cuh = 0;
  if (mem->on_gpu) {
    cublasCreate_v2(&mem->cuh);
  }
#endif
  mem->ref_count = gkyl_ref_count_init(mat_mm_mem_free);

  return mem;
}

gkyl_mat_mm_mem *
gkyl_mat_mm_mem_acquire(const gkyl_mat_mm_mem *mem)
{
  gkyl_ref_count_inc(&mem->ref_count);
  return (gkyl_mat_mm_mem *)mem;
}

void
gkyl_mat_mm_mem_release(gkyl_mat_mm_mem *mem)
{
  if (mem) {
    gkyl_ref_count_dec(&mem->ref_count);
  }
}

struct gkyl_mat *
gkyl_mat_mm_pa(
  gkyl_mat_mm_mem *mem, double alpha, double beta, enum gkyl_mat_trans transa,
  const struct gkyl_mat *A, enum gkyl_mat_trans transb, const struct gkyl_mat *B, struct gkyl_mat *C
)
{
#ifdef GKYL_HAVE_CUDA
  if (mem->on_gpu) {
    cu_mat_mm(mem->cuh, alpha, beta, transa, A, transb, B, C);
    return C;
  }
#endif

  ho_mat_mm(alpha, beta, transa, A, transb, B, C);
  return C;
}

struct gkyl_mat *
gkyl_mat_mv(
  double alpha, double beta, enum gkyl_mat_trans transa, const struct gkyl_mat *A,
  const struct gkyl_mat *x, struct gkyl_mat *y
)
{
  // determine matrix sizes
  struct mat_sizes sza = get_mat_sizes(transa, A);
  struct mat_sizes szx = get_mat_sizes(GKYL_NO_TRANS, x);
  struct mat_sizes szy = get_mat_sizes(GKYL_NO_TRANS, y);

  assert((sza.nr == szy.nr) && (sza.nc == szx.nr) && (szx.nr == szy.nr));

  // call BLAS routine to perform matrix-matrix multiply
  int incx = 1;
  int incy = 1;

#ifdef GKYL_HAVE_LAPACK_LITE

  // intermediate size
  int k = sza.nc; // same as szb.nr
  int lda = transa == GKYL_NO_TRANS ? A->nr : k;
  int ldc = y->nr;

  int nr = A->nr;
  int nc = A->nc;

  dgemv_(
    cblas_trans_flags[transa], &nr, &nc, &alpha, A->data, &lda, x->data, &incx, &beta, y->data,
    &incy
  );

#else

  // intermediate size
  size_t k = sza.nc; // same as szb.nr
  size_t lda = transa == GKYL_NO_TRANS ? A->nr : k;
  size_t ldc = y->nr;

  cblas_dgemv(
    CblasColMajor, cblas_trans_flags[transa], A->nr, A->nc, alpha, A->data, lda, x->data, incx,
    beta, y->data, incy
  );

#endif

  return y;
}

bool
gkyl_mat_linsolve_lu(struct gkyl_mat *A, struct gkyl_mat *x, void *ipiv)
{
  assert(A->nr == A->nc);

#ifdef GKYL_USING_FRAMEWORK_ACCELERATE
  // On Darwin need to use old clapack interface. Of course Apple has
  // to do everything "different"
  __CLPK_integer info;
  __CLPK_integer n = A->nr;
  __CLPK_integer nrhs = x->nc;
  __CLPK_integer lda = A->nr;
  __CLPK_integer ldb = A->nr;
  dgesv_(&n, &nrhs, A->data, &lda, ipiv, x->data, &ldb, &info);
#else

#ifdef GKYL_HAVE_LAPACK_LITE
  int info;
  int n = A->nr;
  int nrhs = x->nc;
  int lda = A->nr;
  int ldb = A->nr;
  dgesv_(&n, &nrhs, A->data, &lda, ipiv, x->data, &ldb, &info);
#else
  // on non-Darwin platforms modern LAPACKE interface is available
  int info = LAPACKE_dgesv(LAPACK_COL_MAJOR, A->nr, x->nc, A->data, A->nr, ipiv, x->data, A->nr);
#endif

#endif

  return info == 0 ? true : false;
}

void
gkyl_mat_release(struct gkyl_mat *mat)
{
#ifdef GKYL_HAVE_CUDA
  gkyl_ref_count_dec(&mat->ref_count);
#else
  if (mat) {
    gkyl_free(mat->data);
    gkyl_free(mat);
  }
#endif
}

static void
mat_free(const struct gkyl_ref_count *ref)
{
  struct gkyl_mat *mat = container_of(ref, struct gkyl_mat, ref_count);
  if (GKYL_IS_CU_ALLOC(mat->flags)) {
    gkyl_cu_free(mat->data);
    gkyl_cu_free(mat->on_dev);
  } else {
    gkyl_free(mat->data);
  }
  gkyl_free(mat);
}

static void
nmat_free(const struct gkyl_ref_count *ref)
{
  struct gkyl_nmat *mat = container_of(ref, struct gkyl_nmat, ref_count);
  if (GKYL_IS_CU_ALLOC(mat->flags)) {
    gkyl_cu_free(mat->data);
    gkyl_cu_free(mat->mptr);
    gkyl_cu_free(mat->on_dev);
  } else {
    gkyl_free(mat->data);
    gkyl_free(mat->mptr);
  }
  gkyl_free(mat);
}

struct gkyl_mat *
gkyl_mat_new(size_t nr, size_t nc, double val)
{
  struct gkyl_mat *mat = gkyl_malloc(sizeof(struct gkyl_mat));
  mat->nr = nr;
  mat->nc = nc;
  mat->flags = 0;
  mat->data = gkyl_malloc(sizeof(double[nr * nc]));
  mat->on_dev = mat; // on CPU this is a self-reference
  mat->ref_count = gkyl_ref_count_init(mat_free);
  for (size_t i = 0; i < nr * nc; ++i) {
    mat->data[i] = val;
  }
  return mat;
}

struct gkyl_nmat *
gkyl_nmat_new(size_t num, size_t nr, size_t nc)
{
  struct gkyl_nmat *mat = gkyl_malloc(sizeof(struct gkyl_nmat));
  mat->num = num;
  mat->nr = nr;
  mat->nc = nc;
  mat->flags = 0;
  mat->data = gkyl_malloc(sizeof(double[num * nr * nc]));
  mat->mptr = gkyl_malloc(num * sizeof(double *));
  for (size_t i = 0; i < num; ++i) {
    mat->mptr[i] = mat->data + nr * nc * i;
  }
  mat->on_dev = mat; // on CPU this is a self-reference
  mat->ref_count = gkyl_ref_count_init(nmat_free);

  return mat;
}

// A multi-matrix laid over the data of another (see gkyl_nmat_new_view).
struct nmat_view {
  struct gkyl_nmat mat;
  struct gkyl_nmat *parent; // Owner of the data (a reference is held).
};

static void
nmat_view_free(const struct gkyl_ref_count *ref)
{
  struct gkyl_nmat *mat = container_of(ref, struct gkyl_nmat, ref_count);
  struct nmat_view *view = container_of(mat, struct nmat_view, mat);
  if (GKYL_IS_CU_ALLOC(mat->flags)) {
    gkyl_cu_free(mat->mptr);
    gkyl_cu_free(mat->on_dev);
  } else {
    gkyl_free(mat->mptr);
  }
  gkyl_nmat_release(view->parent);
  gkyl_free(view);
}

struct gkyl_nmat *
gkyl_nmat_new_view(size_t num, size_t nr, size_t nc, const struct gkyl_nmat *parent)
{
  assert(num * nr * nc <= parent->num * parent->nr * parent->nc);

  struct nmat_view *view = gkyl_malloc(sizeof(struct nmat_view));
  struct gkyl_nmat *mat = &view->mat;
  mat->num = num;
  mat->nr = nr;
  mat->nc = nc;
  mat->flags = 0;
  mat->data = parent->data;
  mat->ref_count = gkyl_ref_count_init(nmat_view_free);
  view->parent = gkyl_nmat_acquire(parent);

  double **mptr_h = gkyl_malloc(GKYL_MAX2(num, 1) * sizeof(double *));
  for (size_t i = 0; i < num; ++i) {
    mptr_h[i] = mat->data + nr * nc * i;
  }
  if (gkyl_nmat_is_cu_dev(parent)) {
#ifdef GKYL_HAVE_CUDA
    GKYL_SET_CU_ALLOC(mat->flags);
    mat->mptr = gkyl_cu_malloc(GKYL_MAX2(num, 1) * sizeof(double *));
    gkyl_cu_memcpy(mat->mptr, mptr_h, num * sizeof(double *), GKYL_CU_MEMCPY_H2D);
    gkyl_free(mptr_h);
    // Device clone of the struct, with the device data and mptr pointers.
    mat->on_dev = gkyl_cu_malloc(sizeof(struct gkyl_nmat));
    gkyl_cu_memcpy(mat->on_dev, mat, sizeof(struct gkyl_nmat), GKYL_CU_MEMCPY_H2D);
#else
    assert(false);
#endif
  } else {
    mat->mptr = mptr_h;
    mat->on_dev = mat; // on CPU this is a self-reference
  }
  return mat;
}

struct gkyl_nmat *
gkyl_nmat_copy(struct gkyl_nmat *dest, const struct gkyl_nmat *src)
{
  assert(dest->num == src->num && dest->nr == src->nr && dest->nc == src->nc);

  bool dest_is_cu_dev = gkyl_nmat_is_cu_dev(dest);
  bool src_is_cu_dev = gkyl_nmat_is_cu_dev(src);

  size_t nby = src->num * src->nr * src->nc * sizeof(double);

  if (src_is_cu_dev) {
    // source is on device
    if (dest_is_cu_dev) {
      gkyl_cu_memcpy(dest->data, src->data, nby, GKYL_CU_MEMCPY_D2D);
    } else {
      gkyl_cu_memcpy(dest->data, src->data, nby, GKYL_CU_MEMCPY_D2H);
    }
  } else {
    // source is on host
    if (dest_is_cu_dev) {
      gkyl_cu_memcpy(dest->data, src->data, nby, GKYL_CU_MEMCPY_H2D);
    } else {
      memcpy(dest->data, src->data, nby);
    }
  }

  return dest;
}

bool
gkyl_mat_is_cu_dev(const struct gkyl_mat *mat)
{
  return GKYL_IS_CU_ALLOC(mat->flags);
}

struct gkyl_mat *
gkyl_mat_copy(struct gkyl_mat *dest, const struct gkyl_mat *src)
{
  assert(dest->nr == src->nr && dest->nc == src->nc);
  bool dest_is_cu_dev = gkyl_mat_is_cu_dev(dest);
  bool src_is_cu_dev = gkyl_mat_is_cu_dev(src);
  size_t nby = src->nr * src->nc * sizeof(double);

  if (src_is_cu_dev) {
    // source is on device
    if (dest_is_cu_dev) {
      gkyl_cu_memcpy(dest->data, src->data, nby, GKYL_CU_MEMCPY_D2D);
    } else {
      gkyl_cu_memcpy(dest->data, src->data, nby, GKYL_CU_MEMCPY_D2H);
    }
  } else {
    // source is on host
    if (dest_is_cu_dev) {
      gkyl_cu_memcpy(dest->data, src->data, nby, GKYL_CU_MEMCPY_H2D);
    } else {
      memcpy(dest->data, src->data, nby);
    }
  }
  return dest;
}

bool
gkyl_nmat_is_cu_dev(const struct gkyl_nmat *mat)
{
  return GKYL_IS_CU_ALLOC(mat->flags);
}

struct gkyl_nmat *
gkyl_nmat_acquire(const struct gkyl_nmat *mat)
{
  gkyl_ref_count_inc(&mat->ref_count);
  return (struct gkyl_nmat *)mat;
}

gkyl_nmat_mem *
gkyl_nmat_linsolve_lu_new(size_t num, size_t nrow)
{
  gkyl_nmat_mem *mem = gkyl_malloc(sizeof(*mem));

  mem->on_gpu = false;
  mem->num = num;
  mem->nrows = nrow;

  mem->ipiv_ho = gkyl_malloc(sizeof(long[nrow]));

#ifdef GKYL_HAVE_CUDA
  mem->cuh = 0;
  mem->linsolve_cu = 0;
#endif

  return mem;
}

#ifdef GKYL_HAVE_CUDA
static bool
cu_nmat_linsolve_lu_cublas(gkyl_nmat_mem *mem, struct gkyl_nmat *A, struct gkyl_nmat *x)
{
  assert(mem->on_gpu);
  assert(mem->num == A->num);
  assert(mem->nrows == A->nr);
  if (gkyl_cu_capture_active()) {
    gkyl_cu_capture_abort_mark();
    return true;
  }

  bool status = true;
  size_t num = A->num, nr = A->nr, nrhs = x->nc;
  size_t lda = nr, ldb = nr;
  cublasStatus_t cu_stat;

  int *ipiv = mem->ipiv_cu;
  int *infos = mem->infos_cu;
  int *infos_h = mem->infos_ho;

  // compute LU decomp
  cu_stat = cublasDgetrfBatched(mem->cuh, nr, A->mptr, lda, ipiv, infos, num);
  if (cu_stat != CUBLAS_STATUS_SUCCESS) {
    status = false;
    goto cleanup;
  }

  // copy info back to host and check if there were any errors
  gkyl_cu_memcpy(infos_h, infos, num * sizeof(int), GKYL_CU_MEMCPY_D2H);
  for (size_t i = 0; i < num; ++i) {
    if (infos_h[i] != 0) {
      status = false;
      goto cleanup;
    }
  }

  // solve linear systems using back-subst of already LU decomposed
  // matrices
  int info;
  // ugly cast below is needed due to signature of CUBLAS method
  // (CUBLAS sig is correct, though it is inconsistent with the LU
  // decomp sig)
  cublasDgetrsBatched(
    mem->cuh, CUBLAS_OP_N, nr, nrhs, (const double *const *)A->mptr, lda, ipiv, x->mptr, ldb, &info,
    num
  );
  if (info != 0) {
    status = false;
    goto cleanup;
  }

cleanup:
  return status;
}
#endif

gkyl_nmat_mem *
gkyl_nmat_linsolve_lu_cu_dev_new(size_t num, size_t nrow)
{
  gkyl_nmat_mem *mem = gkyl_malloc(sizeof(*mem));

  mem->on_gpu = true;
  mem->num = num;
  mem->nrows = nrow;

  mem->ipiv_cu = gkyl_cu_malloc(num * nrow * sizeof(int));
  mem->infos_cu = gkyl_cu_malloc(num * sizeof(int));
  mem->infos_ho = 0;
  mem->nfail_cu = 0;

#ifdef GKYL_HAVE_CUDA
  mem->cuh = 0;
  if (nrow <= MAT_WARP_LU_MAX_N) {
    // One warp per system: no cuBLAS handle or workspace.
    mem->nfail_cu = gkyl_cu_malloc(sizeof(int));
    mem->linsolve_cu = mat_cu_nmat_linsolve_lu_warp;
  } else {
    mem->infos_ho = gkyl_malloc(num * sizeof(int));
    cublasCreate_v2(&mem->cuh);
    mem->linsolve_cu = cu_nmat_linsolve_lu_cublas;
  }
#endif

  return mem;
}

void
gkyl_nmat_linsolve_lu_release(gkyl_nmat_mem *mem)
{
  if (mem->on_gpu) {
    gkyl_cu_free(mem->ipiv_cu);
    gkyl_cu_free(mem->infos_cu);
    if (mem->infos_ho) {
      gkyl_free(mem->infos_ho);
    }
    if (mem->nfail_cu) {
      gkyl_cu_free(mem->nfail_cu);
    }
#ifdef GKYL_HAVE_CUDA
    if (mem->cuh) {
      cublasDestroy(mem->cuh);
    }
#endif
  } else {
    gkyl_free(mem->ipiv_ho);
  }

  gkyl_free(mem);
}

gkyl_mat_mm_array_mem *
gkyl_mat_mm_array_mem_new(
  int nr, int nc, double alpha, double beta, enum gkyl_mat_trans transa, enum gkyl_mat_trans transb,
  bool use_gpu
)
{
  gkyl_mat_mm_array_mem *mem = gkyl_malloc(sizeof(*mem));

  mem->on_gpu = use_gpu;
  mem->alpha = alpha;
  mem->beta = beta;
  mem->transa = transa;
  mem->transb = transb;
  if (use_gpu) {
    mem->A = gkyl_mat_cu_dev_new(nr, nc);
  } else {
    mem->A = gkyl_mat_new(nr, nc, 0.0);
  }

#ifdef GKYL_HAVE_CUDA
  if (mem->on_gpu) {
    mem->cuh = 0;
    cublasCreate_v2(&mem->cuh);
  }
#endif

  return mem;
}

void
gkyl_mat_mm_array_mem_release(gkyl_mat_mm_array_mem *mem)
{
  gkyl_mat_release(mem->A);
#ifdef GKYL_HAVE_CUDA
  if (mem->on_gpu) {
    cublasDestroy(mem->cuh);
  }
#endif
  gkyl_free(mem);
}

void
ho_nmat_mm(
  double alpha, double beta, enum gkyl_mat_trans transa, struct gkyl_nmat *A,
  enum gkyl_mat_trans transb, struct gkyl_nmat *B, struct gkyl_nmat *C
)
{
  size_t num = A->num;
  for (size_t i = 0; i < num; ++i) {
    struct gkyl_mat Ai = gkyl_nmat_get(A, i);
    struct gkyl_mat Bi = gkyl_nmat_get(B, i);
    struct gkyl_mat Ci = gkyl_nmat_get(C, i);
    gkyl_mat_mm(alpha, beta, transa, &Ai, transb, &Bi, &Ci, false);
  }
}

#ifdef GKYL_HAVE_CUDA
static void
cu_nmat_mm(
  cublasHandle_t cuh, double alpha, double beta, enum gkyl_mat_trans transa, struct gkyl_nmat *A,
  enum gkyl_mat_trans transb, struct gkyl_nmat *B, struct gkyl_nmat *C
)
{
  // determine matrix sizes
  struct gkyl_mat A0 = gkyl_nmat_get(A, 0);
  struct gkyl_mat B0 = gkyl_nmat_get(B, 0);
  struct gkyl_mat C0 = gkyl_nmat_get(C, 0);
  struct mat_sizes sza = get_mat_sizes(transa, &A0);
  struct mat_sizes szb = get_mat_sizes(transb, &B0);
  struct mat_sizes szc = get_mat_sizes(GKYL_NO_TRANS, &C0);
  // intermediate size
  size_t k = sza.nc; // same as szb.nr
  size_t lda = transa == GKYL_NO_TRANS ? C->nr : k;
  size_t ldb = transb == GKYL_NO_TRANS ? k : C->nc;
  size_t ldc = C->nr;
  assert((sza.nr == szc.nr) && (sza.nc == k) && (szb.nr == k) && (szb.nc == szc.nc));

  // Now do the strided batched multiply
  cudaStream_t act = gkyl_cu_active_stream();
  if (act != 0) {
    if (cublasSetStream(cuh, act) != CUBLAS_STATUS_SUCCESS) {
      gkyl_cu_capture_abort_mark();
      return;
    }
  }
  cublasStatus_t info;
  info = cublasDgemmStridedBatched(
    cuh, transa, transb, C->nr, C->nc, k, &alpha, A->data, lda, sza.nr * sza.nc, B->data, ldb,
    szb.nr * szb.nc, &beta, C->data, ldc, szc.nr * szc.nc, A->num
  );
  if (act != 0) {
    (void)cublasSetStream(cuh, 0);
    if (info != CUBLAS_STATUS_SUCCESS) {
      gkyl_cu_capture_abort_mark();
    }
  }
}
#endif

void
gkyl_nmat_mm(
  double alpha, double beta, enum gkyl_mat_trans transa, struct gkyl_nmat *A,
  enum gkyl_mat_trans transb, struct gkyl_nmat *B, struct gkyl_nmat *C
)
{
  if (gkyl_nmat_is_cu_dev(A) && gkyl_nmat_is_cu_dev(B) && gkyl_nmat_is_cu_dev(C)) {
    gkyl_mat_mm_mem *mem = gkyl_mat_mm_mem_new(true);
    gkyl_nmat_mm_pa(mem, alpha, beta, transa, A, transb, B, C);
    gkyl_mat_mm_mem_release(mem);
    return;
  }

  ho_nmat_mm(alpha, beta, transa, A, transb, B, C);
}

void
gkyl_nmat_mm_pa(
  gkyl_mat_mm_mem *mem, double alpha, double beta, enum gkyl_mat_trans transa, struct gkyl_nmat *A,
  enum gkyl_mat_trans transb, struct gkyl_nmat *B, struct gkyl_nmat *C
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_nmat_is_cu_dev(A) && gkyl_nmat_is_cu_dev(B) && gkyl_nmat_is_cu_dev(C)) {
    assert(mem->on_gpu);
    cu_nmat_mm(mem->cuh, alpha, beta, transa, A, transb, B, C);
    return;
  }
#endif

  ho_nmat_mm(alpha, beta, transa, A, transb, B, C);
}

void
ho_nmat_mv(
  double alpha, double beta, enum gkyl_mat_trans transa, struct gkyl_nmat *A, struct gkyl_nmat *x,
  struct gkyl_nmat *y
)
{
  size_t num = A->num;
  for (size_t i = 0; i < num; ++i) {
    struct gkyl_mat Ai = gkyl_nmat_get(A, i);
    struct gkyl_mat xi = gkyl_nmat_get(x, i);
    struct gkyl_mat yi = gkyl_nmat_get(y, i);
    gkyl_mat_mv(alpha, beta, transa, &Ai, &xi, &yi);
  }
}

void
gkyl_nmat_mv(
  double alpha, double beta, enum gkyl_mat_trans transa, struct gkyl_nmat *A, struct gkyl_nmat *x,
  struct gkyl_nmat *y
)
{
  enum gkyl_mat_trans transb = GKYL_NO_TRANS;

  if (gkyl_nmat_is_cu_dev(A) && gkyl_nmat_is_cu_dev(x) && gkyl_nmat_is_cu_dev(y)) {
    // A matrix-vector product is a matrix-matrix product with one column (a cuBLAS handle per call).
    gkyl_nmat_mm(alpha, beta, transa, A, transb, x, y);
    return;
  }

  if (!gkyl_nmat_is_cu_dev(A) && !gkyl_nmat_is_cu_dev(x) && !gkyl_nmat_is_cu_dev(y)) {
    ho_nmat_mv(alpha, beta, transa, A, x, y);
  }
}

static bool
ho_nmat_linsolve_lu(gkyl_nmat_mem *mem, struct gkyl_nmat *A, struct gkyl_nmat *x)
{
  size_t num = A->num;
  assert(num <= x->num);
  assert(mem->on_gpu == false);
  assert(mem->num == A->num);
  assert(mem->nrows == A->nr);

  bool status = true;

  for (size_t i = 0; i < num; ++i) {
    struct gkyl_mat Ai = gkyl_nmat_get(A, i);
    struct gkyl_mat xi = gkyl_nmat_get(x, i);
    status = gkyl_mat_linsolve_lu(&Ai, &xi, mem->ipiv_ho);
    if (!status) {
      break;
    }
  }

  return status;
}

static bool
cu_nmat_linsolve_lu(gkyl_nmat_mem *mem, struct gkyl_nmat *A, struct gkyl_nmat *x)
{
#ifdef GKYL_HAVE_CUDA
  assert(mem->on_gpu);
  return mem->linsolve_cu(mem, A, x);
#else
  return false;
#endif
}

#ifdef GKYL_HAVE_CUDA
void
cu_mat_mm_array(
  struct gkyl_mat_mm_array_mem *mem, const struct gkyl_array *B, struct gkyl_array *C,
  cublasStatus_t info
)
{
  double alpha = mem->alpha;
  double beta = mem->beta;
  enum gkyl_mat_trans transa = mem->transa;
  struct gkyl_mat *A = mem->A;
  enum gkyl_mat_trans transb = mem->transb;

  struct mat_sizes sza = get_mat_sizes(transa, A);
  size_t k = sza.nc;
  size_t lda = transa == GKYL_NO_TRANS ? C->ncomp : k;
  size_t ldb = transb == GKYL_NO_TRANS ? k : C->size;
  size_t ldc = C->ncomp;

  // Do the cublas gemm
  cudaStream_t act = gkyl_cu_active_stream();
  if (act != 0) {
    if (cublasSetStream(mem->cuh, act) != CUBLAS_STATUS_SUCCESS) {
      gkyl_cu_capture_abort_mark();
      return;
    }
  }
  info = cublasDgemm(
    mem->cuh, transa, transb, A->nr, B->size, A->nc, &alpha, A->data, lda, B->data, ldb, &beta,
    C->data, ldc
  );
  if (act != 0) {
    (void)cublasSetStream(mem->cuh, 0);
    if (info != CUBLAS_STATUS_SUCCESS) {
      gkyl_cu_capture_abort_mark();
    }
  }
}
#endif

void
ho_mat_mm_array(struct gkyl_mat_mm_array_mem *mem, const struct gkyl_array *B, struct gkyl_array *C)
{
  double alpha = mem->alpha;
  double beta = mem->beta;
  enum gkyl_mat_trans transa = mem->transa;
  struct gkyl_mat *A = mem->A;
  enum gkyl_mat_trans transb = mem->transb;

  struct mat_sizes sza = get_mat_sizes(transa, A);

  // For CPU side calculations
  // call BLAS routine to perform matrix-matrix multiply
  // (specifically for CPU, with gkyl_array B/C)

#ifdef GKYL_HAVE_LAPACK_LITE
  int nr = A->nr;
  int nc = B->size;

  int k = A->nc;
  int lda = transa == GKYL_NO_TRANS ? C->ncomp : k;
  int ldb = transb == GKYL_NO_TRANS ? k : C->size;
  int ldc = C->ncomp;

  assert((sza.nr == C->ncomp) && (B->ncomp == k) && (B->size == C->size));

  dgemm_(
    cblas_trans_flags[transa], cblas_trans_flags[transb], &nr, &nc, &k, &alpha, A->data, &lda,
    B->data, &ldb, &beta, C->data, &ldc
  );

#else
  size_t k = sza.nc;
  size_t lda = transa == GKYL_NO_TRANS ? C->ncomp : k;
  size_t ldb = transb == GKYL_NO_TRANS ? k : C->size;
  size_t ldc = C->ncomp;

  assert((sza.nr == C->ncomp) && (B->ncomp == k) && (B->size == C->size));

  cblas_dgemm(
    CblasColMajor, cblas_trans_flags[transa], cblas_trans_flags[transb], A->nr, B->size, A->nc,
    alpha, A->data, lda, B->data, ldb, beta, C->data, ldc
  );
#endif
}

void
gkyl_mat_mm_array(
  struct gkyl_mat_mm_array_mem *mem, const struct gkyl_array *B, struct gkyl_array *C
)
{
#ifdef GKYL_HAVE_CUDA
  // Now do the matrix multiply using either the cublas or lapack funcs.
  cublasStatus_t info;
  if (mem->on_gpu) {
    cu_mat_mm_array(mem, B, C, info);
    return;
  }
#endif

  ho_mat_mm_array(mem, B, C);
}

bool
gkyl_nmat_linsolve_lu(struct gkyl_nmat *A, struct gkyl_nmat *x)
{
  bool status = false;

  if (!gkyl_nmat_is_cu_dev(A) && !gkyl_nmat_is_cu_dev(x)) {
    gkyl_nmat_mem *mem = gkyl_nmat_linsolve_lu_new(A->num, A->nr);
    status = ho_nmat_linsolve_lu(mem, A, x);
    gkyl_nmat_linsolve_lu_release(mem);
  }

  if (gkyl_nmat_is_cu_dev(A) && gkyl_nmat_is_cu_dev(x)) {
    gkyl_nmat_mem *mem = gkyl_nmat_linsolve_lu_cu_dev_new(A->num, A->nr);
    status = cu_nmat_linsolve_lu(mem, A, x);
    gkyl_nmat_linsolve_lu_release(mem);
  }

  return status;
}

bool
gkyl_nmat_linsolve_lu_pa(gkyl_nmat_mem *mem, struct gkyl_nmat *A, struct gkyl_nmat *x)
{
  bool status = false;

  if (!gkyl_nmat_is_cu_dev(A) && !gkyl_nmat_is_cu_dev(x)) {
    status = ho_nmat_linsolve_lu(mem, A, x);
  }

  if (gkyl_nmat_is_cu_dev(A) && gkyl_nmat_is_cu_dev(x)) {
    status = cu_nmat_linsolve_lu(mem, A, x);
  }

  return status;
}

void
gkyl_nmat_release(struct gkyl_nmat *mat)
{
  if (mat) {
    gkyl_ref_count_dec(&mat->ref_count);
  }
}

// CUDA specific code

#ifdef GKYL_HAVE_CUDA

struct gkyl_mat *
gkyl_mat_cu_dev_new(size_t nr, size_t nc)
{
  struct gkyl_mat *mat = gkyl_malloc(sizeof(struct gkyl_mat));
  mat->nr = nr;
  mat->nc = nc;

  mat->flags = 0;
  GKYL_SET_CU_ALLOC(mat->flags);
  mat->data = gkyl_cu_malloc(sizeof(double[nr * nc]));
  mat->ref_count = gkyl_ref_count_init(mat_free);

  // create a clone of struct mat->on_dev that lives on device, so
  // that the whole mat->on_dev struct can be passed to a device
  // kernel
  mat->on_dev = gkyl_cu_malloc(sizeof(struct gkyl_mat));
  gkyl_cu_memcpy(mat->on_dev, mat, sizeof(struct gkyl_mat), GKYL_CU_MEMCPY_H2D);

  // set device-side data pointer in mat->on_dev to mat->data
  // (which is the host-side pointer to the device data)
  gkyl_cu_memcpy(&((mat->on_dev)->data), &mat->data, sizeof(double *), GKYL_CU_MEMCPY_H2D);

  return mat;
}

struct gkyl_nmat *
gkyl_nmat_cu_dev_new(size_t num, size_t nr, size_t nc)
{
  struct gkyl_nmat *mat = gkyl_malloc(sizeof(struct gkyl_nmat));
  mat->num = num;
  mat->nr = nr;
  mat->nc = nc;

  mat->flags = 0;
  GKYL_SET_CU_ALLOC(mat->flags);
  mat->data = gkyl_cu_malloc(sizeof(double[num * nr * nc]));
  mat->mptr = gkyl_cu_malloc(num * sizeof(double *));
  mat->ref_count = gkyl_ref_count_init(nmat_free);

  double **mptr_h = gkyl_malloc(num * sizeof(double *));
  // create pointers to various matrices and copy to device
  for (size_t i = 0; i < num; ++i) {
    mptr_h[i] = mat->data + nr * nc * i;
  }
  gkyl_cu_memcpy(mat->mptr, mptr_h, num * sizeof(double *), GKYL_CU_MEMCPY_H2D);
  gkyl_free(mptr_h);

  // create a clone of struct mat->on_dev that lives on device, so
  // that the whole mat->on_dev struct can be passed to a device
  // kernel
  mat->on_dev = gkyl_cu_malloc(sizeof(struct gkyl_nmat));
  gkyl_cu_memcpy(mat->on_dev, mat, sizeof(struct gkyl_nmat), GKYL_CU_MEMCPY_H2D);

  // set device-side data pointer in mat->on_dev to mat->data
  // (which is the host-side pointer to the device data)
  gkyl_cu_memcpy(&((mat->on_dev)->data), &mat->data, sizeof(double *), GKYL_CU_MEMCPY_H2D);

  // set device-side mptr pointer in mat->on_dev to mat->mptr
  // (which is the host-side pointer to the device mptr)
  gkyl_cu_memcpy(&((mat->on_dev)->mptr), &mat->mptr, sizeof(double **), GKYL_CU_MEMCPY_H2D);

  return mat;
}

#else

struct gkyl_mat *
gkyl_mat_cu_dev_new(size_t nr, size_t nc)
{
  assert(false);
  return 0;
}

struct gkyl_nmat *
gkyl_nmat_cu_dev_new(size_t num, size_t nr, size_t nc)
{
  assert(false);
  return 0;
}

#endif // CUDA specific code
