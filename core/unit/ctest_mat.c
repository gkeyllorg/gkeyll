#include <acutest.h>
#include <gkyl_alloc.h>
#include <gkyl_mat.h>
#include <gkyl_mat_priv.h>
#include <gkyl_util.h>

#include <math.h>
#include <string.h>

void
test_mat_base_ho()
{
  struct gkyl_mat *m = gkyl_mat_new(10, 20, 0.25);

  TEST_CHECK(10 == m->nr);
  TEST_CHECK(20 == m->nc);

  for (size_t j = 0; j < m->nc; ++j) {
    for (size_t i = 0; i < m->nr; ++i) {
      TEST_CHECK(0.25 == gkyl_mat_get(m, i, j));
    }
  }

  gkyl_mat_clear(m, 0.1);

  for (size_t j = 0; j < m->nc; ++j) {
    for (size_t i = 0; i < m->nr; ++i) {
      TEST_CHECK(0.1 == gkyl_mat_get(m, i, j));
    }
  }

  size_t count = 0;
  for (size_t j = 0; j < m->nc; ++j) {
    for (size_t i = 0; i < m->nr; ++i) {
      gkyl_mat_set(m, i, j, count++);
    }
  }

  count = 0;
  for (size_t j = 0; j < m->nc; ++j) {
    const double *col = gkyl_mat_get_ccol(m, j);
    for (size_t i = 0; i < m->nr; ++i) {
      TEST_CHECK(col[i] == count++);
    }
  }

  count = 0;
  for (size_t i = 0; i < m->nr * m->nc; ++i) {
    TEST_CHECK(m->data[i] == i);
  }

  gkyl_mat_diag(m, 1.0);

  for (size_t j = 0; j < m->nc; ++j) {
    for (size_t i = 0; i < m->nr; ++i) {
      TEST_CHECK(gkyl_mat_get(m, i, j) == (i == j ? 1.0 : 0.0));
    }
  }

  struct gkyl_mat *m2 = gkyl_mat_clone(m);

  TEST_CHECK(m2->nr == m->nr);
  TEST_CHECK(m2->nc == m->nc);

  for (size_t j = 0; j < m->nc; ++j) {
    for (size_t i = 0; i < m->nr; ++i) {
      TEST_CHECK(gkyl_mat_get(m, i, j) == gkyl_mat_get(m2, i, j));
    }
  }

  double old = gkyl_mat_get(m, 3, 4);
  double inc = -123.0;
  gkyl_mat_inc(m, 3, 4, inc);
  TEST_CHECK(gkyl_mat_get(m, 3, 4) == old + inc);

  gkyl_mat_release(m);
  gkyl_mat_release(m2);
}

void
test_mat_mm_op_ho()
{
  struct gkyl_mat *A = gkyl_mat_new(2, 3, 0.0);
  struct gkyl_mat *B = gkyl_mat_new(3, 2, 0.0);
  struct gkyl_mat *C = gkyl_mat_new(2, 2, 0.0);
  struct gkyl_mat *D = gkyl_mat_new(3, 3, 0.0);

  double val = 1.0;

  // A : matrix( [1,2,3], [4,5,6] );
  for (int i = 0; i < A->nr; ++i) {
    for (int j = 0; j < A->nc; ++j) {
      gkyl_mat_set(A, i, j, val);
      val += 1.0;
    }
  }

  // B : matrix( [7,8], [9,10], [11,12] );
  for (int i = 0; i < B->nr; ++i) {
    for (int j = 0; j < B->nc; ++j) {
      gkyl_mat_set(B, i, j, val);
      val += 1.0;
    }
  }

  // C = 0.5*A*B + 0.0*C
  gkyl_mat_mm(0.5, 0.0, GKYL_NO_TRANS, A, GKYL_NO_TRANS, B, C, false);

  // C : matrix( [29.0, 32.0], [69.5, 77.0] )
  TEST_CHECK(gkyl_mat_get(C, 0, 0) == 29.0);
  TEST_CHECK(gkyl_mat_get(C, 0, 1) == 32.0);
  TEST_CHECK(gkyl_mat_get(C, 1, 0) == 69.5);
  TEST_CHECK(gkyl_mat_get(C, 1, 1) == 77.0);

  // D = 0.5*A'*B'
  gkyl_mat_mm(0.5, 0.0, GKYL_TRANS, A, GKYL_TRANS, B, D, false);

  // D : matrix( [ 19.5  24.5  29.5 ], [ 27.0  34.0  41.0 ], [ 34.5  43.5  52.5 ] )
  TEST_CHECK(gkyl_mat_get(D, 0, 0) == 19.5);
  TEST_CHECK(gkyl_mat_get(D, 0, 1) == 24.5);
  TEST_CHECK(gkyl_mat_get(D, 0, 2) == 29.5);

  TEST_CHECK(gkyl_mat_get(D, 1, 0) == 27.0);
  TEST_CHECK(gkyl_mat_get(D, 1, 1) == 34.0);
  TEST_CHECK(gkyl_mat_get(D, 1, 2) == 41.0);

  TEST_CHECK(gkyl_mat_get(D, 2, 0) == 34.5);
  TEST_CHECK(gkyl_mat_get(D, 2, 1) == 43.5);
  TEST_CHECK(gkyl_mat_get(D, 2, 2) == 52.5);

  gkyl_mat_release(A);
  gkyl_mat_release(B);
  gkyl_mat_release(C);
  gkyl_mat_release(D);
}

void
test_mat_linsolve_ho()
{
  struct gkyl_mat *A = gkyl_mat_new(3, 3, 0.0);
  struct gkyl_mat *x = gkyl_mat_new(3, 1, 0.0);

  double val = 1.0;

  // A : matrix( [1,2,3], [4,5,6], [7,8,10] );
  for (int i = 0; i < A->nr; ++i) {
    for (int j = 0; j < A->nc; ++j) {
      gkyl_mat_set(A, i, j, val);
      val += 1.0;
    }
  }
  gkyl_mat_set(A, 2, 2, 10.0); // ensures determinant is not zero
  struct gkyl_mat *AA = gkyl_mat_clone(A);

  //gkyl_mat_show("A", stdout, A);

  // x = matrix( [1, 1, 1] );
  gkyl_mat_clear(x, 1.0);

  // memory for pivot vector
  gkyl_mem_buff ipiv = gkyl_mem_buff_new(sizeof(long[3]));

  // solve linear system: sol : matrix( [-1, 1, 0] )
  bool status = gkyl_mat_linsolve_lu(A, x, gkyl_mem_buff_data(ipiv));

  TEST_CHECK(status);

  //gkyl_mat_show("A", stdout, A);
  //gkyl_mat_show("x", stdout, x);

  TEST_CHECK(gkyl_compare(gkyl_mat_get(x, 0, 0), -1.0, 1e-15));
  TEST_CHECK(gkyl_compare(gkyl_mat_get(x, 1, 0), 1.0, 1e-15));
  TEST_CHECK(gkyl_compare(gkyl_mat_get(x, 2, 0), 0.0, 1e-15));

  // trivial extension of the test above; rhs is two column vectors
  struct gkyl_mat *xx = gkyl_mat_new(3, 2, 1.0);
  gkyl_mat_set(xx, 0, 1, 2.0);
  gkyl_mat_set(xx, 1, 1, 2.0);
  gkyl_mat_set(xx, 2, 1, 2.0);
  status = gkyl_mat_linsolve_lu(AA, xx, gkyl_mem_buff_data(ipiv));

  TEST_CHECK(gkyl_compare(gkyl_mat_get(xx, 0, 0), -1.0, 1e-15));
  TEST_CHECK(gkyl_compare(gkyl_mat_get(xx, 1, 0), 1.0, 1e-15));
  TEST_CHECK(gkyl_compare(gkyl_mat_get(xx, 2, 0), 0.0, 1e-15));
  TEST_CHECK(gkyl_compare(gkyl_mat_get(xx, 0, 1), -2.0, 1e-15));
  TEST_CHECK(gkyl_compare(gkyl_mat_get(xx, 1, 1), 2.0, 1e-15));
  TEST_CHECK(gkyl_compare(gkyl_mat_get(xx, 2, 1), 0.0, 1e-15));

  gkyl_mat_release(AA);
  gkyl_mat_release(xx);
  gkyl_mat_release(A);
  gkyl_mat_release(x);
  gkyl_mem_buff_release(ipiv);
}

void
test_nmat_base_ho()
{
  // 5 matrices with shape 10x20
  struct gkyl_nmat *nmat = gkyl_nmat_new(5, 10, 20);

  TEST_CHECK(false == gkyl_nmat_is_cu_dev(nmat));

  TEST_CHECK(5 == nmat->num);
  TEST_CHECK(10 == nmat->nr);
  TEST_CHECK(20 == nmat->nc);

  struct gkyl_mat m = gkyl_nmat_get(nmat, 0);
  TEST_CHECK(10 == m.nr);
  TEST_CHECK(20 == m.nc);

  for (size_t n = 0; n < nmat->num; ++n) {
    struct gkyl_mat m = gkyl_nmat_get(nmat, n);

    for (size_t j = 0; j < nmat->nc; ++j) {
      for (size_t i = 0; i < nmat->nr; ++i) {
        gkyl_mat_set(&m, i, j, n * 0.5);
      }
    }
  }

  for (size_t n = 0; n < nmat->num; ++n) {
    struct gkyl_mat m = gkyl_nmat_get(nmat, n);

    for (size_t j = 0; j < nmat->nc; ++j) {
      for (size_t i = 0; i < nmat->nr; ++i) {
        TEST_CHECK(n * 0.5 == gkyl_mat_get(&m, i, j));
      }
    }
  }

  for (size_t n = 0; n < nmat->num; ++n) {
    for (size_t i = 0; i < nmat->nr * nmat->nc; ++i) {
      TEST_CHECK(nmat->mptr[n][i] == n * 0.5);
    }
  }

  // copy matrix
  struct gkyl_nmat *ncpy = gkyl_nmat_new(nmat->num, nmat->nr, nmat->nc);
  gkyl_nmat_copy(ncpy, nmat);

  for (size_t n = 0; n < ncpy->num; ++n) {
    struct gkyl_mat m = gkyl_nmat_get(ncpy, n);

    for (size_t j = 0; j < ncpy->nc; ++j) {
      for (size_t i = 0; i < ncpy->nr; ++i) {
        TEST_CHECK(n * 0.5 == gkyl_mat_get(&m, i, j));
      }
    }
  }

  for (size_t n = 0; n < ncpy->num; ++n) {
    for (size_t i = 0; i < ncpy->nr * ncpy->nc; ++i) {
      TEST_CHECK(ncpy->mptr[n][i] == n * 0.5);
    }
  }

  gkyl_nmat_release(nmat);
  gkyl_nmat_release(ncpy);
}

void
test_nmat_linsolve_(bool pre_alloc)
{
  struct gkyl_nmat *As = gkyl_nmat_new(5, 3, 3);
  struct gkyl_nmat *xs = gkyl_nmat_new(5, 3, 1);

  for (int n = 0; n < As->num; ++n) {
    struct gkyl_mat A = gkyl_nmat_get(As, n);

    double val = 1.0;
    // A : matrix( [1,2,3], [4,5,6], [7,8,10] );
    for (int i = 0; i < A.nr; ++i) {
      for (int j = 0; j < A.nc; ++j) {
        gkyl_mat_set(&A, i, j, val);
        val += 1.0;
      }
    }
    gkyl_mat_set(&A, 2, 2, 10.0); // ensures determinant is not zero
  }

  // x = matrix( [1, 1, 1] );
  for (size_t n = 0; n < As->num; ++n) {
    struct gkyl_mat x = gkyl_nmat_get(xs, n);
    gkyl_mat_clear(&x, 1.0);
  }

  // solve all linear systems: sol : matrix( [-1, 1, 0] )
  bool status = false;

  if (pre_alloc) {
    gkyl_nmat_mem *mem = gkyl_nmat_linsolve_lu_new(As->num, As->nr);
    status = gkyl_nmat_linsolve_lu_pa(mem, As, xs);
    gkyl_nmat_linsolve_lu_release(mem);
  } else {
    status = gkyl_nmat_linsolve_lu(As, xs);
  }

  TEST_CHECK(status);

  //gkyl_mat_show("A", stdout, A);
  //gkyl_mat_show("x", stdout, x);

  for (int n = 0; n < xs->num; ++n) {
    struct gkyl_mat x = gkyl_nmat_get(xs, n);

    TEST_CHECK(gkyl_compare(gkyl_mat_get(&x, 0, 0), -1.0, 1e-15));
    TEST_CHECK(gkyl_compare(gkyl_mat_get(&x, 1, 0), 1.0, 1e-15));
    TEST_CHECK(gkyl_compare(gkyl_mat_get(&x, 2, 0), 0.0, 1e-15));
  }

  gkyl_nmat_release(As);
  gkyl_nmat_release(xs);
}

void
test_nmat_linsolve_ho()
{
  test_nmat_linsolve_(false);
}
void
test_nmat_linsolve_pa_ho()
{
  test_nmat_linsolve_(true);
}

#ifdef GKYL_HAVE_CUDA

void
test_nmat_base_dev()
{
  // 5 matrices with shape 10x20
  struct gkyl_nmat *nmat = gkyl_nmat_cu_dev_new(5, 10, 20);

  TEST_CHECK(5 == nmat->num);
  TEST_CHECK(10 == nmat->nr);
  TEST_CHECK(20 == nmat->nc);

  TEST_CHECK(gkyl_nmat_is_cu_dev(nmat) == true);

  // create host-side matrix
  struct gkyl_nmat *h1 = gkyl_nmat_new(5, 10, 20);
  for (size_t n = 0; n < h1->num; ++n) {
    struct gkyl_mat m = gkyl_nmat_get(h1, n);

    for (size_t j = 0; j < h1->nc; ++j) {
      for (size_t i = 0; i < h1->nr; ++i) {
        gkyl_mat_set(&m, i, j, n * 0.5);
      }
    }
  }

  // copy to device
  gkyl_nmat_copy(nmat, h1);

  // copy it back to host
  struct gkyl_nmat *h2 = gkyl_nmat_new(5, 10, 20);
  gkyl_nmat_copy(h2, nmat);

  // check
  for (size_t n = 0; n < h1->num; ++n) {
    struct gkyl_mat m1 = gkyl_nmat_get(h1, n);
    struct gkyl_mat m2 = gkyl_nmat_get(h2, n);

    for (size_t j = 0; j < h1->nc; ++j) {
      for (size_t i = 0; i < h1->nr; ++i) {
        TEST_CHECK(gkyl_mat_get(&m1, i, j) == gkyl_mat_get(&m2, i, j));
      }
    }
  }

  gkyl_nmat_release(nmat);
  gkyl_nmat_release(h1);
  gkyl_nmat_release(h2);
}

void
test_cu_nmat_linsolve_(bool pre_alloc)
{
  struct gkyl_nmat *As = gkyl_nmat_new(5, 3, 3);
  struct gkyl_nmat *xs = gkyl_nmat_new(5, 3, 1);

  for (int n = 0; n < As->num; ++n) {
    struct gkyl_mat A = gkyl_nmat_get(As, n);

    double val = 1.0;
    // A : matrix( [1,2,3], [4,5,6], [7,8,10] );
    for (int i = 0; i < A.nr; ++i) {
      for (int j = 0; j < A.nc; ++j) {
        gkyl_mat_set(&A, i, j, val);
        val += 1.0;
      }
    }
    gkyl_mat_set(&A, 2, 2, 10.0); // ensures determinant is not zero
  }

  // x = matrix( [1, 1, 1] );
  for (size_t n = 0; n < As->num; ++n) {
    struct gkyl_mat x = gkyl_nmat_get(xs, n);
    gkyl_mat_clear(&x, 1.0);
  }

  // copy data to GPU matrices
  struct gkyl_nmat *As_d = gkyl_nmat_cu_dev_new(5, 3, 3);
  struct gkyl_nmat *xs_d = gkyl_nmat_cu_dev_new(5, 3, 1);

  gkyl_nmat_copy(As_d, As);
  gkyl_nmat_copy(xs_d, xs);

  // solve all linear systems: sol : matrix( [-1, 1, 0] )
  bool status = false;

  if (pre_alloc) {
    gkyl_nmat_mem *mem = gkyl_nmat_linsolve_lu_cu_dev_new(As->num, As->nr);
    status = gkyl_nmat_linsolve_lu_pa(mem, As_d, xs_d);
    gkyl_nmat_linsolve_lu_release(mem);
  } else {
    status = gkyl_nmat_linsolve_lu(As_d, xs_d);
  }

  TEST_CHECK(status);

  // copy solution back
  gkyl_nmat_copy(As, As_d);
  gkyl_nmat_copy(xs, xs_d);

  for (int n = 0; n < xs->num; ++n) {
    struct gkyl_mat x = gkyl_nmat_get(xs, n);

    TEST_CHECK(gkyl_compare(gkyl_mat_get(&x, 0, 0), -1.0, 1e-15));
    TEST_CHECK(gkyl_compare(gkyl_mat_get(&x, 1, 0), 1.0, 1e-15));
    TEST_CHECK(gkyl_compare(gkyl_mat_get(&x, 2, 0), 0.0, 1e-15));
  }

  gkyl_nmat_release(As);
  gkyl_nmat_release(xs);

  gkyl_nmat_release(As_d);
  gkyl_nmat_release(xs_d);
}

void
test_nmat_linsolve_dev()
{
  test_cu_nmat_linsolve_(false);
}
void
test_nmat_linsolve_pa_dev()
{
  test_cu_nmat_linsolve_(true);
}

#endif

void
test_mat_mv_ho()
{
  struct gkyl_mat *A = gkyl_mat_new(4, 4, 1);
  struct gkyl_mat *x = gkyl_mat_new(4, 1, 2);
  struct gkyl_mat *y = gkyl_mat_new(4, 1, 1);
  // y = 1.0*A*x + 0.0*C
  gkyl_mat_mv(1.0, 0.0, GKYL_NO_TRANS, A, x, y);
  for (size_t j = 0; j < y->nc; ++j) {
    for (size_t i = 0; i < y->nr; ++i) {
      TEST_CHECK(8 == gkyl_mat_get(y, i, j));
    }
  }

  gkyl_mat_release(A);
  gkyl_mat_release(x);
  gkyl_mat_release(y);
}

void
test_nmat_mv_ho()
{
  // n_do matrices with shape 4x4
  int n_do = 3;
  struct gkyl_nmat *nmat_A = gkyl_nmat_new(n_do, 4, 4);
  struct gkyl_nmat *nmat_x = gkyl_nmat_new(n_do, 4, 1);
  struct gkyl_nmat *nmat_y = gkyl_nmat_new(n_do, 4, 1);

  // fill each A matrix with its number
  for (size_t n = 0; n < nmat_A->num; ++n) {
    struct gkyl_mat m = gkyl_nmat_get(nmat_A, n);
    for (size_t j = 0; j < nmat_A->nc; ++j) {
      for (size_t i = 0; i < nmat_A->nr; ++i) {
        gkyl_mat_set(&m, i, j, n);
      }
    }
  }

  // fill each x vecotr with ones
  for (size_t n = 0; n < nmat_x->num; ++n) {
    struct gkyl_mat m = gkyl_nmat_get(nmat_x, n);
    for (size_t j = 0; j < nmat_x->nc; ++j) {
      for (size_t i = 0; i < nmat_x->nr; ++i) {
        gkyl_mat_set(&m, i, j, 1);
      }
    }
  }

  // fill each y matrix with 0
  for (size_t n = 0; n < nmat_y->num; ++n) {
    struct gkyl_mat m = gkyl_nmat_get(nmat_y, n);
    for (size_t j = 0; j < nmat_y->nc; ++j) {
      for (size_t i = 0; i < nmat_y->nr; ++i) {
        gkyl_mat_set(&m, i, j, 0);
      }
    }
  }

  enum gkyl_mat_trans transa = GKYL_NO_TRANS;
  double alpha = 1.0;
  double beta = 0.0;

  gkyl_nmat_mv(alpha, beta, transa, nmat_A, nmat_x, nmat_y);

  // check the expected result
  for (size_t n = 0; n < nmat_y->num; ++n) {
    struct gkyl_mat y = gkyl_nmat_get(nmat_y, n);
    double expected = 4 * n;
    for (size_t j = 0; j < y.nc; ++j) {
      for (size_t i = 0; i < y.nr; ++i) {
        TEST_CHECK(expected == gkyl_mat_get(&y, i, j));
      }
    }
  }

  gkyl_nmat_release(nmat_A);
  gkyl_nmat_release(nmat_x);
  gkyl_nmat_release(nmat_y);
}

void
test_nmat_mm_ho()
{
  int n_do = 3;
  struct gkyl_nmat *nmat_A = gkyl_nmat_new(n_do, 4, 3);
  struct gkyl_nmat *nmat_x = gkyl_nmat_new(n_do, 3, 2);
  struct gkyl_nmat *nmat_y = gkyl_nmat_new(n_do, 4, 2);

  // fill each A matrix with its number
  for (size_t n = 0; n < nmat_A->num; ++n) {
    struct gkyl_mat m = gkyl_nmat_get(nmat_A, n);
    for (size_t j = 0; j < nmat_A->nc; ++j) {
      for (size_t i = 0; i < nmat_A->nr; ++i) {
        gkyl_mat_set(&m, i, j, n);
      }
    }
  }

  // fill each x vector with ones
  for (size_t n = 0; n < nmat_x->num; ++n) {
    struct gkyl_mat m = gkyl_nmat_get(nmat_x, n);
    for (size_t j = 0; j < nmat_x->nc; ++j) {
      for (size_t i = 0; i < nmat_x->nr; ++i) {
        gkyl_mat_set(&m, i, j, 1);
      }
    }
  }

  // fill each y matrix with 0
  for (size_t n = 0; n < nmat_y->num; ++n) {
    struct gkyl_mat m = gkyl_nmat_get(nmat_y, n);
    for (size_t j = 0; j < nmat_y->nc; ++j) {
      for (size_t i = 0; i < nmat_y->nr; ++i) {
        gkyl_mat_set(&m, i, j, 0);
      }
    }
  }

  enum gkyl_mat_trans transa = GKYL_NO_TRANS;
  enum gkyl_mat_trans transb = GKYL_NO_TRANS;
  double alpha = 1.0;
  double beta = 0.0;

  gkyl_nmat_mm(alpha, beta, transa, nmat_A, transb, nmat_x, nmat_y);

  // check the expected result
  for (size_t n = 0; n < nmat_y->num; ++n) {
    struct gkyl_mat y = gkyl_nmat_get(nmat_y, n);
    double expected = 3 * n;
    for (size_t j = 0; j < y.nc; ++j) {
      for (size_t i = 0; i < y.nr; ++i) {
        TEST_CHECK(expected == gkyl_mat_get(&y, i, j));
      }
    }
  }

  gkyl_nmat_release(nmat_A);
  gkyl_nmat_release(nmat_x);
  gkyl_nmat_release(nmat_y);
}

void
test_mat_mm_arrays_ho()
{
  struct gkyl_mat_mm_array_mem *ctest_prob_mem;
  ctest_prob_mem = gkyl_mat_mm_array_mem_new(4, 3, 1.0, 0.0, GKYL_NO_TRANS, GKYL_NO_TRANS, false);

  struct gkyl_mat *mat_A = ctest_prob_mem->A;
  struct gkyl_array *array_x = gkyl_array_new(GKYL_DOUBLE, 3, 2);
  struct gkyl_array *array_y = gkyl_array_new(GKYL_DOUBLE, 4, 2);

  // fill each A matrix with its number
  for (size_t j = 0; j < mat_A->nc; ++j) {
    for (size_t i = 0; i < mat_A->nr; ++i) {
      double a_val = i * 3 + j;
      gkyl_mat_set(mat_A, i, j, a_val);
      double actual = gkyl_mat_get(mat_A, i, j);
      //printf("A(m=%d,n=%d): %1.2e,\n", i, j, actual);
    }
  }

  // fill each x vector with ones
  for (size_t j = 0; j < array_x->size; ++j) {
    double *x = gkyl_array_fetch(array_x, j);
    for (size_t i = 0; i < array_x->ncomp; ++i) {
      x[i] = i * 2 + j;
      //printf("B(m=%d,n=%d): %1.2e,\n", i, j, x[i]);
    }
  }

  for (size_t j = 0; j < array_y->size; ++j) {
    double *y = gkyl_array_fetch(array_y, j);
    for (size_t i = 0; i < array_y->ncomp; ++i) {
      y[i] = 0.0;
      //printf("C(m=%d,n=%d): %1.2e,\n", i, j, 0.0);
    }
  }

  // Preform the matrix multiply
  gkyl_mat_mm_array(ctest_prob_mem, array_x, array_y);

  // check the expected result
  double expected_array[8] = {10.0, 13.0, 28.0, 40.0, 46.0, 67.0, 64.0, 94.0};
  for (size_t j = 0; j < array_y->size; ++j) {
    double *y = gkyl_array_fetch(array_y, j);
    for (size_t i = 0; i < array_y->ncomp; ++i) {
      double actual = y[i];
      double expected = expected_array[i * 2 + j];
      //printf("expected: %1.2e, actual: %1.2e\n", expected, actual);
      TEST_CHECK(expected == actual);
    }
  }

  gkyl_array_release(array_x);
  gkyl_array_release(array_y);
  gkyl_mat_mm_array_mem_release(ctest_prob_mem);
}

#ifdef GKYL_HAVE_CUDA
void
test_nmat_mv_dev()
{
  // n_do matrices with shape 4x4
  int n_do = 3;
  struct gkyl_nmat *nmat_A = gkyl_nmat_new(n_do, 4, 4);
  struct gkyl_nmat *nmat_x = gkyl_nmat_new(n_do, 4, 1);
  struct gkyl_nmat *nmat_y = gkyl_nmat_new(n_do, 4, 1);

  struct gkyl_nmat *nmat_Acu = gkyl_nmat_cu_dev_new(n_do, 4, 4);
  struct gkyl_nmat *nmat_xcu = gkyl_nmat_cu_dev_new(n_do, 4, 1);
  struct gkyl_nmat *nmat_ycu = gkyl_nmat_cu_dev_new(n_do, 4, 1);

  // fill each A matrix with its number
  for (size_t n = 0; n < nmat_A->num; ++n) {
    struct gkyl_mat m = gkyl_nmat_get(nmat_A, n);
    for (size_t j = 0; j < nmat_A->nc; ++j) {
      for (size_t i = 0; i < nmat_A->nr; ++i) {
        gkyl_mat_set(&m, i, j, n);
      }
    }
  }

  // fill each x vecotr with ones
  for (size_t n = 0; n < nmat_x->num; ++n) {
    struct gkyl_mat m = gkyl_nmat_get(nmat_x, n);
    for (size_t j = 0; j < nmat_x->nc; ++j) {
      for (size_t i = 0; i < nmat_x->nr; ++i) {
        gkyl_mat_set(&m, i, j, 1);
      }
    }
  }

  // fill each y matrix with 0
  for (size_t n = 0; n < nmat_y->num; ++n) {
    struct gkyl_mat m = gkyl_nmat_get(nmat_y, n);
    for (size_t j = 0; j < nmat_y->nc; ++j) {
      for (size_t i = 0; i < nmat_y->nr; ++i) {
        gkyl_mat_set(&m, i, j, 0);
      }
    }
  }

  enum gkyl_mat_trans transa = GKYL_NO_TRANS;
  enum gkyl_mat_trans transb = GKYL_NO_TRANS;
  double alpha = 1.0;
  double beta = 0.0;

  // copy to device
  gkyl_nmat_copy(nmat_Acu, nmat_A);
  gkyl_nmat_copy(nmat_xcu, nmat_x);
  gkyl_nmat_copy(nmat_ycu, nmat_y);

  gkyl_nmat_mm(alpha, beta, transa, nmat_Acu, transb, nmat_xcu, nmat_ycu);

  // copy to host
  gkyl_nmat_copy(nmat_A, nmat_Acu);
  gkyl_nmat_copy(nmat_x, nmat_xcu);
  gkyl_nmat_copy(nmat_y, nmat_ycu);

  // check the expected result
  for (size_t n = 0; n < nmat_y->num; ++n) {
    struct gkyl_mat y = gkyl_nmat_get(nmat_y, n);
    double expected = 4 * n;
    for (size_t j = 0; j < y.nc; ++j) {
      for (size_t i = 0; i < y.nr; ++i) {
        double actual = gkyl_mat_get(&y, i, j);
        TEST_CHECK(expected == actual);
      }
    }
  }
  gkyl_nmat_release(nmat_A);
  gkyl_nmat_release(nmat_x);
  gkyl_nmat_release(nmat_y);
  gkyl_nmat_release(nmat_Acu);
  gkyl_nmat_release(nmat_xcu);
  gkyl_nmat_release(nmat_ycu);
}

void
test_mat_mm_dev()
{
  struct gkyl_mat *mat_A = gkyl_mat_new(4, 3, 0);
  struct gkyl_mat *mat_x = gkyl_mat_new(3, 2, 0);
  struct gkyl_mat *mat_y = gkyl_mat_new(4, 2, 0);

  struct gkyl_mat *mat_Acu = gkyl_mat_cu_dev_new(4, 3);
  struct gkyl_mat *mat_xcu = gkyl_mat_cu_dev_new(3, 2);
  struct gkyl_mat *mat_ycu = gkyl_mat_cu_dev_new(4, 2);

  // fill each A matrix with its number
  for (size_t j = 0; j < mat_A->nc; ++j) {
    for (size_t i = 0; i < mat_A->nr; ++i) {
      gkyl_mat_set(mat_A, i, j, 1);
    }
  }

  // fill each x vecotr with ones
  for (size_t j = 0; j < mat_x->nc; ++j) {
    for (size_t i = 0; i < mat_x->nr; ++i) {
      gkyl_mat_set(mat_x, i, j, 1);
    }
  }

  // fill each y matrix with 0
  for (size_t j = 0; j < mat_y->nc; ++j) {
    for (size_t i = 0; i < mat_y->nr; ++i) {
      gkyl_mat_set(mat_y, i, j, 0);
    }
  }

  enum gkyl_mat_trans transa = GKYL_NO_TRANS;
  enum gkyl_mat_trans transb = GKYL_NO_TRANS;
  double alpha = 1.0;
  double beta = 0.0;

  // copy to device
  gkyl_mat_copy(mat_Acu, mat_A);
  gkyl_mat_copy(mat_xcu, mat_x);
  gkyl_mat_copy(mat_ycu, mat_y);

  gkyl_mat_mm(alpha, beta, transa, mat_Acu, transb, mat_xcu, mat_ycu, true);

  // copy to host
  gkyl_mat_copy(mat_A, mat_Acu);
  gkyl_mat_copy(mat_x, mat_xcu);
  gkyl_mat_copy(mat_y, mat_ycu);

  // check the expected result
  double expected = 3;
  for (size_t j = 0; j < mat_y->nc; ++j) {
    for (size_t i = 0; i < mat_y->nr; ++i) {
      double actual = gkyl_mat_get(mat_y, i, j);
      TEST_CHECK(expected == actual);
    }
  }
  gkyl_mat_release(mat_A);
  gkyl_mat_release(mat_x);
  gkyl_mat_release(mat_y);
  gkyl_mat_release(mat_Acu);
  gkyl_mat_release(mat_xcu);
  gkyl_mat_release(mat_ycu);
}

void
test_nmat_mm_dev()
{
  int n_do = 3;
  struct gkyl_nmat *nmat_A = gkyl_nmat_new(n_do, 4, 3);
  struct gkyl_nmat *nmat_x = gkyl_nmat_new(n_do, 3, 2);
  struct gkyl_nmat *nmat_y = gkyl_nmat_new(n_do, 4, 2);

  struct gkyl_nmat *nmat_Acu = gkyl_nmat_cu_dev_new(n_do, 4, 3);
  struct gkyl_nmat *nmat_xcu = gkyl_nmat_cu_dev_new(n_do, 3, 2);
  struct gkyl_nmat *nmat_ycu = gkyl_nmat_cu_dev_new(n_do, 4, 2);

  // fill each A matrix with its number
  for (size_t n = 0; n < nmat_A->num; ++n) {
    struct gkyl_mat m = gkyl_nmat_get(nmat_A, n);
    for (size_t j = 0; j < nmat_A->nc; ++j) {
      for (size_t i = 0; i < nmat_A->nr; ++i) {
        gkyl_mat_set(&m, i, j, n);
      }
    }
  }

  // fill each x vecotr with ones
  for (size_t n = 0; n < nmat_x->num; ++n) {
    struct gkyl_mat m = gkyl_nmat_get(nmat_x, n);
    for (size_t j = 0; j < nmat_x->nc; ++j) {
      for (size_t i = 0; i < nmat_x->nr; ++i) {
        gkyl_mat_set(&m, i, j, 1);
      }
    }
  }

  // fill each y matrix with 0
  for (size_t n = 0; n < nmat_y->num; ++n) {
    struct gkyl_mat m = gkyl_nmat_get(nmat_y, n);
    for (size_t j = 0; j < nmat_y->nc; ++j) {
      for (size_t i = 0; i < nmat_y->nr; ++i) {
        gkyl_mat_set(&m, i, j, 0);
      }
    }
  }

  enum gkyl_mat_trans transa = GKYL_NO_TRANS;
  double alpha = 1.0;
  double beta = 0.0;

  // copy to device
  gkyl_nmat_copy(nmat_Acu, nmat_A);
  gkyl_nmat_copy(nmat_xcu, nmat_x);
  gkyl_nmat_copy(nmat_ycu, nmat_y);

  gkyl_nmat_mv(alpha, beta, transa, nmat_Acu, nmat_xcu, nmat_ycu);

  // copy to host
  gkyl_nmat_copy(nmat_A, nmat_Acu);
  gkyl_nmat_copy(nmat_x, nmat_xcu);
  gkyl_nmat_copy(nmat_y, nmat_ycu);

  // check the expected result
  for (size_t n = 0; n < nmat_y->num; ++n) {
    struct gkyl_mat y = gkyl_nmat_get(nmat_y, n);
    double expected = 3 * n;
    for (size_t j = 0; j < y.nc; ++j) {
      for (size_t i = 0; i < y.nr; ++i) {
        double actual = gkyl_mat_get(&y, i, j);
        TEST_CHECK(expected == actual);
      }
    }
  }
  gkyl_nmat_release(nmat_A);
  gkyl_nmat_release(nmat_x);
  gkyl_nmat_release(nmat_y);
  gkyl_nmat_release(nmat_Acu);
  gkyl_nmat_release(nmat_xcu);
  gkyl_nmat_release(nmat_ycu);
}

void
test_mat_mm_arrays_dev()
{
  struct gkyl_mat_mm_array_mem *ctest_prob_mem_ho, *ctest_prob_mem_cu;
  ctest_prob_mem_ho =
    gkyl_mat_mm_array_mem_new(4, 3, 1.0, 0.0, GKYL_NO_TRANS, GKYL_NO_TRANS, false);
  ctest_prob_mem_cu = gkyl_mat_mm_array_mem_new(4, 3, 1.0, 0.0, GKYL_NO_TRANS, GKYL_NO_TRANS, true);

  struct gkyl_mat *mat_A = ctest_prob_mem_ho->A;
  struct gkyl_array *array_x = gkyl_array_new(GKYL_DOUBLE, 3, 2);
  struct gkyl_array *array_y = gkyl_array_new(GKYL_DOUBLE, 4, 2);

  struct gkyl_mat *mat_Acu = ctest_prob_mem_cu->A;
  struct gkyl_array *array_xcu = gkyl_array_cu_dev_new(GKYL_DOUBLE, 3, 2);
  struct gkyl_array *array_ycu = gkyl_array_cu_dev_new(GKYL_DOUBLE, 4, 2);

  // fill each A matrix with its number
  for (size_t j = 0; j < mat_A->nc; ++j) {
    for (size_t i = 0; i < mat_A->nr; ++i) {
      double a_val = i * 3 + j;
      gkyl_mat_set(mat_A, i, j, a_val);
      double actual = gkyl_mat_get(mat_A, i, j);
      //printf("A(m=%d,n=%d): %1.2e,\n", i, j, actual);
    }
  }

  // fill each x vector with ones
  for (size_t j = 0; j < array_x->size; ++j) {
    double *x = gkyl_array_fetch(array_x, j);
    for (size_t i = 0; i < array_x->ncomp; ++i) {
      x[i] = i * 2 + j;
      //printf("B(m=%d,n=%d): %1.2e,\n", i, j, x[i]);
    }
  }

  for (size_t j = 0; j < array_y->size; ++j) {
    double *y = gkyl_array_fetch(array_y, j);
    for (size_t i = 0; i < array_y->ncomp; ++i) {
      y[i] = 0.0;
      //printf("C(m=%d,n=%d): %1.2e,\n", i, j, 0.0);
    }
  }

  // copy to device
  gkyl_mat_copy(mat_Acu, mat_A);
  gkyl_array_copy(array_xcu, array_x);
  gkyl_array_copy(array_ycu, array_y);

  gkyl_mat_mm_array(ctest_prob_mem_cu, array_xcu, array_ycu);

  // copy to host
  gkyl_mat_copy(mat_A, mat_Acu);
  gkyl_array_copy(array_x, array_xcu);
  gkyl_array_copy(array_y, array_ycu);

  // check the expected result
  double expected_array[8] = {10.0, 13.0, 28.0, 40.0, 46.0, 67.0, 64.0, 94.0};
  for (size_t j = 0; j < array_y->size; ++j) {
    double *y = gkyl_array_fetch(array_y, j);
    for (size_t i = 0; i < array_y->ncomp; ++i) {
      double actual = y[i];
      double expected = expected_array[i * 2 + j];
      //printf("expected: %1.2e, actual: %1.2e\n", expected, actual);
      TEST_CHECK(expected == actual);
    }
  }
  gkyl_array_release(array_x);
  gkyl_array_release(array_y);
  gkyl_array_release(array_xcu);
  gkyl_array_release(array_ycu);
  gkyl_mat_mm_array_mem_release(ctest_prob_mem_ho);
  gkyl_mat_mm_array_mem_release(ctest_prob_mem_cu);
}

#endif

void
test_mat_new_set_get()
{
  struct gkyl_mat *m = gkyl_mat_new(3, 2, 7.0);
  TEST_CHECK(m->nr == 3);
  TEST_CHECK(m->nc == 2);
  // initial value
  for (size_t r = 0; r < 3; ++r) {
    for (size_t c = 0; c < 2; ++c) {
      TEST_CHECK(gkyl_mat_get(m, r, c) == 7.0);
    }
  }

  gkyl_mat_set(m, 0, 0, 1.0);
  gkyl_mat_set(m, 2, 1, -3.5);
  TEST_CHECK(gkyl_mat_get(m, 0, 0) == 1.0);
  TEST_CHECK(gkyl_mat_get(m, 2, 1) == -3.5);
  // unchanged entry
  TEST_CHECK(gkyl_mat_get(m, 1, 0) == 7.0);

  gkyl_mat_release(m);
}

void
test_mat_clear()
{
  struct gkyl_mat *m = gkyl_mat_new(4, 4, 1.0);
  gkyl_mat_clear(m, 0.0);
  for (size_t r = 0; r < 4; ++r) {
    for (size_t c = 0; c < 4; ++c) {
      TEST_CHECK(gkyl_mat_get(m, r, c) == 0.0);
    }
  }
  gkyl_mat_release(m);
}

void
test_mat_diag()
{
  struct gkyl_mat *m = gkyl_mat_new(3, 3, 9.0);
  gkyl_mat_diag(m, 2.0);
  for (size_t r = 0; r < 3; ++r) {
    for (size_t c = 0; c < 3; ++c) {
      TEST_CHECK(gkyl_mat_get(m, r, c) == (r == c ? 2.0 : 0.0));
    }
  }
  gkyl_mat_release(m);
}

void
test_mat_mm_identity()
{
  // A * I == A
  struct gkyl_mat *A = gkyl_mat_new(2, 2, 0.0);
  gkyl_mat_set(A, 0, 0, 1.0);
  gkyl_mat_set(A, 0, 1, 2.0);
  gkyl_mat_set(A, 1, 0, 3.0);
  gkyl_mat_set(A, 1, 1, 4.0);

  struct gkyl_mat *I = gkyl_mat_new(2, 2, 0.0);
  gkyl_mat_diag(I, 1.0);

  struct gkyl_mat *C = gkyl_mat_new(2, 2, 0.0);
  gkyl_mat_mm(1.0, 0.0, GKYL_NO_TRANS, A, GKYL_NO_TRANS, I, C, false);

  for (size_t r = 0; r < 2; ++r) {
    for (size_t c = 0; c < 2; ++c) {
      TEST_CHECK(gkyl_compare_double(gkyl_mat_get(C, r, c), gkyl_mat_get(A, r, c), 1e-14));
    }
  }

  gkyl_mat_release(A);
  gkyl_mat_release(I);
  gkyl_mat_release(C);
}

void
test_mat_mm_known()
{
  // [1 2; 3 4] * [5 6; 7 8] = [19 22; 43 50]
  struct gkyl_mat *A = gkyl_mat_new(2, 2, 0.0);
  gkyl_mat_set(A, 0, 0, 1.0);
  gkyl_mat_set(A, 0, 1, 2.0);
  gkyl_mat_set(A, 1, 0, 3.0);
  gkyl_mat_set(A, 1, 1, 4.0);

  struct gkyl_mat *B = gkyl_mat_new(2, 2, 0.0);
  gkyl_mat_set(B, 0, 0, 5.0);
  gkyl_mat_set(B, 0, 1, 6.0);
  gkyl_mat_set(B, 1, 0, 7.0);
  gkyl_mat_set(B, 1, 1, 8.0);

  struct gkyl_mat *C = gkyl_mat_new(2, 2, 0.0);
  gkyl_mat_mm(1.0, 0.0, GKYL_NO_TRANS, A, GKYL_NO_TRANS, B, C, false);

  TEST_CHECK(gkyl_compare_double(gkyl_mat_get(C, 0, 0), 19.0, 1e-13));
  TEST_CHECK(gkyl_compare_double(gkyl_mat_get(C, 0, 1), 22.0, 1e-13));
  TEST_CHECK(gkyl_compare_double(gkyl_mat_get(C, 1, 0), 43.0, 1e-13));
  TEST_CHECK(gkyl_compare_double(gkyl_mat_get(C, 1, 1), 50.0, 1e-13));

  // alpha scaling: 2*(A*B)
  struct gkyl_mat *C2 = gkyl_mat_new(2, 2, 0.0);
  gkyl_mat_mm(2.0, 0.0, GKYL_NO_TRANS, A, GKYL_NO_TRANS, B, C2, false);
  TEST_CHECK(gkyl_compare_double(gkyl_mat_get(C2, 0, 0), 38.0, 1e-13));
  TEST_CHECK(gkyl_compare_double(gkyl_mat_get(C2, 1, 1), 100.0, 1e-13));

  gkyl_mat_release(A);
  gkyl_mat_release(B);
  gkyl_mat_release(C);
  gkyl_mat_release(C2);
}

void
test_mat_mm_transpose()
{
  // A^T with A = [1 2; 3 4] is [1 3; 2 4]; (A^T)*I checks transpose handling
  struct gkyl_mat *A = gkyl_mat_new(2, 2, 0.0);
  gkyl_mat_set(A, 0, 0, 1.0);
  gkyl_mat_set(A, 0, 1, 2.0);
  gkyl_mat_set(A, 1, 0, 3.0);
  gkyl_mat_set(A, 1, 1, 4.0);

  struct gkyl_mat *I = gkyl_mat_new(2, 2, 0.0);
  gkyl_mat_diag(I, 1.0);

  struct gkyl_mat *C = gkyl_mat_new(2, 2, 0.0);
  gkyl_mat_mm(1.0, 0.0, GKYL_TRANS, A, GKYL_NO_TRANS, I, C, false);

  TEST_CHECK(gkyl_compare_double(gkyl_mat_get(C, 0, 0), 1.0, 1e-14));
  TEST_CHECK(gkyl_compare_double(gkyl_mat_get(C, 0, 1), 3.0, 1e-14));
  TEST_CHECK(gkyl_compare_double(gkyl_mat_get(C, 1, 0), 2.0, 1e-14));
  TEST_CHECK(gkyl_compare_double(gkyl_mat_get(C, 1, 1), 4.0, 1e-14));

  gkyl_mat_release(A);
  gkyl_mat_release(I);
  gkyl_mat_release(C);
}

void
test_nmat_new()
{
  // Batched matrices: 3 matrices each 2x2.
  struct gkyl_nmat *nm = gkyl_nmat_new(3, 2, 2);
  TEST_CHECK(nm->num == 3);
  TEST_CHECK(nm->nr == 2);
  TEST_CHECK(nm->nc == 2);
  TEST_CHECK(!gkyl_nmat_is_cu_dev(nm));

  // Fill each matrix differently and read back.
  for (size_t k = 0; k < 3; ++k) {
    struct gkyl_mat mk = gkyl_nmat_get(nm, k);
    gkyl_mat_clear(&mk, 0.0);
    gkyl_mat_set(&mk, 0, 0, (double)k + 1);
  }
  for (size_t k = 0; k < 3; ++k) {
    struct gkyl_mat mk = gkyl_nmat_get(nm, k);
    TEST_CHECK(gkyl_mat_get(&mk, 0, 0) == (double)k + 1);
  }

  gkyl_nmat_release(nm);
}

static void
ctest_mat_fill(struct gkyl_mat *m, double seed)
{
  for (size_t j = 0; j < m->nc; ++j) {
    for (size_t i = 0; i < m->nr; ++i) {
      gkyl_mat_set(m, i, j, sin(seed + 0.37 * i + 1.13 * j));
    }
  }
}

void
test_mat_clone_and_mm_pa_ho()
{
  struct gkyl_mat *A = gkyl_mat_new(5, 7, 0.0), *B = gkyl_mat_new(7, 4, 0.0),
                  *Cr = gkyl_mat_new(5, 4, 0.0), *C = gkyl_mat_new(5, 4, 0.0);
  ctest_mat_fill(A, 0.1);
  ctest_mat_fill(B, 0.7);
  ctest_mat_fill(Cr, 1.3);
  gkyl_mat_copy(C, Cr);

  struct gkyl_mat *cl = gkyl_mat_clone(A);
  TEST_CHECK(cl->flags == 0 && cl->on_dev == cl && cl->ref_count.count == 1);
  TEST_CHECK(memcmp(cl->data, A->data, A->nr * A->nc * sizeof(double)) == 0);
  gkyl_mat_release(cl);

  gkyl_mat_mm(0.75, -0.5, GKYL_NO_TRANS, A, GKYL_NO_TRANS, B, Cr, false);
  gkyl_mat_mm_mem *m0 = gkyl_mat_mm_mem_new(false), *m1 = gkyl_mat_mm_mem_acquire(m0);
  gkyl_mat_mm_mem_release(m0);
  gkyl_mat_mm_pa(m1, 0.75, -0.5, GKYL_NO_TRANS, A, GKYL_NO_TRANS, B, C);
  TEST_CHECK(memcmp(C->data, Cr->data, C->nr * C->nc * sizeof(double)) == 0);
  gkyl_mat_mm_mem_release(m1);
  gkyl_mat_mm_mem_release(NULL);

  struct gkyl_nmat *p = gkyl_nmat_new(6, 3, 2);
  struct gkyl_nmat *v = gkyl_nmat_new_view(4, 3, 2, p);
  struct gkyl_nmat sh = gkyl_nmat_view_at(p, 2);
  TEST_CHECK(v->data == p->data && sh.num == 4 && sh.data == p->data + 12);
  gkyl_nmat_release(p);
  gkyl_nmat_release(v);
  gkyl_mat_release(A);
  gkyl_mat_release(B);
  gkyl_mat_release(Cr);
  gkyl_mat_release(C);
}

#ifdef GKYL_HAVE_CUDA
void
test_mat_mm_pa_dev()
{
  struct gkyl_mat *A = gkyl_mat_new(5, 7, 0.0), *B = gkyl_mat_new(7, 4, 0.0),
                  *C0 = gkyl_mat_new(5, 4, 0.0), *Cr = gkyl_mat_new(5, 4, 0.0),
                  *C = gkyl_mat_new(5, 4, 0.0);
  ctest_mat_fill(A, 0.1);
  ctest_mat_fill(B, 0.7);
  ctest_mat_fill(C0, 1.3);
  struct gkyl_mat *Ad = gkyl_mat_cu_dev_new(5, 7), *Bd = gkyl_mat_cu_dev_new(7, 4),
                  *Cd = gkyl_mat_cu_dev_new(5, 4);
  gkyl_mat_copy(Ad, A);
  gkyl_mat_copy(Bd, B);
  gkyl_mat_copy(Cd, C0);
  gkyl_mat_mm(0.75, -0.5, GKYL_NO_TRANS, Ad, GKYL_NO_TRANS, Bd, Cd, true);
  gkyl_mat_copy(Cr, Cd);

  gkyl_mat_mm_mem *m0 = gkyl_mat_mm_mem_new(true), *m1 = gkyl_mat_mm_mem_acquire(m0);
  gkyl_mat_mm_mem_release(m0);
  gkyl_mat_copy(Cd, C0);
  gkyl_mat_mm_pa(m1, 0.75, -0.5, GKYL_NO_TRANS, Ad, GKYL_NO_TRANS, Bd, Cd);
  gkyl_mat_copy(C, Cd);
  TEST_CHECK(memcmp(C->data, Cr->data, 20 * sizeof(double)) == 0);

  // Batched nmat multiply with preallocated handle.
  const size_t num = 16, nr = 8, nc = 6;
  struct gkyl_nmat *nA = gkyl_nmat_new(num, nr, nr), *nB = gkyl_nmat_new(num, nr, nc),
                   *nCr = gkyl_nmat_new(num, nr, nc), *nC = gkyl_nmat_new(num, nr, nc);
  for (size_t k = 0; k < num; ++k) {
    struct gkyl_mat Ak = gkyl_nmat_get(nA, k), Bk = gkyl_nmat_get(nB, k);
    ctest_mat_fill(&Ak, 0.3 * k);
    ctest_mat_fill(&Bk, 1.7 + 0.1 * k);
  }
  struct gkyl_nmat *nAd = gkyl_nmat_cu_dev_new(num, nr, nr),
                   *nBd = gkyl_nmat_cu_dev_new(num, nr, nc),
                   *nCd = gkyl_nmat_cu_dev_new(num, nr, nc);
  gkyl_nmat_copy(nAd, nA);
  gkyl_nmat_copy(nBd, nB);
  gkyl_nmat_mm(1.0, 0.0, GKYL_NO_TRANS, nAd, GKYL_NO_TRANS, nBd, nCd);
  gkyl_nmat_copy(nCr, nCd);
  gkyl_cu_memset(nCd->data, 0, num * nr * nc * sizeof(double));
  gkyl_nmat_mm_pa(m1, 1.0, 0.0, GKYL_NO_TRANS, nAd, GKYL_NO_TRANS, nBd, nCd);
  gkyl_nmat_copy(nC, nCd);
  TEST_CHECK(memcmp(nC->data, nCr->data, num * nr * nc * sizeof(double)) == 0);
  gkyl_mat_mm_mem_release(m1);

  gkyl_nmat_release(nA);
  gkyl_nmat_release(nB);
  gkyl_nmat_release(nCr);
  gkyl_nmat_release(nC);
  gkyl_nmat_release(nAd);
  gkyl_nmat_release(nBd);
  gkyl_nmat_release(nCd);
  gkyl_mat_release(A);
  gkyl_mat_release(B);
  gkyl_mat_release(C0);
  gkyl_mat_release(Cr);
  gkyl_mat_release(C);
  gkyl_mat_release(Ad);
  gkyl_mat_release(Bd);
  gkyl_mat_release(Cd);
}

void
test_mat_warp_lu_dev()
{
  const size_t sizes[] = {1, 4, 8, 20, 32, 33};
  for (size_t si = 0; si < 6; ++si) {
    size_t n = sizes[si], num = 12, nrhs = 2;
    struct gkyl_nmat *Ah = gkyl_nmat_new(num, n, n), *xh = gkyl_nmat_new(num, n, nrhs),
                     *xg = gkyl_nmat_new(num, n, nrhs);
    for (size_t s = 0; s < num; ++s) {
      struct gkyl_mat As = gkyl_nmat_get(Ah, s), xs = gkyl_nmat_get(xh, s);
      ctest_mat_fill(&As, 0.5 * s + 0.1 * n);
      for (size_t i = 0; i < n; ++i) {
        gkyl_mat_set(&As, i, i, gkyl_mat_get(&As, i, i) + (double)n + 2.0);
      }
      ctest_mat_fill(&xs, 2.0 + 0.2 * s);
    }
    struct gkyl_nmat *Ad = gkyl_nmat_cu_dev_new(num, n, n),
                     *xd = gkyl_nmat_cu_dev_new(num, n, nrhs);
    gkyl_nmat_copy(Ad, Ah);
    gkyl_nmat_copy(xd, xh);

    gkyl_nmat_mem *md = gkyl_nmat_linsolve_lu_cu_dev_new(num, n);
    TEST_CHECK((md->cuh == 0) == (n <= 32));
    TEST_CHECK(gkyl_nmat_linsolve_lu_pa(md, Ad, xd));
    TEST_CHECK(gkyl_nmat_linsolve_lu(Ah, xh));
    gkyl_nmat_copy(xg, xd);
    for (size_t i = 0; i < num * n * nrhs; ++i) {
      TEST_CHECK(fabs(xg->data[i] - xh->data[i]) <= 1e-11 * fmax(1.0, fabs(xh->data[i])));
    }
    gkyl_nmat_linsolve_lu_release(md);
    gkyl_nmat_release(Ah);
    gkyl_nmat_release(xh);
    gkyl_nmat_release(xg);
    gkyl_nmat_release(Ad);
    gkyl_nmat_release(xd);
  }
  // Singular system reports false and leaves RHS intact.
  struct gkyl_nmat *As = gkyl_nmat_new(2, 4, 4), *xs = gkyl_nmat_new(2, 4, 1);
  memset(As->data, 0, 2 * 16 * sizeof(double));
  for (size_t i = 0; i < 8; ++i) {
    xs->data[i] = 42.0 + (double)i;
  }
  struct gkyl_nmat *Asd = gkyl_nmat_cu_dev_new(2, 4, 4), *xsd = gkyl_nmat_cu_dev_new(2, 4, 1);
  gkyl_nmat_copy(Asd, As);
  gkyl_nmat_copy(xsd, xs);
  TEST_CHECK(!gkyl_nmat_linsolve_lu(Asd, xsd));
  struct gkyl_nmat *xout = gkyl_nmat_new(2, 4, 1);
  gkyl_nmat_copy(xout, xsd);
  TEST_CHECK(memcmp(xout->data, xs->data, 8 * sizeof(double)) == 0);
  gkyl_nmat_release(As);
  gkyl_nmat_release(xs);
  gkyl_nmat_release(Asd);
  gkyl_nmat_release(xsd);
  gkyl_nmat_release(xout);
}
#endif

TEST_LIST = {
  {"mat_base_ho", test_mat_base_ho},
  {"mat_clone_and_mm_pa_ho", test_mat_clone_and_mm_pa_ho},
  {"mat_new_set_get", test_mat_new_set_get},
  {"mat_clear", test_mat_clear},
  {"mat_diag", test_mat_diag},
  {"mat_mm_identity", test_mat_mm_identity},
  {"mat_mm_known", test_mat_mm_known},
  {"mat_mm_transpose", test_mat_mm_transpose},
  {"mat_mm_op_ho", test_mat_mm_op_ho},
  {"mat_mv_ho", test_mat_mv_ho},
  {"mat_linsolve_ho", test_mat_linsolve_ho},
  {"nmat_base_ho", test_nmat_base_ho},
  {"nmat_new", test_nmat_new},
  {"nmat_linsolve_ho", test_nmat_linsolve_ho},
  {"nmat_linsolve_pa_ho", test_nmat_linsolve_pa_ho},
  {"nmat_mv_ho", test_nmat_mv_ho},
  {"nmat_mm_ho", test_nmat_mm_ho},
  {"mat_mm_arrays_ho", test_mat_mm_arrays_ho},
#ifdef GKYL_HAVE_CUDA
  {"nmat_base_dev", test_nmat_base_dev},
  {"nmat_linsolve_dev", test_nmat_linsolve_dev},
  {"nmat_linsolve_pa_dev", test_nmat_linsolve_pa_dev},
  {"nmat_mv_dev", test_nmat_mv_dev},
  {"mat_mm_dev", test_mat_mm_dev},
  {"nmat_mm_dev", test_nmat_mm_dev},
  {"mat_mm_arrays_dev", test_mat_mm_arrays_dev},
  {"mat_mm_pa_dev", test_mat_mm_pa_dev},
  {"mat_warp_lu_dev", test_mat_warp_lu_dev},
#endif
  {NULL, NULL}
};
